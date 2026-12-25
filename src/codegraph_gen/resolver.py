import logging
from collections import Counter, deque
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import networkx as nx

from codegraph_gen.resolver_context import ResolutionContext, _StopResolution
from codegraph_gen.resolver_steps import (
    DEFAULT_RESOLVER_CHAIN,
    ResolverFn,
    _lookup_class_id,
    guard_builtin,
    resolve_current_class,
    resolve_local_binding,
)
from codegraph_gen.resolver_strategy import (
    LanguageResolverStrategy,
    get_strategy_by_name,
    get_strategy_for_file,
)
from codegraph_gen.schema import ExtractionResult
from codegraph_gen.scope import FileSymbolScope

logger = logging.getLogger(__name__)

# Precision guard: lowercase speculative member references only resolve via lexical bindings or enclosing class members
_LOWERCASE_REF_CHAIN: list[ResolverFn] = [
    guard_builtin,
    resolve_local_binding,
    resolve_current_class,
]


def extract_return_type_from_signature(signature: str, language: str) -> str | None:
    strategy = get_strategy_by_name(language)
    return strategy.extract_return_type(signature)


def _compute_class_ancestors(
    class_parents: Mapping[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    """Precompute immutable MRO ancestor tuples (excluding self) via C3 with DFS fallback."""
    memo: dict[str, tuple[str, ...]] = {}

    def _dfs_fallback(start: str) -> tuple[str, ...]:
        order: list[str] = []
        seen: set[str] = {start}
        stack = list(reversed(class_parents.get(start, ())))
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            order.append(cur)
            for p in reversed(class_parents.get(cur, ())):
                if p not in seen:
                    stack.append(p)
        return tuple(order)

    def _c3(cid: str, visiting: set[str]) -> list[str] | None:
        if cid in memo:
            return [cid, *memo[cid]]
        if cid in visiting:
            return None
        parents = class_parents.get(cid, ())
        if not parents:
            memo[cid] = ()
            return [cid]
        visiting.add(cid)
        seqs: list[list[str]] = []
        for p in parents:
            lin = _c3(p, visiting)
            if lin is None:
                visiting.remove(cid)
                return None
            seqs.append(list(lin))
        visiting.remove(cid)
        seqs.append(list(parents))
        result = [cid]
        while True:
            seqs = [s for s in seqs if s]
            if not seqs:
                memo[cid] = tuple(result[1:])
                return result
            head: str | None = None
            for seq in seqs:
                cand = seq[0]
                if not any(cand in other[1:] for other in seqs):
                    head = cand
                    break
            if head is None:
                return None
            result.append(head)
            for seq in seqs:
                if seq[0] == head:
                    seq.pop(0)

    ancestors: dict[str, tuple[str, ...]] = {}
    for cid in class_parents:
        lin = _c3(cid, set())
        ancestors[cid] = tuple(lin[1:]) if lin is not None else _dfs_fallback(cid)
    return ancestors


class WorklistFixpointSolver:
    """A reactive worklist-based fixed-point propagation/solver."""

    def __init__(self, resolver: "TypeResolver"):
        self.resolver = resolver
        self.queue_list = deque()
        self.in_queue = set()
        self.deps = {}  # Map (nid, var_name) -> set of (dep_nid, dep_var_name)

        self._build_dependencies()
        self._initialize_worklist()

    def _build_dependencies(self) -> None:
        for nid, ndata in self.resolver.G.nodes(data=True):
            if ndata.get("type") == "file":
                continue
            local_bindings = ndata.get("local_bindings", {})
            for var_name, bound_name in local_bindings.items():
                if (
                    not isinstance(bound_name, str)
                    or bound_name in self.resolver.node_ids
                ):
                    continue

                callee_clean = bound_name.replace("::", ".")
                parts = [p.strip() for p in callee_clean.split(".") if p.strip()]
                if parts:
                    main_symbol = parts[0]
                    if main_symbol in local_bindings and main_symbol != var_name:
                        self.add_dependency(nid, main_symbol, nid, var_name)
                    elif main_symbol != var_name:
                        # Wire closure dependencies on enclosing function variables
                        cur = self.resolver.parent_of.get(nid)
                        seen: set[str] = {nid}
                        while cur and cur not in seen and cur in self.resolver.G.nodes:
                            seen.add(cur)
                            cur_data = self.resolver.G.nodes[cur]
                            if cur_data.get("type") not in ("function", "method"):
                                break
                            if main_symbol in cur_data.get("local_bindings", {}):
                                self.add_dependency(cur, main_symbol, nid, var_name)
                                break
                            cur = self.resolver.parent_of.get(cur)

    def add_dependency(
        self, src_nid: str, src_var: str, tgt_nid: str, tgt_var: str
    ) -> None:
        self.deps.setdefault((src_nid, src_var), set()).add((tgt_nid, tgt_var))

    def _initialize_worklist(self) -> None:
        for nid, ndata in self.resolver.G.nodes(data=True):
            if ndata.get("type") == "file":
                continue
            local_bindings = ndata.get("local_bindings", {})
            for var_name in local_bindings:
                self.push(nid, var_name)

    def push(self, nid: str, var_name: str) -> None:
        key = (nid, var_name)
        if key not in self.in_queue:
            self.queue_list.append(key)
            self.in_queue.add(key)

    def solve(self) -> None:
        iteration_counts: dict[tuple[str, str], int] = {}
        max_iterations_per_var = 10
        while self.queue_list:
            nid, var_name = self.queue_list.popleft()
            self.in_queue.remove((nid, var_name))

            key = (nid, var_name)
            count = iteration_counts.get(key, 0)
            if count >= max_iterations_per_var:
                continue
            iteration_counts[key] = count + 1

            ndata = self.resolver.G.nodes[nid]
            local_bindings = ndata.get("local_bindings", {})
            if var_name not in local_bindings:
                continue

            bound_name = local_bindings[var_name]
            if not isinstance(bound_name, str):
                continue
            # Already a concrete graph node id — still normalize constructor forms
            if bound_name in self.resolver.node_ids:
                continue

            new_target_type = self._evaluate_variable(nid, var_name, bound_name)
            if new_target_type and new_target_type != bound_name:
                local_bindings[var_name] = new_target_type
                dependents = self.deps.get((nid, var_name), set())
                for dep_nid, dep_var in dependents:
                    self.push(dep_nid, dep_var)

    def _evaluate_variable(
        self, nid: str, var_name: str, bound_name: str
    ) -> str | None:
        ndata = self.resolver.G.nodes[nid]
        local_bindings = ndata.get("local_bindings", {})
        if bound_name in local_bindings:
            resolved_val = local_bindings[bound_name]
            if resolved_val in self.resolver.node_ids:
                return resolved_val
            return None

        # Constructor / call sugar: "Client()" → resolve "Client"
        probe = bound_name.strip()
        if probe.endswith("()"):
            probe = probe[:-2].strip()
        if "[" in probe:
            probe = probe.split("[", 1)[0].strip()

        # If the binding already names a class-like node by id or label, use it
        if probe in self.resolver.node_ids:
            return probe
        label_hits = self.resolver.global_symbol_map.get(probe, [])
        class_hits = [
            hid
            for hid in label_hits
            if self.resolver.G.nodes[hid].get("type")
            in ("class", "struct", "interface", "enum")
        ]
        if len(class_hits) == 1:
            return class_hits[0]

        resolved_symbol_id = self.resolver.resolve_symbol(nid, bound_name)
        if not resolved_symbol_id:
            resolved_symbol_id = self.resolver.resolve_symbol(nid, probe)
        if not resolved_symbol_id or resolved_symbol_id not in self.resolver.node_ids:
            return None

        resolved_node = self.resolver.G.nodes[resolved_symbol_id]
        r_type = resolved_node.get("type")

        source_file = self.resolver.G.nodes[nid].get("source_file")
        strategy = self.resolver.file_strategies.get(
            source_file, get_strategy_for_file(source_file)
        )
        custom_type = strategy.compute_transfer_type(r_type, resolved_symbol_id)
        if custom_type:
            if custom_type in self.resolver.node_ids:
                return custom_type
            resolved_custom = self.resolver.resolve_symbol(
                resolved_symbol_id, custom_type
            )
            if resolved_custom and resolved_custom in self.resolver.node_ids:
                return resolved_custom
            return custom_type

        if r_type in ("function", "method"):
            ret_type = self.resolver.return_types.get(resolved_symbol_id)
            if ret_type:
                func_source = resolved_node.get("source_file")
                if func_source and func_source in self.resolver.scopes:
                    resolved_type_id = self.resolver.scopes[
                        func_source
                    ].declared_symbols.get(ret_type)
                    if resolved_type_id:
                        return resolved_type_id
                    # Also try short name after generics / path
                    short = ret_type.rsplit(".", 1)[-1].split("[", 1)[0]
                    resolved_type_id = self.resolver.scopes[
                        func_source
                    ].declared_symbols.get(short)
                    if resolved_type_id:
                        return resolved_type_id
                resolved_type_id = self.resolver.resolve_symbol(
                    resolved_symbol_id, ret_type
                )
                if resolved_type_id:
                    return resolved_type_id
                return ret_type

        elif r_type in ("class", "struct", "interface", "enum"):
            return resolved_symbol_id

        return None


class TypeResolver:
    def __init__(
        self,
        G: nx.DiGraph,
        extractions: list[ExtractionResult],
        workspace_dir: Path,
    ):
        self.G = G
        self.extractions = extractions
        self.workspace_dir = workspace_dir
        self.node_ids = set(G.nodes)
        self.node_ids_frozen = frozenset(self.node_ids)

        self.scopes: dict[str, FileSymbolScope] = {}
        self.file_languages: dict[str, str] = {}
        self.file_strategies: dict[str, LanguageResolverStrategy] = {}
        self.global_symbol_map: dict[str, list[str]] = {}
        self.return_types: dict[str, str] = {}

        # Fast lookup indices to eliminate O(N) full graph scans
        self.file_nodes_by_name: dict[str, list[str]] = {}
        self.file_nodes_normalized: dict[str, str] = {}
        self.class_like_symbols: dict[str, list[str]] = {}
        self.methods_by_class: dict[str, dict[str, str]] = {}
        self.dir_to_symbols: dict[str, list[str]] = {}
        self.file_to_nodes: dict[str, list[str]] = {}
        self.parent_of: dict[str, str] = {}
        self.class_ancestors: dict[str, tuple[str, ...]] = {}

        self._initialize_scopes()

        # Cache immutable proxies once to avoid per-edge re-allocations
        self.global_symbol_map_proxy = MappingProxyType(self.global_symbol_map)
        self.return_types_proxy = MappingProxyType(self.return_types)
        self.class_like_symbols_proxy = MappingProxyType(self.class_like_symbols)
        self.methods_by_class_proxy = MappingProxyType(
            {k: MappingProxyType(v) for k, v in self.methods_by_class.items()}
        )
        self.dir_to_symbols_proxy = MappingProxyType(
            {k: tuple(v) for k, v in self.dir_to_symbols.items()}
        )
        self.file_to_nodes_proxy = MappingProxyType(
            {k: tuple(v) for k, v in self.file_to_nodes.items()}
        )
        self.parent_of_proxy = MappingProxyType(self.parent_of)
        self.class_ancestors_proxy = MappingProxyType(self.class_ancestors)

    def _initialize_scopes(self) -> None:
        # Detect languages and load strategies
        for nid, data in self.G.nodes(data=True):
            if data.get("type") == "file":
                strategy = get_strategy_for_file(nid)
                self.file_strategies[nid] = strategy
                self.file_languages[nid] = strategy.name
                self.scopes[nid] = FileSymbolScope(nid, strategy.name)

        # Build containment parent map from contains edges before indexing methods
        for ext in self.extractions:
            for edge in ext.edges:
                if (
                    edge.relation == "contains"
                    and edge.source in self.node_ids
                    and edge.target in self.node_ids
                ):
                    self.parent_of[edge.target] = edge.source

        _class_like_types = (
            "class",
            "struct",
            "interface",
            "enum",
            "trait",
            "protocol",
        )

        # Populate declared, global symbols, return types and lookup indices
        for nid, data in self.G.nodes(data=True):
            sf = data.get("source_file")
            ntype = data.get("type")
            label = data.get("label")

            if ntype == "file":
                fname = Path(nid).name
                self.file_nodes_by_name.setdefault(fname, []).append(nid)
                norm_nid = nid.replace("\\", "/")
                self.file_nodes_normalized[norm_nid] = nid
            else:
                if sf:
                    self.file_to_nodes.setdefault(sf, []).append(nid)
                    dir_str = str(Path(sf).parent)
                    self.dir_to_symbols.setdefault(dir_str, []).append(nid)

                if label:
                    self.global_symbol_map.setdefault(label, []).append(nid)
                    if ntype in ("class", "struct", "interface", "enum"):
                        self.class_like_symbols.setdefault(label, []).append(nid)

                if sf and label and sf in self.scopes:
                    self.scopes[sf].declared_symbols[label] = nid

                if ntype in ("function", "method"):
                    parent_nid = self.parent_of.get(nid)
                    if parent_nid is None and "." in nid:
                        parent_nid = nid.rsplit(".", 1)[0]
                    if (
                        parent_nid
                        and label
                        and (
                            ntype == "method"
                            or (
                                parent_nid in self.G.nodes
                                and self.G.nodes[parent_nid].get("type")
                                in _class_like_types
                            )
                        )
                    ):
                        self.methods_by_class.setdefault(parent_nid, {})[label] = nid

                    if sf:
                        strategy = self.file_strategies.get(
                            sf, get_strategy_for_file(sf)
                        )
                        sig = data.get("signature", "")
                        ret = strategy.extract_return_type(sig)
                        if ret:
                            self.return_types[nid] = ret

        # Populate imports
        for ext in self.extractions:
            file_node = next((n for n in ext.nodes if n.type == "file"), None)
            if not file_node:
                continue
            file_id = file_node.id
            if file_id not in self.scopes:
                continue
            strategy = self.file_strategies.get(file_id, get_strategy_for_file(file_id))

            for edge in ext.edges:
                if edge.relation == "imports":
                    target_file_id = self.resolve_import_to_file_node(
                        file_id, edge.target
                    )
                    if target_file_id:
                        if strategy.should_treat_import_as_wildcard(
                            target_file_id, edge.import_map or {}
                        ):
                            self.scopes[file_id].wildcard_imports.append(target_file_id)

                        if edge.import_map:
                            for local_name, original_name in edge.import_map.items():
                                if original_name == "*":
                                    self.scopes[file_id].wildcard_imports.append(
                                        target_file_id
                                    )
                                else:
                                    self.scopes[file_id].imported_symbols[
                                        local_name
                                    ] = (
                                        target_file_id,
                                        original_name,
                                    )
                        else:
                            stem = Path(target_file_id).stem
                            self.scopes[file_id].imported_symbols[stem] = (
                                target_file_id,
                                stem,
                            )

        # Precompute flattened MRO ancestor tuples from inherits/implements edges
        raw_parents: dict[str, list[str]] = {}
        for ext in self.extractions:
            for edge in ext.edges:
                if edge.relation not in ("inherits", "implements"):
                    continue
                src_id = self._resolve_source_class_id(edge.source)
                if not src_id:
                    continue
                src_file = self.G.nodes[src_id].get("source_file", "")
                scope = self.scopes.get(src_file)
                if scope is None:
                    continue
                strategy = self.file_strategies.get(
                    src_file, get_strategy_for_file(src_file)
                )
                parent_id = _lookup_class_id(
                    edge.target,
                    source_file=src_file,
                    scope=scope,
                    node_ids=self.node_ids_frozen,
                    graph_nodes=self.G.nodes,
                    strategy=strategy,
                    class_like_symbols=self.class_like_symbols,
                )
                if parent_id and parent_id != src_id:
                    plist = raw_parents.setdefault(src_id, [])
                    if parent_id not in plist:
                        plist.append(parent_id)

        self.class_ancestors = _compute_class_ancestors(
            {cid: tuple(parents) for cid, parents in raw_parents.items()}
        )

    def _resolve_source_class_id(self, src: str) -> str | None:
        """Resolve an edge source ID, normalizing cross-file extension/impl owners to primary types."""
        if src in self.node_ids:
            return src
        if "::" not in src:
            return None
        src_file, short_type = src.split("::", 1)
        scope = self.scopes.get(src_file)
        if scope is None:
            return None
        strategy = self.file_strategies.get(src_file, get_strategy_for_file(src_file))
        return _lookup_class_id(
            short_type,
            source_file=src_file,
            scope=scope,
            node_ids=self.node_ids_frozen,
            graph_nodes=self.G.nodes,
            strategy=strategy,
            class_like_symbols=self.class_like_symbols,
        )

    def resolve_import_to_file_node(self, source_file: str, target: str) -> str | None:
        strategy = self.file_strategies.get(
            source_file, get_strategy_for_file(source_file)
        )
        is_path_target = strategy.is_path_target(target)

        if is_path_target:
            source_dir = (Path(self.workspace_dir) / Path(source_file)).parent
            try:
                resolved_path = (source_dir / target).resolve()
                rel_path = str(resolved_path.relative_to(self.workspace_dir))
                if rel_path in self.node_ids:
                    return rel_path
                for suff in strategy.import_search_suffixes:
                    check_path = rel_path + suff
                    if check_path in self.node_ids:
                        return check_path
            except (OSError, ValueError):
                logger.debug(
                    "Could not resolve relative import target %s from %s",
                    target,
                    source_file,
                )

            target_name = Path(target).name
            hits = self.file_nodes_by_name.get(target_name)
            if hits:
                return hits[0]
            return None

        # Non-path targets (e.g. dot/colon namespaces or package imports)
        candidates = strategy.get_import_path_candidates(target)
        for cand in candidates:
            if cand in self.node_ids:
                return cand

            cand_normalized = cand.replace("\\", "/")
            if cand_normalized in self.file_nodes_normalized:
                return self.file_nodes_normalized[cand_normalized]

            suffix_slash = "/" + cand_normalized
            suffix_bslash = "\\" + cand_normalized
            for norm_nid, orig_nid in self.file_nodes_normalized.items():
                if norm_nid.endswith((suffix_slash, suffix_bslash)):
                    return orig_nid

        return None

    def resolve_symbol(
        self,
        caller_id: str,
        callee_name: str,
        chain: list[ResolverFn] | None = None,
    ) -> str | None:
        """
        Resolve a callee symbol reference to a graph node ID.

        All resolution logic is delegated to the resolver chain
        (``DEFAULT_RESOLVER_CHAIN`` by default).  An alternative chain can
        be injected via the ``chain`` parameter — useful for testing
        individual steps or adding language-specific steps.

        Returns the resolved node ID, or ``None`` if resolution fails.
        """
        caller_data = self.G.nodes.get(caller_id)
        if not caller_data:
            return None

        source_file = caller_data["source_file"]
        scope = self.scopes.get(source_file)
        if not scope:
            return None

        strategy = self.file_strategies.get(
            source_file, get_strategy_for_file(source_file)
        )
        callee_clean = callee_name.replace("::", ".")
        parts_list = [p.strip() for p in callee_clean.split(".") if p.strip()]
        if not parts_list:
            return None

        ctx = ResolutionContext(
            caller_id=caller_id,
            source_file=source_file,
            callee_name=callee_name,
            parts=tuple(parts_list),
            main_symbol=parts_list[0],
            rest_of_callee=callee_clean.split(".", 1)[1] if len(parts_list) > 1 else "",
            strategy=strategy,
            scope=scope,
            local_bindings=MappingProxyType(caller_data.get("local_bindings", {})),
            node_ids=self.node_ids_frozen,
            graph_nodes=self.G.nodes,
            global_symbol_map=self.global_symbol_map_proxy,
            return_types=self.return_types_proxy,
            class_like_symbols=self.class_like_symbols_proxy,
            methods_by_class=self.methods_by_class_proxy,
            dir_to_symbols=self.dir_to_symbols_proxy,
            file_to_nodes=self.file_to_nodes_proxy,
            class_ancestors=self.class_ancestors_proxy,
            parent_of=self.parent_of_proxy,
        )

        resolver_chain = (
            chain
            if chain is not None
            else strategy.extend_resolver_chain(DEFAULT_RESOLVER_CHAIN)
        )
        for fn in resolver_chain:
            result = fn(ctx)
            if isinstance(result, _StopResolution):
                return None
            if result is not None:
                return result
        return None

    def _has_lexical_local_binding(self, nid: str, name: str) -> bool:
        cur: str | None = nid
        seen: set[str] = set()
        while cur and cur not in seen and cur in self.G.nodes:
            seen.add(cur)
            ndata = self.G.nodes[cur]
            if cur != nid and ndata.get("type") not in ("function", "method"):
                break
            if name in ndata.get("local_bindings", {}):
                return True
            cur = self.parent_of.get(cur)
        return False

    def propagate_types(self) -> None:
        solver = WorklistFixpointSolver(self)
        solver.solve()

    def resolve_all_edges(self):
        from codegraph_gen.analyzer import ResolutionStats
        from codegraph_gen.resolution_classify import (
            classify_edge_attempt,
            empty_category_stats,
        )

        stats = ResolutionStats(by_category=empty_category_stats())
        max_samples = 40
        unresolved_counts: Counter[tuple[str, str, str, str]] = Counter()
        internal_attr_keys: set[tuple[str, str, str, str]] = set()

        def _bump(relation: str, key: str) -> None:
            bucket = stats.by_relation.setdefault(
                relation, {"attempted": 0, "resolved": 0, "unresolved": 0}
            )
            bucket[key] = bucket.get(key, 0) + 1

        def _bump_category(category: str, key: str) -> None:
            bucket = stats.by_category.setdefault(
                category, {"attempted": 0, "resolved": 0, "unresolved": 0}
            )
            bucket[key] = bucket.get(key, 0) + 1

        for ext in self.extractions:
            for edge in ext.edges:
                src = edge.source
                tgt = edge.target
                rel = edge.relation

                if src == tgt:
                    continue
                if src not in self.node_ids:
                    if rel in ("inherits", "implements"):
                        normalized_src = self._resolve_source_class_id(src)
                        if not normalized_src or normalized_src == tgt:
                            continue
                        src = normalized_src
                    else:
                        continue

                # Speculative non-call member references: connect if internal, stay silent if external
                if rel == "references":
                    head = tgt.replace("::", ".").split(".", 1)[0].strip()
                    ref_chain = (
                        _LOWERCASE_REF_CHAIN
                        if head
                        and head not in ("self", "this", "cls")
                        and not head[0].isupper()
                        else None
                    )
                    resolved_tgt = self.resolve_symbol(src, tgt, chain=ref_chain)
                    if (
                        resolved_tgt
                        and resolved_tgt in self.node_ids
                        and resolved_tgt != src
                    ):
                        self.G.add_edge(src, resolved_tgt, relation="calls")
                    continue

                # contains targets are usually already absolute IDs; still track quality
                resolved_tgt = None
                strategy = None
                src_file = self.G.nodes[src].get("source_file", src)

                if rel == "contains":
                    if tgt in self.node_ids:
                        resolved_tgt = tgt
                elif rel == "imports":
                    strategy = self.file_strategies.get(
                        src_file, get_strategy_for_file(src_file)
                    )
                    resolved_tgt = self.resolve_import_to_file_node(src_file, tgt)
                elif rel in ("inherits", "implements"):
                    strategy = self.file_strategies.get(
                        src_file, get_strategy_for_file(src_file)
                    )
                    scope = self.scopes.get(src_file)
                    if scope is not None:
                        resolved_tgt = _lookup_class_id(
                            tgt,
                            source_file=src_file,
                            scope=scope,
                            node_ids=self.node_ids_frozen,
                            graph_nodes=self.G.nodes,
                            strategy=strategy,
                            class_like_symbols=self.class_like_symbols_proxy,
                        )
                    if not resolved_tgt:
                        resolved_tgt = self.resolve_symbol(src, tgt)
                elif rel == "calls":
                    strategy = self.file_strategies.get(
                        src_file, get_strategy_for_file(src_file)
                    )
                    resolved_tgt = self.resolve_symbol(src, tgt)
                else:
                    # Unknown relation — skip stats
                    continue

                ok = bool(resolved_tgt and resolved_tgt in self.node_ids)
                caller_bindings = self.G.nodes[src].get("local_bindings", {})
                is_local = self._has_lexical_local_binding(src, tgt)
                category = classify_edge_attempt(
                    relation=rel,
                    target=tgt,
                    resolved=ok,
                    global_symbol_map=self.global_symbol_map,
                    strategy=strategy,
                    is_local_binding=is_local,
                )

                stats.attempted += 1
                _bump(rel, "attempted")
                _bump_category(category, "attempted")

                if ok:
                    stats.resolved += 1
                    _bump(rel, "resolved")
                    _bump_category(category, "resolved")
                    if rel == "imports":
                        self.G.add_edge(src, resolved_tgt, relation=rel, raw_target=tgt)
                    else:
                        self.G.add_edge(src, resolved_tgt, relation=rel)
                else:
                    stats.unresolved += 1
                    _bump(rel, "unresolved")
                    _bump_category(category, "unresolved")
                    key = (category, rel, src, tgt)
                    unresolved_counts[key] += 1
                    if category == "attribute" and key not in internal_attr_keys:
                        head = tgt.replace("::", ".").split(".", 1)[0].strip()
                        if head in ("self", "cls", "this"):
                            internal_attr_keys.add(key)
                        elif head in caller_bindings:
                            bound = caller_bindings[head].rsplit(".", 1)[-1]
                            if bound in self.class_like_symbols:
                                internal_attr_keys.add(key)

        # Build deduplicated, category-balanced unresolved samples (prioritizing
        # internal misses and internal-receiver attribute misses).
        category_order = ("internal", "attribute", "external", "builtin")
        per_category_cap = {
            "internal": 20,
            "attribute": 12,
            "external": 8,
            "builtin": 8,
        }
        by_cat_keys: dict[str, list[tuple[str, str, str, str]]] = {
            c: [] for c in category_order
        }
        for key in unresolved_counts:
            by_cat_keys.setdefault(key[0], []).append(key)

        for cat in category_order:
            keys = by_cat_keys[cat]
            keys.sort(
                key=lambda k: (
                    0 if k in internal_attr_keys else 1,
                    -unresolved_counts[k],
                    k[2],
                    k[3],
                )
            )
            per_source: Counter[str] = Counter()
            added_in_cat = 0
            for key in keys:
                if (
                    len(stats.unresolved_samples) >= max_samples
                    or added_in_cat >= per_category_cap[cat]
                ):
                    break
                cat_name, rel_name, src_id, tgt_name = key
                if cat != "internal" and per_source[src_id] >= 3:
                    continue
                stats.unresolved_samples.append(
                    {
                        "source": src_id,
                        "target": tgt_name,
                        "relation": rel_name,
                        "category": cat_name,
                        "count": unresolved_counts[key],
                    }
                )
                per_source[src_id] += 1
                added_in_cat += 1

        self.G.graph["resolution_stats"] = stats
        logger.info(
            "Edge resolution: %s/%s resolved (%.1f%%); "
            "internal %s/%s (%.1f%%), external_unres=%s, builtin_unres=%s, "
            "attribute_unres=%s",
            stats.resolved,
            stats.attempted,
            100.0 * stats.resolve_rate,
            stats.internal_resolved,
            stats.internal_attempted,
            100.0 * stats.internal_resolve_rate,
            stats.category_unresolved("external"),
            stats.category_unresolved("builtin"),
            stats.category_unresolved("attribute"),
        )
        return stats
