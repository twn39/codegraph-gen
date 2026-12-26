"""
resolver_steps.py
=================
Pure, stateless resolver functions implementing each step of the symbol
resolution fallback chain.

Each function has the same signature::

    def resolve_xxx(ctx: ResolutionContext) -> str | _StopResolution | None

Return semantics
----------------
- ``str``             — a graph node ID was found; resolution succeeds.
- ``None``            — this step cannot handle the symbol; try the next step.
- ``STOP`` sentinel   — resolution has definitively failed; abort the chain
                        (even if later steps might produce a guess).

The default chain is exported as ``DEFAULT_RESOLVER_CHAIN``, an ordered
list of callables.  It replaces the 9-step ``if/elif/return`` sequence
that was previously embedded inside ``TypeResolver.resolve_symbol()``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from codegraph_gen.paths_util import is_test_path
from codegraph_gen.resolver_context import STOP, ResolutionContext, _StopResolution
from codegraph_gen.resolver_strategy import (
    are_languages_compatible,
    get_language_family,
)

logger = logging.getLogger(__name__)

# Type alias for a single resolution step
ResolverFn = Callable[[ResolutionContext], "str | _StopResolution | None"]

_CLASS_LIKE_TYPES: tuple[str, ...] = (
    "class",
    "struct",
    "interface",
    "enum",
    "trait",
    "protocol",
)


def _iter_enclosing_scopes(
    caller_id: str,
    parent_of,
    graph_nodes,
):
    """Yield caller_id and each enclosing non-file lexical scope via parent_of."""
    cur: str | None = caller_id
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        if cur in graph_nodes and graph_nodes[cur].get("type") == "file":
            break
        yield cur
        nxt = parent_of.get(cur) if parent_of else None
        if nxt is None and "::" in cur:
            file_part, sym_part = cur.split("::", 1)
            if "." in sym_part:
                nxt = f"{file_part}::{sym_part.rsplit('.', 1)[0]}"
        cur = nxt


def _find_enclosing_class_id(
    caller_id: str,
    parent_of,
    graph_nodes,
) -> str | None:
    """Locate the nearest enclosing class-like node ID for caller_id."""
    for scope_id in _iter_enclosing_scopes(caller_id, parent_of, graph_nodes):
        if (
            scope_id in graph_nodes
            and graph_nodes[scope_id].get("type") in _CLASS_LIKE_TYPES
        ):
            return scope_id
    # Sparse fallback for unit tests constructed without graph_nodes metadata
    if "::" in caller_id:
        file_part, sym_part = caller_id.split("::", 1)
        if "." in sym_part:
            return f"{file_part}::{sym_part.rsplit('.', 1)[0]}"
    return None


def _has_class_field(
    class_id: str,
    member: str,
    graph_nodes,
    class_ancestors=None,
) -> bool:
    """Return True if *member* is declared in *class_id* or any MRO ancestor's local_bindings."""
    ancestors = class_ancestors.get(class_id, ()) if class_ancestors else ()
    for cid in (class_id, *ancestors):
        if cid in graph_nodes and member in graph_nodes[cid].get("local_bindings", {}):
            return True
    return False


def _lookup_lexical_binding(ctx: ResolutionContext) -> str | None:
    """Look up ctx.main_symbol in caller's local_bindings, enclosing closures, or enclosing class fields."""
    if ctx.main_symbol in ctx.local_bindings:
        return ctx.local_bindings[ctx.main_symbol]
    for scope_id in _iter_enclosing_scopes(
        ctx.caller_id, ctx.parent_of, ctx.graph_nodes
    ):
        if scope_id == ctx.caller_id:
            continue
        if scope_id not in ctx.graph_nodes:
            break
        sdata = ctx.graph_nodes[scope_id]
        if sdata.get("type") not in ("function", "method"):
            break
        bindings = sdata.get("local_bindings", {})
        if ctx.main_symbol in bindings:
            return bindings[ctx.main_symbol]

    # Fall back to enclosing class (including cross-file extension/impl primary type) & MRO fields
    enclosing_class_id = _resolve_enclosing_class_id(ctx)
    if enclosing_class_id and enclosing_class_id in ctx.graph_nodes:
        class_ancestors = getattr(ctx, "class_ancestors", None)
        ancestors = (
            class_ancestors.get(enclosing_class_id, ()) if class_ancestors else ()
        )
        for cid in (enclosing_class_id, *ancestors):
            if cid not in ctx.graph_nodes:
                continue
            bindings = ctx.graph_nodes[cid].get("local_bindings", {})
            if ctx.main_symbol in bindings:
                return bindings[ctx.main_symbol]
    return None


# ---------------------------------------------------------------------------
# Step 1 — Builtin / Stdlib guard
# ---------------------------------------------------------------------------


def guard_builtin(ctx: ResolutionContext) -> str | _StopResolution | None:
    """
    Reject symbols that are builtins or stdlib identifiers for the caller's
    language.  Returns ``STOP`` immediately to prevent any further guessing.
    """
    if ctx.strategy.is_builtin(ctx.main_symbol):
        return STOP
    return None


# ---------------------------------------------------------------------------
# Step 2 — Local binding (typed variable)
# ---------------------------------------------------------------------------


def resolve_local_binding(ctx: ResolutionContext) -> str | _StopResolution | None:
    """
    Resolve ``foo.bar()`` where ``foo`` is a typed local variable in the caller
    or an enclosing function closure.

    If ``foo`` is bound:
    - If ``len(ctx.parts) <= 1``, this is a direct invocation of a local variable or
      parameter (e.g. ``callback()``, ``get_text(node)``). Lexical scope shadows any
      outer or global symbol, so return STOP immediately to prevent fallback guessing.
    - If ``len(ctx.parts) > 1``, resolve the member access on the receiver class.
      If the class or member cannot be located, return STOP to prevent global fallback.
    """
    receiver_type = _lookup_lexical_binding(ctx)
    if receiver_type is None:
        return None

    if len(ctx.parts) <= 1:
        # Direct call to a local variable or parameter shadows outer scope
        return STOP

    result = _resolve_local_binding_impl(ctx, receiver_type=receiver_type)
    # Explicit short-circuit: typed var was found but class is unresolvable
    return result if result else STOP


def _normalize_type_name(type_name: str) -> str:
    """Strip constructor call syntax and generic noise from a binding type."""
    name = type_name.strip()
    if name.endswith("()"):
        name = name[:-2].strip()
    # Drop simple generic args: List[Foo] → keep as-is for id lookup; Foo[T] → Foo
    if "[" in name:
        name = name.split("[", 1)[0].strip()
    # Prefer trailing segment: pkg.mod.Client → Client for label search
    if "." in name and name not in ("",):
        # Keep full string for node-id match first; callers try both
        pass
    return name


def _lookup_class_id(
    receiver_type: str,
    *,
    source_file: str,
    scope,
    node_ids,
    graph_nodes,
    strategy,
    class_like_symbols=None,
) -> str | None:
    """Resolve a type name / node id to a class-like graph node id."""
    candidates = [receiver_type, _normalize_type_name(receiver_type)]
    short = _normalize_type_name(receiver_type).rsplit(".", 1)[-1]
    if short not in candidates:
        candidates.append(short)

    for cand in candidates:
        if cand in node_ids:
            return cand
        file_local = f"{source_file}::{cand}"
        if file_local in node_ids:
            return file_local

    for cand in candidates:
        if cand in scope.imported_symbols:
            target_file_id, original_name = scope.imported_symbols[cand]
            class_id = f"{target_file_id}::{original_name}"
            if class_id in node_ids:
                return class_id

    caller_dir = Path(source_file).parent
    for cand in candidates:
        if class_like_symbols is not None and cand in class_like_symbols:
            raw_nids = class_like_symbols[cand]
        else:
            raw_nids = [
                nid
                for nid in node_ids
                if nid in graph_nodes
                and graph_nodes[nid].get("type")
                in ("class", "struct", "interface", "enum")
                and graph_nodes[nid].get("label") == cand
            ]

        same_lang_nids = [
            nid
            for nid in raw_nids
            if nid in graph_nodes
            and are_languages_compatible(
                source_file, graph_nodes[nid].get("source_file", "")
            )
        ]
        matched_nids = same_lang_nids or [
            nid for nid in raw_nids if nid in graph_nodes
        ]

        if strategy.has_package_sibling_scope():
            for nid in matched_nids:
                node_file = graph_nodes[nid].get("source_file", "")
                if node_file and Path(node_file).parent == caller_dir:
                    return nid

        if matched_nids:
            return matched_nids[0]

    return None


def _find_method_on_class(
    resolved_class_id: str,
    method_name: str,
    rest_of_callee: str,
    *,
    node_ids,
    graph_nodes,
    receiver_type: str,
    global_symbol_map=None,
    methods_by_class=None,
    class_ancestors=None,
) -> str | None:
    """Locate a method/function node belonging to *resolved_class_id* or its MRO ancestors."""
    ancestors = class_ancestors.get(resolved_class_id, ()) if class_ancestors else ()
    for cid in (resolved_class_id, *ancestors):
        for candidate in (
            f"{cid}.{rest_of_callee}",
            f"{cid}.{method_name}",
        ):
            if candidate in node_ids:
                return candidate

        if methods_by_class and cid in methods_by_class:
            method_id = methods_by_class[cid].get(method_name)
            if method_id:
                return method_id

    if resolved_class_id not in graph_nodes:
        return None

    class_label = graph_nodes[resolved_class_id].get("label", "")
    type_norm = _normalize_type_name(receiver_type)
    short_type = type_norm.rsplit(".", 1)[-1]

    # Search candidates matching method_name from global_symbol_map (O(1) label index),
    # avoiding O(N) full graph scans!
    candidate_nids = (
        global_symbol_map.get(method_name, ())
        if global_symbol_map is not None
        else node_ids
    )

    for nid in candidate_nids:
        if nid not in graph_nodes:
            continue
        ndata = graph_nodes[nid]
        if ndata.get("type") not in ("method", "function"):
            continue
        if ndata.get("label") != method_name:
            continue
        parent_class_part = nid.rsplit(".", 1)[0] if "." in nid else ""
        if parent_class_part == resolved_class_id:
            return nid
        parent_class_name = (
            parent_class_part.rsplit("::", 1)[-1]
            if "::" in parent_class_part
            else parent_class_part
        )
        if parent_class_name in {class_label, type_norm, short_type, receiver_type}:
            return nid
        if parent_class_name.endswith((f".{short_type}", f".{class_label}")):
            return nid
    return None


def _strip_call_segment(segment: str) -> str:
    """Normalize ``inner()`` / ``inner(x)`` segments to the bare name."""
    name = segment.strip()
    if "(" in name:
        name = name.split("(", 1)[0].strip()
    return name


def _transfer_return_type(
    method_id: str,
    ctx: ResolutionContext,
) -> str | None:
    """Map a method/function node to its return type class id when known."""
    ret_name = None
    if ctx.return_types:
        ret_name = ctx.return_types.get(method_id)
    if not ret_name:
        # Fall back to signature extraction via graph node fields is not available
        # here; TypeResolver pre-fills return_types for all methods.
        return None
    # Fluent pattern: return Self / self keeps current class
    if ret_name in ("Self", "self"):
        if "." in method_id:
            parent_class = method_id.rsplit(".", 1)[0]
            if parent_class in ctx.node_ids:
                return parent_class
        parent_id = ctx.graph_nodes[method_id].get("parent_id")
        if parent_id and parent_id in ctx.node_ids:
            return parent_id

    return _lookup_class_id(
        ret_name,
        source_file=ctx.graph_nodes[method_id].get("source_file", ctx.source_file),
        scope=ctx.scope,
        node_ids=ctx.node_ids,
        graph_nodes=ctx.graph_nodes,
        strategy=ctx.strategy,
        class_like_symbols=getattr(ctx, "class_like_symbols", None),
    )


def _resolve_member_chain(
    start_class_id: str,
    receiver_type: str,
    segments: list[str],
    ctx: ResolutionContext,
) -> str | None:
    """Resolve a dotted member/method chain starting from *start_class_id*."""
    if not segments:
        return start_class_id

    current_class_id = start_class_id
    current_receiver_type = receiver_type
    last_method_id: str | None = None
    class_ancestors = getattr(ctx, "class_ancestors", None)

    for index, segment in enumerate(segments):
        method_name = _strip_call_segment(segment)
        if not method_name:
            return None
        method_id = _find_method_on_class(
            current_class_id,
            method_name,
            method_name,
            node_ids=ctx.node_ids,
            graph_nodes=ctx.graph_nodes,
            receiver_type=current_receiver_type,
            global_symbol_map=getattr(ctx, "global_symbol_map", None),
            methods_by_class=getattr(ctx, "methods_by_class", None),
            class_ancestors=class_ancestors,
        )
        if not method_id:
            # 1-hop field / attribute projection across current class & MRO ancestors
            ancestors = (
                class_ancestors.get(current_class_id, ()) if class_ancestors else ()
            )
            projected = False
            for cid in (current_class_id, *ancestors):
                if cid not in ctx.graph_nodes:
                    continue
                class_fields = ctx.graph_nodes[cid].get("local_bindings", {})
                if method_name in class_fields:
                    field_type = class_fields[method_name]
                    next_class = _lookup_class_id(
                        field_type,
                        source_file=ctx.graph_nodes[cid].get(
                            "source_file", ctx.source_file
                        ),
                        scope=ctx.scope,
                        node_ids=ctx.node_ids,
                        graph_nodes=ctx.graph_nodes,
                        strategy=ctx.strategy,
                        class_like_symbols=getattr(ctx, "class_like_symbols", None),
                    )
                    if next_class:
                        current_class_id = next_class
                        current_receiver_type = (
                            ctx.graph_nodes[next_class].get("label", next_class)
                            if next_class in ctx.graph_nodes
                            else next_class
                        )
                        projected = True
                        break
            if projected:
                continue
            return last_method_id if index == 0 else None
        last_method_id = method_id
        is_last = index == len(segments) - 1
        if is_last:
            return method_id
        # Intermediate call/attribute: advance receiver via declared return type
        next_class = _transfer_return_type(method_id, ctx)
        if not next_class:
            return None
        current_class_id = next_class
        current_receiver_type = (
            ctx.graph_nodes[next_class].get("label", next_class)
            if next_class in ctx.graph_nodes
            else next_class
        )

    return last_method_id


def _resolve_local_binding_impl(
    ctx: ResolutionContext,
    *,
    receiver_type: str | None = None,
) -> str | None:
    """Resolve ``foo.bar`` / ``foo.bar().baz()`` chains via typed locals + return types."""
    bound_type = (
        receiver_type
        if receiver_type is not None
        else ctx.local_bindings[ctx.main_symbol]
    )
    resolved_class_id = _lookup_class_id(
        bound_type,
        source_file=ctx.source_file,
        scope=ctx.scope,
        node_ids=ctx.node_ids,
        graph_nodes=ctx.graph_nodes,
        strategy=ctx.strategy,
        class_like_symbols=getattr(ctx, "class_like_symbols", None),
    )
    if not resolved_class_id:
        return None

    return _resolve_member_chain(
        resolved_class_id,
        bound_type,
        list(ctx.parts[1:]),
        ctx,
    )


# ---------------------------------------------------------------------------
# Step 3 — self / this / cls reference
# ---------------------------------------------------------------------------


def _resolve_enclosing_class_id(ctx: ResolutionContext) -> str | None:
    """Resolve the caller's enclosing class ID, including cross-file extension/impl methods."""
    enclosing_class_id = _find_enclosing_class_id(
        ctx.caller_id, ctx.parent_of, ctx.graph_nodes
    )
    if not enclosing_class_id:
        return None
    if not ctx.graph_nodes or enclosing_class_id in ctx.graph_nodes:
        return enclosing_class_id
    short_type = (
        enclosing_class_id.rsplit("::", 1)[-1]
        if "::" in enclosing_class_id
        else enclosing_class_id
    )
    primary = _lookup_class_id(
        short_type,
        source_file=ctx.source_file,
        scope=ctx.scope,
        node_ids=ctx.node_ids,
        graph_nodes=ctx.graph_nodes,
        strategy=ctx.strategy,
        class_like_symbols=getattr(ctx, "class_like_symbols", None),
    )
    return primary or enclosing_class_id


def resolve_self_reference(ctx: ResolutionContext) -> str | _StopResolution | None:
    """
    Resolve ``self.foo``, ``this.foo``, or ``cls.foo`` to a member on the
    enclosing class, its MRO ancestors, or a 1-hop typed instance field.

    Returns ``None`` (not ``STOP``) on failure so that later steps can still
    attempt resolution via class context or file scope.
    """
    if ctx.main_symbol not in ("self", "this", "cls") or len(ctx.parts) <= 1:
        return None

    enclosing_class_id = _resolve_enclosing_class_id(ctx)
    if not enclosing_class_id:
        return None

    receiver_type = (
        ctx.graph_nodes[enclosing_class_id].get("label", enclosing_class_id)
        if enclosing_class_id in ctx.graph_nodes
        else enclosing_class_id
    )
    resolved = _resolve_member_chain(
        enclosing_class_id,
        receiver_type,
        list(ctx.parts[1:]),
        ctx,
    )
    if (
        len(ctx.parts) == 2
        and _strip_call_segment(ctx.parts[1]) == "init"
        and (resolved is None or resolved == ctx.caller_id)
        and enclosing_class_id in ctx.node_ids
        and enclosing_class_id != ctx.caller_id
    ):
        return enclosing_class_id
    return resolved


# ---------------------------------------------------------------------------
# Step 4 — Current lexical / class context
# ---------------------------------------------------------------------------


def _resolve_member_from_method_return(
    method_id: str,
    ctx: ResolutionContext,
) -> str | None:
    if len(ctx.parts) <= 1:
        return None
    next_class = _transfer_return_type(method_id, ctx)
    if not next_class:
        return None
    next_receiver = (
        ctx.graph_nodes[next_class].get("label", next_class)
        if next_class in ctx.graph_nodes
        else next_class
    )
    return _resolve_member_chain(next_class, next_receiver, list(ctx.parts[1:]), ctx)


def resolve_current_class(ctx: ResolutionContext) -> str | _StopResolution | None:
    """
    Resolve bare references to nested helper functions or sibling/inherited
    members in enclosing lexical scopes (e.g. ``helper()`` inside a method
    or ``_worker()`` inside an enclosing function).
    """
    main_symbol = ctx.main_symbol
    rest_of_callee = ctx.rest_of_callee
    node_ids = ctx.node_ids
    class_ancestors = getattr(ctx, "class_ancestors", None)

    for scope_id in _iter_enclosing_scopes(
        ctx.caller_id, ctx.parent_of, ctx.graph_nodes
    ):
        ancestors = class_ancestors.get(scope_id, ()) if class_ancestors else ()
        for candidate_scope in (scope_id, *ancestors):
            target_candidate = f"{candidate_scope}.{main_symbol}"
            if target_candidate in node_ids:
                if rest_of_callee:
                    sub_target = f"{target_candidate}.{rest_of_callee}"
                    if sub_target in node_ids:
                        return sub_target
                    chained = _resolve_member_from_method_return(target_candidate, ctx)
                    if chained:
                        return chained
                return target_candidate

    # Cross-file extension / impl members belonging to the enclosing type
    enclosing_class_id = _resolve_enclosing_class_id(ctx)
    if enclosing_class_id and enclosing_class_id in ctx.graph_nodes:
        receiver_type = ctx.graph_nodes[enclosing_class_id].get(
            "label", enclosing_class_id
        )
        member_id = _find_method_on_class(
            enclosing_class_id,
            main_symbol,
            main_symbol,
            node_ids=node_ids,
            graph_nodes=ctx.graph_nodes,
            receiver_type=receiver_type,
            global_symbol_map=getattr(ctx, "global_symbol_map", None),
            methods_by_class=getattr(ctx, "methods_by_class", None),
            class_ancestors=class_ancestors,
        )
        if member_id:
            if rest_of_callee:
                sub_target = f"{member_id}.{rest_of_callee}"
                if sub_target in node_ids:
                    return sub_target
                chained = _resolve_member_from_method_return(member_id, ctx)
                if chained:
                    return chained
            return member_id
    return None


# ---------------------------------------------------------------------------
# Step 5 — File-level scope
# ---------------------------------------------------------------------------


def resolve_file_scope(ctx: ResolutionContext) -> str | _StopResolution | None:
    """
    Resolve symbols declared at the top level of the same file
    (e.g. module-level classes or functions).
    """
    source_file = ctx.source_file
    main_symbol = ctx.main_symbol
    rest_of_callee = ctx.rest_of_callee
    node_ids = ctx.node_ids

    file_candidate = f"{source_file}::{main_symbol}"
    if file_candidate in node_ids:
        if rest_of_callee:
            sub_target = f"{file_candidate}.{rest_of_callee}"
            if sub_target in node_ids:
                return sub_target
        return file_candidate
    return None


# ---------------------------------------------------------------------------
# Step 6 — Package / sibling scope (Go, Swift)
# ---------------------------------------------------------------------------


def resolve_package_siblings(ctx: ResolutionContext) -> str | _StopResolution | None:
    """
    Resolve symbols declared in sibling files of the same package directory.
    Only active for languages with package-level scope (Go, Swift).

    Self-guarding: returns ``None`` immediately for other languages,
    removing the need for an ``if strategy.has_package_sibling_scope()``
    check in the calling code.
    """
    if not ctx.strategy.has_package_sibling_scope():
        return None

    source_file = ctx.source_file
    main_symbol = ctx.main_symbol
    rest_of_callee = ctx.rest_of_callee
    node_ids = ctx.node_ids

    caller_dir = str(Path(source_file).parent)
    candidate_nids = ctx.dir_to_symbols.get(caller_dir, ())
    target_suffix = f"::{main_symbol}"
    for nid in candidate_nids:
        if nid.endswith(target_suffix):
            if rest_of_callee:
                sub_target = f"{nid}.{rest_of_callee}"
                if sub_target in node_ids:
                    return sub_target
            return nid
    return None


# ---------------------------------------------------------------------------
# Step 7 — Explicit imports & aliases
# ---------------------------------------------------------------------------


def resolve_explicit_imports(ctx: ResolutionContext) -> str | _StopResolution | None:
    """
    Resolve symbols that were explicitly imported in the caller's file,
    including aliased imports (e.g. ``import X as Y``, ``from A import B``).

    Self-guarding: returns ``None`` if ``main_symbol`` is not in the
    file's imported_symbols map.
    """
    scope = ctx.scope
    if ctx.main_symbol not in scope.imported_symbols:
        return None

    main_symbol = ctx.main_symbol
    rest_of_callee = ctx.rest_of_callee
    parts = ctx.parts
    node_ids = ctx.node_ids
    graph_nodes = ctx.graph_nodes

    target_file_id, original_name = scope.imported_symbols[main_symbol]
    if original_name == "*" or original_name == Path(target_file_id).stem:
        if rest_of_callee:
            target_candidate = f"{target_file_id}::{rest_of_callee}"
            if target_candidate in node_ids:
                return target_candidate
            file_candidates = ctx.file_to_nodes.get(target_file_id, ())
            leaf_suffix = f".{parts[-1]}"
            for nid in file_candidates:
                if nid.endswith(leaf_suffix):
                    return nid
        else:
            target_candidate = f"{target_file_id}::{main_symbol}"
            if target_candidate in node_ids:
                return target_candidate
            return target_file_id
    else:
        target_candidate = f"{target_file_id}::{original_name}"
        if target_candidate in node_ids:
            if rest_of_callee:
                sub_target = f"{target_candidate}.{rest_of_callee}"
                if sub_target in node_ids:
                    return sub_target
            return target_candidate

        # Re-export resolution: check if original_name is defined in a sibling module under target_file_id
        if (
            getattr(ctx, "global_symbol_map", None)
            and original_name in ctx.global_symbol_map
        ):
            target_dir = Path(target_file_id).parent
            for candidate in ctx.global_symbol_map[original_name]:
                cand_file = graph_nodes[candidate].get("source_file", "")
                if cand_file and Path(cand_file).parent == target_dir:
                    if rest_of_callee:
                        sub_target = f"{candidate}.{rest_of_callee}"
                        if sub_target in node_ids:
                            return sub_target
                    return candidate

        return target_candidate
    return None


# ---------------------------------------------------------------------------
# Step 8 — Wildcard imports
# ---------------------------------------------------------------------------


def resolve_wildcard_imports(ctx: ResolutionContext) -> str | _StopResolution | None:
    """
    Resolve symbols that may have been pulled in by a wildcard import
    (``from X import *``).
    """
    scope = ctx.scope
    main_symbol = ctx.main_symbol
    rest_of_callee = ctx.rest_of_callee
    node_ids = ctx.node_ids

    for target_file_id in scope.wildcard_imports:
        target_candidate = f"{target_file_id}::{main_symbol}"
        if target_candidate in node_ids:
            if rest_of_callee:
                sub_target = f"{target_candidate}.{rest_of_callee}"
                if sub_target in node_ids:
                    return sub_target
            return target_candidate
    return None


# ---------------------------------------------------------------------------
# Step 9 — Global symbol map fallback
# ---------------------------------------------------------------------------


def resolve_global_fallback(ctx: ResolutionContext) -> str | _StopResolution | None:
    """
    Last-resort lookup in the global symbol map (label → node IDs).

    Prefers unambiguous matches (exactly one candidate globally, or exactly
    one candidate in the same directory as the caller).

    Uses ``strategy.is_builtin()`` instead of a hardcoded cross-language
    blocklist, so it correctly rejects stdlib identifiers for every language.
    """
    main_symbol = ctx.main_symbol
    parts = ctx.parts
    source_file = ctx.source_file
    graph_nodes = ctx.graph_nodes

    # Prevent global guessing for built-ins, standard library modules, or imported symbols
    # that could not be resolved locally (i.e. external dependencies).
    if (
        ctx.strategy.is_builtin(main_symbol)
        or ctx.strategy.is_stdlib(main_symbol)
        or main_symbol in ctx.scope.imported_symbols
    ):
        return None

    caller_is_test = bool(
        is_test_path(source_file)
        or (ctx.caller_id in graph_nodes and graph_nodes[ctx.caller_id].get("is_test"))
    )

    caller_family = get_language_family(source_file)

    def _is_compatible_candidate(cand_id: str) -> bool:
        data = graph_nodes.get(cand_id)
        if not data:
            return False
        cand_file = data.get("source_file", "")
        if not are_languages_compatible(source_file, cand_file):
            ffi_target = data.get("ffi_target", "")
            if not (ffi_target and ffi_target == caller_family):
                return False
        if not caller_is_test and (data.get("is_test") or is_test_path(cand_file)):
            return False
        return True

    # Static member / metatype access on a workspace type (e.g. ImageAdjustments.default)
    if (
        len(parts) > 1
        and ctx.class_like_symbols
        and main_symbol in ctx.class_like_symbols
    ):
        type_cands = [
            c
            for c in ctx.class_like_symbols[main_symbol]
            if _is_compatible_candidate(c)
        ]
        chosen_class: str | None = None
        if len(type_cands) == 1:
            chosen_class = type_cands[0]
        elif len(type_cands) > 1:
            caller_parent_dir = Path(source_file).parent
            near_types = [
                c
                for c in type_cands
                if Path(graph_nodes[c]["source_file"]).parent == caller_parent_dir
            ]
            if len(near_types) == 1:
                chosen_class = near_types[0]
        if chosen_class:
            resolved_member = _resolve_member_chain(
                chosen_class, main_symbol, list(parts[1:]), ctx
            )
            if resolved_member:
                return resolved_member
            if len(parts) == 2:
                member = parts[1]
                if member in ("self", "Type", "class") or _has_class_field(
                    chosen_class,
                    member,
                    graph_nodes,
                    getattr(ctx, "class_ancestors", None),
                ):
                    return chosen_class

    search_label = parts[-1] if len(parts) > 1 else main_symbol
    if len(parts) > 1 and ctx.strategy.is_common_builtin_method(search_label):
        return None

    candidates = [
        c
        for c in ctx.global_symbol_map.get(search_label, [])
        if _is_compatible_candidate(c)
    ]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        caller_parent_dir = Path(source_file).parent
        near_candidates = [
            c
            for c in candidates
            if Path(graph_nodes[c]["source_file"]).parent == caller_parent_dir
        ]
        if len(near_candidates) == 1:
            return near_candidates[0]
    return None


# ---------------------------------------------------------------------------
# Default resolver chain (ordered list — this IS the configuration)
# ---------------------------------------------------------------------------

DEFAULT_RESOLVER_CHAIN: list[ResolverFn] = [
    guard_builtin,  # Step 1: reject stdlib/builtins immediately
    resolve_local_binding,  # Step 2: typed local variable (foo: MyClass → foo.method())
    resolve_self_reference,  # Step 3: self.foo / this.foo / cls.foo
    resolve_current_class,  # Step 4: sibling members within current class
    resolve_file_scope,  # Step 5: file-level declarations
    resolve_package_siblings,  # Step 6: Go/Swift package-level siblings (self-guarding)
    resolve_explicit_imports,  # Step 7: explicitly imported symbols (self-guarding)
    resolve_wildcard_imports,  # Step 8: wildcard-imported symbols
    resolve_global_fallback,  # Step 9: last-resort global symbol map lookup
]
