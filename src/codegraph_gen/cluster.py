import logging
import os
import re
from collections import Counter

import networkx as nx
from networkx.algorithms.community import louvain_communities

from codegraph_gen.paths_util import is_test_path

logger = logging.getLogger(__name__)

_COMPONENT_SLUG_RE = re.compile(r'[\\/.: *?#^[\]"<>|()]+')


def _component_filename_key(name: str) -> str:
    return _COMPONENT_SLUG_RE.sub("_", name).lower()


def _disambiguator_for_component(
    G: nx.DiGraph, members: list[str], exclude_label: str
) -> str:
    """Pick a secondary distinguishing label (dominant file stem or runner-up symbol)."""
    degrees = dict(G.degree(members))
    prod_symbols = [
        n
        for n in members
        if not _node_is_test(G, n)
        and G.nodes[n].get("type") != "file"
        and str(G.nodes[n].get("label", "")).replace("()", "").split(".")[0]
        != exclude_label
    ]
    if prod_symbols:
        runner_up = min(prod_symbols, key=lambda n: (-degrees.get(n, 0), n))
        label = str(G.nodes[runner_up].get("label", "")).replace("()", "").split(".")[0]
        if label:
            return label

    file_stems: Counter[str] = Counter()
    for n in members:
        if _node_is_test(G, n):
            continue
        sf = G.nodes[n].get("source_file") or (
            n if G.nodes[n].get("type") == "file" else ""
        )
        if sf:
            stem = os.path.splitext(os.path.basename(sf))[0]
            if stem and stem != exclude_label:
                file_stems[stem] += 1
    if file_stems:
        return file_stems.most_common(1)[0][0]
    return ""


def _node_is_test(G: nx.DiGraph, nid: str) -> bool:
    data = G.nodes[nid]
    if data.get("is_test"):
        return True
    sf = data.get("source_file") or ""
    if is_test_path(sf):
        return True
    return bool(data.get("type") == "file" and is_test_path(nid))


def _prefer_production_central(G: nx.DiGraph, members: list[str]) -> str:
    """Pick naming hub preferring non-test, non-file symbols with high degree."""
    degrees = dict(G.degree(members))

    def sort_key(n: str) -> tuple:
        data = G.nodes[n]
        is_test = 1 if _node_is_test(G, n) else 0
        is_file = 1 if data.get("type") == "file" else 0
        # Prefer: production symbols > production files > tests; higher degree first
        return (is_test, is_file, -degrees.get(n, 0), n)

    return min(members, key=sort_key)


def _package_hint(G: nx.DiGraph, members: list[str]) -> str:
    """Longest common directory among member source files."""
    paths: list[str] = []
    for m in members:
        sf = G.nodes[m].get("source_file")
        if sf:
            dir_path = os.path.dirname(sf)
            if dir_path:
                paths.append(dir_path)
    if not paths:
        return ""
    try:
        common_dir = os.path.commonpath(paths)
        if common_dir in (".", "", "/"):
            return ""
        return common_dir
    except ValueError:
        return ""


def _short_package(common_dir: str) -> str:
    parts = common_dir.replace("\\", "/").split("/")
    return "/".join(parts[-2:]) if len(parts) > 2 else common_dir


def _candidate_name(
    clean_name: str,
    common_dir: str,
    *,
    naming_mode: str,
) -> str:
    """
    naming_mode:
      - package: prefer directory path
      - symbol: prefer central symbol label
      - hybrid: ``package (symbol)`` when both known, else best available (default)
    """
    mode = (naming_mode or "hybrid").lower()
    if mode == "symbol":
        return clean_name
    if mode == "package":
        return _short_package(common_dir) if common_dir else clean_name
    # hybrid — combine package path with hub symbol for agent-readable names
    if common_dir and clean_name:
        pkg = _short_package(common_dir)
        if pkg and pkg != clean_name and not clean_name.startswith(pkg):
            return f"{pkg} ({clean_name})"
        return pkg or clean_name
    if common_dir:
        return _short_package(common_dir)
    return clean_name


def detect_components(
    G: nx.DiGraph,
    *,
    exclude_tests_from_clustering: bool = True,
    naming_mode: str = "hybrid",
) -> tuple[dict[int, list[str]], dict[int, float], dict[int, str]]:
    """
    Detects logical components using modularity clustering.

    When *exclude_tests_from_clustering* is True, test-path nodes are removed
    from the Louvain graph and later assigned to the production component they
    couple to most strongly (or a dedicated tests component).
    """
    if G.number_of_nodes() == 0:
        return {}, {}, {}

    test_nodes: list[str] = []
    cluster_nodes: list[str] = []
    for nid in G.nodes:
        if exclude_tests_from_clustering and _node_is_test(G, nid):
            test_nodes.append(nid)
        else:
            cluster_nodes.append(nid)

    if not cluster_nodes:
        # Degenerate: only tests — cluster everything
        cluster_nodes = list(G.nodes)
        test_nodes = []

    U = nx.Graph()
    U.add_nodes_from(cluster_nodes)

    cluster_set = set(cluster_nodes)

    def _package_dir(nid: str) -> str:
        sf = G.nodes[nid].get("source_file") or ""
        if not sf and G.nodes[nid].get("type") == "file":
            sf = nid
        return os.path.dirname(sf.replace("\\", "/")) if sf else ""

    for u, v, d in G.edges(data=True):
        if u == v or u not in cluster_set or v not in cluster_set:
            continue
        relation = d.get("relation")
        if relation == "contains":
            weight = 10.0
        elif relation == "imports":
            weight = 2.0
        elif relation == "calls":
            weight = 1.0
        else:
            weight = 1.0

        # Package affinity: same-directory symbols prefer the same community
        pu, pv = _package_dir(u), _package_dir(v)
        if pu and pu == pv:
            weight *= 1.5

        if U.has_edge(u, v):
            U[u][v]["weight"] += weight
        else:
            U.add_edge(u, v, weight=weight)

    communities = list(louvain_communities(U, weight="weight", threshold=1e-4, seed=42))
    communities.sort(key=lambda s: (-len(s), sorted(s)))

    components: dict[int, list[str]] = {}
    cohesion_scores: dict[int, float] = {}
    component_names: dict[int, str] = {}
    raw_components: list[tuple[int, str, str]] = []
    member_to_comp: dict[str, int] = {}

    for idx, member_set in enumerate(communities, start=1):
        members = list(member_set)
        components[idx] = members
        for m in members:
            member_to_comp[m] = idx

        subgraph = G.subgraph(members)
        cohesion_scores[idx] = round(nx.density(subgraph), 2)

        central = _prefer_production_central(G, members)
        central_data = G.nodes[central]
        node_label = central_data.get("label", central)
        if central_data.get("type") == "file":
            clean_name = str(node_label)
        else:
            clean_name = str(node_label).replace("()", "").split(".")[0]
        common_dir = _package_hint(G, members)
        if not common_dir:
            prod_files = {
                G.nodes[m].get("source_file") or (m if G.nodes[m].get("type") == "file" else "")
                for m in members
                if not _node_is_test(G, m)
            }
            prod_files.discard("")
            if len(prod_files) == 1:
                only_file = os.path.basename(next(iter(prod_files)))
                if only_file and only_file != clean_name:
                    common_dir = only_file
        raw_components.append((idx, clean_name, common_dir))

    # Assign test nodes to best-matching production component
    if test_nodes:
        unassigned: list[str] = []
        for tn in test_nodes:
            scores: Counter[int] = Counter()
            for nbr in set(G.successors(tn)) | set(G.predecessors(tn)):
                cid = member_to_comp.get(nbr)
                if cid is not None:
                    scores[cid] += 1
            if scores:
                best = scores.most_common(1)[0][0]
                components[best].append(tn)
                member_to_comp[tn] = best
            else:
                unassigned.append(tn)

        if unassigned:
            new_id = max(components.keys(), default=0) + 1
            components[new_id] = unassigned
            cohesion_scores[new_id] = round(nx.density(G.subgraph(unassigned)), 2)
            raw_components.append((new_id, "tests", "tests"))

    candidate_names = []
    for idx, clean_name, common_dir in raw_components:
        cand = _candidate_name(clean_name, common_dir, naming_mode=naming_mode)
        candidate_names.append((idx, clean_name, common_dir, cand))

    name_counts = Counter(c[3] for c in candidate_names)
    used_names: set[str] = set()
    used_slugs: set[str] = set()

    for idx, clean_name, common_dir, cand in candidate_names:
        if name_counts[cand] == 1:
            final_name = cand
        else:
            disambig = _disambiguator_for_component(G, components[idx], clean_name)
            if naming_mode == "symbol" and common_dir:
                base = f"{clean_name} ({_short_package(common_dir)})"
                final_name = (
                    f"{clean_name} ({_short_package(common_dir)} · {disambig})"
                    if disambig
                    else base
                )
            elif disambig and common_dir and naming_mode != "symbol":
                pkg = _short_package(common_dir)
                final_name = (
                    f"{pkg} ({disambig})"
                    if naming_mode == "package"
                    else f"{pkg} ({disambig} · {clean_name})"
                )
            elif disambig:
                final_name = f"{cand} ({disambig})"
            else:
                final_name = f"{cand} #{idx}"

        base_name = final_name
        suffix = 2
        while (
            final_name in used_names
            or _component_filename_key(final_name) in used_slugs
        ):
            final_name = f"{base_name} #{suffix}"
            suffix += 1

        component_names[idx] = final_name
        used_names.add(final_name)
        used_slugs.add(_component_filename_key(final_name))

    return components, cohesion_scores, component_names
