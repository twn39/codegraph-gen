from __future__ import annotations

import json
import math
import webbrowser
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from codegraph_gen.builder import build_graph
from codegraph_gen.cluster import detect_components
from codegraph_gen.incremental import PIPELINE_SNAPSHOT_NAME, load_cache_entries
from codegraph_gen.paths_util import is_test_node


def _load_graph_for_visualization(
    workspace_dir: Path, output_dir: Path
) -> tuple[nx.DiGraph, dict[str, str]]:
    """Load the resolved graph and component map from the single source of truth.

    Resolution order:
    1. ``graph.json`` (preferred SSOT emitted by ``codegraph build``)
    2. ``pipeline_snapshot.json`` (when built with ``--no-export-json``)
    3. ``cache.json`` fallback (rebuild + cluster if neither artifact exists)
    """
    graph_json_path = output_dir / "graph.json"
    if graph_json_path.is_file():
        payload = json.loads(graph_json_path.read_text(encoding="utf-8"))
        G = nx.DiGraph()
        for node in payload.get("nodes", []):
            nid = node["id"]
            G.add_node(
                nid,
                label=node.get("label", nid),
                type=node.get("type", "unknown"),
                source_file=node.get("source_file", "N/A"),
                line_start=node.get("line_start", "?"),
                line_end=node.get("line_end", "?"),
                signature=node.get("signature", ""),
                docstring=node.get("docstring", ""),
                is_test=bool(node.get("is_test", False)),
            )
        for edge in payload.get("edges", []):
            G.add_edge(
                edge["source"],
                edge["target"],
                relation=edge.get("relation", "other"),
            )
        node_to_component: dict[str, str] = {}
        for comp in payload.get("components", []):
            comp_name = comp.get("name", f"Component {comp.get('id', '?')}")
            for member in comp.get("members", []):
                node_to_component[member] = comp_name
        return G, node_to_component

    snapshot_path = output_dir / PIPELINE_SNAPSHOT_NAME
    if snapshot_path.is_file():
        snap_payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
        G = nx.node_link_graph(snap_payload["graph"])
        comp_names = {
            int(k): str(v) for k, v in snap_payload.get("component_names", {}).items()
        }
        node_to_component = {}
        for cid_str, members in snap_payload.get("components", {}).items():
            comp_name = comp_names.get(int(cid_str), f"Component {cid_str}")
            for member in members:
                node_to_component[member] = comp_name
        return G, node_to_component

    cache_path = output_dir / "cache.json"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Graph data not found in {output_dir}. Please run 'codegraph build' first."
        )

    cache_entries = load_cache_entries(cache_path)
    extractions = [entry.result for entry in cache_entries.values()]
    G = build_graph(extractions, workspace_dir)
    components, _, comp_names = detect_components(G)
    node_to_component = {}
    for cid, members in components.items():
        comp_name = comp_names.get(cid, f"Component {cid}")
        for member in members:
            node_to_component[member] = comp_name
    return G, node_to_component


def _seed_component_positions(
    nodes: list[str],
    node_to_component: dict[str, str] | None,
) -> dict[str, tuple[float, float]]:
    """Place logical components on a golden-angle spiral for clean initial separation."""
    groups: dict[str, list[str]] = {}
    for nid in nodes:
        comp = (node_to_component or {}).get(nid, "__default__")
        groups.setdefault(comp, []).append(nid)

    ordered_groups = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    num_groups = len(ordered_groups)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    init_pos: dict[str, tuple[float, float]] = {}

    for g_idx, (_, members) in enumerate(ordered_groups):
        if num_groups == 1:
            cx, cy = 0.0, 0.0
            spread = 0.72
        else:
            radius = 0.92 * math.sqrt((g_idx + 0.6) / num_groups)
            angle = g_idx * golden_angle
            cx = radius * math.cos(angle)
            cy = radius * math.sin(angle)
            spread = max(0.06, min(0.24, 0.42 / math.sqrt(num_groups)))

        m_count = len(members)
        for m_idx, nid in enumerate(sorted(members)):
            if m_count == 1:
                ox, oy = 0.0, 0.0
            else:
                r = spread * math.sqrt((m_idx + 0.5) / m_count)
                theta = m_idx * golden_angle
                ox = r * math.cos(theta)
                oy = r * math.sin(theta)
            init_pos[nid] = (cx + ox, cy + oy)
    return init_pos


def _relax_overlaps(
    coords: dict[str, tuple[float, float]],
    radii: dict[str, float],
    iterations: int = 32,
    padding: float = 0.018,
    radii_y: dict[str, float] | None = None,
    padding_y: float | None = None,
) -> dict[str, tuple[float, float]]:
    """Separate overlapping nodes (circle or anisotropic AABB) while preserving topology."""
    nodes = sorted(coords.keys())
    n = len(nodes)
    if n <= 1 or n > 1200:
        return coords

    pos = np.array([coords[nid] for nid in nodes], dtype=np.float64)
    rx = np.array([radii.get(nid, 0.02) for nid in nodes], dtype=np.float64)

    if radii_y is None:
        min_dist = rx[:, None] + rx[None, :] + padding
        np.fill_diagonal(min_dist, 0.0)
        for _ in range(iterations):
            delta = pos[:, None, :] - pos[None, :, :]
            dist = np.linalg.norm(delta, axis=2)
            mask = (dist < min_dist) & (min_dist > 0.0)
            if not np.any(mask):
                break
            safe_dist = np.where(dist < 1e-5, 1e-5, dist)
            overlap = np.where(mask, (min_dist - dist) * 0.35 / safe_dist, 0.0)
            pos += np.einsum("ijk,ij->ik", delta, overlap)
    else:
        ry = np.array([radii_y.get(nid, 0.02) for nid in nodes], dtype=np.float64)
        pad_y = padding if padding_y is None else padding_y
        min_x = rx[:, None] + rx[None, :] + padding
        min_y = ry[:, None] + ry[None, :] + pad_y
        np.fill_diagonal(min_x, 0.0)
        np.fill_diagonal(min_y, 0.0)

        for _ in range(iterations):
            dx = pos[:, None, 0] - pos[None, :, 0]
            dy = pos[:, None, 1] - pos[None, :, 1]
            ox = min_x - np.abs(dx)
            oy = min_y - np.abs(dy)
            mask = (ox > 0.0) & (oy > 0.0)
            np.fill_diagonal(mask, False)
            if not np.any(mask):
                break
            # Push along minimum-penetration axis (normalized by box aspect) to keep clusters compact
            push_x = mask & (
                (ox / np.maximum(min_x, 1e-5)) < (oy / np.maximum(min_y, 1e-5))
            )
            push_y = mask & ~push_x
            sign_x = np.where(dx >= 0.0, 1.0, -1.0)
            sign_y = np.where(dy >= 0.0, 1.0, -1.0)
            shift_x = np.where(push_x, sign_x * ox * 0.32, 0.0).sum(axis=1)
            shift_y = np.where(push_y, sign_y * oy * 0.32, 0.0).sum(axis=1)
            pos[:, 0] += shift_x
            pos[:, 1] += shift_y

    return {nid: (float(pos[i, 0]), float(pos[i, 1])) for i, nid in enumerate(nodes)}


def _normalize_coords(
    coords: dict[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    if not coords:
        return {}
    xs = [p[0] for p in coords.values()]
    ys = [p[1] for p in coords.values()]
    cx = (min(xs) + max(xs)) * 0.5
    cy = (min(ys) + max(ys)) * 0.5
    half_w = max((max(xs) - min(xs)) * 0.5, 1e-6)
    half_h = max((max(ys) - min(ys)) * 0.5, 1e-6)
    scale = max(half_w, half_h)
    return {nid: ((x - cx) / scale, (y - cy) / scale) for nid, (x, y) in coords.items()}


def _layout_connected_subgraph(
    H: nx.Graph,
    node_to_component: dict[str, str] | None = None,
    *,
    relax_padding: float = 0.016,
    label_lengths: dict[str, int] | None = None,
) -> dict[str, tuple[float, float]]:
    """Compute a normalized [-1, 1] 2D layout for a single connected component."""
    nodes = sorted(H.nodes())
    n = len(nodes)
    if n == 0:
        return {}
    if n == 1:
        return {nodes[0]: (0.0, 0.0)}
    if n == 2:
        return {nodes[0]: (-0.45, 0.0), nodes[1]: (0.45, 0.0)}

    if n > 2500:
        raw = nx.circular_layout(H)
        return {nid: (float(raw[nid][0]), float(raw[nid][1])) for nid in nodes}

    iterations = 90 if n <= 1000 else 45
    k = 1.85 / math.sqrt(n)
    init_pos = _seed_component_positions(nodes, node_to_component)

    idx = {nid: i for i, nid in enumerate(nodes)}
    pos = np.array([init_pos[nid] for nid in nodes], dtype=np.float64)
    edge_list: list[tuple[int, int, float]] = []
    for u, v, d in H.edges(data=True):
        if u == v:
            continue
        w = float(d.get("weight", 1.0))
        if node_to_component:
            same_comp = node_to_component.get(u) == node_to_component.get(v)
            w *= 1.25 if same_comp else 0.28
        edge_list.append((idx[u], idx[v], w))

    edges = (
        np.array([(u, v) for u, v, _ in edge_list], dtype=np.int64)
        if edge_list
        else np.empty((0, 2), dtype=np.int64)
    )
    weights = (
        np.array([w for _, _, w in edge_list], dtype=np.float64)
        if edge_list
        else np.empty((0,), dtype=np.float64)
    )
    deg = np.array([max(1, H.degree(nid)) for nid in nodes], dtype=np.float64)
    hub_factor = 1.0 / np.sqrt(deg)

    t = 0.14
    dt = t / float(iterations + 1)
    for _ in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=2)
        np.clip(dist, 0.015, None, out=dist)
        disp = np.einsum("ijk,ij->ik", delta, (k * k) / (dist * dist))
        if len(edges) > 0:
            u_idx = edges[:, 0]
            v_idx = edges[:, 1]
            e_delta = pos[u_idx] - pos[v_idx]
            e_dist = np.linalg.norm(e_delta, axis=1)
            np.clip(e_dist, 0.015, None, out=e_dist)
            attract_mag = (e_dist / k) * weights
            np.add.at(
                disp, u_idx, -e_delta * (attract_mag * hub_factor[u_idx])[:, None]
            )
            np.add.at(disp, v_idx, e_delta * (attract_mag * hub_factor[v_idx])[:, None])
        length = np.linalg.norm(disp, axis=1)
        np.clip(length, 0.01, None, out=length)
        pos += disp * (np.minimum(length, t) / length)[:, None]
        t -= dt

    coords = {nid: (float(pos[i, 0]), float(pos[i, 1])) for i, nid in enumerate(nodes)}
    coords = _normalize_coords(coords)

    # Apply overlap relaxation (anisotropic label boxes when label_lengths are provided)
    if label_lengths and n <= 160:
        char_w = 0.0092 if n <= 40 else 0.0082
        base_ry = 0.105 if n <= 40 else 0.072
        rx_map = {
            nid: max(
                base_ry * 0.9,
                min(0.28, 0.045 + min(label_lengths.get(nid, 8), 28) * char_w),
            )
            for nid in nodes
        }
        ry_map = {
            nid: base_ry * (1.0 + min(math.log1p(H.degree(nid)) * 0.10, 0.30))
            for nid in nodes
        }
        coords = _relax_overlaps(
            coords,
            rx_map,
            iterations=72,
            padding=0.032,
            radii_y=ry_map,
            padding_y=0.028,
        )
    else:
        if n <= 40:
            base_r = 0.11
            eff_pad = max(relax_padding, 0.085)
            iters = 48
        elif n <= 120:
            base_r = 0.055
            eff_pad = max(relax_padding, 0.032)
            iters = 36
        else:
            base_r = 0.018
            eff_pad = relax_padding
            iters = 18
        radii = {
            nid: base_r * (1.0 + min(math.log1p(H.degree(nid)) * 0.25, 0.9))
            for nid in nodes
        }
        coords = _relax_overlaps(coords, radii, iterations=iters, padding=eff_pad)

    coords = _normalize_coords(coords)
    # Match widescreen canvas aspect ratio; wider when horizontal text labels are active
    aspect = 1.44 if label_lengths else 1.32
    return {nid: (x * aspect, y) for nid, (x, y) in coords.items()}


def _compute_layout(
    G: nx.DiGraph,
    node_to_component: dict[str, str] | None = None,
    *,
    label_lengths: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compute 2D layout per connected component so isolates never collapse the main graph."""
    n = G.number_of_nodes()
    if n == 0:
        return {}

    U = nx.Graph()
    U.add_nodes_from(G.nodes())
    for u, v, data in G.edges(data=True):
        if u == v:
            continue
        w = float(data.get("weight", 1.0))
        if U.has_edge(u, v):
            U[u][v]["weight"] = max(U[u][v]["weight"], w)
        else:
            U.add_edge(u, v, weight=w)

    components = sorted(
        nx.connected_components(U),
        key=lambda c: (-len(c), min(c)),
    )

    if len(components) == 1:
        return _layout_connected_subgraph(
            U, node_to_component, label_lengths=label_lengths
        )

    if len(components[0]) >= n * 0.5:
        pos = _layout_connected_subgraph(
            U.subgraph(components[0]),
            node_to_component,
            label_lengths=label_lengths,
        )
        satellites = components[1:]
        for s_idx, comp in enumerate(satellites):
            sub_pos = _layout_connected_subgraph(
                U.subgraph(comp), node_to_component, label_lengths=label_lengths
            )
            sub_radius = min(0.10, 0.025 + 0.02 * math.sqrt(len(comp)))
            ox = -0.35 + s_idx * 0.22
            oy = -1.14
            for nid, (x, y) in sub_pos.items():
                pos[nid] = (ox + x * sub_radius, oy + y * sub_radius)
        return pos

    cols = max(1, math.ceil(math.sqrt(len(components))))
    rows = math.ceil(len(components) / cols)
    max_size = max(len(c) for c in components)
    pos = {}
    cell_step = 2.4
    for idx, comp in enumerate(components):
        sub_pos = _layout_connected_subgraph(
            U.subgraph(comp), node_to_component, label_lengths=label_lengths
        )
        r, c = divmod(idx, cols)
        cx = (c - (cols - 1) * 0.5) * cell_step
        cy = ((rows - 1) * 0.5 - r) * cell_step
        radius = 0.35 + 0.65 * math.sqrt(len(comp) / max_size)
        for nid, (x, y) in sub_pos.items():
            pos[nid] = (cx + x * radius, cy + y * radius)
    return pos


def _short_component_label(comp_name: str) -> str:
    """Compact readable display label for a logical component."""
    if "(" in comp_name and comp_name.endswith(")"):
        return comp_name.rsplit("(", 1)[1][:-1].strip() or comp_name
    return comp_name


def _build_view_datasets(
    G: nx.DiGraph,
    node_to_component: dict[str, str],
) -> dict[str, Any]:
    """Build pre-laid-out Components, Files, and Symbols view datasets."""
    # 1. Symbols view
    sym_pos = _compute_layout(G, node_to_component=node_to_component)
    components_members: dict[str, list[str]] = {}
    sym_nodes: list[dict[str, Any]] = []

    for nid, data in G.nodes(data=True):
        ntype = data.get("type", "unknown")
        source_file = str(data.get("source_file", "N/A"))
        comp = node_to_component.get(nid, "Unassigned")
        components_members.setdefault(comp, []).append(nid)
        x, y = sym_pos.get(nid, (0.0, 0.0))
        is_test = is_test_node(nid, data)
        sym_nodes.append(
            {
                "id": nid,
                "label": str(data.get("label", nid)),
                "type": ntype,
                "source_file": source_file,
                "lines": f"L{data.get('line_start', '?')}-L{data.get('line_end', '?')}",
                "signature": str(data.get("signature", "")),
                "docstring": str(data.get("docstring", "")),
                "component": comp,
                "isTest": is_test,
                "inDeg": int(G.in_degree(nid)),
                "outDeg": int(G.out_degree(nid)),
                "degree": int(G.degree(nid)),
                "x": round(float(x), 4),
                "y": round(float(y), 4),
            }
        )

    sym_edges: list[dict[str, Any]] = [
        {
            "source": u,
            "target": v,
            "relation": str(data.get("relation", "other")),
            "weight": 1,
        }
        for u, v, data in G.edges(data=True)
        if u != v and u in sym_pos and v in sym_pos
    ]

    # 2. Files view (file nodes + aggregated cross-file dependencies)
    file_graph = nx.DiGraph()
    file_to_comp: dict[str, str] = {}
    file_symbol_counts: dict[str, int] = {}
    for nid, data in G.nodes(data=True):
        sf = str(data.get("source_file", ""))
        if data.get("type") == "file":
            file_graph.add_node(nid, **data)
            file_to_comp[nid] = node_to_component.get(nid, "Unassigned")
        elif sf:
            file_symbol_counts[sf] = file_symbol_counts.get(sf, 0) + 1

    file_edge_weights: dict[tuple[str, str], dict[str, int]] = {}
    for u, v, data in G.edges(data=True):
        su = u if G.nodes[u].get("type") == "file" else G.nodes[u].get("source_file")
        sv = v if G.nodes[v].get("type") == "file" else G.nodes[v].get("source_file")
        if not su or not sv or su == sv:
            continue
        if su not in file_graph or sv not in file_graph:
            continue
        rel = str(data.get("relation", "other"))
        if rel == "contains":
            continue
        bucket = file_edge_weights.setdefault((su, sv), {})
        bucket[rel] = bucket.get(rel, 0) + 1

    for (su, sv), rel_counts in file_edge_weights.items():
        total_w = sum(rel_counts.values())
        dominant = max(rel_counts.items(), key=lambda kv: kv[1])[0]
        file_graph.add_edge(su, sv, weight=total_w, relation=dominant)

    basename_counts: dict[str, int] = {}
    prod_file_dirs: list[tuple[str, ...]] = []
    for fid, data in file_graph.nodes(data=True):
        base = str(data.get("label", Path(fid).name))
        basename_counts[base] = basename_counts.get(base, 0) + 1
        if not is_test_node(fid, data):
            parts = Path(fid.replace("\\", "/")).parts
            if len(parts) >= 2:
                prod_file_dirs.append(parts[:-1])

    common_root_parts: tuple[str, ...] = ()
    if prod_file_dirs:
        prefix = list(prod_file_dirs[0])
        for p in prod_file_dirs[1:]:
            i = 0
            while i < len(prefix) and i < len(p) and prefix[i] == p[i]:
                i += 1
            prefix = prefix[:i]
        common_root_parts = tuple(prefix)

    root_group_name = common_root_parts[-1] if common_root_parts else "root"

    def _file_label_and_dir_group(fid: str, raw_label: str) -> tuple[str, str]:
        parts = Path(fid.replace("\\", "/")).parts
        rel = (
            parts[len(common_root_parts) :]
            if common_root_parts
            and parts[: len(common_root_parts)] == common_root_parts
            else parts
        )
        if len(rel) >= 2:
            return f"{rel[-2]}/{rel[-1]}", rel[0]
        dir_grp = parts[-2] if len(parts) >= 2 else root_group_name
        if basename_counts.get(raw_label, 0) > 1 and len(parts) >= 2:
            return f"{parts[-2]}/{parts[-1]}", dir_grp
        return raw_label, dir_grp

    file_labels: dict[str, str] = {}
    file_dir_groups: dict[str, str] = {}
    for fid, data in file_graph.nodes(data=True):
        lbl, dgrp = _file_label_and_dir_group(
            fid, str(data.get("label", Path(fid).name))
        )
        file_labels[fid] = lbl
        file_dir_groups[fid] = dgrp

    file_pos = _compute_layout(
        file_graph,
        node_to_component=file_dir_groups,
        label_lengths={fid: len(lbl) for fid, lbl in file_labels.items()},
    )

    file_nodes: list[dict[str, Any]] = []
    for fid, data in file_graph.nodes(data=True):
        x, y = file_pos.get(fid, (0.0, 0.0))
        comp = file_to_comp.get(fid, "Unassigned")
        sym_cnt = file_symbol_counts.get(fid, 0)
        file_nodes.append(
            {
                "id": fid,
                "label": file_labels[fid],
                "type": "file",
                "source_file": fid,
                "lines": f"{sym_cnt} symbols · L1-L{data.get('line_end', '?')}",
                "signature": f"{fid} ({sym_cnt} symbols)",
                "docstring": str(data.get("docstring", "")),
                "component": comp,
                "dirGroup": file_dir_groups[fid],
                "isTest": is_test_node(fid, data),
                "inDeg": int(file_graph.in_degree(fid)),
                "outDeg": int(file_graph.out_degree(fid)),
                "degree": int(file_graph.degree(fid)),
                "sizeMetric": max(1, sym_cnt),
                "x": round(float(x), 4),
                "y": round(float(y), 4),
            }
        )
    file_edges: list[dict[str, Any]] = [
        {
            "source": u,
            "target": v,
            "relation": str(data.get("relation", "imports")),
            "weight": int(data.get("weight", 1)),
        }
        for u, v, data in file_graph.edges(data=True)
    ]

    # 3. Components overview (default view: clean architectural modules + weighted edges)
    comp_graph = nx.DiGraph()
    for comp_name, members in components_members.items():
        comp_graph.add_node(comp_name, size=len(members))

    comp_edge_weights: dict[tuple[str, str], dict[str, int]] = {}
    comp_prod_edge_weights: dict[tuple[str, str], int] = {}
    for u, v, data in G.edges(data=True):
        cu = node_to_component.get(u, "Unassigned")
        cv = node_to_component.get(v, "Unassigned")
        if cu == cv:
            continue
        rel = str(data.get("relation", "calls"))
        if rel == "contains":
            continue
        bucket = comp_edge_weights.setdefault((cu, cv), {})
        bucket[rel] = bucket.get(rel, 0) + 1
        if not (is_test_node(u, G.nodes[u]) or is_test_node(v, G.nodes[v])):
            comp_prod_edge_weights[(cu, cv)] = (
                comp_prod_edge_weights.get((cu, cv), 0) + 1
            )

    has_any_prod_comp_edge = any(w > 0 for w in comp_prod_edge_weights.values())
    for (cu, cv), rel_counts in comp_edge_weights.items():
        total_w = sum(rel_counts.values())
        prod_w = comp_prod_edge_weights.get((cu, cv), 0)
        dominant = max(rel_counts.items(), key=lambda kv: kv[1])[0]
        # Weight layout by production edges when present so test links don't warp architecture
        layout_w = (
            prod_w
            if (has_any_prod_comp_edge and prod_w > 0)
            else (0.15 if has_any_prod_comp_edge else total_w)
        )
        comp_graph.add_edge(
            cu,
            cv,
            weight=layout_w,
            total_weight=total_w,
            prod_weight=prod_w,
            relation=dominant,
        )

    comp_pkg_groups = {
        cname: cname.split(" (")[0] if " (" in cname else cname
        for cname in comp_graph.nodes()
    }
    comp_pos = _compute_layout(
        comp_graph,
        node_to_component=comp_pkg_groups,
        label_lengths={
            cname: len(_short_component_label(cname)) for cname in comp_graph.nodes()
        },
    )
    comp_nodes: list[dict[str, Any]] = []
    for comp_name, members in sorted(
        components_members.items(), key=lambda kv: (-len(kv[1]), kv[0])
    ):
        x, y = comp_pos.get(comp_name, (0.0, 0.0))
        member_files = sorted(
            {
                str(G.nodes[m].get("source_file", ""))
                for m in members
                if G.nodes[m].get("source_file")
            }
        )
        prod_members = [m for m in members if not is_test_node(m, G.nodes[m])]
        top_syms = sorted(
            (m for m in members if G.nodes[m].get("type") != "file"),
            key=lambda m: (-G.degree(m), str(G.nodes[m].get("label", m))),
        )[:6]
        top_sym_labels = [str(G.nodes[m].get("label", m)) for m in top_syms]
        comp_nodes.append(
            {
                "id": comp_name,
                "label": _short_component_label(comp_name),
                "fullName": comp_name,
                "type": "component",
                "source_file": f"{len(member_files)} files",
                "lines": f"{len(members)} nodes ({len(prod_members)} prod)",
                "signature": ", ".join(top_sym_labels) if top_sym_labels else comp_name,
                "docstring": "Files:\n" + "\n".join(member_files[:12]),
                "component": comp_name,
                "isTest": len(prod_members) == 0,
                "inDeg": int(comp_graph.in_degree(comp_name)),
                "outDeg": int(comp_graph.out_degree(comp_name)),
                "degree": int(comp_graph.degree(comp_name)),
                "sizeMetric": len(members),
                "prodSizeMetric": len(prod_members) or len(members),
                "x": round(float(x), 4),
                "y": round(float(y), 4),
            }
        )
    comp_edges: list[dict[str, Any]] = [
        {
            "source": u,
            "target": v,
            "relation": str(data.get("relation", "calls")),
            "weight": int(data.get("total_weight", data.get("weight", 1))),
            "prodWeight": int(data.get("prod_weight", 0)),
        }
        for u, v, data in comp_graph.edges(data=True)
    ]

    sorted_components = sorted(components_members.keys())
    has_prod_nodes = any(not n["isTest"] for n in sym_nodes)
    has_test_nodes = any(n["isTest"] for n in sym_nodes)

    return {
        "views": {
            "components": {"nodes": comp_nodes, "edges": comp_edges},
            "files": {"nodes": file_nodes, "edges": file_edges},
            "symbols": {"nodes": sym_nodes, "edges": sym_edges},
        },
        "components": sorted_components,
        "summary": {
            "files": len(file_nodes),
            "symbols": max(0, len(sym_nodes) - len(file_nodes)),
            "edges": len(sym_edges),
            "components": len(sorted_components),
            "hasTests": has_test_nodes and has_prod_nodes,
        },
    }


def _build_canvas_html(datasets: dict[str, Any]) -> str:
    """Render a zero-CDN, Retina HTML5 Canvas interactive architecture explorer."""
    payload_json = json.dumps(datasets, ensure_ascii=False).replace("</", "<\\/")
    summary = datasets["summary"]

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Codegraph Gen — Architecture Topology</title>
    <style>
        :root, :root[data-theme="dark"] {{
            color-scheme: dark;
            --bg-canvas: #090e1a;
            --bg-panel: rgba(13, 19, 34, 0.94);
            --bg-elevated: rgba(22, 31, 52, 0.72);
            --bg-elevated-hover: rgba(36, 49, 78, 0.85);
            --bg-code: #060a14;
            --border: rgba(148, 163, 184, 0.13);
            --border-strong: rgba(148, 163, 184, 0.26);
            --text: #eef2f8;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --accent: #5b9cf6;
            --in-color: #38bdf8;
            --out-color: #fb923c;
            --shadow: 0 12px 32px rgba(2, 6, 23, 0.55);
        }}
        :root[data-theme="light"] {{
            color-scheme: light;
            --bg-canvas: #f8fafc;
            --bg-panel: rgba(255, 255, 255, 0.96);
            --bg-elevated: rgba(241, 245, 249, 0.92);
            --bg-elevated-hover: rgba(226, 232, 240, 0.95);
            --bg-code: #f1f5f9;
            --border: rgba(15, 23, 42, 0.09);
            --border-strong: rgba(15, 23, 42, 0.18);
            --text: #0f172a;
            --text-secondary: #475569;
            --text-muted: #64748b;
            --accent: #2563eb;
            --in-color: #0284c7;
            --out-color: #ea580c;
            --shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", Roboto, sans-serif;
            background: var(--bg-canvas);
            color: var(--text);
            height: 100vh;
            overflow: hidden;
            -webkit-font-smoothing: antialiased;
        }}
        #app-container {{
            display: flex;
            width: 100vw;
            height: 100vh;
        }}
        #graph-container {{
            flex: 1;
            min-width: 0;
            height: 100%;
            position: relative;
            overflow: hidden;
            background: var(--bg-canvas);
        }}
        #graph-canvas {{
            display: block;
            width: 100%;
            height: 100%;
            cursor: grab;
        }}
        #graph-canvas.dragging {{ cursor: grabbing; }}
        #graph-canvas.pointer {{ cursor: pointer; }}

        /* Top floating bar */
        #top-toolbar {{
            position: absolute;
            top: 14px;
            left: 16px;
            right: 16px;
            z-index: 20;
            display: flex;
            align-items: center;
            gap: 6px;
            flex-wrap: wrap;
            pointer-events: none;
        }}
        .bar-pill {{
            pointer-events: auto;
            display: flex;
            align-items: center;
            gap: 3px;
            background: var(--bg-panel);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 3px 4px;
            min-height: 36px;
            box-shadow: var(--shadow);
            flex-shrink: 0;
        }}
        #top-toolbar .bar-pill {{
            height: 36px;
        }}
        .icon-pill {{
            margin-left: auto;
            width: 36px;
            padding: 0;
            justify-content: center;
            color: var(--text-secondary);
            cursor: pointer;
            transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
        }}
        .icon-pill:hover {{
            color: var(--text);
            background: var(--bg-elevated-hover);
            border-color: var(--border-strong);
        }}
        .icon-pill svg {{
            width: 16px;
            height: 16px;
            display: block;
        }}
        .seg-btn {{
            background: transparent;
            border: none;
            color: var(--text-secondary);
            font-size: 0.78rem;
            font-weight: 500;
            height: 28px;
            padding: 0 10px;
            line-height: 1;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 7px;
            cursor: pointer;
            font-family: inherit;
            white-space: nowrap;
            transition: background 0.15s ease, color 0.15s ease;
        }}
        .seg-btn:hover {{ color: var(--text); background: var(--bg-elevated); }}
        .seg-btn.active {{
            background: rgba(91, 156, 246, 0.18);
            color: var(--accent);
            font-weight: 600;
        }}

        .search-wrap {{
            position: relative;
            padding: 0 10px;
            gap: 7px;
            width: 215px;
            flex-shrink: 1;
            min-width: 155px;
        }}
        .search-wrap svg {{
            width: 13px;
            height: 13px;
            stroke: var(--text-muted);
            flex-shrink: 0;
        }}
        #symbol-search {{
            background: transparent;
            border: none;
            outline: none;
            color: var(--text);
            font-size: 0.78rem;
            height: 100%;
            line-height: 1;
            width: 100%;
            min-width: 0;
            flex: 1;
            font-family: inherit;
        }}
        #symbol-search::placeholder {{ color: var(--text-muted); }}
        .kbd {{
            font-size: 0.68rem;
            color: var(--text-muted);
            border: 1px solid var(--border);
            border-radius: 4px;
            height: 20px;
            min-width: 20px;
            padding: 0 5px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        }}
        #search-results {{
            display: none;
            position: absolute;
            top: calc(100% + 8px);
            left: 0;
            width: 340px;
            max-height: 300px;
            overflow-y: auto;
            background: var(--bg-panel);
            backdrop-filter: blur(18px);
            border: 1px solid var(--border-strong);
            border-radius: 10px;
            box-shadow: var(--shadow);
            padding: 4px;
            z-index: 40;
        }}
        .search-item {{
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 7px 10px;
            border-radius: 6px;
            cursor: pointer;
            font-size: 0.8rem;
        }}
        .search-item:hover {{ background: var(--bg-elevated-hover); }}
        .search-item-meta {{
            margin-left: auto;
            font-size: 0.68rem;
            color: var(--text-muted);
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            max-width: 165px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }}

        .filter-wrap {{
            padding: 0 8px;
        }}
        #component-filter {{
            background: transparent;
            border: none;
            outline: none;
            color: var(--text);
            font-size: 0.78rem;
            height: 100%;
            line-height: 1;
            font-family: inherit;
            max-width: 165px;
            padding: 0 2px;
            cursor: pointer;
        }}
        #component-filter option {{ background: #0f172a; color: #f1f5f9; }}
        :root[data-theme="light"] #component-filter option {{ background: #ffffff; color: #0f172a; }}

        .sidebar-kpi-row {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 6px;
            margin-bottom: 14px;
        }}
        .sidebar-kpi {{
            background: var(--bg-elevated);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 6px 8px;
            text-align: center;
        }}
        .sidebar-kpi b {{
            display: block;
            font-size: 0.88rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            color: var(--text);
            line-height: 1.2;
        }}
        .sidebar-kpi span {{
            font-size: 0.63rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
        }}

        /* Bottom floating controls & legend */
        #bottom-bar {{
            position: absolute;
            left: 16px;
            right: 16px;
            bottom: 14px;
            z-index: 20;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            pointer-events: none;
        }}
        #bottom-bar.hidden {{ display: none; }}
        .legend-pill {{
            gap: 10px;
            padding: 6px 12px;
            font-size: 0.73rem;
            color: var(--text-secondary);
            flex-wrap: wrap;
            max-width: calc(100% - 130px);
        }}
        .legend-sep {{
            color: var(--border-strong);
            user-select: none;
        }}
        .legend-item {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }}
        .swatch {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }}
        .line-swatch {{
            width: 14px;
            height: 2px;
            border-radius: 2px;
            display: inline-block;
        }}
        .zoom-btn {{
            width: 28px;
            height: 28px;
            border-radius: 7px;
            border: none;
            background: transparent;
            color: var(--text-secondary);
            font-size: 0.9rem;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }}
        .zoom-btn:hover {{ background: var(--bg-elevated); color: var(--text); }}

        /* Active drilldown chip */
        #drill-banner {{
            display: none;
            position: absolute;
            top: 64px;
            left: 16px;
            z-index: 20;
            align-items: center;
            gap: 8px;
            background: rgba(91, 156, 246, 0.16);
            border: 1px solid rgba(91, 156, 246, 0.35);
            color: var(--accent);
            font-size: 0.76rem;
            font-weight: 600;
            padding: 5px 12px;
            border-radius: 999px;
            backdrop-filter: blur(12px);
        }}
        #drill-banner button {{
            background: transparent;
            border: none;
            color: inherit;
            cursor: pointer;
            font-weight: 700;
            font-size: 0.85rem;
            padding: 0 2px;
        }}

        /* Floating hover tooltip */
        #hover-tip {{
            display: none;
            position: absolute;
            z-index: 30;
            pointer-events: none;
            background: var(--bg-panel);
            border: 1px solid var(--border-strong);
            border-radius: 8px;
            padding: 7px 11px;
            box-shadow: var(--shadow);
            font-size: 0.76rem;
            max-width: 280px;
        }}
        #hover-tip .tip-title {{ font-weight: 600; color: var(--text); }}
        #hover-tip .tip-sub {{ color: var(--text-secondary); font-size: 0.7rem; margin-top: 2px; }}

        /* Table view overlay */
        #table-view {{
            display: none;
            position: absolute;
            top: 64px;
            left: 16px;
            right: 16px;
            bottom: 16px;
            z-index: 25;
            background: var(--bg-panel);
            backdrop-filter: blur(18px);
            border: 1px solid var(--border);
            border-radius: 12px;
            box-shadow: var(--shadow);
            overflow: hidden;
            flex-direction: column;
        }}
        #table-view.open {{ display: flex; }}
        .table-scroll {{ overflow: auto; flex: 1; }}
        table.symbol-table {{ width: 100%; border-collapse: collapse; font-size: 0.79rem; table-layout: fixed; }}
        table.symbol-table th {{
            position: sticky;
            top: 0;
            background: var(--bg-panel);
            text-align: left;
            padding: 10px 10px;
            font-size: 0.69rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-muted);
            border-bottom: 1px solid var(--border);
        }}
        table.symbol-table td {{
            padding: 8px 10px;
            border-bottom: 1px solid var(--border);
            color: var(--text);
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }}
        .tbl-name-cell {{
            display: flex;
            align-items: center;
            gap: 8px;
            min-width: 0;
        }}
        .tbl-name-cell b {{
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }}
        table.symbol-table td.num {{
            font-variant-numeric: tabular-nums;
            text-align: right;
            color: var(--text-secondary);
        }}
        table.symbol-table tbody tr {{ cursor: pointer; }}
        table.symbol-table tbody tr:hover {{ background: var(--bg-elevated-hover); }}

        /* Right inspector sidebar */
        #details-panel {{
            width: 376px;
            height: 100%;
            background: var(--bg-panel);
            border-left: 1px solid var(--border);
            padding: 20px 22px;
            overflow-y: auto;
            z-index: 25;
            display: flex;
            flex-direction: column;
            flex-shrink: 0;
        }}
        .header-section {{
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            padding-bottom: 14px;
            margin-bottom: 16px;
            border-bottom: 1px solid var(--border);
        }}
        h2 {{ font-size: 1.08rem; font-weight: 700; letter-spacing: -0.02em; }}
        .subtitle {{
            font-size: 0.68rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.09em;
            font-weight: 600;
            margin-top: 2px;
        }}
        #pin-chip {{
            display: none;
            align-items: center;
            justify-content: center;
            width: 32px;
            height: 32px;
            padding: 0;
            color: var(--accent);
            background: rgba(91, 156, 246, 0.14);
            border: 1px solid rgba(91, 156, 246, 0.34);
            border-radius: 9px;
            cursor: pointer;
            flex-shrink: 0;
            transition: background 0.15s ease, border-color 0.15s ease;
        }}
        #pin-chip:hover {{
            background: rgba(91, 156, 246, 0.24);
            border-color: rgba(91, 156, 246, 0.55);
        }}
        #pin-chip svg {{
            width: 15px;
            height: 15px;
            display: block;
        }}
        #panel-placeholder {{ display: flex; flex-direction: column; gap: 12px; }}
        .hint-card {{
            font-size: 0.8rem;
            line-height: 1.55;
            color: var(--text-secondary);
            background: var(--bg-elevated);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 12px 14px;
        }}
        .hub-list {{ list-style: none; display: flex; flex-direction: column; gap: 6px; }}
        .hub-item {{
            display: flex;
            align-items: center;
            gap: 9px;
            padding: 8px 11px;
            border-radius: 8px;
            background: var(--bg-elevated);
            border: 1px solid var(--border);
            cursor: pointer;
            font-size: 0.8rem;
            transition: background 0.12s ease, border-color 0.12s ease;
        }}
        .hub-item:hover {{ background: var(--bg-elevated-hover); border-color: var(--border-strong); }}
        .hub-deg {{
            margin-left: auto;
            font-size: 0.72rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            color: var(--text-secondary);
            padding: 1px 7px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.12);
        }}

        #panel-content {{ display: none; }}
        .badge-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
        .badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 0.7rem;
            font-weight: 600;
            padding: 3px 9px;
            border-radius: 6px;
            background: var(--bg-elevated);
            border: 1px solid var(--border);
            color: var(--text);
        }}
        .badge-type {{ text-transform: uppercase; letter-spacing: 0.05em; }}
        #drill-btn {{
            display: none;
            width: 100%;
            margin-top: 10px;
            padding: 8px 12px;
            border-radius: 8px;
            border: 1px solid rgba(91, 156, 246, 0.36);
            background: rgba(91, 156, 246, 0.14);
            color: var(--accent);
            font-size: 0.8rem;
            font-weight: 600;
            cursor: pointer;
            font-family: inherit;
        }}
        #drill-btn:hover {{ background: rgba(91, 156, 246, 0.24); }}
        .degree-row {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 8px;
            margin: 12px 0 14px;
        }}
        .degree-tile {{
            background: var(--bg-elevated);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 8px 10px;
        }}
        .degree-tile .d-val {{ font-size: 1rem; font-weight: 700; }}
        .degree-tile .d-lbl {{ font-size: 0.66rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; }}
        .section-title {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--text-muted);
            margin-top: 16px;
            margin-bottom: 8px;
            padding-bottom: 5px;
            border-bottom: 1px solid var(--border);
        }}
        .file-info {{
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.75rem;
            background: var(--bg-elevated);
            padding: 8px 10px;
            border-radius: 8px;
            border: 1px solid var(--border);
            color: var(--text-secondary);
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            gap: 4px 8px;
            word-break: break-word;
        }}
        .file-lines {{
            white-space: nowrap;
            color: var(--text-muted);
        }}
        @media (max-width: 1180px) {{
            #details-panel {{ width: 320px; padding: 16px 16px; }}
            .search-wrap {{ width: 175px; min-width: 140px; }}
            .seg-btn {{ padding: 0 8px; font-size: 0.74rem; }}
        }}
        pre {{
            background: var(--bg-code);
            padding: 10px 12px;
            border-radius: 8px;
            overflow-x: auto;
            border: 1px solid var(--border);
        }}
        code {{
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.75rem;
            color: var(--text);
        }}
        .docstring {{
            font-size: 0.79rem;
            line-height: 1.55;
            color: var(--text-secondary);
            background: var(--bg-elevated);
            padding: 10px 12px;
            border-radius: 8px;
            border-left: 3px solid var(--border-strong);
            white-space: pre-wrap;
        }}
        ul.connections {{ list-style: none; display: flex; flex-direction: column; gap: 5px; }}
        .connection-item {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 0.79rem;
            background: var(--bg-elevated);
            border: 1px solid var(--border);
            border-radius: 7px;
            padding: 7px 10px;
            cursor: pointer;
        }}
        .connection-item:hover {{ background: var(--bg-elevated-hover); border-color: var(--border-strong); }}
        .type-text {{ margin-left: auto; font-size: 0.68rem; color: var(--text-muted); }}
        .no-connections {{ font-size: 0.76rem; color: var(--text-muted); font-style: italic; }}
        ::-webkit-scrollbar {{ width: 6px; height: 6px; }}
        ::-webkit-scrollbar-thumb {{ background: var(--border-strong); border-radius: 3px; }}
        @media (max-width: 1320px) {{
            .kpi-pill {{ display: none; }}
        }}
        @media (max-width: 1080px) {{
            #details-panel {{ width: 320px; }}
        }}
    </style>
</head>
<body>
    <div id="app-container">
        <div id="graph-container">
            <div id="top-toolbar">
                <div class="bar-pill" role="tablist" aria-label="Graph granularity">
                    <button class="seg-btn active" data-view="components" type="button">Components</button>
                    <button class="seg-btn" data-view="files" type="button">Files</button>
                    <button class="seg-btn" data-view="symbols" type="button">Symbols</button>
                </div>

                <div class="bar-pill search-wrap">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <circle cx="11" cy="11" r="8"></circle>
                        <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
                    </svg>
                    <input id="symbol-search" type="text" placeholder="Search symbols..." autocomplete="off" />
                    <span class="kbd">/</span>
                    <div id="search-results"></div>
                </div>

                <div class="bar-pill filter-wrap">
                    <select id="component-filter" aria-label="Filter by component">
                        <option value="">All Components ({summary["components"]})</option>
                    </select>
                </div>

                <div class="bar-pill">
                    <button id="btn-tests" class="seg-btn" type="button">Hide Tests</button>
                    <button id="btn-color" class="seg-btn" type="button">Color: Cluster</button>
                    <button id="btn-table" class="seg-btn" type="button">Table</button>
                </div>

                <button id="btn-theme" class="bar-pill icon-pill" type="button" title="Switch to light theme" aria-label="Toggle color theme">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                        <circle cx="12" cy="12" r="4"></circle>
                        <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path>
                    </svg>
                </button>
            </div>

            <div id="drill-banner">
                <span id="drill-text">Focused Component</span>
                <button id="drill-clear" type="button" title="Back to Components">×</button>
            </div>

            <canvas id="graph-canvas"></canvas>
            <div id="hover-tip"><div class="tip-title"></div><div class="tip-sub"></div></div>

            <div id="bottom-bar">
                <div id="legend-bar" class="bar-pill legend-pill"></div>
                <div class="bar-pill">
                    <button id="btn-zoom-out" class="zoom-btn" type="button" title="Zoom out">−</button>
                    <button id="btn-zoom-fit" class="seg-btn" type="button" title="Fit view">Fit</button>
                    <button id="btn-zoom-in" class="zoom-btn" type="button" title="Zoom in">+</button>
                </div>
            </div>

            <div id="table-view" aria-label="Symbol table view">
                <div class="table-scroll">
                    <table class="symbol-table">
                        <thead>
                            <tr>
                                <th style="width:24%">Name</th>
                                <th style="width:8%">Type</th>
                                <th style="width:22%">Component</th>
                                <th style="width:26%">Location</th>
                                <th style="width:6%;text-align:right">In</th>
                                <th style="width:6%;text-align:right">Out</th>
                                <th style="width:8%;text-align:right">Deg</th>
                            </tr>
                        </thead>
                        <tbody id="symbol-table-body"></tbody>
                    </table>
                </div>
            </div>
        </div>

        <aside id="details-panel">
            <div class="header-section">
                <div>
                    <h2>Codegraph Gen</h2>
                    <p class="subtitle">Architecture Explorer</p>
                </div>
                <button id="pin-chip" type="button" title="Pinned — click to unpin" aria-label="Unpin selected node">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                        <path d="M12 17v5"></path>
                        <path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"></path>
                    </svg>
                </button>
            </div>

            <div class="sidebar-kpi-row">
                <div class="sidebar-kpi"><b>{summary["files"]}</b><span>Files</span></div>
                <div class="sidebar-kpi"><b>{summary["symbols"]}</b><span>Symbols</span></div>
                <div class="sidebar-kpi"><b>{summary["edges"]}</b><span>Edges</span></div>
                <div class="sidebar-kpi"><b>{summary["components"]}</b><span>Modules</span></div>
            </div>

            <div id="panel-placeholder">
                <div class="hint-card">
                    <b>Overview-first topology:</b> start in <b>Components</b> to see module boundaries, <b>double-click</b> any module to drill into its symbols, or switch to <b>Files</b> / <b>Symbols</b>. Scroll to zoom · drag nodes to arrange.
                </div>
                <div class="section-title" style="margin-top:4px">
                    <span id="hubs-heading">Top Modules</span>
                    <span>Connections</span>
                </div>
                <ul id="top-hubs-list" class="hub-list"></ul>
            </div>

            <div id="panel-content">
                <div class="badge-row">
                    <span class="badge badge-type">
                        <span id="node-type-dot" class="swatch"></span>
                        <span id="node-type-badge">component</span>
                    </span>
                    <span id="node-component-badge" class="badge">Component</span>
                </div>
                <h3 id="node-name" style="font-size:1.1rem;font-weight:700;letter-spacing:-0.02em;word-break:break-word;"></h3>
                <button id="drill-btn" type="button">Inspect Symbols in This Component →</button>

                <div class="degree-row">
                    <div class="degree-tile"><div id="stat-in" class="d-val">0</div><div class="d-lbl">Incoming</div></div>
                    <div class="degree-tile"><div id="stat-out" class="d-val">0</div><div class="d-lbl">Outgoing</div></div>
                    <div class="degree-tile"><div id="stat-deg" class="d-val">0</div><div class="d-lbl">Degree</div></div>
                </div>

                <div class="section-title"><span>Location / Scope</span></div>
                <div id="node-file" class="file-info"></div>

                <div id="signature-container">
                    <div class="section-title"><span id="sig-heading">Signature</span></div>
                    <pre><code id="node-signature"></code></pre>
                </div>

                <div class="section-title"><span>Details</span></div>
                <div id="node-docstring" class="docstring"></div>

                <div class="section-title">
                    <span>Incoming Dependencies</span>
                    <span id="incoming-count">0</span>
                </div>
                <ul id="node-incoming" class="connections"></ul>

                <div class="section-title">
                    <span>Outgoing Dependencies</span>
                    <span id="outgoing-count">0</span>
                </div>
                <ul id="node-outgoing" class="connections"></ul>
            </div>
        </aside>
    </div>

    <script>
        const DATA = {payload_json};

        // Cohesive low-glare categorical palettes (dark / light)
        const CLUSTER_PALETTE_DARK = [
            '#5b9cf6', '#8b7cf6', '#2dd4bf', '#f59e0b',
            '#f472b6', '#38bdf8', '#a3e635', '#fb923c',
        ];
        const CLUSTER_PALETTE_LIGHT = [
            '#2563eb', '#6d28d9', '#0d9488', '#d97706',
            '#db2777', '#0284c7', '#65a30d', '#ea580c',
        ];
        const TYPE_COLORS_DARK = {{
            component: '#5b9cf6',
            file: '#5b9cf6',
            class: '#a78bfa',
            struct: '#a78bfa',
            interface: '#a78bfa',
            enum: '#a78bfa',
            function: '#2dd4bf',
            method: '#fb923c',
        }};
        const TYPE_COLORS_LIGHT = {{
            component: '#2563eb',
            file: '#2563eb',
            class: '#7c3aed',
            struct: '#7c3aed',
            interface: '#7c3aed',
            enum: '#7c3aed',
            function: '#0d9488',
            method: '#ea580c',
        }};

        // Map components & directories to harmonized cluster hues by package name
        const COMP_COLOR_INDEX = new Map();
        const prefixBucket = new Map();
        const shortNameBucket = new Map();
        DATA.components.forEach((comp) => {{
            const prefix = comp.split(' (')[0] || comp;
            if (!prefixBucket.has(prefix)) {{
                const idx = prefixBucket.size;
                prefixBucket.set(prefix, idx);
                const tail = shortGroupName(prefix);
                if (!shortNameBucket.has(tail)) shortNameBucket.set(tail, idx);
            }}
            COMP_COLOR_INDEX.set(comp, prefixBucket.get(prefix));
        }});
        const DIR_COLOR_INDEX = new Map();
        (DATA.views.files.nodes || []).forEach((fn) => {{
            const dg = fn.dirGroup || '';
            if (!dg || DIR_COLOR_INDEX.has(dg)) return;
            if (shortNameBucket.has(dg)) {{
                DIR_COLOR_INDEX.set(dg, shortNameBucket.get(dg));
            }} else {{
                const idx = prefixBucket.size + DIR_COLOR_INDEX.size;
                DIR_COLOR_INDEX.set(dg, idx);
            }}
        }});

        function escapeHtml(val) {{
            return String(val ?? '')
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/"/g, '&quot;');
        }}

        function contrastText(hex) {{
            const h = (hex || '#5b9cf6').replace('#', '');
            if (h.length !== 6) return '#ffffff';
            const r = parseInt(h.slice(0, 2), 16) / 255;
            const g = parseInt(h.slice(2, 4), 16) / 255;
            const b = parseInt(h.slice(4, 6), 16) / 255;
            const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            return lum > 0.55 ? '#08111b' : '#ffffff';
        }}

        function compactPath(filePath) {{
            const s = String(filePath || '');
            const parts = s.split('/').filter(Boolean);
            if (parts.length <= 2) return s;
            const tail = parts.slice(-2).join('/');
            return tail.length <= 24 ? '…/' + tail : '…/' + parts[parts.length - 1];
        }}

        function shortGroupName(prefix) {{
            const parts = String(prefix || '').split('/').filter(Boolean);
            return parts.length ? parts[parts.length - 1] : prefix;
        }}

        // Runtime state
        const state = {{
            view: 'components',
            theme: 'dark',
            colorMode: 'cluster',
            hideTests: Boolean(DATA.summary.hasTests),
            activeComponent: '',
            hoveredId: null,
            pinnedId: null,
            camX: 0,
            camY: 0,
            scale: 1,
            width: 800,
            height: 600,
            dpr: window.devicePixelRatio || 1,
            isPanning: false,
            dragNode: null,
            dragMoved: false,
            lastMx: 0,
            lastMy: 0,
        }};

        // Active view lookup structures
        let viewNodes = [];
        let viewEdges = [];
        let nodeById = new Map();
        let inAdj = new Map();
        let outAdj = new Map();
        let clusterHalos = [];

        const canvas = document.getElementById('graph-canvas');
        const ctx = canvas.getContext('2d');
        const tipEl = document.getElementById('hover-tip');

        function isDark() {{ return state.theme !== 'light'; }}

        function nodeColor(node) {{
            const pal = isDark() ? CLUSTER_PALETTE_DARK : CLUSTER_PALETTE_LIGHT;
            if (state.view === 'files') {{
                if (state.colorMode === 'cluster' && node.dirGroup && DIR_COLOR_INDEX.has(node.dirGroup)) {{
                    return pal[DIR_COLOR_INDEX.get(node.dirGroup) % pal.length];
                }}
                const cidx = COMP_COLOR_INDEX.get(node.component) ?? 0;
                return pal[cidx % pal.length];
            }}
            if (state.colorMode === 'type' && state.view !== 'components') {{
                const map = isDark() ? TYPE_COLORS_DARK : TYPE_COLORS_LIGHT;
                return map[node.type] || '#94a3b8';
            }}
            const idx = COMP_COLOR_INDEX.get(node.component) ?? 0;
            return pal[idx % pal.length];
        }}

        function activeSizeMetric(node) {{
            if (state.view === 'components' && state.hideTests && node.prodSizeMetric != null) {{
                return node.prodSizeMetric;
            }}
            return node.sizeMetric || 1;
        }}

        function nodeRadius(node) {{
            if (state.view === 'components') {{
                return 11 + Math.min(Math.sqrt(activeSizeMetric(node)) * 2.35, 17);
            }}
            if (state.view === 'files') {{
                return 6.5 + Math.min(Math.sqrt(node.degree + (node.sizeMetric || 1) * 0.4) * 1.9, 13.5);
            }}
            return 4.0 + Math.min(Math.sqrt(node.degree) * 1.75, 12.0);
        }}

        function worldToScreen(wx, wy) {{
            return [
                state.width * 0.5 + (wx - state.camX) * state.scale,
                state.height * 0.5 + (wy - state.camY) * state.scale,
            ];
        }}

        function screenToWorld(sx, sy) {{
            return [
                state.camX + (sx - state.width * 0.5) / state.scale,
                state.camY + (sy - state.height * 0.5) / state.scale,
            ];
        }}

        function rebuildActiveDataset() {{
            const raw = DATA.views[state.view];
            const visibleSet = new Set();
            viewNodes = raw.nodes.filter(n => {{
                if (state.hideTests && n.isTest) return false;
                visibleSet.add(n.id);
                return true;
            }});
            nodeById = new Map(viewNodes.map(n => [n.id, n]));
            const useProdCompEdges = state.view === 'components' && state.hideTests && raw.edges.some(e => (e.prodWeight || 0) > 0);
            viewEdges = raw.edges
                .filter(e => visibleSet.has(e.source) && visibleSet.has(e.target) && (!useProdCompEdges || (e.prodWeight || 0) > 0))
                .map(e => useProdCompEdges ? Object.assign({{}}, e, {{ weight: e.prodWeight }}) : e);

            inAdj = new Map();
            outAdj = new Map();
            viewNodes.forEach(n => {{
                inAdj.set(n.id, []);
                outAdj.set(n.id, []);
            }});
            viewEdges.forEach(e => {{
                outAdj.get(e.source).push(e);
                inAdj.get(e.target).push(e);
            }});

            // Precompute cluster halo centroids for Symbols view semantic zoom
            clusterHalos = [];
            if (state.view === 'symbols') {{
                const buckets = new Map();
                viewNodes.forEach(n => {{
                    if (!buckets.has(n.component)) buckets.set(n.component, []);
                    buckets.get(n.component).push(n);
                }});
                buckets.forEach((members, comp) => {{
                    if (members.length < 3) return;
                    let cx = 0, cy = 0;
                    members.forEach(m => {{ cx += m.x; cy += m.y; }});
                    cx /= members.length;
                    cy /= members.length;
                    let maxR = 0;
                    members.forEach(m => {{
                        const d = Math.hypot(m.x - cx, m.y - cy);
                        if (d > maxR) maxR = d;
                    }});
                    clusterHalos.push({{
                        component: comp,
                        label: comp.includes('(') ? comp.split('(')[1].replace(')', '') : comp,
                        x: cx,
                        y: cy,
                        r: Math.max(0.08, Math.min(maxR * 0.92, 0.36)),
                        count: members.length,
                    }});
                }});
            }}

            if (state.pinnedId && !nodeById.has(state.pinnedId)) {{
                state.pinnedId = null;
                document.getElementById('pin-chip').style.display = 'none';
            }}
            updateHubsPlaceholder();
            updateLegend();
            if (document.getElementById('table-view').classList.contains('open')) {{
                renderTableRows();
            }}
        }}

        function fitToView(targetNodes) {{
            const list = (targetNodes && targetNodes.length) ? targetNodes : viewNodes;
            if (!list.length) return;
            let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
            list.forEach(n => {{
                if (n.x < minX) minX = n.x;
                if (n.x > maxX) maxX = n.x;
                if (n.y < minY) minY = n.y;
                if (n.y > maxY) maxY = n.y;
            }});
            const spanX = Math.max(maxX - minX, 0.35);
            const spanY = Math.max(maxY - minY, 0.35);
            const padX = 110;
            const padTop = 95;
            const padBot = 80;
            const availW = Math.max(state.width - padX * 2, 160);
            const availH = Math.max(state.height - padTop - padBot, 160);
            state.scale = Math.min(availW / spanX, availH / spanY) * 0.92;
            state.camX = (minX + maxX) * 0.5;
            state.camY = (minY + maxY) * 0.5 - (padTop - padBot) * 0.35 / state.scale;
            requestRender();
        }}

        function updateLegend() {{
            const el = document.getElementById('legend-bar');
            const focusId = state.pinnedId || state.hoveredId;
            if (focusId) {{
                el.innerHTML = `
                    <span class="legend-item"><span class="line-swatch" style="background:var(--in-color)"></span>Incoming</span>
                    <span class="legend-item"><span class="line-swatch" style="background:var(--out-color)"></span>Outgoing</span>
                    <span class="legend-item" style="color:var(--text-muted)">Click empty space to clear</span>
                `;
                return;
            }}
            if (state.view === 'files') {{
                const pal = isDark() ? CLUSTER_PALETTE_DARK : CLUSTER_PALETTE_LIGHT;
                const activeDirs = new Set(viewNodes.map(n => n.dirGroup).filter(Boolean));
                const groups = Array.from(DIR_COLOR_INDEX.entries())
                    .filter(([dg]) => activeDirs.has(dg))
                    .slice(0, 5);
                const swatches = groups
                    .map(([dg, idx]) => {{
                        const col = pal[idx % pal.length];
                        return `<span class="legend-item"><span class="swatch" style="background:${{col}}"></span>${{escapeHtml(dg)}}</span>`;
                    }})
                    .join('');
                const hint = state.colorMode === 'cluster'
                    ? 'Colored by directory · Cross-file dependencies'
                    : 'Colored by logical component';
                const sep = swatches ? '<span class="legend-sep">·</span>' : '';
                el.innerHTML = `${{swatches}}${{sep}}<span class="legend-item" style="color:var(--text-muted)">${{hint}}</span>`;
            }} else if (state.colorMode === 'type' && state.view !== 'components') {{
                const pal = isDark() ? TYPE_COLORS_DARK : TYPE_COLORS_LIGHT;
                el.innerHTML = `
                    <span class="legend-item"><span class="swatch" style="background:${{pal.file}}"></span>File</span>
                    <span class="legend-item"><span class="swatch" style="background:${{pal.class}}"></span>Class / Type</span>
                    <span class="legend-item"><span class="swatch" style="background:${{pal.function}}"></span>Function</span>
                    <span class="legend-item"><span class="swatch" style="background:${{pal.method}}"></span>Method</span>
                `;
            }} else {{
                const pal = isDark() ? CLUSTER_PALETTE_DARK : CLUSTER_PALETTE_LIGHT;
                const groups = Array.from(prefixBucket.entries()).slice(0, 4);
                const swatches = groups
                    .map(([prefix, idx]) => {{
                        const col = pal[idx % pal.length];
                        return `<span class="legend-item"><span class="swatch" style="background:${{col}}"></span>${{escapeHtml(shortGroupName(prefix))}}</span>`;
                    }})
                    .join('');
                const hint = state.view === 'components'
                    ? 'Double-click module to drill down'
                    : (state.view === 'files'
                        ? 'Cross-file dependencies'
                        : 'Zoom in for symbol labels');
                const sep = swatches ? '<span class="legend-sep">·</span>' : '';
                el.innerHTML = `${{swatches}}${{sep}}<span class="legend-item" style="color:var(--text-muted)">${{hint}}</span>`;
            }}
        }}

        function drawArrowhead(x, y, angle, size, color) {{
            ctx.save();
            ctx.translate(x, y);
            ctx.rotate(angle);
            ctx.beginPath();
            ctx.moveTo(0, 0);
            ctx.lineTo(-size, -size * 0.48);
            ctx.lineTo(-size * 0.72, 0);
            ctx.lineTo(-size, size * 0.48);
            ctx.closePath();
            ctx.fillStyle = color;
            ctx.fill();
            ctx.restore();
        }}

        let rafPending = false;
        function requestRender() {{
            if (!rafPending) {{
                rafPending = true;
                requestAnimationFrame(() => {{
                    rafPending = false;
                    render();
                }});
            }}
        }}

        function render() {{
            const w = state.width;
            const h = state.height;
            const dark = isDark();

            ctx.save();
            ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);

            // 1. Calm ambient background + subtle spatial dot grid
            ctx.fillStyle = dark ? '#090e1a' : '#f8fafc';
            ctx.fillRect(0, 0, w, h);

            if (dark) {{
                const grad = ctx.createRadialGradient(w * 0.5, h * 0.48, 20, w * 0.5, h * 0.48, Math.max(w, h) * 0.65);
                grad.addColorStop(0, 'rgba(30, 58, 110, 0.14)');
                grad.addColorStop(1, 'rgba(9, 14, 26, 0)');
                ctx.fillStyle = grad;
                ctx.fillRect(0, 0, w, h);
            }}

            const gridStep = 34;
            const offX = ((w * 0.5 - state.camX * state.scale) % gridStep + gridStep) % gridStep;
            const offY = ((h * 0.5 - state.camY * state.scale) % gridStep + gridStep) % gridStep;
            ctx.fillStyle = dark ? 'rgba(148, 163, 184, 0.065)' : 'rgba(15, 23, 42, 0.055)';
            for (let gx = offX; gx < w; gx += gridStep) {{
                for (let gy = offY; gy < h; gy += gridStep) {{
                    ctx.fillRect(gx, gy, 1.2, 1.2);
                }}
            }}

            const focusId = state.pinnedId || state.hoveredId;
            const hasFocus = Boolean(focusId && nodeById.has(focusId));
            const focusNeighbors = new Set();
            if (hasFocus) {{
                focusNeighbors.add(focusId);
                (inAdj.get(focusId) || []).forEach(e => focusNeighbors.add(e.source));
                (outAdj.get(focusId) || []).forEach(e => focusNeighbors.add(e.target));
            }}

            // 2. Soft cluster halos in Symbols view (semantic zoom background)
            if (state.view === 'symbols' && clusterHalos.length) {{
                clusterHalos.forEach(halo => {{
                    if (state.activeComponent && halo.component !== state.activeComponent) return;
                    const [sx, sy] = worldToScreen(halo.x, halo.y);
                    const sr = halo.r * state.scale;
                    if (sr < 18 || sx + sr < 0 || sx - sr > w || sy + sr < 0 || sy - sr > h) return;
                    const pal = dark ? CLUSTER_PALETTE_DARK : CLUSTER_PALETTE_LIGHT;
                    const c = pal[(COMP_COLOR_INDEX.get(halo.component) ?? 0) % pal.length];
                    ctx.beginPath();
                    ctx.arc(sx, sy, sr, 0, Math.PI * 2);
                    ctx.fillStyle = c + (hasFocus ? '06' : (dark ? '0d' : '0c'));
                    ctx.fill();
                }});
            }}

            // 3. Curved edges (recessive resting state, illuminated 1-hop on focus)
            const inColor = dark ? '#38bdf8' : '#0284c7';
            const outColor = dark ? '#fb923c' : '#ea580c';
            const baseEdgeColor = dark ? 'rgba(148, 163, 184, ' : 'rgba(71, 85, 105, ';
            const restAlpha = state.view === 'components' ? 0.22 : (state.view === 'files' ? 0.16 : 0.075);
            let maxCompWeight = 1;
            if (state.view === 'components') {{
                for (let i = 0; i < viewEdges.length; i++) {{
                    const ew = viewEdges[i].weight || 1;
                    if (ew > maxCompWeight) maxCompWeight = ew;
                }}
            }}
            const logMaxCompWeight = Math.log1p(maxCompWeight) || 1;

            const highlightedEdges = [];
            for (let i = 0; i < viewEdges.length; i++) {{
                const e = viewEdges[i];
                const u = nodeById.get(e.source);
                const v = nodeById.get(e.target);
                if (!u || !v) continue;

                const isIn = hasFocus && e.target === focusId;
                const isOut = hasFocus && e.source === focusId;
                if (isIn || isOut) {{
                    highlightedEdges.push({{ e, u, v, isIn }});
                    continue;
                }}

                const compOk = !state.activeComponent || (u.component === state.activeComponent && v.component === state.activeComponent);
                const wNorm = state.view === 'components'
                    ? Math.log1p(e.weight || 1) / logMaxCompWeight
                    : 0.5;
                const baseA = state.view === 'components'
                    ? (0.075 + 0.34 * Math.pow(wNorm, 1.35))
                    : restAlpha;
                const alpha = hasFocus ? 0.022 : (compOk ? baseA : 0.025);
                if (alpha < 0.02) continue;

                const [x0, y0] = worldToScreen(u.x, u.y);
                const [x1, y1] = worldToScreen(v.x, v.y);
                if ((x0 < -40 && x1 < -40) || (x0 > w + 40 && x1 > w + 40) || (y0 < -40 && y1 < -40) || (y0 > h + 40 && y1 > h + 40)) continue;

                const mx = (x0 + x1) * 0.5;
                const my = (y0 + y1) * 0.5;
                const dx = x1 - x0;
                const dy = y1 - y0;
                const dist = Math.hypot(dx, dy) || 1;
                const curve = Math.min(dist * 0.14, 42);
                const cx = mx - (dy / dist) * curve;
                const cy = my + (dx / dist) * curve;

                ctx.beginPath();
                ctx.moveTo(x0, y0);
                ctx.quadraticCurveTo(cx, cy, x1, y1);
                ctx.strokeStyle = baseEdgeColor + alpha.toFixed(3) + ')';
                ctx.lineWidth = state.view === 'components'
                    ? (0.75 + Math.pow(wNorm, 1.2) * 2.9)
                    : (state.view === 'files' ? Math.min(0.85 + Math.log1p(e.weight) * 0.45, 2.2) : 0.8);
                ctx.stroke();

                const showRestArrow = state.view === 'components' && !hasFocus && dist > 38 && ((e.weight || 1) >= 3 || viewEdges.length <= 45);
                if (showRestArrow) {{
                    const vr = nodeRadius(v) + 3;
                    const tEnd = Math.max(0.55, 1 - vr / dist);
                    const ax = (1 - tEnd) * (1 - tEnd) * x0 + 2 * (1 - tEnd) * tEnd * cx + tEnd * tEnd * x1;
                    const ay = (1 - tEnd) * (1 - tEnd) * y0 + 2 * (1 - tEnd) * tEnd * cy + tEnd * tEnd * y1;
                    const tx = 2 * (1 - tEnd) * (cx - x0) + 2 * tEnd * (x1 - cx);
                    const ty = 2 * (1 - tEnd) * (cy - y0) + 2 * tEnd * (y1 - cy);
                    drawArrowhead(ax, ay, Math.atan2(ty, tx), 5.5, baseEdgeColor + Math.min(0.75, alpha * 1.4).toFixed(3) + ')');
                }}
            }}

            // Highlighted 1-hop edges drawn crisp on top
            highlightedEdges.forEach(({{ e, u, v, isIn }}) => {{
                const [x0, y0] = worldToScreen(u.x, u.y);
                const [x1, y1] = worldToScreen(v.x, v.y);
                const dx = x1 - x0;
                const dy = y1 - y0;
                const dist = Math.hypot(dx, dy) || 1;
                const curve = Math.min(dist * 0.16, 48);
                const cx = (x0 + x1) * 0.5 - (dy / dist) * curve;
                const cy = (y0 + y1) * 0.5 + (dx / dist) * curve;
                const col = isIn ? inColor : outColor;

                ctx.beginPath();
                ctx.moveTo(x0, y0);
                ctx.quadraticCurveTo(cx, cy, x1, y1);
                ctx.strokeStyle = col;
                ctx.lineWidth = state.view === 'components'
                    ? Math.min(1.6 + Math.log1p(e.weight) * 0.9, 4.4)
                    : 1.7;
                ctx.stroke();

                const vr = nodeRadius(v) + 4;
                const tEnd = Math.max(0.5, 1 - vr / dist);
                const ax = (1 - tEnd) * (1 - tEnd) * x0 + 2 * (1 - tEnd) * tEnd * cx + tEnd * tEnd * x1;
                const ay = (1 - tEnd) * (1 - tEnd) * y0 + 2 * (1 - tEnd) * tEnd * cy + tEnd * tEnd * y1;
                const tx = 2 * (1 - tEnd) * (cx - x0) + 2 * tEnd * (x1 - cx);
                const ty = 2 * (1 - tEnd) * (cy - y0) + 2 * tEnd * (y1 - cy);
                drawArrowhead(ax, ay, Math.atan2(ty, tx), 7.5, col);
            }});

            // 4. Clean uniform circular nodes with subtle glow on hubs
            const ringCol = dark ? '#090e1a' : '#f8fafc';
            const sortedDraw = viewNodes.slice().sort((a, b) => {{
                const fa = (a.id === focusId ? 2 : (focusNeighbors.has(a.id) ? 1 : 0));
                const fb = (b.id === focusId ? 2 : (focusNeighbors.has(b.id) ? 1 : 0));
                return fa - fb || a.degree - b.degree;
            }});

            for (let i = 0; i < sortedDraw.length; i++) {{
                const n = sortedDraw[i];
                const [sx, sy] = worldToScreen(n.x, n.y);
                const r = nodeRadius(n);
                if (sx + r + 20 < 0 || sx - r - 20 > w || sy + r + 20 < 0 || sy - r - 20 > h) continue;

                const compOk = !state.activeComponent || n.component === state.activeComponent;
                const focusOk = !hasFocus || focusNeighbors.has(n.id);
                const active = compOk && focusOk;
                const isPrimary = n.id === focusId;
                const col = nodeColor(n);

                ctx.save();
                ctx.globalAlpha = active ? 0.96 : 0.12;

                // Soft ambient halo on focused node or big component/hub nodes
                if (isPrimary || (active && (state.view === 'components' || n.degree >= 25))) {{
                    ctx.beginPath();
                    ctx.arc(sx, sy, r + (isPrimary ? 8 : 5), 0, Math.PI * 2);
                    ctx.fillStyle = col + (isPrimary ? '38' : '1c');
                    ctx.fill();
                }}

                ctx.beginPath();
                ctx.arc(sx, sy, r, 0, Math.PI * 2);
                ctx.fillStyle = col;
                ctx.fill();

                ctx.lineWidth = isPrimary ? 2.5 : 1.5;
                ctx.strokeStyle = isPrimary ? (dark ? '#ffffff' : '#0f172a') : ringCol;
                ctx.stroke();

                // Show member count cleanly inside component spheres with WCAG-aware contrast
                if (state.view === 'components' && r >= 11) {{
                    ctx.fillStyle = contrastText(col);
                    ctx.font = (r < 16 ? '700 9.5px' : '700 10.5px') + ' -apple-system, BlinkMacSystemFont, Inter, sans-serif';
                    ctx.textAlign = 'center';
                    ctx.textBaseline = 'middle';
                    ctx.fillText(String(activeSizeMetric(n) || ''), sx, sy + 0.5);
                }}
                ctx.restore();
            }}

            // 5. Semantic Zoom Labels (collision-free screen-space greedy placement)
            const placedBoxes = [];
            const toolbarEl = document.getElementById('top-toolbar');
            const topBound = toolbarEl ? Math.max(58, toolbarEl.getBoundingClientRect().bottom + 8) : 58;
            const pillBorder = dark ? 'rgba(148, 163, 184, 0.14)' : 'rgba(15, 23, 42, 0.08)';
            function tryDrawLabel(text, sx, sy, font, textCol, bgCol, priority, avoidNodes, selfId) {{
                ctx.font = font;
                const tw = ctx.measureText(text).width;
                const th = 15;
                const padX = 4;
                const bx = sx - tw * 0.5 - padX;
                const by = sy - th * 0.5;
                const bw = tw + padX * 2;
                const bh = th;
                if (bx < 6 || bx + bw > w - 6 || by < topBound || by + bh > h - 52) return false;
                if (!priority) {{
                    for (let k = 0; k < placedBoxes.length; k++) {{
                        const b = placedBoxes[k];
                        if (bx < b[0] + b[2] + 2 && bx + bw + 2 > b[0] && by < b[1] + b[3] + 1 && by + bh + 1 > b[1]) {{
                            return false;
                        }}
                    }}
                    if (avoidNodes) {{
                        for (let k = 0; k < avoidNodes.length; k++) {{
                            const an = avoidNodes[k];
                            if (an.id === selfId) continue;
                            const clampX = Math.max(bx, Math.min(an.sx, bx + bw));
                            const clampY = Math.max(by, Math.min(an.sy, by + bh));
                            const ddx = an.sx - clampX;
                            const ddy = an.sy - clampY;
                            if (ddx * ddx + ddy * ddy < (an.r + 1.5) * (an.r + 1.5)) {{
                                return false;
                            }}
                        }}
                    }}
                }}
                placedBoxes.push([bx, by, bw, bh]);
                if (bgCol) {{
                    ctx.fillStyle = bgCol;
                    ctx.beginPath();
                    ctx.roundRect(bx, by, bw, bh, 5);
                    ctx.fill();
                    ctx.strokeStyle = pillBorder;
                    ctx.lineWidth = 0.75;
                    ctx.stroke();
                }}
                ctx.fillStyle = textCol;
                ctx.textAlign = 'center';
                ctx.textBaseline = 'middle';
                ctx.fillText(text, sx, sy + 0.5);
                return true;
            }}

            const labelText = dark ? '#e2e8f0' : '#0f172a';
            const labelSub = dark ? 'rgba(226, 232, 240, 0.84)' : 'rgba(15, 23, 42, 0.82)';
            const pillBg = dark ? 'rgba(9, 14, 26, 0.84)' : 'rgba(255, 255, 255, 0.90)';

            function placeNodeLabel(text, sx, sy, nr, font, textCol, bgCol, avoidNodes, selfId, gap) {{
                ctx.font = font;
                const halfW = ctx.measureText(text).width * 0.5 + 4;
                const diagX = nr * 0.7 + halfW * 0.85 + 3;
                const diagY = nr * 0.7 + gap * 0.85;
                const candidates = [
                    [sx, sy + nr + gap],
                    [sx, sy - nr - gap],
                    [sx + nr + halfW + 4, sy],
                    [sx - nr - halfW - 4, sy],
                    [sx + diagX, sy + diagY],
                    [sx - diagX, sy + diagY],
                    [sx + diagX, sy - diagY],
                    [sx - diagX, sy - diagY],
                ];
                for (let c = 0; c < candidates.length; c++) {{
                    if (tryDrawLabel(text, candidates[c][0], candidates[c][1], font, textCol, bgCol, false, avoidNodes, selfId)) {{
                        return true;
                    }}
                }}
                return false;
            }}

            if (hasFocus) {{
                // Always label focused node + its connected neighbors
                const fNode = nodeById.get(focusId);
                const [fx, fy] = worldToScreen(fNode.x, fNode.y);
                tryDrawLabel(fNode.label, fx, fy + nodeRadius(fNode) + 12, '600 11.5px -apple-system, Inter, sans-serif', labelText, pillBg, true);
                Array.from(focusNeighbors)
                    .filter(id => id !== focusId)
                    .map(id => nodeById.get(id))
                    .filter(Boolean)
                    .sort((a, b) => b.degree - a.degree)
                    .slice(0, 24)
                    .forEach(nb => {{
                        const [nx, ny] = worldToScreen(nb.x, nb.y);
                        const nr = nodeRadius(nb);
                        const font = '500 10.5px -apple-system, Inter, sans-serif';
                        placeNodeLabel(nb.label, nx, ny, nr, font, labelSub, pillBg, null, nb.id, 10);
                    }});
            }} else if (state.view === 'components') {{
                const compCircles = viewNodes.map(n => {{
                    const [nx, ny] = worldToScreen(n.x, n.y);
                    return {{ id: n.id, sx: nx, sy: ny, r: nodeRadius(n) }};
                }});
                viewNodes
                    .slice()
                    .sort((a, b) => activeSizeMetric(b) - activeSizeMetric(a))
                    .forEach(n => {{
                        const [sx, sy] = worldToScreen(n.x, n.y);
                        const nr = nodeRadius(n);
                        const font = '500 11px -apple-system, Inter, sans-serif';
                        placeNodeLabel(n.label, sx, sy, nr, font, labelText, pillBg, compCircles, n.id, 12);
                    }});
            }} else if (state.view === 'files') {{
                const fileCircles = viewNodes
                    .filter(n => !state.activeComponent || n.component === state.activeComponent)
                    .map(n => {{
                        const [nx, ny] = worldToScreen(n.x, n.y);
                        return {{ id: n.id, sx: nx, sy: ny, r: nodeRadius(n) }};
                    }});
                viewNodes
                    .slice()
                    .sort((a, b) => b.degree - a.degree)
                    .forEach(n => {{
                        if (state.activeComponent && n.component !== state.activeComponent) return;
                        const [sx, sy] = worldToScreen(n.x, n.y);
                        const nr = nodeRadius(n);
                        const font = '500 10.5px -apple-system, Inter, sans-serif';
                        placeNodeLabel(n.label, sx, sy, nr, font, labelSub, pillBg, fileCircles, n.id, 10);
                    }});
            }} else {{
                // Symbols semantic zoom: zoomed out -> cluster names; zoomed in -> individual symbols
                const zoomRatio = state.scale / Math.max(Math.min(w, h) * 0.35, 120);
                if (zoomRatio < 1.5 && !state.activeComponent) {{
                    clusterHalos
                        .slice()
                        .sort((a, b) => b.count - a.count)
                        .forEach(halo => {{
                            const [sx, sy] = worldToScreen(halo.x, halo.y);
                            tryDrawLabel(halo.label, sx, sy, '600 11px -apple-system, Inter, sans-serif', labelText, pillBg, false);
                        }});
                }} else {{
                    viewNodes
                        .slice()
                        .sort((a, b) => b.degree - a.degree)
                        .forEach(n => {{
                            if (state.activeComponent && n.component !== state.activeComponent) return;
                            const [sx, sy] = worldToScreen(n.x, n.y);
                            tryDrawLabel(n.label, sx, sy + nodeRadius(n) + 10, '500 10.5px -apple-system, Inter, sans-serif', labelSub, pillBg, false);
                        }});
                }}
            }}

            ctx.restore();
        }}

        function hitTest(sx, sy) {{
            for (let i = viewNodes.length - 1; i >= 0; i--) {{
                const n = viewNodes[i];
                const [nx, ny] = worldToScreen(n.x, n.y);
                const r = Math.max(nodeRadius(n) + 4, 8);
                if ((sx - nx) * (sx - nx) + (sy - ny) * (sy - ny) <= r * r) {{
                    return n;
                }}
            }}
            return null;
        }}

        function renderConnectionList(listEl, edges, isIncoming) {{
            listEl.innerHTML = '';
            if (!edges.length) {{
                const li = document.createElement('li');
                li.className = 'no-connections';
                li.textContent = 'None';
                listEl.appendChild(li);
                return;
            }}
            const sorted = edges.slice().sort((a, b) => (b.weight || 1) - (a.weight || 1));
            sorted.forEach(e => {{
                const otherId = isIncoming ? e.source : e.target;
                const other = nodeById.get(otherId);
                if (!other) return;
                const li = document.createElement('li');
                li.className = 'connection-item';
                li.innerHTML = `
                    <span class="swatch" style="background:${{nodeColor(other)}}"></span>
                    <b>${{escapeHtml(other.label)}}</b>
                    <span class="type-text">${{e.weight > 1 ? e.weight + '× ' : ''}}${{escapeHtml(e.relation)}}</span>
                `;
                li.addEventListener('click', () => focusNode(other.id, true));
                listEl.appendChild(li);
            }});
        }}

        function showNodeDetails(node) {{
            if (!node) return;
            document.getElementById('node-name').textContent = node.fullName || node.label;
            document.getElementById('node-type-badge').textContent = node.type;
            document.getElementById('node-type-dot').style.background = nodeColor(node);
            document.getElementById('node-component-badge').textContent = node.component || 'Unassigned';
            document.getElementById('node-file').innerHTML =
                `<span>${{escapeHtml(node.source_file)}}</span><span class="file-lines">· ${{escapeHtml(node.lines)}}</span>`;

            const inc = inAdj.get(node.id) || [];
            const out = outAdj.get(node.id) || [];
            document.getElementById('stat-in').textContent = inc.length;
            document.getElementById('stat-out').textContent = out.length;
            document.getElementById('stat-deg').textContent = inc.length + out.length;

            const drillBtn = document.getElementById('drill-btn');
            if (state.view === 'components') {{
                drillBtn.style.display = 'block';
                drillBtn.onclick = () => drillIntoComponent(node.id);
            }} else {{
                drillBtn.style.display = 'none';
            }}

            const sigWrap = document.getElementById('signature-container');
            document.getElementById('sig-heading').textContent =
                state.view === 'components' ? 'Key Symbols' : 'Definition Signature';
            if (node.signature) {{
                document.getElementById('node-signature').textContent = node.signature;
                sigWrap.style.display = 'block';
            }} else {{
                sigWrap.style.display = 'none';
            }}

            const docEl = document.getElementById('node-docstring');
            if (node.docstring) {{
                docEl.textContent = node.docstring;
            }} else {{
                docEl.innerHTML = '<i>No additional details.</i>';
            }}

            document.getElementById('incoming-count').textContent = inc.length;
            document.getElementById('outgoing-count').textContent = out.length;
            renderConnectionList(document.getElementById('node-incoming'), inc, true);
            renderConnectionList(document.getElementById('node-outgoing'), out, false);

            document.getElementById('panel-placeholder').style.display = 'none';
            document.getElementById('panel-content').style.display = 'block';
        }}

        function setPinned(nodeId) {{
            state.pinnedId = nodeId;
            document.getElementById('pin-chip').style.display = nodeId ? 'inline-flex' : 'none';
            if (!nodeId) {{
                document.getElementById('panel-content').style.display = 'none';
                document.getElementById('panel-placeholder').style.display = 'flex';
            }}
            updateLegend();
            requestRender();
        }}

        function syncToolbarOffsets() {{
            const toolbarEl = document.getElementById('top-toolbar');
            if (!toolbarEl) return;
            const bottom = Math.ceil(toolbarEl.getBoundingClientRect().bottom);
            const topOffset = Math.max(60, bottom + 10);
            document.getElementById('table-view').style.top = topOffset + 'px';
            document.getElementById('drill-banner').style.top = topOffset + 'px';
        }}

        function setTableOpen(open) {{
            const tableEl = document.getElementById('table-view');
            const btnTable = document.getElementById('btn-table');
            const bottomBar = document.getElementById('bottom-bar');
            tableEl.classList.toggle('open', open);
            btnTable.classList.toggle('active', open);
            bottomBar.classList.toggle('hidden', open);
            if (open) {{
                syncToolbarOffsets();
                renderTableRows();
            }}
        }}

        function focusNode(nodeId, animateZoom) {{
            const node = nodeById.get(nodeId);
            if (!node) return;
            setTableOpen(false);
            showNodeDetails(node);
            setPinned(nodeId);
            if (animateZoom) {{
                state.camX = node.x;
                state.camY = node.y;
                state.scale = Math.max(state.scale, Math.min(state.width, state.height) * 0.72);
                requestRender();
            }}
        }}

        function drillIntoComponent(compName) {{
            state.view = 'symbols';
            state.activeComponent = compName;
            document.querySelectorAll('[data-view]').forEach(b =>
                b.classList.toggle('active', b.dataset.view === 'symbols')
            );
            document.getElementById('component-filter').value = compName;
            document.getElementById('drill-text').textContent = 'Component: ' + compName;
            document.getElementById('drill-banner').style.display = 'inline-flex';
            setPinned(null);
            rebuildActiveDataset();
            const members = viewNodes.filter(n => n.component === compName);
            fitToView(members.length ? members : viewNodes);
        }}

        function viewDegree(node) {{
            return (inAdj.get(node.id) || []).length + (outAdj.get(node.id) || []).length;
        }}

        function updateHubsPlaceholder() {{
            const heading = document.getElementById('hubs-heading');
            heading.textContent = state.view === 'components'
                ? 'Most Connected Modules'
                : (state.view === 'files' ? 'Most Connected Files' : 'Top Hub Symbols');
            const list = document.getElementById('top-hubs-list');
            list.innerHTML = '';
            const ranked = viewNodes
                .slice()
                .sort((a, b) => (viewDegree(b) - viewDegree(a)) || ((b.sizeMetric || 0) - (a.sizeMetric || 0)))
                .slice(0, 8);
            ranked.forEach(item => {{
                const li = document.createElement('li');
                li.className = 'hub-item';
                const deg = viewDegree(item);
                li.innerHTML = `
                    <span class="swatch" style="background:${{nodeColor(item)}}"></span>
                    <b style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${{escapeHtml(item.label)}}</b>
                    <span class="hub-deg">${{deg}}</span>
                `;
                li.addEventListener('click', () => focusNode(item.id, true));
                list.appendChild(li);
            }});
        }}

        function renderTableRows() {{
            const tbody = document.getElementById('symbol-table-body');
            const rows = viewNodes
                .filter(n => !state.activeComponent || n.component === state.activeComponent)
                .sort((a, b) => (viewDegree(b) - viewDegree(a)) || a.label.localeCompare(b.label));
            tbody.innerHTML = '';
            rows.forEach(n => {{
                const inCnt = (inAdj.get(n.id) || []).length;
                const outCnt = (outAdj.get(n.id) || []).length;
                const deg = inCnt + outCnt;
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td title="${{escapeHtml(n.label)}}"><div class="tbl-name-cell"><span class="swatch" style="background:${{nodeColor(n)}}"></span><b>${{escapeHtml(n.label)}}</b></div></td>
                    <td>${{escapeHtml(n.type)}}</td>
                    <td style="color:var(--text-secondary)" title="${{escapeHtml(n.component)}}">${{escapeHtml(n.component)}}</td>
                    <td style="font-family:ui-monospace,Menlo,monospace;font-size:0.73rem;color:var(--text-secondary)" title="${{escapeHtml(n.source_file)}}">${{escapeHtml(n.source_file)}}</td>
                    <td class="num">${{inCnt}}</td>
                    <td class="num">${{outCnt}}</td>
                    <td class="num"><b>${{deg}}</b></td>
                `;
                tr.addEventListener('click', () => focusNode(n.id, true));
                tbody.appendChild(tr);
            }});
        }}

        let hasInitializedCanvas = false;
        function resizeCanvas() {{
            const rect = document.getElementById('graph-container').getBoundingClientRect();
            const nextW = Math.max(rect.width, 200);
            const nextH = Math.max(rect.height, 200);
            const sizeChanged = hasInitializedCanvas && (Math.abs(nextW - state.width) > 4 || Math.abs(nextH - state.height) > 4);
            state.width = nextW;
            state.height = nextH;
            state.dpr = window.devicePixelRatio || 1;
            canvas.width = Math.floor(state.width * state.dpr);
            canvas.height = Math.floor(state.height * state.dpr);
            hasInitializedCanvas = true;
            syncToolbarOffsets();
            if (sizeChanged && !state.pinnedId && !state.dragNode) {{
                fitToView();
            }} else {{
                requestRender();
            }}
        }}

        // Pointer interactions (pan, zoom, drag node, click-to-pin, double-click drilldown)
        canvas.addEventListener('wheel', (e) => {{
            e.preventDefault();
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const [wx, wy] = screenToWorld(mx, my);
            const factor = Math.exp(-e.deltaY * 0.0014);
            state.scale = Math.max(40, Math.min(state.scale * factor, 4800));
            state.camX = wx - (mx - state.width * 0.5) / state.scale;
            state.camY = wy - (my - state.height * 0.5) / state.scale;
            requestRender();
        }}, {{ passive: false }});

        canvas.addEventListener('mousedown', (e) => {{
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            state.lastMx = mx;
            state.lastMy = my;
            state.dragMoved = false;
            const hit = hitTest(mx, my);
            if (hit) {{
                state.dragNode = hit;
            }} else {{
                state.isPanning = true;
            }}
            canvas.classList.add('dragging');
        }});

        window.addEventListener('mousemove', (e) => {{
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            if (state.dragNode) {{
                const dx = mx - state.lastMx;
                const dy = my - state.lastMy;
                if (Math.abs(dx) > 2 || Math.abs(dy) > 2) state.dragMoved = true;
                state.dragNode.x += dx / state.scale;
                state.dragNode.y += dy / state.scale;
                state.lastMx = mx;
                state.lastMy = my;
                requestRender();
                return;
            }}
            if (state.isPanning) {{
                const dx = mx - state.lastMx;
                const dy = my - state.lastMy;
                if (Math.abs(dx) > 2 || Math.abs(dy) > 2) state.dragMoved = true;
                state.camX -= dx / state.scale;
                state.camY -= dy / state.scale;
                state.lastMx = mx;
                state.lastMy = my;
                requestRender();
                return;
            }}

            if (mx >= 0 && mx <= state.width && my >= 0 && my <= state.height) {{
                const hit = hitTest(mx, my);
                canvas.classList.toggle('pointer', Boolean(hit));
                const nextHover = hit ? hit.id : null;
                if (nextHover !== state.hoveredId) {{
                    state.hoveredId = nextHover;
                    if (hit && !state.pinnedId) showNodeDetails(hit);
                    updateLegend();
                    requestRender();
                }}
                if (hit) {{
                    tipEl.querySelector('.tip-title').textContent = hit.label;
                    tipEl.querySelector('.tip-sub').textContent =
                        `${{hit.type}} · In ${{(inAdj.get(hit.id) || []).length}} · Out ${{(outAdj.get(hit.id) || []).length}}`;
                    tipEl.style.left = Math.min(mx + 14, state.width - 260) + 'px';
                    tipEl.style.top = Math.max(62, my - 12) + 'px';
                    tipEl.style.display = 'block';
                }} else {{
                    tipEl.style.display = 'none';
                }}
            }}
        }});

        window.addEventListener('mouseup', (e) => {{
            const moved = state.dragMoved;
            const dragged = state.dragNode;
            state.dragNode = null;
            state.isPanning = false;
            canvas.classList.remove('dragging');
            if (moved) return;

            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            if (mx < 0 || mx > state.width || my < 0 || my > state.height) return;
            const hit = dragged || hitTest(mx, my);
            if (hit) {{
                if (state.pinnedId === hit.id) {{
                    setPinned(null);
                }} else {{
                    showNodeDetails(hit);
                    setPinned(hit.id);
                }}
            }} else if (state.pinnedId) {{
                setPinned(null);
            }}
        }});

        canvas.addEventListener('dblclick', (e) => {{
            if (state.view !== 'components') return;
            const rect = canvas.getBoundingClientRect();
            const hit = hitTest(e.clientX - rect.left, e.clientY - rect.top);
            if (hit) drillIntoComponent(hit.id);
        }});

        // Wire toolbar controls
        function initUI() {{
            const sel = document.getElementById('component-filter');
            DATA.components.forEach(comp => {{
                const opt = document.createElement('option');
                opt.value = comp;
                opt.textContent = comp;
                sel.appendChild(opt);
            }});
            sel.addEventListener('change', () => {{
                state.activeComponent = sel.value;
                document.getElementById('drill-banner').style.display = 'none';
                if (state.activeComponent && state.view === 'components') {{
                    focusNode(state.activeComponent, true);
                }} else {{
                    requestRender();
                    if (document.getElementById('table-view').classList.contains('open')) renderTableRows();
                }}
            }});

            document.querySelectorAll('[data-view]').forEach(btn => {{
                btn.addEventListener('click', () => {{
                    state.view = btn.dataset.view;
                    document.querySelectorAll('[data-view]').forEach(b => b.classList.toggle('active', b === btn));
                    document.getElementById('drill-banner').style.display = 'none';
                    setPinned(null);
                    rebuildActiveDataset();
                    fitToView();
                }});
            }});

            const btnTests = document.getElementById('btn-tests');
            btnTests.classList.toggle('active', state.hideTests);
            btnTests.textContent = state.hideTests ? 'Prod Only' : 'All + Tests';
            btnTests.addEventListener('click', () => {{
                state.hideTests = !state.hideTests;
                btnTests.classList.toggle('active', state.hideTests);
                btnTests.textContent = state.hideTests ? 'Prod Only' : 'All + Tests';
                rebuildActiveDataset();
                fitToView();
            }});

            const btnColor = document.getElementById('btn-color');
            btnColor.addEventListener('click', () => {{
                state.colorMode = state.colorMode === 'cluster' ? 'type' : 'cluster';
                btnColor.textContent = state.colorMode === 'cluster' ? 'Color: Cluster' : 'Color: Type';
                updateHubsPlaceholder();
                updateLegend();
                requestRender();
            }});

            const btnTable = document.getElementById('btn-table');
            const tableEl = document.getElementById('table-view');
            btnTable.addEventListener('click', () => {{
                setTableOpen(!tableEl.classList.contains('open'));
            }});

            const SUN_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"></circle><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path></svg>`;
            const MOON_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>`;
            const btnTheme = document.getElementById('btn-theme');
            function syncThemeButton() {{
                const light = state.theme === 'light';
                btnTheme.innerHTML = light ? MOON_ICON : SUN_ICON;
                btnTheme.title = light ? 'Switch to dark theme' : 'Switch to light theme';
            }}
            syncThemeButton();
            btnTheme.addEventListener('click', () => {{
                state.theme = state.theme === 'dark' ? 'light' : 'dark';
                document.documentElement.setAttribute('data-theme', state.theme);
                syncThemeButton();
                updateHubsPlaceholder();
                updateLegend();
                requestRender();
            }});

            document.getElementById('pin-chip').addEventListener('click', () => setPinned(null));
            document.getElementById('drill-clear').addEventListener('click', () => {{
                state.activeComponent = '';
                document.getElementById('component-filter').value = '';
                document.getElementById('drill-banner').style.display = 'none';
                state.view = 'components';
                document.querySelectorAll('[data-view]').forEach(b => b.classList.toggle('active', b.dataset.view === 'components'));
                setPinned(null);
                rebuildActiveDataset();
                fitToView();
            }});

            document.getElementById('btn-zoom-in').addEventListener('click', () => {{
                state.scale = Math.min(state.scale * 1.28, 4800);
                requestRender();
            }});
            document.getElementById('btn-zoom-out').addEventListener('click', () => {{
                state.scale = Math.max(state.scale / 1.28, 40);
                requestRender();
            }});
            document.getElementById('btn-zoom-fit').addEventListener('click', () => {{
                setPinned(null);
                fitToView();
            }});

            // Live search across current view + all symbols
            const searchInput = document.getElementById('symbol-search');
            const resultsBox = document.getElementById('search-results');
            searchInput.addEventListener('input', () => {{
                const q = searchInput.value.trim().toLowerCase();
                if (!q) {{ resultsBox.style.display = 'none'; return; }}
                const pool = DATA.views.symbols.nodes;
                const hits = pool
                    .filter(n => (!state.hideTests || !n.isTest) && (
                        n.label.toLowerCase().includes(q) ||
                        n.source_file.toLowerCase().includes(q) ||
                        n.component.toLowerCase().includes(q)
                    ))
                    .sort((a, b) => b.degree - a.degree)
                    .slice(0, 12);
                resultsBox.innerHTML = '';
                if (!hits.length) {{
                    resultsBox.innerHTML = '<div class="search-item" style="color:var(--text-muted);cursor:default">No matching symbols</div>';
                }} else {{
                    hits.forEach(hit => {{
                        const div = document.createElement('div');
                        div.className = 'search-item';
                        div.innerHTML = `<span class="swatch" style="background:${{nodeColor(hit)}}"></span><span>${{escapeHtml(hit.label)}}</span><span class="search-item-meta" title="${{escapeHtml(hit.source_file)}}">${{escapeHtml(compactPath(hit.source_file))}}</span>`;
                        div.addEventListener('click', () => {{
                            resultsBox.style.display = 'none';
                            searchInput.value = hit.label;
                            if (state.view !== 'symbols') {{
                                state.view = 'symbols';
                                document.querySelectorAll('[data-view]').forEach(b => b.classList.toggle('active', b.dataset.view === 'symbols'));
                                rebuildActiveDataset();
                            }}
                            focusNode(hit.id, true);
                        }});
                        resultsBox.appendChild(div);
                    }});
                }}
                resultsBox.style.display = 'block';
            }});

            document.addEventListener('keydown', (e) => {{
                if (e.key === '/' && document.activeElement !== searchInput) {{
                    e.preventDefault();
                    searchInput.focus();
                }} else if (e.key === 'Escape') {{
                    resultsBox.style.display = 'none';
                    searchInput.blur();
                }}
            }});
            document.addEventListener('click', (e) => {{
                if (!e.target.closest('.search-wrap')) resultsBox.style.display = 'none';
            }});
        }}

        const containerEl = document.getElementById('graph-container');
        if (typeof ResizeObserver !== 'undefined') {{
            new ResizeObserver(resizeCanvas).observe(containerEl);
        }} else {{
            window.addEventListener('resize', resizeCanvas);
        }}

        // Respect optional URL hash (#components, #files, #symbols)
        const initialHash = (window.location.hash || '').replace('#', '').toLowerCase();
        if (['components', 'files', 'symbols'].includes(initialHash)) {{
            state.view = initialHash;
            document.querySelectorAll('[data-view]').forEach(b =>
                b.classList.toggle('active', b.dataset.view === initialHash)
            );
        }}

        initUI();
        rebuildActiveDataset();
        resizeCanvas();
        fitToView();
    </script>
</body>
</html>
"""


def generate_visualization(
    workspace_dir: Path, output_dir: Path, open_browser: bool = True
) -> Path:
    """Export an interactive HTML5 Canvas visualization from the built knowledge graph."""
    G, node_to_component = _load_graph_for_visualization(workspace_dir, output_dir)
    datasets = _build_view_datasets(G, node_to_component)
    html = _build_canvas_html(datasets)

    export_path = output_dir / "graph.html"
    export_path.parent.mkdir(parents=True, exist_ok=True)
    export_path.write_text(html, encoding="utf-8")

    if open_browser:
        webbrowser.open(f"file://{export_path}")

    return export_path
