import json
from pathlib import Path

import networkx as nx
from click.testing import CliRunner

from codegraph_gen.__main__ import cli
from codegraph_gen.visualizer import _compute_layout, generate_visualization


def test_layout_dominant_component_not_collapsed_by_isolates():
    G = nx.DiGraph()
    for i in range(40):
        G.add_node(f"main_{i}", type="function", label=f"main_{i}")
    for i in range(39):
        G.add_edge(f"main_{i}", f"main_{i + 1}", relation="calls")
    G.add_edge("main_0", "main_20", relation="calls")
    G.add_edge("main_10", "main_30", relation="calls")

    # Add disconnected 2-node pair and 1-node isolate
    G.add_node("sat_a", type="file", label="sat_a")
    G.add_node("sat_b", type="function", label="sat_b")
    G.add_edge("sat_a", "sat_b", relation="contains")
    G.add_node("iso", type="file", label="__init__.py")

    node_to_comp = {f"main_{i}": f"comp_{i // 10}" for i in range(40)}
    pos = _compute_layout(G, node_to_component=node_to_comp)

    assert len(pos) == G.number_of_nodes()

    all_xs = [pos[n][0] for n in G.nodes()]
    all_ys = [pos[n][1] for n in G.nodes()]
    main_xs = [pos[f"main_{i}"][0] for i in range(40)]
    main_ys = [pos[f"main_{i}"][1] for i in range(40)]

    total_span = max(max(all_xs) - min(all_xs), max(all_ys) - min(all_ys))
    main_span = max(max(main_xs) - min(main_xs), max(main_ys) - min(main_ys))
    assert total_span > 0
    assert main_span / total_span >= 0.75


def test_layout_multiple_equal_components_grid_and_edge_cases():
    assert _compute_layout(nx.DiGraph()) == {}

    single = nx.DiGraph()
    single.add_node("only")
    assert _compute_layout(single) == {"only": (0.0, 0.0)}

    # Three equal disconnected triangles should pack into distinct grid cells
    G = nx.DiGraph()
    for grp in ("a", "b", "c"):
        for i in range(3):
            G.add_node(f"{grp}_{i}")
        G.add_edge(f"{grp}_0", f"{grp}_1")
        G.add_edge(f"{grp}_1", f"{grp}_2")
        G.add_edge(f"{grp}_2", f"{grp}_0")

    pos = _compute_layout(G)
    assert len(pos) == 9
    centers = [
        (
            sum(pos[f"{grp}_{i}"][0] for i in range(3)) / 3,
            sum(pos[f"{grp}_{i}"][1] for i in range(3)) / 3,
        )
        for grp in ("a", "b", "c")
    ]
    # Component centers must be well separated
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dist = (
                (centers[i][0] - centers[j][0]) ** 2
                + (centers[i][1] - centers[j][1]) ** 2
            ) ** 0.5
            assert dist >= 1.5


def test_generate_visualization_html_responsive(tmp_path: Path):
    out_dir = tmp_path / ".codegraph"
    out_dir.mkdir()
    payload = {
        "nodes": [
            {"id": "a.py", "label": "a.py", "type": "file", "source_file": "a.py"},
            {
                "id": "a.py::foo",
                "label": "foo",
                "type": "function",
                "source_file": "a.py",
            },
            {
                "id": "iso.py",
                "label": "iso.py",
                "type": "file",
                "source_file": "iso.py",
            },
        ],
        "edges": [{"source": "a.py", "target": "a.py::foo", "relation": "contains"}],
        "components": [{"id": 0, "name": "core", "members": ["a.py", "a.py::foo"]}],
    }
    (out_dir / "graph.json").write_text(json.dumps(payload), encoding="utf-8")

    html_path = generate_visualization(tmp_path, out_dir, open_browser=False)
    html = html_path.read_text(encoding="utf-8")
    assert '<canvas id="graph-canvas">' in html
    assert 'data-view="components"' in html
    assert 'data-view="files"' in html
    assert 'data-view="symbols"' in html
    assert "ResizeObserver" in html
    assert "min-width: 0" in html
    assert 'id="symbol-search"' in html
    assert 'id="component-filter"' in html
    assert 'id="table-view"' in html
    assert 'id="btn-theme"' in html
    assert "escapeHtml" in html
    assert "cdn.plot.ly" not in html


def test_cli_vis_alias(tmp_path: Path):
    runner = CliRunner()

    help_result = runner.invoke(cli, ["--help"])
    assert help_result.exit_code == 0
    assert "visualize (vis)" in help_result.output

    vis_help = runner.invoke(cli, ["vis", "--help"])
    assert vis_help.exit_code == 0
    assert "Usage: cli visualize" in vis_help.output

    out_dir = tmp_path / ".codegraph"
    out_dir.mkdir()
    payload = {
        "nodes": [
            {"id": "a.py", "label": "a.py", "type": "file", "source_file": "a.py"},
        ],
        "edges": [],
        "components": [{"id": 0, "name": "core", "members": ["a.py"]}],
    }
    (out_dir / "graph.json").write_text(json.dumps(payload), encoding="utf-8")

    vis_result = runner.invoke(cli, ["vis", str(tmp_path), "--no-open"])
    assert vis_result.exit_code == 0
    assert (out_dir / "graph.html").exists()


def test_files_view_disambiguates_duplicate_filenames():
    from codegraph_gen.visualizer import _build_view_datasets

    G = nx.DiGraph()
    G.add_node(
        "src/parser/base.py",
        type="file",
        label="base.py",
        source_file="src/parser/base.py",
    )
    G.add_node(
        "src/strategy/base.py",
        type="file",
        label="base.py",
        source_file="src/strategy/base.py",
    )
    G.add_node(
        "src/unique.py",
        type="file",
        label="unique.py",
        source_file="src/unique.py",
    )
    datasets = _build_view_datasets(G, {})
    labels = {n["id"]: n["label"] for n in datasets["views"]["files"]["nodes"]}
    assert labels["src/parser/base.py"] == "parser/base.py"
    assert labels["src/strategy/base.py"] == "strategy/base.py"
    assert labels["src/unique.py"] == "unique.py"


def test_components_view_separates_prod_edges_and_preserves_inline_is_test(
    tmp_path: Path,
):
    from codegraph_gen.analyzer import (
        AnalysisResult,
        calculate_inter_component_dependencies,
    )
    from codegraph_gen.export_json import graph_to_export_dict, write_graph_json
    from codegraph_gen.visualizer import (
        _build_view_datasets,
        _load_graph_for_visualization,
    )

    G = nx.DiGraph()
    G.add_node("src/cfg.py", type="file", label="cfg.py", source_file="src/cfg.py")
    G.add_node(
        "src/cfg.py::Config", type="class", label="Config", source_file="src/cfg.py"
    )
    G.add_node(
        "src/parser/cpp.py",
        type="file",
        label="cpp.py",
        source_file="src/parser/cpp.py",
    )
    G.add_node(
        "src/parser/cpp.py::CppVisitor",
        type="class",
        label="CppVisitor",
        source_file="src/parser/cpp.py",
    )
    G.add_node(
        "src/cfg.py::inline_test",
        type="function",
        label="inline_test",
        source_file="src/cfg.py",
        is_test=True,
    )
    G.add_edge("src/cfg.py", "src/cfg.py::Config", relation="contains")
    G.add_edge("src/cfg.py", "src/cfg.py::inline_test", relation="contains")
    G.add_edge(
        "src/parser/cpp.py", "src/parser/cpp.py::CppVisitor", relation="contains"
    )
    # Only the inline test connects cfg component to parser component
    G.add_edge(
        "src/cfg.py::inline_test",
        "src/parser/cpp.py::CppVisitor",
        relation="calls",
    )

    components = {
        1: ["src/cfg.py", "src/cfg.py::Config", "src/cfg.py::inline_test"],
        2: ["src/parser/cpp.py", "src/parser/cpp.py::CppVisitor"],
    }
    comp_names = {1: "src (Config)", 2: "src/parser (CppVisitor)"}

    prod_deps = calculate_inter_component_dependencies(
        G, components, exclude_tests=True
    )
    assert prod_deps[1] == {}

    out_dir = tmp_path / ".codegraph"
    payload = graph_to_export_dict(
        G,
        components,
        {1: 0.5, 2: 0.5},
        comp_names,
        AnalysisResult(god_nodes=[], cycles=[], inter_comp_deps=prod_deps),
    )
    write_graph_json(out_dir / "graph.json", payload)

    loaded_G, node_to_comp = _load_graph_for_visualization(tmp_path, out_dir)
    assert loaded_G.nodes["src/cfg.py::inline_test"]["is_test"] is True

    datasets = _build_view_datasets(loaded_G, node_to_comp)
    file_nodes = {n["id"]: n for n in datasets["views"]["files"]["nodes"]}
    assert file_nodes["src/parser/cpp.py"]["label"] == "parser/cpp.py"
    assert file_nodes["src/parser/cpp.py"]["dirGroup"] == "parser"

    comp_nodes = {n["id"]: n for n in datasets["views"]["components"]["nodes"]}
    assert comp_nodes["src (Config)"]["sizeMetric"] == 3
    assert comp_nodes["src (Config)"]["prodSizeMetric"] == 2

    comp_edges = datasets["views"]["components"]["edges"]
    assert len(comp_edges) == 1
    assert comp_edges[0]["weight"] == 1
    assert comp_edges[0]["prodWeight"] == 0
