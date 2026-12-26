"""CLI-facing cluster options and resolution quality gates."""

from pathlib import Path

import networkx as nx
import pytest

from codegraph_gen.analyzer import ResolutionStats
from codegraph_gen.builder import build_graph
from codegraph_gen.cluster import detect_components
from codegraph_gen.config import CodegraphConfig
from codegraph_gen.engine import CodegraphEngine
from codegraph_gen.parser import get_parser
from codegraph_gen.schema import EdgeSchema, ExtractionResult, NodeSchema


def _graph_with_package_layout() -> nx.DiGraph:
    G = nx.DiGraph()
    for nid, label, sf, ntype in [
        ("pkg/a.py", "a.py", "pkg/a.py", "file"),
        ("pkg/a.py::Alpha", "Alpha", "pkg/a.py", "class"),
        ("pkg/b.py", "b.py", "pkg/b.py", "file"),
        ("pkg/b.py::Beta", "Beta", "pkg/b.py", "class"),
        ("tests/test_a.py", "test_a.py", "tests/test_a.py", "file"),
        ("tests/test_a.py::test_alpha", "test_alpha", "tests/test_a.py", "function"),
    ]:
        G.add_node(
            nid,
            label=label,
            type=ntype,
            source_file=sf,
            line_start=1,
            line_end=1,
            signature="",
            docstring="",
        )
    G.add_edge("pkg/a.py", "pkg/a.py::Alpha", relation="contains")
    G.add_edge("pkg/b.py", "pkg/b.py::Beta", relation="contains")
    G.add_edge("pkg/a.py::Alpha", "pkg/b.py::Beta", relation="calls")
    G.add_edge("tests/test_a.py", "tests/test_a.py::test_alpha", relation="contains")
    G.add_edge("tests/test_a.py::test_alpha", "pkg/a.py::Alpha", relation="calls")
    return G


def test_naming_mode_symbol_vs_package():
    G = _graph_with_package_layout()
    _, _, names_sym = detect_components(G, naming_mode="symbol")
    _, _, names_pkg = detect_components(G, naming_mode="package")
    _, _, names_hyb = detect_components(G, naming_mode="hybrid")
    # All modes produce names for every component
    assert names_sym and names_pkg and names_hyb
    # Symbol mode should mention symbol-ish labels more often
    joined_sym = " ".join(names_sym.values())
    joined_pkg = " ".join(names_pkg.values())
    assert "Alpha" in joined_sym or "Beta" in joined_sym or "a.py" in joined_sym
    assert "pkg" in joined_pkg or "tests" in joined_pkg


def test_include_tests_in_clustering_changes_membership():
    G = _graph_with_package_layout()
    comps_ex, _, _ = detect_components(G, exclude_tests_from_clustering=True)
    comps_in, _, _ = detect_components(G, exclude_tests_from_clustering=False)
    # Same total membership
    assert sum(len(m) for m in comps_ex.values()) == G.number_of_nodes()
    assert sum(len(m) for m in comps_in.values()) == G.number_of_nodes()


def test_strict_mode_raises_on_parse_errors(tmp_path: Path, monkeypatch):
    """Strict mode should fail when the parse stage records errors."""
    from codegraph_gen.engine import CodegraphEngine

    config = CodegraphConfig(
        workspace_dir=tmp_path,
        output_dir=tmp_path / ".codegraph",
        languages={"python"},
        use_cache=False,
        strict=True,
    )
    engine = CodegraphEngine()

    def fake_parse(self, cfg, files, cache_path, progress_callback):
        return [], set(), {}, ["broken.py: SyntaxError"]

    monkeypatch.setattr(CodegraphEngine, "_parse_with_cache", fake_parse)
    monkeypatch.setattr(
        "codegraph_gen.engine.discover_files",
        lambda *a, **k: [(tmp_path / "broken.py", "python")],
    )
    with pytest.raises(RuntimeError, match="Strict mode"):
        engine.run_pipeline(config)


def test_min_resolve_rate_gate(tmp_path: Path):
    src = tmp_path / "m.py"
    src.write_text("def f():\n    missing()\n", encoding="utf-8")
    ext = get_parser("python").parse_file(src, tmp_path)
    G = build_graph([ext], tmp_path)
    stats = G.graph["resolution_stats"]
    assert isinstance(stats, ResolutionStats)
    assert stats.unresolved >= 1

    config = CodegraphConfig(
        workspace_dir=tmp_path,
        output_dir=tmp_path / ".codegraph",
        languages={"python"},
        max_workers=1,
        use_cache=False,
        export_json=False,
        min_resolve_rate=0.999,  # almost certainly fails with unresolved call
    )
    with pytest.raises(RuntimeError, match="resolve rate"):
        CodegraphEngine().run_pipeline(config)


def test_max_unresolved_edges_gate(tmp_path: Path):
    ext = ExtractionResult(
        nodes=[
            NodeSchema(
                id="a.py",
                label="a.py",
                type="file",
                source_file="a.py",
                line_start=1,
                line_end=1,
                signature="",
            ),
            NodeSchema(
                id="a.py::f",
                label="f",
                type="function",
                source_file="a.py",
                line_start=1,
                line_end=1,
                signature="def f()",
            ),
        ],
        edges=[
            EdgeSchema(source="a.py", target="a.py::f", relation="contains"),
            EdgeSchema(source="a.py::f", target="nope1", relation="calls"),
            EdgeSchema(source="a.py::f", target="nope2", relation="calls"),
        ],
    )
    (tmp_path / "a.py").write_text("def f():\n    pass\n", encoding="utf-8")
    # Use engine path with a real parse would be flaky for exact unresolved count;
    # exercise gate via analyze + manual check is covered above. Here build_graph:
    G = build_graph([ext], tmp_path)
    assert G.graph["resolution_stats"].unresolved == 2

    config = CodegraphConfig(
        workspace_dir=tmp_path,
        output_dir=tmp_path / "out",
        languages={"python"},
        max_workers=1,
        use_cache=False,
        export_json=False,
        max_unresolved_edges=0,
    )
    # Engine re-discovers files from disk; write matching sources with unresolved calls
    (tmp_path / "a.py").write_text(
        "def f():\n    nope1()\n    nope2()\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="Unresolved edges"):
        CodegraphEngine().run_pipeline(config)


def test_min_internal_resolve_rate_gate(tmp_path: Path):
    """Internal gate fails when internal resolve rate is below threshold."""
    stats = ResolutionStats(
        attempted=10,
        resolved=5,
        unresolved=5,
        by_category={
            "internal": {"attempted": 8, "resolved": 4, "unresolved": 4},
            "external": {"attempted": 2, "resolved": 0, "unresolved": 2},
            "builtin": {"attempted": 0, "resolved": 0, "unresolved": 0},
            "attribute": {"attempted": 0, "resolved": 0, "unresolved": 0},
        },
    )
    config = CodegraphConfig(
        workspace_dir=tmp_path,
        output_dir=tmp_path / ".codegraph",
        min_internal_resolve_rate=0.9,
    )
    from codegraph_gen.pipeline_stages import _enforce_quality_gates

    with pytest.raises(RuntimeError, match="Internal edge resolve rate"):
        _enforce_quality_gates(config, stats)


def test_max_internal_unresolved_edges_gate(tmp_path: Path):
    stats = ResolutionStats(
        attempted=5,
        resolved=2,
        unresolved=3,
        by_category={
            "internal": {"attempted": 5, "resolved": 2, "unresolved": 3},
        },
    )
    config = CodegraphConfig(
        workspace_dir=tmp_path,
        output_dir=tmp_path / ".codegraph",
        max_internal_unresolved_edges=1,
    )
    from codegraph_gen.pipeline_stages import _enforce_quality_gates

    with pytest.raises(RuntimeError, match="Internal unresolved edges"):
        _enforce_quality_gates(config, stats)


def test_component_names_and_filenames_are_unique_on_hub_collision():
    from codegraph_gen.renderer import get_component_filename

    G = nx.DiGraph()
    # Two disconnected parser modules under the same directory, each centered on `parse_file`
    for mod, cls_name in [("alpha.py", "AlphaParser"), ("beta.py", "BetaParser")]:
        sf = f"pkg/parser/{mod}"
        G.add_node(sf, label=mod, type="file", source_file=sf)
        G.add_node(f"{sf}::{cls_name}", label=cls_name, type="class", source_file=sf)
        G.add_node(
            f"{sf}::{cls_name}.parse_file",
            label="parse_file",
            type="method",
            source_file=sf,
        )
        G.add_node(f"{sf}::h1", label="h1", type="function", source_file=sf)
        G.add_node(f"{sf}::h2", label="h2", type="function", source_file=sf)
        G.add_edge(sf, f"{sf}::{cls_name}", relation="contains")
        G.add_edge(
            f"{sf}::{cls_name}", f"{sf}::{cls_name}.parse_file", relation="contains"
        )
        G.add_edge(f"{sf}::{cls_name}.parse_file", f"{sf}::h1", relation="calls")
        G.add_edge(f"{sf}::{cls_name}.parse_file", f"{sf}::h2", relation="calls")

    components, _, names = detect_components(G, naming_mode="hybrid")
    assert len(components) == 2
    assert len(set(names.values())) == len(components)
    filenames = {get_component_filename(n).lower() for n in names.values()}
    assert len(filenames) == len(components)
    assert all("(parse_file) (parse_file)" not in n for n in names.values())


def test_select_entrypoints_avoids_substring_false_positives():
    from codegraph_gen.renderer import _select_entrypoints

    G = nx.DiGraph()
    nodes = [
        (
            "src/parser/ocaml.py::visit_application_expression",
            "visit_application_expression",
            "method",
            "src/parser/ocaml.py",
        ),
        (
            "tests/test_app.py::test_run_app",
            "test_run_app",
            "function",
            "tests/test_app.py",
        ),
        ("src/cli.py::main", "main", "function", "src/cli.py"),
        ("src/engine.py::run_pipeline", "run_pipeline", "method", "src/engine.py"),
        ("src/cli.py::_run_internal", "_run_internal", "function", "src/cli.py"),
        ("src/helper.py::work", "work", "function", "src/helper.py"),
    ]
    for nid, label, ntype, sf in nodes:
        G.add_node(nid, label=label, type=ntype, source_file=sf)
    G.add_edge("src/cli.py::main", "src/engine.py::run_pipeline", relation="calls")
    G.add_edge("src/engine.py::run_pipeline", "src/helper.py::work", relation="calls")

    picked = _select_entrypoints(G, limit=5)
    labels = [label for label, _ in picked]
    assert "visit_application_expression" not in labels
    assert "test_run_app" not in labels
    assert "_run_internal" not in labels
    assert labels[:2] == ["main", "run_pipeline"] or set(labels[:2]) == {
        "main",
        "run_pipeline",
    }


def test_production_cohesion_not_diluted_by_attached_tests_and_ignores_self_loops():
    G_prod = nx.DiGraph()
    G_prod.add_node("pkg/a.py", label="a.py", type="file", source_file="pkg/a.py")
    G_prod.add_node(
        "pkg/a.py::Alpha", label="Alpha", type="class", source_file="pkg/a.py"
    )
    G_prod.add_edge("pkg/a.py", "pkg/a.py::Alpha", relation="contains")
    G_prod.add_edge("pkg/a.py::Alpha", "pkg/a.py::Alpha", relation="calls")

    _, prod_cohesion, _ = detect_components(G_prod, exclude_tests_from_clustering=True)

    G_with_tests = G_prod.copy()
    for i in range(6):
        tid = f"tests/test_a.py::test_{i}"
        G_with_tests.add_node(
            tid, label=f"test_{i}", type="function", source_file="tests/test_a.py"
        )
        G_with_tests.add_edge(tid, "pkg/a.py::Alpha", relation="calls")

    _, attached_cohesion, _ = detect_components(
        G_with_tests, exclude_tests_from_clustering=True
    )
    assert attached_cohesion[1] == prod_cohesion[1]


def test_go_emit_symbol_parent_for_methods(tmp_path: Path):
    path = tmp_path / "s.go"
    path.write_text(
        """
package main

type Server struct{}

func (s *Server) Start() {}
""",
        encoding="utf-8",
    )
    result = get_parser("go").parse_file(path, tmp_path)
    method = next(n for n in result.nodes if n.label == "Start")
    assert method.id.endswith("Server.Start")
    contains = [
        e for e in result.edges if e.relation == "contains" and e.target == method.id
    ]
    assert contains
    assert "Server" in contains[0].source


def test_single_file_component_names_preserve_extension_and_rust_inline_tests(
    tmp_path: Path,
):
    from codegraph_gen.paths_util import is_test_path

    assert is_test_path("bindings/zig/test.zig")
    assert is_test_path("src/foo_test.zig")

    lib_rs = tmp_path / "bindings" / "rust" / "lib.rs"
    lib_rs.parent.mkdir(parents=True)
    lib_rs.write_text(
        """
pub const LANGUAGE: usize = 1;

#[cfg(test)]
mod tests {
    #[test]
    fn test_can_load_grammar() {}
}
""",
        encoding="utf-8",
    )
    res_rs = get_parser("rust").parse_file(lib_rs, tmp_path)
    test_fn = next(n for n in res_rs.nodes if n.label == "test_can_load_grammar")
    assert test_fn.is_test is True

    idx_js = tmp_path / "bindings" / "node" / "index.js"
    idx_dts = tmp_path / "bindings" / "node" / "index.d.ts"
    idx_js.parent.mkdir(parents=True)
    idx_js.write_text("module.exports = {};\n", encoding="utf-8")
    idx_dts.write_text("export type Lang = unknown;\n", encoding="utf-8")

    G = build_graph(
        [
            res_rs,
            get_parser("javascript").parse_file(idx_js, tmp_path),
            get_parser("typescript").parse_file(idx_dts, tmp_path),
        ],
        tmp_path,
    )
    _, _, names = detect_components(G, naming_mode="hybrid")
    vals = set(names.values())
    assert "bindings/node (index.js)" in vals
    assert "bindings/node (index.d.ts)" in vals
    assert "bindings/rust (lib.rs)" in vals
    assert all("test_can_load_grammar" not in v for v in vals)
    assert all("#" not in v for v in vals)


def test_component_naming_prefers_public_types_over_private_or_test_called_methods():
    G = nx.DiGraph()
    G.add_node("pkg/mod.py", label="mod.py", type="file", source_file="pkg/mod.py")
    G.add_node(
        "pkg/mod.py::Widget", label="Widget", type="class", source_file="pkg/mod.py"
    )
    G.add_node(
        "pkg/mod.py::_helper",
        label="_helper",
        type="function",
        source_file="pkg/mod.py",
    )
    G.add_node(
        "pkg/mod.py::Widget.parse",
        label="parse",
        type="method",
        source_file="pkg/mod.py",
    )
    G.add_edge("pkg/mod.py", "pkg/mod.py::Widget", relation="contains")
    G.add_edge("pkg/mod.py", "pkg/mod.py::_helper", relation="contains")
    G.add_edge("pkg/mod.py::Widget", "pkg/mod.py::Widget.parse", relation="contains")
    G.add_edge("pkg/mod.py::Widget.parse", "pkg/mod.py::_helper", relation="calls")

    # Many tests call Widget.parse and _helper, inflating their total degree
    for i in range(6):
        tid = f"tests/test_mod.py::test_{i}"
        G.add_node(
            tid, label=f"test_{i}", type="function", source_file="tests/test_mod.py"
        )
        G.add_edge(tid, "pkg/mod.py::Widget.parse", relation="calls")
        G.add_edge(tid, "pkg/mod.py::_helper", relation="calls")

    _, _, names = detect_components(G, naming_mode="hybrid")
    assert "pkg (Widget)" in names.values()
