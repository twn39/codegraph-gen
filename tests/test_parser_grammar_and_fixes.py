"""Grammar node validity guard for all parsers + Rust/TS/Kotlin/Dart regression tests."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import tree_sitter

import codegraph_gen.parser
from codegraph_gen.builder import build_graph
from codegraph_gen.parser import _PARSER_REGISTRY, get_parser


def _build(lang: str, workspace: Path, files: dict[str, str]):
    parser = get_parser(lang)
    extractions = []
    for rel, source in files.items():
        path = workspace / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source.strip() + "\n", encoding="utf-8")
        extractions.append(parser.parse_file(path, workspace))
    return build_graph(extractions, workspace)


def test_all_parsers_only_reference_real_tree_sitter_node_kinds():
    """Guard against typoed/nonexistent tree-sitter AST node kinds in every parser."""
    parser_dir = Path(inspect.getfile(codegraph_gen.parser)).parent
    file_langs: dict[Path, list[tree_sitter.Language]] = {}

    for lang_name in sorted(_PARSER_REGISTRY):
        parser = get_parser(lang_name)
        mod_file = Path(inspect.getfile(parser.__class__))
        for attr_val in parser.__dict__.values():
            if isinstance(attr_val, tree_sitter.Language):
                file_langs.setdefault(mod_file, []).append(attr_val)

    def kind_exists(langs: list[tree_sitter.Language], kind: str) -> bool:
        return any(
            L.id_for_node_kind(kind, True) is not None
            or L.id_for_node_kind(kind, False) is not None
            for L in langs
        )

    violations: list[str] = []
    for pfile in sorted(parser_dir.glob("*.py")):
        if pfile.name in ("__init__.py", "base.py", "common.py"):
            continue
        langs = file_langs.get(pfile, [])
        assert langs, f"No tree_sitter.Language attribute found for {pfile.name}"
        tree = ast.parse(pfile.read_text(encoding="utf-8"))

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("visit_"):
                kind = node.name[len("visit_") :]
                if not kind_exists(langs, kind):
                    violations.append(f"{pfile.name}:{node.lineno} dead {node.name}")
            if isinstance(node, ast.Compare):
                left = node.left
                if isinstance(left, ast.Attribute) and left.attr == "type":
                    for comp in node.comparators:
                        strs: list[str] = []
                        if isinstance(comp, ast.Constant) and isinstance(
                            comp.value, str
                        ):
                            strs.append(comp.value)
                        elif isinstance(comp, (ast.Tuple, ast.List, ast.Set)):
                            for elt in comp.elts:
                                if isinstance(elt, ast.Constant) and isinstance(
                                    elt.value, str
                                ):
                                    strs.append(elt.value)
                        for s in strs:
                            if not kind_exists(langs, s):
                                violations.append(
                                    f"{pfile.name}:{node.lineno} dead .type check {s!r}"
                                )

    assert not violations, "Nonexistent tree-sitter node kinds:\n" + "\n".join(
        violations
    )


def test_rust_scoped_use_list_struct_fields_and_cross_file_impl(tmp_path: Path):
    G = _build(
        "rust",
        tmp_path,
        {
            "net.rs": """
pub struct Client {}
impl Client {
    pub fn send(&self) {}
}
pub struct Server {}
""",
            "foo.rs": """
use crate::net::{Client, Server as Srv, self};

pub struct Foo {
    client: Client,
}
""",
            "foo_ext.rs": """
pub trait Runnable {
    fn run(&self);
}

impl Runnable for Foo {
    pub fn run(&self) {
        self.client.send();
    }
}
""",
        },
    )

    assert "foo_ext.rs::Foo.run" in G.nodes
    # Cross-file impl method must have a valid contains edge from foo_ext.rs
    assert G.has_edge("foo_ext.rs", "foo_ext.rs::Foo.run")
    assert G.edges["foo_ext.rs", "foo_ext.rs::Foo.run"]["relation"] == "contains"
    # Cross-file impl Trait for Foo normalizes source to foo.rs::Foo
    assert G.has_edge("foo.rs::Foo", "foo_ext.rs::Runnable")
    assert G.edges["foo.rs::Foo", "foo_ext.rs::Runnable"]["relation"] == "implements"
    # Struct field binding + cross-file impl self.client.send() resolves to Client.send
    assert G.has_edge("foo_ext.rs::Foo.run", "net.rs::Client.send")
    # Grouped use statement resolves import edge from foo.rs to net.rs
    assert G.has_edge("foo.rs", "net.rs")


def test_typescript_interface_extends_class_implements_and_field_projection(
    tmp_path: Path,
):
    G = _build(
        "typescript",
        tmp_path,
        {
            "service.ts": """
export interface Base {
    id: string;
}

export interface Sub extends Base {
    name: string;
}

export class MyService {
    go() {}
}

export class Parent {}

export class Child extends Parent implements Sub {
    private service: MyService;
    run() {
        this.service.go();
    }
}
""",
        },
    )

    assert G.has_edge("service.ts::Sub", "service.ts::Base")
    assert G.edges["service.ts::Sub", "service.ts::Base"]["relation"] == "inherits"
    assert G.has_edge("service.ts::Child", "service.ts::Parent")
    assert G.edges["service.ts::Child", "service.ts::Parent"]["relation"] == "inherits"
    assert G.has_edge("service.ts::Child", "service.ts::Sub")
    assert G.edges["service.ts::Child", "service.ts::Sub"]["relation"] == "implements"
    assert G.has_edge("service.ts::Child.run", "service.ts::MyService.go")


def test_kotlin_docstring_nested_enum_fields_and_extension_fun(tmp_path: Path):
    G = _build(
        "kotlin",
        tmp_path,
        {
            "Service.kt": """
class MyService {
    fun go() {}
}
""",
            "Outer.kt": """
// Outer doc comment
class Outer {
    enum class Mode { FAST }
    val service: MyService = MyService()
    fun execute() {
        service.go()
    }
}
""",
            "OuterExt.kt": """
fun Outer.extra() {
    execute()
}
""",
        },
    )

    assert G.nodes["Outer.kt::Outer"]["docstring"] == "Outer doc comment"
    assert "Outer.kt::Outer.Mode" in G.nodes
    assert G.nodes["Outer.kt::Outer.Mode"]["type"] == "enum"
    assert G.has_edge("Outer.kt::Outer.execute", "Service.kt::MyService.go")
    assert "OuterExt.kt::Outer.extra" in G.nodes
    assert G.has_edge("OuterExt.kt::Outer.extra", "Outer.kt::Outer.execute")


def test_dart_extension_links_to_target_type(tmp_path: Path):
    G = _build(
        "dart",
        tmp_path,
        {
            "point.dart": """
class Point {
    final double x;
    Point(this.x);
}

extension PointExt on Point {
    double doubled() {
        return x;
    }
}
""",
        },
    )

    assert "point.dart::PointExt" in G.nodes
    assert G.has_edge("point.dart::PointExt", "point.dart::Point")
    assert (
        G.edges["point.dart::PointExt", "point.dart::Point"]["relation"] == "inherits"
    )
