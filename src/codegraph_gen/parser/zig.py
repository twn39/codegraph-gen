import logging
import re
from pathlib import Path

import tree_sitter
import codegraph_tree_sitter_zig

from codegraph_gen.parser.base import (
    ASTParsingContext,
    ASTVisitor,
    BaseParser,
    register_parser,
)
from codegraph_gen.parser.common import VisitorMixin
from codegraph_gen.schema import ExtractionResult, NodeSchema

logger = logging.getLogger(__name__)

_CONTAINER_NODE_TYPES: dict[str, str] = {
    "struct_declaration": "struct",
    "enum_declaration": "enum",
    "union_declaration": "union",
    "opaque_declaration": "struct",
}

_ZIG_PRIMITIVE_TYPES: frozenset[str] = frozenset(
    {
        "void",
        "bool",
        "noreturn",
        "type",
        "anyerror",
        "anyopaque",
        "anyframe",
        "anytype",
        "comptime_int",
        "comptime_float",
        "usize",
        "isize",
        "c_char",
        "c_short",
        "c_ushort",
        "c_int",
        "c_uint",
        "c_long",
        "c_ulong",
        "c_longlong",
        "c_ulonglong",
        "c_longdouble",
        "f16",
        "f32",
        "f64",
        "f80",
        "f128",
    }
)
_ZIG_INT_TYPE_RE = re.compile(r"^[iu]\d+$")


def _clean_zig_type_name(raw: str) -> str:
    """Normalize a Zig type expression like `*const ?Point` or `!Point` to `Point`."""
    text = raw.strip()
    if "!" in text:
        text = text.rsplit("!", 1)[-1].strip()
    while True:
        prev = text
        text = text.lstrip("?*").strip()
        if text.startswith("[]"):
            text = text[2:].strip()
        elif text.startswith("[*"):
            end = text.find("]")
            if end != -1:
                text = text[end + 1 :].strip()
        for qual in ("const ", "volatile ", "allowzero ", "align("):
            if text.startswith(qual):
                if qual == "align(":
                    end = text.find(")")
                    if end != -1:
                        text = text[end + 1 :].strip()
                else:
                    text = text[len(qual) :].strip()
        if text == prev:
            break
    if not text or "(" in text or "{" in text:
        return ""
    leaf = text.rsplit(".", 1)[-1].strip()
    if leaf in _ZIG_PRIMITIVE_TYPES or _ZIG_INT_TYPE_RE.match(leaf):
        return ""
    return leaf


def _extract_import_path(node: tree_sitter.Node, source: bytes) -> str | None:
    """If *node* is `@import("...")`, return the unquoted import path."""
    if node.type != "builtin_function":
        return None
    builtin_id = None
    args_node = None
    for child in node.children:
        if child.type == "builtin_identifier":
            builtin_id = source[child.start_byte : child.end_byte].decode(
                "utf-8", errors="replace"
            )
        elif child.type == "arguments":
            args_node = child
    if builtin_id != "@import" or args_node is None:
        return None
    for child in args_node.children:
        if child.type == "string":
            raw = source[child.start_byte : child.end_byte].decode(
                "utf-8", errors="replace"
            )
            return raw.strip('"')
    return None


class ZigVisitor(VisitorMixin):
    traverser: ASTVisitor

    def __init__(self, ctx: ASTParsingContext, parser: "ZigParser"):
        super().__init__(ctx, parser)
        self.file_node_id = ctx.rel_path
        self._nodes_by_id: dict[str, NodeSchema] = {}

    def add_node(self, node: NodeSchema) -> None:
        super().add_node(node)
        self._nodes_by_id[node.id] = node

    def _record_local_binding(self, var_name: str, type_name: str) -> None:
        if not var_name or var_name == "_" or not type_name:
            return
        owner = self._nodes_by_id.get(self.get_current_parent_id())
        if owner is not None:
            owner.local_bindings[var_name] = type_name

    def _make_symbol_id(self, name: str) -> str:
        parent_id = self.get_current_parent_id()
        if "::" in parent_id:
            return f"{parent_id}.{name}"
        return f"{self.rel_path}::{name}"

    def visit_variable_declaration(self, node: tree_sitter.Node) -> None:
        name = ""
        type_node = node.child_by_field_name("type")
        container_node = None
        value_node = None

        seen_eq = False
        for child in node.children:
            if child.type == "=":
                seen_eq = True
                continue
            if not seen_eq and child.type == "identifier" and not name:
                name = self.get_text(child)
            elif seen_eq and child.is_named:
                value_node = child
                if child.type in _CONTAINER_NODE_TYPES:
                    container_node = child
                break

        # 1. Handle `@import("...")` and `@import("...").Member`
        if value_node is not None:
            direct_import = _extract_import_path(value_node, self.source)
            if direct_import:
                import_map = {name: name} if name and name != "_" else {}
                self.emit_relation(
                    self.file_node_id,
                    direct_import,
                    "imports",
                    import_map=import_map,
                )
                return

            if value_node.type == "field_expression":
                obj = value_node.child_by_field_name("object")
                member = value_node.child_by_field_name("member")
                if obj is not None:
                    nested_import = _extract_import_path(obj, self.source)
                    if nested_import:
                        member_name = self.get_text(member) if member else ""
                        import_map = {}
                        if name and name != "_" and member_name:
                            import_map = {name: member_name}
                        self.emit_relation(
                            self.file_node_id,
                            nested_import,
                            "imports",
                            import_map=import_map,
                        )
                        return

        # 2. Handle container definitions: `const Point = struct { ... };`
        if container_node is not None and name and name != "_":
            sym_type = _CONTAINER_NODE_TYPES[container_node.type]
            parent_id = self.get_current_parent_id()
            symbol_id = self._make_symbol_id(name)
            self.emit_symbol(
                node=node,
                name=name,
                sym_type=sym_type,
                symbol_id=symbol_id,
                parent_id=parent_id,
                signature=self.parser._get_signature(node, self.source),
                docstring=self.parser._get_docstring(node, self.source),
            )
            with self.scope.push(symbol_id, sym_type):
                self.generic_visit(container_node)
            return

        # 3. Record local/variable type bindings
        if name and name != "_":
            if type_node is not None:
                clean_type = _clean_zig_type_name(self.get_text(type_node))
                if clean_type:
                    self._record_local_binding(name, clean_type)
            elif value_node is not None:
                if value_node.type == "call_expression":
                    func_node = value_node.child_by_field_name("function")
                    if func_node is not None:
                        self._record_local_binding(name, self.get_text(func_node))
                elif value_node.type == "struct_initializer":
                    for child in value_node.children:
                        if child.type in ("identifier", "field_expression"):
                            clean_type = _clean_zig_type_name(self.get_text(child))
                            if clean_type:
                                self._record_local_binding(name, clean_type)
                            break

        self.generic_visit(node)

    def visit_container_field(self, node: tree_sitter.Node) -> None:
        name_node = node.child_by_field_name("name")
        type_node = node.child_by_field_name("type")
        if name_node is not None and type_node is not None:
            field_name = self.get_text(name_node)
            field_type = _clean_zig_type_name(self.get_text(type_node))
            if field_name and field_type:
                self._record_local_binding(field_name, field_type)
        self.generic_visit(node)

    def visit_function_declaration(self, node: tree_sitter.Node) -> None:
        body_node = node.child_by_field_name("body")
        if body_node is None:
            return

        name_node = node.child_by_field_name("name")
        if name_node is None:
            self.generic_visit(node)
            return

        func_name = self.get_text(name_node)
        parent_id = self.get_current_parent_id()
        parent_type = self.scope.current_type
        sym_type = (
            "method" if parent_type in ("struct", "enum", "union") else "function"
        )
        symbol_id = self._make_symbol_id(func_name)

        local_bindings: dict[str, str] = {}
        params_node = None
        for child in node.children:
            if child.type == "parameters":
                params_node = child
                break
        if params_node is not None:
            for child in params_node.children:
                if child.type == "parameter":
                    p_name = child.child_by_field_name("name")
                    p_type = child.child_by_field_name("type")
                    if p_name is not None and p_type is not None:
                        clean_type = _clean_zig_type_name(self.get_text(p_type))
                        if clean_type:
                            local_bindings[self.get_text(p_name)] = clean_type

        self.emit_symbol(
            node=node,
            name=func_name,
            sym_type=sym_type,
            symbol_id=symbol_id,
            parent_id=parent_id,
            signature=self.parser._get_signature(node, self.source),
            docstring=self.parser._get_docstring(node, self.source),
            local_bindings=local_bindings,
        )

        body_node = node.child_by_field_name("body")
        with self.scope.push(symbol_id, sym_type):
            if body_node is not None:
                self.generic_visit(body_node)

    def visit_call_expression(self, node: tree_sitter.Node) -> None:
        func_node = node.child_by_field_name("function")
        if func_node is not None:
            callee_name = self.get_text(func_node)
            if callee_name:
                self.emit_relation(self.get_current_parent_id(), callee_name, "calls")
        self.generic_visit(node)


@register_parser("zig")
class ZigParser(BaseParser):
    def __init__(self):
        self.language = tree_sitter.Language(codegraph_tree_sitter_zig.language())
        self.parser = tree_sitter.Parser(self.language)

    def _get_docstring(self, node: tree_sitter.Node, source: bytes) -> str:
        comments: list[str] = []
        prev = node.prev_sibling
        while prev and prev.type == "comment":
            text = source[prev.start_byte : prev.end_byte].decode(
                "utf-8", errors="replace"
            )
            cleaned = text.strip().lstrip("/").strip()
            comments.append(cleaned)
            prev = prev.prev_sibling
        return "\n".join(reversed(comments)) if comments else ""

    def _get_signature(self, node: tree_sitter.Node, source: bytes) -> str:
        body = node.child_by_field_name("body")
        if body is not None:
            sig = (
                source[node.start_byte : body.start_byte]
                .decode("utf-8", errors="replace")
                .strip()
            )
            return sig.rstrip("{").strip()
        first_line = (
            source[node.start_byte : node.end_byte]
            .decode("utf-8", errors="replace")
            .splitlines()[0]
            .strip()
        )
        return first_line.rstrip("{").strip()

    def parse_file(self, file_path: Path, workspace_dir: Path) -> ExtractionResult:
        try:
            source = file_path.read_bytes()
        except OSError as e:
            logger.error(f"Error reading file {file_path}: {e}")
            return ExtractionResult()

        tree = self.parser.parse(source)
        root = tree.root_node

        rel_path = str(file_path.relative_to(workspace_dir))
        result = ExtractionResult()

        file_node_id = rel_path
        result.nodes.append(
            NodeSchema(
                id=file_node_id,
                label=file_path.name,
                type="file",
                source_file=rel_path,
                line_start=1,
                line_end=len(source.splitlines()) or 1,
                signature=f"file {file_path.name}",
                docstring="",
            )
        )

        ctx = ASTParsingContext(source, rel_path, result)
        handler = ZigVisitor(ctx, self)
        visitor = ASTVisitor(handler, ctx)
        visitor.visit(root)
        return result
