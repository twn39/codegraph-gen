import logging
from pathlib import Path

import tree_sitter
import tree_sitter_c_sharp

from codegraph_gen.parser.base import (
    ASTParsingContext,
    ASTVisitor,
    BaseParser,
    register_parser,
)
from codegraph_gen.parser.common import VisitorMixin
from codegraph_gen.schema import ExtractionResult, NodeSchema

logger = logging.getLogger(__name__)

_TYPE_DECL_MAP: dict[str, str] = {
    "class_declaration": "class",
    "struct_declaration": "struct",
    "record_declaration": "class",
    "interface_declaration": "interface",
    "enum_declaration": "enum",
}

_CSHARP_PRIMITIVE_TYPES: frozenset[str] = frozenset(
    {
        "void",
        "bool",
        "byte",
        "sbyte",
        "char",
        "decimal",
        "double",
        "float",
        "int",
        "uint",
        "nint",
        "nuint",
        "long",
        "ulong",
        "short",
        "ushort",
        "object",
        "string",
        "dynamic",
        "var",
    }
)

_CSHARP_WRAPPER_TYPES: frozenset[str] = frozenset(
    {"Task", "ValueTask", "Nullable", "ActionResult", "Lazy"}
)


def _clean_csharp_type(raw: str) -> str:
    """Normalize C# type expressions like `Task<UserDto?>` or `Demo.Helper[]`."""
    text = raw.strip().rstrip("?").strip()
    if text.endswith("[]"):
        text = text[:-2].strip()
    if "<" in text and text.endswith(">"):
        head, inside = text.split("<", 1)
        head = head.strip().rsplit(".", 1)[-1]
        inside = inside[:-1].strip()
        if head in _CSHARP_WRAPPER_TYPES:
            first_arg = inside.split(",", 1)[0].strip()
            unwrapped = _clean_csharp_type(first_arg)
            if unwrapped:
                return unwrapped
        text = head
    leaf = text.rsplit(".", 1)[-1].strip()
    if not leaf or leaf in _CSHARP_PRIMITIVE_TYPES:
        return ""
    return leaf


class CSharpVisitor(VisitorMixin):
    traverser: ASTVisitor

    def __init__(self, ctx: ASTParsingContext, parser: "CSharpParser"):
        super().__init__(ctx, parser)
        self.file_node_id = ctx.rel_path
        self._nodes_by_id: dict[str, NodeSchema] = {}
        self._class_field_bindings: dict[str, dict[str, str]] = {}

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

    def _current_enclosing_type_id(self) -> str | None:
        for scope_id, scope_type in reversed(self.scope.stack):
            if scope_type in ("class", "struct", "interface"):
                return scope_id
        return None

    def _visit_type_declaration(self, node: tree_sitter.Node) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            self.generic_visit(node)
            return

        name = self.get_text(name_node)
        sym_type = _TYPE_DECL_MAP[node.type]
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
        self._class_field_bindings[symbol_id] = {}

        # Extract base classes / interfaces from base_list
        for child in node.children:
            if child.type == "base_list":
                for sub in child.children:
                    if sub.is_named:
                        base_name = _clean_csharp_type(self.get_text(sub))
                        if base_name:
                            self.emit_relation(symbol_id, base_name, "inherits")

        # Record primary constructor parameters on record/class as class-level bindings
        for child in node.children:
            if child.type == "parameter_list":
                for param in child.children:
                    if param.type == "parameter":
                        p_name = param.child_by_field_name("name")
                        p_type = param.child_by_field_name("type")
                        if p_name is not None and p_type is not None:
                            clean_t = _clean_csharp_type(self.get_text(p_type))
                            if clean_t:
                                pname = self.get_text(p_name)
                                self._class_field_bindings[symbol_id][pname] = clean_t
                                self._nodes_by_id[symbol_id].local_bindings[pname] = (
                                    clean_t
                                )

        with self.scope.push(symbol_id, sym_type):
            body = node.child_by_field_name("body")
            if body is not None:
                self.generic_visit(body)

    def visit_class_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_type_declaration(node)

    def visit_struct_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_type_declaration(node)

    def visit_record_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_type_declaration(node)

    def visit_interface_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_type_declaration(node)

    def visit_enum_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_type_declaration(node)

    def visit_field_declaration(self, node: tree_sitter.Node) -> None:
        enclosing = self._current_enclosing_type_id()
        for child in node.children:
            if child.type == "variable_declaration":
                type_node = child.child_by_field_name("type")
                clean_t = (
                    _clean_csharp_type(self.get_text(type_node))
                    if type_node is not None
                    else ""
                )
                if clean_t and enclosing is not None:
                    for sub in child.children:
                        if sub.type == "variable_declarator":
                            v_name = sub.child_by_field_name("name")
                            if v_name is not None:
                                fname = self.get_text(v_name)
                                self._class_field_bindings[enclosing][fname] = clean_t
                                self._record_local_binding(fname, clean_t)
        self.generic_visit(node)

    def visit_property_declaration(self, node: tree_sitter.Node) -> None:
        enclosing = self._current_enclosing_type_id()
        name_node = node.child_by_field_name("name")
        type_node = node.child_by_field_name("type")
        if enclosing is not None and name_node is not None and type_node is not None:
            clean_t = _clean_csharp_type(self.get_text(type_node))
            if clean_t:
                pname = self.get_text(name_node)
                self._class_field_bindings[enclosing][pname] = clean_t
                self._record_local_binding(pname, clean_t)
        self.generic_visit(node)

    def _visit_callable(self, node: tree_sitter.Node) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            self.generic_visit(node)
            return

        func_name = self.get_text(name_node)
        parent_id = self.get_current_parent_id()
        enclosing = self._current_enclosing_type_id()
        sym_type = "method" if enclosing is not None else "function"
        symbol_id = self._make_symbol_id(func_name)

        # Inherit enclosing class field bindings so bare `_helper.Execute()` resolves
        local_bindings: dict[str, str] = {}
        if enclosing is not None:
            local_bindings.update(self._class_field_bindings.get(enclosing, {}))
            owner_node = self._nodes_by_id.get(enclosing)
            if owner_node is not None:
                local_bindings["this"] = owner_node.label

        params_node = node.child_by_field_name("parameters")
        if params_node is not None:
            for child in params_node.children:
                if child.type == "parameter":
                    p_name = child.child_by_field_name("name")
                    p_type = child.child_by_field_name("type")
                    if p_name is not None and p_type is not None:
                        clean_t = _clean_csharp_type(self.get_text(p_type))
                        if clean_t:
                            local_bindings[self.get_text(p_name)] = clean_t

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

    def visit_method_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_callable(node)

    def visit_constructor_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_callable(node)

    def visit_local_declaration_statement(self, node: tree_sitter.Node) -> None:
        for child in node.children:
            if child.type == "variable_declaration":
                type_node = child.child_by_field_name("type")
                explicit_type = (
                    _clean_csharp_type(self.get_text(type_node))
                    if type_node is not None and type_node.type != "implicit_type"
                    else ""
                )
                for sub in child.children:
                    if sub.type == "variable_declarator":
                        v_name_node = sub.child_by_field_name("name")
                        if v_name_node is None:
                            continue
                        v_name = self.get_text(v_name_node)
                        if explicit_type:
                            self._record_local_binding(v_name, explicit_type)
                        else:
                            for rhs in sub.children:
                                if rhs.type == "object_creation_expression":
                                    created_type = rhs.child_by_field_name("type")
                                    if created_type is not None:
                                        clean_t = _clean_csharp_type(
                                            self.get_text(created_type)
                                        )
                                        if clean_t:
                                            self._record_local_binding(v_name, clean_t)
                                    break
                                if rhs.type == "invocation_expression":
                                    fn_node = rhs.child_by_field_name("function")
                                    if fn_node is not None:
                                        self._record_local_binding(
                                            v_name, self.get_text(fn_node)
                                        )
                                    break
        self.generic_visit(node)

    def visit_using_directive(self, node: tree_sitter.Node) -> None:
        alias_node = node.child_by_field_name("name")
        target_text = ""
        for child in node.children:
            if child == alias_node:
                continue
            if child.type in ("identifier", "qualified_name"):
                target_text = self.get_text(child)
                break
        if target_text:
            if alias_node is not None:
                alias = self.get_text(alias_node)
                original = target_text.rsplit(".", 1)[-1]
                self.emit_relation(
                    self.file_node_id,
                    target_text,
                    "imports",
                    import_map={alias: original},
                )
            else:
                self.emit_relation(
                    self.file_node_id,
                    target_text,
                    "imports",
                    import_map={"*": "*"},
                )
        self.generic_visit(node)

    def visit_invocation_expression(self, node: tree_sitter.Node) -> None:
        func_node = node.child_by_field_name("function")
        if func_node is not None:
            callee_name = self.get_text(func_node)
            if callee_name:
                self.emit_relation(self.get_current_parent_id(), callee_name, "calls")
        self.generic_visit(node)

    def visit_object_creation_expression(self, node: tree_sitter.Node) -> None:
        type_node = node.child_by_field_name("type")
        if type_node is not None:
            type_name = _clean_csharp_type(self.get_text(type_node))
            if type_name:
                self.emit_relation(self.get_current_parent_id(), type_name, "calls")
        self.generic_visit(node)


@register_parser("csharp")
class CSharpParser(BaseParser):
    def __init__(self):
        self.language = tree_sitter.Language(tree_sitter_c_sharp.language())
        self.parser = tree_sitter.Parser(self.language)

    def _get_docstring(self, node: tree_sitter.Node, source: bytes) -> str:
        comments: list[str] = []
        prev = node.prev_sibling
        while prev and prev.type in ("documentation_comment", "comment"):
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
        return first_line.rstrip("{;").strip()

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
        handler = CSharpVisitor(ctx, self)
        visitor = ASTVisitor(handler, ctx)
        visitor.visit(root)
        return result
