import logging
import re
from pathlib import Path
from typing import cast

import tree_sitter
import tree_sitter_swift

from codegraph_gen.parser.base import (
    ASTParsingContext,
    ASTVisitor,
    BaseParser,
    register_parser,
)
from codegraph_gen.parser.common import VisitorMixin
from codegraph_gen.resolver_strategy.swift import (
    clean_swift_type,
    strip_swift_backticks,
)
from codegraph_gen.schema import (
    ExtractionResult,
    NodeSchema,
)

logger = logging.getLogger(__name__)

_SWIFT_TYPE_SCOPE_KINDS: tuple[str, ...] = (
    "class",
    "struct",
    "interface",
    "enum",
    "extension",
)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _swift_type_kind(node: tree_sitter.Node, default_kind: str = "class") -> str:
    for child in node.children:
        if child.type == "struct":
            return "struct"
        if child.type == "enum":
            return "enum"
        if child.type == "extension":
            return "extension"
        if child.type in ("class", "actor"):
            return "class"
    return default_kind


class SwiftVisitor(VisitorMixin):
    traverser: ASTVisitor

    def __init__(self, ctx: ASTParsingContext, parser):
        super().__init__(ctx, parser)
        self.file_node_id = ctx.rel_path
        self._nodes_by_id: dict[str, NodeSchema] = {}

    def add_node(self, node: NodeSchema) -> None:
        super().add_node(node)
        self._nodes_by_id[node.id] = node

    def _effective_parent_id(self) -> str:
        parent_id = self.get_current_parent_id()
        if parent_id in self._nodes_by_id:
            return parent_id
        return self.file_node_id

    def _make_symbol_id(self, name: str) -> str:
        parent_id = self.get_current_parent_id()
        if "::" in parent_id:
            return f"{parent_id}.{name}"
        return f"{self.rel_path}::{name}"

    def _extract_type_name(self, node: tree_sitter.Node) -> str:
        return clean_swift_type(self.get_text(node))

    def _extract_inheritance_targets(self, node: tree_sitter.Node) -> list[str]:
        targets: list[str] = []
        for child in node.children:
            if child.type == "inheritance_specifier":
                tname = self._extract_type_name(child)
                if tname and tname not in targets:
                    targets.append(tname)
        return targets

    def _extract_property_name_and_type(
        self, node: tree_sitter.Node
    ) -> tuple[str | None, str]:
        var_name: str | None = None
        type_name = ""
        for child in node.children:
            if child.type == "pattern" and var_name is None:
                for gc in child.children:
                    if gc.type == "simple_identifier":
                        var_name = strip_swift_backticks(self.get_text(gc))
                        break
            elif child.type == "type_annotation" and not type_name:
                type_name = self._extract_type_name(child)

        if var_name and not type_name:
            for child in node.children:
                if child.type == "call_expression":
                    for gc in child.children:
                        if gc.type == "simple_identifier":
                            type_name = clean_swift_type(self.get_text(gc))
                            break
                        if gc.type == "navigation_expression":
                            head = self.get_text(gc).split(".", 1)[0].strip()
                            if head and head[0].isupper():
                                type_name = clean_swift_type(head)
                                break
                    if type_name:
                        break
                elif child.type == "navigation_expression":
                    head = self.get_text(child).split(".", 1)[0].strip()
                    if head and head[0].isupper():
                        type_name = clean_swift_type(head)
                        break

        return var_name, type_name

    def _collect_local_bindings(self, root_node: tree_sitter.Node) -> dict[str, str]:
        local_bindings: dict[str, str] = {}

        def walk(n: tree_sitter.Node, is_root: bool = False) -> None:
            if not is_root and n.type in (
                "function_declaration",
                "init_declaration",
                "deinit_declaration",
                "class_declaration",
                "protocol_declaration",
                "computed_property",
            ):
                return

            if n.type == "property_declaration":
                var_name, type_name = self._extract_property_name_and_type(n)
                if var_name and type_name:
                    local_bindings[var_name] = type_name
            elif n.type == "parameter":
                identifiers: list[str] = []
                type_name = ""
                seen_colon = False
                for child in n.children:
                    if child.type == "simple_identifier" and not seen_colon:
                        identifiers.append(strip_swift_backticks(self.get_text(child)))
                    elif child.type == ":":
                        seen_colon = True
                    elif seen_colon:
                        res = self._extract_type_name(child)
                        if res:
                            type_name = res
                            break
                if identifiers and type_name:
                    local_bindings[identifiers[-1]] = type_name

            for child in n.children:
                walk(child, False)

        walk(root_node, True)
        return local_bindings

    def visit_class_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_type_declaration(node, _swift_type_kind(node, "class"))

    def visit_protocol_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_type_declaration(node, "interface")

    def _visit_type_declaration(self, node: tree_sitter.Node, sym_type: str) -> None:
        name_node = node.child_by_field_name("name")
        if not name_node:
            self.generic_visit(node)
            return

        raw_name = self.get_text(name_node)
        class_name = clean_swift_type(raw_name) or strip_swift_backticks(
            raw_name.rsplit(".", 1)[-1].split("<", 1)[0].strip()
        )
        if not class_name:
            self.generic_visit(node)
            return

        if sym_type == "extension":
            ext_scope_id = f"{self.rel_path}::{class_name}"
            for target_name in self._extract_inheritance_targets(node):
                self.emit_relation(ext_scope_id, target_name, "inherits")
            with self.scope.push(ext_scope_id, "extension"):
                self.generic_visit(node)
            return

        contains_parent = self._effective_parent_id()
        class_id = self._make_symbol_id(class_name)

        self.emit_symbol(
            node=node,
            name=class_name,
            sym_type=sym_type,
            symbol_id=class_id,
            parent_id=contains_parent,
            signature=self.parser._get_signature(node, self.source),
            docstring=self.parser._get_docstring(node, self.source),
        )

        for target_name in self._extract_inheritance_targets(node):
            self.emit_relation(class_id, target_name, "inherits")

        with self.scope.push(class_id, sym_type):
            self.generic_visit(node)

    def visit_property_declaration(self, node: tree_sitter.Node) -> None:
        if self.scope.current_type not in _SWIFT_TYPE_SCOPE_KINDS:
            self.generic_visit(node)
            return

        enclosing = self.get_current_parent_id()
        prop_name, prop_type = self._extract_property_name_and_type(node)
        computed_node = next(
            (c for c in node.children if c.type == "computed_property"), None
        )

        if computed_node is not None and prop_name:
            prop_id = f"{enclosing}.{prop_name}"
            contains_parent = self._effective_parent_id()
            local_bindings = self._collect_local_bindings(computed_node)

            self.emit_symbol(
                node=node,
                name=prop_name,
                sym_type="method",
                symbol_id=prop_id,
                parent_id=contains_parent,
                signature=self.parser._get_signature(node, self.source),
                docstring=self.parser._get_docstring(node, self.source),
                local_bindings=local_bindings,
            )
            with self.scope.push(prop_id, "method"):
                self.generic_visit(computed_node)
            return

        if prop_name and prop_type:
            owner = self._nodes_by_id.get(enclosing)
            if owner is not None:
                owner.local_bindings[prop_name] = prop_type

        self.generic_visit(node)

    def visit_function_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_function_or_init(node, "function_declaration")

    def visit_protocol_function_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_function_or_init(node, "function_declaration")

    def visit_init_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_function_or_init(node, "init_declaration")

    def visit_deinit_declaration(self, node: tree_sitter.Node) -> None:
        self._visit_function_or_init(node, "deinit_declaration")

    def _visit_function_or_init(self, node: tree_sitter.Node, node_type: str) -> None:
        func_name = None
        if node_type == "function_declaration":
            name_node = node.child_by_field_name("name")
            if name_node:
                func_name = strip_swift_backticks(self.get_text(name_node))
        elif node_type == "init_declaration":
            func_name = "init"
        elif node_type == "deinit_declaration":
            func_name = "deinit"

        if not func_name:
            self.generic_visit(node)
            return

        parent_id = self.get_current_parent_id()
        parent_type = self.scope.current_type
        contains_parent = self._effective_parent_id()

        if parent_type in _SWIFT_TYPE_SCOPE_KINDS:
            func_id = f"{parent_id}.{func_name}"
            sym_type = "method"
        else:
            func_id = self._make_symbol_id(func_name)
            sym_type = "function"

        local_bindings = self._collect_local_bindings(node)

        self.emit_symbol(
            node=node,
            name=func_name,
            sym_type=sym_type,
            symbol_id=func_id,
            parent_id=contains_parent,
            signature=self.parser._get_signature(node, self.source),
            docstring=self.parser._get_docstring(node, self.source),
            local_bindings=local_bindings,
        )

        with self.scope.push(func_id, sym_type):
            self.generic_visit(node)

    def visit_import_declaration(self, node: tree_sitter.Node) -> None:
        path_parts = []
        for child in node.children:
            if child.type in (
                "simple_identifier",
                "navigation_expression",
                "identifier",
            ):
                path_parts.append(self.get_text(child))
        if path_parts:
            import_path = ".".join(path_parts)
            self.emit_relation(self.file_node_id, import_path, "imports")
        self.generic_visit(node)

    def visit_call_expression(self, node: tree_sitter.Node) -> None:
        func_node = None
        call_suffix = None
        for child in node.children:
            if func_node is None and child.type in (
                "simple_identifier",
                "navigation_expression",
            ):
                func_node = child
            elif child.type == "call_suffix":
                call_suffix = child
        if func_node:
            callee_name = self.get_text(func_node)
            caller_id = self._effective_parent_id()
            self.emit_relation(caller_id, callee_name, "calls")
            if func_node.type == "navigation_expression" and call_suffix is not None:
                self._emit_keypath_references(func_node, call_suffix, caller_id)
        self.generic_visit(node)

    def _emit_keypath_references(
        self,
        func_node: tree_sitter.Node,
        call_suffix: tree_sitter.Node,
        caller_id: str,
    ) -> None:
        receiver_parts = [
            p.strip() for p in self.get_text(func_node).split(".") if p.strip()
        ]
        if len(receiver_parts) < 2:
            return
        receiver_head = receiver_parts[0]
        if not _IDENT_RE.match(receiver_head) or receiver_head == "Self":
            return

        for child in call_suffix.children:
            if child.type != "value_arguments":
                continue
            for arg in child.children:
                if arg.type != "value_argument":
                    continue
                for arg_child in arg.children:
                    if arg_child.type != "navigation_expression":
                        continue
                    if not any(
                        gc.type == "key_path_expression" for gc in arg_child.children
                    ):
                        continue
                    kp_text = self.get_text(arg_child).lstrip("\\")
                    kp_parts = [p.strip() for p in kp_text.split(".") if p.strip()]
                    if kp_parts and all(_IDENT_RE.match(p) for p in kp_parts):
                        self.emit_relation(
                            caller_id,
                            f"{receiver_head}.{'.'.join(kp_parts)}",
                            "references",
                        )

    def visit_navigation_expression(self, node: tree_sitter.Node) -> None:
        parent = node.parent
        is_direct_callee = (
            parent is not None
            and parent.type == "call_expression"
            and next(
                (
                    c
                    for c in parent.children
                    if c.type in ("simple_identifier", "navigation_expression")
                ),
                None,
            )
            == node
        )
        is_plain_nested_nav = (
            parent is not None
            and parent.type == "navigation_expression"
            and not any(c.type in ("?", "!") for c in parent.children)
        )

        if not is_direct_callee and not is_plain_nested_nav:
            expr_text = self.get_text(node)
            parts = [p.strip() for p in expr_text.split(".") if p.strip()]
            if (
                len(parts) >= 2
                and all(_IDENT_RE.match(p) for p in parts)
                and parts[0] != "Self"
            ):
                caller_id = self._effective_parent_id()
                self.emit_relation(caller_id, ".".join(parts), "references")

        self.generic_visit(node)


@register_parser("swift")
class SwiftParser(BaseParser):
    def __init__(self):
        self.language = tree_sitter.Language(cast(object, tree_sitter_swift.language()))
        self.parser = tree_sitter.Parser(self.language)

    def _get_docstring(self, node, source: bytes) -> str:
        docstring = ""
        prev = node.prev_sibling
        comments = []
        while prev and prev.type in ("comment", "multiline_comment"):
            comment_text = source[prev.start_byte : prev.end_byte].decode(
                "utf-8", errors="replace"
            )
            clean_text = comment_text.strip().lstrip("/").strip()
            comments.append(clean_text)
            prev = prev.prev_sibling

        if comments:
            docstring = "\n".join(reversed(comments))
        return docstring

    def _get_signature(self, node, source: bytes) -> str:
        body = None
        for child in node.children:
            if child.type in (
                "class_body",
                "enum_class_body",
                "protocol_body",
                "function_body",
                "computed_property",
            ):
                body = child
                break
        if body:
            end_byte = body.start_byte
            sig_bytes = source[node.start_byte : end_byte]
            sig = sig_bytes.decode("utf-8", errors="replace").strip()
            if sig.endswith("{"):
                sig = sig[:-1].strip()
            return sig
        return (
            source[node.start_byte : node.end_byte]
            .decode("utf-8", errors="replace")
            .split("\n")[0]
        )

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

        # Add file node
        file_node_id = rel_path
        result.nodes.append(
            NodeSchema(
                id=file_node_id,
                label=file_path.name,
                type="file",
                source_file=rel_path,
                line_start=1,
                line_end=len(source.splitlines()) or 1,
                signature=f"module {file_path.stem}",
                docstring=self._get_docstring(root, source),
            )
        )

        ctx = ASTParsingContext(source, rel_path, result)
        handler = SwiftVisitor(ctx, self)
        visitor = ASTVisitor(handler, ctx)
        visitor.visit(root)
        return result
