import re
from typing import ClassVar

from codegraph_gen.resolver_strategy.base import LanguageResolverStrategy, LanguageSpec

_ZIG_PRIMITIVE_RETURN_TYPES: frozenset[str] = frozenset(
    {
        "void",
        "bool",
        "noreturn",
        "type",
        "anyerror",
        "anyopaque",
        "anytype",
        "usize",
        "isize",
        "f16",
        "f32",
        "f64",
        "f80",
        "f128",
    }
)
_ZIG_INT_RE = re.compile(r"^[iu]\d+$")


class ZigStrategy(LanguageResolverStrategy):
    spec: ClassVar[LanguageSpec] = LanguageSpec(
        name="zig",
        display_name="Zig",
        code_fence_lang="zig",
        file_extensions=frozenset({".zig"}),
        import_search_suffixes=(".zig",),
        builtin_functions=frozenset(
            {
                "@import",
                "@as",
                "@intCast",
                "@floatCast",
                "@ptrCast",
                "@alignCast",
                "@enumFromInt",
                "@intFromEnum",
                "@bitCast",
                "@sizeOf",
                "@alignOf",
                "@offsetOf",
                "@TypeOf",
                "@typeInfo",
                "@typeName",
                "@hasDecl",
                "@hasField",
                "@field",
                "@embedFile",
                "@compileError",
                "@compileLog",
                "@panic",
                "@min",
                "@max",
                "@abs",
                "@sqrt",
                "@sin",
                "@cos",
                "@memcpy",
                "@memset",
                "@cImport",
                "@cInclude",
                "@cDefine",
            }
        ),
        stdlib_modules=frozenset({"std", "builtin", "root"}),
    )

    def is_path_target(self, target: str) -> bool:
        if super().is_path_target(target):
            return True
        return target.endswith(".zig")

    def extract_return_type(self, signature: str) -> str | None:
        last_paren = signature.rfind(")")
        if last_paren == -1:
            return None
        after_paren = signature[last_paren + 1 :].split("{", 1)[0].strip()
        if not after_paren:
            return None
        if "!" in after_paren:
            after_paren = after_paren.rsplit("!", 1)[-1].strip()
        after_paren = after_paren.lstrip("?*").strip()
        if after_paren.startswith("const "):
            after_paren = after_paren[len("const ") :].strip()
        leaf = after_paren.split()[0].rsplit(".", 1)[-1].strip() if after_paren else ""
        if not leaf or leaf in _ZIG_PRIMITIVE_RETURN_TYPES or _ZIG_INT_RE.match(leaf):
            return None
        return leaf
