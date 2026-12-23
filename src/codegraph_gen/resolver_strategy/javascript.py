import re
from typing import ClassVar

from codegraph_gen.resolver_strategy.base import (
    LanguageResolverStrategy,
    LanguageSpec,
    _unwrap_type_name,
)

_JS_BUILTINS: frozenset[str] = frozenset(
    {
        "console",
        "require",
        "module",
        "exports",
        "process",
        "window",
        "document",
        "eval",
        "parseInt",
        "parseFloat",
        "isNaN",
        "isFinite",
        "decodeURI",
        "encodeURI",
        "Object",
        "Array",
        "String",
        "Number",
        "Boolean",
        "Date",
        "RegExp",
        "Error",
        "Map",
        "Set",
        "Promise",
        "JSON",
        "Math",
        "setTimeout",
        "clearTimeout",
        "setInterval",
        "clearInterval",
        "global",
    }
)
_JS_STDLIB: frozenset[str] = frozenset({"fs", "path"})


class JavaScriptStrategy(LanguageResolverStrategy):
    spec: ClassVar[LanguageSpec] = LanguageSpec(
        name="javascript",
        display_name="JavaScript",
        code_fence_lang="javascript",
        file_extensions=frozenset({".js", ".mjs", ".cjs"}),
        import_search_suffixes=(".js", ".mjs", ".cjs"),
        builtin_functions=_JS_BUILTINS,
        stdlib_modules=_JS_STDLIB,
    )


class TypeScriptStrategy(JavaScriptStrategy):
    spec: ClassVar[LanguageSpec] = LanguageSpec(
        name="typescript",
        display_name="TypeScript",
        code_fence_lang="typescript",
        file_extensions=frozenset({".ts", ".tsx"}),
        import_search_suffixes=(".ts", ".tsx"),
        builtin_functions=_JS_BUILTINS,
        stdlib_modules=_JS_STDLIB,
    )

    def extract_return_type(self, signature: str) -> str | None:
        match = re.search(r":\s*([^;={(\n]+)", signature)
        if match:
            return _unwrap_type_name(match.group(1))
        return None
