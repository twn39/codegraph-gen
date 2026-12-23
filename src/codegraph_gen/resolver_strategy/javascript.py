import re
from typing import ClassVar

from codegraph_gen.resolver_strategy.base import (
    LanguageResolverStrategy,
    _unwrap_type_name,
)


class JavaScriptStrategy(LanguageResolverStrategy):
    name = "javascript"
    file_extensions: ClassVar[set[str]] = {".js", ".mjs", ".cjs"}
    import_search_suffixes: ClassVar[list[str]] = [".js", ".mjs", ".cjs"]
    builtin_functions: ClassVar[set[str]] = {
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
    stdlib_modules: ClassVar[set[str]] = {
        "fs",
        "path",
    }


class TypeScriptStrategy(JavaScriptStrategy):
    name = "typescript"
    file_extensions: ClassVar[set[str]] = {".ts", ".tsx"}
    import_search_suffixes: ClassVar[list[str]] = [".ts", ".tsx"]

    def extract_return_type(self, signature: str) -> str | None:
        match = re.search(r":\s*([^;={(\n]+)", signature)
        if match:
            return _unwrap_type_name(match.group(1))
        return None
