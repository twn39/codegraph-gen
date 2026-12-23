import re
from typing import ClassVar

from codegraph_gen.resolver_strategy.base import LanguageResolverStrategy


class KotlinStrategy(LanguageResolverStrategy):
    name = "kotlin"
    file_extensions: ClassVar[set[str]] = {".kt", ".kts"}
    import_search_suffixes: ClassVar[list[str]] = [".kt", ".kts"]
    builtin_functions: ClassVar[set[str]] = {
        "print",
        "println",
        "listOf",
        "mapOf",
        "setOf",
        "mutableListOf",
        "mutableMapOf",
        "mutableSetOf",
        "arrayOf",
        "emptyList",
        "emptyMap",
        "emptySet",
        "run",
        "let",
        "also",
        "apply",
        "takeIf",
        "takeUnless",
        "repeat",
        "require",
        "check",
        "error",
    }
    stdlib_modules: ClassVar[set[str]] = {
        "java",
        "kotlin",
        "kotlinx",
    }

    def extract_return_type(self, signature: str) -> str | None:
        last_paren = signature.rfind(")")
        if last_paren != -1:
            after_paren = signature[last_paren + 1 :]
            match = re.search(r":\s*([\w<>]+)", after_paren)
            if match:
                ret_type = match.group(1).strip()
                generic_match = re.search(r"<([\w]+)>", ret_type)
                if generic_match:
                    return generic_match.group(1)
                return ret_type
        return None
