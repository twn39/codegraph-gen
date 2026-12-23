from typing import ClassVar

from codegraph_gen.resolver_strategy.base import (
    LanguageResolverStrategy,
    extract_arrow_return_type,
)


class SwiftStrategy(LanguageResolverStrategy):
    name = "swift"
    file_extensions: ClassVar[set[str]] = {".swift"}
    import_search_suffixes: ClassVar[list[str]] = [".swift"]
    builtin_functions: ClassVar[set[str]] = {
        "print",
        "min",
        "max",
        "abs",
        "count",
        "fatalError",
        "precondition",
        "assert",
    }
    stdlib_modules: ClassVar[set[str]] = {
        "Foundation",
        "UIKit",
        "AppKit",
        "Combine",
        "SwiftUI",
    }

    def has_package_sibling_scope(self) -> bool:
        return True

    def extract_return_type(self, signature: str) -> str | None:
        return extract_arrow_return_type(signature)
