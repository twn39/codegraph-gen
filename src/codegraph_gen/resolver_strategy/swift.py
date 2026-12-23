from typing import ClassVar

from codegraph_gen.resolver_strategy.base import (
    LanguageResolverStrategy,
    LanguageSpec,
    extract_arrow_return_type,
)


class SwiftStrategy(LanguageResolverStrategy):
    spec: ClassVar[LanguageSpec] = LanguageSpec(
        name="swift",
        display_name="Swift",
        code_fence_lang="swift",
        file_extensions=frozenset({".swift"}),
        import_search_suffixes=(".swift",),
        builtin_functions=frozenset(
            {
                "print",
                "min",
                "max",
                "abs",
                "count",
                "fatalError",
                "precondition",
                "assert",
            }
        ),
        stdlib_modules=frozenset(
            {
                "Foundation",
                "UIKit",
                "AppKit",
                "Combine",
                "SwiftUI",
            }
        ),
    )

    def has_package_sibling_scope(self) -> bool:
        return True

    def extract_return_type(self, signature: str) -> str | None:
        return extract_arrow_return_type(signature)
