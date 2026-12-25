from typing import ClassVar

from codegraph_gen.resolver_strategy.base import (
    LanguageResolverStrategy,
    LanguageSpec,
    extract_arrow_return_type,
)


class RustStrategy(LanguageResolverStrategy):
    spec: ClassVar[LanguageSpec] = LanguageSpec(
        name="rust",
        display_name="Rust",
        code_fence_lang="rust",
        file_extensions=frozenset({".rs"}),
        import_search_suffixes=(".rs",),
        builtin_functions=frozenset(
            {
                "println!",
                "print!",
                "format!",
                "panic!",
                "vec!",
                "assert!",
                "assert_eq!",
                "Option",
                "Result",
                "Some",
                "None",
                "Ok",
                "Err",
                "Default",
            }
        ),
        stdlib_modules=frozenset({"std", "core", "alloc"}),
    )

    def extract_return_type(self, signature: str) -> str | None:
        return extract_arrow_return_type(signature)

    def get_import_path_candidates(self, target: str) -> list[str]:
        clean = target
        for prefix in ("crate::", "self::", "super::"):
            clean = clean.removeprefix(prefix)
        target_path_part = clean.replace("::", "/").replace(".", "/")
        return [
            target_path_part,
            target_path_part + ".rs",
            target_path_part + "/mod.rs",
        ]
