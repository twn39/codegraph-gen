from typing import ClassVar

from codegraph_gen.resolver_strategy.base import LanguageResolverStrategy, LanguageSpec

_C_IMPORT_SUFFIXES: tuple[str, ...] = (
    ".h",
    ".hpp",
    ".hxx",
    ".c",
    ".cpp",
    ".cc",
    ".cxx",
)
_C_BUILTINS: frozenset[str] = frozenset(
    {
        "printf",
        "scanf",
        "malloc",
        "free",
        "calloc",
        "realloc",
        "memcpy",
        "memset",
        "strcpy",
        "strlen",
        "strcmp",
        "strcat",
        "exit",
        "fopen",
        "fclose",
        "fprintf",
        "sprintf",
        "sizeof",
    }
)


class CStrategy(LanguageResolverStrategy):
    spec: ClassVar[LanguageSpec] = LanguageSpec(
        name="c",
        display_name="C",
        code_fence_lang="c",
        file_extensions=frozenset({".c", ".h"}),
        import_search_suffixes=_C_IMPORT_SUFFIXES,
        builtin_functions=_C_BUILTINS,
    )

    def is_path_target(self, target: str) -> bool:
        if super().is_path_target(target):
            return True
        return target.endswith(_C_IMPORT_SUFFIXES)

    def should_treat_import_as_wildcard(
        self, target_file_id: str, import_map: dict[str, str]
    ) -> bool:
        return True

    def extract_return_type(self, signature: str) -> str | None:
        tokens = signature.split()
        if tokens:
            idx = 0
            while idx < len(tokens) and tokens[idx] in (
                "inline",
                "static",
                "virtual",
                "friend",
                "const",
                "constexpr",
            ):
                idx += 1
            if idx < len(tokens):
                ret_type = tokens[idx]
                if "(" in ret_type or ")" in ret_type:
                    return None
                ret_type = ret_type.replace("*", "").replace("&", "").strip()
                return ret_type.split("::")[-1]
        return None


class CppStrategy(CStrategy):
    spec: ClassVar[LanguageSpec] = LanguageSpec(
        name="cpp",
        display_name="C++",
        code_fence_lang="cpp",
        file_extensions=frozenset({".cpp", ".cc", ".cxx", ".hpp", ".hxx"}),
        import_search_suffixes=_C_IMPORT_SUFFIXES,
        builtin_functions=_C_BUILTINS
        | frozenset(
            {
                "cout",
                "cin",
                "endl",
                "vector",
                "string",
                "map",
                "set",
                "list",
                "shared_ptr",
                "unique_ptr",
                "make_shared",
                "make_unique",
                "move",
            }
        ),
        stdlib_modules=frozenset({"std"}),
    )
