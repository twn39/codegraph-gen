from typing import ClassVar

from codegraph_gen.resolver_strategy.base import (
    LanguageResolverStrategy,
    LanguageSpec,
    _unwrap_type_name,
)

_CSHARP_MODIFIERS: frozenset[str] = frozenset(
    {
        "public",
        "private",
        "protected",
        "internal",
        "static",
        "async",
        "virtual",
        "override",
        "abstract",
        "sealed",
        "extern",
        "unsafe",
        "new",
        "partial",
        "readonly",
        "ref",
    }
)

_CSHARP_IGNORED_RETURN_TYPES: frozenset[str] = frozenset(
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
        "long",
        "ulong",
        "short",
        "ushort",
        "object",
        "string",
        "dynamic",
        "Task",
        "ValueTask",
    }
)


class CSharpStrategy(LanguageResolverStrategy):
    spec: ClassVar[LanguageSpec] = LanguageSpec(
        name="csharp",
        display_name="C#",
        code_fence_lang="csharp",
        file_extensions=frozenset({".cs"}),
        import_search_suffixes=(".cs",),
        builtin_functions=frozenset(
            {
                "Console",
                "Math",
                "String",
                "Object",
                "Convert",
                "Enum",
                "Array",
                "Guid",
                "DateTime",
                "DateTimeOffset",
                "TimeSpan",
                "Task",
                "ValueTask",
                "List",
                "Dictionary",
                "HashSet",
                "Enumerable",
                "Exception",
                "ArgumentException",
                "ArgumentNullException",
                "InvalidOperationException",
                "nameof",
                "typeof",
                "sizeof",
                "default",
            }
        ),
        stdlib_modules=frozenset({"System", "Microsoft"}),
    )

    def has_package_sibling_scope(self) -> bool:
        return True

    def extract_return_type(self, signature: str) -> str | None:
        head = signature.split("(", 1)[0].strip()
        tokens = head.split()
        idx = 0
        while idx < len(tokens) and tokens[idx] in _CSHARP_MODIFIERS:
            idx += 1
        # Expect at least return type + method name
        if idx + 1 >= len(tokens):
            return None
        raw_type = tokens[idx].rstrip("?").strip()
        if raw_type.endswith("[]"):
            raw_type = raw_type[:-2].strip()
        unwrapped = _unwrap_type_name(raw_type)
        if not unwrapped or unwrapped in _CSHARP_IGNORED_RETURN_TYPES:
            return None
        return unwrapped
