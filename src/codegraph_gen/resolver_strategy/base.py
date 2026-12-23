from __future__ import annotations

import re
from dataclasses import dataclass
from typing import ClassVar

_DEFAULT_COMMON_BUILTIN_METHODS: frozenset[str] = frozenset(
    {
        "append",
        "decode",
        "encode",
        "insert",
        "remove",
        "contains",
        "push",
        "pop",
        "split",
        "join",
        "map",
        "filter",
        "reduce",
        "forEach",
        "sorted",
        "count",
        "length",
        "size",
        "isEmpty",
        "resume",
        "cancel",
        "suspend",
        "start",
        "stop",
        "send",
        "receive",
        "len",
        "new",
        "is_empty",
        "clone",
        "default",
        "parse",
        "format",
        "read",
        "write",
        "close",
        "flush",
        "to_string",
        "to_str",
        "as_str",
        "as_ref",
        "as_mut",
        "unwrap",
        "expect",
        "iter",
        "iter_mut",
        "into_iter",
        "next",
        "into",
        "from",
        "ok",
        "err",
        "clear",
        "get",
        "set",
        "add",
        "keys",
        "values",
        "items",
        "update",
        "copy",
        "find",
        "index",
        "last",
        "first",
    }
)


@dataclass(frozen=True)
class LanguageSpec:
    """Immutable metadata describing a supported language."""

    name: str
    file_extensions: frozenset[str]
    display_name: str = ""
    code_fence_lang: str = ""
    import_search_suffixes: tuple[str, ...] = ()
    builtin_functions: frozenset[str] = frozenset()
    stdlib_modules: frozenset[str] = frozenset()

    @property
    def effective_display_name(self) -> str:
        return self.display_name or self.name.capitalize()

    @property
    def effective_code_fence_lang(self) -> str:
        return self.code_fence_lang or self.name

    @property
    def effective_import_suffixes(self) -> tuple[str, ...]:
        return self.import_search_suffixes or tuple(sorted(self.file_extensions))


class LanguageResolverStrategy:
    """Language-specific symbol resolution behavior paired with an immutable LanguageSpec."""

    spec: ClassVar[LanguageSpec]

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def display_name(self) -> str:
        return self.spec.effective_display_name

    @property
    def code_fence_lang(self) -> str:
        return self.spec.effective_code_fence_lang

    @property
    def file_extensions(self) -> frozenset[str]:
        return self.spec.file_extensions

    @property
    def builtin_functions(self) -> frozenset[str]:
        return self.spec.builtin_functions

    @property
    def stdlib_modules(self) -> frozenset[str]:
        return self.spec.stdlib_modules

    @property
    def common_builtin_methods(self) -> frozenset[str]:
        return _DEFAULT_COMMON_BUILTIN_METHODS

    def is_common_builtin_method(self, name: str) -> bool:
        return name in self.common_builtin_methods

    @property
    def import_search_suffixes(self) -> tuple[str, ...]:
        return self.spec.effective_import_suffixes

    def is_builtin(self, symbol: str) -> bool:
        return symbol in self.builtin_functions

    def is_stdlib(self, symbol: str) -> bool:
        return symbol in self.stdlib_modules

    def extract_return_type(self, signature: str) -> str | None:
        return None

    def has_package_sibling_scope(self) -> bool:
        return False

    def is_path_target(self, target: str) -> bool:
        return target.startswith(".") or "/" in target or "\\" in target

    def should_treat_import_as_wildcard(
        self, target_file_id: str, import_map: dict[str, str]
    ) -> bool:
        return "*" in import_map.values()

    def get_import_path_candidates(self, target: str) -> list[str]:
        target_path_part = target.replace(".", "/")
        candidates = [target_path_part]
        for ext in self.import_search_suffixes:
            candidates.append(target_path_part + ext)
        return candidates

    def extend_resolver_chain(self, default_chain: list) -> list:
        return default_chain

    def compute_transfer_type(
        self, resolved_target_type: str, resolved_target_id: str
    ) -> str | None:
        return None


_WRAPPER_CONTAINERS: frozenset[str] = frozenset(
    {
        "Optional",
        "Union",
        "Option",
        "Future",
        "Promise",
        "Result",
        "Box",
        "Arc",
        "Rc",
        "Annotated",
    }
)


def _unwrap_type_name(raw: str) -> str | None:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] in "\"'" and raw[-1] == raw[0]:
        raw = raw[1:-1].strip()
    if not raw or raw in ("None", "none", "void", "nil", "()"):
        return None
    # Support PEP 604 unions: "Client | None" or "None | Client"
    if "|" in raw:
        parts = [p.strip() for p in raw.split("|") if p.strip()]
        non_none = [p for p in parts if p not in ("None", "none", "null", "nil")]
        if non_none:
            return _unwrap_type_name(non_none[0])
        return None

    # Support generics with square brackets: "Optional[Client]" or "dict[str, Any]"
    if "[" in raw and raw.endswith("]"):
        head, inside = raw.split("[", 1)
        head = head.strip()
        inside = inside[:-1].strip()
        if head in _WRAPPER_CONTAINERS:
            first_arg = inside.split(",", 1)[0].strip()
            unwrapped = _unwrap_type_name(first_arg)
            if unwrapped:
                return unwrapped
        return head.rsplit("::", 1)[-1].rsplit(".", 1)[-1]

    # Support generics with angle brackets: "List<MyClass>" or "Result<Client, Error>"
    if "<" in raw and raw.endswith(">"):
        head, inside = raw.split("<", 1)
        inside = inside[:-1].strip()
        first_arg = inside.split(",", 1)[0].strip()
        unwrapped = _unwrap_type_name(first_arg)
        if unwrapped:
            return unwrapped
        return head.rsplit("::", 1)[-1].rsplit(".", 1)[-1]

    # Normalize Self / self / leaf name
    leaf = raw.rsplit("::", 1)[-1].rsplit(".", 1)[-1].strip()
    return leaf or None


def extract_arrow_return_type(signature: str) -> str | None:
    match = re.search(r"->\s*([^:{(\n]+)", signature)
    if match:
        ret_type = match.group(1).strip()
        return _unwrap_type_name(ret_type)
    return None
