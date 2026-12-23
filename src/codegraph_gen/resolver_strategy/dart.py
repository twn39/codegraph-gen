from __future__ import annotations

import re
from typing import ClassVar

from codegraph_gen.resolver_strategy.base import LanguageResolverStrategy, LanguageSpec


class DartStrategy(LanguageResolverStrategy):
    spec: ClassVar[LanguageSpec] = LanguageSpec(
        name="dart",
        display_name="Dart",
        code_fence_lang="dart",
        file_extensions=frozenset({".dart"}),
        import_search_suffixes=(".dart",),
        builtin_functions=frozenset(
            {
                "print",
                "identical",
                "identityHashCode",
                "assert",
            }
        ),
        stdlib_modules=frozenset(
            {
                "dart:core",
                "dart:async",
                "dart:io",
                "dart:convert",
                "dart:math",
                "dart:collection",
                "dart:typed_data",
                "dart:ui",
                "dart:isolate",
                "dart:developer",
                "dart:ffi",
            }
        ),
    )

    def __init__(self) -> None:
        self._package_name_cache: dict[str, str | None] = {}

    def extract_return_type(self, signature: str) -> str | None:
        if not signature:
            return None
        match = re.search(r"^\s*([\w<>,.\s]+?)\s+[\w$]+\s*\(", signature)
        if match:
            ret_type = match.group(1).strip()
            generic_match = re.search(r"(?:Future|Stream)<([\w.]+)>", ret_type)
            if generic_match:
                return generic_match.group(1).rsplit(".", 1)[-1]
            return ret_type.rsplit(".", 1)[-1]
        return None

    def get_import_path_candidates(self, target: str) -> list[str]:
        if target.startswith("package:"):
            parts = target[len("package:") :].split("/", 1)
            if len(parts) == 2:
                _, rel_path = parts[0], parts[1]
                candidates = [f"lib/{rel_path}"]
                if not rel_path.endswith(".dart"):
                    candidates.append(f"lib/{rel_path}.dart")
                return candidates

        candidates = [target]
        for ext in self.import_search_suffixes:
            if not target.endswith(ext):
                candidates.append(target + ext)
        return candidates
