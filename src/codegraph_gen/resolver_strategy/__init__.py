"""Language-specific resolver strategies (one module per language family)."""

from pathlib import Path

from codegraph_gen.resolver_strategy.base import (
    LanguageResolverStrategy,
    LanguageSpec,
    extract_arrow_return_type,
)
from codegraph_gen.resolver_strategy.c_cpp import CppStrategy, CStrategy
from codegraph_gen.resolver_strategy.csharp import CSharpStrategy
from codegraph_gen.resolver_strategy.dart import DartStrategy
from codegraph_gen.resolver_strategy.go import GoStrategy
from codegraph_gen.resolver_strategy.javascript import (
    JavaScriptStrategy,
    TypeScriptStrategy,
)
from codegraph_gen.resolver_strategy.kotlin import KotlinStrategy
from codegraph_gen.resolver_strategy.metal import MetalStrategy
from codegraph_gen.resolver_strategy.ocaml import OCamlStrategy
from codegraph_gen.resolver_strategy.python import PythonStrategy
from codegraph_gen.resolver_strategy.rust import RustStrategy
from codegraph_gen.resolver_strategy.swift import SwiftStrategy
from codegraph_gen.resolver_strategy.zig import ZigStrategy

# Back-compat alias used by older code/tests
_extract_arrow_return_type = extract_arrow_return_type

_STRATEGY_REGISTRY: dict[str, LanguageResolverStrategy] = {}
_STRATEGY_BY_NAME: dict[str, LanguageResolverStrategy] = {}
_ORDERED_STRATEGIES: list[LanguageResolverStrategy] = []

_DEFAULT_STRATEGY = PythonStrategy()

for strategy_cls in [
    PythonStrategy,
    JavaScriptStrategy,
    TypeScriptStrategy,
    KotlinStrategy,
    GoStrategy,
    RustStrategy,
    SwiftStrategy,
    CStrategy,
    CppStrategy,
    OCamlStrategy,
    DartStrategy,
    MetalStrategy,
    ZigStrategy,
    CSharpStrategy,
]:
    inst = strategy_cls()
    _ORDERED_STRATEGIES.append(inst)
    _STRATEGY_BY_NAME[inst.name] = inst
    for ext in inst.file_extensions:
        _STRATEGY_REGISTRY[ext] = inst


def get_strategy_for_file(file_path: str) -> LanguageResolverStrategy:
    suffix = Path(file_path).suffix.lower()
    return _STRATEGY_REGISTRY.get(suffix, _DEFAULT_STRATEGY)


def get_strategy_by_name(lang_name: str) -> LanguageResolverStrategy:
    return _STRATEGY_BY_NAME.get(lang_name.lower(), _DEFAULT_STRATEGY)


def get_supported_languages() -> tuple[LanguageResolverStrategy, ...]:
    return tuple(_ORDERED_STRATEGIES)


def get_language_extensions() -> dict[str, set[str]]:
    return {strat.name: set(strat.file_extensions) for strat in _ORDERED_STRATEGIES}


def get_all_known_extensions() -> tuple[str, ...]:
    return tuple(sorted(_STRATEGY_REGISTRY.keys()))


def get_code_fence_lang(ext: str) -> str:
    strat = _STRATEGY_REGISTRY.get(ext.lower())
    return strat.code_fence_lang if strat is not None else ""


__all__ = [
    "CSharpStrategy",
    "CStrategy",
    "CppStrategy",
    "DartStrategy",
    "GoStrategy",
    "JavaScriptStrategy",
    "KotlinStrategy",
    "LanguageResolverStrategy",
    "LanguageSpec",
    "MetalStrategy",
    "OCamlStrategy",
    "PythonStrategy",
    "RustStrategy",
    "SwiftStrategy",
    "TypeScriptStrategy",
    "ZigStrategy",
    "_extract_arrow_return_type",
    "extract_arrow_return_type",
    "get_all_known_extensions",
    "get_code_fence_lang",
    "get_language_extensions",
    "get_strategy_by_name",
    "get_strategy_for_file",
    "get_supported_languages",
]
