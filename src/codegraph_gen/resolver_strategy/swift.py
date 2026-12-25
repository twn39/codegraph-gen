import re
from typing import ClassVar

from codegraph_gen.resolver_strategy.base import (
    LanguageResolverStrategy,
    LanguageSpec,
    _unwrap_type_name,
)

_SWIFT_WRAPPER_TYPES: frozenset[str] = frozenset(
    {"Optional", "Result", "Binding", "State", "Published", "ObservedObject"}
)

_SWIFT_PRIMITIVE_TYPES: frozenset[str] = frozenset(
    {
        "Void",
        "Bool",
        "Int",
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "UInt",
        "UInt8",
        "UInt16",
        "UInt32",
        "UInt64",
        "Double",
        "Float",
        "String",
        "Substring",
        "Character",
        "Any",
        "AnyObject",
        "Never",
        "Self",
    }
)


def strip_swift_backticks(name: str) -> str:
    name = name.strip()
    if len(name) >= 2 and name[0] == "`" and name[-1] == "`":
        return name[1:-1]
    return name


def clean_swift_type(raw: str) -> str:
    """Normalize a Swift type expression to its core user-defined type name, or ''."""
    text = raw.strip()
    if text.startswith(":"):
        text = text[1:].strip()
    if "{" in text:
        text = text.split("{", 1)[0].strip()
    if " where " in text:
        text = text.split(" where ", 1)[0].strip()
    for prefix in ("some ", "any ", "inout ", "@Sendable ", "@escaping "):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    text = text.rstrip("?!").strip()
    if not text or text == "()":
        return ""
    if text.startswith("[") and text.endswith("]") and ":" not in text:
        return clean_swift_type(text[1:-1])
    if "<" in text and text.endswith(">"):
        head, inside = text.split("<", 1)
        head_leaf = head.strip().rsplit(".", 1)[-1]
        if head_leaf in _SWIFT_WRAPPER_TYPES:
            first_arg = inside[:-1].split(",", 1)[0].strip()
            unwrapped = clean_swift_type(first_arg)
            if unwrapped:
                return unwrapped
        text = head_leaf
    unwrapped = _unwrap_type_name(text) or ""
    leaf = strip_swift_backticks(unwrapped)
    if not leaf or leaf in _SWIFT_PRIMITIVE_TYPES:
        return ""
    return leaf


class SwiftStrategy(LanguageResolverStrategy):
    spec: ClassVar[LanguageSpec] = LanguageSpec(
        name="swift",
        display_name="Swift",
        code_fence_lang="swift",
        file_extensions=frozenset({".swift"}),
        import_search_suffixes=(".swift",),
        builtin_functions=frozenset(
            {
                # Core Swift standard library functions & macros
                "print",
                "debugPrint",
                "dump",
                "min",
                "max",
                "abs",
                "count",
                "stride",
                "zip",
                "swap",
                "fatalError",
                "precondition",
                "preconditionFailure",
                "assert",
                "assertionFailure",
                "autoreleasepool",
                # Core Swift / Foundation standard types
                "String",
                "Substring",
                "Character",
                "Int",
                "UInt",
                "Double",
                "Float",
                "Bool",
                "Data",
                "Date",
                "URL",
                "UUID",
                "Array",
                "Dictionary",
                "Set",
                "Optional",
                "Result",
                "Error",
                "Task",
                "MainActor",
            }
        ),
        stdlib_modules=frozenset(
            {
                "Foundation",
                "UIKit",
                "AppKit",
                "Combine",
                "SwiftUI",
                "CoreGraphics",
                "CoreImage",
                "CoreML",
                "Vision",
                "AVFoundation",
                "PDFKit",
                "Metal",
                "PencilKit",
                "Photos",
                "StoreKit",
                "CryptoKit",
                "Security",
                "Observation",
                "SwiftData",
                "OSLog",
                "Testing",
                "XCTest",
            }
        ),
    )

    def has_package_sibling_scope(self) -> bool:
        return True

    def extract_return_type(self, signature: str) -> str | None:
        arrow_match = re.search(r"->\s*([^={\n]+)", signature)
        if arrow_match:
            return clean_swift_type(arrow_match.group(1)) or None
        prop_match = re.search(r"\b(?:var|let)\s+`?\w+`?\s*:\s*([^={\n]+)", signature)
        if prop_match:
            return clean_swift_type(prop_match.group(1)) or None
        return None
