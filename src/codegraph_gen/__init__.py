"""codegraph-gen: AST-based codebase knowledge graph generator."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("codegraph-gen")
except PackageNotFoundError:
    __version__ = "1.8.1"

__all__ = ["__version__"]
