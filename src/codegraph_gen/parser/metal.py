from codegraph_gen.parser.base import register_parser
from codegraph_gen.parser.cpp import CCppParser


@register_parser("metal")
class MetalParser(CCppParser):
    def __init__(self):
        import tree_sitter_metal

        super().__init__(tree_sitter_metal)
