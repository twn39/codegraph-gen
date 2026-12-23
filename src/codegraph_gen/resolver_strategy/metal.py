from typing import ClassVar

from codegraph_gen.resolver_strategy.base import LanguageSpec
from codegraph_gen.resolver_strategy.c_cpp import CppStrategy

_METAL_RETURN_QUALIFIERS: frozenset[str] = frozenset(
    {
        "inline",
        "static",
        "virtual",
        "friend",
        "const",
        "constexpr",
        "kernel",
        "vertex",
        "fragment",
        "mesh",
        "object",
        "visible",
        "stitchable",
        "device",
        "constant",
        "thread",
        "threadgroup",
        "threadgroup_imageblock",
        "ray_data",
        "object_data",
    }
)


class MetalStrategy(CppStrategy):
    spec: ClassVar[LanguageSpec] = LanguageSpec(
        name="metal",
        display_name="Metal",
        code_fence_lang="metal",
        file_extensions=frozenset({".metal"}),
        import_search_suffixes=(".metal", ".h", ".hpp", ".hxx"),
        builtin_functions=CppStrategy.spec.builtin_functions
        | frozenset(
            {
                "bool2",
                "bool3",
                "bool4",
                "char2",
                "char3",
                "char4",
                "uchar2",
                "uchar3",
                "uchar4",
                "short2",
                "short3",
                "short4",
                "ushort2",
                "ushort3",
                "ushort4",
                "int2",
                "int3",
                "int4",
                "uint2",
                "uint3",
                "uint4",
                "half2",
                "half3",
                "half4",
                "float2",
                "float3",
                "float4",
                "half2x2",
                "half3x3",
                "half4x4",
                "float2x2",
                "float3x3",
                "float4x4",
                "abs",
                "acos",
                "asin",
                "atan",
                "atan2",
                "ceil",
                "clamp",
                "cos",
                "cross",
                "distance",
                "dot",
                "exp",
                "exp2",
                "fabs",
                "floor",
                "fma",
                "fmax",
                "fmin",
                "fmod",
                "fract",
                "length",
                "log",
                "log2",
                "max",
                "min",
                "mix",
                "normalize",
                "pow",
                "reflect",
                "refract",
                "round",
                "rsqrt",
                "saturate",
                "select",
                "sign",
                "sin",
                "smoothstep",
                "sqrt",
                "step",
                "tan",
                "trunc",
                "threadgroup_barrier",
                "simdgroup_barrier",
                "atomic_load_explicit",
                "atomic_store_explicit",
                "atomic_exchange_explicit",
                "atomic_compare_exchange_weak_explicit",
                "atomic_fetch_add_explicit",
                "atomic_fetch_sub_explicit",
                "atomic_fetch_min_explicit",
                "atomic_fetch_max_explicit",
                "atomic_fetch_and_explicit",
                "atomic_fetch_or_explicit",
                "atomic_fetch_xor_explicit",
            }
        ),
        stdlib_modules=frozenset(
            {
                "metal",
                "metal_stdlib",
                "metal_math",
                "metal_common",
                "metal_geometric",
                "metal_matrix",
                "metal_relational",
                "metal_integer",
                "metal_graphics",
                "metal_texture",
                "metal_compute",
                "metal_atomic",
                "metal_pack",
                "metal_simdgroup",
                "simd",
            }
        ),
    )

    def is_path_target(self, target: str) -> bool:
        if super().is_path_target(target):
            return True
        return target.endswith(".metal")

    def extract_return_type(self, signature: str) -> str | None:
        tokens = signature.split()
        idx = 0
        while idx < len(tokens) and tokens[idx] in _METAL_RETURN_QUALIFIERS:
            idx += 1
        if idx < len(tokens):
            ret_type = tokens[idx]
            if "(" in ret_type or ")" in ret_type:
                return None
            ret_type = ret_type.replace("*", "").replace("&", "").strip()
            if not ret_type or ret_type == "void":
                return None
            return ret_type.split("::")[-1]
        return None
