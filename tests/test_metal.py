from pathlib import Path

from codegraph_gen.builder import build_graph
from codegraph_gen.detect import discover_files
from codegraph_gen.parser.metal import MetalParser
from codegraph_gen.resolver_strategy import (
    MetalStrategy,
    get_strategy_by_name,
    get_strategy_for_file,
)


def test_metal_parsing_and_local_bindings(tmp_path: Path):
    code = """
#include <metal_stdlib>
#include "math_utils.metal"
using namespace metal;

namespace shaders {
    enum Mode { Fast, Accurate };

    struct Uniforms {
        float scale;
        float apply(float v) const {
            return v * scale;
        }
    };

    template <typename T>
    T clamp_val(T x, T lo, T hi) {
        return clamp(x, lo, hi);
    }

    // Compute vertex position
    vertex float4 vs_main(uint vid [[vertex_id]], constant Uniforms& u [[buffer(0)]]) {
        float s = u.apply(1.0f);
        return float4(clamp_val(s, 0.0f, 1.0f));
    }

    fragment float4 fs_main(float4 pos [[stage_in]]) {
        return pos;
    }

    kernel void compute_add(device const float* a [[buffer(0)]],
                            device float* out [[buffer(1)]],
                            uint gid [[thread_position_in_grid]]) {
        out[gid] = helper_add(a[gid], 1.0f);
        atomic_fetch_add_explicit((device atomic_uint*)&out[0], 1, memory_order_relaxed);
    }
}
"""
    file_path = tmp_path / "shader.metal"
    file_path.write_text(code, encoding="utf-8")

    parser = MetalParser()
    result = parser.parse_file(file_path, tmp_path)

    nodes = {n.id: n for n in result.nodes}
    assert "shader.metal" in nodes
    assert nodes["shader.metal"].type == "file"

    assert "shader.metal::shaders" in nodes
    assert nodes["shader.metal::shaders"].type == "namespace"

    assert "shader.metal::shaders.Mode" in nodes
    assert nodes["shader.metal::shaders.Mode"].type == "enum"

    assert "shader.metal::shaders.Uniforms" in nodes
    assert nodes["shader.metal::shaders.Uniforms"].type == "struct"

    assert "shader.metal::shaders.Uniforms.apply" in nodes
    assert nodes["shader.metal::shaders.Uniforms.apply"].type == "method"

    assert "shader.metal::shaders.clamp_val" in nodes
    assert "shader.metal::shaders.vs_main" in nodes
    assert "shader.metal::shaders.fs_main" in nodes
    assert "shader.metal::shaders.compute_add" in nodes
    assert "Compute vertex position" in nodes["shader.metal::shaders.vs_main"].docstring
    assert nodes["shader.metal::shaders.vs_main"].local_bindings == {"u": "Uniforms"}

    imports = {(e.source, e.target) for e in result.edges if e.relation == "imports"}
    assert ("shader.metal", "metal_stdlib") in imports
    assert ("shader.metal", "math_utils.metal") in imports

    calls = {(e.source, e.target) for e in result.edges if e.relation == "calls"}
    assert ("shader.metal::shaders.vs_main", "u.apply") in calls
    assert ("shader.metal::shaders.vs_main", "clamp_val") in calls
    assert ("shader.metal::shaders.compute_add", "helper_add") in calls


def test_metal_cross_file_graph_resolution(tmp_path: Path):
    utils_file = tmp_path / "math_utils.metal"
    utils_file.write_text(
        """
struct Uniforms {
    float scale;
    float apply(float v) const {
        return v * scale;
    }
};

float helper_add(float a, float b) {
    return a + b;
}
""",
        encoding="utf-8",
    )

    shader_file = tmp_path / "shader.metal"
    shader_file.write_text(
        """
#include <metal_stdlib>
#include "math_utils.metal"
using namespace metal;

kernel void compute_main(constant Uniforms& u [[buffer(0)]],
                         device float* out [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    float scaled = u.apply(1.0f);
    out[gid] = helper_add(scaled, 2.0f);
}
""",
        encoding="utf-8",
    )

    discovered = discover_files(tmp_path, {"metal"}, set())
    assert len(discovered) == 2
    assert all(lang == "metal" for _, lang in discovered)

    parser = MetalParser()
    extractions = [parser.parse_file(fp, tmp_path) for fp, _ in discovered]
    G = build_graph(extractions, tmp_path)

    assert G.has_edge("shader.metal", "math_utils.metal")
    assert G["shader.metal"]["math_utils.metal"]["relation"] == "imports"

    assert G.has_edge("shader.metal::compute_main", "math_utils.metal::Uniforms.apply")
    assert G.has_edge("shader.metal::compute_main", "math_utils.metal::helper_add")

    stats = G.graph["resolution_stats"]
    assert stats.internal_unresolved == 0


def test_metal_strategy():
    strat_by_name = get_strategy_by_name("metal")
    strat_by_file = get_strategy_for_file("kernels/add.metal")
    assert isinstance(strat_by_name, MetalStrategy)
    assert isinstance(strat_by_file, MetalStrategy)

    assert strat_by_name.is_path_target("math_utils.metal") is True
    assert strat_by_name.is_path_target("common.h") is True
    assert strat_by_name.is_stdlib("metal_stdlib") is True
    assert strat_by_name.is_stdlib("metal") is True
    assert strat_by_name.is_builtin("float4") is True
    assert strat_by_name.is_builtin("threadgroup_barrier") is True
    assert strat_by_name.is_builtin("atomic_fetch_add_explicit") is True

    assert (
        strat_by_name.extract_return_type("vertex VertexOut vs_main(uint vid)")
        == "VertexOut"
    )
    assert (
        strat_by_name.extract_return_type("fragment float4 fs_main(VertexOut in)")
        == "float4"
    )
    assert (
        strat_by_name.extract_return_type("kernel void compute_add(device float* out)")
        is None
    )
