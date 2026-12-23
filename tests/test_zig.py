from pathlib import Path

from codegraph_gen.builder import build_graph
from codegraph_gen.detect import discover_files
from codegraph_gen.parser.zig import ZigParser
from codegraph_gen.resolver_strategy import (
    ZigStrategy,
    get_strategy_by_name,
    get_strategy_for_file,
)


def test_zig_parsing_and_bindings(tmp_path: Path):
    code = """
const std = @import("std");
const utils = @import("utils.zig");
const Helper = @import("utils.zig").Helper;

/// A 2D point
pub const Point = struct {
    x: f32,
    y: f32,

    /// Compute distance
    pub fn distance(self: *const Point, other: Point) f32 {
        return utils.hypot(self.x, other.y);
    }

    pub fn init(x: f32, y: f32) Point {
        return Point{ .x = x, .y = y };
    }
};

pub const Color = enum { red, green, blue };
pub const Value = union(enum) { int: i64, point: Point };
pub const Handle = opaque {};

pub fn create(h: Helper) !Point {
    const p = Point.init(1.0, 2.0);
    const p2: Point = .{ .x = 3.0, .y = 4.0 };
    _ = p.distance(p2);
    h.run();
    return p;
}
"""
    file_path = tmp_path / "main.zig"
    file_path.write_text(code, encoding="utf-8")

    parser = ZigParser()
    result = parser.parse_file(file_path, tmp_path)

    nodes = {n.id: n for n in result.nodes}
    assert "main.zig" in nodes
    assert nodes["main.zig"].type == "file"

    assert "main.zig::Point" in nodes
    assert nodes["main.zig::Point"].type == "struct"
    assert "A 2D point" in nodes["main.zig::Point"].docstring

    assert "main.zig::Point.distance" in nodes
    assert nodes["main.zig::Point.distance"].type == "method"
    assert "Compute distance" in nodes["main.zig::Point.distance"].docstring
    assert nodes["main.zig::Point.distance"].local_bindings == {
        "self": "Point",
        "other": "Point",
    }

    assert "main.zig::Point.init" in nodes
    assert "main.zig::Color" in nodes
    assert nodes["main.zig::Color"].type == "enum"
    assert "main.zig::Value" in nodes
    assert nodes["main.zig::Value"].type == "union"
    assert "main.zig::Handle" in nodes

    assert "main.zig::create" in nodes
    assert nodes["main.zig::create"].type == "function"
    assert nodes["main.zig::create"].local_bindings == {
        "h": "Helper",
        "p": "Point.init",
        "p2": "Point",
    }

    imports = [
        (e.source, e.target, e.import_map)
        for e in result.edges
        if e.relation == "imports"
    ]
    assert ("main.zig", "std", {"std": "std"}) in imports
    assert ("main.zig", "utils.zig", {"utils": "utils"}) in imports
    assert ("main.zig", "utils.zig", {"Helper": "Helper"}) in imports

    calls = {(e.source, e.target) for e in result.edges if e.relation == "calls"}
    assert ("main.zig::Point.distance", "utils.hypot") in calls
    assert ("main.zig::create", "Point.init") in calls
    assert ("main.zig::create", "p.distance") in calls
    assert ("main.zig::create", "h.run") in calls


def test_zig_cross_file_graph_resolution(tmp_path: Path):
    utils_file = tmp_path / "utils.zig"
    utils_file.write_text(
        """
pub const Helper = struct {
    pub fn run(self: *const Helper) void {
        _ = self;
    }
};

pub fn hypot(a: f32, b: f32) f32 {
    return a + b;
}
""",
        encoding="utf-8",
    )

    main_file = tmp_path / "main.zig"
    main_file.write_text(
        """
const std = @import("std");
const utils = @import("utils.zig");
const Helper = @import("utils.zig").Helper;

pub const Point = struct {
    x: f32,
    y: f32,

    pub fn init(x: f32, y: f32) Point {
        return Point{ .x = x, .y = y };
    }

    pub fn distance(self: *const Point) f32 {
        return utils.hypot(self.x, self.y);
    }
};

pub fn boot(h: Helper) !f32 {
    const p = Point.init(3.0, 4.0);
    h.run();
    return p.distance();
}
""",
        encoding="utf-8",
    )

    discovered = discover_files(tmp_path, {"zig"}, set())
    assert len(discovered) == 2
    assert all(lang == "zig" for _, lang in discovered)

    parser = ZigParser()
    extractions = [parser.parse_file(fp, tmp_path) for fp, _ in discovered]
    G = build_graph(extractions, tmp_path)

    assert G.has_edge("main.zig", "utils.zig")
    assert G["main.zig"]["utils.zig"]["relation"] == "imports"
    assert G.has_edge("main.zig::Point.distance", "utils.zig::hypot")
    assert G.has_edge("main.zig::boot", "main.zig::Point.init")
    assert G.has_edge("main.zig::boot", "main.zig::Point.distance")
    assert G.has_edge("main.zig::boot", "utils.zig::Helper.run")

    stats = G.graph["resolution_stats"]
    assert stats.internal_unresolved == 0


def test_zig_strategy():
    strat_by_name = get_strategy_by_name("zig")
    strat_by_file = get_strategy_for_file("src/main.zig")
    assert isinstance(strat_by_name, ZigStrategy)
    assert isinstance(strat_by_file, ZigStrategy)

    assert strat_by_name.is_path_target("utils.zig") is True
    assert strat_by_name.is_stdlib("std") is True
    assert strat_by_name.is_stdlib("builtin") is True
    assert strat_by_name.is_builtin("@import") is True
    assert strat_by_name.is_builtin("@intCast") is True

    assert strat_by_name.extract_return_type("pub fn init(x: f32) Point") == "Point"
    assert (
        strat_by_name.extract_return_type("pub fn create(h: Helper) !Point") == "Point"
    )
    assert (
        strat_by_name.extract_return_type("fn load() MyError!?*const Config")
        == "Config"
    )
    assert strat_by_name.extract_return_type("pub fn main() !void") is None
    assert strat_by_name.extract_return_type("fn add(a: u32, b: u32) u32") is None
