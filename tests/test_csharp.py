from pathlib import Path

from codegraph_gen.builder import build_graph
from codegraph_gen.detect import discover_files
from codegraph_gen.parser.csharp import CSharpParser
from codegraph_gen.resolver_strategy import (
    CSharpStrategy,
    get_strategy_by_name,
    get_strategy_for_file,
)


def test_csharp_parsing_and_bindings(tmp_path: Path):
    code = """
using System;
using System.Threading.Tasks;
using Demo.Services;
using AliasHelper = Demo.Services.Helper;

namespace Demo.App;

/// <summary>Runner contract.</summary>
public interface IRunner {
    void Run();
}

public record UserDto(string Name);
public enum Status { Ready, Done }
public struct Config {
    public int Retries;
}

/// Main application class
public class App : BaseApp, IRunner {
    private readonly Helper _helper;
    public Helper ActiveHelper { get; set; }

    public App(Helper helper) {
        _helper = helper;
    }

    public async Task<UserDto> LoadAsync(int id) {
        var svc = new Helper();
        Helper explicitSvc = CreateHelper();
        _helper.Execute();
        svc.Execute();
        explicitSvc.Execute();
        Run();
        return new UserDto("ok");
    }

    public void Run() {
        Console.WriteLine("running");
    }
}
"""
    file_path = tmp_path / "App.cs"
    file_path.write_text(code, encoding="utf-8")

    parser = CSharpParser()
    result = parser.parse_file(file_path, tmp_path)

    nodes = {n.id: n for n in result.nodes}
    assert "App.cs" in nodes
    assert nodes["App.cs"].type == "file"

    assert "App.cs::IRunner" in nodes
    assert nodes["App.cs::IRunner"].type == "interface"
    assert "Runner contract" in nodes["App.cs::IRunner"].docstring

    assert "App.cs::UserDto" in nodes
    assert "App.cs::Status" in nodes
    assert nodes["App.cs::Status"].type == "enum"
    assert "App.cs::Config" in nodes
    assert nodes["App.cs::Config"].type == "struct"

    assert "App.cs::App" in nodes
    assert nodes["App.cs::App"].type == "class"
    assert "Main application class" in nodes["App.cs::App"].docstring
    assert nodes["App.cs::App"].local_bindings == {
        "_helper": "Helper",
        "ActiveHelper": "Helper",
    }

    assert "App.cs::App.LoadAsync" in nodes
    assert nodes["App.cs::App.LoadAsync"].type == "method"
    assert nodes["App.cs::App.LoadAsync"].local_bindings["this"] == "App"
    assert nodes["App.cs::App.LoadAsync"].local_bindings["_helper"] == "Helper"
    assert nodes["App.cs::App.LoadAsync"].local_bindings["svc"] == "Helper"
    assert nodes["App.cs::App.LoadAsync"].local_bindings["explicitSvc"] == "Helper"

    inherits = {(e.source, e.target) for e in result.edges if e.relation == "inherits"}
    assert ("App.cs::App", "BaseApp") in inherits
    assert ("App.cs::App", "IRunner") in inherits

    imports = [
        (e.source, e.target, e.import_map)
        for e in result.edges
        if e.relation == "imports"
    ]
    assert ("App.cs", "System", {"*": "*"}) in imports
    assert ("App.cs", "Demo.Services.Helper", {"AliasHelper": "Helper"}) in imports

    calls = {(e.source, e.target) for e in result.edges if e.relation == "calls"}
    assert ("App.cs::App.LoadAsync", "_helper.Execute") in calls
    assert ("App.cs::App.LoadAsync", "svc.Execute") in calls
    assert ("App.cs::App.LoadAsync", "Run") in calls


def test_csharp_cross_file_sibling_resolution(tmp_path: Path):
    helper_file = tmp_path / "Helper.cs"
    helper_file.write_text(
        """
namespace Demo;

public class Helper {
    public void Execute() {}
}
""",
        encoding="utf-8",
    )

    app_file = tmp_path / "App.cs"
    app_file.write_text(
        """
using System;
using System.Threading.Tasks;

namespace Demo;

public class App {
    private readonly Helper _helper;

    public App(Helper helper) {
        _helper = helper;
    }

    public Task<Helper> MakeHelperAsync() {
        return Task.FromResult(new Helper());
    }

    public void Start() {
        var h = MakeHelperAsync();
        h.Execute();
        _helper.Execute();
    }
}
""",
        encoding="utf-8",
    )

    discovered = discover_files(tmp_path, {"csharp"}, set())
    assert len(discovered) == 2
    assert all(lang == "csharp" for _, lang in discovered)

    parser = CSharpParser()
    extractions = [parser.parse_file(fp, tmp_path) for fp, _ in discovered]
    G = build_graph(extractions, tmp_path)

    assert G.has_edge("App.cs::App.Start", "App.cs::App.MakeHelperAsync")
    assert G.has_edge("App.cs::App.Start", "Helper.cs::Helper.Execute")
    assert G.has_edge("App.cs::App.MakeHelperAsync", "Helper.cs::Helper")

    stats = G.graph["resolution_stats"]
    assert stats.internal_unresolved == 0


def test_csharp_strategy():
    strat_by_name = get_strategy_by_name("csharp")
    strat_by_file = get_strategy_for_file("Services/App.cs")
    assert isinstance(strat_by_name, CSharpStrategy)
    assert isinstance(strat_by_file, CSharpStrategy)

    assert strat_by_name.has_package_sibling_scope() is True
    assert strat_by_name.is_stdlib("System") is True
    assert strat_by_name.is_stdlib("Microsoft") is True
    assert strat_by_name.is_builtin("Console") is True
    assert strat_by_name.is_builtin("Task") is True

    assert (
        strat_by_name.extract_return_type(
            "public async Task<UserDto> LoadAsync(int id)"
        )
        == "UserDto"
    )
    assert (
        strat_by_name.extract_return_type("public static Helper? CreateHelper()")
        == "Helper"
    )
    assert strat_by_name.extract_return_type("public void Run()") is None
    assert strat_by_name.extract_return_type("public async Task RunAsync()") is None
