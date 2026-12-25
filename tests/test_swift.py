"""Swift parser and cross-file extension / property resolution tests."""

from __future__ import annotations

from pathlib import Path

from codegraph_gen.builder import build_graph
from codegraph_gen.parser.swift import SwiftParser
from codegraph_gen.resolver_strategy import get_strategy_by_name


def _build(workspace: Path, files: dict[str, str]):
    parser = SwiftParser()
    extractions = []
    for rel, source in files.items():
        path = workspace / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source.strip() + "\n", encoding="utf-8")
        extractions.append(parser.parse_file(path, workspace))
    return build_graph(extractions, workspace)


def test_swift_type_kinds_nested_types_and_inheritance(tmp_path: Path):
    G = _build(
        tmp_path,
        {
            "Protocols.swift": """
protocol Renderable {
    func render() -> String
}

class BaseEngine {}
""",
            "Models.swift": """
struct PageModel: Renderable {
    enum Mode {
        case fast
    }
    func render() -> String { "ok" }
}

final class ConcreteEngine: BaseEngine {}

actor WorkerActor {
    func step() {}
}
""",
        },
    )

    assert G.nodes["Protocols.swift::Renderable"]["type"] == "interface"
    assert G.nodes["Protocols.swift::Renderable.render"]["type"] == "method"
    assert G.nodes["Models.swift::PageModel"]["type"] == "struct"
    assert G.nodes["Models.swift::PageModel.Mode"]["type"] == "enum"
    assert G.nodes["Models.swift::ConcreteEngine"]["type"] == "class"
    assert G.nodes["Models.swift::WorkerActor"]["type"] == "class"

    assert G.has_edge("Models.swift::PageModel", "Protocols.swift::Renderable")
    assert (
        G.edges["Models.swift::PageModel", "Protocols.swift::Renderable"]["relation"]
        == "inherits"
    )
    assert G.has_edge("Models.swift::ConcreteEngine", "Protocols.swift::BaseEngine")
    assert (
        G.edges["Models.swift::ConcreteEngine", "Protocols.swift::BaseEngine"][
            "relation"
        ]
        == "inherits"
    )
    # Function signature must not retain trailing '{'
    assert not G.nodes["Models.swift::PageModel.render"]["signature"].endswith("{")


def test_swift_extension_does_not_shadow_primary_type_or_stdlib(tmp_path: Path):
    G = _build(
        tmp_path,
        {
            "Models/DetectedBarcode.swift": """
nonisolated struct DetectedBarcode: Sendable {
    let id: String
    var webURL: URL? { nil }
}
""",
            "Engine/BarcodeService.swift": """
private extension DetectedBarcode {
    func normalized() -> String { id }
}

private extension Data {
    func hex() -> String { "" }
}
""",
            "Tests/BarcodeTests.swift": """
struct BarcodeTests {
    func testCreate() {
        let b = DetectedBarcode(id: "1")
        let d = Data()
        _ = b.normalized()
        _ = d
    }
}
""",
        },
    )

    # Extension must not create a duplicate class node for DetectedBarcode or Data
    assert "Engine/BarcodeService.swift::DetectedBarcode" not in G.nodes
    assert "Engine/BarcodeService.swift::Data" not in G.nodes
    assert "Models/DetectedBarcode.swift::DetectedBarcode" in G.nodes
    assert "Models/DetectedBarcode.swift::DetectedBarcode.webURL" in G.nodes

    # Cross-directory constructor call resolves cleanly to the single primary struct
    assert G.has_edge(
        "Tests/BarcodeTests.swift::BarcodeTests.testCreate",
        "Models/DetectedBarcode.swift::DetectedBarcode",
    )
    # Cross-file extension method call on typed local resolves cleanly
    assert G.has_edge(
        "Tests/BarcodeTests.swift::BarcodeTests.testCreate",
        "Engine/BarcodeService.swift::DetectedBarcode.normalized",
    )
    stats = G.graph["resolution_stats"]
    assert stats.category_unresolved("internal") == 0


def test_swift_cross_file_extension_computed_property_and_self_calls(tmp_path: Path):
    G = _build(
        tmp_path,
        {
            "Storage/AppDatabase.swift": """
final class AppDatabase {
    init() {
        try migrator.migrate()
    }
    func helper() {}
}
""",
            "Storage/AppDatabase+Migrations.swift": """
extension AppDatabase {
    var migrator: ExternalMigrator {
        self.helper()
        return ExternalMigrator()
    }
}
""",
        },
    )

    assert "Storage/AppDatabase+Migrations.swift::AppDatabase.migrator" in G.nodes
    assert G.has_edge(
        "Storage/AppDatabase.swift::AppDatabase.init",
        "Storage/AppDatabase+Migrations.swift::AppDatabase.migrator",
    )
    assert G.has_edge(
        "Storage/AppDatabase+Migrations.swift::AppDatabase.migrator",
        "Storage/AppDatabase.swift::AppDatabase.helper",
    )


def test_swift_field_projection_and_static_member_access(tmp_path: Path):
    G = _build(
        tmp_path,
        {
            "Protocols/Renderable.swift": """
protocol Renderable {
    func render()
}
""",
            "Models/ImageAdjustments.swift": """
struct ImageAdjustments {
    static let `default` = ImageAdjustments()
    mutating func rotateClockwise() {}
}
""",
            "Views/EditorSession.swift": """
final class EditorSession {
    // Method declared BEFORE stored property (tests order-independent lexical field lookup)
    func rotate() {
        adjustments.rotateClockwise()
    }

    func reset() {
        var fresh = ImageAdjustments.default
        let meta = ImageAdjustments.self
        let color = Color.blue
        fresh.rotateClockwise()
        _ = (meta, color)
    }

    func badCall() {
        ImageAdjustments.nonexistentMethod()
    }

    var adjustments: ImageAdjustments = .default
}
""",
            "Views/EditorSession+Renderable.swift": """
extension EditorSession: Renderable {
    func render() {
        adjustments.rotateClockwise()
    }
}
""",
        },
    )

    assert G.has_edge(
        "Views/EditorSession.swift::EditorSession.reset",
        "Models/ImageAdjustments.swift::ImageAdjustments",
    )
    assert G.has_edge(
        "Views/EditorSession.swift::EditorSession.reset",
        "Models/ImageAdjustments.swift::ImageAdjustments.rotateClockwise",
    )
    # Order-independent class field lookup
    assert G.has_edge(
        "Views/EditorSession.swift::EditorSession.rotate",
        "Models/ImageAdjustments.swift::ImageAdjustments.rotateClockwise",
    )
    # Cross-file extension bare field lookup + protocol conformance normalization
    assert G.has_edge(
        "Views/EditorSession+Renderable.swift::EditorSession.render",
        "Models/ImageAdjustments.swift::ImageAdjustments.rotateClockwise",
    )
    assert G.has_edge(
        "Views/EditorSession.swift::EditorSession",
        "Protocols/Renderable.swift::Renderable",
    )
    assert (
        G.edges[
            "Views/EditorSession.swift::EditorSession",
            "Protocols/Renderable.swift::Renderable",
        ]["relation"]
        == "inherits"
    )
    # Precision fallback: unknown static method must NOT falsely link to ImageAdjustments
    assert not G.has_edge(
        "Views/EditorSession.swift::EditorSession.badCall",
        "Models/ImageAdjustments.swift::ImageAdjustments",
    )


def test_swift_return_type_extraction():
    strategy = get_strategy_by_name("swift")
    assert (
        strategy.extract_return_type("func load() async throws -> ScannedPage?")
        == "ScannedPage"
    )
    assert (
        strategy.extract_return_type("func items() -> [DetectedBarcode]")
        == "DetectedBarcode"
    )
    assert (
        strategy.extract_return_type("var migrator: DatabaseMigrator")
        == "DatabaseMigrator"
    )
    assert strategy.extract_return_type("var body: some View") == "View"


def test_swift_lowercase_property_references_optional_chain_and_keypath(tmp_path: Path):
    G = _build(
        tmp_path,
        {
            "Models/BarcodeModels.swift": """
struct DetectedBarcode {
    let text: String
    var webURL: URL? { nil }
    var searchableText: String { text }
}
""",
            "Models/OCRResult.swift": """
struct OCRPageResult {
    var barcodes: [DetectedBarcode]?

    var searchableBarcodeText: String {
        guard let barcodes else { return "" }
        return barcodes
            .map(\\.searchableText)
            .joined(separator: "\\n")
    }
}
""",
            "Views/BarcodeView.swift": """
struct BarcodeDetailView {
    let barcode: DetectedBarcode

    var headerIconName: String {
        barcode.webURL != nil ? "link" : "barcode"
    }

    var headerHost: String {
        barcode.webURL?.host ?? ""
    }

    func inspect(item: DetectedBarcode, untyped: ExternalUnknown) {
        _ = item.webURL
        _ = untyped.webURL
    }

    func untypedLocal() {
        let mystery = makeUnknown()
        _ = mystery.webURL
    }

    private var activeBarcode: DetectedBarcode {
        barcode
    }

    var activeHeaderIcon: String {
        activeBarcode.webURL != nil ? "link" : "barcode"
    }
}
""",
        },
    )

    assert G.has_edge(
        "Views/BarcodeView.swift::BarcodeDetailView.headerIconName",
        "Models/BarcodeModels.swift::DetectedBarcode.webURL",
    )
    assert G.has_edge(
        "Views/BarcodeView.swift::BarcodeDetailView.headerHost",
        "Models/BarcodeModels.swift::DetectedBarcode.webURL",
    )
    assert G.has_edge(
        "Views/BarcodeView.swift::BarcodeDetailView.inspect",
        "Models/BarcodeModels.swift::DetectedBarcode.webURL",
    )
    assert G.has_edge(
        "Views/BarcodeView.swift::BarcodeDetailView.activeHeaderIcon",
        "Models/BarcodeModels.swift::DetectedBarcode.webURL",
    )
    assert G.has_edge(
        "Models/OCRResult.swift::OCRPageResult.searchableBarcodeText",
        "Models/BarcodeModels.swift::DetectedBarcode.searchableText",
    )
    # Precision guard: untyped lowercase receiver must not falsely match via global fallback
    assert not G.has_edge(
        "Views/BarcodeView.swift::BarcodeDetailView.untypedLocal",
        "Models/BarcodeModels.swift::DetectedBarcode.webURL",
    )


def test_swift_extension_self_init_delegation_avoids_self_loop(tmp_path: Path):
    G = _build(
        tmp_path,
        {
            "Models/DetectedBarcode.swift": """
struct DetectedBarcode {
    let id: String
    let text: String
}
""",
            "Engine/DocBarcodeService.swift": """
private extension DetectedBarcode {
    init(from raw: String) {
        self.init(id: raw, text: raw)
    }
}
""",
            "Models/ExplicitBox.swift": """
final class ExplicitBox {
    let value: Int
    init(value: Int) {
        self.value = value
    }
}
""",
            "Engine/ExplicitBox+Convenience.swift": """
extension ExplicitBox {
    convenience init() {
        self.init(value: 0)
    }
}
""",
        },
    )

    ext_init = "Engine/DocBarcodeService.swift::DetectedBarcode.init"
    primary_struct = "Models/DetectedBarcode.swift::DetectedBarcode"
    assert not G.has_edge(ext_init, ext_init)
    assert G.has_edge(ext_init, primary_struct)
    assert G.edges[ext_init, primary_struct]["relation"] == "calls"

    conv_init = "Engine/ExplicitBox+Convenience.swift::ExplicitBox.init"
    primary_init = "Models/ExplicitBox.swift::ExplicitBox.init"
    assert not G.has_edge(conv_init, conv_init)
    assert G.has_edge(conv_init, primary_init)
    assert G.edges[conv_init, primary_init]["relation"] == "calls"
