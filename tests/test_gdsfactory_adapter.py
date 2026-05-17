from __future__ import annotations

from pathlib import Path
import uuid

import experiments.gdsfactory_export_demo as demo_module
from sce_photonics.adapters import gdsfactory_adapter
from sce_photonics.circuits.components import Detector, Splitter, Waveguide
from sce_photonics.circuits.graph import PhotonicCircuitGraph


def _workspace_test_dir() -> Path:
    directory = Path("results") / "_test_outputs" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _build_graph() -> PhotonicCircuitGraph:
    graph = PhotonicCircuitGraph()
    graph.add_component(Splitter(component_id="s0"))
    graph.add_component(Waveguide(component_id="w0"))
    graph.add_component(Detector(component_id="d0"))
    graph.connect("s0", "w0", loss=0.03, phase_shift=0.1, coupling=0.9)
    graph.connect("w0", "d0", loss=0.05, phase_shift=0.2, coupling=0.85)
    return graph


def test_gdsfactory_availability_check_returns_bool() -> None:
    available = gdsfactory_adapter.is_available()
    assert isinstance(available, bool)


def test_export_graph_returns_placeholder_when_missing(monkeypatch) -> None:
    monkeypatch.setattr(gdsfactory_adapter, "_load_gdsfactory", lambda: None)
    result = gdsfactory_adapter.export_graph(_build_graph(), output_gds=Path("results/placeholder.gds"))
    assert isinstance(result, dict)
    assert result["available"] is False
    assert result["component_count"] == 3
    assert result["connection_count"] == 2


def test_demo_runs_when_gdsfactory_absent(monkeypatch) -> None:
    monkeypatch.setattr(gdsfactory_adapter, "_load_gdsfactory", lambda: None)
    output_gds = _workspace_test_dir() / "demo_circuit.gds"

    result = demo_module.run_demo(output_gds=output_gds)
    assert isinstance(result, dict)
    assert result["available"] is False

    rc = demo_module.main(["--output", str(output_gds)])
    assert rc == 0


def test_export_graph_activates_generic_pdk_when_gdsfactory_available(monkeypatch) -> None:
    activation = {"called": False}

    class _FakePDK:
        def activate(self) -> None:
            activation["called"] = True

    class _FakeRef:
        def move(self, position) -> None:
            _ = position

    class _FakeComponent:
        def __init__(self, name: str = "fake") -> None:
            self.name = name
            self.labels: list[tuple[str, tuple[float, float], tuple[int, int]]] = []
            self.polygons: list[tuple[list[tuple[float, float]], tuple[int, int]]] = []
            self.refs: list[object] = []

        def __lshift__(self, item):
            self.refs.append(item)
            return _FakeRef()

        def add_label(self, text, position, layer) -> None:
            self.labels.append((str(text), tuple(position), tuple(layer)))

        def add_polygon(self, points, layer) -> None:
            self.polygons.append((list(points), tuple(layer)))

        def write_gds(self, path: str) -> None:
            Path(path).write_text("fake_gds", encoding="utf-8")

    class _FakeGf:
        Component = _FakeComponent

        class components:
            @staticmethod
            def rectangle(size=(1.0, 1.0), layer=(1, 0)):
                return {"size": size, "layer": layer}

    class _FakeGenericTech:
        @staticmethod
        def get_generic_pdk():
            return _FakePDK()

    monkeypatch.setattr(gdsfactory_adapter, "_load_gdsfactory", lambda: _FakeGf())

    original_import_module = gdsfactory_adapter.importlib.import_module

    def _fake_import_module(name: str):
        if name == "gdsfactory.generic_tech":
            return _FakeGenericTech()
        return original_import_module(name)

    monkeypatch.setattr(gdsfactory_adapter.importlib, "import_module", _fake_import_module)

    output_gds = _workspace_test_dir() / "mock_export.gds"
    exported = gdsfactory_adapter.export_graph(_build_graph(), output_gds=output_gds)
    assert isinstance(exported, _FakeComponent)
    assert activation["called"] is True
    assert output_gds.exists()
