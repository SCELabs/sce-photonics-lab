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
