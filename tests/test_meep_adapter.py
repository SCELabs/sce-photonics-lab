from __future__ import annotations

import json
from pathlib import Path
import uuid

import experiments.meep_simulation_demo as demo_module
from sce_photonics.adapters import meep_adapter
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
    graph.connect("s0", "w0", loss=0.02, phase_shift=0.1, coupling=0.9)
    graph.connect("w0", "d0", loss=0.03, phase_shift=0.2, coupling=0.85)
    return graph


def test_meep_availability_check_returns_bool() -> None:
    available = meep_adapter.is_available()
    assert isinstance(available, bool)


def test_simulate_graph_returns_placeholder_when_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(meep_adapter, "_load_meep", lambda: None)
    result = meep_adapter.simulate_graph(_build_graph(), wavelength=1.31, resolution=12)
    assert result["available"] is False
    assert result["status"] == "placeholder_unavailable"
    assert result["wavelength"] == 1.31
    assert result["resolution"] == 12
    assert result["component_count"] == 3
    assert result["connection_count"] == 2


def test_demo_writes_json_when_meep_absent(monkeypatch) -> None:
    monkeypatch.setattr(meep_adapter, "_load_meep", lambda: None)
    output_json = _workspace_test_dir() / "meep_simulation_demo.json"

    result = demo_module.run_demo(output_path=output_json)
    assert isinstance(result, dict)
    assert output_json.exists()

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert payload["available"] is False
    assert payload["status"] == "placeholder_unavailable"

    rc = demo_module.main(["--output", str(output_json)])
    assert rc == 0
