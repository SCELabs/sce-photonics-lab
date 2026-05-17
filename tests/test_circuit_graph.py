from __future__ import annotations

import csv
from pathlib import Path
import uuid

import pytest

from experiments.circuit_graph_demo import run_experiment
from sce_photonics.adapters import sce_adapter
from sce_photonics.circuits.components import Detector, PhaseShifter, Resonator, Splitter, Waveguide
from sce_photonics.circuits.graph import PhotonicCircuitGraph
from sce_photonics.circuits.simulation import compute_circuit_metrics


def _workspace_test_dir() -> Path:
    directory = Path("results") / "_test_outputs" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _build_small_graph() -> PhotonicCircuitGraph:
    graph = PhotonicCircuitGraph()
    graph.add_component(Splitter(component_id="s0", parameters={"ratio": 0.5}))
    graph.add_component(Waveguide(component_id="w0", parameters={"length": 12.0}))
    graph.add_component(PhaseShifter(component_id="p0", parameters={"delta_phi": 0.4}))
    graph.add_component(Resonator(component_id="r0", parameters={"q_factor": 1200}))
    graph.add_component(Detector(component_id="d0", parameters={"gain": 3}))
    graph.connect("s0", "w0", loss=0.05, phase_shift=0.2, coupling=0.9)
    graph.connect("w0", "p0", loss=0.08, phase_shift=0.5, coupling=0.82)
    graph.connect("p0", "r0", loss=0.06, phase_shift=0.35, coupling=0.78)
    graph.connect("r0", "d0", loss=0.07, phase_shift=0.4, coupling=0.81)
    return graph


def test_component_creation() -> None:
    component = Splitter(component_id="split_1", parameters={"ratio": 0.5, "enabled": True})
    assert component.component_id == "split_1"
    assert component.component_type == "splitter"
    assert component.parameters["ratio"] == 0.5


def test_graph_validation_rules() -> None:
    graph = PhotonicCircuitGraph()
    graph.add_component(Splitter(component_id="a"))
    graph.add_component(Waveguide(component_id="b"))

    with pytest.raises(ValueError, match="Duplicate component_id"):
        graph.add_component(Waveguide(component_id="b"))

    with pytest.raises(ValueError, match="Missing target component_id"):
        graph.connect("a", "missing", loss=0.0, phase_shift=0.0, coupling=1.0)

    with pytest.raises(ValueError, match="loss must be >= 0"):
        graph.connect("a", "b", loss=-0.1, phase_shift=0.0, coupling=1.0)

    with pytest.raises(ValueError, match="coupling must be in \\[0, 1\\]"):
        graph.connect("a", "b", loss=0.0, phase_shift=0.0, coupling=1.5)


def test_circuit_metric_calculation() -> None:
    graph = _build_small_graph()
    metrics = compute_circuit_metrics(graph)
    assert metrics.component_count == 5
    assert metrics.connection_count == 4
    assert 0.0 <= metrics.edge_density <= 1.0
    assert metrics.average_loss > 0.0
    assert metrics.average_coupling > 0.0
    assert metrics.phase_variance >= 0.0
    assert metrics.detector_count == 1
    assert metrics.resonator_count == 1
    assert metrics.phase_shifter_count == 1


def test_adapter_accepts_circuit_graph_features(monkeypatch) -> None:
    class _FakePredictorInput:
        def __init__(self, **kwargs):
            self.payload = kwargs

    captured: dict[str, object] = {}

    def _fake_run_predict(input_data, mode="system"):
        captured.update(input_data.payload)
        return {
            "regime": "boundary",
            "behavior": "transitional",
            "confidence": 0.62,
            "metadata": {},
        }

    monkeypatch.setattr(sce_adapter, "_get_sce_bindings", lambda: (_fake_run_predict, _FakePredictorInput))
    graph = _build_small_graph()
    result = sce_adapter.analyze_features(graph, mode="system", debug=True)

    assert result["regime"] == "boundary"
    assert captured["faces"] == 5
    assert 0.0 <= float(captured["mutation"]) <= 1.0
    assert 0.0 <= float(captured["expansion"]) <= 1.0
    assert 0.0 <= float(captured["collapse"]) <= 1.0
    assert 0.0 <= float(captured["noise"]) <= 1.0
    assert result["predictor_input_dict"]["faces"] == 5


def test_circuit_graph_demo_runs_and_writes_expected_rows() -> None:
    output_csv = _workspace_test_dir() / "circuit_graph_demo.csv"
    rows = run_experiment(output_csv=output_csv, use_sce=False)
    assert output_csv.exists()
    assert len(rows) == 3
    csv_rows = _read_rows(output_csv)
    assert len(csv_rows) == 3
    case_names = {row["case_name"] for row in csv_rows}
    assert case_names == {"coherent_ring", "boundary_mesh", "fragmented_random_mesh"}
