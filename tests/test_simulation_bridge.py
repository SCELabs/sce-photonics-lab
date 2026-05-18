from __future__ import annotations

from sce_photonics.circuits.components import Detector, Splitter, Waveguide
from sce_photonics.circuits.graph import PhotonicCircuitGraph
from sce_photonics.validation import simulation_bridge


def _build_graph() -> PhotonicCircuitGraph:
    graph = PhotonicCircuitGraph()
    graph.add_component(Splitter(component_id="s0"))
    graph.add_component(Waveguide(component_id="w0"))
    graph.add_component(Detector(component_id="d0"))
    graph.connect("s0", "w0", loss=0.03, phase_shift=0.1, coupling=0.9)
    graph.connect("w0", "d0", loss=0.05, phase_shift=0.2, coupling=0.85)
    return graph


def test_simulation_bridge_deterministic_output() -> None:
    graph = _build_graph()
    result_a = simulation_bridge.simulate_and_classify_from_circuit(graph)
    result_b = simulation_bridge.simulate_and_classify_from_circuit(graph)
    assert result_a == result_b


def test_simulation_bridge_has_regime_and_bounded_confidence() -> None:
    graph = _build_graph()
    result = simulation_bridge.simulate_and_classify_from_circuit(graph)
    assert "simulation_regime" in result
    assert "simulation_confidence" in result
    assert "simulation_metrics" in result
    assert "source_count" in result
    assert "generated_sources" in result
    assert "field_metrics" in result
    assert "graph_to_field_mapping_notes" in result
    assert int(result["source_count"]) >= 1
    assert isinstance(result["generated_sources"], list)
    assert isinstance(result["field_metrics"], dict)
    assert isinstance(result["graph_to_field_mapping_notes"], list)
    assert result["translation_profile"] in {"default", "coherence_preserving"}
    assert 0.0 <= float(result["simulation_confidence"]) <= 1.0


def test_coherence_preserving_reduces_phase_spread_vs_default() -> None:
    graph = _build_graph()
    default_result = simulation_bridge.simulate_and_classify_from_circuit(
        graph,
        translation_profile="default",
    )
    preserving_result = simulation_bridge.simulate_and_classify_from_circuit(
        graph,
        translation_profile="coherence_preserving",
    )
    default_phases = [float(item["phase"]) for item in default_result["generated_sources"]]
    preserving_phases = [float(item["phase"]) for item in preserving_result["generated_sources"]]
    default_spread = max(default_phases) - min(default_phases) if default_phases else 0.0
    preserving_spread = max(preserving_phases) - min(preserving_phases) if preserving_phases else 0.0
    assert preserving_spread <= default_spread + 1.0e-12


def test_simulation_bridge_graceful_fallback_on_failure(monkeypatch) -> None:
    graph = _build_graph()

    def _raise(*_args, **_kwargs):
        raise RuntimeError("forced failure")

    monkeypatch.setattr(simulation_bridge, "_field_sources_from_graph_coherence_preserving", _raise)
    result = simulation_bridge.simulate_and_classify_from_circuit(graph)
    assert result["simulation_regime"] == "unknown"
    assert result["simulation_confidence"] == 0.0
    assert "error" in result["simulation_metrics"]
    assert "error" in result["field_metrics"]
