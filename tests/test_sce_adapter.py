from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from sce_photonics.adapters import sce_adapter


@dataclass
class _FakePredictResponse:
    mode: str
    regime: str
    behavior: str
    confidence: float
    metadata: dict | None = None


def test_is_available_false_when_sce_missing(monkeypatch) -> None:
    monkeypatch.setattr(sce_adapter, "_get_sce_bindings", lambda: None)
    assert sce_adapter.is_available() is False


def test_analyze_features_uses_mocked_sce_predictor(monkeypatch) -> None:
    class _FakePredictorInput:
        def __init__(self, **kwargs):
            self.payload = kwargs

    def _fake_run_predict(input_data, mode="structural"):
        assert mode == "structural"
        assert input_data.payload["faces"] == 8
        return _FakePredictResponse(
            mode=mode,
            regime="boundary",
            behavior="transitional",
            confidence=0.42,
        )

    monkeypatch.setattr(sce_adapter, "_get_sce_bindings", lambda: (_fake_run_predict, _FakePredictorInput))
    output = sce_adapter.analyze_features(
        {
            "faces": 8,
            "phase_coherence": 0.61,
            "normalized_intensity_entropy": 0.44,
            "integration_score": 0.33,
            "collapse_risk": 0.31,
            "fragmentation_risk": 0.36,
        }
    )

    assert output["regime"] == "boundary"
    assert output["metrics"]["confidence"] == 0.42
    assert output["risks"]["collapse_risk"] == 0.31
    assert output["raw_result"]["behavior"] == "transitional"


def test_analyze_features_accepts_graph_and_fallback(monkeypatch) -> None:
    monkeypatch.setattr(sce_adapter, "_get_sce_bindings", lambda: None)
    graph = nx.Graph()
    graph.add_nodes_from([0, 1, 2, 3])
    graph.add_edges_from([(0, 1), (1, 2)])
    graph.graph["phase_coherence"] = 0.3
    graph.graph["normalized_intensity_entropy"] = 0.8

    output = sce_adapter.analyze_features(graph)
    assert output["regime"] in {"unity", "boundary", "fragmentation"}
    assert "raw_result" in output
