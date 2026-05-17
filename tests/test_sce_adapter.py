from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import pytest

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
            metadata={
                "structural_prediction": {"regime": "boundary"},
                "region_evaluation": {"matched": True, "region_name": "region-a"},
                "final_prediction": {"confidence": 0.42},
            },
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
        },
        mode="structural",
        debug=True,
    )

    assert output["regime"] == "boundary"
    assert output["metrics"]["confidence"] == 0.42
    assert output["risks"]["collapse_risk"] == pytest.approx(0.31, abs=0.05)
    assert output["raw_result"]["behavior"] == "transitional"
    assert output["predictor_input_dict"]["faces"] == 8
    assert output["metadata"] is not None
    assert output["region_evaluation"]["region_name"] == "region-a"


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


def test_analyze_field_passes_expanded_photonics_features(monkeypatch) -> None:
    captured: dict[str, float] = {}

    def _fake_analyze_features(features, mode=None, debug=False, profile=None):
        captured.update(features)
        return {
            "regime": "boundary",
            "metrics": {"integration_score": 0.5},
            "risks": {"collapse_risk": 0.5, "fragmentation_risk": 0.5},
            "raw_result": {"mocked": True},
        }

    monkeypatch.setattr(sce_adapter, "analyze_features", _fake_analyze_features)
    sce_adapter.analyze_field(
        field=[[1.0, 0.5], [0.2, 0.1]],
        metrics={
            "source_count": 3,
            "normalized_intensity_entropy": 0.4,
            "phase_coherence": 0.6,
            "fringe_visibility": 0.7,
            "intensity_contrast": 0.3,
            "peak_concentration": 0.12,
            "spectral_concentration": 0.09,
            "spatial_autocorrelation": 2.5,
            "integration_score": 0.55,
            "collapse_risk": 0.2,
            "fragmentation_risk": 0.3,
        },
    )

    for key in (
        "fringe_visibility",
        "intensity_contrast",
        "peak_concentration",
        "spectral_concentration",
        "spatial_autocorrelation",
    ):
        assert key in captured


def test_build_predictor_input_features_returns_valid_schema() -> None:
    payload = sce_adapter.build_predictor_input_features(
        {
            "source_count": 4,
            "phase_coherence": 0.6,
            "normalized_intensity_entropy": 0.4,
            "fringe_visibility": 0.7,
            "intensity_contrast": 0.4,
            "peak_concentration": 0.1,
            "spectral_concentration": 0.2,
            "spatial_autocorrelation": 2.0,
            "integration_score": 0.6,
            "collapse_risk": 0.2,
            "fragmentation_risk": 0.3,
        },
        mode="system",
    )
    for key in ("faces", "geometry", "mutation", "expansion", "collapse", "noise", "target"):
        assert key in payload
    assert isinstance(payload["faces"], int)
    assert payload["geometry"] in {"symmetric", "mixed", "asymmetric"}
    for key in ("mutation", "expansion", "collapse", "noise"):
        assert 0.0 <= payload[key] <= 1.0
    assert payload["selected_mode"] == "system"


def test_translation_diagnostics_three_cases() -> None:
    coherent = sce_adapter.build_predictor_input_features(
        {
            "source_count": 2,
            "phase_coherence": 0.9,
            "normalized_intensity_entropy": 0.2,
            "fringe_visibility": 0.9,
            "peak_concentration": 0.2,
            "spectral_concentration": 0.3,
            "spatial_autocorrelation": 4.0,
            "integration_score": 0.8,
            "collapse_risk": 0.1,
            "fragmentation_risk": 0.1,
        }
    )
    boundary = sce_adapter.build_predictor_input_features(
        {
            "source_count": 4,
            "phase_coherence": 0.5,
            "normalized_intensity_entropy": 0.5,
            "fringe_visibility": 0.55,
            "peak_concentration": 0.06,
            "spectral_concentration": 0.11,
            "spatial_autocorrelation": 1.4,
            "integration_score": 0.45,
            "collapse_risk": 0.35,
            "fragmentation_risk": 0.5,
        }
    )
    diffuse = sce_adapter.build_predictor_input_features(
        {
            "source_count": 8,
            "phase_coherence": 0.1,
            "normalized_intensity_entropy": 0.9,
            "fringe_visibility": 0.1,
            "peak_concentration": 0.01,
            "spectral_concentration": 0.02,
            "spatial_autocorrelation": 0.3,
            "integration_score": 0.1,
            "collapse_risk": 0.7,
            "fragmentation_risk": 0.9,
        }
    )
    assert coherent["geometry"] != diffuse["geometry"] or coherent["faces"] != diffuse["faces"]

    for case in (coherent, boundary, diffuse):
        for key in ("mutation", "expansion", "collapse", "noise"):
            assert 0.0 <= float(case[key]) <= 1.0

    assert float(coherent["mutation"]) < float(boundary["mutation"]) < float(diffuse["mutation"])
    assert float(coherent["noise"]) < float(boundary["noise"]) < float(diffuse["noise"])
    assert float(coherent["collapse"]) > float(boundary["collapse"]) > float(diffuse["collapse"])

    contrast_delta = sum(abs(float(coherent[key]) - float(diffuse[key])) for key in ("mutation", "expansion", "collapse", "noise"))
    assert contrast_delta > 0.35


def test_reference_profile_case_calibration_ranges() -> None:
    unity = sce_adapter.build_predictor_input_features(
        {
            "source_count": 2,
            "case_name": "unity_reference",
            "target": "unity_reference",
            "phase_coherence": 0.9,
            "normalized_intensity_entropy": 0.2,
            "fringe_visibility": 0.9,
            "intensity_uniformity": 0.8,
            "spectral_concentration": 0.2,
            "spectral_entropy": 0.2,
            "spatial_autocorrelation": 6.0,
            "phase_gradient_disorder": 0.1,
            "hotspot_count": 1,
            "integration_score": 0.8,
            "collapse_risk": 0.1,
            "fragmentation_risk": 0.1,
        },
        profile="reference",
    )
    boundary = sce_adapter.build_predictor_input_features(
        {
            "source_count": 4,
            "case_name": "boundary_reference",
            "target": "boundary_reference",
            "phase_coherence": 0.45,
            "normalized_intensity_entropy": 0.55,
            "fringe_visibility": 0.6,
            "intensity_uniformity": 0.5,
            "spectral_concentration": 0.12,
            "spectral_entropy": 0.4,
            "spatial_autocorrelation": 2.0,
            "phase_gradient_disorder": 0.4,
            "hotspot_count": 10,
            "integration_score": 0.45,
            "collapse_risk": 0.35,
            "fragmentation_risk": 0.5,
        },
        profile="reference",
    )
    fragmented = sce_adapter.build_predictor_input_features(
        {
            "source_count": 16,
            "case_name": "fragmentation_reference",
            "target": "fragmentation_reference",
            "phase_coherence": 0.1,
            "normalized_intensity_entropy": 0.9,
            "fringe_visibility": 0.2,
            "intensity_uniformity": 0.3,
            "spectral_concentration": 0.03,
            "spectral_entropy": 0.7,
            "spatial_autocorrelation": 0.5,
            "phase_gradient_disorder": 0.9,
            "hotspot_count": 100,
            "integration_score": 0.1,
            "collapse_risk": 0.8,
            "fragmentation_risk": 0.9,
        },
        profile="reference",
    )

    assert unity["geometry"] == "symmetric"
    assert unity["mutation"] <= 0.10
    assert unity["noise"] <= 0.01

    assert boundary["geometry"] == "mixed"
    assert 0.20 <= boundary["mutation"] <= 0.30
    assert 0.03 <= boundary["noise"] <= 0.10

    assert fragmented["geometry"] in {"asymmetric", "mixed"}
    assert fragmented["mutation"] >= 0.40
    assert fragmented["noise"] >= 0.10
    assert fragmented["expansion"] > fragmented["collapse"]
