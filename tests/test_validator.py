from __future__ import annotations

import json
from pathlib import Path
import uuid

from experiments.validation_demo import run_demo
from sce_photonics.validation.validator import compare_predictions


def _workspace_test_dir() -> Path:
    directory = Path("results") / "_test_outputs" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def test_compare_predictions_regime_matching_logic() -> None:
    output = compare_predictions(
        photonic_result={"photonic_regime": "boundary_like", "photonic_confidence": 0.8},
        sce_result={"regime": "boundary", "metrics": {"confidence": 0.75}},
    )
    assert output["regime_match_photonic_sce"] is True
    assert output["regime_match_sce_simulation"] is None


def test_compare_predictions_confidence_gap() -> None:
    output = compare_predictions(
        photonic_result={"photonic_regime": "unity_like", "photonic_confidence": 0.9},
        sce_result={"regime": "boundary", "metrics": {"confidence": 0.4}},
    )
    assert output["confidence_gap"] == 0.5


def test_compare_predictions_validation_score_bounded_with_simulation() -> None:
    output = compare_predictions(
        photonic_result={"photonic_regime": "fragmentation_like", "photonic_confidence": 0.2},
        sce_result={"regime": "fragmentation", "metrics": {"confidence": 0.25}},
        simulation_result={"simulation_regime": "fragmentation", "simulation_confidence": 0.2},
    )
    assert 0.0 <= float(output["validation_score"]) <= 1.0


def test_validation_demo_writes_json() -> None:
    output_json = _workspace_test_dir() / "validation_demo.json"
    payload = run_demo(output_path=output_json, sce_mode="system")
    assert output_json.exists()
    assert "validation" in payload

    written = json.loads(output_json.read_text(encoding="utf-8"))
    assert "validation" in written
    required = {
        "photonic_regime",
        "sce_regime",
        "photonic_confidence",
        "sce_confidence",
        "confidence_gap",
        "validation_score",
    }
    assert required.issubset(set(written["validation"].keys()))
