from __future__ import annotations

import csv
import json
from pathlib import Path
import uuid

import experiments.large_scale_validation as validation_module


def _workspace_test_dir() -> Path:
    directory = Path("results") / "_test_outputs" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _fake_analyze_field(field, metrics, mode=None, debug=False, profile=None):
    source_count = int(metrics.get("source_count", 2))
    frag = _clamp01(float(metrics.get("fragmentation_risk", 0.5)))
    integ = _clamp01(float(metrics.get("integration_score", 0.5)))
    visibility = _clamp01(float(metrics.get("fringe_visibility", 0.5)))
    spectral_entropy = _clamp01(float(metrics.get("spectral_entropy", 0.5)))

    if frag > 0.66:
        regime = "fragmentation"
        behavior = "diffuse"
        photonic_regime = "fragmentation_like"
    elif integ > 0.66 and visibility > 0.8:
        regime = "unity"
        behavior = "stable"
        photonic_regime = "unity_like"
    else:
        regime = "boundary"
        behavior = "transitional"
        photonic_regime = "boundary_like"

    predictor = {
        "faces": source_count,
        "geometry": "symmetric" if visibility > 0.8 else ("asymmetric" if frag > 0.66 else "mixed"),
        "mutation": _clamp01(0.1 + 0.7 * frag),
        "expansion": _clamp01(0.15 + 0.6 * frag + 0.2 * spectral_entropy),
        "collapse": _clamp01(0.1 + 0.75 * integ),
        "noise": _clamp01(0.1 + 0.7 * frag + 0.1 * (1.0 - visibility)),
    }

    return {
        "regime": regime,
        "metrics": {
            "confidence": _clamp01(0.5 + 0.4 * integ - 0.2 * frag),
            "behavior": behavior,
        },
        "risks": {
            "collapse_risk": _clamp01(float(metrics.get("collapse_risk", 0.5))),
            "fragmentation_risk": frag,
        },
        "predictor_input_dict": predictor,
        "photonic_regime": photonic_regime,
        "photonic_confidence": _clamp01(0.55 + 0.35 * abs(integ - frag)),
        "photonic_policy_reason": "test-double policy",
        "selected_mode": mode or "system",
        "selected_profile": profile or "default",
        "raw_result": {"mocked": True},
    }


def test_large_scale_validation_outputs_and_columns(monkeypatch) -> None:
    monkeypatch.setattr(validation_module, "analyze_field", _fake_analyze_field)
    monkeypatch.setattr(validation_module, "sce_is_available", lambda: True)

    workdir = _workspace_test_dir()
    output_csv = workdir / "large_scale.csv"
    summary_json = workdir / "large_scale_summary.json"
    report_md = workdir / "large_scale_report.md"

    rows = validation_module.run_experiment(
        output_csv=output_csv,
        summary_json=summary_json,
        report_md=report_md,
        num_samples=24,
        seed=77,
        grid_points=25,
    )

    assert len(rows) == 24
    assert output_csv.exists()
    assert summary_json.exists()
    assert report_md.exists()

    csv_rows = _read_rows(output_csv)
    assert len(csv_rows) == 24
    required_columns = {
        "sample_id",
        "sampling_mode",
        "sample_bucket",
        "source_count",
        "fringe_visibility",
        "spectral_entropy",
        "phase_gradient_disorder",
        "sce_regime",
        "sce_input_mutation",
        "sce_input_expansion",
        "sce_input_collapse",
        "sce_input_noise",
        "photonic_regime",
        "photonic_confidence",
    }
    assert required_columns.issubset(set(csv_rows[0].keys()))

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["num_samples"] == 24
    assert summary["sampling_mode"] == "random"
    assert sum(summary["photonic_regime_counts"].values()) == 24
    assert sum(summary["sce_regime_counts"].values()) == 24
    assert "sample_bucket_counts" in summary
    assert "photonic_regime_counts_by_bucket" in summary
    assert "sce_regime_counts_by_bucket" in summary
    assert "metric_correlations" in summary
    assert "sce_input_correlations" in summary
    assert "metric_vs_sce_input_correlations" in summary

    report_text = report_md.read_text(encoding="utf-8")
    assert "# Large-Scale Validation Report" in report_text
    assert "## Sampling Buckets" in report_text
    assert "## Regime Distributions" in report_text


def test_large_scale_validation_is_deterministic_for_seed(monkeypatch) -> None:
    monkeypatch.setattr(validation_module, "analyze_field", _fake_analyze_field)
    monkeypatch.setattr(validation_module, "sce_is_available", lambda: False)

    run_a = validation_module.run_validation(num_samples=18, seed=123, grid_points=23)
    run_b = validation_module.run_validation(num_samples=18, seed=123, grid_points=23)
    run_c = validation_module.run_validation(num_samples=18, seed=124, grid_points=23)

    assert run_a == run_b
    assert run_a != run_c


def test_large_scale_validation_stratified_distribution_and_determinism(monkeypatch) -> None:
    monkeypatch.setattr(validation_module, "analyze_field", _fake_analyze_field)
    monkeypatch.setattr(validation_module, "sce_is_available", lambda: False)

    run_a = validation_module.run_validation(
        num_samples=50,
        seed=99,
        grid_points=23,
        sampling_mode="stratified",
    )
    run_b = validation_module.run_validation(
        num_samples=50,
        seed=99,
        grid_points=23,
        sampling_mode="stratified",
    )
    run_c = validation_module.run_validation(
        num_samples=50,
        seed=100,
        grid_points=23,
        sampling_mode="stratified",
    )

    assert run_a == run_b
    assert run_a != run_c

    bucket_counts: dict[str, int] = {}
    for row in run_a:
        bucket = str(row["sample_bucket"])
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

    assert bucket_counts["coherent"] == 15
    assert bucket_counts["mixed"] == 20
    assert bucket_counts["fragmented"] == 15
    assert all(row["sampling_mode"] == "stratified" for row in run_a)


def test_large_scale_validation_cli_main_runs(monkeypatch) -> None:
    monkeypatch.setattr(validation_module, "analyze_field", _fake_analyze_field)
    monkeypatch.setattr(validation_module, "sce_is_available", lambda: True)

    workdir = _workspace_test_dir()
    output_csv = workdir / "cli.csv"
    summary_json = workdir / "cli_summary.json"
    report_md = workdir / "cli_report.md"

    rc = validation_module.main(
        [
            "--num-samples",
            "10",
            "--seed",
            "55",
            "--grid-points",
            "21",
            "--sampling-mode",
            "stratified",
            "--output",
            str(output_csv),
            "--summary-json",
            str(summary_json),
            "--report-md",
            str(report_md),
        ]
    )

    assert rc == 0
    assert output_csv.exists()
    assert summary_json.exists()
    assert report_md.exists()

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["sampling_mode"] == "stratified"
    assert summary["sample_bucket_counts"] == {"coherent": 3, "mixed": 4, "fragmented": 3}
