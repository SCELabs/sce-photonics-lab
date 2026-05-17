from __future__ import annotations

import csv
from pathlib import Path
import uuid

import experiments.photonic_phase_map as phase_map_module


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
    phase_disorder = float(metrics.get("phase_gradient_disorder", 0.5))
    frag = _clamp01(float(metrics.get("fragmentation_risk", 0.5)))
    integ = _clamp01(float(metrics.get("integration_score", 0.5)))

    if frag >= 0.70:
        regime = "fragmentation"
        photonic_regime = "fragmentation_like"
        behavior = "diffuse"
    elif integ >= 0.65:
        regime = "unity"
        photonic_regime = "unity_like"
        behavior = "stable"
    else:
        regime = "boundary"
        photonic_regime = "boundary_like"
        behavior = "transitional"

    return {
        "regime": regime,
        "metrics": {
            "confidence": _clamp01(0.45 + 0.35 * integ - 0.2 * frag),
            "behavior": behavior,
        },
        "predictor_input_dict": {
            "faces": source_count,
            "geometry": "asymmetric" if frag > 0.7 else ("symmetric" if integ > 0.7 else "mixed"),
            "mutation": _clamp01(0.1 + 0.65 * frag + 0.1 * phase_disorder),
            "expansion": _clamp01(0.1 + 0.55 * frag + 0.05 * phase_disorder),
            "collapse": _clamp01(0.1 + 0.75 * integ),
            "noise": _clamp01(0.05 + 0.7 * frag),
        },
        "selected_mode": mode or "system",
        "selected_profile": profile or "default",
        "photonic_regime": photonic_regime,
        "photonic_confidence": _clamp01(0.55 + 0.35 * abs(integ - frag)),
        "photonic_policy_reason": "test-double policy",
        "metadata": {"mocked": True},
        "raw_result": {"mocked": True},
    }


def test_phase_map_runs_deterministically(monkeypatch) -> None:
    monkeypatch.setattr(phase_map_module, "analyze_field", _fake_analyze_field)
    monkeypatch.setattr(phase_map_module, "sce_is_available", lambda: True)

    output_one = _workspace_test_dir() / "map_one.csv"
    output_two = _workspace_test_dir() / "map_two.csv"
    report_one = _workspace_test_dir() / "map_one.md"
    report_two = _workspace_test_dir() / "map_two.md"

    rows_one = phase_map_module.run_experiment(
        output_csv=output_one,
        output_report=report_one,
        source_counts=(2, 4),
        phase_disorders=(0.0, 0.6),
        field_noise_levels=(0.0, 0.1),
        seed=909,
        grid_points=31,
        save_heatmaps=False,
    )
    rows_two = phase_map_module.run_experiment(
        output_csv=output_two,
        output_report=report_two,
        source_counts=(2, 4),
        phase_disorders=(0.0, 0.6),
        field_noise_levels=(0.0, 0.1),
        seed=909,
        grid_points=31,
        save_heatmaps=False,
    )

    assert rows_one == rows_two
    assert len(rows_one) == 8


def test_phase_map_outputs_required_columns_and_report(monkeypatch) -> None:
    monkeypatch.setattr(phase_map_module, "analyze_field", _fake_analyze_field)
    monkeypatch.setattr(phase_map_module, "sce_is_available", lambda: False)

    workdir = _workspace_test_dir()
    output_csv = workdir / "phase_map.csv"
    output_report = workdir / "phase_map.md"

    rows = phase_map_module.run_experiment(
        output_csv=output_csv,
        output_report=output_report,
        source_counts=(2, 6),
        phase_disorders=(0.0, 0.5),
        field_noise_levels=(0.0,),
        seed=111,
        grid_points=27,
        save_heatmaps=False,
    )

    assert len(rows) == 4
    assert output_csv.exists()
    assert output_report.exists()

    csv_rows = _read_rows(output_csv)
    required = {
        "source_count",
        "phase_disorder",
        "field_noise_level",
        "photonic_regime",
        "photonic_confidence",
        "sce_regime",
        "sce_confidence",
        "sce_input_mutation",
        "sce_input_expansion",
        "sce_input_collapse",
        "sce_input_noise",
    }
    assert required.issubset(set(csv_rows[0].keys()))

    report_text = output_report.read_text(encoding="utf-8")
    assert "# Photonic Phase Map Report" in report_text
    assert "## Regime Counts" in report_text
    assert "## Heatmaps" in report_text


def test_phase_map_heatmaps_generated(monkeypatch) -> None:
    monkeypatch.setattr(phase_map_module, "analyze_field", _fake_analyze_field)
    monkeypatch.setattr(phase_map_module, "sce_is_available", lambda: True)

    workdir = _workspace_test_dir()
    heatmap_dir = workdir / "phase_map"
    phase_map_module.run_experiment(
        output_csv=workdir / "phase_map_heat.csv",
        output_report=workdir / "phase_map_heat.md",
        heatmap_dir=heatmap_dir,
        source_counts=(2, 4),
        phase_disorders=(0.0, 0.8),
        field_noise_levels=(0.0,),
        seed=222,
        grid_points=25,
        save_heatmaps=True,
    )

    pngs = sorted(heatmap_dir.glob("*.png"))
    assert len(pngs) == 4
    names = {path.name for path in pngs}
    assert "photonic_regime_noise_0p000.png" in names
    assert "sce_regime_noise_0p000.png" in names
    assert "photonic_confidence_noise_0p000.png" in names
    assert "sce_confidence_noise_0p000.png" in names


def test_phase_map_cli_main_runs(monkeypatch) -> None:
    monkeypatch.setattr(phase_map_module, "analyze_field", _fake_analyze_field)
    monkeypatch.setattr(phase_map_module, "sce_is_available", lambda: True)

    workdir = _workspace_test_dir()
    rc = phase_map_module.main(
        [
            "--source-counts",
            "2,3",
            "--phase-disorders",
            "0.0,0.7",
            "--field-noise-levels",
            "0.0,0.1",
            "--seed",
            "123",
            "--grid-points",
            "23",
            "--output",
            str(workdir / "cli.csv"),
            "--output-report",
            str(workdir / "cli.md"),
            "--heatmap-dir",
            str(workdir / "phase_map"),
            "--no-heatmaps",
        ]
    )
    assert rc == 0
    assert (workdir / "cli.csv").exists()
    assert (workdir / "cli.md").exists()
