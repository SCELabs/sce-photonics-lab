import csv
from pathlib import Path
import uuid

import experiments.two_source_phase_sweep as phase_module
from experiments.random_source_ensemble import main as random_main
from experiments.random_source_ensemble import run_random_ensemble
from experiments.two_source_phase_sweep import main as phase_main
from experiments.two_source_phase_sweep import run_experiment as run_phase_experiment


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _workspace_test_dir() -> Path:
    directory = Path("results") / "_test_outputs" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def test_phase_sweep_produces_expected_row_count() -> None:
    output_csv = _workspace_test_dir() / "phase.csv"
    rows = run_phase_experiment(output_csv=output_csv, num_steps=9, grid_points=41, save_plots=False)

    assert len(rows) == 9
    csv_rows = _read_csv_rows(output_csv)
    assert len(csv_rows) == 9
    assert "fringe_visibility" in csv_rows[0]
    assert "intensity_contrast" in csv_rows[0]
    assert "peak_concentration" in csv_rows[0]
    assert "spectral_concentration" in csv_rows[0]
    assert "spatial_autocorrelation" in csv_rows[0]


def test_random_ensemble_is_deterministic_for_fixed_seed() -> None:
    run_a = run_random_ensemble(
        seed=123,
        source_counts=(2, 3),
        phase_disorders=(0.0, 0.8),
        trials_per_setting=2,
        grid_points=31,
    )
    run_b = run_random_ensemble(
        seed=123,
        source_counts=(2, 3),
        phase_disorders=(0.0, 0.8),
        trials_per_setting=2,
        grid_points=31,
    )
    assert run_a == run_b


def test_experiment_scripts_run_without_plotting() -> None:
    workdir = _workspace_test_dir()
    phase_output = workdir / "phase_script.csv"
    random_output = workdir / "random_script.csv"

    phase_rc = phase_main(
        [
            "--num-steps",
            "5",
            "--grid-points",
            "31",
            "--output-csv",
            str(phase_output),
        ]
    )
    random_rc = random_main(
        [
            "--seed",
            "44",
            "--source-counts",
            "2",
            "--phase-disorders",
            "0.0,1.0",
            "--trials-per-setting",
            "1",
            "--grid-points",
            "31",
            "--output-csv",
            str(random_output),
        ]
    )

    assert phase_rc == 0
    assert random_rc == 0
    assert phase_output.exists()
    assert random_output.exists()


def test_phase_sweep_can_use_mocked_sce_adapter(monkeypatch) -> None:
    output_csv = _workspace_test_dir() / "phase_sce.csv"

    def _fake_analyze_field(field, metrics, mode=None, debug=False):
        assert "fringe_visibility" in metrics
        assert "spectral_concentration" in metrics
        return {
            "regime": "unity",
            "metrics": {"confidence": 0.9, "behavior": "stable"},
            "risks": {"collapse_risk": 0.1, "fragmentation_risk": 0.1},
            "predictor_input_dict": {
                "faces": 12,
                "geometry": "symmetric",
                "mutation": 0.2,
                "expansion": 0.3,
                "collapse": 0.7,
                "noise": 0.1,
            },
            "selected_mode": "system",
            "region_evaluation": {"matched": True, "region_name": "test-region"},
            "raw_result": {"mocked": True},
        }

    monkeypatch.setattr(phase_module, "analyze_field", _fake_analyze_field)
    monkeypatch.setattr(phase_module, "sce_is_available", lambda: True)

    rows = run_phase_experiment(
        output_csv=output_csv,
        num_steps=4,
        grid_points=31,
        save_plots=False,
        use_sce=True,
        sce_mode="system",
    )

    assert len(rows) == 4
    assert rows[0]["sce_regime"] == "unity"
    assert rows[0]["sce_confidence"] == 0.9
    assert rows[0]["sce_available"] == "True"
    assert rows[0]["sce_input_faces"] == 12
    assert rows[0]["sce_input_geometry"] == "symmetric"
    assert rows[0]["sce_mode"] == "system"
    assert rows[0]["sce_behavior"] == "stable"
    assert rows[0]["sce_region_matched"] == "True"
    assert rows[0]["sce_region_name"] == "test-region"
