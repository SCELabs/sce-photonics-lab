from __future__ import annotations

import csv
from pathlib import Path
import uuid

from experiments.closed_loop_controller_demo import run_experiment


def _workspace_test_dir() -> Path:
    directory = Path("results") / "_test_outputs" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_closed_loop_controller_is_deterministic() -> None:
    output_one = _workspace_test_dir() / "trajectory_one.csv"
    output_two = _workspace_test_dir() / "trajectory_two.csv"
    report_one = _workspace_test_dir() / "report_one.md"
    report_two = _workspace_test_dir() / "report_two.md"

    rows_one = run_experiment(
        output_csv=output_one,
        output_report=report_one,
        num_restarts=3,
        iterations=8,
        seed=7001,
        grid_points=31,
        adaptive_step_size=True,
        save_plot=False,
    )
    rows_two = run_experiment(
        output_csv=output_two,
        output_report=report_two,
        num_restarts=3,
        iterations=8,
        seed=7001,
        grid_points=31,
        adaptive_step_size=True,
        save_plot=False,
    )

    assert rows_one == rows_two
    assert len(rows_one) == 3 * 9


def test_closed_loop_controller_runs_multiple_restarts_and_columns() -> None:
    workdir = _workspace_test_dir()
    output_csv = workdir / "controller.csv"
    output_report = workdir / "controller.md"
    output_plot = workdir / "controller.png"

    rows = run_experiment(
        output_csv=output_csv,
        output_report=output_report,
        output_plot=output_plot,
        num_restarts=4,
        iterations=6,
        seed=8123,
        grid_points=29,
        adaptive_step_size=True,
        save_plot=True,
    )

    assert len(rows) == 4 * 7
    assert output_csv.exists()
    assert output_report.exists()
    assert output_plot.exists()

    csv_rows = _read_rows(output_csv)
    required = {
        "restart_id",
        "iteration",
        "source_count",
        "phase_disorder",
        "field_noise_level",
        "photonic_regime",
        "photonic_confidence",
        "sce_regime",
        "sce_confidence",
        "combined_confidence",
        "accepted_move",
        "step_size",
    }
    assert required.issubset(set(csv_rows[0].keys()))

    restart_ids = {int(row["restart_id"]) for row in csv_rows}
    assert restart_ids == {0, 1, 2, 3}


def test_report_contains_overall_best_section() -> None:
    workdir = _workspace_test_dir()
    output_report = workdir / "controller_report.md"

    run_experiment(
        output_csv=workdir / "controller.csv",
        output_report=output_report,
        num_restarts=2,
        iterations=5,
        seed=123,
        grid_points=27,
        adaptive_step_size=False,
        save_plot=False,
    )

    report_text = output_report.read_text(encoding="utf-8")
    assert "# Closed-Loop Controller Report" in report_text
    assert "## Overall Best Configuration" in report_text
    assert "## Best Per Restart" in report_text
