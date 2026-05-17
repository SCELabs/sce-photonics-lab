from __future__ import annotations

from pathlib import Path
import uuid

from experiments.end_to_end_discovery_demo import run_demo


def _workspace_test_dir() -> Path:
    directory = Path("results") / "_test_outputs" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def test_end_to_end_discovery_demo_runs() -> None:
    workdir = _workspace_test_dir()
    output_csv = workdir / "end_to_end_search.csv"
    output_report = workdir / "end_to_end_report.md"

    result = run_demo(
        num_circuits=20,
        seed=2222,
        output_csv=output_csv,
        output_report=output_report,
        export_gds=False,
        top_n_visualizations=5,
        motif_top_n=5,
    )

    assert output_csv.exists()
    assert output_report.exists()
    assert "best_row" in result
    assert "validation_summary" in result


def test_end_to_end_report_includes_key_sections() -> None:
    workdir = _workspace_test_dir()
    output_csv = workdir / "end_to_end_search_sections.csv"
    output_report = workdir / "end_to_end_report_sections.md"

    run_demo(
        num_circuits=20,
        seed=3333,
        output_csv=output_csv,
        output_report=output_report,
        export_gds=False,
        top_n_visualizations=4,
        motif_top_n=4,
    )
    report_text = output_report.read_text(encoding="utf-8")

    for section in (
        "## Best Topology Summary",
        "## SCE Summary",
        "## Photonic Summary",
        "## Validation Summary",
        "## GDS Export",
        "## Visualization Outputs",
        "## Motif Summary",
    ):
        assert section in report_text
