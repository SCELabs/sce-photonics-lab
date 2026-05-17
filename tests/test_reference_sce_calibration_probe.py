import csv
from pathlib import Path
import uuid

from experiments.reference_sce_calibration_probe import REFERENCE_CASES, run_experiment


def _workspace_test_dir() -> Path:
    directory = Path("results") / "_test_outputs" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_reference_sce_calibration_probe_runs() -> None:
    output_csv = _workspace_test_dir() / "reference_probe.csv"
    rows = run_experiment(output_csv=output_csv, sce_mode="system")
    assert output_csv.exists()
    assert len(rows) == len(REFERENCE_CASES)


def test_reference_sce_calibration_probe_case_names_present() -> None:
    output_csv = _workspace_test_dir() / "reference_probe_cases.csv"
    run_experiment(output_csv=output_csv, sce_mode="system")
    rows = _read_rows(output_csv)
    actual = {row["case_name"] for row in rows}
    expected = {str(case["case_name"]) for case in REFERENCE_CASES}
    assert actual == expected


def test_reference_sce_calibration_probe_required_columns() -> None:
    output_csv = _workspace_test_dir() / "reference_probe_columns.csv"
    run_experiment(output_csv=output_csv, sce_mode="system")
    rows = _read_rows(output_csv)
    required = {
        "case_name",
        "faces",
        "geometry",
        "collapse",
        "expansion",
        "mutation",
        "noise",
        "sce_regime",
        "sce_behavior",
        "sce_confidence",
        "sce_metadata_json",
        "sce_raw_result_json",
    }
    assert required.issubset(rows[0].keys())
