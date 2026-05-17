import csv
from pathlib import Path
import uuid

from experiments.extreme_regime_probe import run_experiment


def _workspace_test_dir() -> Path:
    directory = Path("results") / "_test_outputs" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_extreme_probe_deterministic_output() -> None:
    output_one = _workspace_test_dir() / "extreme_one.csv"
    output_two = _workspace_test_dir() / "extreme_two.csv"

    rows_one = run_experiment(output_csv=output_one, use_sce=True, sce_mode="system", seed=2027, grid_points=71)
    rows_two = run_experiment(output_csv=output_two, use_sce=True, sce_mode="system", seed=2027, grid_points=71)

    assert rows_one == rows_two


def test_extreme_probe_contains_all_case_names() -> None:
    output_csv = _workspace_test_dir() / "extreme_cases.csv"
    run_experiment(output_csv=output_csv, use_sce=True, sce_mode="system", seed=2027, grid_points=71)
    rows = _read_rows(output_csv)

    case_names = {row["case_name"] for row in rows}
    assert case_names == {"unity_reference", "boundary_reference", "fragmentation_reference"}


def test_extreme_probe_predictor_inputs_separate() -> None:
    output_csv = _workspace_test_dir() / "extreme_predictor.csv"
    run_experiment(
        output_csv=output_csv,
        use_sce=True,
        sce_mode="system",
        adapter_profile="reference",
        seed=2027,
        grid_points=71,
    )
    rows = _read_rows(output_csv)
    by_case = {row["case_name"]: row for row in rows}

    unity = by_case["unity_reference"]
    fragmented = by_case["fragmentation_reference"]

    assert unity["sce_adapter_profile"] == "reference"
    assert float(unity["sce_input_mutation"]) < float(fragmented["sce_input_mutation"])
    assert float(unity["sce_input_noise"]) < float(fragmented["sce_input_noise"])
    assert float(unity["sce_input_collapse"]) > float(fragmented["sce_input_collapse"])


def test_extreme_probe_photonic_regime_targets_with_reference_profile() -> None:
    output_csv = _workspace_test_dir() / "extreme_policy.csv"
    run_experiment(
        output_csv=output_csv,
        use_sce=True,
        sce_mode="system",
        adapter_profile="reference",
        seed=2027,
        grid_points=71,
    )
    rows = _read_rows(output_csv)
    by_case = {row["case_name"]: row for row in rows}

    assert by_case["unity_reference"]["photonic_regime"] == "unity_like"
    assert by_case["boundary_reference"]["photonic_regime"] == "boundary_like"
    assert by_case["fragmentation_reference"]["photonic_regime"] == "fragmentation_like"
