import csv
from pathlib import Path
import uuid

from experiments.contrast_regime_probe import run_experiment


def _workspace_test_dir() -> Path:
    directory = Path("results") / "_test_outputs" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_contrast_probe_runs_deterministically() -> None:
    output_one = _workspace_test_dir() / "probe_one.csv"
    output_two = _workspace_test_dir() / "probe_two.csv"

    rows_one = run_experiment(output_csv=output_one, use_sce=True, sce_mode="system", seed=2026, grid_points=61)
    rows_two = run_experiment(output_csv=output_two, use_sce=True, sce_mode="system", seed=2026, grid_points=61)

    assert rows_one == rows_two


def test_contrast_probe_includes_all_case_names() -> None:
    output_csv = _workspace_test_dir() / "probe_cases.csv"
    run_experiment(output_csv=output_csv, use_sce=True, sce_mode="system", seed=2026, grid_points=61)
    rows = _read_rows(output_csv)

    case_names = {row["case_name"] for row in rows}
    assert case_names == {"coherent_aligned", "boundary_partial", "fragmented_random"}


def test_predictor_inputs_differ_between_cases() -> None:
    output_csv = _workspace_test_dir() / "probe_predictor.csv"
    run_experiment(output_csv=output_csv, use_sce=True, sce_mode="system", seed=2026, grid_points=61)
    rows = _read_rows(output_csv)

    by_case = {row["case_name"]: row for row in rows}
    coherent = by_case["coherent_aligned"]
    boundary = by_case["boundary_partial"]
    fragmented = by_case["fragmented_random"]

    mutation_values = [float(coherent["sce_input_mutation"]), float(boundary["sce_input_mutation"]), float(fragmented["sce_input_mutation"])]
    expansion_values = [float(coherent["sce_input_expansion"]), float(boundary["sce_input_expansion"]), float(fragmented["sce_input_expansion"])]
    collapse_values = [float(coherent["sce_input_collapse"]), float(boundary["sce_input_collapse"]), float(fragmented["sce_input_collapse"])]
    noise_values = [float(coherent["sce_input_noise"]), float(boundary["sce_input_noise"]), float(fragmented["sce_input_noise"])]

    assert (max(mutation_values) - min(mutation_values)) > 0.01
    assert (max(expansion_values) - min(expansion_values)) > 0.01
    assert (max(collapse_values) - min(collapse_values)) > 0.01
    assert (max(noise_values) - min(noise_values)) > 0.01

    coherent_vs_fragmented = sum(
        abs(float(coherent[key]) - float(fragmented[key]))
        for key in ("sce_input_mutation", "sce_input_expansion", "sce_input_collapse", "sce_input_noise")
    )
    assert coherent_vs_fragmented > 0.03
