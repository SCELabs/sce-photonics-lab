from __future__ import annotations

import json
from pathlib import Path
import uuid

import pytest

from experiments.circuit_topology_search import run_experiment
from sce_photonics.learning.generation_priors import (
    learn_generation_priors,
    load_generation_priors,
    save_generation_priors,
)


def _workspace_test_dir() -> Path:
    directory = Path("results") / "_test_outputs" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _fake_validated_rows(count: int = 40) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    motifs = ("hub_like", "mesh_like", "ring_like", "chain_like")
    mismatches = (
        "none",
        "high_coupling_high_phase_disorder",
        "boundary_vs_fragmented",
        "regime_mismatch_general",
    )
    for idx in range(count):
        rows.append(
            {
                "circuit_id": f"fake_{idx:03d}",
                "validation_score": 0.95 - idx * 0.01,
                "photonic_confidence": 0.90 - idx * 0.005,
                "combined_confidence": 0.88 - idx * 0.004,
                "average_coupling": 0.60 + 0.002 * (idx % 8),
                "average_loss": 0.13 + 0.004 * (idx % 6),
                "phase_variance": 0.09 + 0.01 * (idx % 5),
                "edge_density": 0.24 + 0.02 * (idx % 4),
                "motif_type": motifs[idx % len(motifs)],
                "graph_motif": motifs[(idx + 1) % len(motifs)],
                "mismatch_types": mismatches[idx % len(mismatches)],
            }
        )
    return rows


def test_learn_generation_priors_is_deterministic() -> None:
    rows = _fake_validated_rows()
    priors_a = learn_generation_priors(rows, top_n=25)
    priors_b = learn_generation_priors(rows, top_n=25)
    assert priors_a == priors_b


def test_generation_priors_save_load_roundtrip() -> None:
    workdir = _workspace_test_dir()
    path = workdir / "priors.json"
    priors = learn_generation_priors(_fake_validated_rows(), top_n=20)
    save_generation_priors(priors, path)
    loaded = load_generation_priors(path)
    assert loaded == priors


def test_learn_generation_priors_prefers_adjusted_score_when_present() -> None:
    rows = [
        {
            "circuit_id": "a",
            "validation_score": 0.95,
            "adjusted_validation_score": 0.55,
            "photonic_confidence": 0.8,
            "combined_confidence": 0.8,
            "average_coupling": 0.62,
            "average_loss": 0.16,
            "phase_variance": 0.12,
            "edge_density": 0.22,
            "motif_type": "dense_random",
            "graph_motif": "dense_random",
            "mismatch_types": "boundary_vs_fragmented",
        },
        {
            "circuit_id": "b",
            "validation_score": 0.70,
            "adjusted_validation_score": 0.90,
            "photonic_confidence": 0.8,
            "combined_confidence": 0.8,
            "average_coupling": 0.64,
            "average_loss": 0.17,
            "phase_variance": 0.13,
            "edge_density": 0.20,
            "motif_type": "chain_like",
            "graph_motif": "chain_like",
            "mismatch_types": "none",
        },
    ]
    priors = learn_generation_priors(rows, top_n=1)
    learned_from = dict(priors.get("learned_from", {}))
    assert learned_from.get("score_field") == "adjusted_validation_score"
    motif_preferences = dict(priors.get("motif_preferences", {}))
    assert float(dict(motif_preferences.get("chain_like", {})).get("score", 0.0)) >= float(
        dict(motif_preferences.get("dense_random", {})).get("score", 0.0)
    )


def test_run_experiment_learn_priors_writes_json_and_report_section() -> None:
    workdir = _workspace_test_dir()
    output_csv = workdir / "topology_learned_priors.csv"
    priors_output = workdir / "learned_generation_priors.json"

    rows = run_experiment(
        num_circuits=16,
        seed=4646,
        output_csv=output_csv,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="hub_like",
        rank_by="validated",
        learn_priors=True,
        priors_output=priors_output,
    )

    assert rows
    assert priors_output.exists()
    priors_payload = json.loads(priors_output.read_text(encoding="utf-8"))
    assert "targets" in priors_payload
    assert "motif_preferences" in priors_payload
    assert "mismatch_penalties" in priors_payload

    report_text = (workdir / "topology_learned_priors_report.md").read_text(encoding="utf-8")
    assert "## Learned Generation Priors" in report_text
    assert f"priors output path: `{priors_output.as_posix()}`" in report_text


def test_simulation_aligned_priors_input_changes_generation_deterministically() -> None:
    workdir = _workspace_test_dir()
    priors_path = workdir / "input_priors.json"
    save_generation_priors(learn_generation_priors(_fake_validated_rows(), top_n=25), priors_path)

    baseline_rows = run_experiment(
        num_circuits=14,
        seed=8182,
        output_csv=workdir / "baseline.csv",
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="hub_like",
        rank_by="validated",
    )
    rows_with_priors_a = run_experiment(
        num_circuits=14,
        seed=8182,
        output_csv=workdir / "with_priors_a.csv",
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="hub_like",
        rank_by="validated",
        priors_input=priors_path,
    )
    rows_with_priors_b = run_experiment(
        num_circuits=14,
        seed=8182,
        output_csv=workdir / "with_priors_b.csv",
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="hub_like",
        rank_by="validated",
        priors_input=priors_path,
    )

    assert rows_with_priors_a == rows_with_priors_b
    assert rows_with_priors_a != baseline_rows
    assert len(rows_with_priors_a) == 14
    assert all(int(row["component_count"]) >= 2 for row in rows_with_priors_a)
    assert all(int(row["connection_count"]) >= 1 for row in rows_with_priors_a)


def test_priors_input_missing_file_raises_clear_value_error() -> None:
    with pytest.raises(ValueError, match="Generation priors file not found"):
        run_experiment(
            num_circuits=8,
            seed=7171,
            output_csv=Path("results/_test_outputs/missing_priors_case.csv"),
            sce_mode="system",
            target_regime="boundary_like",
            generator_bias="simulation_aligned",
            rank_by="validated",
            priors_input=Path("results/_test_outputs/not_a_real_priors_file.json"),
        )


def test_compare_learned_priors_writes_comparison_json_and_report_section() -> None:
    workdir = _workspace_test_dir()
    output_csv = workdir / "topology_compare_priors.csv"
    priors_output = workdir / "learned_generation_priors.json"

    rows = run_experiment(
        num_circuits=20,
        seed=5656,
        output_csv=output_csv,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="hub_like",
        rank_by="validated",
        learn_priors=True,
        compare_learned_priors=True,
        priors_output=priors_output,
    )

    assert rows
    assert priors_output.exists()
    comparison_path = workdir / "topology_compare_priors_learned_priors_comparison.json"
    assert comparison_path.exists()
    report_text = (workdir / "topology_compare_priors_report.md").read_text(encoding="utf-8")
    assert "## Learned Priors Comparison" in report_text
    assert f"comparison JSON: `{comparison_path.as_posix()}`" in report_text


def test_compare_learned_priors_json_contains_required_keys() -> None:
    workdir = _workspace_test_dir()
    output_csv = workdir / "topology_compare_keys.csv"
    run_experiment(
        num_circuits=18,
        seed=6767,
        output_csv=output_csv,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="hub_like",
        rank_by="validated",
        learn_priors=True,
        compare_learned_priors=True,
        priors_output=workdir / "keys_priors.json",
    )

    comparison_path = workdir / "topology_compare_keys_learned_priors_comparison.json"
    payload = json.loads(comparison_path.read_text(encoding="utf-8"))
    required = {
        "baseline_best_validation_score",
        "learned_best_validation_score",
        "delta_best_validation_score",
        "baseline_avg_validation_score",
        "learned_avg_validation_score",
        "delta_avg_validation_score",
        "baseline_best_circuit_id",
        "learned_best_circuit_id",
        "baseline_simulation_regime_counts",
        "learned_simulation_regime_counts",
        "baseline_mismatch_counts",
        "learned_mismatch_counts",
        "baseline_motif_distribution",
        "learned_motif_distribution",
        "motif_distribution_shift",
    }
    assert required.issubset(set(payload.keys()))


def test_compare_learned_priors_metrics_are_deterministic_for_fixed_seed() -> None:
    workdir = _workspace_test_dir()
    output_csv_a = workdir / "compare_det_a.csv"
    output_csv_b = workdir / "compare_det_b.csv"

    run_experiment(
        num_circuits=16,
        seed=7878,
        output_csv=output_csv_a,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="hub_like",
        rank_by="validated",
        learn_priors=True,
        compare_learned_priors=True,
        priors_output=workdir / "compare_det_a_priors.json",
    )
    run_experiment(
        num_circuits=16,
        seed=7878,
        output_csv=output_csv_b,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="hub_like",
        rank_by="validated",
        learn_priors=True,
        compare_learned_priors=True,
        priors_output=workdir / "compare_det_b_priors.json",
    )

    comparison_a = json.loads((workdir / "compare_det_a_learned_priors_comparison.json").read_text(encoding="utf-8"))
    comparison_b = json.loads((workdir / "compare_det_b_learned_priors_comparison.json").read_text(encoding="utf-8"))
    assert comparison_a == comparison_b


def test_compare_json_includes_adjusted_metrics_for_adjusted_rank_mode() -> None:
    workdir = _workspace_test_dir()
    output_csv = workdir / "compare_adjusted_metrics.csv"
    run_experiment(
        num_circuits=40,
        seed=8989,
        output_csv=output_csv,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="all",
        rank_by="adjusted_validated",
        learn_priors=True,
        compare_learned_priors=True,
        priors_output=workdir / "compare_adjusted_metrics_priors.json",
    )

    comparison = json.loads((workdir / "compare_adjusted_metrics_learned_priors_comparison.json").read_text(encoding="utf-8"))
    required_adjusted = {
        "baseline_best_adjusted_validation_score",
        "learned_best_adjusted_validation_score",
        "delta_best_adjusted_validation_score",
        "baseline_avg_adjusted_validation_score",
        "learned_avg_adjusted_validation_score",
        "delta_avg_adjusted_validation_score",
        "baseline_simulation_target_match_count",
        "learned_simulation_target_match_count",
        "delta_simulation_target_match_count",
    }
    assert required_adjusted.issubset(set(comparison.keys()))


def test_compare_learned_priors_with_all_motifs_reports_distribution_shift() -> None:
    workdir = _workspace_test_dir()
    output_csv = workdir / "compare_all_motifs.csv"
    run_experiment(
        num_circuits=80,
        seed=8080,
        output_csv=output_csv,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="all",
        rank_by="validated",
        learn_priors=True,
        compare_learned_priors=True,
        priors_output=workdir / "compare_all_motifs_priors.json",
    )

    comparison_path = workdir / "compare_all_motifs_learned_priors_comparison.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    assert dict(comparison.get("motif_distribution_shift", {}))
    assert dict(comparison.get("baseline_motif_distribution", {}))
    assert dict(comparison.get("learned_motif_distribution", {}))

    report_text = (workdir / "compare_all_motifs_report.md").read_text(encoding="utf-8")
    assert "baseline motif distribution:" in report_text
    assert "learned motif distribution:" in report_text
    assert "motif shifts:" in report_text
    assert "top motif preferences from learned priors:" in report_text
