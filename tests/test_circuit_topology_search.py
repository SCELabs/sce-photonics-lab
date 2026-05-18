from __future__ import annotations

import csv
import json
from pathlib import Path
import uuid

import numpy as np

import experiments.circuit_topology_search as topology_module
from experiments.circuit_topology_search import (
    VALID_MOTIF_TYPES,
    compute_regime_escape_scoring,
    generate_random_circuit,
    run_experiment,
    run_search,
)
from sce_photonics.adapters import gdsfactory_adapter


def _workspace_test_dir() -> Path:
    directory = Path("results") / "_test_outputs" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_circuit_topology_search_is_deterministic() -> None:
    rows_a = run_search(num_circuits=24, seed=123, sce_mode="system", target_regime="boundary_like", generator_bias="boundary")
    rows_b = run_search(num_circuits=24, seed=123, sce_mode="system", target_regime="boundary_like", generator_bias="boundary")
    rows_c = run_search(num_circuits=24, seed=124, sce_mode="system", target_regime="boundary_like", generator_bias="boundary")

    assert rows_a == rows_b
    assert rows_a != rows_c


def test_circuit_topology_search_writes_csv_and_report() -> None:
    workdir = _workspace_test_dir()
    output_csv = workdir / "topology_search.csv"
    rows = run_experiment(
        num_circuits=20,
        seed=777,
        output_csv=output_csv,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="boundary",
    )

    assert len(rows) == 20
    assert output_csv.exists()
    report_path = workdir / "topology_search_report.md"
    assert report_path.exists()
    motif_summary_path = workdir / "topology_search_motif_summary.json"
    assert motif_summary_path.exists()
    validation_summary_path = workdir / "topology_search_validation.json"
    assert validation_summary_path.exists()
    visualization_dir = workdir / "topology_search_top"
    assert visualization_dir.exists()
    pngs = sorted(visualization_dir.glob("*.png"))
    assert len(pngs) == 10

    csv_rows = _read_rows(output_csv)
    required = {
        "rank",
        "circuit_id",
        "component_count",
        "connection_count",
        "edge_density",
        "photonic_regime",
        "photonic_confidence",
        "sce_regime",
        "sce_confidence",
        "combined_confidence",
        "target_regime",
        "generator_bias",
        "target_match",
        "is_top_10",
    }
    assert required.issubset(set(csv_rows[0].keys()))
    assert csv_rows[0]["rank"] == "1"
    assert csv_rows[0]["target_regime"] == "boundary_like"
    assert csv_rows[0]["generator_bias"] == "boundary"

    report_text = report_path.read_text(encoding="utf-8")
    assert "# Circuit Topology Search Report" in report_text
    assert "## Target Summary" in report_text
    assert "Ranking mode: `photonic`" in report_text
    assert "## Top 10 Overall" in report_text
    assert "## Validation Score Stats" in report_text
    assert "## Visualization Files" in report_text
    assert "## Topology Motif Analysis" in report_text
    assert "## Validation Summary" in report_text
    assert ("## Best Matching Topology" in report_text) or ("No rows matched target regime" in report_text)

    motif_summary = json.loads(motif_summary_path.read_text(encoding="utf-8"))
    assert "motif_counts" in motif_summary
    assert isinstance(motif_summary["motif_counts"], dict)
    assert sum(int(value) for value in motif_summary["motif_counts"].values()) >= 1

    validation_summary = json.loads(validation_summary_path.read_text(encoding="utf-8"))
    assert "validation_score" in validation_summary
    assert "simulation_regime" in validation_summary
    assert "simulation_metrics" in validation_summary
    assert "field_metrics" in validation_summary
    assert 0.0 <= float(validation_summary["validation_score"]) <= 1.0


def test_coherent_bias_produces_non_fragmentation_candidates() -> None:
    rows = run_search(
        num_circuits=24,
        seed=3131,
        sce_mode="system",
        target_regime="any",
        generator_bias="coherent",
    )
    assert len(rows) == 24
    assert any(str(row["photonic_regime"]) != "fragmentation_like" for row in rows)


def test_motif_guided_generation_accepts_all_motif_types() -> None:
    for motif_type in sorted(VALID_MOTIF_TYPES):
        rng = np.random.default_rng(2025)
        circuit = generate_random_circuit(
            rng=rng,
            circuit_id=f"motif_{motif_type}",
            generator_bias="motif_guided",
            target_regime="boundary_like",
            motif_type=motif_type,
        )
        assert len(circuit.components()) >= 2
        assert len(circuit.connections()) >= 1
        graph = circuit.to_networkx()
        assert graph.number_of_nodes() == len(circuit.components())


def test_simulation_aligned_generation_produces_valid_circuits() -> None:
    rng = np.random.default_rng(7777)
    circuit = generate_random_circuit(
        rng=rng,
        circuit_id="sim_aligned_case",
        generator_bias="simulation_aligned",
        target_regime="boundary_like",
        motif_type="hub_like",
    )
    assert len(circuit.components()) >= 2
    assert len(circuit.connections()) >= 1
    graph = circuit.to_networkx()
    assert graph.number_of_nodes() == len(circuit.components())


def test_motif_guided_search_is_deterministic_for_fixed_seed() -> None:
    rows_a = run_search(
        num_circuits=20,
        seed=5151,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="motif_guided",
        motif_type="hub_like",
    )
    rows_b = run_search(
        num_circuits=20,
        seed=5151,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="motif_guided",
        motif_type="hub_like",
    )
    assert rows_a == rows_b


def test_simulation_aligned_search_is_deterministic_for_fixed_seed() -> None:
    rows_a = run_search(
        num_circuits=18,
        seed=8181,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="hub_like",
        rank_by="validated",
    )
    rows_b = run_search(
        num_circuits=18,
        seed=8181,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="hub_like",
        rank_by="validated",
    )
    assert rows_a == rows_b


def test_all_motif_search_includes_multiple_motif_types() -> None:
    rows = run_search(
        num_circuits=48,
        seed=9393,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="all",
        rank_by="validated",
    )
    motif_types = {str(row.get("motif_type", "")) for row in rows}
    assert motif_types.issubset(VALID_MOTIF_TYPES)
    assert len(motif_types) >= 2


def test_all_motif_search_is_deterministic_for_fixed_seed() -> None:
    rows_a = run_search(
        num_circuits=30,
        seed=9494,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="all",
        rank_by="validated",
    )
    rows_b = run_search(
        num_circuits=30,
        seed=9494,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="all",
        rank_by="validated",
    )
    assert rows_a == rows_b


def test_adjusted_score_equals_raw_when_target_regime_any() -> None:
    rows = run_search(
        num_circuits=20,
        seed=5153,
        sce_mode="system",
        target_regime="any",
        generator_bias="simulation_aligned",
        motif_type="all",
        rank_by="adjusted_validated",
    )
    assert rows
    for row in rows:
        assert float(row["adjusted_validation_score"]) == float(row["validation_score"])


def test_boundary_like_target_penalizes_fragmentation_more_than_unity() -> None:
    fragmentation = compute_regime_escape_scoring(
        target_regime="boundary_like",
        simulation_regime="fragmentation_like",
        validation_score=0.70,
    )
    unity = compute_regime_escape_scoring(
        target_regime="boundary_like",
        simulation_regime="unity_like",
        validation_score=0.70,
    )
    assert float(fragmentation["regime_failure_penalty"]) > float(unity["regime_failure_penalty"])
    assert float(fragmentation["adjusted_validation_score"]) < float(unity["adjusted_validation_score"])


def test_adjusted_validated_ranking_is_deterministic_for_fixed_seed() -> None:
    rows_a = run_search(
        num_circuits=20,
        seed=5253,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="all",
        rank_by="adjusted_validated",
    )
    rows_b = run_search(
        num_circuits=20,
        seed=5253,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="all",
        rank_by="adjusted_validated",
    )
    assert rows_a == rows_b


def test_adjusted_validated_output_contains_regime_escape_columns() -> None:
    rows = run_search(
        num_circuits=16,
        seed=5353,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="all",
        rank_by="adjusted_validated",
    )
    assert rows
    first = rows[0]
    expected = {
        "simulation_target_match",
        "simulation_target_distance",
        "regime_escape_bonus",
        "regime_failure_penalty",
        "adjusted_validation_score",
    }
    assert expected.issubset(set(first.keys()))

    workdir = _workspace_test_dir()
    output_csv = workdir / "adjusted_columns.csv"
    run_experiment(
        num_circuits=12,
        seed=5454,
        output_csv=output_csv,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="all",
        rank_by="adjusted_validated",
    )
    csv_rows = _read_rows(output_csv)
    assert expected.issubset(set(csv_rows[0].keys()))


def test_validated_ranking_mode_is_deterministic_for_fixed_seed() -> None:
    rows_a = run_search(
        num_circuits=16,
        seed=5152,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="motif_guided",
        motif_type="hub_like",
        rank_by="validated",
    )
    rows_b = run_search(
        num_circuits=16,
        seed=5152,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="motif_guided",
        motif_type="hub_like",
        rank_by="validated",
    )
    assert rows_a == rows_b


def test_validated_ranking_adds_validation_columns() -> None:
    rows = run_search(
        num_circuits=12,
        seed=5252,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="motif_guided",
        motif_type="hub_like",
        rank_by="validated",
    )
    assert rows
    first = rows[0]
    for key in ("validation_score", "simulation_regime", "simulation_confidence"):
        assert key in first
    assert 0.0 <= float(first["validation_score"]) <= 1.0
    assert float(rows[0]["validation_score"]) >= float(rows[-1]["validation_score"])


def test_validated_mode_writes_diagnostics_json_and_report_section() -> None:
    workdir = _workspace_test_dir()
    output_csv = workdir / "topology_validated_mode.csv"
    run_experiment(
        num_circuits=18,
        seed=6161,
        output_csv=output_csv,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="motif_guided",
        motif_type="hub_like",
        rank_by="validated",
    )

    diagnostics_path = workdir / "topology_validated_mode_validated_diagnostics.json"
    assert diagnostics_path.exists()
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    assert "top_10_by_validation_score" in diagnostics
    assert "count_by_simulation_regime" in diagnostics
    assert "count_by_mismatch_type" in diagnostics
    assert "average_validation_score_by_motif_type" in diagnostics
    top_entries = list(diagnostics.get("top_10_by_validation_score", []))
    assert top_entries
    required_top_keys = {
        "circuit_id",
        "photonic_regime",
        "photonic_confidence",
        "sce_regime",
        "sce_confidence",
        "simulation_regime",
        "simulation_confidence",
        "validation_score",
        "mismatch_diagnosis_summary",
        "component_count",
        "connection_count",
        "edge_density",
    }
    assert required_top_keys.issubset(set(top_entries[0].keys()))

    report_text = (workdir / "topology_validated_mode_report.md").read_text(encoding="utf-8")
    assert "## Validated Ranking Diagnostics" in report_text
    assert "### Top 10 by Validation Score" in report_text
    assert "### Aggregate Mismatch Stats" in report_text


def test_gds_export_path_logic_and_report_when_gdsfactory_missing(monkeypatch) -> None:
    monkeypatch.setattr(gdsfactory_adapter, "_load_gdsfactory", lambda: None)

    workdir = _workspace_test_dir()
    output_csv = workdir / "topology_export.csv"
    rows = run_experiment(
        num_circuits=12,
        seed=909,
        output_csv=output_csv,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="motif_guided",
        motif_type="hub_like",
        export_gds=True,
    )

    assert len(rows) == 12
    report_path = workdir / "topology_export_report.md"
    assert report_path.exists()

    report_text = report_path.read_text(encoding="utf-8")
    assert "## GDS Export" in report_text
    assert "export attempted: `True`" in report_text
    assert "gdsfactory available: `False`" in report_text
    assert f"output path: `{(workdir / 'topology_export_best.gds').as_posix()}`" in report_text
    assert "export status: `skipped_missing_gdsfactory`" in report_text


def test_validation_mismatch_notes_appear_when_simulation_disagrees(monkeypatch) -> None:
    def _forced_simulation(_graph, translation_profile="coherence_preserving"):
        _ = translation_profile
        return {
            "simulation_regime": "fragmentation_like",
            "simulation_confidence": 0.88,
            "source_count": 4,
            "generated_sources": [],
            "field_metrics": {
                "phase_gradient_disorder": 0.92,
                "spectral_entropy": 0.81,
                "integration_score": 0.18,
            },
            "simulation_metrics": {
                "phase_gradient_disorder": 0.92,
                "spectral_entropy": 0.81,
                "integration_score": 0.18,
            },
            "graph_to_field_mapping_notes": ["forced test mapping"],
        }

    monkeypatch.setattr(topology_module, "simulate_and_classify_from_circuit", _forced_simulation)

    workdir = _workspace_test_dir()
    output_csv = workdir / "topology_mismatch.csv"
    run_experiment(
        num_circuits=14,
        seed=1919,
        output_csv=output_csv,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="motif_guided",
        motif_type="hub_like",
    )

    validation_summary_path = workdir / "topology_mismatch_validation.json"
    validation_summary = json.loads(validation_summary_path.read_text(encoding="utf-8"))
    mismatch = dict(validation_summary.get("mismatch_diagnosis", {}))
    notes = [str(item).lower() for item in mismatch.get("notes", [])]
    assert notes
    assert any("mismatch" in note or "disagree" in note or "diverge" in note for note in notes)


def test_simulation_aligned_search_runs_and_reports_constraints() -> None:
    workdir = _workspace_test_dir()
    output_csv = workdir / "topology_sim_aligned.csv"
    rows = run_experiment(
        num_circuits=16,
        seed=9191,
        output_csv=output_csv,
        sce_mode="system",
        target_regime="boundary_like",
        generator_bias="simulation_aligned",
        motif_type="hub_like",
        rank_by="validated",
    )
    assert rows
    report_text = (workdir / "topology_sim_aligned_report.md").read_text(encoding="utf-8")
    assert "## Simulation-Aligned Constraints" in report_text
    assert "## Baseline Comparison" in report_text
