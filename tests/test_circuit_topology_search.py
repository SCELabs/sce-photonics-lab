from __future__ import annotations

import csv
import json
from pathlib import Path
import uuid

from experiments.circuit_topology_search import run_experiment, run_search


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
    assert "## Top 10 Overall" in report_text
    assert "## Visualization Files" in report_text
    assert "## Topology Motif Analysis" in report_text
    assert ("## Best Matching Topology" in report_text) or ("No rows matched target regime" in report_text)

    motif_summary = json.loads(motif_summary_path.read_text(encoding="utf-8"))
    assert "motif_counts" in motif_summary
    assert isinstance(motif_summary["motif_counts"], dict)
    assert sum(int(value) for value in motif_summary["motif_counts"].values()) >= 1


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
