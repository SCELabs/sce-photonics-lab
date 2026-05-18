from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from experiments.circuit_topology_search import run_experiment as run_topology_search_experiment
from sce_photonics.adapters import gdsfactory_adapter


def _load_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _build_report(
    *,
    target_regime: str,
    best_row: dict[str, object],
    validation_summary: dict[str, object],
    motif_summary: dict[str, object],
    gds_available: bool,
    gds_export_enabled: bool,
    gds_output_path: Path,
    visualization_dir: Path,
    search_csv_path: Path,
) -> str:
    motif_counts = dict(motif_summary.get("motif_counts", {}))
    motif_averages = dict(motif_summary.get("averages", {}))
    lines = [
        "# End-to-End Discovery Report",
        "",
        f"- target regime: `{target_regime}`",
        f"- search CSV: `{search_csv_path.as_posix()}`",
        "",
        "## Best Topology Summary",
        f"- circuit_id: `{best_row.get('circuit_id', 'n/a')}`",
        f"- rank: `{best_row.get('rank', 'n/a')}`",
        f"- component_count: `{best_row.get('component_count', 'n/a')}`",
        f"- connection_count: `{best_row.get('connection_count', 'n/a')}`",
        f"- edge_density: `{float(best_row.get('edge_density', 0.0)):.4f}`",
        "",
        "## SCE Summary",
        f"- sce_regime/confidence: `{best_row.get('sce_regime', 'unknown')}` / `{float(best_row.get('sce_confidence', 0.0)):.4f}`",
        f"- sce_behavior: `{best_row.get('sce_behavior', 'unknown')}`",
        "",
        "## Photonic Summary",
        f"- photonic_regime/confidence: `{best_row.get('photonic_regime', 'unknown')}` / `{float(best_row.get('photonic_confidence', 0.0)):.4f}`",
        f"- photonic_policy_reason: {best_row.get('photonic_policy_reason', '')}",
        "",
        "## Validation Summary",
        f"- photonic_regime/confidence: `{validation_summary.get('photonic_regime', 'unknown')}` / `{float(validation_summary.get('photonic_confidence', 0.0)):.4f}`",
        f"- sce_regime/confidence: `{validation_summary.get('sce_regime', 'unknown')}` / `{float(validation_summary.get('sce_confidence', 0.0)):.4f}`",
        f"- simulation_regime: `{validation_summary.get('simulation_regime')}`",
        f"- confidence_gap: `{float(validation_summary.get('confidence_gap', 0.0)):.4f}`",
        f"- validation_score: `{float(validation_summary.get('validation_score', 0.0)):.4f}`",
        f"- notes: {validation_summary.get('notes', '')}",
        f"- simulation_phase_gradient_disorder: `{float(dict(validation_summary.get('simulation_metrics', {})).get('phase_gradient_disorder', 0.0)):.4f}`",
        f"- simulation_spectral_entropy: `{float(dict(validation_summary.get('simulation_metrics', {})).get('spectral_entropy', 0.0)):.4f}`",
        "",
        "## GDS Export",
        f"- gdsfactory available: `{gds_available}`",
        f"- export enabled: `{gds_export_enabled}`",
        f"- output path: `{gds_output_path.as_posix()}`",
        f"- status: `{'exported' if gds_output_path.exists() else ('skipped_unavailable' if not gds_export_enabled else 'not_written')}`",
        "",
        "## Visualization Outputs",
        f"- directory: `{visualization_dir.as_posix()}`",
        "",
        "## Motif Summary",
        f"- motif_counts: `{json.dumps(motif_counts, sort_keys=True)}`",
        f"- average component_count: `{float(motif_averages.get('component_count', 0.0)):.3f}`",
        f"- average connection_count: `{float(motif_averages.get('connection_count', 0.0)):.3f}`",
        f"- average edge_density: `{float(motif_averages.get('edge_density', 0.0)):.3f}`",
    ]
    mismatch = dict(validation_summary.get("mismatch_diagnosis", {}))
    mismatch_notes = list(mismatch.get("notes", []))
    if mismatch_notes:
        lines.extend(
            [
                "",
                "## Mismatch Diagnosis",
                f"- {' | '.join([str(note) for note in mismatch_notes])}",
            ]
        )
    return "\n".join(lines) + "\n"


def run_demo(
    *,
    num_circuits: int = 100,
    seed: int = 13131,
    target_regime: str = "boundary_like",
    generator_bias: str = "motif_guided",
    motif_type: str = "hub_like",
    sce_mode: str = "system",
    output_csv: Path = Path("results/end_to_end_discovery_search.csv"),
    output_report: Path = Path("results/end_to_end_discovery_report.md"),
    export_gds: bool | None = None,
    top_n_visualizations: int = 10,
    motif_top_n: int = 10,
) -> dict[str, object]:
    gds_available = bool(gdsfactory_adapter.is_available())
    gds_export_enabled = gds_available if export_gds is None else bool(export_gds)

    rows = run_topology_search_experiment(
        num_circuits=num_circuits,
        seed=seed,
        output_csv=output_csv,
        sce_mode=sce_mode,
        target_regime=target_regime,
        generator_bias=generator_bias,
        motif_type=motif_type,
        export_gds=gds_export_enabled,
        top_n_visualizations=top_n_visualizations,
        motif_top_n=motif_top_n,
    )
    if not rows:
        raise ValueError("No topology rows were generated.")

    best_row = dict(rows[0])
    motif_summary_path = output_csv.with_name(f"{output_csv.stem}_motif_summary.json")
    validation_summary_path = output_csv.with_name(f"{output_csv.stem}_validation.json")
    visualization_dir = output_csv.with_name(f"{output_csv.stem}_top")
    gds_output_path = output_csv.with_name(f"{output_csv.stem}_best.gds")

    motif_summary = _load_json(motif_summary_path)
    validation_summary = _load_json(validation_summary_path)

    report_text = _build_report(
        target_regime=target_regime,
        best_row=best_row,
        validation_summary=validation_summary,
        motif_summary=motif_summary,
        gds_available=gds_available,
        gds_export_enabled=gds_export_enabled,
        gds_output_path=gds_output_path,
        visualization_dir=visualization_dir,
        search_csv_path=output_csv,
    )
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(report_text, encoding="utf-8")

    return {
        "best_row": best_row,
        "validation_summary": validation_summary,
        "motif_summary": motif_summary,
        "visualization_dir": visualization_dir.as_posix(),
        "gds_output_path": gds_output_path.as_posix(),
        "report_path": output_report.as_posix(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="End-to-end SCE-guided photonic circuit discovery showcase.")
    parser.add_argument("--num-circuits", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13131)
    parser.add_argument("--target-regime", type=str, default="boundary_like")
    parser.add_argument("--generator-bias", type=str, default="motif_guided")
    parser.add_argument("--motif-type", type=str, default="hub_like")
    parser.add_argument("--sce-mode", type=str, choices=["structural", "system"], default="system")
    parser.add_argument("--output-csv", type=Path, default=Path("results/end_to_end_discovery_search.csv"))
    parser.add_argument("--output-report", type=Path, default=Path("results/end_to_end_discovery_report.md"))
    parser.add_argument("--export-gds", action="store_true", help="Force GDS export attempt regardless of auto-detection.")
    parser.add_argument("--no-export-gds", action="store_true", help="Disable GDS export.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    export_gds: bool | None = None
    if args.export_gds and args.no_export_gds:
        raise ValueError("Cannot use both --export-gds and --no-export-gds.")
    if args.export_gds:
        export_gds = True
    elif args.no_export_gds:
        export_gds = False

    result = run_demo(
        num_circuits=args.num_circuits,
        seed=args.seed,
        target_regime=args.target_regime,
        generator_bias=args.generator_bias,
        motif_type=args.motif_type,
        sce_mode=args.sce_mode,
        output_csv=args.output_csv,
        output_report=args.output_report,
        export_gds=export_gds,
    )
    print(f"End-to-end discovery report written to {result['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
