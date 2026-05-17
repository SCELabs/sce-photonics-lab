from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from sce_photonics.adapters.sce_adapter import analyze_field, is_available as sce_is_available
from sce_photonics.field.metrics import compute_field_metrics
from sce_photonics.field.simulator import FieldSimulator2D
from sce_photonics.field.sources import WaveSource
from sce_photonics.field.visualization import plot_field_summary

from experiments.result_utils import write_csv_rows


def run_phase_sweep(
    num_steps: int = 41,
    grid_points: int = 121,
    use_sce: bool = False,
    sce_mode: str = "structural",
    debug_sce: bool = False,
) -> tuple[list[dict[str, float | str]], list[dict[str, object]]]:
    simulator = FieldSimulator2D(
        x_bounds=(-2.0, 2.0),
        y_bounds=(-2.0, 2.0),
        x_points=grid_points,
        y_points=grid_points,
    )
    phase_offsets = np.linspace(0.0, 2.0 * np.pi, num_steps, endpoint=True)

    rows: list[dict[str, float | str]] = []
    debug_rows: list[dict[str, object]] = []
    source_left = WaveSource(x=-0.4, y=0.0, amplitude=1.0, phase=0.0, wavelength=0.8)
    for idx, phase_offset in enumerate(phase_offsets):
        source_right = WaveSource(x=0.4, y=0.0, amplitude=1.0, phase=float(phase_offset), wavelength=0.8)
        result = simulator.run([source_left, source_right])
        metrics = compute_field_metrics(result.intensity, result.phase)
        rows.append(
            {
                "step": idx,
                "phase_offset_rad": float(phase_offset),
                "normalized_intensity_entropy": metrics.normalized_intensity_entropy,
                "phase_coherence": metrics.phase_coherence,
                "fringe_visibility": metrics.fringe_visibility,
                "intensity_contrast": metrics.intensity_contrast,
                "peak_concentration": metrics.peak_concentration,
                "spectral_concentration": metrics.spectral_concentration,
                "spatial_autocorrelation": metrics.spatial_autocorrelation,
                "integration_score": metrics.integration_score,
                "regime": metrics.regime,
                "collapse_risk": metrics.collapse_risk,
                "fragmentation_risk": metrics.fragmentation_risk,
                "photonic_regime": "fragmentation_like" if metrics.regime == "fragmentation" else ("unity_like" if metrics.regime == "unity" else "boundary_like"),
                "photonic_confidence": 0.8 if metrics.regime in {"fragmentation", "unity"} else 0.7,
                "photonic_policy_reason": "Local photonics fallback interpretation (SCE not applied).",
            }
        )
        if use_sce:
            sce_analysis = analyze_field(
                result.field,
                {
                    "source_count": 2,
                    "normalized_intensity_entropy": metrics.normalized_intensity_entropy,
                    "phase_coherence": metrics.phase_coherence,
                    "fringe_visibility": metrics.fringe_visibility,
                    "intensity_contrast": metrics.intensity_contrast,
                    "peak_concentration": metrics.peak_concentration,
                    "spectral_concentration": metrics.spectral_concentration,
                    "spatial_autocorrelation": metrics.spatial_autocorrelation,
                    "integration_score": metrics.integration_score,
                    "collapse_risk": metrics.collapse_risk,
                    "fragmentation_risk": metrics.fragmentation_risk,
                    "sce_mode": sce_mode,
                },
                mode=sce_mode,
                debug=debug_sce,
            )
            rows[-1]["sce_regime"] = str(sce_analysis["regime"])
            rows[-1]["sce_confidence"] = float(sce_analysis["metrics"].get("confidence", 0.0))
            rows[-1]["sce_behavior"] = str(sce_analysis["metrics"].get("behavior", "unknown"))
            rows[-1]["sce_available"] = str(sce_is_available())
            predictor_input_dict = dict(sce_analysis.get("predictor_input_dict", {}))
            rows[-1]["sce_input_faces"] = int(predictor_input_dict.get("faces", 0))
            rows[-1]["sce_input_geometry"] = str(predictor_input_dict.get("geometry", "unknown"))
            rows[-1]["sce_input_mutation"] = float(predictor_input_dict.get("mutation", 0.0))
            rows[-1]["sce_input_expansion"] = float(predictor_input_dict.get("expansion", 0.0))
            rows[-1]["sce_input_collapse"] = float(predictor_input_dict.get("collapse", 0.0))
            rows[-1]["sce_input_noise"] = float(predictor_input_dict.get("noise", 0.0))
            rows[-1]["sce_mode"] = str(sce_analysis.get("selected_mode", sce_mode))
            region_evaluation = sce_analysis.get("region_evaluation") or {}
            rows[-1]["sce_region_matched"] = str(bool(region_evaluation.get("matched", False)))
            rows[-1]["sce_region_name"] = str(region_evaluation.get("region_name", ""))
            rows[-1]["photonic_regime"] = str(sce_analysis.get("photonic_regime", "boundary_like"))
            rows[-1]["photonic_confidence"] = float(sce_analysis.get("photonic_confidence", 0.0))
            rows[-1]["photonic_policy_reason"] = str(sce_analysis.get("photonic_policy_reason", ""))
            if debug_sce:
                debug_rows.append(
                    {
                        "step": idx,
                        "phase_offset_rad": float(phase_offset),
                        "photonic_metrics": {
                            "normalized_intensity_entropy": metrics.normalized_intensity_entropy,
                            "phase_coherence": metrics.phase_coherence,
                            "fringe_visibility": metrics.fringe_visibility,
                            "intensity_contrast": metrics.intensity_contrast,
                            "peak_concentration": metrics.peak_concentration,
                            "spectral_concentration": metrics.spectral_concentration,
                            "spatial_autocorrelation": metrics.spatial_autocorrelation,
                            "integration_score": metrics.integration_score,
                            "collapse_risk": metrics.collapse_risk,
                            "fragmentation_risk": metrics.fragmentation_risk,
                        },
                        "predictor_input_dict": predictor_input_dict,
                        "sce_result": {
                            "regime": sce_analysis.get("regime"),
                            "confidence": sce_analysis.get("metrics", {}).get("confidence"),
                            "behavior": sce_analysis.get("metrics", {}).get("behavior"),
                            "selected_mode": sce_analysis.get("selected_mode", sce_mode),
                        },
                        "raw_result": sce_analysis.get("raw_result"),
                        "metadata": sce_analysis.get("metadata"),
                        "structural_prediction": sce_analysis.get("structural_prediction"),
                        "region_evaluation": sce_analysis.get("region_evaluation"),
                        "final_prediction": sce_analysis.get("final_prediction"),
                    }
                )
    return rows, debug_rows


def save_phase_sweep_plots(rows: list[dict[str, float | str]], output_dir: Path, grid_points: int = 121) -> None:
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)

    phase_offsets = np.array([float(row["phase_offset_rad"]) for row in rows], dtype=float)
    integration_scores = np.array([float(row["integration_score"]) for row in rows], dtype=float)
    coherence_scores = np.array([float(row["phase_coherence"]) for row in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(phase_offsets, integration_scores, label="Integration score")
    ax.plot(phase_offsets, coherence_scores, label="Phase coherence")
    ax.set_xlabel("Relative phase offset (rad)")
    ax.set_ylabel("Score")
    ax.set_title("Two-Source Phase Sweep")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(output_dir / "metrics_vs_phase.png", dpi=150)
    plt.close(fig)

    simulator = FieldSimulator2D(
        x_bounds=(-2.0, 2.0),
        y_bounds=(-2.0, 2.0),
        x_points=grid_points,
        y_points=grid_points,
    )
    result = simulator.run(
        [
            WaveSource(x=-0.4, y=0.0, amplitude=1.0, phase=0.0, wavelength=0.8),
            WaveSource(x=0.4, y=0.0, amplitude=1.0, phase=np.pi / 2.0, wavelength=0.8),
        ]
    )
    fig, _ = plot_field_summary(result)
    fig.savefig(output_dir / "field_summary_phase_pi_over_2.png", dpi=150)
    plt.close(fig)


def run_experiment(
    output_csv: Path = Path("results/two_source_phase_sweep.csv"),
    num_steps: int = 41,
    grid_points: int = 121,
    save_plots: bool = False,
    plot_dir: Path = Path("results/phase_sweep"),
    use_sce: bool = False,
    sce_mode: str = "structural",
    debug_sce: bool = False,
) -> list[dict[str, float | str]]:
    rows, debug_rows = run_phase_sweep(
        num_steps=num_steps,
        grid_points=grid_points,
        use_sce=use_sce,
        sce_mode=sce_mode,
        debug_sce=debug_sce,
    )
    write_csv_rows(output_csv, rows)
    if save_plots:
        save_phase_sweep_plots(rows, output_dir=plot_dir, grid_points=grid_points)
    if use_sce and rows:
        summary_columns = (
            "sce_input_mutation",
            "sce_input_expansion",
            "sce_input_collapse",
            "sce_input_noise",
        )
        for column in summary_columns:
            values = [float(row[column]) for row in rows if column in row]
            if values:
                print(f"{column}: min={min(values):.6f}, max={max(values):.6f}")
    if debug_sce and use_sce:
        Path("results").mkdir(parents=True, exist_ok=True)
        if debug_rows:
            (Path("results") / "sce_debug_step0.json").write_text(
                json.dumps(debug_rows[0], indent=2, default=str),
                encoding="utf-8",
            )
        (Path("results") / "sce_debug_all.json").write_text(
            json.dumps(debug_rows, indent=2, default=str),
            encoding="utf-8",
        )
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run deterministic two-source phase sweep.")
    parser.add_argument("--num-steps", type=int, default=41, help="Number of phase values from 0 to 2*pi.")
    parser.add_argument("--grid-points", type=int, default=121, help="Grid points per axis for simulation.")
    parser.add_argument(
        "--output",
        dest="output_csv",
        type=Path,
        help="Alias for --output-csv.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/two_source_phase_sweep.csv"),
        help="CSV output path.",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Save plots to --plot-dir.",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("results/phase_sweep"),
        help="Directory for saved plots.",
    )
    parser.add_argument(
        "--use-sce",
        action="store_true",
        help="Use installed sce-engine adapter when available.",
    )
    parser.add_argument(
        "--sce-mode",
        type=str,
        choices=["structural", "system"],
        default="structural",
        help="SCE predict mode: structural or system.",
    )
    parser.add_argument(
        "--debug-sce",
        action="store_true",
        help="Write SCE debug artifacts to results/sce_debug_step0.json and results/sce_debug_all.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_experiment(
        output_csv=args.output_csv,
        num_steps=args.num_steps,
        grid_points=args.grid_points,
        save_plots=args.save_plots,
        plot_dir=args.plot_dir,
        use_sce=args.use_sce,
        sce_mode=args.sce_mode,
        debug_sce=args.debug_sce,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
