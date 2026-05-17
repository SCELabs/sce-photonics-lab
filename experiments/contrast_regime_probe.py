from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from experiments.result_utils import write_csv_rows
from sce_photonics.adapters.sce_adapter import analyze_field, is_available as sce_is_available
from sce_photonics.field.metrics import compute_field_metrics
from sce_photonics.field.simulator import FieldSimulator2D
from sce_photonics.field.sources import WaveSource


def _coherent_aligned_sources() -> list[WaveSource]:
    points = [(-0.75, 0.0), (0.75, 0.0), (0.0, 0.75), (0.0, -0.75)]
    return [WaveSource(x=x, y=y, amplitude=1.0, phase=0.0, wavelength=0.8) for x, y in points]


def _boundary_partial_sources() -> list[WaveSource]:
    layout = [
        (-0.75, 0.0, 0.0, 0.95),
        (0.75, 0.0, np.pi * 0.5, 1.05),
        (0.0, 0.75, np.pi, 0.9),
        (0.0, -0.75, np.pi * 1.5, 1.1),
    ]
    return [WaveSource(x=x, y=y, amplitude=float(amplitude), phase=float(phase), wavelength=0.8) for x, y, phase, amplitude in layout]


def _fragmented_random_sources(seed: int) -> list[WaveSource]:
    rng = np.random.default_rng(seed)
    count = 18
    xs = rng.uniform(-1.7, 1.7, size=count)
    ys = rng.uniform(-1.7, 1.7, size=count)
    phases = rng.uniform(-np.pi, np.pi, size=count)
    amplitudes = rng.uniform(0.35, 1.65, size=count)
    wavelengths = rng.uniform(0.55, 1.05, size=count)
    return [
        WaveSource(
            x=float(xs[idx]),
            y=float(ys[idx]),
            amplitude=float(amplitudes[idx]),
            phase=float(phases[idx]),
            wavelength=float(wavelengths[idx]),
        )
        for idx in range(count)
    ]


def _json_cell(value: object) -> str:
    return json.dumps(value, default=str, separators=(",", ":"))


def run_probe(
    use_sce: bool = False,
    sce_mode: str = "system",
    seed: int = 2026,
    grid_points: int = 111,
) -> list[dict[str, object]]:
    simulator = FieldSimulator2D(
        x_bounds=(-2.0, 2.0),
        y_bounds=(-2.0, 2.0),
        x_points=grid_points,
        y_points=grid_points,
    )

    cases: list[tuple[str, list[WaveSource]]] = [
        ("coherent_aligned", _coherent_aligned_sources()),
        ("boundary_partial", _boundary_partial_sources()),
        ("fragmented_random", _fragmented_random_sources(seed=seed)),
    ]

    rows: list[dict[str, object]] = []
    for case_name, sources in cases:
        result = simulator.run(sources)
        metrics = compute_field_metrics(result.intensity, result.phase)

        row: dict[str, object] = {
            "case_name": case_name,
            "source_count": len(sources),
            "normalized_intensity_entropy": metrics.normalized_intensity_entropy,
            "phase_coherence": metrics.phase_coherence,
            "fringe_visibility": metrics.fringe_visibility,
            "intensity_contrast": metrics.intensity_contrast,
            "intensity_uniformity": metrics.intensity_uniformity,
            "peak_concentration": metrics.peak_concentration,
            "spectral_concentration": metrics.spectral_concentration,
            "spectral_entropy": metrics.spectral_entropy,
            "spatial_autocorrelation": metrics.spatial_autocorrelation,
            "phase_gradient_disorder": metrics.phase_gradient_disorder,
            "hotspot_count": metrics.hotspot_count,
            "integration_score": metrics.integration_score,
            "regime": metrics.regime,
            "collapse_risk": metrics.collapse_risk,
            "fragmentation_risk": metrics.fragmentation_risk,
            "photonic_regime": "fragmentation_like" if metrics.regime == "fragmentation" else ("unity_like" if metrics.regime == "unity" else "boundary_like"),
            "photonic_confidence": 0.8 if metrics.regime in {"fragmentation", "unity"} else 0.7,
            "photonic_policy_reason": "Local photonics fallback interpretation (SCE not applied).",
        }

        if use_sce:
            sce_analysis = analyze_field(
                result.field,
                {
                    "source_count": len(sources),
                    "normalized_intensity_entropy": metrics.normalized_intensity_entropy,
                    "phase_coherence": metrics.phase_coherence,
                    "fringe_visibility": metrics.fringe_visibility,
                    "intensity_contrast": metrics.intensity_contrast,
                    "intensity_uniformity": metrics.intensity_uniformity,
                    "peak_concentration": metrics.peak_concentration,
                    "spectral_concentration": metrics.spectral_concentration,
                    "spectral_entropy": metrics.spectral_entropy,
                    "spatial_autocorrelation": metrics.spatial_autocorrelation,
                    "phase_gradient_disorder": metrics.phase_gradient_disorder,
                    "hotspot_count": metrics.hotspot_count,
                    "integration_score": metrics.integration_score,
                    "collapse_risk": metrics.collapse_risk,
                    "fragmentation_risk": metrics.fragmentation_risk,
                    "sce_mode": sce_mode,
                },
                mode=sce_mode,
                debug=True,
            )
            predictor = dict(sce_analysis.get("predictor_input_dict", {}))
            region_evaluation = sce_analysis.get("region_evaluation") or {}
            row.update(
                {
                    "sce_regime": str(sce_analysis.get("regime", "unknown")),
                    "sce_confidence": float(sce_analysis.get("metrics", {}).get("confidence", 0.0)),
                    "sce_behavior": str(sce_analysis.get("metrics", {}).get("behavior", "unknown")),
                    "sce_available": str(sce_is_available()),
                    "sce_input_faces": int(predictor.get("faces", 0)),
                    "sce_input_geometry": str(predictor.get("geometry", "")),
                    "sce_input_mutation": float(predictor.get("mutation", 0.0)),
                    "sce_input_expansion": float(predictor.get("expansion", 0.0)),
                    "sce_input_collapse": float(predictor.get("collapse", 0.0)),
                    "sce_input_noise": float(predictor.get("noise", 0.0)),
                    "sce_mode": str(sce_analysis.get("selected_mode", sce_mode)),
                    "sce_region_matched": str(bool(region_evaluation.get("matched", False))),
                    "sce_region_name": str(region_evaluation.get("region_name", "")),
                    "sce_predictor_input_json": _json_cell(predictor),
                    "sce_metadata_json": _json_cell(sce_analysis.get("metadata")),
                    "sce_structural_prediction_json": _json_cell(sce_analysis.get("structural_prediction")),
                    "sce_region_evaluation_json": _json_cell(sce_analysis.get("region_evaluation")),
                    "sce_final_prediction_json": _json_cell(sce_analysis.get("final_prediction")),
                    "photonic_regime": str(sce_analysis.get("photonic_regime", "boundary_like")),
                    "photonic_confidence": float(sce_analysis.get("photonic_confidence", 0.0)),
                    "photonic_policy_reason": str(sce_analysis.get("photonic_policy_reason", "")),
                }
            )
        rows.append(row)

    return rows


def run_experiment(
    output_csv: Path = Path("results/contrast_regime_probe.csv"),
    use_sce: bool = False,
    sce_mode: str = "system",
    seed: int = 2026,
    grid_points: int = 111,
) -> list[dict[str, object]]:
    rows = run_probe(use_sce=use_sce, sce_mode=sce_mode, seed=seed, grid_points=grid_points)
    write_csv_rows(output_csv, rows)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run contrastive optical regime probe cases.")
    parser.add_argument("--use-sce", action="store_true", help="Run SCE adapter analysis.")
    parser.add_argument("--sce-mode", type=str, choices=["structural", "system"], default="system")
    parser.add_argument("--seed", type=int, default=2026, help="Seed for fragmented random case.")
    parser.add_argument("--grid-points", type=int, default=111, help="Grid points per axis for simulation.")
    parser.add_argument("--output", dest="output_csv", type=Path, default=Path("results/contrast_regime_probe.csv"))
    parser.add_argument("--output-csv", dest="output_csv", type=Path, help="Alias for --output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_experiment(
        output_csv=args.output_csv,
        use_sce=args.use_sce,
        sce_mode=args.sce_mode,
        seed=args.seed,
        grid_points=args.grid_points,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
