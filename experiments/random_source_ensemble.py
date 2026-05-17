from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from sce_photonics.field.metrics import compute_field_metrics
from sce_photonics.field.simulator import FieldSimulator2D
from sce_photonics.field.sources import WaveSource

from experiments.result_utils import parse_float_csv, parse_int_csv, write_csv_rows


def run_random_ensemble(
    seed: int = 1234,
    source_counts: Sequence[int] = (2, 4, 6),
    phase_disorders: Sequence[float] = (0.0, 0.5, 1.0, 2.0),
    trials_per_setting: int = 3,
    grid_points: int = 81,
) -> list[dict[str, float | int | str]]:
    rng = np.random.default_rng(seed)
    simulator = FieldSimulator2D(
        x_bounds=(-2.0, 2.0),
        y_bounds=(-2.0, 2.0),
        x_points=grid_points,
        y_points=grid_points,
    )

    rows: list[dict[str, float | int | str]] = []
    for source_count in source_counts:
        for phase_disorder in phase_disorders:
            for trial_index in range(trials_per_setting):
                xs = rng.uniform(-1.0, 1.0, size=source_count)
                ys = rng.uniform(-1.0, 1.0, size=source_count)
                phases = rng.normal(loc=0.0, scale=phase_disorder, size=source_count)

                sources = [
                    WaveSource(
                        x=float(xs[idx]),
                        y=float(ys[idx]),
                        amplitude=1.0,
                        phase=float(phases[idx]),
                        wavelength=0.8,
                    )
                    for idx in range(source_count)
                ]

                result = simulator.run(sources)
                metrics = compute_field_metrics(result.intensity, result.phase)
                rows.append(
                    {
                        "seed": seed,
                        "source_count": source_count,
                        "phase_disorder": float(phase_disorder),
                        "trial_index": trial_index,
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
    return rows


def run_experiment(
    output_csv: Path = Path("results/random_source_ensemble.csv"),
    seed: int = 1234,
    source_counts: Sequence[int] = (2, 4, 6),
    phase_disorders: Sequence[float] = (0.0, 0.5, 1.0, 2.0),
    trials_per_setting: int = 3,
    grid_points: int = 81,
) -> list[dict[str, float | int | str]]:
    rows = run_random_ensemble(
        seed=seed,
        source_counts=source_counts,
        phase_disorders=phase_disorders,
        trials_per_setting=trials_per_setting,
        grid_points=grid_points,
    )
    write_csv_rows(output_csv, rows)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run deterministic random source ensemble sweep.")
    parser.add_argument("--seed", type=int, default=1234, help="RNG seed for reproducible sweeps.")
    parser.add_argument(
        "--source-counts",
        type=str,
        default="2,4,6",
        help="Comma-separated source counts.",
    )
    parser.add_argument(
        "--phase-disorders",
        type=str,
        default="0.0,0.5,1.0,2.0",
        help="Comma-separated phase disorder standard deviations (radians).",
    )
    parser.add_argument("--trials-per-setting", type=int, default=3, help="Trials per sweep point.")
    parser.add_argument("--grid-points", type=int, default=81, help="Grid points per axis for simulation.")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/random_source_ensemble.csv"),
        help="CSV output path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    run_experiment(
        output_csv=args.output_csv,
        seed=args.seed,
        source_counts=parse_int_csv(args.source_counts),
        phase_disorders=parse_float_csv(args.phase_disorders),
        trials_per_setting=args.trials_per_setting,
        grid_points=args.grid_points,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
