from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from experiments.result_utils import write_csv_rows
from sce_photonics.adapters.sce_adapter import analyze_field, is_available as sce_is_available
from sce_photonics.field.metrics import compute_field_metrics
from sce_photonics.field.simulator import FieldSimulator2D
from sce_photonics.field.sources import WaveSource


def _build_sources(
    rng: np.random.Generator,
    source_count: int,
    phase_disorder: float,
    amplitude_jitter: float,
    wavelength_jitter: float,
) -> list[WaveSource]:
    xs = rng.uniform(-1.8, 1.8, size=source_count)
    ys = rng.uniform(-1.8, 1.8, size=source_count)
    base_phase = float(rng.uniform(-0.5 * np.pi, 0.5 * np.pi))
    phases = rng.normal(loc=base_phase, scale=max(phase_disorder, 1.0e-6), size=source_count)
    amplitudes = np.clip(rng.normal(loc=1.0, scale=max(amplitude_jitter, 1.0e-6), size=source_count), 0.2, 2.2)
    wavelengths = np.clip(rng.normal(loc=0.8, scale=max(wavelength_jitter, 1.0e-6), size=source_count), 0.5, 1.2)
    return [
        WaveSource(
            x=float(xs[idx]),
            y=float(ys[idx]),
            amplitude=float(amplitudes[idx]),
            phase=float(phases[idx]),
            wavelength=float(wavelengths[idx]),
        )
        for idx in range(source_count)
    ]


def _apply_complex_noise(field: np.ndarray, rng: np.random.Generator, noise_level: float) -> np.ndarray:
    if noise_level <= 0.0:
        return np.asarray(field, dtype=np.complex128)
    real_noise = rng.normal(loc=0.0, scale=noise_level, size=field.shape)
    imag_noise = rng.normal(loc=0.0, scale=noise_level, size=field.shape)
    return np.asarray(field, dtype=np.complex128) + (real_noise + 1j * imag_noise)


def run_search(
    num_trials: int = 500,
    seed: int = 3030,
    grid_points: int = 61,
    sce_mode: str = "system",
    adapter_profile: str = "default",
) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    simulator = FieldSimulator2D(
        x_bounds=(-2.0, 2.0),
        y_bounds=(-2.0, 2.0),
        x_points=grid_points,
        y_points=grid_points,
    )

    rows: list[dict[str, object]] = []
    for trial_index in range(num_trials):
        source_count = int(rng.integers(2, 21))
        phase_disorder = float(rng.uniform(0.0, np.pi))
        field_noise_level = float(rng.uniform(0.0, 0.25))
        amplitude_jitter = float(rng.uniform(0.02, 0.8))
        wavelength_jitter = float(rng.uniform(0.0, 0.2))
        trial_seed = int(rng.integers(0, 2**32 - 1))
        trial_rng = np.random.default_rng(trial_seed)

        sources = _build_sources(
            rng=trial_rng,
            source_count=source_count,
            phase_disorder=phase_disorder,
            amplitude_jitter=amplitude_jitter,
            wavelength_jitter=wavelength_jitter,
        )
        result = simulator.run(sources)
        noisy_field = _apply_complex_noise(result.field, rng=trial_rng, noise_level=field_noise_level)
        intensity = simulator.intensity(noisy_field)
        phase = simulator.phase(noisy_field)
        metrics = compute_field_metrics(intensity, phase)

        sce_analysis = analyze_field(
            noisy_field,
            {
                "source_count": source_count,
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
                "adapter_profile": adapter_profile,
            },
            mode=sce_mode,
            profile=adapter_profile,
            debug=True,
        )

        sce_confidence = float(sce_analysis.get("metrics", {}).get("confidence", 0.0))
        photonic_confidence = float(sce_analysis.get("photonic_confidence", 0.0))
        combined_score = 0.5 * (sce_confidence + photonic_confidence)
        predictor = dict(sce_analysis.get("predictor_input_dict", {}))

        rows.append(
            {
                "trial_index": trial_index,
                "seed": seed,
                "trial_seed": trial_seed,
                "source_count": source_count,
                "phase_disorder": phase_disorder,
                "field_noise_level": field_noise_level,
                "amplitude_jitter": amplitude_jitter,
                "wavelength_jitter": wavelength_jitter,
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
                "sce_regime": str(sce_analysis.get("regime", "unknown")),
                "sce_behavior": str(sce_analysis.get("metrics", {}).get("behavior", "unknown")),
                "sce_confidence": sce_confidence,
                "photonic_regime": str(sce_analysis.get("photonic_regime", "boundary_like")),
                "photonic_confidence": photonic_confidence,
                "photonic_policy_reason": str(sce_analysis.get("photonic_policy_reason", "")),
                "combined_confidence_score": combined_score,
                "sce_available": str(sce_is_available()),
                "sce_mode": str(sce_analysis.get("selected_mode", sce_mode)),
                "sce_adapter_profile": str(sce_analysis.get("selected_profile", adapter_profile)),
                "sce_input_faces": int(predictor.get("faces", 0)),
                "sce_input_geometry": str(predictor.get("geometry", "")),
                "sce_input_mutation": float(predictor.get("mutation", 0.0)),
                "sce_input_expansion": float(predictor.get("expansion", 0.0)),
                "sce_input_collapse": float(predictor.get("collapse", 0.0)),
                "sce_input_noise": float(predictor.get("noise", 0.0)),
            }
        )
    return rows


def _report_table_rows(rows: Sequence[dict[str, object]]) -> list[str]:
    lines = [
        "| rank | trial | source_count | phase_disorder | field_noise_level | photonic_regime | photonic_conf | sce_regime | sce_conf | combined |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for idx, row in enumerate(rows, start=1):
        lines.append(
            f"| {idx} | {row['trial_index']} | {row['source_count']} | "
            f"{float(row['phase_disorder']):.4f} | {float(row['field_noise_level']):.4f} | "
            f"{row['photonic_regime']} | {float(row['photonic_confidence']):.4f} | "
            f"{row['sce_regime']} | {float(row['sce_confidence']):.4f} | "
            f"{float(row['combined_confidence_score']):.4f} |"
        )
    return lines


def _build_report(
    rows: list[dict[str, object]],
    num_trials: int,
    seed: int,
    sce_mode: str,
    adapter_profile: str,
) -> str:
    if not rows:
        return "# Confidence Optimization Demo Report\n\nNo rows produced.\n"

    sorted_rows = sorted(rows, key=lambda row: float(row["combined_confidence_score"]), reverse=True)
    top_10 = sorted_rows[:10]
    best_photonic = max(rows, key=lambda row: float(row["photonic_confidence"]))
    best_sce = max(rows, key=lambda row: float(row["sce_confidence"]))

    lines = [
        "# Confidence Optimization Demo Report",
        "",
        f"- Trials: `{num_trials}`",
        f"- Seed: `{seed}`",
        f"- SCE mode: `{sce_mode}`",
        f"- Adapter profile: `{adapter_profile}`",
        f"- SCE available: `{sce_is_available()}`",
        "",
        "## Best Configuration (Photonic Confidence)",
        f"- trial: `{best_photonic['trial_index']}`",
        f"- photonic_regime/confidence: `{best_photonic['photonic_regime']}` / `{float(best_photonic['photonic_confidence']):.4f}`",
        f"- sce_regime/confidence: `{best_photonic['sce_regime']}` / `{float(best_photonic['sce_confidence']):.4f}`",
        f"- source_count: `{best_photonic['source_count']}`",
        f"- phase_disorder: `{float(best_photonic['phase_disorder']):.4f}`",
        f"- field_noise_level: `{float(best_photonic['field_noise_level']):.4f}`",
        "",
        "## Best Configuration (SCE Confidence)",
        f"- trial: `{best_sce['trial_index']}`",
        f"- photonic_regime/confidence: `{best_sce['photonic_regime']}` / `{float(best_sce['photonic_confidence']):.4f}`",
        f"- sce_regime/confidence: `{best_sce['sce_regime']}` / `{float(best_sce['sce_confidence']):.4f}`",
        f"- source_count: `{best_sce['source_count']}`",
        f"- phase_disorder: `{float(best_sce['phase_disorder']):.4f}`",
        f"- field_noise_level: `{float(best_sce['field_noise_level']):.4f}`",
        "",
        "## Top 10 by Combined Confidence",
        "",
    ]
    lines.extend(_report_table_rows(top_10))
    return "\n".join(lines) + "\n"


def run_experiment(
    output_csv: Path = Path("results/confidence_optimization.csv"),
    output_report: Path = Path("results/confidence_optimization_report.md"),
    num_trials: int = 500,
    seed: int = 3030,
    grid_points: int = 61,
    sce_mode: str = "system",
    adapter_profile: str = "default",
) -> list[dict[str, object]]:
    rows = run_search(
        num_trials=num_trials,
        seed=seed,
        grid_points=grid_points,
        sce_mode=sce_mode,
        adapter_profile=adapter_profile,
    )
    sorted_rows = sorted(rows, key=lambda row: float(row["combined_confidence_score"]), reverse=True)
    for rank, row in enumerate(sorted_rows, start=1):
        row["combined_rank"] = rank
        row["is_top_10"] = "True" if rank <= 10 else "False"

    write_csv_rows(output_csv, sorted_rows)

    report = _build_report(
        rows=sorted_rows,
        num_trials=num_trials,
        seed=seed,
        sce_mode=sce_mode,
        adapter_profile=adapter_profile,
    )
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(report, encoding="utf-8")
    return sorted_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Random-search confidence optimization demo for photonic configurations.")
    parser.add_argument("--num-trials", type=int, default=500, help="Number of random configurations to evaluate.")
    parser.add_argument("--seed", type=int, default=3030, help="Deterministic random seed.")
    parser.add_argument("--grid-points", type=int, default=61, help="Simulation grid points per axis.")
    parser.add_argument("--sce-mode", type=str, choices=["structural", "system"], default="system")
    parser.add_argument("--adapter-profile", type=str, choices=["default", "reference"], default="default")
    parser.add_argument("--output", dest="output_csv", type=Path, default=Path("results/confidence_optimization.csv"))
    parser.add_argument("--output-csv", dest="output_csv", type=Path, help="Alias for --output.")
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("results/confidence_optimization_report.md"),
        help="Markdown report output path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_experiment(
        output_csv=args.output_csv,
        output_report=args.output_report,
        num_trials=args.num_trials,
        seed=args.seed,
        grid_points=args.grid_points,
        sce_mode=args.sce_mode,
        adapter_profile=args.adapter_profile,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
