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


METRIC_COLUMNS = [
    "normalized_intensity_entropy",
    "phase_coherence",
    "fringe_visibility",
    "intensity_contrast",
    "intensity_uniformity",
    "peak_concentration",
    "spectral_concentration",
    "spectral_entropy",
    "spatial_autocorrelation",
    "phase_gradient_disorder",
    "hotspot_count",
    "integration_score",
    "collapse_risk",
    "fragmentation_risk",
]

SCE_INPUT_COLUMNS = [
    "sce_input_faces",
    "sce_input_mutation",
    "sce_input_expansion",
    "sce_input_collapse",
    "sce_input_noise",
]

SAMPLING_BUCKETS = ("coherent", "mixed", "fragmented")


def _count_values(rows: list[dict[str, object]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, "unknown"))
        counts[value] = counts.get(value, 0) + 1
    return counts


def _pairwise_correlation(values_a: np.ndarray, values_b: np.ndarray) -> float:
    a_std = float(np.std(values_a))
    b_std = float(np.std(values_b))
    if a_std <= 1.0e-12 or b_std <= 1.0e-12:
        return 0.0
    corr = float(np.corrcoef(values_a, values_b)[0, 1])
    if not np.isfinite(corr):
        return 0.0
    return corr


def _correlation_matrix(rows: list[dict[str, object]], columns: list[str]) -> dict[str, dict[str, float]]:
    arrays: dict[str, np.ndarray] = {}
    for column in columns:
        arrays[column] = np.array([float(row[column]) for row in rows], dtype=float)

    matrix: dict[str, dict[str, float]] = {}
    for left in columns:
        matrix[left] = {}
        for right in columns:
            matrix[left][right] = _pairwise_correlation(arrays[left], arrays[right])
    return matrix


def _metric_vs_input_correlations(rows: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for metric in METRIC_COLUMNS:
        metric_values = np.array([float(row[metric]) for row in rows], dtype=float)
        result[metric] = {}
        for sce_input in SCE_INPUT_COLUMNS:
            input_values = np.array([float(row[sce_input]) for row in rows], dtype=float)
            result[metric][sce_input] = _pairwise_correlation(metric_values, input_values)
    return result


def _count_values_by_bucket(
    rows: list[dict[str, object]],
    bucket_key: str,
    value_key: str,
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for row in rows:
        bucket = str(row.get(bucket_key, "unknown"))
        value = str(row.get(value_key, "unknown"))
        if bucket not in result:
            result[bucket] = {}
        result[bucket][value] = result[bucket].get(value, 0) + 1
    return result


def _build_sampling_plan(num_samples: int, sampling_mode: str, rng: np.random.Generator) -> list[str]:
    mode = str(sampling_mode).strip().lower()
    if mode == "random":
        return ["random"] * num_samples
    if mode != "stratified":
        raise ValueError(f"Unsupported sampling_mode: {sampling_mode}")

    coherent_count = int(round(num_samples * 0.30))
    mixed_count = int(round(num_samples * 0.40))
    fragmented_count = num_samples - coherent_count - mixed_count
    if fragmented_count < 0:
        fragmented_count = 0
        mixed_count = max(0, num_samples - coherent_count)

    plan = (["coherent"] * coherent_count) + (["mixed"] * mixed_count) + (["fragmented"] * fragmented_count)
    if len(plan) < num_samples:
        plan.extend(["mixed"] * (num_samples - len(plan)))
    elif len(plan) > num_samples:
        plan = plan[:num_samples]
    rng.shuffle(plan)
    return plan


def _build_sources_for_bucket(rng: np.random.Generator, bucket: str) -> list[WaveSource]:
    if bucket == "coherent":
        source_count = int(rng.integers(2, 6))
        base_phase = float(rng.uniform(-0.2, 0.2))
        base_wavelength = float(rng.uniform(0.76, 0.84))
        jitter = 0.10
        points: list[tuple[float, float]] = []
        for idx in range(source_count):
            if idx == 0:
                points.append((0.0, 0.0))
                continue
            radius = float(rng.uniform(0.18, 0.55))
            angle = float(2.0 * np.pi * (idx / max(source_count - 1, 1)))
            points.append((radius * float(np.cos(angle)), radius * float(np.sin(angle))))
        return [
            WaveSource(
                x=float(x),
                y=float(y),
                amplitude=float(rng.uniform(0.90, 1.15)),
                phase=float(base_phase + rng.normal(0.0, jitter)),
                wavelength=float(np.clip(base_wavelength + rng.normal(0.0, 0.02), 0.72, 0.90)),
            )
            for x, y in points
        ]

    if bucket == "fragmented":
        source_count = int(rng.integers(12, 25))
        xs = rng.uniform(-1.9, 1.9, size=source_count)
        ys = rng.uniform(-1.9, 1.9, size=source_count)
        phases = rng.uniform(-np.pi, np.pi, size=source_count)
        amplitudes = rng.uniform(0.20, 2.00, size=source_count)
        wavelengths = rng.uniform(0.45, 1.20, size=source_count)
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

    if bucket == "mixed":
        source_count = int(rng.integers(4, 11))
        base_phase = float(rng.uniform(-np.pi / 3.0, np.pi / 3.0))
        phase_jitter = 0.55 * np.pi
        xs = rng.uniform(-1.3, 1.3, size=source_count)
        ys = rng.uniform(-1.3, 1.3, size=source_count)
        return [
            WaveSource(
                x=float(xs[idx]),
                y=float(ys[idx]),
                amplitude=float(rng.uniform(0.65, 1.45)),
                phase=float(np.clip(base_phase + rng.normal(0.0, phase_jitter), -np.pi, np.pi)),
                wavelength=float(np.clip(rng.normal(0.82, 0.10), 0.62, 1.02)),
            )
            for idx in range(source_count)
        ]

    # random (legacy behavior)
    source_count = int(rng.integers(2, 21))
    xs = rng.uniform(-1.8, 1.8, size=source_count)
    ys = rng.uniform(-1.8, 1.8, size=source_count)
    phases = rng.uniform(-np.pi, np.pi, size=source_count)
    amplitudes = rng.uniform(0.25, 1.8, size=source_count)
    wavelengths = rng.uniform(0.5, 1.1, size=source_count)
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


def _build_report_markdown(
    rows: list[dict[str, object]],
    summary: dict[str, object],
    summary_path: Path,
) -> str:
    regime_counts = summary["photonic_regime_counts"]
    sce_counts = summary["sce_regime_counts"]
    top_pairs = []
    metric_vs_input = summary["metric_vs_sce_input_correlations"]
    for metric_name, input_map in metric_vs_input.items():
        for input_name, corr in input_map.items():
            top_pairs.append((abs(float(corr)), metric_name, input_name, float(corr)))
    top_pairs.sort(reverse=True)
    top_pairs = top_pairs[:10]

    lines = [
        "# Large-Scale Validation Report",
        "",
        f"- Samples: `{len(rows)}`",
        f"- SCE available: `{summary['sce_available']}`",
        f"- Seed: `{summary['seed']}`",
        f"- Sampling mode: `{summary['sampling_mode']}`",
        f"- Summary JSON: `{summary_path.as_posix()}`",
        "",
        "## Sampling Buckets",
        "",
        "### Sample Counts",
    ]
    for key, value in summary["sample_bucket_counts"].items():
        lines.append(f"- `{key}`: {value}")

    lines.extend(
        [
            "",
            "### Photonic Regime by Bucket",
        ]
    )
    for bucket_name, counts in summary["photonic_regime_counts_by_bucket"].items():
        lines.append(f"- `{bucket_name}`: {counts}")

    lines.extend(
        [
            "",
            "### SCE Regime by Bucket",
        ]
    )
    for bucket_name, counts in summary["sce_regime_counts_by_bucket"].items():
        lines.append(f"- `{bucket_name}`: {counts}")

    lines.extend(
        [
            "",
        "## Regime Distributions",
        "",
        "### Photonic Regime",
        ]
    )
    for key, value in regime_counts.items():
        lines.append(f"- `{key}`: {value}")

    lines.extend(["", "### SCE Regime"])
    for key, value in sce_counts.items():
        lines.append(f"- `{key}`: {value}")

    lines.extend(["", "## Top |Correlation| (Metric vs SCE Input)"])
    for _, metric_name, input_name, corr in top_pairs:
        lines.append(f"- `{metric_name}` vs `{input_name}`: `{corr:.4f}`")

    return "\n".join(lines) + "\n"


def run_validation(
    num_samples: int = 1200,
    seed: int = 4242,
    sce_mode: str = "system",
    adapter_profile: str = "default",
    grid_points: int = 71,
    sampling_mode: str = "random",
) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    simulator = FieldSimulator2D(
        x_bounds=(-2.0, 2.0),
        y_bounds=(-2.0, 2.0),
        x_points=grid_points,
        y_points=grid_points,
    )

    rows: list[dict[str, object]] = []
    sample_buckets = _build_sampling_plan(num_samples=num_samples, sampling_mode=sampling_mode, rng=rng)
    for sample_id, sample_bucket in enumerate(sample_buckets):
        sources = _build_sources_for_bucket(rng=rng, bucket=sample_bucket)
        source_count = len(sources)

        result = simulator.run(sources)
        metrics = compute_field_metrics(result.intensity, result.phase)
        sce_analysis = analyze_field(
            result.field,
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

        predictor = dict(sce_analysis.get("predictor_input_dict", {}))
        row = {
            "sample_id": sample_id,
            "seed": seed,
            "sampling_mode": sampling_mode,
            "sample_bucket": sample_bucket,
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
            "sce_regime": str(sce_analysis.get("regime", "unknown")),
            "sce_behavior": str(sce_analysis.get("metrics", {}).get("behavior", "unknown")),
            "sce_confidence": float(sce_analysis.get("metrics", {}).get("confidence", 0.0)),
            "sce_input_faces": int(predictor.get("faces", 0)),
            "sce_input_geometry": str(predictor.get("geometry", "")),
            "sce_input_mutation": float(predictor.get("mutation", 0.0)),
            "sce_input_expansion": float(predictor.get("expansion", 0.0)),
            "sce_input_collapse": float(predictor.get("collapse", 0.0)),
            "sce_input_noise": float(predictor.get("noise", 0.0)),
            "photonic_regime": str(sce_analysis.get("photonic_regime", "boundary_like")),
            "photonic_confidence": float(sce_analysis.get("photonic_confidence", 0.0)),
            "photonic_policy_reason": str(sce_analysis.get("photonic_policy_reason", "")),
            "sce_available": str(sce_is_available()),
            "sce_mode": str(sce_analysis.get("selected_mode", sce_mode)),
            "sce_adapter_profile": str(sce_analysis.get("selected_profile", adapter_profile)),
        }
        rows.append(row)
    return rows


def run_experiment(
    output_csv: Path = Path("results/large_scale_validation.csv"),
    summary_json: Path = Path("results/large_scale_validation_summary.json"),
    report_md: Path = Path("results/large_scale_validation_report.md"),
    num_samples: int = 1200,
    seed: int = 4242,
    sce_mode: str = "system",
    adapter_profile: str = "default",
    grid_points: int = 71,
    sampling_mode: str = "random",
) -> list[dict[str, object]]:
    rows = run_validation(
        num_samples=num_samples,
        seed=seed,
        sce_mode=sce_mode,
        adapter_profile=adapter_profile,
        grid_points=grid_points,
        sampling_mode=sampling_mode,
    )

    write_csv_rows(output_csv, rows)

    summary = {
        "num_samples": len(rows),
        "seed": seed,
        "sce_mode": sce_mode,
        "sce_adapter_profile": adapter_profile,
        "sampling_mode": sampling_mode,
        "sce_available": bool(sce_is_available()),
        "sample_bucket_counts": _count_values(rows, "sample_bucket"),
        "photonic_regime_counts_by_bucket": _count_values_by_bucket(rows, "sample_bucket", "photonic_regime"),
        "sce_regime_counts_by_bucket": _count_values_by_bucket(rows, "sample_bucket", "sce_regime"),
        "photonic_regime_counts": _count_values(rows, "photonic_regime"),
        "sce_regime_counts": _count_values(rows, "sce_regime"),
        "metric_correlations": _correlation_matrix(rows, METRIC_COLUMNS),
        "sce_input_correlations": _correlation_matrix(rows, SCE_INPUT_COLUMNS),
        "metric_vs_sce_input_correlations": _metric_vs_input_correlations(rows),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_text = _build_report_markdown(rows, summary, summary_json)
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(report_text, encoding="utf-8")
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run large-scale randomized photonic validation sweep.")
    parser.add_argument("--num-samples", type=int, default=1200, help="Number of randomized photonic samples.")
    parser.add_argument("--seed", type=int, default=4242, help="Deterministic RNG seed.")
    parser.add_argument("--sce-mode", type=str, choices=["structural", "system"], default="system")
    parser.add_argument("--adapter-profile", type=str, choices=["default", "reference"], default="default")
    parser.add_argument("--sampling-mode", type=str, choices=["random", "stratified"], default="random")
    parser.add_argument("--grid-points", type=int, default=71, help="Grid points per axis (smaller is faster).")
    parser.add_argument("--output", dest="output_csv", type=Path, default=Path("results/large_scale_validation.csv"))
    parser.add_argument("--output-csv", dest="output_csv", type=Path, help="Alias for --output.")
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("results/large_scale_validation_summary.json"),
        help="Summary JSON path.",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=Path("results/large_scale_validation_report.md"),
        help="Markdown report path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_experiment(
        output_csv=args.output_csv,
        summary_json=args.summary_json,
        report_md=args.report_md,
        num_samples=args.num_samples,
        seed=args.seed,
        sce_mode=args.sce_mode,
        adapter_profile=args.adapter_profile,
        grid_points=args.grid_points,
        sampling_mode=args.sampling_mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
