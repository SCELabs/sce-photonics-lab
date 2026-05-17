from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from experiments.result_utils import parse_float_csv, parse_int_csv, write_csv_rows
from sce_photonics.adapters.sce_adapter import analyze_field, is_available as sce_is_available
from sce_photonics.field.metrics import compute_field_metrics
from sce_photonics.field.simulator import FieldSimulator2D
from sce_photonics.field.sources import WaveSource


PHOTONIC_REGIME_CODE = {
    "unity_like": 0.0,
    "boundary_like": 1.0,
    "fragmentation_like": 2.0,
}

SCE_REGIME_CODE = {
    "unity": 0.0,
    "boundary": 1.0,
    "fragmentation": 2.0,
}


def _count_values(rows: list[dict[str, object]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, "unknown"))
        counts[value] = counts.get(value, 0) + 1
    return counts


def _json_cell(value: object) -> str:
    return json.dumps(value, default=str, separators=(",", ":"))


def _float_token(value: float) -> str:
    token = f"{value:.3f}".replace("-", "m").replace(".", "p")
    return token


def _build_sources(
    rng: np.random.Generator,
    source_count: int,
    phase_disorder: float,
) -> list[WaveSource]:
    xs = rng.uniform(-1.7, 1.7, size=source_count)
    ys = rng.uniform(-1.7, 1.7, size=source_count)
    amplitudes = rng.uniform(0.5, 1.5, size=source_count)
    phase_center = rng.uniform(-0.25 * np.pi, 0.25 * np.pi)
    phases = rng.normal(loc=phase_center, scale=max(phase_disorder, 1.0e-6), size=source_count)
    wavelengths = np.clip(rng.normal(loc=0.8, scale=0.06 + 0.04 * phase_disorder, size=source_count), 0.55, 1.1)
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


def run_phase_map(
    source_counts: Sequence[int] = (2, 4, 8, 12),
    phase_disorders: Sequence[float] = (0.0, 0.5, 1.0, 1.5),
    field_noise_levels: Sequence[float] = (0.0, 0.05, 0.10),
    seed: int = 2028,
    grid_points: int = 71,
    sce_mode: str = "system",
    adapter_profile: str = "default",
) -> list[dict[str, object]]:
    simulator = FieldSimulator2D(
        x_bounds=(-2.0, 2.0),
        y_bounds=(-2.0, 2.0),
        x_points=grid_points,
        y_points=grid_points,
    )
    root_rng = np.random.default_rng(seed)

    rows: list[dict[str, object]] = []
    point_index = 0
    for source_count in source_counts:
        for phase_disorder in phase_disorders:
            for field_noise_level in field_noise_levels:
                local_seed = int(root_rng.integers(0, 2**32 - 1))
                local_rng = np.random.default_rng(local_seed)
                sources = _build_sources(
                    rng=local_rng,
                    source_count=int(source_count),
                    phase_disorder=float(phase_disorder),
                )
                result = simulator.run(sources)
                noisy_field = _apply_complex_noise(result.field, rng=local_rng, noise_level=float(field_noise_level))
                intensity = simulator.intensity(noisy_field)
                phase = simulator.phase(noisy_field)
                metrics = compute_field_metrics(intensity, phase)

                sce_analysis = analyze_field(
                    noisy_field,
                    {
                        "source_count": int(source_count),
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
                row: dict[str, object] = {
                    "point_index": point_index,
                    "seed": seed,
                    "point_seed": local_seed,
                    "source_count": int(source_count),
                    "phase_disorder": float(phase_disorder),
                    "field_noise_level": float(field_noise_level),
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
                    "sce_available": str(sce_is_available()),
                    "sce_mode": str(sce_analysis.get("selected_mode", sce_mode)),
                    "sce_adapter_profile": str(sce_analysis.get("selected_profile", adapter_profile)),
                    "sce_input_faces": int(predictor.get("faces", 0)),
                    "sce_input_geometry": str(predictor.get("geometry", "")),
                    "sce_input_mutation": float(predictor.get("mutation", 0.0)),
                    "sce_input_expansion": float(predictor.get("expansion", 0.0)),
                    "sce_input_collapse": float(predictor.get("collapse", 0.0)),
                    "sce_input_noise": float(predictor.get("noise", 0.0)),
                    "photonic_regime": str(sce_analysis.get("photonic_regime", "boundary_like")),
                    "photonic_confidence": float(sce_analysis.get("photonic_confidence", 0.0)),
                    "photonic_policy_reason": str(sce_analysis.get("photonic_policy_reason", "")),
                    "sce_predictor_input_json": _json_cell(predictor),
                    "sce_metadata_json": _json_cell(sce_analysis.get("metadata")),
                    "sce_raw_result_json": _json_cell(sce_analysis.get("raw_result")),
                }
                rows.append(row)
                point_index += 1
    return rows


def _value_matrix(
    rows: list[dict[str, object]],
    source_counts: Sequence[int],
    phase_disorders: Sequence[float],
    noise_level: float,
    key: str,
) -> np.ndarray:
    matrix = np.full((len(source_counts), len(phase_disorders)), np.nan, dtype=float)
    for i, source_count in enumerate(source_counts):
        for j, phase_disorder in enumerate(phase_disorders):
            matches = [
                row
                for row in rows
                if int(row["source_count"]) == int(source_count)
                and float(row["phase_disorder"]) == float(phase_disorder)
                and float(row["field_noise_level"]) == float(noise_level)
            ]
            if not matches:
                continue
            row = matches[0]
            if key == "photonic_regime":
                matrix[i, j] = PHOTONIC_REGIME_CODE.get(str(row[key]), np.nan)
            elif key == "sce_regime":
                matrix[i, j] = SCE_REGIME_CODE.get(str(row[key]), np.nan)
            else:
                matrix[i, j] = float(row[key])
    return matrix


def save_phase_map_heatmaps(
    rows: list[dict[str, object]],
    output_dir: Path,
    source_counts: Sequence[int],
    phase_disorders: Sequence[float],
    field_noise_levels: Sequence[float],
) -> list[Path]:
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    keys = ("photonic_regime", "sce_regime", "photonic_confidence", "sce_confidence")

    for key in keys:
        for noise_level in field_noise_levels:
            matrix = _value_matrix(rows, source_counts, phase_disorders, noise_level, key)
            fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
            image = ax.imshow(matrix, origin="lower", aspect="auto", cmap="viridis")
            ax.set_xticks(np.arange(len(phase_disorders)))
            ax.set_xticklabels([f"{x:.2f}" for x in phase_disorders], rotation=45, ha="right")
            ax.set_yticks(np.arange(len(source_counts)))
            ax.set_yticklabels([str(x) for x in source_counts])
            ax.set_xlabel("phase_disorder")
            ax.set_ylabel("source_count")
            ax.set_title(f"{key} (field_noise={noise_level:.3f})")
            if key in {"photonic_regime", "sce_regime"}:
                ticks = [0.0, 1.0, 2.0]
                labels = ["unity", "boundary", "fragmentation"]
                cbar = plt.colorbar(image, ax=ax, ticks=ticks)
                cbar.ax.set_yticklabels(labels)
            else:
                plt.colorbar(image, ax=ax)

            filename = output_dir / f"{key}_noise_{_float_token(float(noise_level))}.png"
            fig.savefig(filename, dpi=150)
            plt.close(fig)
            created.append(filename)
    return created


def _build_report_markdown(
    rows: list[dict[str, object]],
    heatmap_paths: Sequence[Path],
    source_counts: Sequence[int],
    phase_disorders: Sequence[float],
    field_noise_levels: Sequence[float],
    seed: int,
    sce_mode: str,
    adapter_profile: str,
) -> str:
    lines: list[str] = [
        "# Photonic Phase Map Report",
        "",
        f"- Points: `{len(rows)}`",
        f"- Seed: `{seed}`",
        f"- SCE mode: `{sce_mode}`",
        f"- Adapter profile: `{adapter_profile}`",
        f"- SCE available: `{sce_is_available()}`",
        f"- source_count sweep: `{list(source_counts)}`",
        f"- phase_disorder sweep: `{[float(x) for x in phase_disorders]}`",
        f"- field_noise_level sweep: `{[float(x) for x in field_noise_levels]}`",
        "",
        "## Regime Counts",
        "",
        "### Photonic Regime",
    ]
    for name, count in _count_values(rows, "photonic_regime").items():
        lines.append(f"- `{name}`: {count}")

    lines.extend(["", "### SCE Regime"])
    for name, count in _count_values(rows, "sce_regime").items():
        lines.append(f"- `{name}`: {count}")

    lines.extend(["", "## Regime Counts by Field Noise"])
    for noise_level in field_noise_levels:
        subset = [row for row in rows if float(row["field_noise_level"]) == float(noise_level)]
        lines.append(f"- `field_noise_level={float(noise_level):.3f}` photonic={_count_values(subset, 'photonic_regime')} sce={_count_values(subset, 'sce_regime')}")

    lines.extend(["", "## Confidence Ranges"])
    if rows:
        photonic_conf = [float(row["photonic_confidence"]) for row in rows]
        sce_conf = [float(row["sce_confidence"]) for row in rows]
        lines.append(f"- `photonic_confidence`: min={min(photonic_conf):.4f}, max={max(photonic_conf):.4f}")
        lines.append(f"- `sce_confidence`: min={min(sce_conf):.4f}, max={max(sce_conf):.4f}")

    lines.extend(["", "## Heatmaps"])
    if heatmap_paths:
        for path in heatmap_paths:
            lines.append(f"- `{path.as_posix()}`")
    else:
        lines.append("- none (heatmap generation disabled)")
    return "\n".join(lines) + "\n"


def run_experiment(
    output_csv: Path = Path("results/photonic_phase_map.csv"),
    output_report: Path = Path("results/photonic_phase_map_report.md"),
    heatmap_dir: Path = Path("results/phase_map"),
    source_counts: Sequence[int] = (2, 4, 8, 12),
    phase_disorders: Sequence[float] = (0.0, 0.5, 1.0, 1.5),
    field_noise_levels: Sequence[float] = (0.0, 0.05, 0.10),
    seed: int = 2028,
    grid_points: int = 71,
    sce_mode: str = "system",
    adapter_profile: str = "default",
    save_heatmaps: bool = True,
) -> list[dict[str, object]]:
    rows = run_phase_map(
        source_counts=source_counts,
        phase_disorders=phase_disorders,
        field_noise_levels=field_noise_levels,
        seed=seed,
        grid_points=grid_points,
        sce_mode=sce_mode,
        adapter_profile=adapter_profile,
    )
    write_csv_rows(output_csv, rows)
    heatmap_paths: list[Path] = []
    if save_heatmaps:
        heatmap_paths = save_phase_map_heatmaps(
            rows=rows,
            output_dir=heatmap_dir,
            source_counts=source_counts,
            phase_disorders=phase_disorders,
            field_noise_levels=field_noise_levels,
        )
    report = _build_report_markdown(
        rows=rows,
        heatmap_paths=heatmap_paths,
        source_counts=source_counts,
        phase_disorders=phase_disorders,
        field_noise_levels=field_noise_levels,
        seed=seed,
        sce_mode=sce_mode,
        adapter_profile=adapter_profile,
    )
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(report, encoding="utf-8")
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run photonic phase map sweep and export heatmaps.")
    parser.add_argument("--source-counts", type=str, default="2,4,8,12", help="Comma-separated source counts.")
    parser.add_argument(
        "--phase-disorders",
        type=str,
        default="0.0,0.5,1.0,1.5",
        help="Comma-separated phase disorder values.",
    )
    parser.add_argument(
        "--field-noise-levels",
        type=str,
        default="0.0,0.05,0.10",
        help="Comma-separated complex field noise levels.",
    )
    parser.add_argument("--seed", type=int, default=2028, help="Deterministic seed.")
    parser.add_argument("--grid-points", type=int, default=71, help="Grid points per simulation axis.")
    parser.add_argument("--sce-mode", type=str, choices=["structural", "system"], default="system")
    parser.add_argument("--adapter-profile", type=str, choices=["default", "reference"], default="default")
    parser.add_argument("--output", dest="output_csv", type=Path, default=Path("results/photonic_phase_map.csv"))
    parser.add_argument("--output-csv", dest="output_csv", type=Path, help="Alias for --output.")
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("results/photonic_phase_map_report.md"),
        help="Markdown report output path.",
    )
    parser.add_argument(
        "--heatmap-dir",
        type=Path,
        default=Path("results/phase_map"),
        help="Directory for phase map heatmaps.",
    )
    parser.add_argument(
        "--no-heatmaps",
        action="store_true",
        help="Disable heatmap generation.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_experiment(
        output_csv=args.output_csv,
        output_report=args.output_report,
        heatmap_dir=args.heatmap_dir,
        source_counts=parse_int_csv(args.source_counts),
        phase_disorders=parse_float_csv(args.phase_disorders),
        field_noise_levels=parse_float_csv(args.field_noise_levels),
        seed=args.seed,
        grid_points=args.grid_points,
        sce_mode=args.sce_mode,
        adapter_profile=args.adapter_profile,
        save_heatmaps=not args.no_heatmaps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
