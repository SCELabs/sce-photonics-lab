from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from experiments.result_utils import write_csv_rows
from sce_photonics.adapters.sce_adapter import analyze_field, is_available as sce_is_available
from sce_photonics.field.metrics import compute_field_metrics
from sce_photonics.field.simulator import FieldSimulator2D
from sce_photonics.field.sources import WaveSource


@dataclass(frozen=True)
class ControllerConfig:
    source_count: int
    phase_disorder: float
    field_noise_level: float


def _clamp(value: float, lower: float, upper: float) -> float:
    return float(min(max(value, lower), upper))


def _config_seed(config: ControllerConfig, seed: int) -> int:
    phase_token = int(round(config.phase_disorder * 1000.0))
    noise_token = int(round(config.field_noise_level * 1000.0))
    mixed = int(seed) + 1_000_003 * int(config.source_count) + 9_176 * phase_token + 131_071 * noise_token
    return int(mixed % (2**32 - 1))


def _build_sources(local_rng: np.random.Generator, config: ControllerConfig) -> list[WaveSource]:
    count = int(config.source_count)
    xs = local_rng.uniform(-1.8, 1.8, size=count)
    ys = local_rng.uniform(-1.8, 1.8, size=count)
    base_phase = float(local_rng.uniform(-0.4 * np.pi, 0.4 * np.pi))
    phases = local_rng.normal(loc=base_phase, scale=max(float(config.phase_disorder), 1.0e-6), size=count)
    amplitudes = local_rng.uniform(0.55, 1.45, size=count)
    wavelengths = local_rng.uniform(0.72, 0.90, size=count)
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


def _apply_complex_noise(field: np.ndarray, local_rng: np.random.Generator, noise_level: float) -> np.ndarray:
    if noise_level <= 0.0:
        return np.asarray(field, dtype=np.complex128)
    real_noise = local_rng.normal(loc=0.0, scale=noise_level, size=field.shape)
    imag_noise = local_rng.normal(loc=0.0, scale=noise_level, size=field.shape)
    return np.asarray(field, dtype=np.complex128) + (real_noise + 1j * imag_noise)


def _score_tuple(row: dict[str, object]) -> tuple[float, float, float]:
    return (
        float(row["photonic_confidence"]),
        float(row["combined_confidence"]),
        float(row["integration_score"]),
    )


def _neighbor_configs(config: ControllerConfig, phase_step: float, noise_step: float) -> list[ControllerConfig]:
    candidates = [
        ControllerConfig(config.source_count + 1, config.phase_disorder, config.field_noise_level),
        ControllerConfig(config.source_count - 1, config.phase_disorder, config.field_noise_level),
        ControllerConfig(config.source_count, config.phase_disorder + phase_step, config.field_noise_level),
        ControllerConfig(config.source_count, config.phase_disorder - phase_step, config.field_noise_level),
        ControllerConfig(config.source_count, config.phase_disorder, config.field_noise_level + noise_step),
        ControllerConfig(config.source_count, config.phase_disorder, config.field_noise_level - noise_step),
    ]
    dedup: dict[tuple[int, float, float], ControllerConfig] = {}
    for candidate in candidates:
        fixed = ControllerConfig(
            source_count=int(_clamp(float(candidate.source_count), 2.0, 24.0)),
            phase_disorder=_clamp(float(candidate.phase_disorder), 0.0, float(np.pi)),
            field_noise_level=_clamp(float(candidate.field_noise_level), 0.0, 0.30),
        )
        key = (
            fixed.source_count,
            round(fixed.phase_disorder, 6),
            round(fixed.field_noise_level, 6),
        )
        dedup[key] = fixed
    return list(dedup.values())


def evaluate_config(
    simulator: FieldSimulator2D,
    config: ControllerConfig,
    seed: int,
    sce_mode: str,
    adapter_profile: str,
) -> dict[str, object]:
    local_seed = _config_seed(config, seed)
    local_rng = np.random.default_rng(local_seed)
    sources = _build_sources(local_rng, config)
    result = simulator.run(sources)
    noisy_field = _apply_complex_noise(result.field, local_rng, float(config.field_noise_level))
    intensity = simulator.intensity(noisy_field)
    phase = simulator.phase(noisy_field)
    metrics = compute_field_metrics(intensity, phase)

    sce_analysis = analyze_field(
        noisy_field,
        {
            "source_count": config.source_count,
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
    sce_confidence = float(sce_analysis.get("metrics", {}).get("confidence", 0.0))
    photonic_confidence = float(sce_analysis.get("photonic_confidence", 0.0))
    combined_confidence = 0.5 * (sce_confidence + photonic_confidence)

    return {
        "eval_seed": local_seed,
        "source_count": int(config.source_count),
        "phase_disorder": float(config.phase_disorder),
        "field_noise_level": float(config.field_noise_level),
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
        "combined_confidence": combined_confidence,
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


def _start_config_for_restart(master_rng: np.random.Generator) -> ControllerConfig:
    return ControllerConfig(
        source_count=int(master_rng.integers(2, 21)),
        phase_disorder=float(master_rng.uniform(0.0, np.pi)),
        field_noise_level=float(master_rng.uniform(0.0, 0.25)),
    )


def run_controller(
    num_restarts: int = 10,
    iterations: int = 60,
    seed: int = 4040,
    grid_points: int = 61,
    sce_mode: str = "system",
    adapter_profile: str = "default",
    adaptive_step_size: bool = False,
    no_accept_window: int = 10,
    accepted_streak_window: int = 3,
) -> list[dict[str, object]]:
    master_rng = np.random.default_rng(seed)
    simulator = FieldSimulator2D(
        x_bounds=(-2.0, 2.0),
        y_bounds=(-2.0, 2.0),
        x_points=grid_points,
        y_points=grid_points,
    )

    rows: list[dict[str, object]] = []
    for restart_id in range(num_restarts):
        restart_seed = int(master_rng.integers(0, 2**32 - 1))
        start_config = _start_config_for_restart(master_rng)
        current = start_config
        current_eval = evaluate_config(simulator, current, restart_seed, sce_mode=sce_mode, adapter_profile=adapter_profile)
        best_eval = dict(current_eval)

        start_photonic_conf = float(current_eval["photonic_confidence"])
        start_combined_conf = float(current_eval["combined_confidence"])
        accepted_moves = 0
        no_accept_streak = 0
        accept_streak = 0

        phase_step = 0.35
        noise_step = 0.05
        phase_step_min = 0.04
        phase_step_max = 0.90
        noise_step_min = 0.005
        noise_step_max = 0.12

        restart_rows: list[dict[str, object]] = []
        restart_rows.append(
            {
                "restart_id": restart_id,
                "iteration": 0,
                "accepted_move": "True",
                "step_size": phase_step,
                "step_size_phase": phase_step,
                "step_size_noise": noise_step,
                **current_eval,
            }
        )

        for iteration in range(1, iterations + 1):
            neighbors = _neighbor_configs(current, phase_step=phase_step, noise_step=noise_step)
            neighbor_evals = [
                evaluate_config(simulator, neighbor, restart_seed, sce_mode=sce_mode, adapter_profile=adapter_profile)
                for neighbor in neighbors
            ]
            candidate_best = max(neighbor_evals, key=_score_tuple)
            accepted = _score_tuple(candidate_best) > _score_tuple(current_eval)

            if accepted:
                accepted_moves += 1
                no_accept_streak = 0
                accept_streak += 1
                current = ControllerConfig(
                    source_count=int(candidate_best["source_count"]),
                    phase_disorder=float(candidate_best["phase_disorder"]),
                    field_noise_level=float(candidate_best["field_noise_level"]),
                )
                current_eval = candidate_best
            else:
                no_accept_streak += 1
                accept_streak = 0

            if _score_tuple(current_eval) > _score_tuple(best_eval):
                best_eval = dict(current_eval)

            if adaptive_step_size:
                if no_accept_streak >= no_accept_window:
                    phase_step = _clamp(phase_step * 1.35, phase_step_min, phase_step_max)
                    noise_step = _clamp(noise_step * 1.35, noise_step_min, noise_step_max)
                    no_accept_streak = 0
                elif accept_streak >= accepted_streak_window:
                    phase_step = _clamp(phase_step * 0.80, phase_step_min, phase_step_max)
                    noise_step = _clamp(noise_step * 0.80, noise_step_min, noise_step_max)
                    accept_streak = 0

            restart_rows.append(
                {
                    "restart_id": restart_id,
                    "iteration": iteration,
                    "accepted_move": "True" if accepted else "False",
                    "step_size": phase_step,
                    "step_size_phase": phase_step,
                    "step_size_noise": noise_step,
                    **current_eval,
                }
            )

        final_eval = restart_rows[-1]
        best_photonic_conf = float(best_eval["photonic_confidence"])
        best_combined_conf = float(best_eval["combined_confidence"])
        final_photonic_conf = float(final_eval["photonic_confidence"])
        final_combined_conf = float(final_eval["combined_confidence"])
        acceptance_rate = accepted_moves / float(max(iterations, 1))
        improvement_photonic = final_photonic_conf - start_photonic_conf
        improvement_combined = final_combined_conf - start_combined_conf
        best_improvement_photonic = best_photonic_conf - start_photonic_conf
        best_improvement_combined = best_combined_conf - start_combined_conf

        for row in restart_rows:
            row["restart_seed"] = restart_seed
            row["adaptive_step_size"] = "True" if adaptive_step_size else "False"
            row["start_source_count"] = start_config.source_count
            row["start_phase_disorder"] = start_config.phase_disorder
            row["start_field_noise_level"] = start_config.field_noise_level
            row["start_photonic_confidence"] = start_photonic_conf
            row["start_combined_confidence"] = start_combined_conf
            row["final_source_count"] = int(final_eval["source_count"])
            row["final_phase_disorder"] = float(final_eval["phase_disorder"])
            row["final_field_noise_level"] = float(final_eval["field_noise_level"])
            row["final_photonic_confidence"] = final_photonic_conf
            row["final_combined_confidence"] = final_combined_conf
            row["best_source_count"] = int(best_eval["source_count"])
            row["best_phase_disorder"] = float(best_eval["phase_disorder"])
            row["best_field_noise_level"] = float(best_eval["field_noise_level"])
            row["best_photonic_regime"] = str(best_eval["photonic_regime"])
            row["best_sce_regime"] = str(best_eval["sce_regime"])
            row["best_photonic_confidence"] = best_photonic_conf
            row["best_combined_confidence"] = best_combined_conf
            row["accepted_moves"] = accepted_moves
            row["acceptance_rate"] = acceptance_rate
            row["improvement_photonic_confidence"] = improvement_photonic
            row["improvement_combined_confidence"] = improvement_combined
            row["best_improvement_photonic_confidence"] = best_improvement_photonic
            row["best_improvement_combined_confidence"] = best_improvement_combined

        rows.extend(restart_rows)

    return rows


def save_progress_plot(rows: list[dict[str, object]], output_plot: Path) -> None:
    import matplotlib.pyplot as plt

    grouped: dict[int, list[dict[str, object]]] = {}
    for row in rows:
        restart_id = int(row["restart_id"])
        grouped.setdefault(restart_id, []).append(row)
    for restart_id in grouped:
        grouped[restart_id].sort(key=lambda row: int(row["iteration"]))

    fig, ax = plt.subplots(figsize=(9.5, 5.0), constrained_layout=True)
    for restart_id in sorted(grouped):
        restart_rows = grouped[restart_id]
        iterations = [int(row["iteration"]) for row in restart_rows]
        running_best: list[float] = []
        best = 0.0
        for row in restart_rows:
            best = max(best, float(row["photonic_confidence"]))
            running_best.append(best)
        ax.plot(iterations, running_best, linewidth=1.6, alpha=0.9, label=f"restart {restart_id}")

    ax.set_xlabel("iteration")
    ax.set_ylabel("best photonic confidence")
    ax.set_title("Closed-Loop Controller Progress by Restart")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)
    if len(grouped) <= 12:
        ax.legend(ncol=2, fontsize=8)
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_plot, dpi=150)
    plt.close(fig)


def _report_top_table(rows: list[dict[str, object]], top_n: int = 10) -> list[str]:
    top_rows = sorted(rows, key=lambda row: _score_tuple(row), reverse=True)[:top_n]
    lines = [
        "| rank | restart | iteration | source_count | phase_disorder | field_noise_level | photonic_regime | photonic_conf | sce_regime | sce_conf | combined |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, row in enumerate(top_rows, start=1):
        lines.append(
            f"| {rank} | {row['restart_id']} | {row['iteration']} | {row['source_count']} | "
            f"{float(row['phase_disorder']):.4f} | {float(row['field_noise_level']):.4f} | "
            f"{row['photonic_regime']} | {float(row['photonic_confidence']):.4f} | "
            f"{row['sce_regime']} | {float(row['sce_confidence']):.4f} | {float(row['combined_confidence']):.4f} |"
        )
    return lines


def _build_report(
    rows: list[dict[str, object]],
    num_restarts: int,
    iterations: int,
    seed: int,
    sce_mode: str,
    adapter_profile: str,
    adaptive_step_size: bool,
) -> str:
    if not rows:
        return "# Closed-Loop Controller Report\n\nNo rows produced.\n"

    grouped: dict[int, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(int(row["restart_id"]), []).append(row)
    for restart_id in grouped:
        grouped[restart_id].sort(key=lambda row: int(row["iteration"]))

    restart_best_rows = [max(grouped[rid], key=lambda row: _score_tuple(row)) for rid in sorted(grouped)]
    overall_best = max(rows, key=lambda row: _score_tuple(row))
    avg_acceptance_rate = float(np.mean([float(grouped[rid][-1]["acceptance_rate"]) for rid in grouped]))
    avg_imp_photonic = float(np.mean([float(grouped[rid][-1]["improvement_photonic_confidence"]) for rid in grouped]))
    avg_imp_combined = float(np.mean([float(grouped[rid][-1]["improvement_combined_confidence"]) for rid in grouped]))
    best_imp_values = [float(grouped[rid][-1]["best_improvement_photonic_confidence"]) for rid in grouped]
    combined_best_imp_values = [float(grouped[rid][-1]["best_improvement_combined_confidence"]) for rid in grouped]

    lines = [
        "# Closed-Loop Controller Report",
        "",
        f"- Restarts: `{num_restarts}`",
        f"- Iterations per restart: `{iterations}`",
        f"- Seed: `{seed}`",
        f"- SCE mode: `{sce_mode}`",
        f"- Adapter profile: `{adapter_profile}`",
        f"- Adaptive step size: `{adaptive_step_size}`",
        f"- SCE available: `{sce_is_available()}`",
        f"- Total trajectory rows: `{len(rows)}`",
        "",
        "## Overall Best Configuration",
        f"- restart/iteration: `{overall_best['restart_id']}` / `{overall_best['iteration']}`",
        f"- source_count: `{overall_best['source_count']}`",
        f"- phase_disorder: `{float(overall_best['phase_disorder']):.4f}`",
        f"- field_noise_level: `{float(overall_best['field_noise_level']):.4f}`",
        f"- photonic_regime/confidence: `{overall_best['photonic_regime']}` / `{float(overall_best['photonic_confidence']):.4f}`",
        f"- sce_regime/confidence: `{overall_best['sce_regime']}` / `{float(overall_best['sce_confidence']):.4f}`",
        f"- combined_confidence: `{float(overall_best['combined_confidence']):.4f}`",
        "",
        "## Aggregate Stats",
        f"- average_acceptance_rate: `{avg_acceptance_rate:.4f}`",
        f"- average_improvement_photonic_confidence: `{avg_imp_photonic:.4f}`",
        f"- average_improvement_combined_confidence: `{avg_imp_combined:.4f}`",
        f"- best_improvement_photonic_confidence: min=`{min(best_imp_values):.4f}`, max=`{max(best_imp_values):.4f}`, mean=`{float(np.mean(best_imp_values)):.4f}`",
        f"- best_improvement_combined_confidence: min=`{min(combined_best_imp_values):.4f}`, max=`{max(combined_best_imp_values):.4f}`, mean=`{float(np.mean(combined_best_imp_values)):.4f}`",
        "",
        "## Best Per Restart",
    ]
    for best_row in restart_best_rows:
        rid = int(best_row["restart_id"])
        summary_row = grouped[rid][-1]
        lines.append(
            f"- restart `{rid}`: iter `{best_row['iteration']}`, photonic `{float(best_row['photonic_confidence']):.4f}`, "
            f"sce `{float(best_row['sce_confidence']):.4f}`, combined `{float(best_row['combined_confidence']):.4f}`, "
            f"acceptance_rate `{float(summary_row['acceptance_rate']):.4f}`, "
            f"best_delta_photonic `{float(summary_row['best_improvement_photonic_confidence']):.4f}`"
        )

    lines.extend(["", "## Top 10 Configurations Across All Restarts", ""])
    lines.extend(_report_top_table(rows, top_n=10))
    return "\n".join(lines) + "\n"


def run_experiment(
    output_csv: Path = Path("results/closed_loop_controller.csv"),
    output_report: Path = Path("results/closed_loop_controller_report.md"),
    output_plot: Path = Path("results/closed_loop_controller_progress.png"),
    num_restarts: int = 10,
    iterations: int = 60,
    seed: int = 4040,
    grid_points: int = 61,
    sce_mode: str = "system",
    adapter_profile: str = "default",
    adaptive_step_size: bool = False,
    save_plot: bool = True,
) -> list[dict[str, object]]:
    rows = run_controller(
        num_restarts=num_restarts,
        iterations=iterations,
        seed=seed,
        grid_points=grid_points,
        sce_mode=sce_mode,
        adapter_profile=adapter_profile,
        adaptive_step_size=adaptive_step_size,
    )
    write_csv_rows(output_csv, rows)
    if save_plot:
        save_progress_plot(rows, output_plot=output_plot)

    report = _build_report(
        rows=rows,
        num_restarts=num_restarts,
        iterations=iterations,
        seed=seed,
        sce_mode=sce_mode,
        adapter_profile=adapter_profile,
        adaptive_step_size=adaptive_step_size,
    )
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(report, encoding="utf-8")
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deterministic closed-loop photonic controller with multi-restart hill climbing.")
    parser.add_argument("--num-restarts", type=int, default=10, help="Number of deterministic restarts.")
    parser.add_argument("--iterations", type=int, default=60, help="Iterations per restart.")
    parser.add_argument("--seed", type=int, default=4040, help="Deterministic seed.")
    parser.add_argument("--adaptive-step-size", action="store_true", help="Enable adaptive step size dynamics.")
    parser.add_argument("--grid-points", type=int, default=61, help="Simulation grid points per axis.")
    parser.add_argument("--sce-mode", type=str, choices=["structural", "system"], default="system")
    parser.add_argument("--adapter-profile", type=str, choices=["default", "reference"], default="default")
    parser.add_argument(
        "--output",
        dest="output_csv",
        type=Path,
        default=Path("results/closed_loop_controller.csv"),
        help="Trajectory CSV output path.",
    )
    parser.add_argument("--output-csv", dest="output_csv", type=Path, help="Alias for --output.")
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("results/closed_loop_controller_report.md"),
        help="Summary report path.",
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=Path("results/closed_loop_controller_progress.png"),
        help="Progress plot path.",
    )
    parser.add_argument("--no-plot", action="store_true", help="Disable progress plot generation.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_experiment(
        output_csv=args.output_csv,
        output_report=args.output_report,
        output_plot=args.output_plot,
        num_restarts=args.num_restarts,
        iterations=args.iterations,
        seed=args.seed,
        grid_points=args.grid_points,
        sce_mode=args.sce_mode,
        adapter_profile=args.adapter_profile,
        adaptive_step_size=args.adaptive_step_size,
        save_plot=not args.no_plot,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
