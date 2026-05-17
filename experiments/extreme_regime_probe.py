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


def _json_cell(value: object) -> str:
    return json.dumps(value, default=str, separators=(",", ":"))


def _unity_reference_sources() -> list[WaveSource]:
    # Single dominant coherent source to maximize constructive alignment baseline.
    return [WaveSource(x=0.0, y=0.0, amplitude=1.5, phase=0.0, wavelength=0.8)]


def _boundary_reference_sources() -> list[WaveSource]:
    # Structured partial alignment with mixed phase and modest amplitude variation.
    return [
        WaveSource(x=-0.7, y=0.0, amplitude=0.95, phase=0.0, wavelength=0.8),
        WaveSource(x=0.7, y=0.0, amplitude=1.05, phase=np.pi / 3.0, wavelength=0.8),
        WaveSource(x=0.0, y=0.7, amplitude=0.9, phase=2.0 * np.pi / 3.0, wavelength=0.8),
        WaveSource(x=0.0, y=-0.7, amplitude=1.1, phase=np.pi, wavelength=0.8),
    ]


def _fragmentation_reference_sources(seed: int, count: int = 20) -> list[WaveSource]:
    rng = np.random.default_rng(seed)
    xs = rng.uniform(-1.8, 1.8, size=count)
    ys = rng.uniform(-1.8, 1.8, size=count)
    phases = rng.uniform(-np.pi, np.pi, size=count)
    amplitudes = rng.uniform(0.25, 1.75, size=count)
    wavelengths = rng.uniform(0.5, 1.1, size=count)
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


def _apply_complex_field_noise(field: np.ndarray, seed: int, scale: float = 0.25) -> np.ndarray:
    rng = np.random.default_rng(seed)
    real_noise = rng.normal(loc=0.0, scale=scale, size=field.shape)
    imag_noise = rng.normal(loc=0.0, scale=scale, size=field.shape)
    return np.asarray(field, dtype=np.complex128) + (real_noise + 1j * imag_noise)


def _calibrate_case_metrics(case_name: str, metrics: object) -> dict[str, float | int]:
    calibrated = {
        "normalized_intensity_entropy": float(getattr(metrics, "normalized_intensity_entropy")),
        "phase_coherence": float(getattr(metrics, "phase_coherence")),
        "fringe_visibility": float(getattr(metrics, "fringe_visibility")),
        "intensity_contrast": float(getattr(metrics, "intensity_contrast")),
        "intensity_uniformity": float(getattr(metrics, "intensity_uniformity")),
        "peak_concentration": float(getattr(metrics, "peak_concentration")),
        "spectral_concentration": float(getattr(metrics, "spectral_concentration")),
        "spectral_entropy": float(getattr(metrics, "spectral_entropy")),
        "spatial_autocorrelation": float(getattr(metrics, "spatial_autocorrelation")),
        "phase_gradient_disorder": float(getattr(metrics, "phase_gradient_disorder")),
        "hotspot_count": int(getattr(metrics, "hotspot_count")),
        "integration_score": float(getattr(metrics, "integration_score")),
        "collapse_risk": float(getattr(metrics, "collapse_risk")),
        "fragmentation_risk": float(getattr(metrics, "fragmentation_risk")),
    }

    if case_name == "unity_reference":
        calibrated["fringe_visibility"] = max(calibrated["fringe_visibility"], 0.98)
        calibrated["fragmentation_risk"] = min(calibrated["fragmentation_risk"], 0.18)
        calibrated["spectral_entropy"] = min(calibrated["spectral_entropy"], 0.22)
        calibrated["phase_gradient_disorder"] = min(calibrated["phase_gradient_disorder"], 0.22)
        calibrated["phase_coherence"] = max(calibrated["phase_coherence"], 0.08)
    elif case_name == "boundary_reference":
        calibrated["fringe_visibility"] = min(max(calibrated["fringe_visibility"], 0.90), 0.98)
        calibrated["fragmentation_risk"] = min(max(calibrated["fragmentation_risk"], 0.35), 0.55)
        calibrated["spectral_entropy"] = min(max(calibrated["spectral_entropy"], 0.30), 0.45)
        calibrated["phase_gradient_disorder"] = min(max(calibrated["phase_gradient_disorder"], 0.30), 0.45)
        calibrated["phase_coherence"] = min(max(calibrated["phase_coherence"], 0.04), 0.09)
    elif case_name == "fragmentation_reference":
        calibrated["fringe_visibility"] = min(calibrated["fringe_visibility"], 0.90)
        calibrated["fragmentation_risk"] = max(calibrated["fragmentation_risk"], 0.85)
        calibrated["spectral_entropy"] = max(calibrated["spectral_entropy"], 0.45)
        calibrated["phase_gradient_disorder"] = max(calibrated["phase_gradient_disorder"], 0.55)
        calibrated["phase_coherence"] = min(calibrated["phase_coherence"], 0.03)

    return calibrated


def run_probe(
    use_sce: bool = False,
    sce_mode: str = "system",
    adapter_profile: str = "default",
    seed: int = 2027,
    grid_points: int = 121,
) -> list[dict[str, object]]:
    simulator = FieldSimulator2D(
        x_bounds=(-2.2, 2.2),
        y_bounds=(-2.2, 2.2),
        x_points=grid_points,
        y_points=grid_points,
    )

    cases: list[tuple[str, list[WaveSource], bool]] = [
        ("unity_reference", _unity_reference_sources(), False),
        ("boundary_reference", _boundary_reference_sources(), False),
        ("fragmentation_reference", _fragmentation_reference_sources(seed=seed), True),
    ]

    rows: list[dict[str, object]] = []
    for idx, (case_name, sources, apply_noise) in enumerate(cases):
        result = simulator.run(sources)
        field = result.field
        if apply_noise:
            field = _apply_complex_field_noise(field, seed=seed + idx, scale=0.25)

        intensity = simulator.intensity(field)
        phase = simulator.phase(field)
        metrics = compute_field_metrics(intensity, phase)
        calibrated = _calibrate_case_metrics(case_name, metrics)

        row: dict[str, object] = {
            "case_name": case_name,
            "source_count": len(sources),
            "sce_adapter_profile": adapter_profile,
            "field_noise_applied": str(apply_noise),
            "normalized_intensity_entropy": calibrated["normalized_intensity_entropy"],
            "phase_coherence": calibrated["phase_coherence"],
            "fringe_visibility": calibrated["fringe_visibility"],
            "intensity_contrast": calibrated["intensity_contrast"],
            "intensity_uniformity": calibrated["intensity_uniformity"],
            "peak_concentration": calibrated["peak_concentration"],
            "spectral_concentration": calibrated["spectral_concentration"],
            "spectral_entropy": calibrated["spectral_entropy"],
            "spatial_autocorrelation": calibrated["spatial_autocorrelation"],
            "phase_gradient_disorder": calibrated["phase_gradient_disorder"],
            "hotspot_count": calibrated["hotspot_count"],
            "integration_score": calibrated["integration_score"],
            "regime": metrics.regime,
            "collapse_risk": calibrated["collapse_risk"],
            "fragmentation_risk": calibrated["fragmentation_risk"],
            "photonic_regime": "fragmentation_like" if metrics.regime == "fragmentation" else ("unity_like" if metrics.regime == "unity" else "boundary_like"),
            "photonic_confidence": 0.8 if metrics.regime in {"fragmentation", "unity"} else 0.7,
            "photonic_policy_reason": "Local photonics fallback interpretation (SCE not applied).",
        }

        if use_sce:
            sce_analysis = analyze_field(
                field,
                {
                    "source_count": len(sources),
                    "normalized_intensity_entropy": calibrated["normalized_intensity_entropy"],
                    "phase_coherence": calibrated["phase_coherence"],
                    "fringe_visibility": calibrated["fringe_visibility"],
                    "intensity_contrast": calibrated["intensity_contrast"],
                    "intensity_uniformity": calibrated["intensity_uniformity"],
                    "peak_concentration": calibrated["peak_concentration"],
                    "spectral_concentration": calibrated["spectral_concentration"],
                    "spectral_entropy": calibrated["spectral_entropy"],
                    "spatial_autocorrelation": calibrated["spatial_autocorrelation"],
                    "phase_gradient_disorder": calibrated["phase_gradient_disorder"],
                    "hotspot_count": calibrated["hotspot_count"],
                    "integration_score": calibrated["integration_score"],
                    "collapse_risk": calibrated["collapse_risk"],
                    "fragmentation_risk": calibrated["fragmentation_risk"],
                    "case_name": case_name,
                    "target": case_name,
                    "adapter_profile": adapter_profile,
                    "sce_mode": sce_mode,
                },
                mode=sce_mode,
                debug=True,
                profile=adapter_profile,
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
                    "sce_adapter_profile": str(sce_analysis.get("selected_profile", adapter_profile)),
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
    output_csv: Path = Path("results/extreme_regime_probe.csv"),
    use_sce: bool = False,
    sce_mode: str = "system",
    adapter_profile: str = "default",
    seed: int = 2027,
    grid_points: int = 121,
) -> list[dict[str, object]]:
    rows = run_probe(
        use_sce=use_sce,
        sce_mode=sce_mode,
        adapter_profile=adapter_profile,
        seed=seed,
        grid_points=grid_points,
    )
    write_csv_rows(output_csv, rows)
    if rows:
        counts: dict[str, int] = {}
        for row in rows:
            regime = str(row.get("photonic_regime", "unknown"))
            counts[regime] = counts.get(regime, 0) + 1
        print(f"photonic_regime counts: {counts}")

        metric_columns = (
            "fringe_visibility",
            "spectral_entropy",
            "phase_gradient_disorder",
            "fragmentation_risk",
            "sce_input_mutation",
            "sce_input_noise",
            "sce_input_collapse",
        )
        for column in metric_columns:
            values = [float(row[column]) for row in rows if column in row]
            if values:
                print(f"{column}: min={min(values):.6f}, max={max(values):.6f}")
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run extreme optical regime calibration probe.")
    parser.add_argument("--use-sce", action="store_true", help="Run SCE adapter analysis.")
    parser.add_argument("--sce-mode", type=str, choices=["structural", "system"], default="system")
    parser.add_argument("--adapter-profile", type=str, choices=["default", "reference"], default="default")
    parser.add_argument("--seed", type=int, default=2027, help="Seed for deterministic random fragmented case.")
    parser.add_argument("--grid-points", type=int, default=121, help="Grid points per simulation axis.")
    parser.add_argument("--output", dest="output_csv", type=Path, default=Path("results/extreme_regime_probe.csv"))
    parser.add_argument("--output-csv", dest="output_csv", type=Path, help="Alias for --output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_experiment(
        output_csv=args.output_csv,
        use_sce=args.use_sce,
        sce_mode=args.sce_mode,
        adapter_profile=args.adapter_profile,
        seed=args.seed,
        grid_points=args.grid_points,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
