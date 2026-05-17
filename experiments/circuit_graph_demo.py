from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from experiments.result_utils import write_csv_rows
from sce_photonics.adapters.sce_adapter import analyze_features
from sce_photonics.circuits.components import Coupler, Detector, PhaseShifter, Resonator, Splitter, Waveguide
from sce_photonics.circuits.graph import PhotonicCircuitGraph
from sce_photonics.circuits.simulation import circuit_metrics_to_feature_map, compute_circuit_metrics


def _coherent_ring() -> PhotonicCircuitGraph:
    graph = PhotonicCircuitGraph()
    graph.add_component(Splitter(component_id="s_in"))
    graph.add_component(Waveguide(component_id="wg_a"))
    graph.add_component(Coupler(component_id="cp_ring"))
    graph.add_component(Resonator(component_id="res_main"))
    graph.add_component(Detector(component_id="d_out"))
    graph.connect("s_in", "wg_a", loss=0.02, phase_shift=0.02, coupling=0.96)
    graph.connect("wg_a", "cp_ring", loss=0.02, phase_shift=0.04, coupling=0.95)
    graph.connect("cp_ring", "res_main", loss=0.03, phase_shift=0.01, coupling=0.94)
    graph.connect("res_main", "cp_ring", loss=0.03, phase_shift=0.01, coupling=0.94)
    graph.connect("cp_ring", "d_out", loss=0.03, phase_shift=0.05, coupling=0.93)
    return graph


def _boundary_mesh() -> PhotonicCircuitGraph:
    graph = PhotonicCircuitGraph()
    graph.add_component(Splitter(component_id="s0"))
    graph.add_component(Waveguide(component_id="wg0"))
    graph.add_component(Waveguide(component_id="wg1"))
    graph.add_component(PhaseShifter(component_id="ps0"))
    graph.add_component(Coupler(component_id="cp0"))
    graph.add_component(Detector(component_id="d0"))
    graph.connect("s0", "wg0", loss=0.08, phase_shift=0.25, coupling=0.83)
    graph.connect("s0", "wg1", loss=0.09, phase_shift=0.45, coupling=0.79)
    graph.connect("wg0", "ps0", loss=0.10, phase_shift=0.55, coupling=0.78)
    graph.connect("wg1", "ps0", loss=0.08, phase_shift=0.65, coupling=0.80)
    graph.connect("ps0", "cp0", loss=0.09, phase_shift=0.35, coupling=0.76)
    graph.connect("cp0", "d0", loss=0.10, phase_shift=0.40, coupling=0.75)
    return graph


def _fragmented_random_mesh(seed: int = 5050) -> PhotonicCircuitGraph:
    rng = np.random.default_rng(seed)
    graph = PhotonicCircuitGraph()
    component_ids: list[str] = []
    component_builders = (Waveguide, Splitter, Coupler, Resonator, PhaseShifter, Detector)
    for idx in range(12):
        builder = component_builders[idx % len(component_builders)]
        component_id = f"n{idx}"
        graph.add_component(builder(component_id=component_id))
        component_ids.append(component_id)

    for _ in range(22):
        source_id = component_ids[int(rng.integers(0, len(component_ids)))]
        target_id = component_ids[int(rng.integers(0, len(component_ids)))]
        if source_id == target_id:
            continue
        graph.connect(
            source_id,
            target_id,
            loss=float(rng.uniform(0.22, 0.65)),
            phase_shift=float(rng.uniform(-np.pi, np.pi)),
            coupling=float(rng.uniform(0.22, 0.72)),
        )
    return graph


def _local_regime_from_circuit_metrics(feature_map: dict[str, float | int | str]) -> tuple[str, float, str]:
    phase_variance = float(feature_map["phase_variance"])
    average_loss = float(feature_map["average_loss"])
    average_coupling = float(feature_map["average_coupling"])
    if phase_variance < 0.08 and average_loss < 0.08 and average_coupling > 0.85:
        return ("unity_like", 0.82, "Low phase variance and loss with strong coupling.")
    if phase_variance > 0.55 or average_loss > 0.35 or average_coupling < 0.50:
        return ("fragmentation_like", 0.81, "High phase variance/loss pressure and weak coupling.")
    return ("boundary_like", 0.72, "Intermediate structural coherence signature.")


def run_demo(
    use_sce: bool = False,
    sce_mode: str = "system",
    adapter_profile: str = "default",
) -> list[dict[str, object]]:
    cases = [
        ("coherent_ring", _coherent_ring()),
        ("boundary_mesh", _boundary_mesh()),
        ("fragmented_random_mesh", _fragmented_random_mesh(seed=5050)),
    ]

    rows: list[dict[str, object]] = []
    for case_name, circuit in cases:
        metrics = compute_circuit_metrics(circuit)
        feature_map = circuit_metrics_to_feature_map(metrics)
        row: dict[str, object] = {
            "case_name": case_name,
            "component_count": metrics.component_count,
            "connection_count": metrics.connection_count,
            "edge_density": metrics.edge_density,
            "average_loss": metrics.average_loss,
            "average_phase_shift": metrics.average_phase_shift,
            "average_coupling": metrics.average_coupling,
            "phase_variance": metrics.phase_variance,
            "detector_count": metrics.detector_count,
            "resonator_count": metrics.resonator_count,
            "phase_shifter_count": metrics.phase_shifter_count,
        }

        if use_sce:
            analysis = analyze_features(
                {
                    **feature_map,
                    "case_name": case_name,
                    "target": case_name,
                    "sce_mode": sce_mode,
                    "adapter_profile": adapter_profile,
                },
                mode=sce_mode,
                profile=adapter_profile,
                debug=True,
            )
            predictor = dict(analysis.get("predictor_input_dict", {}))
            row.update(
                {
                    "sce_regime": str(analysis.get("regime", "unknown")),
                    "sce_confidence": float(analysis.get("metrics", {}).get("confidence", 0.0)),
                    "sce_behavior": str(analysis.get("metrics", {}).get("behavior", "unknown")),
                    "photonic_regime": str(analysis.get("photonic_regime", "boundary_like")),
                    "photonic_confidence": float(analysis.get("photonic_confidence", 0.0)),
                    "photonic_policy_reason": str(analysis.get("photonic_policy_reason", "")),
                    "sce_input_faces": int(predictor.get("faces", 0)),
                    "sce_input_geometry": str(predictor.get("geometry", "")),
                    "sce_input_mutation": float(predictor.get("mutation", 0.0)),
                    "sce_input_expansion": float(predictor.get("expansion", 0.0)),
                    "sce_input_collapse": float(predictor.get("collapse", 0.0)),
                    "sce_input_noise": float(predictor.get("noise", 0.0)),
                }
            )
        else:
            photonic_regime, photonic_confidence, reason = _local_regime_from_circuit_metrics(feature_map)
            row.update(
                {
                    "sce_regime": "not_run",
                    "sce_confidence": 0.0,
                    "sce_behavior": "not_run",
                    "photonic_regime": photonic_regime,
                    "photonic_confidence": photonic_confidence,
                    "photonic_policy_reason": reason,
                    "sce_input_faces": metrics.component_count,
                    "sce_input_geometry": "n/a",
                    "sce_input_mutation": 0.0,
                    "sce_input_expansion": 0.0,
                    "sce_input_collapse": 0.0,
                    "sce_input_noise": 0.0,
                }
            )
        rows.append(row)
    return rows


def run_experiment(
    output_csv: Path = Path("results/circuit_graph_demo.csv"),
    use_sce: bool = False,
    sce_mode: str = "system",
    adapter_profile: str = "default",
) -> list[dict[str, object]]:
    rows = run_demo(use_sce=use_sce, sce_mode=sce_mode, adapter_profile=adapter_profile)
    write_csv_rows(output_csv, rows)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run deterministic Phase 2 circuit graph demo.")
    parser.add_argument("--use-sce", action="store_true", help="Analyze circuit metrics through SCE adapter.")
    parser.add_argument("--sce-mode", type=str, choices=["structural", "system"], default="system")
    parser.add_argument("--adapter-profile", type=str, choices=["default", "reference"], default="default")
    parser.add_argument("--output", dest="output_csv", type=Path, default=Path("results/circuit_graph_demo.csv"))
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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
