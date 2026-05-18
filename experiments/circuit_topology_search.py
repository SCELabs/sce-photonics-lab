from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

from experiments.result_utils import write_csv_rows
from sce_photonics.adapters import gdsfactory_adapter
from sce_photonics.adapters.sce_adapter import analyze_features
from sce_photonics.circuits.components import Coupler, Detector, PhaseShifter, Resonator, Splitter, Waveguide
from sce_photonics.circuits.graph import PhotonicCircuitGraph
from sce_photonics.circuits.simulation import circuit_metrics_to_feature_map, compute_circuit_metrics
from sce_photonics.learning.generation_priors import (
    learn_generation_priors,
    load_generation_priors,
    resolve_simulation_aligned_prior_controls,
    save_generation_priors,
    summarize_generation_priors,
)
from sce_photonics.validation.simulation_bridge import simulate_and_classify_from_circuit
from sce_photonics.validation.validator import compare_predictions

VALID_TARGET_REGIMES = {"any", "unity_like", "boundary_like", "fragmentation_like"}
VALID_GENERATOR_BIASES = {"random", "coherent", "boundary", "fragmented", "motif_guided", "simulation_aligned"}
VALID_MOTIF_TYPES = {"hub_like", "mesh_like", "ring_like", "chain_like", "sparse_random", "dense_random"}
VALID_RANK_BY = {"photonic", "combined", "validated", "adjusted_validated"}
MOTIF_TYPE_ALL = "all"
MOTIF_TYPE_SEQUENCE = tuple(sorted(VALID_MOTIF_TYPES))
VALID_MOTIF_CHOICES = tuple(sorted(VALID_MOTIF_TYPES | {MOTIF_TYPE_ALL}))


def _component_builder(component_type: str):
    mapping = {
        "waveguide": Waveguide,
        "splitter": Splitter,
        "coupler": Coupler,
        "resonator": Resonator,
        "phase_shifter": PhaseShifter,
        "detector": Detector,
    }
    return mapping[component_type]


def _top_motif_preferences_from_priors(priors: dict[str, object], top_n: int = 3) -> list[dict[str, float | str]]:
    motif_preferences = dict(priors.get("motif_preferences", {}))
    ranked: list[tuple[str, float]] = []
    for motif_name, values in motif_preferences.items():
        try:
            score = float(dict(values).get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        ranked.append((str(motif_name), score))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return [
        {"motif_type": motif_name, "score": float(score)}
        for motif_name, score in ranked[: max(0, top_n)]
    ]


def _motif_sampling_probabilities(learned_priors: dict[str, object] | None) -> np.ndarray | None:
    if learned_priors is None:
        return None
    motif_preferences = dict(learned_priors.get("motif_preferences", {}))
    weights: list[float] = []
    for motif_name in MOTIF_TYPE_SEQUENCE:
        raw_score = float(dict(motif_preferences.get(motif_name, {})).get("score", 0.0))
        weights.append(max(0.0, raw_score) + 0.05)
    total = float(sum(weights))
    if total <= 0.0:
        return None
    return np.array([weight / total for weight in weights], dtype=float)


def _edge_params(
    rng: np.random.Generator,
    generator_bias: str,
    target_regime: str = "any",
    simulation_aligned_controls: dict[str, object] | None = None,
) -> tuple[float, float, float]:
    if generator_bias == "motif_guided" and target_regime == "boundary_like":
        # Boundary-oriented prior from motif analysis: moderate loss, coupling around 0.75, phase variance near ~0.2.
        loss = float(np.clip(rng.normal(0.16, 0.05), 0.04, 0.35))
        phase_shift = float(np.clip(rng.normal(0.0, 0.45), -1.2, 1.2))
        coupling = float(np.clip(rng.normal(0.75, 0.08), 0.45, 0.95))
        return loss, phase_shift, coupling

    if generator_bias == "coherent":
        return (
            float(rng.uniform(0.0, 0.08)),
            float(rng.uniform(-0.25, 0.25)),
            float(rng.uniform(0.82, 1.0)),
        )
    if generator_bias == "boundary":
        return (
            float(rng.uniform(0.08, 0.25)),
            float(rng.uniform(-1.0, 1.0)),
            float(rng.uniform(0.58, 0.90)),
        )
    if generator_bias == "fragmented":
        return (
            float(rng.uniform(0.20, 0.65)),
            float(rng.uniform(-np.pi, np.pi)),
            float(rng.uniform(0.20, 0.68)),
        )
    if generator_bias == "simulation_aligned":
        if simulation_aligned_controls is None:
            # Constrained edge prior to reduce high-coupling + high-disorder fragmentation failures.
            return (
                float(rng.uniform(0.10, 0.24)),
                float(rng.uniform(-0.70, 0.70)),
                float(rng.uniform(0.55, 0.78)),
            )
        targets = dict(simulation_aligned_controls.get("targets", {}))
        coupling_target = dict(targets.get("average_coupling", {}))
        loss_target = dict(targets.get("average_loss", {}))
        phase_var_target = dict(targets.get("phase_variance", {}))

        loss = float(
            rng.uniform(
                float(loss_target.get("min", 0.10)),
                float(loss_target.get("max", 0.24)),
            )
        )
        coupling = float(
            rng.uniform(
                float(coupling_target.get("min", 0.55)),
                float(coupling_target.get("max", 0.78)),
            )
        )
        phase_var_max = float(phase_var_target.get("max", 0.16))
        phase_band = float(np.clip(np.sqrt(max(phase_var_max, 0.0) * 3.0), 0.20, 1.20))
        phase_shift = float(rng.uniform(-phase_band, phase_band))
        return loss, phase_shift, coupling
    return (
        float(rng.uniform(0.0, 0.55)),
        float(rng.uniform(-np.pi, np.pi)),
        float(rng.uniform(0.25, 1.0)),
    )


def _component_count_for_bias(rng: np.random.Generator, generator_bias: str, target_regime: str) -> int:
    if generator_bias == "motif_guided":
        if target_regime == "boundary_like":
            return int(rng.integers(9, 13))
        if target_regime == "fragmentation_like":
            return int(rng.integers(11, 17))
        if target_regime == "unity_like":
            return int(rng.integers(5, 10))
        return int(rng.integers(8, 14))
    if generator_bias == "simulation_aligned":
        if target_regime == "boundary_like":
            return int(rng.integers(9, 13))
        if target_regime == "fragmentation_like":
            return int(rng.integers(10, 14))
        if target_regime == "unity_like":
            return int(rng.integers(6, 10))
        return int(rng.integers(8, 13))
    if generator_bias not in VALID_GENERATOR_BIASES:
        raise ValueError(f"Unsupported generator_bias: {generator_bias}")
    if generator_bias == "coherent":
        return int(rng.integers(5, 12))
    if generator_bias == "boundary":
        return int(rng.integers(7, 15))
    if generator_bias == "fragmented":
        return int(rng.integers(10, 18))
    return int(rng.integers(5, 17))


def _motif_edge_targets(node_count: int, motif_type: str) -> tuple[int, int]:
    max_edges = node_count * (node_count - 1)
    if motif_type == "chain_like":
        return max(1, node_count - 1), min(max_edges, node_count + 1)
    if motif_type == "ring_like":
        return node_count, min(max_edges, node_count + max(2, node_count // 3))
    if motif_type == "hub_like":
        return max(node_count + 1, int(node_count * 1.8)), min(max_edges, int(node_count * 2.6))
    if motif_type == "mesh_like":
        return max(node_count + 2, int(node_count * 1.9)), min(max_edges, int(node_count * 2.8))
    if motif_type == "sparse_random":
        return max(node_count - 1, int(node_count * 1.1)), min(max_edges, int(node_count * 1.6))
    if motif_type == "dense_random":
        return max(node_count * 2, int(node_count * 2.6)), min(max_edges, int(node_count * 3.8))
    return node_count, min(max_edges, node_count * 3)


def _simulation_aligned_constraints() -> dict[str, object]:
    return {
        "max_average_coupling_target": 0.78,
        "hub_backlink_probability": 0.20,
        "phase_shifter_bias": "increased",
        "edge_density_scaling": 0.80,
        "phase_shift_band": "[-0.70, 0.70]",
    }


def generate_random_circuit(
    rng: np.random.Generator,
    circuit_id: str,
    generator_bias: str = "random",
    target_regime: str = "any",
    motif_type: str = "hub_like",
    learned_priors: dict[str, object] | None = None,
) -> PhotonicCircuitGraph:
    if generator_bias not in VALID_GENERATOR_BIASES:
        raise ValueError(f"Unsupported generator_bias: {generator_bias}")
    if motif_type not in VALID_MOTIF_TYPES:
        raise ValueError(f"Unsupported motif_type: {motif_type}")
    simulation_aligned_controls: dict[str, object] | None = None
    if generator_bias == "simulation_aligned" and learned_priors is not None:
        simulation_aligned_controls = resolve_simulation_aligned_prior_controls(learned_priors, motif_type=motif_type)
    graph = PhotonicCircuitGraph()
    component_count = _component_count_for_bias(rng, generator_bias=generator_bias, target_regime=target_regime)

    # Ensure at least one detector for measurable output nodes.
    if generator_bias == "coherent":
        type_pool = ["waveguide", "coupler", "resonator", "phase_shifter"]
    elif generator_bias == "boundary":
        type_pool = ["waveguide", "splitter", "coupler", "phase_shifter", "resonator"]
    elif generator_bias == "fragmented":
        type_pool = ["waveguide", "splitter", "coupler", "phase_shifter"]
    elif generator_bias == "simulation_aligned":
        if simulation_aligned_controls is None:
            # Increase phase-shifter prevalence to reduce persistent phase-disorder mismatches.
            type_pool = ["waveguide", "splitter", "coupler", "resonator", "phase_shifter", "phase_shifter", "phase_shifter"]
        else:
            extra_phase_weight = max(1, int(simulation_aligned_controls.get("phase_shifter_extra_weight", 1)))
            type_pool = ["waveguide", "splitter", "coupler", "resonator"] + ["phase_shifter"] * (1 + extra_phase_weight)
    else:
        type_pool = ["waveguide", "splitter", "coupler", "resonator", "phase_shifter"]
    component_types = [str(rng.choice(type_pool)) for _ in range(component_count - 1)]
    component_types.append("detector")
    rng.shuffle(component_types)

    component_ids: list[str] = []
    for idx, component_type in enumerate(component_types):
        component_id = f"{circuit_id}_n{idx}"
        builder = _component_builder(component_type)
        graph.add_component(builder(component_id=component_id))
        component_ids.append(component_id)

    used_edges: set[tuple[str, str]] = set()

    def add_edge(source_id: str, target_id: str) -> None:
        edge_key = (source_id, target_id)
        if source_id == target_id or edge_key in used_edges:
            return
        loss, phase_shift, coupling = _edge_params(
            rng,
            generator_bias=generator_bias,
            target_regime=target_regime,
            simulation_aligned_controls=simulation_aligned_controls,
        )
        used_edges.add(edge_key)
        graph.connect(
            source_id,
            target_id,
            loss=loss,
            phase_shift=phase_shift,
            coupling=coupling,
        )

    # Build a motif-specific backbone so each bias has recognizable structural priors.
    if generator_bias in {"motif_guided", "simulation_aligned"}:
        if motif_type == "chain_like":
            for idx in range(len(component_ids) - 1):
                add_edge(component_ids[idx], component_ids[idx + 1])
        elif motif_type == "ring_like":
            for idx in range(len(component_ids) - 1):
                add_edge(component_ids[idx], component_ids[idx + 1])
            if len(component_ids) > 2:
                add_edge(component_ids[-1], component_ids[0])
        elif motif_type == "hub_like":
            hub_id = component_ids[0]
            for node_id in component_ids[1:]:
                add_edge(hub_id, node_id)
                backlink_probability = 0.45 if generator_bias == "motif_guided" else 0.20
                if generator_bias == "simulation_aligned" and simulation_aligned_controls is not None:
                    backlink_probability = float(simulation_aligned_controls.get("hub_backlink_probability", backlink_probability))
                if float(rng.uniform(0.0, 1.0)) < backlink_probability:
                    add_edge(node_id, hub_id)
        elif motif_type == "mesh_like":
            for idx in range(len(component_ids) - 1):
                add_edge(component_ids[idx], component_ids[idx + 1])
            for idx in range(0, len(component_ids) - 2, 2):
                add_edge(component_ids[idx], component_ids[idx + 2])
        elif motif_type == "sparse_random":
            for idx in range(len(component_ids) - 1):
                add_edge(component_ids[idx], component_ids[idx + 1])
        elif motif_type == "dense_random":
            for idx in range(len(component_ids) - 1):
                add_edge(component_ids[idx], component_ids[idx + 1])
            for idx in range(len(component_ids)):
                for jdx in range(idx + 2, min(len(component_ids), idx + 5)):
                    if float(rng.uniform(0.0, 1.0)) < 0.55:
                        add_edge(component_ids[idx], component_ids[jdx])
    else:
        # Build a backbone so every circuit has a coherent base path.
        for idx in range(len(component_ids) - 1):
            add_edge(component_ids[idx], component_ids[idx + 1])

        if generator_bias == "coherent" and len(component_ids) >= 4:
            add_edge(component_ids[-2], component_ids[1])
            add_edge(component_ids[-1], component_ids[0])

    max_edges = component_count * (component_count - 1)
    if generator_bias == "motif_guided":
        min_edges, max_target_edges = _motif_edge_targets(component_count, motif_type=motif_type)
    elif generator_bias == "simulation_aligned":
        min_edges_raw, max_edges_raw = _motif_edge_targets(component_count, motif_type=motif_type)
        if simulation_aligned_controls is None:
            # Reduce density to mitigate fragmentation from over-connected hub/mesh structures.
            min_edges = max(component_count - 1, int(round(min_edges_raw * 0.80)))
            max_target_edges = max(min_edges, int(round(max_edges_raw * 0.80)))
        else:
            controls_targets = dict(simulation_aligned_controls.get("targets", {}))
            edge_density_target = dict(controls_targets.get("edge_density", {}))
            density_min = float(edge_density_target.get("min", 0.18))
            density_max = float(edge_density_target.get("max", 0.48))
            density_min = float(np.clip(density_min, 0.01, 0.95))
            density_max = float(np.clip(density_max, density_min, 0.95))
            density_min_edges = int(round(density_min * max_edges))
            density_max_edges = int(round(density_max * max_edges))
            scaling = float(np.clip(simulation_aligned_controls.get("edge_density_scaling", 0.80), 0.60, 0.95))
            motif_min = max(component_count - 1, int(round(min_edges_raw * scaling)))
            motif_max = max(motif_min, int(round(max_edges_raw * scaling)))
            min_edges = max(component_count - 1, min(motif_min, density_min_edges))
            max_target_edges = max(min_edges, max(motif_max, density_max_edges))
            max_target_edges = min(max_edges, max_target_edges)
    elif generator_bias == "coherent":
        min_edges = max(component_count - 1, int(component_count * 1.0))
        max_target_edges = min(max_edges, int(component_count * 1.6))
    elif generator_bias == "boundary":
        min_edges = max(component_count, int(component_count * 1.6))
        max_target_edges = min(max_edges, int(component_count * 2.6))
    elif generator_bias == "fragmented":
        min_edges = max(component_count + 1, int(component_count * 2.0))
        max_target_edges = min(max_edges, int(component_count * 3.2))
    else:
        min_edges = component_count
        max_target_edges = min(max_edges, component_count * 3)

    if max_target_edges < min_edges:
        max_target_edges = min_edges
    target_edges = int(rng.integers(min_edges, max_target_edges + 1))
    attempts = 0
    while len(used_edges) < target_edges and attempts < target_edges * 12:
        src = component_ids[int(rng.integers(0, len(component_ids)))]
        dst = component_ids[int(rng.integers(0, len(component_ids)))]
        add_edge(src, dst)
        attempts += 1

    return graph


def _serialize_circuit_graph(circuit: PhotonicCircuitGraph) -> dict[str, object]:
    return {
        "components": [
            {
                "component_id": component.component_id,
                "component_type": component.component_type,
                "parameters": dict(component.parameters),
            }
            for component in circuit.components()
        ],
        "connections": [
            {
                "source_id": edge.source_id,
                "target_id": edge.target_id,
                "loss": edge.loss,
                "phase_shift": edge.phase_shift,
                "coupling": edge.coupling,
            }
            for edge in circuit.connections()
        ],
    }


def _deserialize_circuit_graph(payload: dict[str, object]) -> PhotonicCircuitGraph:
    graph = PhotonicCircuitGraph()
    for component_payload in payload.get("components", []):
        component_map = dict(component_payload)
        builder = _component_builder(str(component_map["component_type"]))
        graph.add_component(builder(component_id=str(component_map["component_id"]), parameters=dict(component_map.get("parameters", {}))))
    for edge_payload in payload.get("connections", []):
        edge_map = dict(edge_payload)
        graph.connect(
            str(edge_map["source_id"]),
            str(edge_map["target_id"]),
            loss=float(edge_map["loss"]),
            phase_shift=float(edge_map["phase_shift"]),
            coupling=float(edge_map["coupling"]),
        )
    return graph


def _draw_circuit_graph(circuit: PhotonicCircuitGraph, output_path: Path, layout_seed: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    nx_graph = circuit.to_networkx()
    pos = nx.spring_layout(nx_graph, seed=layout_seed)
    labels = {node: str(nx_graph.nodes[node].get("component_type", node)) for node in nx_graph.nodes}
    edge_labels = {
        (u, v): f"k={float(attrs.get('coupling', 0.0)):.2f}"
        for u, v, attrs in nx_graph.edges(data=True)
    }

    fig, ax = plt.subplots(figsize=(8.0, 6.0), constrained_layout=True)
    nx.draw_networkx_nodes(nx_graph, pos, ax=ax, node_size=800, node_color="#d9ecff", edgecolors="#1f4e79")
    nx.draw_networkx_edges(nx_graph, pos, ax=ax, arrows=True, arrowstyle="-|>", arrowsize=16, width=1.4, edge_color="#3c4858")
    nx.draw_networkx_labels(nx_graph, pos, labels=labels, ax=ax, font_size=8)
    nx.draw_networkx_edge_labels(nx_graph, pos, edge_labels=edge_labels, ax=ax, font_size=7)
    ax.set_axis_off()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_top_ranked_visualizations(
    rows: list[dict[str, object]],
    output_dir: Path,
    top_n: int,
    layout_seed: int,
) -> list[Path]:
    saved_paths: list[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for row in rows[:top_n]:
        circuit_payload = json.loads(str(row["circuit_graph_json"]))
        circuit = _deserialize_circuit_graph(circuit_payload)
        rank = int(row["rank"])
        circuit_id = str(row["circuit_id"])
        image_path = output_dir / f"rank_{rank:02d}_{circuit_id}.png"
        _draw_circuit_graph(circuit, output_path=image_path, layout_seed=layout_seed + rank)
        saved_paths.append(image_path)
    return saved_paths


def classify_graph_motif(circuit: PhotonicCircuitGraph) -> str:
    import networkx as nx

    directed = circuit.to_networkx()
    graph = nx.Graph(directed)
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    if node_count <= 1:
        return "sparse_random"

    degrees = dict(graph.degree())
    degree_values = list(degrees.values())
    max_degree = max(degree_values)
    edge_density = (2.0 * edge_count) / float(node_count * (node_count - 1))
    connected = nx.is_connected(graph) if graph.number_of_nodes() > 0 else False
    clustering = nx.average_clustering(graph) if graph.number_of_nodes() > 1 else 0.0

    if connected and edge_count >= node_count and sum(1 for value in degree_values if value == 2) >= max(3, node_count - 1):
        return "ring_like"

    endpoint_count = sum(1 for value in degree_values if value == 1)
    middle_count = sum(1 for value in degree_values if value == 2)
    if connected and edge_count <= node_count - 1 and endpoint_count >= 2 and middle_count >= max(1, node_count - 3):
        return "chain_like"

    if max_degree >= max(3, int(0.5 * node_count)):
        return "hub_like"

    if edge_density >= 0.25 and clustering >= 0.20:
        return "mesh_like"

    if edge_density < 0.25:
        return "sparse_random"
    return "dense_random"


def compute_topology_motif_summary(rows_with_graph: list[dict[str, object]], motif_top_n: int) -> dict[str, object]:
    top_rows = rows_with_graph[: max(0, motif_top_n)]
    if not top_rows:
        return {
            "motif_top_n": motif_top_n,
            "actual_top_n": 0,
            "averages": {},
            "component_type_frequencies": {},
            "motif_counts": {},
            "interpretation_summary": [],
        }

    numeric_fields = (
        "component_count",
        "connection_count",
        "edge_density",
        "detector_count",
        "resonator_count",
        "phase_shifter_count",
        "average_loss",
        "average_coupling",
        "average_phase_shift",
        "phase_variance",
        "photonic_confidence",
        "combined_confidence",
    )
    averages: dict[str, float] = {}
    for field in numeric_fields:
        averages[field] = float(np.mean([float(row[field]) for row in top_rows]))

    component_counter: Counter[str] = Counter()
    motif_counter: Counter[str] = Counter()
    for row in top_rows:
        circuit_payload = json.loads(str(row["circuit_graph_json"]))
        for component_payload in circuit_payload.get("components", []):
            component_counter[str(component_payload.get("component_type", "unknown"))] += 1
        motif = classify_graph_motif(_deserialize_circuit_graph(circuit_payload))
        motif_counter[motif] += 1

    dominant_motifs = [name for name, _ in motif_counter.most_common(2)]
    interpretation_summary = [
        f"Top-ranked circuits average {averages['component_count']:.1f} components and {averages['connection_count']:.1f} connections (edge density {averages['edge_density']:.2f}).",
        f"Dominant motifs are {', '.join(dominant_motifs) if dominant_motifs else 'none'} across the top {len(top_rows)} designs.",
        f"Higher confidence candidates cluster around coupling {averages['average_coupling']:.2f} with phase variance {averages['phase_variance']:.2f}.",
    ]

    return {
        "motif_top_n": motif_top_n,
        "actual_top_n": len(top_rows),
        "averages": averages,
        "component_type_frequencies": dict(component_counter),
        "motif_counts": dict(motif_counter),
        "interpretation_summary": interpretation_summary,
    }


def _normalize_regime_label(value: object) -> str:
    label = str(value or "unknown").strip().lower()
    mapping = {
        "unity_like": "unity",
        "boundary_like": "boundary",
        "fragmentation_like": "fragmentation",
    }
    return mapping.get(label, label)


def _rank_uses_validation(rank_by: str) -> bool:
    return rank_by in {"validated", "adjusted_validated"}


def _simulation_target_distance(target_regime: str, simulation_regime: str) -> float:
    if target_regime == "any":
        return 0.0
    if target_regime == simulation_regime:
        return 0.0
    pair = (target_regime, simulation_regime)
    distances = {
        ("boundary_like", "unity_like"): 0.5,
        ("unity_like", "boundary_like"): 0.5,
        ("boundary_like", "fragmentation_like"): 1.0,
        ("fragmentation_like", "boundary_like"): 1.0,
        ("unity_like", "fragmentation_like"): 1.0,
        ("fragmentation_like", "unity_like"): 1.0,
    }
    return float(distances.get(pair, 1.0))


def compute_regime_escape_scoring(
    *,
    target_regime: str,
    simulation_regime: str,
    validation_score: float,
) -> dict[str, object]:
    score = float(np.clip(validation_score, 0.0, 1.0))
    if target_regime == "any":
        return {
            "simulation_target_match": True,
            "simulation_target_distance": 0.0,
            "regime_escape_bonus": 0.0,
            "regime_failure_penalty": 0.0,
            "adjusted_validation_score": score,
        }

    simulation_target_match = simulation_regime == target_regime
    target_distance = _simulation_target_distance(target_regime=target_regime, simulation_regime=simulation_regime)
    bonus = 0.025 if simulation_target_match else 0.0
    penalty = 0.0
    if target_regime == "boundary_like":
        if simulation_regime == "fragmentation_like":
            penalty = 0.060
        elif simulation_regime == "unity_like":
            penalty = 0.030
    elif target_regime == "unity_like" and simulation_regime == "fragmentation_like":
        penalty = 0.045
    elif target_regime == "fragmentation_like" and simulation_regime == "unity_like":
        penalty = 0.030
    adjusted = float(np.clip(score + bonus - penalty, 0.0, 1.0))
    return {
        "simulation_target_match": bool(simulation_target_match),
        "simulation_target_distance": float(target_distance),
        "regime_escape_bonus": float(bonus),
        "regime_failure_penalty": float(penalty),
        "adjusted_validation_score": adjusted,
    }


def _build_mismatch_diagnosis(
    best_row: dict[str, object],
    best_graph: PhotonicCircuitGraph | None,
    simulation_result: dict[str, object],
) -> dict[str, object]:
    notes: list[str] = []
    types: list[str] = []
    field_metrics = dict(simulation_result.get("field_metrics", {}))
    phase_disorder = float(field_metrics.get("phase_gradient_disorder", 0.0))
    peak_concentration = float(field_metrics.get("peak_concentration", 0.0))
    graph_avg_coupling = float(best_row.get("average_coupling", 0.0))
    graph_avg_loss = float(best_row.get("average_loss", 0.0))
    photonic_norm = _normalize_regime_label(best_row.get("photonic_regime", "unknown"))
    sce_norm = _normalize_regime_label(best_row.get("sce_regime", "unknown"))
    simulation_norm = _normalize_regime_label(simulation_result.get("simulation_regime", "unknown"))

    motif_label = "unknown"
    if best_graph is not None:
        try:
            motif_label = classify_graph_motif(best_graph)
        except Exception:
            motif_label = "unknown"

    if graph_avg_coupling >= 0.75 and phase_disorder >= 0.45:
        types.append("high_coupling_high_phase_disorder")
        notes.append("High graph coupling but high field phase disorder indicates coherence loss after graph-to-field projection.")
    if graph_avg_loss <= 0.15 and simulation_norm == "fragmentation":
        types.append("low_loss_fragmented_field")
        notes.append("Low graph loss with fragmented simulated field suggests phase-driven disorder dominates over attenuation.")
    if motif_label == "hub_like" and peak_concentration >= 0.01 and phase_disorder >= 0.40:
        types.append("hub_concentrated_phase_divergent")
        notes.append("Hub-like topology creates concentrated yet phase-divergent source superposition in field simulation.")
    if photonic_norm == "boundary" and simulation_norm == "fragmentation":
        types.append("boundary_vs_fragmented")
        notes.append("Topology-level boundary-like classification diverges from fragmentation-like optical field behavior.")
    if sce_norm == "boundary" and simulation_norm == "fragmentation":
        types.append("sce_boundary_vs_sim_fragmented")
        notes.append("SCE boundary prediction disagrees with fragmentation-like simulation regime.")
    if simulation_norm != "unknown" and (photonic_norm != simulation_norm or sce_norm != simulation_norm):
        types.append("regime_mismatch_general")
        notes.append("Regime mismatch detected between graph-level inference and field-level simulation.")

    if not notes:
        types.append("none")
        notes.append("No strong graph-vs-field mismatch rule was triggered.")

    return {
        "graph_regime": str(best_row.get("photonic_regime", "unknown")),
        "sce_regime": str(best_row.get("sce_regime", "unknown")),
        "simulation_regime": str(simulation_result.get("simulation_regime", "unknown")),
        "graph_motif": motif_label,
        "types": types,
        "notes": notes,
    }


def run_search(
    num_circuits: int = 200,
    seed: int = 6060,
    sce_mode: str = "system",
    adapter_profile: str = "default",
    target_regime: str = "any",
    generator_bias: str = "random",
    motif_type: str = "hub_like",
    rank_by: str = "photonic",
    translation_profile: str = "coherence_preserving",
    learned_priors: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    if target_regime not in VALID_TARGET_REGIMES:
        raise ValueError(f"Unsupported target_regime: {target_regime}")
    if generator_bias not in VALID_GENERATOR_BIASES:
        raise ValueError(f"Unsupported generator_bias: {generator_bias}")
    if motif_type not in VALID_MOTIF_TYPES and motif_type != MOTIF_TYPE_ALL:
        raise ValueError(f"Unsupported motif_type: {motif_type}")
    if rank_by not in VALID_RANK_BY:
        raise ValueError(f"Unsupported rank_by: {rank_by}")

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    motif_sampling_probabilities: np.ndarray | None = None
    if motif_type == MOTIF_TYPE_ALL and generator_bias == "simulation_aligned":
        motif_sampling_probabilities = _motif_sampling_probabilities(learned_priors)

    for idx in range(num_circuits):
        circuit_id = f"c{idx:04d}"
        selected_motif_type = motif_type
        if motif_type == MOTIF_TYPE_ALL:
            if motif_sampling_probabilities is not None:
                selected_motif_type = str(rng.choice(MOTIF_TYPE_SEQUENCE, p=motif_sampling_probabilities))
            else:
                selected_motif_type = str(rng.choice(MOTIF_TYPE_SEQUENCE))
        circuit = generate_random_circuit(
            rng,
            circuit_id=circuit_id,
            generator_bias=generator_bias,
            target_regime=target_regime,
            motif_type=selected_motif_type,
            learned_priors=learned_priors,
        )
        metrics = compute_circuit_metrics(circuit)
        feature_map = circuit_metrics_to_feature_map(metrics)
        feature_map["case_name"] = circuit_id
        feature_map["target"] = circuit_id
        feature_map["sce_mode"] = sce_mode
        feature_map["adapter_profile"] = adapter_profile

        analysis = analyze_features(feature_map, mode=sce_mode, profile=adapter_profile, debug=True)
        predictor = dict(analysis.get("predictor_input_dict", {}))
        sce_confidence = float(analysis.get("metrics", {}).get("confidence", 0.0))
        photonic_confidence = float(analysis.get("photonic_confidence", 0.0))
        combined_confidence = 0.5 * (sce_confidence + photonic_confidence)
        simulation_regime = "not_run"
        simulation_confidence = 0.0
        validation_score = 0.0
        simulation_target_match = False
        simulation_target_distance = 1.0
        regime_escape_bonus = 0.0
        regime_failure_penalty = 0.0
        adjusted_validation_score = 0.0
        mismatch_diagnosis_summary = ""
        mismatch_types = ""
        graph_motif = "unknown"
        if _rank_uses_validation(rank_by):
            simulation_result = simulate_and_classify_from_circuit(
                circuit,
                translation_profile=translation_profile,
            )
            simulation_regime = str(simulation_result.get("simulation_regime", "unknown"))
            simulation_confidence = float(simulation_result.get("simulation_confidence", 0.0))
            validation = compare_predictions(
                photonic_result={
                    "photonic_regime": str(analysis.get("photonic_regime", "boundary_like")),
                    "photonic_confidence": photonic_confidence,
                },
                sce_result={
                    "sce_regime": str(analysis.get("regime", "unknown")),
                    "sce_confidence": sce_confidence,
                },
                simulation_result=simulation_result,
            )
            validation_score = float(validation.get("validation_score", 0.0))
            regime_escape = compute_regime_escape_scoring(
                target_regime=target_regime,
                simulation_regime=simulation_regime,
                validation_score=validation_score,
            )
            simulation_target_match = bool(regime_escape["simulation_target_match"])
            simulation_target_distance = float(regime_escape["simulation_target_distance"])
            regime_escape_bonus = float(regime_escape["regime_escape_bonus"])
            regime_failure_penalty = float(regime_escape["regime_failure_penalty"])
            adjusted_validation_score = float(regime_escape["adjusted_validation_score"])
            mismatch = _build_mismatch_diagnosis(
                best_row={
                    "photonic_regime": str(analysis.get("photonic_regime", "unknown")),
                    "sce_regime": str(analysis.get("regime", "unknown")),
                    "average_coupling": float(metrics.average_coupling),
                    "average_loss": float(metrics.average_loss),
                },
                best_graph=circuit,
                simulation_result=simulation_result,
            )
            mismatch_diagnosis_summary = " | ".join([str(item) for item in mismatch.get("notes", [])])
            mismatch_types = ",".join([str(item) for item in mismatch.get("types", [])])
            graph_motif = str(mismatch.get("graph_motif", "unknown"))
        else:
            regime_escape = compute_regime_escape_scoring(
                target_regime=target_regime,
                simulation_regime=simulation_regime,
                validation_score=validation_score,
            )
            simulation_target_match = bool(regime_escape["simulation_target_match"])
            simulation_target_distance = float(regime_escape["simulation_target_distance"])
            regime_escape_bonus = float(regime_escape["regime_escape_bonus"])
            regime_failure_penalty = float(regime_escape["regime_failure_penalty"])
            adjusted_validation_score = float(regime_escape["adjusted_validation_score"])

        rows.append(
            {
                "circuit_id": circuit_id,
                "seed": seed,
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
                "sce_regime": str(analysis.get("regime", "unknown")),
                "sce_behavior": str(analysis.get("metrics", {}).get("behavior", "unknown")),
                "sce_confidence": sce_confidence,
                "photonic_regime": str(analysis.get("photonic_regime", "boundary_like")),
                "photonic_confidence": photonic_confidence,
                "photonic_policy_reason": str(analysis.get("photonic_policy_reason", "")),
                "combined_confidence": combined_confidence,
                "validation_score": validation_score,
                "simulation_target_match": simulation_target_match,
                "simulation_target_distance": simulation_target_distance,
                "regime_escape_bonus": regime_escape_bonus,
                "regime_failure_penalty": regime_failure_penalty,
                "adjusted_validation_score": adjusted_validation_score,
                "simulation_regime": simulation_regime,
                "simulation_confidence": simulation_confidence,
                "mismatch_diagnosis_summary": mismatch_diagnosis_summary,
                "mismatch_types": mismatch_types,
                "graph_motif": graph_motif,
                "translation_profile": translation_profile,
                "sce_input_faces": int(predictor.get("faces", 0)),
                "sce_input_geometry": str(predictor.get("geometry", "")),
                "sce_input_mutation": float(predictor.get("mutation", 0.0)),
                "sce_input_expansion": float(predictor.get("expansion", 0.0)),
                "sce_input_collapse": float(predictor.get("collapse", 0.0)),
                "sce_input_noise": float(predictor.get("noise", 0.0)),
                "circuit_graph_json": json.dumps(_serialize_circuit_graph(circuit), separators=(",", ":")),
                "target_regime": target_regime,
                "generator_bias": generator_bias,
                "motif_type": selected_motif_type,
                "rank_by": rank_by,
            }
        )

    if rank_by == "combined":
        score_key = "combined_confidence"
    elif rank_by == "adjusted_validated":
        score_key = "adjusted_validation_score"
    elif rank_by == "validated":
        score_key = "validation_score"
    else:
        score_key = "photonic_confidence"

    if target_regime == "any":
        rows.sort(
            key=lambda row: (
                float(row[score_key]),
                float(row["photonic_confidence"]),
                float(row["combined_confidence"]),
                float(row["sce_confidence"]),
            ),
            reverse=True,
        )
    else:
        rows.sort(
            key=lambda row: (
                1 if str(row["photonic_regime"]) == target_regime else 0,
                float(row[score_key]),
                float(row["photonic_confidence"]),
                float(row["combined_confidence"]),
                float(row["sce_confidence"]),
            ),
            reverse=True,
        )

    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
        row["is_top_10"] = "True" if rank <= 10 else "False"
        row["target_match"] = "True" if (target_regime != "any" and str(row["photonic_regime"]) == target_regime) else "False"
    return rows


def _build_validated_diagnostics(rows: list[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {
            "top_10_by_validation_score": [],
            "count_by_simulation_regime": {},
            "count_by_mismatch_type": {},
            "average_validation_score_by_motif_type": {},
        }

    sorted_rows = sorted(
        rows,
        key=lambda row: (
            float(row.get("validation_score", 0.0)),
            float(row.get("photonic_confidence", 0.0)),
            float(row.get("combined_confidence", 0.0)),
        ),
        reverse=True,
    )

    top_10 = []
    for row in sorted_rows[:10]:
        top_10.append(
            {
                "circuit_id": str(row.get("circuit_id", "")),
                "photonic_regime": str(row.get("photonic_regime", "unknown")),
                "photonic_confidence": float(row.get("photonic_confidence", 0.0)),
                "sce_regime": str(row.get("sce_regime", "unknown")),
                "sce_confidence": float(row.get("sce_confidence", 0.0)),
                "simulation_regime": str(row.get("simulation_regime", "unknown")),
                "simulation_confidence": float(row.get("simulation_confidence", 0.0)),
                "validation_score": float(row.get("validation_score", 0.0)),
                "mismatch_diagnosis_summary": str(row.get("mismatch_diagnosis_summary", "")),
                "component_count": int(row.get("component_count", 0)),
                "connection_count": int(row.get("connection_count", 0)),
                "edge_density": float(row.get("edge_density", 0.0)),
            }
        )

    by_simulation_regime: Counter[str] = Counter()
    by_mismatch_type: Counter[str] = Counter()
    by_motif_scores: dict[str, list[float]] = {}
    for row in rows:
        by_simulation_regime[str(row.get("simulation_regime", "unknown"))] += 1
        mismatch_types = [item.strip() for item in str(row.get("mismatch_types", "")).split(",") if item.strip()]
        if not mismatch_types:
            mismatch_types = ["none"]
        for label in mismatch_types:
            by_mismatch_type[label] += 1
        motif_label = str(row.get("motif_type", "unknown"))
        by_motif_scores.setdefault(motif_label, []).append(float(row.get("validation_score", 0.0)))

    avg_validation_by_motif = {
        key: float(np.mean(values))
        for key, values in sorted(by_motif_scores.items())
        if values
    }

    return {
        "top_10_by_validation_score": top_10,
        "count_by_simulation_regime": dict(by_simulation_regime),
        "count_by_mismatch_type": dict(by_mismatch_type),
        "average_validation_score_by_motif_type": avg_validation_by_motif,
    }


def _primary_score_for_rank_by(row: dict[str, object], rank_by: str) -> float:
    if rank_by == "adjusted_validated":
        return float(row.get("adjusted_validation_score", row.get("validation_score", 0.0)))
    if rank_by == "validated":
        return float(row.get("validation_score", 0.0))
    if rank_by == "combined":
        return float(row.get("combined_confidence", 0.0))
    return float(row.get("photonic_confidence", 0.0))


def _count_rows_by_label(rows: list[dict[str, object]], key: str, default_label: str = "unknown") -> dict[str, int]:
    counter: Counter[str] = Counter()
    for row in rows:
        label = str(row.get(key, default_label)).strip() or default_label
        counter[label] += 1
    return dict(sorted(counter.items()))


def _count_mismatch_types(rows: list[dict[str, object]]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for row in rows:
        labels = [item.strip() for item in str(row.get("mismatch_types", "")).split(",") if item.strip()]
        if not labels:
            labels = ["none"]
        for label in labels:
            counter[label] += 1
    return dict(sorted(counter.items()))


def summarize_count_delta(
    baseline_counts: dict[str, int],
    learned_counts: dict[str, int],
    *,
    top_n: int = 5,
) -> list[str]:
    labels = sorted(set(baseline_counts.keys()) | set(learned_counts.keys()))
    deltas: list[tuple[str, int, int, int]] = []
    for label in labels:
        baseline_value = int(baseline_counts.get(label, 0))
        learned_value = int(learned_counts.get(label, 0))
        deltas.append((label, baseline_value, learned_value, learned_value - baseline_value))
    deltas.sort(key=lambda item: (abs(item[3]), item[0]), reverse=True)
    return [
        f"{label}: {baseline_value} -> {learned_value} (delta {delta:+d})"
        for label, baseline_value, learned_value, delta in deltas[: max(0, top_n)]
    ]


def summarize_motif_shift(
    baseline_counts: dict[str, int],
    learned_counts: dict[str, int],
) -> tuple[dict[str, dict[str, float | int]], str]:
    labels = sorted(set(baseline_counts.keys()) | set(learned_counts.keys()))
    baseline_total = max(1, int(sum(int(value) for value in baseline_counts.values())))
    learned_total = max(1, int(sum(int(value) for value in learned_counts.values())))
    shifts: dict[str, dict[str, float | int]] = {}
    for label in labels:
        baseline_value = int(baseline_counts.get(label, 0))
        learned_value = int(learned_counts.get(label, 0))
        baseline_ratio = float(baseline_value / baseline_total)
        learned_ratio = float(learned_value / learned_total)
        shifts[label] = {
            "baseline_count": baseline_value,
            "learned_count": learned_value,
            "baseline_ratio": baseline_ratio,
            "learned_ratio": learned_ratio,
            "delta_ratio": learned_ratio - baseline_ratio,
        }

    if not shifts:
        return {}, "No motif shift available."
    largest_label, largest_values = max(
        shifts.items(),
        key=lambda item: abs(float(dict(item[1]).get("delta_ratio", 0.0))),
    )
    summary = (
        f"largest shift: {largest_label} "
        f"{float(largest_values['baseline_ratio']):.3f} -> {float(largest_values['learned_ratio']):.3f} "
        f"(delta {float(largest_values['delta_ratio']):+.3f})"
    )
    return shifts, summary


def build_learned_priors_comparison(
    baseline_rows: list[dict[str, object]],
    learned_rows: list[dict[str, object]],
    *,
    rank_by: str,
) -> dict[str, object]:
    baseline_best = baseline_rows[0] if baseline_rows else {}
    learned_best = learned_rows[0] if learned_rows else {}
    baseline_best_validation_score = float(baseline_best.get("validation_score", 0.0))
    learned_best_validation_score = float(learned_best.get("validation_score", 0.0))
    baseline_avg_validation_score = (
        float(np.mean([float(row.get("validation_score", 0.0)) for row in baseline_rows]))
        if baseline_rows
        else 0.0
    )
    learned_avg_validation_score = (
        float(np.mean([float(row.get("validation_score", 0.0)) for row in learned_rows]))
        if learned_rows
        else 0.0
    )
    baseline_best_adjusted_validation_score = float(
        baseline_best.get("adjusted_validation_score", baseline_best_validation_score)
    )
    learned_best_adjusted_validation_score = float(
        learned_best.get("adjusted_validation_score", learned_best_validation_score)
    )
    baseline_avg_adjusted_validation_score = (
        float(np.mean([float(row.get("adjusted_validation_score", row.get("validation_score", 0.0))) for row in baseline_rows]))
        if baseline_rows
        else 0.0
    )
    learned_avg_adjusted_validation_score = (
        float(np.mean([float(row.get("adjusted_validation_score", row.get("validation_score", 0.0))) for row in learned_rows]))
        if learned_rows
        else 0.0
    )

    baseline_simulation_regime_counts = _count_rows_by_label(baseline_rows, key="simulation_regime")
    learned_simulation_regime_counts = _count_rows_by_label(learned_rows, key="simulation_regime")
    baseline_simulation_target_match_count = sum(
        1 for row in baseline_rows if str(row.get("simulation_target_match", "False")).lower() == "true"
    )
    learned_simulation_target_match_count = sum(
        1 for row in learned_rows if str(row.get("simulation_target_match", "False")).lower() == "true"
    )
    baseline_mismatch_counts = _count_mismatch_types(baseline_rows)
    learned_mismatch_counts = _count_mismatch_types(learned_rows)
    baseline_motif_counts = _count_rows_by_label(baseline_rows, key="motif_type")
    learned_motif_counts = _count_rows_by_label(learned_rows, key="motif_type")
    motif_distribution_shift, motif_shift_summary = summarize_motif_shift(
        baseline_counts=baseline_motif_counts,
        learned_counts=learned_motif_counts,
    )
    mismatch_delta_summary = summarize_count_delta(
        baseline_counts=baseline_mismatch_counts,
        learned_counts=learned_mismatch_counts,
        top_n=5,
    )

    comparison = {
        "baseline_best_validation_score": baseline_best_validation_score,
        "learned_best_validation_score": learned_best_validation_score,
        "delta_best_validation_score": learned_best_validation_score - baseline_best_validation_score,
        "baseline_avg_validation_score": baseline_avg_validation_score,
        "learned_avg_validation_score": learned_avg_validation_score,
        "delta_avg_validation_score": learned_avg_validation_score - baseline_avg_validation_score,
        "baseline_best_circuit_id": str(baseline_best.get("circuit_id", "n/a")),
        "learned_best_circuit_id": str(learned_best.get("circuit_id", "n/a")),
        "baseline_simulation_regime_counts": baseline_simulation_regime_counts,
        "learned_simulation_regime_counts": learned_simulation_regime_counts,
        "baseline_mismatch_counts": baseline_mismatch_counts,
        "learned_mismatch_counts": learned_mismatch_counts,
        "baseline_motif_distribution": baseline_motif_counts,
        "learned_motif_distribution": learned_motif_counts,
        "motif_distribution_shift": motif_distribution_shift,
        "mismatch_reduction_summary": mismatch_delta_summary,
        "motif_shift_summary": motif_shift_summary,
    }
    if rank_by == "adjusted_validated":
        comparison.update(
            {
                "baseline_best_adjusted_validation_score": baseline_best_adjusted_validation_score,
                "learned_best_adjusted_validation_score": learned_best_adjusted_validation_score,
                "delta_best_adjusted_validation_score": learned_best_adjusted_validation_score
                - baseline_best_adjusted_validation_score,
                "baseline_avg_adjusted_validation_score": baseline_avg_adjusted_validation_score,
                "learned_avg_adjusted_validation_score": learned_avg_adjusted_validation_score,
                "delta_avg_adjusted_validation_score": learned_avg_adjusted_validation_score
                - baseline_avg_adjusted_validation_score,
                "baseline_simulation_target_match_count": int(baseline_simulation_target_match_count),
                "learned_simulation_target_match_count": int(learned_simulation_target_match_count),
                "delta_simulation_target_match_count": int(
                    learned_simulation_target_match_count - baseline_simulation_target_match_count
                ),
            }
        )
    return comparison


def _build_report(
    rows: list[dict[str, object]],
    num_circuits: int,
    seed: int,
    sce_mode: str,
    rank_by: str,
    output_csv: Path,
    target_regime: str,
    generator_bias: str,
    motif_type: str,
    visualization_paths: Sequence[Path],
    motif_summary: dict[str, object],
    motif_summary_path: Path,
    gds_export_summary: dict[str, object],
    validation_summary: dict[str, object],
    validation_summary_path: Path,
    validated_diagnostics: dict[str, object] | None = None,
    validated_diagnostics_path: Path | None = None,
    simulation_aligned_summary: dict[str, object] | None = None,
    translation_profile_summary: dict[str, object] | None = None,
    learned_generation_priors_summary: dict[str, object] | None = None,
    learned_priors_comparison: dict[str, object] | None = None,
    learned_priors_comparison_path: Path | None = None,
) -> str:
    if not rows:
        return "# Circuit Topology Search Report\n\nNo rows produced.\n"

    top_10 = rows[:10]
    best = rows[0]
    matching_rows = [row for row in rows if str(row.get("photonic_regime")) == target_regime] if target_regime != "any" else rows[:]
    matching_top_10 = matching_rows[:10]

    lines = [
        "# Circuit Topology Search Report",
        "",
        f"- Num circuits: `{num_circuits}`",
        f"- Seed: `{seed}`",
        f"- SCE mode: `{sce_mode}`",
        f"- Ranking mode: `{rank_by}`",
        f"- Target regime: `{target_regime}`",
        f"- Generator bias: `{generator_bias}`",
        f"- Motif type: `{motif_type}`",
        f"- CSV: `{output_csv.as_posix()}`",
        "",
        "## Target Summary",
    ]
    if target_regime == "any":
        lines.append("- Target matching disabled (`any`).")
    else:
        lines.append(f"- Matches found: `{len(matching_rows)}`")

    lines.extend(
        [
            "",
        "## Best Topology Summary",
        f"- circuit_id: `{best['circuit_id']}`",
        f"- rank: `{best['rank']}`",
        f"- photonic_regime/confidence: `{best['photonic_regime']}` / `{float(best['photonic_confidence']):.4f}`",
        f"- sce_regime/confidence: `{best['sce_regime']}` / `{float(best['sce_confidence']):.4f}`",
        f"- combined_confidence: `{float(best['combined_confidence']):.4f}`",
        f"- validation_score: `{float(best.get('validation_score', 0.0)):.4f}`",
        f"- component_count: `{best['component_count']}`",
        f"- connection_count: `{best['connection_count']}`",
        f"- edge_density: `{float(best['edge_density']):.4f}`",
        "",
        ]
    )

    if target_regime != "any" and matching_rows:
        best_match = matching_rows[0]
        lines.extend(
            [
                "## Best Matching Topology",
                f"- circuit_id: `{best_match['circuit_id']}`",
                f"- global_rank: `{best_match['rank']}`",
                f"- photonic_regime/confidence: `{best_match['photonic_regime']}` / `{float(best_match['photonic_confidence']):.4f}`",
                f"- sce_regime/confidence: `{best_match['sce_regime']}` / `{float(best_match['sce_confidence']):.4f}`",
                f"- combined_confidence: `{float(best_match['combined_confidence']):.4f}`",
                "",
                "## Top 10 Matching Topologies",
                "",
                "| rank | global_rank | circuit_id | photonic_conf | sce_conf | combined | components | edges |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for local_rank, row in enumerate(matching_top_10, start=1):
            lines.append(
                f"| {local_rank} | {row['rank']} | {row['circuit_id']} | {float(row['photonic_confidence']):.4f} | "
                f"{float(row['sce_confidence']):.4f} | {float(row['combined_confidence']):.4f} | "
                f"{row['component_count']} | {row['connection_count']} |"
            )
    else:
        if target_regime != "any":
            lines.extend(
                [
                    "## Matching Results",
                    f"No rows matched target regime `{target_regime}`. Showing top 10 overall.",
                    "",
                ]
            )

    lines.extend(
        [
            "## Top 10 Overall",
        "",
        "| rank | circuit_id | photonic_regime | photonic_conf | sce_regime | sce_conf | combined | components | edges |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in top_10:
        lines.append(
            f"| {row['rank']} | {row['circuit_id']} | {row['photonic_regime']} | {float(row['photonic_confidence']):.4f} | "
            f"{row['sce_regime']} | {float(row['sce_confidence']):.4f} | {float(row['combined_confidence']):.4f} | "
            f"{row['component_count']} | {row['connection_count']} |"
        )
    avg_validation_score = float(np.mean([float(row.get("validation_score", 0.0)) for row in rows])) if rows else 0.0
    max_validation_score = float(np.max([float(row.get("validation_score", 0.0)) for row in rows])) if rows else 0.0
    avg_adjusted_validation_score = (
        float(np.mean([float(row.get("adjusted_validation_score", row.get("validation_score", 0.0))) for row in rows]))
        if rows
        else 0.0
    )
    max_adjusted_validation_score = (
        float(np.max([float(row.get("adjusted_validation_score", row.get("validation_score", 0.0))) for row in rows]))
        if rows
        else 0.0
    )
    simulation_target_match_count = sum(
        1 for row in rows if str(row.get("simulation_target_match", "False")).lower() == "true"
    )
    simulation_regime_counts = _count_rows_by_label(rows, key="simulation_regime")
    dominant_simulation_regime, dominant_count = ("unknown", 0)
    if simulation_regime_counts:
        dominant_simulation_regime, dominant_count = max(
            simulation_regime_counts.items(),
            key=lambda item: (int(item[1]), item[0]),
        )
    lines.extend(
        [
            "",
            "## Validation Score Stats",
            f"- average validation score: `{avg_validation_score:.4f}`",
            f"- max validation score: `{max_validation_score:.4f}`",
        ]
    )
    lines.extend(
        [
            "",
            "## Regime Escape Scoring",
            f"- target regime: `{target_regime}`",
            f"- best raw validation score: `{max_validation_score:.4f}`",
            f"- best adjusted validation score: `{max_adjusted_validation_score:.4f}`",
            f"- average raw validation score: `{avg_validation_score:.4f}`",
            f"- average adjusted validation score: `{avg_adjusted_validation_score:.4f}`",
            f"- simulation target match count: `{simulation_target_match_count}`",
            f"- dominant simulation regime count: `{dominant_simulation_regime}` / `{dominant_count}`",
        ]
    )
    if target_regime == "any":
        lines.append("- interpretation: target regime is unconstrained (`any`), so adjusted scores follow raw validation scores.")
    else:
        delta_adjusted = avg_adjusted_validation_score - avg_validation_score
        lines.append(
            f"- interpretation: adjusted scoring {'improves' if delta_adjusted >= 0.0 else 'reduces'} average confidence by `{delta_adjusted:+.4f}` while enforcing simulation-regime pressure."
        )
    lines.extend(["", "## Visualization Files"])
    if visualization_paths:
        for path in visualization_paths:
            lines.append(f"- `{path.as_posix()}`")
    else:
        lines.append("- none")

    lines.extend(["", "## Topology Motif Analysis"])
    lines.append(f"- Motif summary JSON: `{motif_summary_path.as_posix()}`")
    selected_motif_distribution = _count_rows_by_label(rows, key="motif_type")
    lines.append(f"- selected motif distribution: `{json.dumps(selected_motif_distribution, sort_keys=True)}`")
    if learned_generation_priors_summary is not None:
        top_preferences = list(learned_generation_priors_summary.get("top_motif_preferences", []))
        if top_preferences:
            preference_text = ", ".join(
                [
                    f"{str(item.get('motif_type', 'unknown'))}={float(item.get('score', 0.0)):.3f}"
                    for item in top_preferences
                ]
            )
            lines.append(f"- top motif preferences from learned priors: `{preference_text}`")
    averages = dict(motif_summary.get("averages", {}))
    if averages:
        lines.append(f"- average component_count: `{float(averages.get('component_count', 0.0)):.3f}`")
        lines.append(f"- average connection_count: `{float(averages.get('connection_count', 0.0)):.3f}`")
        lines.append(f"- average edge_density: `{float(averages.get('edge_density', 0.0)):.3f}`")
        lines.append(f"- average detector_count: `{float(averages.get('detector_count', 0.0)):.3f}`")
        lines.append(f"- average resonator_count: `{float(averages.get('resonator_count', 0.0)):.3f}`")
        lines.append(f"- average phase_shifter_count: `{float(averages.get('phase_shifter_count', 0.0)):.3f}`")
        lines.append(f"- average_loss: `{float(averages.get('average_loss', 0.0)):.4f}`")
        lines.append(f"- average_coupling: `{float(averages.get('average_coupling', 0.0)):.4f}`")
        lines.append(f"- average_phase_shift: `{float(averages.get('average_phase_shift', 0.0)):.4f}`")
        lines.append(f"- phase_variance: `{float(averages.get('phase_variance', 0.0)):.4f}`")

    lines.extend(["", "### Component Frequencies"])
    component_frequencies = dict(motif_summary.get("component_type_frequencies", {}))
    if component_frequencies:
        for key, value in sorted(component_frequencies.items()):
            lines.append(f"- `{key}`: {value}")
    else:
        lines.append("- none")

    lines.extend(["", "### Motif Counts"])
    motif_counts = dict(motif_summary.get("motif_counts", {}))
    if motif_counts:
        for key, value in sorted(motif_counts.items()):
            lines.append(f"- `{key}`: {value}")
    else:
        lines.append("- none")

    lines.extend(["", "### Interpretation Summary"])
    interpretations = list(motif_summary.get("interpretation_summary", []))
    if interpretations:
        for line in interpretations:
            lines.append(f"- {line}")
    else:
        lines.append("- none")

    lines.extend(["", "## GDS Export"])
    lines.append(f"- export attempted: `{bool(gds_export_summary.get('attempted', False))}`")
    lines.append(f"- gdsfactory available: `{bool(gds_export_summary.get('available', False))}`")
    lines.append(f"- output path: `{gds_export_summary.get('output_path')}`")
    lines.append(f"- export status: `{gds_export_summary.get('status', 'not_attempted')}`")

    lines.extend(["", "## Validation Summary"])
    lines.append(f"- validation JSON: `{validation_summary_path.as_posix()}`")
    lines.append(
        f"- photonic_regime/confidence: `{validation_summary.get('photonic_regime', 'unknown')}` / `{float(validation_summary.get('photonic_confidence', 0.0)):.4f}`"
    )
    lines.append(
        f"- sce_regime/confidence: `{validation_summary.get('sce_regime', 'unknown')}` / `{float(validation_summary.get('sce_confidence', 0.0)):.4f}`"
    )
    lines.append(f"- simulation_regime: `{validation_summary.get('simulation_regime')}`")
    lines.append(f"- confidence_gap: `{float(validation_summary.get('confidence_gap', 0.0)):.4f}`")
    lines.append(f"- validation_score: `{float(validation_summary.get('validation_score', 0.0)):.4f}`")
    lines.append(f"- notes: {validation_summary.get('notes', '')}")
    graph_metrics = dict(validation_summary.get("graph_metrics", {}))
    if graph_metrics:
        lines.append(
            f"- graph_metrics: coupling={float(graph_metrics.get('average_coupling', 0.0)):.4f}, "
            f"loss={float(graph_metrics.get('average_loss', 0.0)):.4f}, "
            f"phase_variance={float(graph_metrics.get('phase_variance', 0.0)):.4f}"
        )
    simulation_metrics = dict(validation_summary.get("simulation_metrics", {}))
    if simulation_metrics:
        lines.append(
            f"- simulation_metrics: phase_gradient_disorder={float(simulation_metrics.get('phase_gradient_disorder', 0.0)):.4f}, "
            f"spectral_entropy={float(simulation_metrics.get('spectral_entropy', 0.0)):.4f}, "
            f"integration_score={float(simulation_metrics.get('integration_score', 0.0)):.4f}"
        )
    mismatch = dict(validation_summary.get("mismatch_diagnosis", {}))
    mismatch_notes = list(mismatch.get("notes", []))
    if mismatch_notes:
        lines.append(f"- mismatch_diagnosis: {' | '.join([str(item) for item in mismatch_notes])}")

    if simulation_aligned_summary is not None:
        constraints = dict(simulation_aligned_summary.get("constraints_applied", {}))
        baseline = dict(simulation_aligned_summary.get("baseline_motif_guided", {}))
        lines.extend(["", "## Simulation-Aligned Constraints"])
        lines.append(f"- constraints applied: `{json.dumps(constraints, sort_keys=True)}`")
        lines.extend(["", "## Baseline Comparison"])
        lines.append(
            f"- motif_guided baseline best: circuit `{baseline.get('circuit_id', 'n/a')}`, "
            f"score `{float(baseline.get('primary_score', 0.0)):.4f}`, "
            f"validation `{float(baseline.get('validation_score', 0.0)):.4f}`"
        )
        lines.append(
            f"- simulation_aligned best: circuit `{simulation_aligned_summary.get('circuit_id', 'n/a')}`, "
            f"score `{float(simulation_aligned_summary.get('primary_score', 0.0)):.4f}`, "
            f"validation `{float(simulation_aligned_summary.get('validation_score', 0.0)):.4f}`"
        )
        lines.append(
            f"- delta primary score (aligned - baseline): `{float(simulation_aligned_summary.get('delta_primary_score', 0.0)):.4f}`"
        )

    if translation_profile_summary is not None:
        lines.extend(["", "## Translation Profile Comparison"])
        lines.append(f"- active translation_profile: `{translation_profile_summary.get('active_profile', 'unknown')}`")
        lines.append(
            f"- active best validation_score: `{float(translation_profile_summary.get('active_best_validation_score', 0.0)):.4f}`"
        )
        lines.append(
            f"- baseline(default) best validation_score: `{float(translation_profile_summary.get('baseline_best_validation_score', 0.0)):.4f}`"
        )
        lines.append(
            f"- delta best validation_score (active - baseline): `{float(translation_profile_summary.get('delta_best_validation_score', 0.0)):.4f}`"
        )
        lines.append(
            f"- active avg validation_score: `{float(translation_profile_summary.get('active_avg_validation_score', 0.0)):.4f}`"
        )
        lines.append(
            f"- baseline(default) avg validation_score: `{float(translation_profile_summary.get('baseline_avg_validation_score', 0.0)):.4f}`"
        )
        lines.append(
            f"- delta avg validation_score (active - baseline): `{float(translation_profile_summary.get('delta_avg_validation_score', 0.0)):.4f}`"
        )

    if learned_generation_priors_summary is not None:
        lines.extend(["", "## Learned Generation Priors"])
        priors_input_path = learned_generation_priors_summary.get("input_path")
        priors_output_path = learned_generation_priors_summary.get("output_path")
        if priors_input_path is not None:
            lines.append(f"- priors input path: `{priors_input_path}`")
        if priors_output_path is not None:
            lines.append(f"- priors output path: `{priors_output_path}`")
        summary_lines = list(learned_generation_priors_summary.get("summary_lines", []))
        if summary_lines:
            lines.append("- summary:")
            for line in summary_lines:
                lines.append(f"  - {line}")

    if learned_priors_comparison is not None and learned_priors_comparison_path is not None:
        lines.extend(["", "## Learned Priors Comparison"])
        lines.append(f"- comparison JSON: `{learned_priors_comparison_path.as_posix()}`")
        lines.append(
            f"- baseline best validation score: `{float(learned_priors_comparison.get('baseline_best_validation_score', 0.0)):.4f}`"
        )
        lines.append(
            f"- learned-priors best validation score: `{float(learned_priors_comparison.get('learned_best_validation_score', 0.0)):.4f}`"
        )
        lines.append(
            f"- delta best validation score: `{float(learned_priors_comparison.get('delta_best_validation_score', 0.0)):.4f}`"
        )
        lines.append(
            f"- baseline avg validation score: `{float(learned_priors_comparison.get('baseline_avg_validation_score', 0.0)):.4f}`"
        )
        lines.append(
            f"- learned-priors avg validation score: `{float(learned_priors_comparison.get('learned_avg_validation_score', 0.0)):.4f}`"
        )
        lines.append(
            f"- delta avg validation score: `{float(learned_priors_comparison.get('delta_avg_validation_score', 0.0)):.4f}`"
        )
        if "baseline_best_adjusted_validation_score" in learned_priors_comparison:
            lines.append(
                f"- baseline best adjusted validation score: `{float(learned_priors_comparison.get('baseline_best_adjusted_validation_score', 0.0)):.4f}`"
            )
            lines.append(
                f"- learned best adjusted validation score: `{float(learned_priors_comparison.get('learned_best_adjusted_validation_score', 0.0)):.4f}`"
            )
            lines.append(
                f"- delta best adjusted validation score: `{float(learned_priors_comparison.get('delta_best_adjusted_validation_score', 0.0)):.4f}`"
            )
            lines.append(
                f"- baseline avg adjusted validation score: `{float(learned_priors_comparison.get('baseline_avg_adjusted_validation_score', 0.0)):.4f}`"
            )
            lines.append(
                f"- learned avg adjusted validation score: `{float(learned_priors_comparison.get('learned_avg_adjusted_validation_score', 0.0)):.4f}`"
            )
            lines.append(
                f"- delta avg adjusted validation score: `{float(learned_priors_comparison.get('delta_avg_adjusted_validation_score', 0.0)):.4f}`"
            )
            lines.append(
                f"- simulation target match count: baseline `{int(learned_priors_comparison.get('baseline_simulation_target_match_count', 0))}`, "
                f"learned `{int(learned_priors_comparison.get('learned_simulation_target_match_count', 0))}`, "
                f"delta `{int(learned_priors_comparison.get('delta_simulation_target_match_count', 0)):+d}`"
            )
        lines.append(
            f"- best circuit IDs: baseline `{learned_priors_comparison.get('baseline_best_circuit_id', 'n/a')}`, "
            f"learned `{learned_priors_comparison.get('learned_best_circuit_id', 'n/a')}`"
        )
        mismatch_summary = list(learned_priors_comparison.get("mismatch_reduction_summary", []))
        lines.append(f"- mismatch reduction summary: {' | '.join([str(item) for item in mismatch_summary]) if mismatch_summary else 'none'}")
        lines.append(f"- motif shift summary: {learned_priors_comparison.get('motif_shift_summary', 'none')}")
        lines.append(
            f"- baseline motif distribution: `{json.dumps(dict(learned_priors_comparison.get('baseline_motif_distribution', {})), sort_keys=True)}`"
        )
        lines.append(
            f"- learned motif distribution: `{json.dumps(dict(learned_priors_comparison.get('learned_motif_distribution', {})), sort_keys=True)}`"
        )
        lines.append(
            f"- motif shifts: `{json.dumps(dict(learned_priors_comparison.get('motif_distribution_shift', {})), sort_keys=True)}`"
        )
        if learned_generation_priors_summary is not None:
            top_preferences = list(learned_generation_priors_summary.get("top_motif_preferences", []))
            if top_preferences:
                preference_text = ", ".join(
                    [
                        f"{str(item.get('motif_type', 'unknown'))}={float(item.get('score', 0.0)):.3f}"
                        for item in top_preferences
                    ]
                )
                lines.append(f"- top motif preferences from learned priors: `{preference_text}`")

    if validated_diagnostics is not None and validated_diagnostics_path is not None:
        top_validated = list(validated_diagnostics.get("top_10_by_validation_score", []))
        lines.extend(["", "## Validated Ranking Diagnostics"])
        lines.append(f"- diagnostics JSON: `{validated_diagnostics_path.as_posix()}`")
        lines.extend(
            [
                "",
                "### Top 10 by Validation Score",
                "",
                "| rank | circuit_id | photonic (regime/conf) | sce (regime/conf) | simulation (regime/conf) | validation_score | mismatch | components | connections | edge_density |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rank, row in enumerate(top_validated, start=1):
            lines.append(
                f"| {rank} | {row.get('circuit_id')} | {row.get('photonic_regime')}/{float(row.get('photonic_confidence', 0.0)):.3f} | "
                f"{row.get('sce_regime')}/{float(row.get('sce_confidence', 0.0)):.3f} | "
                f"{row.get('simulation_regime')}/{float(row.get('simulation_confidence', 0.0)):.3f} | "
                f"{float(row.get('validation_score', 0.0)):.4f} | {str(row.get('mismatch_diagnosis_summary', '')).replace('|', '/')} | "
                f"{row.get('component_count')} | {row.get('connection_count')} | {float(row.get('edge_density', 0.0)):.4f} |"
            )

        count_by_simulation_regime = dict(validated_diagnostics.get("count_by_simulation_regime", {}))
        count_by_mismatch_type = dict(validated_diagnostics.get("count_by_mismatch_type", {}))
        avg_by_motif = dict(validated_diagnostics.get("average_validation_score_by_motif_type", {}))
        lines.extend(["", "### Aggregate Mismatch Stats"])
        lines.append(f"- count by simulation_regime: `{json.dumps(count_by_simulation_regime, sort_keys=True)}`")
        lines.append(f"- count by mismatch type: `{json.dumps(count_by_mismatch_type, sort_keys=True)}`")
        lines.append(f"- average validation_score by motif type: `{json.dumps(avg_by_motif, sort_keys=True)}`")
    return "\n".join(lines) + "\n"


def run_experiment(
    num_circuits: int = 200,
    seed: int = 6060,
    output_csv: Path = Path("results/circuit_topology_search.csv"),
    sce_mode: str = "system",
    adapter_profile: str = "default",
    target_regime: str = "any",
    generator_bias: str = "random",
    motif_type: str = "hub_like",
    rank_by: str = "photonic",
    translation_profile: str = "coherence_preserving",
    top_n_visualizations: int = 10,
    motif_top_n: int = 10,
    export_gds: bool = False,
    gds_output: Path | None = None,
    learn_priors: bool = False,
    priors_output: Path = Path("results/learned_generation_priors.json"),
    priors_input: Path | None = None,
    compare_learned_priors: bool = False,
) -> list[dict[str, object]]:
    loaded_priors: dict[str, object] | None = None
    learned_generation_priors_summary: dict[str, object] | None = None
    learned_priors_comparison: dict[str, object] | None = None
    learned_priors_comparison_path: Path | None = None
    compare_mode_enabled = compare_learned_priors

    if compare_mode_enabled:
        if not _rank_uses_validation(rank_by) or generator_bias != "simulation_aligned" or not learn_priors:
            raise ValueError(
                "--compare-learned-priors requires --rank-by validated|adjusted_validated, --generator-bias simulation_aligned, and --learn-priors."
            )
        if priors_input is not None:
            raise ValueError("--compare-learned-priors cannot be combined with --priors-input.")

    if priors_input is not None:
        loaded_priors = load_generation_priors(priors_input)
        learned_generation_priors_summary = {
            "input_path": priors_input.as_posix(),
            "output_path": None,
            "summary_lines": summarize_generation_priors(loaded_priors),
            "top_motif_preferences": _top_motif_preferences_from_priors(loaded_priors),
        }

    if compare_mode_enabled:
        baseline_rows = run_search(
            num_circuits=num_circuits,
            seed=seed,
            sce_mode=sce_mode,
            adapter_profile=adapter_profile,
            target_regime=target_regime,
            generator_bias=generator_bias,
            motif_type=motif_type,
            rank_by=rank_by,
            translation_profile=translation_profile,
            learned_priors=None,
        )
        learned_priors = learn_generation_priors(baseline_rows, top_n=25)
        save_generation_priors(learned_priors, priors_output)
        loaded_priors = learned_priors
        learned_generation_priors_summary = {
            "input_path": None,
            "output_path": priors_output.as_posix(),
            "summary_lines": summarize_generation_priors(learned_priors),
            "top_motif_preferences": _top_motif_preferences_from_priors(learned_priors),
        }
        rows = run_search(
            num_circuits=num_circuits,
            seed=seed,
            sce_mode=sce_mode,
            adapter_profile=adapter_profile,
            target_regime=target_regime,
            generator_bias=generator_bias,
            motif_type=motif_type,
            rank_by=rank_by,
            translation_profile=translation_profile,
            learned_priors=learned_priors,
        )
        learned_priors_comparison = build_learned_priors_comparison(
            baseline_rows=baseline_rows,
            learned_rows=rows,
            rank_by=rank_by,
        )
        learned_priors_comparison_path = output_csv.with_name(f"{output_csv.stem}_learned_priors_comparison.json")
        learned_priors_comparison_path.parent.mkdir(parents=True, exist_ok=True)
        learned_priors_comparison_path.write_text(json.dumps(learned_priors_comparison, indent=2), encoding="utf-8")
    else:
        rows = run_search(
            num_circuits=num_circuits,
            seed=seed,
            sce_mode=sce_mode,
            adapter_profile=adapter_profile,
            target_regime=target_regime,
            generator_bias=generator_bias,
            motif_type=motif_type,
            rank_by=rank_by,
            translation_profile=translation_profile,
            learned_priors=loaded_priors,
        )

        if learn_priors:
            if not _rank_uses_validation(rank_by):
                raise ValueError("--learn-priors requires --rank-by validated or adjusted_validated.")
            learned_priors = learn_generation_priors(rows, top_n=25)
            save_generation_priors(learned_priors, priors_output)
            learned_generation_priors_summary = {
                "input_path": priors_input.as_posix() if priors_input is not None else None,
                "output_path": priors_output.as_posix(),
                "summary_lines": summarize_generation_priors(learned_priors),
                "top_motif_preferences": _top_motif_preferences_from_priors(learned_priors),
            }
    visualization_dir = output_csv.with_name(f"{output_csv.stem}_top")
    visualization_paths = save_top_ranked_visualizations(
        rows=rows,
        output_dir=visualization_dir,
        top_n=max(0, top_n_visualizations),
        layout_seed=seed,
    )
    motif_summary = compute_topology_motif_summary(rows, motif_top_n=motif_top_n)
    motif_summary_path = output_csv.with_name(f"{output_csv.stem}_motif_summary.json")
    motif_summary_path.parent.mkdir(parents=True, exist_ok=True)
    motif_summary_path.write_text(json.dumps(motif_summary, indent=2), encoding="utf-8")

    gds_export_summary: dict[str, object] = {
        "attempted": False,
        "available": bool(gdsfactory_adapter.is_available()),
        "output_path": None,
        "status": "not_attempted",
    }
    if export_gds and rows:
        resolved_output = gds_output if gds_output is not None else output_csv.with_name(f"{output_csv.stem}_best.gds")
        gds_export_summary["attempted"] = True
        gds_export_summary["output_path"] = resolved_output.as_posix()
        try:
            best_payload = json.loads(str(rows[0]["circuit_graph_json"]))
            best_graph = _deserialize_circuit_graph(best_payload)
            exported = gdsfactory_adapter.export_graph(best_graph, output_gds=resolved_output)
            if isinstance(exported, dict) and exported.get("available") is False:
                gds_export_summary["available"] = False
                gds_export_summary["status"] = "skipped_missing_gdsfactory"
            else:
                gds_export_summary["available"] = True
                gds_export_summary["status"] = "exported"
        except Exception as exc:
            gds_export_summary["status"] = f"error:{exc}"

    validation_summary_path = output_csv.with_name(f"{output_csv.stem}_validation.json")
    validation_summary_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        best = rows[0]
        best_graph: PhotonicCircuitGraph | None = None
        photonic_result = {
            "photonic_regime": str(best.get("photonic_regime", "unknown")),
            "photonic_confidence": float(best.get("photonic_confidence", 0.0)),
        }
        sce_result = {
            "sce_regime": str(best.get("sce_regime", "unknown")),
            "sce_confidence": float(best.get("sce_confidence", 0.0)),
            "sce_behavior": str(best.get("sce_behavior", "unknown")),
        }
        try:
            best_payload = json.loads(str(best["circuit_graph_json"]))
            best_graph = _deserialize_circuit_graph(best_payload)
            simulation_result = simulate_and_classify_from_circuit(
                best_graph,
                translation_profile=translation_profile,
            )
        except Exception as exc:
            simulation_result = {
                "simulation_regime": str(best.get("photonic_regime", "unknown")),
                "simulation_confidence": float(best.get("photonic_confidence", 0.0)),
            "simulation_metrics": {"error": str(exc)},
            "backend": "fallback_from_best_row",
            "translation_profile": translation_profile,
            }
        validation_summary = compare_predictions(
            photonic_result=photonic_result,
            sce_result=sce_result,
            simulation_result=simulation_result,
        )
        validation_summary["graph_metrics"] = {
            "component_count": int(best.get("component_count", 0)),
            "connection_count": int(best.get("connection_count", 0)),
            "edge_density": float(best.get("edge_density", 0.0)),
            "average_loss": float(best.get("average_loss", 0.0)),
            "average_coupling": float(best.get("average_coupling", 0.0)),
            "phase_variance": float(best.get("phase_variance", 0.0)),
        }
        validation_summary["source_count"] = int(simulation_result.get("source_count", 0))
        validation_summary["generated_sources"] = list(simulation_result.get("generated_sources", []))
        validation_summary["field_metrics"] = dict(simulation_result.get("field_metrics", {}))
        validation_summary["simulation_metrics"] = dict(simulation_result.get("simulation_metrics", {}))
        validation_summary["graph_to_field_mapping_notes"] = list(
            simulation_result.get("graph_to_field_mapping_notes", [])
        )
        validation_summary["mismatch_diagnosis"] = _build_mismatch_diagnosis(
            best_row=best,
            best_graph=best_graph,
            simulation_result=simulation_result,
        )
    else:
        validation_summary = compare_predictions(
            photonic_result={"photonic_regime": "unknown", "photonic_confidence": 0.0},
            sce_result={"sce_regime": "unknown", "sce_confidence": 0.0},
            simulation_result=None,
        )
        validation_summary["graph_metrics"] = {}
        validation_summary["source_count"] = 0
        validation_summary["generated_sources"] = []
        validation_summary["field_metrics"] = {}
        validation_summary["simulation_metrics"] = {}
        validation_summary["graph_to_field_mapping_notes"] = []
        validation_summary["mismatch_diagnosis"] = {"notes": ["No best topology available for diagnosis."]}
    validation_summary_path.write_text(json.dumps(validation_summary, indent=2), encoding="utf-8")

    validated_diagnostics_path = output_csv.with_name(f"{output_csv.stem}_validated_diagnostics.json")
    validated_diagnostics: dict[str, object] | None = None
    if _rank_uses_validation(rank_by):
        validated_diagnostics = _build_validated_diagnostics(rows)
        validated_diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        validated_diagnostics_path.write_text(json.dumps(validated_diagnostics, indent=2), encoding="utf-8")

    simulation_aligned_summary: dict[str, object] | None = None
    if generator_bias == "simulation_aligned" and rows:
        baseline_rows = run_search(
            num_circuits=num_circuits,
            seed=seed,
            sce_mode=sce_mode,
            adapter_profile=adapter_profile,
            target_regime=target_regime,
            generator_bias="motif_guided",
            motif_type=motif_type,
            rank_by=rank_by,
            translation_profile=translation_profile,
        )
        aligned_best = rows[0]
        baseline_best = baseline_rows[0] if baseline_rows else {}
        constraints_applied = _simulation_aligned_constraints()
        if loaded_priors is not None:
            controls = resolve_simulation_aligned_prior_controls(loaded_priors, motif_type=motif_type)
            constraints_applied = {
                **constraints_applied,
                "learned_priors": {
                    "edge_density_scaling": float(controls.get("edge_density_scaling", 0.80)),
                    "hub_backlink_probability": float(controls.get("hub_backlink_probability", 0.20)),
                    "motif_preference_score": float(controls.get("motif_preference_score", 0.0)),
                    "mismatch_penalty_strength": float(controls.get("mismatch_penalty_strength", 0.0)),
                },
            }
        simulation_aligned_summary = {
            "constraints_applied": constraints_applied,
            "circuit_id": str(aligned_best.get("circuit_id", "n/a")),
            "primary_score": _primary_score_for_rank_by(aligned_best, rank_by=rank_by),
            "validation_score": float(aligned_best.get("validation_score", 0.0)),
            "baseline_motif_guided": {
                "circuit_id": str(baseline_best.get("circuit_id", "n/a")),
                "primary_score": _primary_score_for_rank_by(baseline_best, rank_by=rank_by) if baseline_best else 0.0,
                "validation_score": float(baseline_best.get("validation_score", 0.0)) if baseline_best else 0.0,
            },
            "delta_primary_score": _primary_score_for_rank_by(aligned_best, rank_by=rank_by)
            - (_primary_score_for_rank_by(baseline_best, rank_by=rank_by) if baseline_best else 0.0),
        }

    translation_profile_summary: dict[str, object] | None = None
    if _rank_uses_validation(rank_by) and rows and str(translation_profile).strip().lower() == "coherence_preserving":
        baseline_default_rows = run_search(
            num_circuits=num_circuits,
            seed=seed,
            sce_mode=sce_mode,
            adapter_profile=adapter_profile,
            target_regime=target_regime,
            generator_bias=generator_bias,
            motif_type=motif_type,
            rank_by=rank_by,
            translation_profile="default",
            learned_priors=loaded_priors,
        )
        active_best_validation = float(np.max([float(item.get("validation_score", 0.0)) for item in rows])) if rows else 0.0
        baseline_best_validation = (
            float(np.max([float(item.get("validation_score", 0.0)) for item in baseline_default_rows]))
            if baseline_default_rows
            else 0.0
        )
        active_avg_validation = float(np.mean([float(item.get("validation_score", 0.0)) for item in rows])) if rows else 0.0
        baseline_avg_validation = (
            float(np.mean([float(item.get("validation_score", 0.0)) for item in baseline_default_rows]))
            if baseline_default_rows
            else 0.0
        )
        translation_profile_summary = {
            "active_profile": "coherence_preserving",
            "baseline_profile": "default",
            "active_best_validation_score": active_best_validation,
            "baseline_best_validation_score": baseline_best_validation,
            "delta_best_validation_score": active_best_validation - baseline_best_validation,
            "active_avg_validation_score": active_avg_validation,
            "baseline_avg_validation_score": baseline_avg_validation,
            "delta_avg_validation_score": active_avg_validation - baseline_avg_validation,
        }

    csv_rows: list[dict[str, object]] = []
    for row in rows:
        csv_row = dict(row)
        csv_row.pop("circuit_graph_json", None)
        csv_rows.append(csv_row)
    write_csv_rows(output_csv, csv_rows)

    report_path = output_csv.with_name(f"{output_csv.stem}_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        _build_report(
            csv_rows,
            num_circuits=num_circuits,
            seed=seed,
            sce_mode=sce_mode,
            rank_by=rank_by,
            output_csv=output_csv,
            target_regime=target_regime,
            generator_bias=generator_bias,
            motif_type=motif_type,
            visualization_paths=visualization_paths,
            motif_summary=motif_summary,
            motif_summary_path=motif_summary_path,
            gds_export_summary=gds_export_summary,
            validation_summary=validation_summary,
            validation_summary_path=validation_summary_path,
            validated_diagnostics=validated_diagnostics,
            validated_diagnostics_path=validated_diagnostics_path if validated_diagnostics is not None else None,
            simulation_aligned_summary=simulation_aligned_summary,
            translation_profile_summary=translation_profile_summary,
            learned_generation_priors_summary=learned_generation_priors_summary,
            learned_priors_comparison=learned_priors_comparison,
            learned_priors_comparison_path=learned_priors_comparison_path,
        ),
        encoding="utf-8",
    )
    return csv_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Randomized circuit topology search ranked by confidence.")
    parser.add_argument("--num-circuits", type=int, default=200)
    parser.add_argument("--seed", type=int, default=6060)
    parser.add_argument("--output", dest="output_csv", type=Path, default=Path("results/circuit_topology_search.csv"))
    parser.add_argument("--output-csv", dest="output_csv", type=Path, help="Alias for --output.")
    parser.add_argument("--sce-mode", type=str, choices=["structural", "system"], default="system")
    parser.add_argument("--target-regime", type=str, choices=sorted(VALID_TARGET_REGIMES), default="any")
    parser.add_argument("--generator-bias", type=str, choices=sorted(VALID_GENERATOR_BIASES), default="random")
    parser.add_argument("--motif-type", type=str, choices=sorted(VALID_MOTIF_CHOICES), default="hub_like")
    parser.add_argument("--rank-by", type=str, choices=sorted(VALID_RANK_BY), default="photonic")
    parser.add_argument("--translation-profile", type=str, choices=["default", "coherence_preserving"], default="coherence_preserving")
    parser.add_argument("--motif-top-n", type=int, default=10)
    parser.add_argument("--learn-priors", action="store_true")
    parser.add_argument("--compare-learned-priors", action="store_true")
    parser.add_argument("--priors-output", type=Path, default=Path("results/learned_generation_priors.json"))
    parser.add_argument("--priors-input", type=Path)
    parser.add_argument("--export-gds", action="store_true")
    parser.add_argument("--gds-output", type=Path)
    parser.add_argument("--adapter-profile", type=str, choices=["default", "reference"], default="default")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_experiment(
        num_circuits=args.num_circuits,
        seed=args.seed,
        output_csv=args.output_csv,
        sce_mode=args.sce_mode,
        adapter_profile=args.adapter_profile,
        target_regime=args.target_regime,
        generator_bias=args.generator_bias,
        motif_type=args.motif_type,
        rank_by=args.rank_by,
        translation_profile=args.translation_profile,
        motif_top_n=args.motif_top_n,
        export_gds=args.export_gds,
        gds_output=args.gds_output,
        learn_priors=args.learn_priors,
        compare_learned_priors=args.compare_learned_priors,
        priors_output=args.priors_output,
        priors_input=args.priors_input,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
