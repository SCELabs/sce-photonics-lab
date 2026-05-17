from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graph import PhotonicCircuitGraph


@dataclass(frozen=True)
class CircuitStructuralMetrics:
    component_count: int
    connection_count: int
    edge_density: float
    average_loss: float
    average_phase_shift: float
    average_coupling: float
    phase_variance: float
    detector_count: int
    resonator_count: int
    phase_shifter_count: int


def compute_circuit_metrics(circuit: PhotonicCircuitGraph) -> CircuitStructuralMetrics:
    components = circuit.components()
    connections = circuit.connections()

    component_count = len(components)
    connection_count = len(connections)
    max_edges = component_count * (component_count - 1)
    edge_density = (connection_count / max_edges) if max_edges > 0 else 0.0

    losses = np.array([connection.loss for connection in connections], dtype=float) if connections else np.array([0.0], dtype=float)
    phase_shifts = np.array([connection.phase_shift for connection in connections], dtype=float) if connections else np.array([0.0], dtype=float)
    couplings = np.array([connection.coupling for connection in connections], dtype=float) if connections else np.array([1.0], dtype=float)

    detector_count = sum(1 for component in components if component.component_type == "detector")
    resonator_count = sum(1 for component in components if component.component_type == "resonator")
    phase_shifter_count = sum(1 for component in components if component.component_type == "phase_shifter")

    return CircuitStructuralMetrics(
        component_count=component_count,
        connection_count=connection_count,
        edge_density=float(np.clip(edge_density, 0.0, 1.0)),
        average_loss=float(np.mean(losses)),
        average_phase_shift=float(np.mean(phase_shifts)),
        average_coupling=float(np.clip(np.mean(couplings), 0.0, 1.0)),
        phase_variance=float(np.var(phase_shifts)),
        detector_count=detector_count,
        resonator_count=resonator_count,
        phase_shifter_count=phase_shifter_count,
    )


def circuit_metrics_to_feature_map(metrics: CircuitStructuralMetrics) -> dict[str, float | int | str]:
    component_count = max(metrics.component_count, 1)
    resonator_ratio = metrics.resonator_count / float(component_count)
    phase_variance_norm = metrics.phase_variance / (metrics.phase_variance + 1.0)
    loss_pressure = metrics.average_loss / (metrics.average_loss + 1.0)
    low_coupling = 1.0 - float(np.clip(metrics.average_coupling, 0.0, 1.0))
    edge_balance = float(np.clip(1.0 - (abs(metrics.edge_density - 0.5) / 0.5), 0.0, 1.0))

    phase_coherence = float(np.clip(1.0 - (0.7 * phase_variance_norm + 0.3 * loss_pressure), 0.0, 1.0))
    entropy = float(np.clip(0.55 * phase_variance_norm + 0.45 * loss_pressure, 0.0, 1.0))
    visibility = float(np.clip(metrics.average_coupling * (1.0 - 0.5 * phase_variance_norm), 0.0, 1.0))
    contrast = float(np.clip(phase_variance_norm + low_coupling + 0.2 * loss_pressure, 0.0, 3.0))
    uniformity = float(np.clip(1.0 / (1.0 + contrast), 0.0, 1.0))
    spectral = float(np.clip(0.65 * edge_balance + 0.35 * metrics.average_coupling, 0.0, 1.0))
    spectral_entropy = float(np.clip(0.5 * phase_variance_norm + 0.5 * low_coupling, 0.0, 1.0))
    peak = float(np.clip(0.5 * resonator_ratio + 0.5 * metrics.average_coupling, 0.0, 1.0))
    spatial = float(np.clip(0.2 + 3.0 * metrics.average_coupling * (1.0 - 0.5 * loss_pressure), 0.0, 12.0))
    disorder = float(np.clip(phase_variance_norm, 0.0, 1.0))
    hotspot_count = int(max(0, metrics.detector_count + metrics.resonator_count))
    integration = float(np.clip(phase_coherence * (1.0 - entropy), 0.0, 1.0))
    collapse_risk = float(np.clip(1.0 - integration, 0.0, 1.0))
    fragmentation_risk = float(np.clip(0.5 * entropy + 0.5 * low_coupling, 0.0, 1.0))

    return {
        "feature_origin": "circuit_graph",
        "source_count": int(metrics.component_count),
        "component_count": int(metrics.component_count),
        "connection_count": int(metrics.connection_count),
        "edge_density": float(metrics.edge_density),
        "average_loss": float(metrics.average_loss),
        "average_phase_shift": float(metrics.average_phase_shift),
        "average_coupling": float(metrics.average_coupling),
        "phase_variance": float(metrics.phase_variance),
        "detector_count": int(metrics.detector_count),
        "resonator_count": int(metrics.resonator_count),
        "phase_shifter_count": int(metrics.phase_shifter_count),
        "phase_coherence": phase_coherence,
        "normalized_intensity_entropy": entropy,
        "fringe_visibility": visibility,
        "intensity_contrast": contrast,
        "intensity_uniformity": uniformity,
        "peak_concentration": peak,
        "spectral_concentration": spectral,
        "spectral_entropy": spectral_entropy,
        "spatial_autocorrelation": spatial,
        "phase_gradient_disorder": disorder,
        "hotspot_count": hotspot_count,
        "integration_score": integration,
        "collapse_risk": collapse_risk,
        "fragmentation_risk": fragmentation_risk,
    }
