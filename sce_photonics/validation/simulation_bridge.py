from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from sce_photonics.circuits.graph import PhotonicCircuitGraph
from sce_photonics.field.metrics import FieldMetrics, compute_field_metrics
from sce_photonics.field.simulator import FieldSimulator2D
from sce_photonics.field.sources import WaveSource


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _type_wavelength_offset(component_type: str) -> float:
    offsets = {
        "waveguide": 0.00,
        "splitter": 0.01,
        "coupler": -0.01,
        "resonator": 0.02,
        "phase_shifter": -0.02,
        "detector": 0.00,
    }
    return float(offsets.get(str(component_type), 0.0))


def _simulation_confidence(metrics: FieldMetrics) -> float:
    if metrics.regime == "unity":
        value = (
            0.40
            + 0.28 * metrics.integration_score
            + 0.20 * metrics.fringe_visibility
            + 0.12 * (1.0 - metrics.normalized_intensity_entropy)
        )
        return _clip01(value)

    if metrics.regime == "fragmentation":
        value = (
            0.42
            + 0.30 * metrics.fragmentation_risk
            + 0.16 * metrics.normalized_intensity_entropy
            + 0.12 * metrics.phase_gradient_disorder
        )
        return _clip01(value)

    value = (
        0.45
        + 0.22 * (1.0 - metrics.fragmentation_risk)
        + 0.18 * metrics.integration_score
        + 0.15 * metrics.phase_coherence
    )
    return _clip01(value)


def _field_sources_from_graph(graph: PhotonicCircuitGraph) -> list[WaveSource]:
    components = sorted(graph.components(), key=lambda item: item.component_id)
    connections = graph.connections()
    if not components:
        return [WaveSource(x=0.0, y=0.0, amplitude=1.0, phase=0.0, wavelength=1.55)]

    outgoing: dict[str, list[float]] = {component.component_id: [] for component in components}
    phase_terms: dict[str, list[float]] = {component.component_id: [] for component in components}
    for edge in connections:
        outgoing.setdefault(edge.source_id, []).append(float(edge.coupling))
        phase_terms.setdefault(edge.source_id, []).append(float(edge.phase_shift))
        phase_terms.setdefault(edge.target_id, []).append(float(edge.phase_shift))

    n = len(components)
    radius = 1.5 + 0.18 * float(np.sqrt(max(n, 1)))
    sources: list[WaveSource] = []
    for idx, component in enumerate(components):
        angle = (2.0 * np.pi * idx) / float(max(n, 1))
        coupling_values = list(outgoing.get(component.component_id, []))
        if not coupling_values:
            coupling_values = [0.6]
        mean_coupling = float(np.mean(coupling_values))
        coupling_term = _clip01(mean_coupling)
        amplitude = 0.55 + 0.55 * coupling_term

        phase_values = list(phase_terms.get(component.component_id, []))
        if not phase_values:
            phase_values = [0.0]
        phase = float(np.mean(phase_values)) + 0.17 * float(idx)
        wavelength = 1.55 + _type_wavelength_offset(component.component_type)

        sources.append(
            WaveSource(
                x=float(radius * np.cos(angle)),
                y=float(radius * np.sin(angle)),
                amplitude=float(amplitude),
                phase=phase,
                wavelength=float(wavelength),
            )
        )
    return sources


def simulate_and_classify_from_circuit(graph: PhotonicCircuitGraph) -> dict[str, Any]:
    try:
        sources = _field_sources_from_graph(graph)
        simulator = FieldSimulator2D(x_bounds=(-4.0, 4.0), y_bounds=(-4.0, 4.0), x_points=81, y_points=81)
        result = simulator.run(sources)
        metrics = compute_field_metrics(result.intensity, result.phase)

        regime_map = {
            "unity": "unity_like",
            "boundary": "boundary_like",
            "fragmentation": "fragmentation_like",
        }
        simulation_regime = regime_map.get(metrics.regime, "boundary_like")
        confidence = _simulation_confidence(metrics)
        generated_sources = [
            {
                "x": float(source.x),
                "y": float(source.y),
                "amplitude": float(source.amplitude),
                "phase": float(source.phase),
                "wavelength": float(source.wavelength),
            }
            for source in sources
        ]
        field_metrics = {
            **asdict(metrics),
            "field_shape_y": int(result.field.shape[0]),
            "field_shape_x": int(result.field.shape[1]),
            "simulator": "field_2d",
        }
        mapping_notes = [
            "Components are mapped onto a deterministic circular source layout.",
            "Per-source amplitude follows mean outgoing coupling with safe defaults for sinks.",
            "Per-source phase follows local edge phase statistics plus deterministic index offset.",
            "Per-source wavelength uses component-type offsets around 1.55 microns.",
        ]
        return {
            "simulation_regime": simulation_regime,
            "simulation_confidence": confidence,
            "source_count": len(generated_sources),
            "generated_sources": generated_sources,
            "field_metrics": field_metrics,
            "graph_to_field_mapping_notes": mapping_notes,
            "simulation_metrics": {
                **field_metrics,
                "source_count": len(generated_sources),
            },
        }
    except Exception as exc:
        return {
            "simulation_regime": "unknown",
            "simulation_confidence": 0.0,
            "source_count": 0,
            "generated_sources": [],
            "field_metrics": {
                "simulator": "field_2d",
                "error": str(exc),
            },
            "graph_to_field_mapping_notes": [
                "Simulation bridge failed; fallback diagnostics were emitted.",
            ],
            "simulation_metrics": {
                "simulator": "field_2d",
                "error": str(exc),
            },
        }
