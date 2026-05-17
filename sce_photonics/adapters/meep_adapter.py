from __future__ import annotations

from typing import Any
import importlib

from sce_photonics.circuits.graph import PhotonicCircuitGraph


def _load_meep() -> Any | None:
    try:
        return importlib.import_module("meep")
    except Exception:
        return None


def is_available() -> bool:
    meep_module = _load_meep()
    return bool(meep_module is not None)


def _graph_summary(graph: PhotonicCircuitGraph) -> dict[str, int]:
    return {
        "component_count": len(graph.components()),
        "connection_count": len(graph.connections()),
    }


def simulate_graph(
    graph: PhotonicCircuitGraph,
    wavelength: float = 1.55,
    resolution: int = 20,
) -> dict[str, object]:
    meep_module = _load_meep()
    graph_counts = _graph_summary(graph)
    if meep_module is None:
        return {
            "available": False,
            "status": "placeholder_unavailable",
            "backend": "none",
            "wavelength": float(wavelength),
            "resolution": int(resolution),
            **graph_counts,
            "notes": "MEEP is not installed; returning deterministic scaffold result.",
        }

    return {
        "available": True,
        "status": "scaffold_only",
        "backend": "meep",
        "backend_version": str(getattr(meep_module, "__version__", "unknown")),
        "wavelength": float(wavelength),
        "resolution": int(resolution),
        **graph_counts,
        "notes": "Initial adapter scaffold only; full physics simulation is not implemented yet.",
    }
