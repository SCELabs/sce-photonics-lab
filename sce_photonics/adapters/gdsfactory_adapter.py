from __future__ import annotations

from pathlib import Path
from typing import Any
import importlib

from sce_photonics.circuits.graph import PhotonicCircuitGraph


def _load_gdsfactory() -> Any | None:
    try:
        return importlib.import_module("gdsfactory")
    except Exception:
        return None


def is_available() -> bool:
    gf = _load_gdsfactory()
    return bool(gf is not None and hasattr(gf, "Component") and hasattr(gf, "components"))


def export_graph(graph: PhotonicCircuitGraph, output_gds: str | Path | None = None) -> Any:
    gf = _load_gdsfactory()
    if gf is None:
        return {
            "available": False,
            "component": None,
            "output_gds": str(output_gds) if output_gds is not None else None,
            "component_count": len(graph.components()),
            "connection_count": len(graph.connections()),
        }

    try:
        generic_tech = importlib.import_module("gdsfactory.generic_tech")
        get_generic_pdk = getattr(generic_tech, "get_generic_pdk", None)
        if callable(get_generic_pdk):
            get_generic_pdk().activate()
    except Exception:
        # Keep export path resilient even if generic_tech import differs across versions.
        pass

    component = gf.Component(name="photonic_graph_export")
    sorted_components = sorted(graph.components(), key=lambda item: item.component_id)

    spacing_x = 70.0
    rect_size = (40.0, 20.0)
    y_base = 0.0

    node_positions: dict[str, tuple[float, float]] = {}
    for index, node in enumerate(sorted_components):
        x = float(index) * spacing_x
        y = y_base
        node_positions[node.component_id] = (x, y)

        rect_ref = component << gf.components.rectangle(size=rect_size, layer=(1, 0))
        rect_ref.move((x, y))
        label_text = f"{node.component_type}:{node.component_id}"
        component.add_label(text=label_text, position=(x + rect_size[0] * 0.05, y + rect_size[1] * 1.25), layer=(10, 0))

    for edge in graph.connections():
        if edge.source_id not in node_positions or edge.target_id not in node_positions:
            continue
        src_x, src_y = node_positions[edge.source_id]
        dst_x, dst_y = node_positions[edge.target_id]
        y_offset = 8.0
        poly = [
            (src_x + rect_size[0], src_y + y_offset),
            (dst_x, dst_y + y_offset),
            (dst_x, dst_y + y_offset + 1.0),
            (src_x + rect_size[0], src_y + y_offset + 1.0),
        ]
        component.add_polygon(poly, layer=(2, 0))
        edge_label = f"k={edge.coupling:.2f}, L={edge.loss:.2f}"
        component.add_label(text=edge_label, position=((src_x + dst_x) * 0.5, src_y + y_offset + 3.0), layer=(11, 0))

    if output_gds is not None:
        output_path = Path(output_gds)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        component.write_gds(str(output_path))

    return component
