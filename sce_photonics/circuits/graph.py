from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import networkx as nx

from .components import PhotonicComponent


@dataclass(frozen=True)
class CircuitConnection:
    source_id: str
    target_id: str
    loss: float = 0.0
    phase_shift: float = 0.0
    coupling: float = 1.0


class PhotonicCircuitGraph:
    def __init__(self) -> None:
        self._components: dict[str, PhotonicComponent] = {}
        self._connections: list[CircuitConnection] = []

    def add_component(self, component: PhotonicComponent) -> None:
        if component.component_id in self._components:
            raise ValueError(f"Duplicate component_id: {component.component_id}")
        self._components[component.component_id] = component

    def connect(
        self,
        source_id: str,
        target_id: str,
        loss: float = 0.0,
        phase_shift: float = 0.0,
        coupling: float = 1.0,
    ) -> None:
        if source_id not in self._components:
            raise ValueError(f"Missing source component_id: {source_id}")
        if target_id not in self._components:
            raise ValueError(f"Missing target component_id: {target_id}")
        if float(loss) < 0.0:
            raise ValueError("loss must be >= 0.")
        if not (0.0 <= float(coupling) <= 1.0):
            raise ValueError("coupling must be in [0, 1].")
        self._connections.append(
            CircuitConnection(
                source_id=source_id,
                target_id=target_id,
                loss=float(loss),
                phase_shift=float(phase_shift),
                coupling=float(coupling),
            )
        )

    def components(self) -> list[PhotonicComponent]:
        return list(self._components.values())

    def connections(self) -> list[CircuitConnection]:
        return list(self._connections)

    def component_ids(self) -> Iterable[str]:
        return self._components.keys()

    def to_networkx(self) -> nx.DiGraph:
        graph = nx.DiGraph()
        for component in self._components.values():
            graph.add_node(
                component.component_id,
                component_type=component.component_type,
                parameters=dict(component.parameters),
            )
        for edge in self._connections:
            graph.add_edge(
                edge.source_id,
                edge.target_id,
                loss=edge.loss,
                phase_shift=edge.phase_shift,
                coupling=edge.coupling,
            )
        return graph
