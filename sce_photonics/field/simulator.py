from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .sources import WaveSource


@dataclass(frozen=True)
class FieldSimulationResult:
    x: np.ndarray
    y: np.ndarray
    field: np.ndarray
    intensity: np.ndarray
    phase: np.ndarray


@dataclass(frozen=True)
class FieldSimulator2D:
    """Deterministic 2D coherent field simulator."""

    x_bounds: tuple[float, float] = (-5.0, 5.0)
    y_bounds: tuple[float, float] = (-5.0, 5.0)
    x_points: int = 201
    y_points: int = 201
    distance_softening: float = 1.0e-9

    def __post_init__(self) -> None:
        if self.x_points < 2 or self.y_points < 2:
            raise ValueError("x_points and y_points must each be >= 2.")
        if self.distance_softening <= 0.0:
            raise ValueError("distance_softening must be strictly positive.")
        if self.x_bounds[0] >= self.x_bounds[1]:
            raise ValueError("x_bounds must be strictly increasing.")
        if self.y_bounds[0] >= self.y_bounds[1]:
            raise ValueError("y_bounds must be strictly increasing.")

    def make_grid(self) -> tuple[np.ndarray, np.ndarray]:
        x = np.linspace(self.x_bounds[0], self.x_bounds[1], self.x_points, dtype=float)
        y = np.linspace(self.y_bounds[0], self.y_bounds[1], self.y_points, dtype=float)
        return np.meshgrid(x, y, indexing="xy")

    def simulate_field(self, sources: Sequence[WaveSource]) -> np.ndarray:
        if not sources:
            raise ValueError("At least one source is required to simulate a field.")

        x, y = self.make_grid()
        field = np.zeros_like(x, dtype=np.complex128)

        for source in sources:
            dx = x - source.x
            dy = y - source.y
            radius = np.sqrt(dx * dx + dy * dy + self.distance_softening**2)
            wave_number = 2.0 * np.pi / source.wavelength

            contribution = (
                source.amplitude
                * np.exp(1j * (wave_number * radius + source.phase))
                / (1.0 + radius)
            )
            field += contribution

        return field

    @staticmethod
    def intensity(field: np.ndarray) -> np.ndarray:
        return np.abs(field) ** 2

    @staticmethod
    def phase(field: np.ndarray) -> np.ndarray:
        return np.angle(field)

    def run(self, sources: Sequence[WaveSource]) -> FieldSimulationResult:
        x, y = self.make_grid()
        field = self.simulate_field(sources)
        intensity = self.intensity(field)
        phase = self.phase(field)
        return FieldSimulationResult(x=x, y=y, field=field, intensity=intensity, phase=phase)
