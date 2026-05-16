from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class WaveSource:
    """Simple coherent point-source model for Phase 1 simulations."""

    x: float
    y: float
    amplitude: float = 1.0
    phase: float = 0.0
    wavelength: float = 1.0

    def __post_init__(self) -> None:
        for name, value in (
            ("x", self.x),
            ("y", self.y),
            ("amplitude", self.amplitude),
            ("phase", self.phase),
            ("wavelength", self.wavelength),
        ):
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite real number.")

        if self.amplitude < 0.0:
            raise ValueError("amplitude must be non-negative.")
        if self.wavelength <= 0.0:
            raise ValueError("wavelength must be strictly positive.")

    @property
    def complex_amplitude(self) -> complex:
        return complex(self.amplitude) * np.exp(1j * self.phase)
