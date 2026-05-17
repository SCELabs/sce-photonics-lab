from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeAlias


ParameterValue: TypeAlias = float | str | int | bool


@dataclass
class PhotonicComponent:
    component_id: str
    component_type: str
    parameters: dict[str, ParameterValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.component_id:
            raise ValueError("component_id must be non-empty.")
        if not self.component_type:
            raise ValueError("component_type must be non-empty.")


@dataclass
class Waveguide(PhotonicComponent):
    component_type: str = "waveguide"


@dataclass
class Splitter(PhotonicComponent):
    component_type: str = "splitter"


@dataclass
class Coupler(PhotonicComponent):
    component_type: str = "coupler"


@dataclass
class Resonator(PhotonicComponent):
    component_type: str = "resonator"


@dataclass
class PhaseShifter(PhotonicComponent):
    component_type: str = "phase_shifter"


@dataclass
class Detector(PhotonicComponent):
    component_type: str = "detector"
