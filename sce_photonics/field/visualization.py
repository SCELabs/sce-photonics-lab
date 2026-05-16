from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np

from .simulator import FieldSimulationResult
from .sources import WaveSource


def plot_intensity(
    x: np.ndarray,
    y: np.ndarray,
    intensity: np.ndarray,
    ax: Axes | None = None,
    cmap: str = "inferno",
) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    image = ax.pcolormesh(x, y, intensity, shading="auto", cmap=cmap)
    ax.set_title("Field Intensity |E|^2")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.colorbar(image, ax=ax, label="Intensity")
    return ax


def plot_phase(
    x: np.ndarray,
    y: np.ndarray,
    phase: np.ndarray,
    ax: Axes | None = None,
    cmap: str = "twilight",
) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    image = ax.pcolormesh(x, y, phase, shading="auto", cmap=cmap, vmin=-np.pi, vmax=np.pi)
    ax.set_title("Field Phase arg(E)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.colorbar(image, ax=ax, label="Phase (rad)")
    return ax


def plot_sources(sources: Sequence[WaveSource], ax: Axes | None = None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter([s.x for s in sources], [s.y for s in sources], c="white", edgecolors="black", s=40)
    ax.set_title("Wave Sources")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return ax


def plot_field_summary(
    result: FieldSimulationResult,
    sources: Sequence[WaveSource] | None = None,
) -> tuple[plt.Figure, tuple[Axes, Axes]]:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    plot_intensity(result.x, result.y, result.intensity, ax=axes[0])
    plot_phase(result.x, result.y, result.phase, ax=axes[1])
    if sources:
        axes[0].scatter(
            [s.x for s in sources],
            [s.y for s in sources],
            c="white",
            edgecolors="black",
            s=40,
            label="sources",
        )
        axes[0].legend(loc="upper right")
    return fig, (axes[0], axes[1])
