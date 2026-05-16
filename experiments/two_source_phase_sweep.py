from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from sce_photonics.field.metrics import compute_field_metrics
from sce_photonics.field.simulator import FieldSimulator2D
from sce_photonics.field.sources import WaveSource
from sce_photonics.field.visualization import plot_field_summary


def run_phase_sweep(num_steps: int = 41) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    simulator = FieldSimulator2D(x_bounds=(-2.0, 2.0), y_bounds=(-2.0, 2.0), x_points=151, y_points=151)
    phase_offsets = np.linspace(0.0, 2.0 * np.pi, num_steps)

    integration_scores = np.zeros_like(phase_offsets)
    coherence_scores = np.zeros_like(phase_offsets)

    source_left = WaveSource(x=-0.4, y=0.0, amplitude=1.0, phase=0.0, wavelength=0.8)
    for idx, phase_offset in enumerate(phase_offsets):
        source_right = WaveSource(x=0.4, y=0.0, amplitude=1.0, phase=float(phase_offset), wavelength=0.8)
        result = simulator.run([source_left, source_right])
        metrics = compute_field_metrics(result.intensity, result.phase)
        integration_scores[idx] = metrics.integration_score
        coherence_scores[idx] = metrics.phase_coherence

    return phase_offsets, integration_scores, coherence_scores


def main() -> None:
    phase_offsets, integration_scores, coherence_scores = run_phase_sweep()

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(phase_offsets, integration_scores, label="Integration score")
    ax.plot(phase_offsets, coherence_scores, label="Phase coherence")
    ax.set_xlabel("Relative phase offset (rad)")
    ax.set_ylabel("Score")
    ax.set_title("Two-Source Phase Sweep")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()

    simulator = FieldSimulator2D(x_bounds=(-2.0, 2.0), y_bounds=(-2.0, 2.0), x_points=151, y_points=151)
    result = simulator.run(
        [
            WaveSource(x=-0.4, y=0.0, amplitude=1.0, phase=0.0, wavelength=0.8),
            WaveSource(x=0.4, y=0.0, amplitude=1.0, phase=np.pi / 2.0, wavelength=0.8),
        ]
    )
    plot_field_summary(result)
    plt.show()


if __name__ == "__main__":
    main()
