import numpy as np
import pytest

from sce_photonics.field.simulator import FieldSimulator2D
from sce_photonics.field.sources import WaveSource


def test_wave_source_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="amplitude"):
        WaveSource(x=0.0, y=0.0, amplitude=-1.0)

    with pytest.raises(ValueError, match="wavelength"):
        WaveSource(x=0.0, y=0.0, wavelength=0.0)

    with pytest.raises(ValueError, match="finite"):
        WaveSource(x=float("nan"), y=0.0)


def test_field_simulation_shapes_and_derived_arrays() -> None:
    simulator = FieldSimulator2D(x_bounds=(-1.0, 1.0), y_bounds=(-2.0, 2.0), x_points=11, y_points=21)
    result = simulator.run([WaveSource(x=0.0, y=0.0, wavelength=0.5)])

    assert result.field.shape == (21, 11)
    assert result.intensity.shape == (21, 11)
    assert result.phase.shape == (21, 11)
    assert result.x.shape == (21, 11)
    assert result.y.shape == (21, 11)
    assert np.all(result.intensity >= 0.0)


def test_two_source_phase_interference_changes_center_intensity() -> None:
    simulator = FieldSimulator2D(x_bounds=(-1.0, 1.0), y_bounds=(-1.0, 1.0), x_points=101, y_points=101)
    source_left = WaveSource(x=-0.3, y=0.0, amplitude=1.0, phase=0.0, wavelength=1.0)
    source_right_constructive = WaveSource(x=0.3, y=0.0, amplitude=1.0, phase=0.0, wavelength=1.0)
    source_right_destructive = WaveSource(x=0.3, y=0.0, amplitude=1.0, phase=np.pi, wavelength=1.0)

    constructive = simulator.run([source_left, source_right_constructive]).intensity
    destructive = simulator.run([source_left, source_right_destructive]).intensity

    center_idx = (constructive.shape[0] // 2, constructive.shape[1] // 2)
    assert constructive[center_idx] > destructive[center_idx]
    assert destructive[center_idx] < constructive[center_idx] * 1.0e-4
