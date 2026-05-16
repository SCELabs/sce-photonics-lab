import numpy as np

from sce_photonics.field.metrics import (
    classify_regime,
    collapse_risk,
    compute_field_metrics,
    fragmentation_risk,
    normalized_intensity_entropy,
    phase_coherence,
)


def test_normalized_intensity_entropy_basic_cases() -> None:
    uniform = np.ones((4, 4), dtype=float)
    peaked = np.zeros((4, 4), dtype=float)
    peaked[0, 0] = 1.0

    uniform_entropy = normalized_intensity_entropy(uniform)
    peaked_entropy = normalized_intensity_entropy(peaked)

    assert np.isclose(uniform_entropy, 1.0)
    assert np.isclose(peaked_entropy, 0.0)


def test_phase_coherence_basic_cases() -> None:
    constant_phase = np.zeros((8, 8), dtype=float)
    checkerboard_phase = np.tile(np.array([0.0, np.pi]), (8, 4))

    assert np.isclose(phase_coherence(constant_phase), 1.0)
    assert np.isclose(phase_coherence(checkerboard_phase), 0.0, atol=1.0e-12)


def test_regime_classification_levels() -> None:
    assert classify_regime(score=0.9, coherence=0.9, entropy=0.1) == "unity"
    assert classify_regime(score=0.4, coherence=0.8, entropy=0.5) == "boundary"
    assert classify_regime(score=0.1, coherence=0.2, entropy=0.9) == "fragmentation"


def test_compute_field_metrics_outputs_and_risks() -> None:
    coherent_intensity = np.zeros((4, 4), dtype=float)
    coherent_intensity[1, 1] = 10.0
    coherent_phase = np.zeros((4, 4), dtype=float)

    fragmented_intensity = np.ones((4, 4), dtype=float)
    fragmented_phase = np.tile(np.array([0.0, np.pi]), (4, 2))

    coherent_metrics = compute_field_metrics(coherent_intensity, coherent_phase)
    fragmented_metrics = compute_field_metrics(fragmented_intensity, fragmented_phase)

    assert 0.0 <= coherent_metrics.integration_score <= 1.0
    assert 0.0 <= coherent_metrics.collapse_risk <= 1.0
    assert 0.0 <= coherent_metrics.fragmentation_risk <= 1.0
    assert coherent_metrics.regime == "unity"
    assert fragmented_metrics.regime == "fragmentation"

    assert coherent_metrics.collapse_risk > collapse_risk(fragmented_intensity, 1.0)
    assert fragmented_metrics.fragmentation_risk > fragmentation_risk(0.0, 1.0)
