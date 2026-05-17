import numpy as np

from sce_photonics.field.metrics import (
    classify_regime,
    collapse_risk,
    compute_field_metrics,
    fringe_visibility,
    fragmentation_risk,
    hotspot_count,
    intensity_contrast,
    intensity_uniformity,
    normalized_intensity_entropy,
    phase_gradient_disorder,
    peak_concentration,
    phase_coherence,
    spatial_autocorrelation,
    spectral_concentration,
    spectral_entropy,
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

    assert np.isfinite(coherent_metrics.fringe_visibility)
    assert np.isfinite(coherent_metrics.intensity_contrast)
    assert np.isfinite(coherent_metrics.peak_concentration)
    assert np.isfinite(coherent_metrics.spectral_concentration)
    assert np.isfinite(coherent_metrics.spectral_entropy)
    assert np.isfinite(coherent_metrics.spatial_autocorrelation)
    assert np.isfinite(coherent_metrics.phase_gradient_disorder)
    assert coherent_metrics.hotspot_count >= 0


def test_photonics_native_metrics_are_deterministic_and_bounded() -> None:
    intensity = np.array(
        [
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 2.0, 1.0, 2.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 2.0, 1.0, 2.0],
        ],
        dtype=float,
    )

    visibility = fringe_visibility(intensity)
    contrast = intensity_contrast(intensity)
    peak = peak_concentration(intensity)
    spectral = spectral_concentration(intensity)
    spec_entropy = spectral_entropy(intensity)
    spatial = spatial_autocorrelation(intensity)
    uniformity = intensity_uniformity(intensity)
    phase = np.array(
        [
            [0.0, 0.1, 0.2, 0.3],
            [0.1, 0.2, 0.4, 0.5],
            [0.2, 0.4, 0.6, 0.8],
            [0.3, 0.5, 0.8, 1.0],
        ],
        dtype=float,
    )
    phase_disorder = phase_gradient_disorder(phase)
    hotspots = hotspot_count(intensity)

    assert 0.0 <= visibility <= 1.0
    assert contrast >= 0.0
    assert 0.0 <= uniformity <= 1.0
    assert 0.0 <= peak <= 1.0
    assert 0.0 <= spectral <= 1.0
    assert 0.0 <= spec_entropy <= 1.0
    assert spatial >= 0.0
    assert 0.0 <= phase_disorder <= 1.0
    assert hotspots >= 0

    assert np.isclose(visibility, fringe_visibility(intensity))
    assert np.isclose(contrast, intensity_contrast(intensity))
    assert np.isclose(uniformity, intensity_uniformity(intensity))
    assert np.isclose(peak, peak_concentration(intensity))
    assert np.isclose(spectral, spectral_concentration(intensity))
    assert np.isclose(spec_entropy, spectral_entropy(intensity))
    assert np.isclose(spatial, spatial_autocorrelation(intensity))
    assert np.isclose(phase_disorder, phase_gradient_disorder(phase))
    assert hotspots == hotspot_count(intensity)
