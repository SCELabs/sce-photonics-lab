from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FieldMetrics:
    normalized_intensity_entropy: float
    phase_coherence: float
    fringe_visibility: float
    intensity_contrast: float
    intensity_uniformity: float
    peak_concentration: float
    spectral_concentration: float
    spectral_entropy: float
    spatial_autocorrelation: float
    phase_gradient_disorder: float
    hotspot_count: int
    integration_score: float
    regime: str
    collapse_risk: float
    fragmentation_risk: float


def normalized_intensity_entropy(intensity: np.ndarray) -> float:
    values = np.asarray(intensity, dtype=float)
    if values.size == 0:
        raise ValueError("intensity must not be empty.")
    if np.any(values < 0.0):
        raise ValueError("intensity must be non-negative.")

    total = values.sum()
    if total <= 0.0:
        return 0.0

    probabilities = values.ravel() / total
    nonzero = probabilities > 0.0
    entropy = -np.sum(probabilities[nonzero] * np.log(probabilities[nonzero]))
    max_entropy = np.log(probabilities.size)
    if max_entropy <= 0.0:
        return 0.0
    return float(np.clip(entropy / max_entropy, 0.0, 1.0))


def phase_coherence(phase: np.ndarray) -> float:
    values = np.asarray(phase, dtype=float)
    if values.size == 0:
        raise ValueError("phase must not be empty.")
    coherence = np.abs(np.mean(np.exp(1j * values.ravel())))
    return float(np.clip(coherence, 0.0, 1.0))


def fringe_visibility(intensity: np.ndarray) -> float:
    values = np.asarray(intensity, dtype=float)
    if values.size == 0:
        raise ValueError("intensity must not be empty.")
    i_max = float(np.max(values))
    i_min = float(np.min(values))
    value = (i_max - i_min) / (i_max + i_min + 1.0e-12)
    return float(np.clip(value, 0.0, 1.0))


def intensity_contrast(intensity: np.ndarray) -> float:
    values = np.asarray(intensity, dtype=float)
    if values.size == 0:
        raise ValueError("intensity must not be empty.")
    mean_value = float(np.mean(values))
    std_value = float(np.std(values))
    value = std_value / (mean_value + 1.0e-12)
    return max(0.0, value)


def intensity_uniformity(intensity: np.ndarray) -> float:
    contrast = intensity_contrast(intensity)
    return float(1.0 / (1.0 + contrast))


def peak_concentration(intensity: np.ndarray) -> float:
    values = np.asarray(intensity, dtype=float)
    if values.size == 0:
        raise ValueError("intensity must not be empty.")
    peak = float(np.max(values))
    total = float(np.sum(values))
    value = peak / (total + 1.0e-12)
    return float(np.clip(value, 0.0, 1.0))


def spectral_concentration(intensity: np.ndarray) -> float:
    values = np.asarray(intensity, dtype=float)
    if values.size == 0:
        raise ValueError("intensity must not be empty.")
    spectrum = np.abs(np.fft.fft2(values))
    total = float(np.sum(spectrum))
    if total <= 0.0:
        return 0.0
    normalized = spectrum / total
    return float(np.clip(np.max(normalized), 0.0, 1.0))


def spectral_entropy(intensity: np.ndarray) -> float:
    values = np.asarray(intensity, dtype=float)
    if values.size == 0:
        raise ValueError("intensity must not be empty.")
    spectrum_energy = np.abs(np.fft.fft2(values)) ** 2
    total = float(np.sum(spectrum_energy))
    if total <= 0.0:
        return 0.0
    probabilities = (spectrum_energy / total).ravel()
    nonzero = probabilities > 0.0
    entropy = -np.sum(probabilities[nonzero] * np.log(probabilities[nonzero]))
    max_entropy = np.log(probabilities.size)
    if max_entropy <= 0.0:
        return 0.0
    return float(np.clip(entropy / max_entropy, 0.0, 1.0))


def spatial_autocorrelation(intensity: np.ndarray) -> float:
    values = np.asarray(intensity, dtype=float)
    if values.size == 0:
        raise ValueError("intensity must not be empty.")

    centered = values - float(np.mean(values))
    variance = float(np.mean(centered**2))
    if variance <= 1.0e-18:
        return 0.0

    fft_values = np.fft.fft2(centered)
    autocorr = np.fft.ifft2(np.abs(fft_values) ** 2).real
    autocorr = np.fft.fftshift(autocorr)

    center = (autocorr.shape[0] // 2, autocorr.shape[1] // 2)
    center_peak = float(autocorr[center])
    if center_peak <= 1.0e-18:
        return 0.0

    normalized = autocorr / center_peak
    mask = np.ones_like(normalized, dtype=bool)
    mask[center] = False
    off_center = np.mean(np.abs(normalized[mask]))
    relative_peak = 1.0 / (off_center + 1.0e-12)
    return max(0.0, float(relative_peak))


def phase_gradient_disorder(phase: np.ndarray) -> float:
    values = np.asarray(phase, dtype=float)
    if values.size == 0:
        raise ValueError("phase must not be empty.")
    unwrapped = np.unwrap(np.unwrap(values, axis=0), axis=1) if values.ndim == 2 else np.unwrap(values)
    gradients = np.gradient(unwrapped)
    if isinstance(gradients, list | tuple):
        magnitude = np.sqrt(np.sum([np.asarray(g, dtype=float) ** 2 for g in gradients], axis=0))
    else:
        magnitude = np.abs(np.asarray(gradients, dtype=float))
    mean_magnitude = float(np.mean(magnitude))
    return float(mean_magnitude / (1.0 + mean_magnitude))


def hotspot_count(intensity: np.ndarray) -> int:
    values = np.asarray(intensity, dtype=float)
    if values.size == 0:
        raise ValueError("intensity must not be empty.")
    threshold = float(np.mean(values) + 2.0 * np.std(values))
    return int(np.sum(values > threshold))


def integration_score(
    entropy: float,
    coherence: float,
    visibility: float | None = None,
    spectral: float | None = None,
    peak: float | None = None,
    autocorrelation: float | None = None,
) -> float:
    base = coherence * (1.0 - entropy)
    if visibility is None and spectral is None and peak is None and autocorrelation is None:
        return float(np.clip(base, 0.0, 1.0))

    visibility_value = 0.0 if visibility is None else float(np.clip(visibility, 0.0, 1.0))
    spectral_value = 0.0 if spectral is None else float(np.clip(spectral, 0.0, 1.0))
    peak_value = 0.0 if peak is None else float(np.clip(peak, 0.0, 1.0))
    autocorr_value = 0.0 if autocorrelation is None else float(np.clip(autocorrelation / (autocorrelation + 1.0), 0.0, 1.0))

    structure = 0.4 * visibility_value + 0.25 * spectral_value + 0.15 * peak_value + 0.20 * autocorr_value
    score = 0.6 * base + 0.4 * structure
    return float(np.clip(score, 0.0, 1.0))


def classify_regime(
    score: float,
    coherence: float,
    entropy: float,
    visibility: float | None = None,
    spectral: float | None = None,
    peak: float | None = None,
    contrast: float | None = None,
) -> str:
    if visibility is None and spectral is None and peak is None and contrast is None:
        if score >= 0.55 and coherence >= 0.75 and entropy <= 0.55:
            return "unity"
        if score >= 0.25:
            return "boundary"
        return "fragmentation"

    visibility_value = 0.0 if visibility is None else float(np.clip(visibility, 0.0, 1.0))
    spectral_value = 0.0 if spectral is None else float(np.clip(spectral, 0.0, 1.0))
    peak_value = 0.0 if peak is None else float(np.clip(peak, 0.0, 1.0))
    contrast_value = 0.0 if contrast is None else max(0.0, float(contrast))

    if (
        score >= 0.52
        and coherence >= 0.55
        and entropy <= 0.72
        and visibility_value >= 0.58
        and (spectral_value >= 0.08 or peak_value >= 0.015 or contrast_value >= 0.15)
    ):
        return "unity"

    if (
        score >= 0.27
        and coherence >= 0.25
        and entropy <= 0.92
        and (visibility_value >= 0.3 or spectral_value >= 0.04 or contrast_value >= 0.08)
    ):
        return "boundary"

    return "fragmentation"


def collapse_risk(intensity: np.ndarray, entropy: float) -> float:
    values = np.asarray(intensity, dtype=float)
    total = values.sum()
    if total <= 0.0:
        return 0.0
    max_fraction = float(np.max(values) / total)
    risk = 0.5 * (1.0 - entropy) + 0.5 * max_fraction
    return float(np.clip(risk, 0.0, 1.0))


def fragmentation_risk(entropy: float, coherence: float) -> float:
    risk = 0.5 * entropy + 0.5 * (1.0 - coherence)
    return float(np.clip(risk, 0.0, 1.0))


def compute_field_metrics(intensity: np.ndarray, phase: np.ndarray) -> FieldMetrics:
    entropy = normalized_intensity_entropy(intensity)
    coherence = phase_coherence(phase)
    visibility = fringe_visibility(intensity)
    contrast = intensity_contrast(intensity)
    uniformity = intensity_uniformity(intensity)
    peak = peak_concentration(intensity)
    spectral = spectral_concentration(intensity)
    spec_entropy = spectral_entropy(intensity)
    autocorr = spatial_autocorrelation(intensity)
    phase_disorder = phase_gradient_disorder(phase)
    hotspots = hotspot_count(intensity)
    score = integration_score(
        entropy,
        coherence,
        visibility=visibility,
        spectral=spectral,
        peak=peak,
        autocorrelation=autocorr,
    )
    regime = classify_regime(
        score,
        coherence,
        entropy,
        visibility=visibility,
        spectral=spectral,
        peak=peak,
        contrast=contrast,
    )
    return FieldMetrics(
        normalized_intensity_entropy=entropy,
        phase_coherence=coherence,
        fringe_visibility=visibility,
        intensity_contrast=contrast,
        intensity_uniformity=uniformity,
        peak_concentration=peak,
        spectral_concentration=spectral,
        spectral_entropy=spec_entropy,
        spatial_autocorrelation=autocorr,
        phase_gradient_disorder=phase_disorder,
        hotspot_count=hotspots,
        integration_score=score,
        regime=regime,
        collapse_risk=collapse_risk(intensity, entropy),
        fragmentation_risk=fragmentation_risk(entropy, coherence),
    )
