from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FieldMetrics:
    normalized_intensity_entropy: float
    phase_coherence: float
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


def integration_score(entropy: float, coherence: float) -> float:
    score = coherence * (1.0 - entropy)
    return float(np.clip(score, 0.0, 1.0))


def classify_regime(score: float, coherence: float, entropy: float) -> str:
    if score >= 0.55 and coherence >= 0.75 and entropy <= 0.55:
        return "unity"
    if score >= 0.25:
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
    score = integration_score(entropy, coherence)
    regime = classify_regime(score, coherence, entropy)
    return FieldMetrics(
        normalized_intensity_entropy=entropy,
        phase_coherence=coherence,
        integration_score=score,
        regime=regime,
        collapse_risk=collapse_risk(intensity, entropy),
        fragmentation_risk=fragmentation_risk(entropy, coherence),
    )
