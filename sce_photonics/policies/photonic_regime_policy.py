from __future__ import annotations

from typing import Any, Mapping
import math

import numpy as np


def _safe_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def classify_photonic_regime(metrics: Mapping[str, Any], sce_result: Mapping[str, Any]) -> dict[str, object]:
    regime = str(sce_result.get("regime", "unknown")).strip().lower()
    behavior = str(sce_result.get("behavior", "unknown")).strip().lower()
    geometry = str(sce_result.get("geometry", metrics.get("geometry", "mixed"))).strip().lower()

    fringe_visibility = _clip01(_safe_float(metrics.get("fringe_visibility"), 0.0))
    fragmentation_risk = _clip01(_safe_float(metrics.get("fragmentation_risk"), 1.0))
    spectral_entropy = _clip01(_safe_float(metrics.get("spectral_entropy"), 1.0))
    phase_gradient_disorder = _clip01(_safe_float(metrics.get("phase_gradient_disorder"), 1.0))
    phase_coherence = _clip01(_safe_float(metrics.get("phase_coherence"), 0.0))

    if regime == "fragmentation":
        confidence = _clip01(0.7 + 0.2 * fragmentation_risk + 0.1 * phase_gradient_disorder)
        return {
            "photonic_regime": "fragmentation_like",
            "photonic_confidence": confidence,
            "policy_reason": "Raw SCE regime is fragmentation.",
        }

    unity_gate = (
        regime == "boundary"
        and behavior in {"stable", "transitional"}
        and fringe_visibility >= 0.95
        and fragmentation_risk < 0.25
        and spectral_entropy < 0.25
        and phase_gradient_disorder < 0.30
        and (phase_coherence >= 0.05 or geometry == "symmetric")
    )
    if unity_gate:
        confidence = _clip01(
            0.6
            + 0.2 * fringe_visibility
            + 0.1 * (1.0 - fragmentation_risk)
            + 0.1 * (1.0 - spectral_entropy)
        )
        return {
            "photonic_regime": "unity_like",
            "photonic_confidence": confidence,
            "policy_reason": "Boundary SCE state meets low-disorder/high-visibility unity-like constraints.",
        }

    confidence = _clip01(
        0.45
        + 0.2 * (1.0 - fragmentation_risk)
        + 0.15 * fringe_visibility
        + 0.1 * phase_coherence
        + 0.1 * (1.0 - phase_gradient_disorder)
    )
    return {
        "photonic_regime": "boundary_like",
        "photonic_confidence": confidence,
        "policy_reason": "Did not satisfy unity-like or fragmentation-like policy gates.",
    }
