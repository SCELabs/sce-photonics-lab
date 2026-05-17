from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def _to_dict(value: dict[str, Any] | Mapping[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {}
    return dict(value)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(number):
        return default
    return number


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _canonical_regime(value: Any) -> str:
    regime = str(value or "unknown").strip().lower()
    mapping = {
        "unity_like": "unity",
        "boundary_like": "boundary",
        "fragmentation_like": "fragmentation",
    }
    return mapping.get(regime, regime)


def _extract_confidence(payload: Mapping[str, Any], preferred_key: str) -> float:
    if preferred_key in payload:
        return _clip01(_safe_float(payload.get(preferred_key), 0.0))
    if "confidence" in payload:
        return _clip01(_safe_float(payload.get("confidence"), 0.0))
    metrics = payload.get("metrics")
    if isinstance(metrics, Mapping):
        return _clip01(_safe_float(metrics.get("confidence"), 0.0))
    return 0.0


def compare_predictions(
    photonic_result: dict,
    sce_result: dict,
    simulation_result: dict | None = None,
) -> dict:
    photonic_payload = _to_dict(photonic_result)
    sce_payload = _to_dict(sce_result)
    simulation_payload = _to_dict(simulation_result)

    photonic_regime = str(photonic_payload.get("photonic_regime", photonic_payload.get("regime", "unknown")))
    sce_regime = str(sce_payload.get("sce_regime", sce_payload.get("regime", "unknown")))
    simulation_regime = None
    if simulation_payload:
        simulation_regime = str(
            simulation_payload.get("simulation_regime", simulation_payload.get("regime", "unknown"))
        )

    photonic_confidence = _extract_confidence(photonic_payload, preferred_key="photonic_confidence")
    sce_confidence = _extract_confidence(sce_payload, preferred_key="sce_confidence")
    simulation_confidence = _extract_confidence(simulation_payload, preferred_key="simulation_confidence")

    regime_match_photonic_sce = (
        _canonical_regime(photonic_regime) == _canonical_regime(sce_regime)
        and _canonical_regime(photonic_regime) != "unknown"
    )

    regime_match_sce_simulation: bool | None = None
    if simulation_regime is not None:
        regime_match_sce_simulation = (
            _canonical_regime(simulation_regime) == _canonical_regime(sce_regime)
            and _canonical_regime(simulation_regime) != "unknown"
        )

    confidence_gap = abs(photonic_confidence - sce_confidence)
    confidence_similarity = _clip01(1.0 - confidence_gap)
    regime_score = 1.0 if regime_match_photonic_sce else 0.0

    if regime_match_sce_simulation is None:
        validation_score = _clip01(0.60 * regime_score + 0.40 * confidence_similarity)
    else:
        simulation_score = 1.0 if regime_match_sce_simulation else 0.0
        sim_confidence_similarity = _clip01(1.0 - abs(sce_confidence - simulation_confidence))
        validation_score = _clip01(
            0.40 * regime_score + 0.25 * confidence_similarity + 0.25 * simulation_score + 0.10 * sim_confidence_similarity
        )

    notes_parts: list[str] = []
    if regime_match_photonic_sce:
        notes_parts.append("Photonic and SCE regimes agree.")
    else:
        notes_parts.append("Photonic and SCE regimes differ.")

    if regime_match_sce_simulation is None:
        notes_parts.append("Simulation comparison not provided.")
    elif regime_match_sce_simulation:
        notes_parts.append("SCE and simulation regimes agree.")
    else:
        notes_parts.append("SCE and simulation regimes differ.")

    if confidence_gap <= 0.10:
        notes_parts.append("Photonic and SCE confidence are closely aligned.")
    elif confidence_gap >= 0.35:
        notes_parts.append("Photonic and SCE confidence are weakly aligned.")

    return {
        "photonic_regime": photonic_regime,
        "sce_regime": sce_regime,
        "simulation_regime": simulation_regime,
        "photonic_confidence": photonic_confidence,
        "sce_confidence": sce_confidence,
        "regime_match_photonic_sce": regime_match_photonic_sce,
        "regime_match_sce_simulation": regime_match_sce_simulation,
        "confidence_gap": confidence_gap,
        "validation_score": validation_score,
        "notes": " ".join(notes_parts),
    }
