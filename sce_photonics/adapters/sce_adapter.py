from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Mapping
import importlib
import math

import numpy as np

from sce_photonics.field.metrics import classify_regime

_UNSET = object()
_SCE_BINDINGS: tuple[Any, Any] | None | object = _UNSET


def _to_plain_dict(value: Any) -> dict[str, Any]:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Mapping):
        return dict(value)
    return dict(vars(value))


def _safe_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def _clamp01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _derive_geometry(coherence: float, entropy: float) -> str:
    if coherence >= 0.75 and entropy <= 0.45:
        return "symmetric"
    if coherence <= 0.35 or entropy >= 0.70:
        return "asymmetric"
    return "mixed"


def _coerce_graph_features(graph: Any) -> dict[str, Any]:
    nodes = list(graph.nodes)  # type: ignore[attr-defined]
    edges = list(graph.edges)  # type: ignore[attr-defined]
    node_count = max(len(nodes), 2)
    max_edges = node_count * (node_count - 1) / 2
    density = (len(edges) / max_edges) if max_edges > 0 else 0.0
    graph_attrs = getattr(graph, "graph", {})
    attrs = dict(graph_attrs) if isinstance(graph_attrs, Mapping) else {}

    coherence = _safe_float(attrs.get("phase_coherence"), 1.0 - min(density, 1.0))
    entropy = _safe_float(attrs.get("normalized_intensity_entropy"), min(1.0, 1.0 - coherence + 0.2))
    integration = _safe_float(attrs.get("integration_score"), _clamp01(coherence * (1.0 - entropy)))
    collapse = _safe_float(attrs.get("collapse_risk"), _clamp01((1.0 - entropy + (1.0 - density)) * 0.5))
    fragmentation = _safe_float(attrs.get("fragmentation_risk"), _clamp01(entropy * 0.5 + (1.0 - coherence) * 0.5))

    return {
        "faces": node_count,
        "geometry": str(attrs.get("geometry", "mixed")),
        "mutation": _safe_float(attrs.get("mutation"), fragmentation),
        "expansion": _safe_float(attrs.get("expansion"), integration),
        "collapse": _safe_float(attrs.get("collapse"), collapse),
        "noise": _safe_float(attrs.get("noise"), fragmentation),
        "target": attrs.get("target"),
        "phase_coherence": _clamp01(coherence),
        "normalized_intensity_entropy": _clamp01(entropy),
        "integration_score": _clamp01(integration),
        "collapse_risk": _clamp01(collapse),
        "fragmentation_risk": _clamp01(fragmentation),
        "source_count": node_count,
        "edge_density": _clamp01(density),
    }


def _coerce_features(features: Any) -> dict[str, Any]:
    if isinstance(features, Mapping):
        feature_map = dict(features)
    elif hasattr(features, "nodes") and hasattr(features, "edges"):
        feature_map = _coerce_graph_features(features)
    else:
        raise TypeError("features must be a mapping or graph-like object with nodes/edges.")

    coherence = _clamp01(_safe_float(feature_map.get("phase_coherence"), 0.5))
    entropy = _clamp01(_safe_float(feature_map.get("normalized_intensity_entropy"), 0.5))
    integration = _clamp01(
        _safe_float(
            feature_map.get("integration_score"),
            coherence * (1.0 - entropy),
        )
    )
    collapse = _clamp01(
        _safe_float(
            feature_map.get("collapse_risk"),
            0.5 * (1.0 - entropy),
        )
    )
    fragmentation = _clamp01(
        _safe_float(
            feature_map.get("fragmentation_risk"),
            0.5 * entropy + 0.5 * (1.0 - coherence),
        )
    )

    source_count = int(_safe_float(feature_map.get("source_count", feature_map.get("faces", 6)), 6))
    faces = max(source_count, 2)

    geometry = str(feature_map.get("geometry", _derive_geometry(coherence, entropy)))
    if geometry not in {"symmetric", "asymmetric", "mixed"}:
        geometry = _derive_geometry(coherence, entropy)

    mutation = _clamp01(_safe_float(feature_map.get("mutation"), fragmentation))
    expansion = _clamp01(_safe_float(feature_map.get("expansion"), integration))
    collapse_force = _clamp01(_safe_float(feature_map.get("collapse"), collapse))
    noise = _clamp01(_safe_float(feature_map.get("noise"), fragmentation))

    return {
        **feature_map,
        "faces": faces,
        "geometry": geometry,
        "mutation": mutation,
        "expansion": expansion,
        "collapse": collapse_force,
        "noise": noise,
        "phase_coherence": coherence,
        "normalized_intensity_entropy": entropy,
        "integration_score": integration,
        "collapse_risk": collapse,
        "fragmentation_risk": fragmentation,
    }


def _fallback_result(feature_map: dict[str, Any], reason: str, error: str | None = None) -> dict[str, Any]:
    regime = classify_regime(
        score=float(feature_map["integration_score"]),
        coherence=float(feature_map["phase_coherence"]),
        entropy=float(feature_map["normalized_intensity_entropy"]),
    )
    raw: dict[str, Any] = {"engine": "fallback", "reason": reason}
    if error is not None:
        raw["error"] = error
    return {
        "regime": regime,
        "metrics": {
            "normalized_intensity_entropy": float(feature_map["normalized_intensity_entropy"]),
            "phase_coherence": float(feature_map["phase_coherence"]),
            "integration_score": float(feature_map["integration_score"]),
        },
        "risks": {
            "collapse_risk": float(feature_map["collapse_risk"]),
            "fragmentation_risk": float(feature_map["fragmentation_risk"]),
        },
        "raw_result": raw,
    }


def _get_sce_bindings() -> tuple[Any, Any] | None:
    global _SCE_BINDINGS
    if _SCE_BINDINGS is not _UNSET:
        return _SCE_BINDINGS if isinstance(_SCE_BINDINGS, tuple) else None

    try:
        api_module = importlib.import_module("sce.api")
        predictor_module = importlib.import_module("sce.predictor")
        run_predict = getattr(api_module, "run_predict")
        predictor_input = getattr(predictor_module, "PredictorInput")
        _SCE_BINDINGS = (run_predict, predictor_input)
    except Exception:
        _SCE_BINDINGS = None

    return _SCE_BINDINGS if isinstance(_SCE_BINDINGS, tuple) else None


def is_available() -> bool:
    return _get_sce_bindings() is not None


def analyze_features(features: Any) -> dict[str, Any]:
    feature_map = _coerce_features(features)
    bindings = _get_sce_bindings()
    if bindings is None:
        return _fallback_result(feature_map, reason="sce_engine_unavailable")

    run_predict, predictor_input_cls = bindings
    mode = str(feature_map.get("sce_mode", "structural"))

    try:
        predictor_input = predictor_input_cls(
            faces=int(feature_map["faces"]),
            geometry=str(feature_map["geometry"]),
            mutation=float(feature_map["mutation"]),
            expansion=float(feature_map["expansion"]),
            collapse=float(feature_map["collapse"]),
            noise=float(feature_map["noise"]),
            target=feature_map.get("target"),
        )
        result = run_predict(predictor_input, mode=mode)
        raw_result = _to_plain_dict(result)
        regime = str(raw_result.get("regime", "unknown"))
        confidence = _safe_float(raw_result.get("confidence"), 0.0)
        behavior = str(raw_result.get("behavior", "unknown"))
    except Exception as exc:
        return _fallback_result(feature_map, reason="sce_engine_error", error=str(exc))

    return {
        "regime": regime,
        "metrics": {
            "normalized_intensity_entropy": float(feature_map["normalized_intensity_entropy"]),
            "phase_coherence": float(feature_map["phase_coherence"]),
            "integration_score": float(feature_map["integration_score"]),
            "confidence": confidence,
            "behavior": behavior,
        },
        "risks": {
            "collapse_risk": float(feature_map["collapse_risk"]),
            "fragmentation_risk": float(feature_map["fragmentation_risk"]),
        },
        "raw_result": raw_result,
    }


def analyze_field(field: np.ndarray, metrics: Any) -> dict[str, Any]:
    metrics_map = _to_plain_dict(metrics) if not isinstance(metrics, Mapping) else dict(metrics)
    field_array = np.asarray(field)
    features = {
        "faces": int(metrics_map.get("source_count", 6)),
        "phase_coherence": _safe_float(metrics_map.get("phase_coherence"), 0.5),
        "normalized_intensity_entropy": _safe_float(metrics_map.get("normalized_intensity_entropy"), 0.5),
        "integration_score": _safe_float(metrics_map.get("integration_score"), 0.5),
        "collapse_risk": _safe_float(metrics_map.get("collapse_risk"), 0.5),
        "fragmentation_risk": _safe_float(metrics_map.get("fragmentation_risk"), 0.5),
        "geometry": metrics_map.get("geometry"),
        "target": metrics_map.get("target"),
        "sce_mode": metrics_map.get("sce_mode", "structural"),
        "field_shape_x": int(field_array.shape[-1]) if field_array.ndim >= 1 else 1,
        "field_shape_y": int(field_array.shape[-2]) if field_array.ndim >= 2 else 1,
    }
    return analyze_features(features)
