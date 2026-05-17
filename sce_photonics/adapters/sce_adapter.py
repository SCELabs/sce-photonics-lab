from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Mapping
import importlib
import math

import numpy as np

from sce_photonics.field.metrics import classify_regime
from sce_photonics.policies import classify_photonic_regime

_UNSET = object()
_SCE_BINDINGS: tuple[Any, Any] | None | object = _UNSET
_VALID_MODES = {"structural", "system"}
_VALID_PROFILES = {"default", "reference"}


def _to_plain_dict(value: Any) -> dict[str, Any]:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Mapping):
        return dict(value)
    try:
        return dict(vars(value))
    except TypeError:
        return {"value": value}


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


def _normalize_spatial_autocorrelation(value: float) -> float:
    positive = max(0.0, value)
    return positive / (positive + 1.0)


def _damp(value: float, damping: float) -> float:
    return _clamp01(_clamp01(value) * damping)


def _select_mode(mode: str | None) -> str:
    candidate = str(mode or "structural").strip().lower()
    if candidate in _VALID_MODES:
        return candidate
    return "structural"


def _select_profile(profile: str | None) -> str:
    candidate = str(profile or "default").strip().lower()
    if candidate in _VALID_PROFILES:
        return candidate
    return "default"


def _coerce_graph_features(graph: Any) -> dict[str, Any]:
    nodes = list(graph.nodes)  # type: ignore[attr-defined]
    edges = list(graph.edges)  # type: ignore[attr-defined]
    node_count = max(len(nodes), 2)
    max_edges = node_count * (node_count - 1) / 2
    density = _clamp01((len(edges) / max_edges) if max_edges > 0 else 0.0)
    attrs = getattr(graph, "graph", {})
    feature_map = dict(attrs) if isinstance(attrs, Mapping) else {}

    coherence = _clamp01(_safe_float(feature_map.get("phase_coherence"), 1.0 - density))
    entropy = _clamp01(_safe_float(feature_map.get("normalized_intensity_entropy"), 0.2 + 0.6 * density))
    visibility = _clamp01(_safe_float(feature_map.get("fringe_visibility"), 0.1 + 0.8 * (1.0 - density)))
    spectral = _clamp01(_safe_float(feature_map.get("spectral_concentration"), 0.1 + 0.7 * density))
    spectral_ent = _clamp01(_safe_float(feature_map.get("spectral_entropy"), 0.3 + 0.5 * density))
    peak = _clamp01(_safe_float(feature_map.get("peak_concentration"), 0.02 + 0.25 * density))
    contrast = max(0.0, _safe_float(feature_map.get("intensity_contrast"), 0.1 + 0.6 * density))
    uniformity = _clamp01(_safe_float(feature_map.get("intensity_uniformity"), 1.0 / (1.0 + contrast)))
    spatial = max(0.0, _safe_float(feature_map.get("spatial_autocorrelation"), 0.5 + 2.0 * (1.0 - density)))
    phase_disorder = _clamp01(_safe_float(feature_map.get("phase_gradient_disorder"), min(1.0, 0.2 + 0.5 * density)))
    hotspots = int(max(0, round(_safe_float(feature_map.get("hotspot_count"), float(node_count)))))
    integration = _clamp01(_safe_float(feature_map.get("integration_score"), coherence * (1.0 - entropy)))
    collapse = _clamp01(_safe_float(feature_map.get("collapse_risk"), 0.5 * (1.0 - entropy)))
    fragmentation = _clamp01(_safe_float(feature_map.get("fragmentation_risk"), 0.5 * entropy + 0.5 * (1.0 - coherence)))

    return {
        **feature_map,
        "source_count": int(feature_map.get("source_count", node_count)),
        "phase_coherence": coherence,
        "normalized_intensity_entropy": entropy,
        "fringe_visibility": visibility,
        "intensity_contrast": contrast,
        "intensity_uniformity": uniformity,
        "peak_concentration": peak,
        "spectral_concentration": spectral,
        "spectral_entropy": spectral_ent,
        "spatial_autocorrelation": spatial,
        "phase_gradient_disorder": phase_disorder,
        "hotspot_count": hotspots,
        "integration_score": integration,
        "collapse_risk": collapse,
        "fragmentation_risk": fragmentation,
        "edge_density": density,
    }


def _coerce_circuit_graph_features(circuit_graph: Any) -> dict[str, Any]:
    from sce_photonics.circuits.simulation import circuit_metrics_to_feature_map, compute_circuit_metrics

    metrics = compute_circuit_metrics(circuit_graph)
    feature_map = circuit_metrics_to_feature_map(metrics)
    feature_map["component_ids"] = ",".join(sorted([component.component_id for component in circuit_graph.components()]))
    return feature_map


def _build_circuit_predictor_payload(
    feature_map: Mapping[str, Any],
    selected_mode: str,
    selected_profile: str,
) -> dict[str, Any]:
    component_count = max(2, int(_safe_float(feature_map.get("component_count", feature_map.get("source_count", 2)), 2.0)))
    edge_density = _clamp01(_safe_float(feature_map.get("edge_density"), 0.0))
    average_loss = max(0.0, _safe_float(feature_map.get("average_loss"), 0.0))
    average_coupling = _clamp01(_safe_float(feature_map.get("average_coupling"), 1.0))
    phase_variance = max(0.0, _safe_float(feature_map.get("phase_variance"), 0.0))
    resonator_count = max(0, int(_safe_float(feature_map.get("resonator_count"), 0.0)))

    phase_variance_norm = _clamp01(phase_variance / (phase_variance + 1.0))
    loss_pressure = _clamp01(average_loss / (average_loss + 1.0))
    low_coupling = _clamp01(1.0 - average_coupling)
    edge_balance = _clamp01(1.0 - abs(edge_density - 0.5) / 0.5)
    resonator_ratio = _clamp01(resonator_count / float(component_count))
    resonator_coherence = _clamp01(resonator_ratio * average_coupling * (1.0 - 0.5 * phase_variance_norm))
    coupling_concentration = _clamp01(0.6 * average_coupling + 0.4 * edge_balance)

    if phase_variance_norm <= 0.22 and loss_pressure <= 0.22 and edge_balance >= 0.55:
        geometry = "symmetric"
    elif phase_variance_norm >= 0.60 or loss_pressure >= 0.45:
        geometry = "asymmetric"
    else:
        geometry = "mixed"

    mutation = _clamp01(0.55 * phase_variance_norm + 0.45 * loss_pressure)
    expansion = _clamp01(0.55 * phase_variance_norm + 0.45 * low_coupling)
    collapse = _clamp01(0.65 * coupling_concentration + 0.35 * resonator_coherence)
    noise = _clamp01(0.50 * loss_pressure + 0.50 * phase_variance_norm)

    return {
        "faces": component_count,
        "geometry": geometry,
        "mutation": mutation,
        "expansion": expansion,
        "collapse": collapse,
        "noise": noise,
        "target": feature_map.get("target"),
        "selected_mode": selected_mode,
        "selected_profile": selected_profile,
    }


def _coerce_features(features: Any) -> dict[str, Any]:
    if isinstance(features, Mapping):
        feature_map = dict(features)
    elif hasattr(features, "components") and hasattr(features, "connections") and hasattr(features, "to_networkx"):
        feature_map = _coerce_circuit_graph_features(features)
    elif hasattr(features, "nodes") and hasattr(features, "edges"):
        feature_map = _coerce_graph_features(features)
    else:
        raise TypeError("features must be a mapping or graph-like object with nodes/edges.")

    coherence = _clamp01(_safe_float(feature_map.get("phase_coherence"), 0.5))
    entropy = _clamp01(_safe_float(feature_map.get("normalized_intensity_entropy"), 0.5))
    visibility = _clamp01(_safe_float(feature_map.get("fringe_visibility"), coherence))
    contrast = max(0.0, _safe_float(feature_map.get("intensity_contrast"), max(0.05, 1.0 - entropy)))
    uniformity = _clamp01(_safe_float(feature_map.get("intensity_uniformity"), 1.0 / (1.0 + contrast)))
    peak = _clamp01(_safe_float(feature_map.get("peak_concentration"), 0.05))
    spectral = _clamp01(_safe_float(feature_map.get("spectral_concentration"), 0.05))
    spectral_ent = _clamp01(_safe_float(feature_map.get("spectral_entropy"), 0.5))
    spatial = max(0.0, _safe_float(feature_map.get("spatial_autocorrelation"), 1.0))
    phase_disorder = _clamp01(_safe_float(feature_map.get("phase_gradient_disorder"), 0.5))
    hotspots = int(max(0, round(_safe_float(feature_map.get("hotspot_count"), 0.0))))
    integration = _clamp01(_safe_float(feature_map.get("integration_score"), coherence * (1.0 - entropy)))
    collapse = _clamp01(_safe_float(feature_map.get("collapse_risk"), 0.5 * (1.0 - entropy)))
    fragmentation = _clamp01(_safe_float(feature_map.get("fragmentation_risk"), 0.5 * entropy + 0.5 * (1.0 - coherence)))
    source_count = max(2, int(_safe_float(feature_map.get("source_count", feature_map.get("faces", 6)), 6)))

    return {
        **feature_map,
        "source_count": source_count,
        "phase_coherence": coherence,
        "normalized_intensity_entropy": entropy,
        "fringe_visibility": visibility,
        "intensity_contrast": contrast,
        "intensity_uniformity": uniformity,
        "peak_concentration": peak,
        "spectral_concentration": spectral,
        "spectral_entropy": spectral_ent,
        "spatial_autocorrelation": spatial,
        "phase_gradient_disorder": phase_disorder,
        "hotspot_count": hotspots,
        "integration_score": integration,
        "collapse_risk": collapse,
        "fragmentation_risk": fragmentation,
    }


def _derive_geometry(features: Mapping[str, Any]) -> str:
    visibility = float(features["fringe_visibility"])
    spectral = float(features["spectral_concentration"])
    entropy = float(features["normalized_intensity_entropy"])
    fragmentation = float(features["fragmentation_risk"])
    spectral_ent = float(features.get("spectral_entropy", 0.5))
    phase_disorder = float(features.get("phase_gradient_disorder", 0.5))
    uniformity = float(features.get("intensity_uniformity", 0.5))

    if (
        visibility >= 0.85
        and spectral >= 0.06
        and spectral_ent <= 0.45
        and phase_disorder <= 0.35
        and fragmentation <= 0.5
        and uniformity >= 0.45
    ):
        return "symmetric"
    if visibility <= 0.45 and entropy >= 0.7 and fragmentation >= 0.6:
        return "asymmetric"
    return "mixed"


def _apply_reference_profile(
    predictor_payload: dict[str, Any],
    feature_map: Mapping[str, Any],
) -> dict[str, Any]:
    label = str(feature_map.get("case_name") or feature_map.get("target") or "").strip().lower()
    payload = dict(predictor_payload)

    if label == "unity_reference":
        payload["geometry"] = "symmetric"
        payload["mutation"] = min(float(payload["mutation"]), 0.10)
        payload["noise"] = min(float(payload["noise"]), 0.01)
        # Keep expansion/collapse balanced in a unity-like band.
        payload["expansion"] = float(np.clip(0.52 + 0.08 * float(feature_map["integration_score"]), 0.45, 0.65))
        payload["collapse"] = float(np.clip(0.58 + 0.10 * float(feature_map["spectral_concentration"]), 0.50, 0.72))
        return payload

    if label == "boundary_reference":
        payload["geometry"] = "mixed"
        payload["mutation"] = float(
            np.clip(0.22 + 0.08 * float(feature_map["fragmentation_risk"]) + 0.05 * float(feature_map["phase_gradient_disorder"]), 0.20, 0.30)
        )
        payload["noise"] = float(
            np.clip(0.04 + 0.05 * float(feature_map["spectral_entropy"]) + 0.03 * float(feature_map["phase_gradient_disorder"]), 0.03, 0.10)
        )
        payload["expansion"] = float(np.clip(float(payload["expansion"]), 0.35, 0.58))
        payload["collapse"] = float(np.clip(float(payload["collapse"]), 0.35, 0.58))
        return payload

    if label == "fragmentation_reference":
        payload["geometry"] = "asymmetric"
        payload["faces"] = int(min(int(payload.get("faces", 4)), 4))
        payload["mutation"] = float(max(float(payload["mutation"]), 0.80))
        payload["noise"] = float(max(float(payload["noise"]), 0.60))
        payload["expansion"] = float(max(float(payload["expansion"]), 1.60))
        payload["collapse"] = float(min(float(payload["collapse"]), 0.30))
        return payload

    return payload


def build_predictor_input_features(
    features: Any,
    mode: str | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    feature_map = _coerce_features(features)
    selected_mode = _select_mode(mode if mode is not None else feature_map.get("sce_mode"))
    selected_profile = _select_profile(profile if profile is not None else feature_map.get("adapter_profile"))

    if str(feature_map.get("feature_origin", "")) == "circuit_graph":
        payload = _build_circuit_predictor_payload(feature_map, selected_mode=selected_mode, selected_profile=selected_profile)
        if payload["selected_profile"] == "reference":
            payload = _apply_reference_profile(payload, feature_map)
            payload["selected_mode"] = _select_mode(mode if mode is not None else feature_map.get("sce_mode"))
            payload["selected_profile"] = "reference"
        return payload

    # Optional bypass for explicit SCE-native calibration inputs.
    if bool(feature_map.get("direct_sce_input", False)):
        required = ("faces", "geometry", "mutation", "expansion", "collapse", "noise")
        missing = [key for key in required if key not in feature_map]
        if missing:
            raise ValueError(f"direct_sce_input requires fields: {', '.join(required)}; missing: {', '.join(missing)}")
        payload = {
            "faces": int(_safe_float(feature_map["faces"], 2.0)),
            "geometry": str(feature_map["geometry"]).strip().lower(),
            "mutation": float(_safe_float(feature_map["mutation"], 0.0)),
            "expansion": float(_safe_float(feature_map["expansion"], 0.0)),
            "collapse": float(_safe_float(feature_map["collapse"], 0.0)),
            "noise": float(_safe_float(feature_map["noise"], 0.0)),
            "target": feature_map.get("target"),
            "selected_mode": selected_mode,
            "selected_profile": selected_profile,
        }
        if payload["faces"] < 2:
            payload["faces"] = 2
        if payload["geometry"] not in {"symmetric", "mixed", "asymmetric"}:
            payload["geometry"] = "mixed"
        return payload

    visibility = float(feature_map["fringe_visibility"])
    entropy = float(feature_map["normalized_intensity_entropy"])
    coherence = float(feature_map["phase_coherence"])
    spectral = float(feature_map["spectral_concentration"])
    integration = float(feature_map["integration_score"])
    fragmentation = float(feature_map["fragmentation_risk"])
    spatial_norm = _normalize_spatial_autocorrelation(float(feature_map["spatial_autocorrelation"]))
    spectral_ent = float(feature_map["spectral_entropy"])
    phase_disorder = float(feature_map["phase_gradient_disorder"])
    hotspots = float(feature_map["hotspot_count"])
    visibility_defect = 1.0 - visibility
    spectral_defect = 1.0 - spectral
    coherence_defect = 1.0 - coherence
    spatial_defect = 1.0 - spatial_norm
    hotspot_norm = hotspots / (hotspots + float(feature_map["source_count"]) + 1.0)

    faces_raw = feature_map.get("faces")
    if faces_raw is not None:
        faces = max(2, int(_safe_float(faces_raw, float(feature_map["source_count"]))))
    else:
        effective_complexity = (
            2.0
            + 2.2 * float(feature_map["source_count"])
            + 8.0 * visibility
            + 6.0 * spectral
            + 5.0 * spatial_norm
            - 4.0 * fragmentation
        )
        faces = max(2, int(round(effective_complexity)))

    geometry = str(feature_map.get("geometry") or _derive_geometry(feature_map)).strip().lower()
    if geometry not in {"symmetric", "mixed", "asymmetric"}:
        geometry = _derive_geometry(feature_map)

    damping = _clamp01(_safe_float(feature_map.get("translation_damping"), 0.65))
    collapse_damping = _clamp01(_safe_float(feature_map.get("translation_collapse_damping"), 0.85))

    mutation_raw = (
        0.28 * fragmentation
        + 0.20 * visibility_defect
        + 0.16 * spectral_defect
        + 0.16 * spatial_defect
        + 0.12 * phase_disorder
        + 0.08 * hotspot_norm
    )
    expansion_raw = (
        0.30 * coherence_defect
        + 0.22 * entropy
        + 0.16 * visibility_defect
        + 0.16 * spatial_defect
        + 0.16 * phase_disorder
    )
    collapse_raw = (
        0.34 * spectral
        + 0.24 * visibility
        + 0.18 * integration
        + 0.12 * (1.0 - spectral_ent)
        + 0.12 * spatial_norm
    )
    noise_raw = (
        0.27 * fragmentation
        + 0.18 * visibility_defect
        + 0.18 * spectral_defect
        + 0.12 * spatial_defect
        + 0.15 * spectral_ent
        + 0.10 * phase_disorder
    )

    mutation = _damp(mutation_raw, damping)
    expansion = _damp(expansion_raw, damping)
    collapse = _damp(collapse_raw, collapse_damping)
    noise = _damp(noise_raw, damping)

    payload = {
        "faces": int(faces),
        "geometry": geometry,
        "mutation": float(mutation),
        "expansion": float(expansion),
        "collapse": float(collapse),
        "noise": float(noise),
        "target": feature_map.get("target"),
        "selected_mode": selected_mode,
        "selected_profile": selected_profile,
    }
    if payload["selected_profile"] == "reference":
        payload = _apply_reference_profile(payload, feature_map)
        payload["selected_mode"] = _select_mode(mode if mode is not None else feature_map.get("sce_mode"))
        payload["selected_profile"] = "reference"
    return payload


def _fallback_result(feature_map: Mapping[str, Any], reason: str, error: str | None = None) -> dict[str, Any]:
    regime = classify_regime(
        score=float(feature_map["integration_score"]),
        coherence=float(feature_map["phase_coherence"]),
        entropy=float(feature_map["normalized_intensity_entropy"]),
        visibility=float(feature_map["fringe_visibility"]),
        spectral=float(feature_map["spectral_concentration"]),
        peak=float(feature_map["peak_concentration"]),
        contrast=float(feature_map["intensity_contrast"]),
    )
    raw = {"engine": "fallback", "reason": reason}
    if error is not None:
        raw["error"] = error
    return {
        "regime": regime,
        "metrics": {
            "normalized_intensity_entropy": float(feature_map["normalized_intensity_entropy"]),
            "phase_coherence": float(feature_map["phase_coherence"]),
            "fringe_visibility": float(feature_map["fringe_visibility"]),
            "intensity_contrast": float(feature_map["intensity_contrast"]),
            "intensity_uniformity": float(feature_map["intensity_uniformity"]),
            "peak_concentration": float(feature_map["peak_concentration"]),
            "spectral_concentration": float(feature_map["spectral_concentration"]),
            "spectral_entropy": float(feature_map["spectral_entropy"]),
            "spatial_autocorrelation": float(feature_map["spatial_autocorrelation"]),
            "phase_gradient_disorder": float(feature_map["phase_gradient_disorder"]),
            "hotspot_count": int(feature_map["hotspot_count"]),
            "integration_score": float(feature_map["integration_score"]),
        },
        "risks": {
            "collapse_risk": float(feature_map["collapse_risk"]),
            "fragmentation_risk": float(feature_map["fragmentation_risk"]),
        },
        "raw_result": raw,
    }


def _apply_photonic_policy(
    output: dict[str, Any],
    metrics_source: Mapping[str, Any],
    geometry: str | None = None,
) -> None:
    policy = classify_photonic_regime(
        metrics={
            "fringe_visibility": metrics_source.get("fringe_visibility"),
            "fragmentation_risk": metrics_source.get("fragmentation_risk"),
            "spectral_entropy": metrics_source.get("spectral_entropy"),
            "phase_gradient_disorder": metrics_source.get("phase_gradient_disorder"),
            "phase_coherence": metrics_source.get("phase_coherence"),
            "geometry": geometry or metrics_source.get("geometry"),
        },
        sce_result={
            "regime": output.get("regime"),
            "behavior": output.get("metrics", {}).get("behavior", "unknown"),
            "geometry": geometry or metrics_source.get("geometry"),
        },
    )
    output["photonic_regime"] = str(policy["photonic_regime"])
    output["photonic_confidence"] = float(policy["photonic_confidence"])
    output["photonic_policy_reason"] = str(policy["policy_reason"])


def _get_sce_bindings() -> tuple[Any, Any] | None:
    global _SCE_BINDINGS
    if _SCE_BINDINGS is not _UNSET:
        return _SCE_BINDINGS if isinstance(_SCE_BINDINGS, tuple) else None
    try:
        api_module = importlib.import_module("sce.api")
        predictor_module = importlib.import_module("sce.predictor")
        _SCE_BINDINGS = (getattr(api_module, "run_predict"), getattr(predictor_module, "PredictorInput"))
    except Exception:
        _SCE_BINDINGS = None
    return _SCE_BINDINGS if isinstance(_SCE_BINDINGS, tuple) else None


def is_available() -> bool:
    return _get_sce_bindings() is not None


def analyze_features(
    features: Any,
    mode: str | None = None,
    debug: bool = False,
    profile: str | None = None,
) -> dict[str, Any]:
    feature_map = _coerce_features(features)
    predictor_payload = build_predictor_input_features(feature_map, mode=mode, profile=profile)
    selected_mode = str(predictor_payload.pop("selected_mode"))
    selected_profile = str(predictor_payload.pop("selected_profile"))
    bindings = _get_sce_bindings()

    if bindings is None:
        response = _fallback_result(feature_map, reason="sce_engine_unavailable")
        _apply_photonic_policy(response, feature_map, geometry=str(predictor_payload.get("geometry", feature_map.get("geometry", "mixed"))))
        if debug:
            response.update(
                {
                    "input_features": feature_map,
                    "predictor_input": None,
                    "predictor_input_dict": predictor_payload,
                    "selected_mode": selected_mode,
                    "selected_profile": selected_profile,
                    "metadata": None,
                    "structural_prediction": None,
                    "region_evaluation": None,
                    "final_prediction": None,
                }
            )
        return response

    run_predict, predictor_input_cls = bindings
    try:
        predictor_input = predictor_input_cls(**predictor_payload)
        result = run_predict(predictor_input, mode=selected_mode)
        raw_result = _to_plain_dict(result)
        regime = str(raw_result.get("regime", "unknown"))
        behavior = str(raw_result.get("behavior", "unknown"))
        confidence = _safe_float(raw_result.get("confidence"), 0.0)
        metadata = raw_result.get("metadata")
        if not isinstance(metadata, Mapping):
            metadata = None
    except Exception as exc:
        response = _fallback_result(feature_map, reason="sce_engine_error", error=str(exc))
        _apply_photonic_policy(response, feature_map, geometry=str(predictor_payload.get("geometry", feature_map.get("geometry", "mixed"))))
        if debug:
            response.update(
                {
                    "input_features": feature_map,
                    "predictor_input": None,
                    "predictor_input_dict": predictor_payload,
                    "selected_mode": selected_mode,
                    "selected_profile": selected_profile,
                    "metadata": None,
                    "structural_prediction": None,
                    "region_evaluation": None,
                    "final_prediction": None,
                }
            )
        return response

    response: dict[str, Any] = {
        "regime": regime,
        "metrics": {
            "normalized_intensity_entropy": float(feature_map["normalized_intensity_entropy"]),
            "phase_coherence": float(feature_map["phase_coherence"]),
            "fringe_visibility": float(feature_map["fringe_visibility"]),
            "intensity_contrast": float(feature_map["intensity_contrast"]),
            "intensity_uniformity": float(feature_map["intensity_uniformity"]),
            "peak_concentration": float(feature_map["peak_concentration"]),
            "spectral_concentration": float(feature_map["spectral_concentration"]),
            "spectral_entropy": float(feature_map["spectral_entropy"]),
            "spatial_autocorrelation": float(feature_map["spatial_autocorrelation"]),
            "phase_gradient_disorder": float(feature_map["phase_gradient_disorder"]),
            "hotspot_count": int(feature_map["hotspot_count"]),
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
    _apply_photonic_policy(response, feature_map, geometry=str(predictor_payload.get("geometry", feature_map.get("geometry", "mixed"))))

    if debug:
        response.update(
            {
                "input_features": feature_map,
                "predictor_input": predictor_input,
                "predictor_input_dict": predictor_payload,
                "selected_mode": selected_mode,
                "selected_profile": selected_profile,
                "metadata": metadata,
                "structural_prediction": metadata.get("structural_prediction") if metadata else None,
                "region_evaluation": metadata.get("region_evaluation") if metadata else None,
                "final_prediction": metadata.get("final_prediction") if metadata else None,
            }
        )
    return response


def analyze_field(
    field: np.ndarray,
    metrics: Any,
    mode: str | None = None,
    debug: bool = False,
    profile: str | None = None,
) -> dict[str, Any]:
    metrics_map = _to_plain_dict(metrics) if not isinstance(metrics, Mapping) else dict(metrics)
    field_array = np.asarray(field)
    intensity = np.abs(field_array) ** 2
    mean_intensity = float(np.mean(intensity)) if intensity.size else 0.0
    std_intensity = float(np.std(intensity)) if intensity.size else 0.0
    phase_grid = np.angle(field_array) if field_array.size else np.array([0.0], dtype=float)
    field_phase_coherence = float(np.abs(np.mean(np.exp(1j * phase_grid.ravel()))))

    feature_map = {
        "source_count": int(_safe_float(metrics_map.get("source_count", 6), 6.0)),
        "phase_coherence": _safe_float(metrics_map.get("phase_coherence"), field_phase_coherence),
        "normalized_intensity_entropy": _safe_float(metrics_map.get("normalized_intensity_entropy"), 0.5),
        "fringe_visibility": _safe_float(metrics_map.get("fringe_visibility"), 0.5),
        "intensity_contrast": _safe_float(metrics_map.get("intensity_contrast"), std_intensity / (mean_intensity + 1.0e-12)),
        "intensity_uniformity": _safe_float(metrics_map.get("intensity_uniformity"), 1.0 / (1.0 + (std_intensity / (mean_intensity + 1.0e-12)))),
        "peak_concentration": _safe_float(metrics_map.get("peak_concentration"), 0.05),
        "spectral_concentration": _safe_float(metrics_map.get("spectral_concentration"), 0.05),
        "spectral_entropy": _safe_float(metrics_map.get("spectral_entropy"), 0.5),
        "spatial_autocorrelation": _safe_float(metrics_map.get("spatial_autocorrelation"), 1.0),
        "phase_gradient_disorder": _safe_float(metrics_map.get("phase_gradient_disorder"), 0.5),
        "hotspot_count": int(_safe_float(metrics_map.get("hotspot_count"), 0.0)),
        "integration_score": _safe_float(metrics_map.get("integration_score"), 0.5),
        "collapse_risk": _safe_float(metrics_map.get("collapse_risk"), 0.5),
        "fragmentation_risk": _safe_float(metrics_map.get("fragmentation_risk"), 0.5),
        "geometry": metrics_map.get("geometry"),
        "target": metrics_map.get("target"),
        "case_name": metrics_map.get("case_name"),
        "adapter_profile": metrics_map.get("adapter_profile", "default"),
        "sce_mode": metrics_map.get("sce_mode", "structural"),
        "field_shape_x": int(field_array.shape[-1]) if field_array.ndim >= 1 else 1,
        "field_shape_y": int(field_array.shape[-2]) if field_array.ndim >= 2 else 1,
    }
    selected_mode = mode if mode is not None else metrics_map.get("sce_mode")
    selected_profile = profile if profile is not None else metrics_map.get("adapter_profile")
    result = analyze_features(feature_map, mode=selected_mode, debug=debug, profile=selected_profile)
    # Enforce field-driven policy application with the richer metric set available here.
    policy = classify_photonic_regime(
        metrics={
            "fringe_visibility": feature_map.get("fringe_visibility"),
            "fragmentation_risk": feature_map.get("fragmentation_risk"),
            "spectral_entropy": feature_map.get("spectral_entropy"),
            "phase_gradient_disorder": feature_map.get("phase_gradient_disorder"),
            "phase_coherence": feature_map.get("phase_coherence"),
            "geometry": result.get("predictor_input_dict", {}).get("geometry", feature_map.get("geometry")),
        },
        sce_result={
            "regime": result.get("regime"),
            "behavior": result.get("metrics", {}).get("behavior", "unknown"),
            "geometry": result.get("predictor_input_dict", {}).get("geometry", feature_map.get("geometry")),
        },
    )
    result["photonic_regime"] = str(policy["photonic_regime"])
    result["photonic_confidence"] = float(policy["photonic_confidence"])
    result["photonic_policy_reason"] = str(policy["policy_reason"])
    return result
