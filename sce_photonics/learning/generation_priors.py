from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

_PRIOR_SCHEMA_VERSION = 1
_PRIOR_KIND = "generation_priors_v1"
_KNOWN_MOTIFS = ("hub_like", "mesh_like", "ring_like", "chain_like", "sparse_random", "dense_random")
_TARGET_BOUNDS = {
    "average_coupling": {"min": 0.45, "max": 0.90, "min_span": 0.05, "default_target": 0.665},
    "average_loss": {"min": 0.05, "max": 0.35, "min_span": 0.04, "default_target": 0.17},
    "phase_variance": {"min": 0.01, "max": 0.55, "min_span": 0.06, "default_target": 0.10},
    "edge_density": {"min": 0.08, "max": 0.65, "min_span": 0.07, "default_target": 0.30},
}


def _clamp(value: float, lower: float, upper: float) -> float:
    return float(np.clip(value, lower, upper))


def _as_float(row: dict[str, object], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _preferred_score_field(rows: Iterable[dict[str, object]]) -> str:
    for row in rows:
        if "adjusted_validation_score" in row:
            return "adjusted_validation_score"
    return "validation_score"


def _validated_rows_sorted(rows: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    rows_list = [dict(row) for row in rows]
    score_field = _preferred_score_field(rows_list)
    validated_rows = [dict(row) for row in rows_list if "validation_score" in row]
    validated_rows.sort(
        key=lambda row: (
            _as_float(row, score_field),
            _as_float(row, "photonic_confidence"),
            _as_float(row, "combined_confidence"),
            str(row.get("circuit_id", "")),
        ),
        reverse=True,
    )
    return validated_rows


def _build_target_stat(top_rows: list[dict[str, object]], weights: np.ndarray, field: str) -> dict[str, float]:
    bounds = dict(_TARGET_BOUNDS[field])
    lower = float(bounds["min"])
    upper = float(bounds["max"])
    min_span = float(bounds["min_span"])

    values = np.array([_as_float(row, field, float(bounds["default_target"])) for row in top_rows], dtype=float)
    mean = float(np.average(values, weights=weights))
    variance = float(np.average(np.square(values - mean), weights=weights))
    std = float(np.sqrt(max(0.0, variance)))

    target = _clamp(mean, lower, upper)
    half_span = max(min_span * 0.5, 1.5 * std)
    range_min = _clamp(target - half_span, lower, upper)
    range_max = _clamp(target + half_span, lower, upper)

    if range_max - range_min < min_span:
        centered_half = min_span * 0.5
        range_min = _clamp(target - centered_half, lower, upper)
        range_max = _clamp(target + centered_half, lower, upper)
    if range_max <= range_min:
        range_min = lower
        range_max = min(upper, lower + min_span)
        target = _clamp(target, range_min, range_max)

    return {
        "target": target,
        "min": range_min,
        "max": range_max,
        "observed_std": std,
    }


def _parse_mismatch_types(row: dict[str, object]) -> list[str]:
    labels = [item.strip() for item in str(row.get("mismatch_types", "")).split(",") if item.strip()]
    return labels or ["none"]


def learn_generation_priors(rows: Iterable[dict[str, object]], top_n: int = 25) -> dict[str, object]:
    if top_n <= 0:
        raise ValueError("top_n must be a positive integer.")

    rows_list = [dict(row) for row in rows]
    score_field = _preferred_score_field(rows_list)
    validated_rows = _validated_rows_sorted(rows_list)
    if not validated_rows:
        raise ValueError("No validated rows available to learn generation priors.")

    selected_count = min(top_n, len(validated_rows))
    top_rows = validated_rows[:selected_count]
    weights = np.array([float(selected_count - idx) for idx in range(selected_count)], dtype=float)

    targets = {
        field: _build_target_stat(top_rows, weights=weights, field=field)
        for field in ("average_coupling", "average_loss", "phase_variance", "edge_density")
    }

    weighted_top_validation_mean = float(
        np.average(np.array([_as_float(row, score_field) for row in top_rows], dtype=float), weights=weights)
    )
    total_weight = float(np.sum(weights))

    weighted_motif_counts: dict[str, float] = {motif: 0.0 for motif in _KNOWN_MOTIFS}
    weighted_motif_validation: dict[str, float] = {motif: 0.0 for motif in _KNOWN_MOTIFS}
    for idx, row in enumerate(top_rows):
        motif = str(row.get("graph_motif") or row.get("motif_type") or "unknown")
        if motif not in weighted_motif_counts:
            weighted_motif_counts[motif] = 0.0
            weighted_motif_validation[motif] = 0.0
        row_weight = float(weights[idx])
        weighted_motif_counts[motif] += row_weight
        weighted_motif_validation[motif] += row_weight * _as_float(row, score_field)

    motif_preferences: dict[str, dict[str, float]] = {}
    for motif in sorted(weighted_motif_counts.keys()):
        weighted_count = float(weighted_motif_counts[motif])
        weighted_mean_validation = (
            float(weighted_motif_validation[motif] / weighted_count) if weighted_count > 0.0 else weighted_top_validation_mean
        )
        prevalence = weighted_count / total_weight if total_weight > 0.0 else 0.0
        relative_validation = weighted_mean_validation - weighted_top_validation_mean
        score = _clamp(prevalence + 0.5 * relative_validation, 0.0, 1.0)
        motif_preferences[motif] = {
            "weighted_count": weighted_count,
            "weighted_validation_mean": weighted_mean_validation,
            "score": score,
        }

    all_mismatch_counts: Counter[str] = Counter()
    top_mismatch_counts: Counter[str] = Counter()
    for row in validated_rows:
        all_mismatch_counts.update(_parse_mismatch_types(row))
    for row in top_rows:
        top_mismatch_counts.update(_parse_mismatch_types(row))

    all_count_denom = float(len(validated_rows))
    top_count_denom = float(len(top_rows))
    penalties: dict[str, float] = {}
    for label in sorted(set(all_mismatch_counts.keys()) | set(top_mismatch_counts.keys())):
        if label == "none":
            penalties[label] = 0.0
            continue
        all_ratio = float(all_mismatch_counts[label]) / all_count_denom if all_count_denom > 0.0 else 0.0
        top_ratio = float(top_mismatch_counts[label]) / top_count_denom if top_count_denom > 0.0 else 0.0
        penalties[label] = _clamp(all_ratio - top_ratio, 0.0, 1.0)

    return {
        "kind": _PRIOR_KIND,
        "schema_version": _PRIOR_SCHEMA_VERSION,
        "learned_from": {
            "row_count": int(len(validated_rows)),
            "top_n_requested": int(top_n),
            "top_n_used": int(selected_count),
            "rank_by": "adjusted_validated" if score_field == "adjusted_validation_score" else "validated",
            "score_field": score_field,
        },
        "targets": targets,
        "motif_preferences": motif_preferences,
        "mismatch_counts": {
            "all": dict(all_mismatch_counts),
            "top": dict(top_mismatch_counts),
        },
        "mismatch_penalties": penalties,
    }


def save_generation_priors(priors: dict[str, object], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(priors, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _validate_loaded_priors(payload: dict[str, object], path: Path) -> None:
    if str(payload.get("kind", "")) != _PRIOR_KIND:
        raise ValueError(f"Invalid generation priors file '{path}': unsupported kind.")
    if int(payload.get("schema_version", -1)) != _PRIOR_SCHEMA_VERSION:
        raise ValueError(f"Invalid generation priors file '{path}': unsupported schema_version.")

    targets = payload.get("targets")
    if not isinstance(targets, dict):
        raise ValueError(f"Invalid generation priors file '{path}': missing targets.")

    required = ("average_coupling", "average_loss", "phase_variance", "edge_density")
    for key in required:
        item = targets.get(key)
        if not isinstance(item, dict):
            raise ValueError(f"Invalid generation priors file '{path}': missing targets.{key}.")
        try:
            minimum = float(item["min"])
            maximum = float(item["max"])
            target = float(item["target"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Invalid generation priors file '{path}': invalid targets.{key} values.") from None
        if maximum < minimum or target < minimum or target > maximum:
            raise ValueError(f"Invalid generation priors file '{path}': inconsistent targets.{key} range.")

    if not isinstance(payload.get("motif_preferences"), dict):
        raise ValueError(f"Invalid generation priors file '{path}': missing motif_preferences.")
    if not isinstance(payload.get("mismatch_penalties"), dict):
        raise ValueError(f"Invalid generation priors file '{path}': missing mismatch_penalties.")


def load_generation_priors(path: Path) -> dict[str, object]:
    if not path.exists():
        raise ValueError(f"Generation priors file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid generation priors file '{path}': not valid JSON ({exc}).") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid generation priors file '{path}': top-level JSON must be an object.")
    _validate_loaded_priors(payload, path=path)
    return payload


def summarize_generation_priors(priors: dict[str, object]) -> list[str]:
    targets = dict(priors.get("targets", {}))

    def _fmt_target(name: str) -> str:
        item = dict(targets.get(name, {}))
        return (
            f"{name}: target={float(item.get('target', 0.0)):.4f}, "
            f"range=[{float(item.get('min', 0.0)):.4f}, {float(item.get('max', 0.0)):.4f}]"
        )

    summary = [
        _fmt_target("average_coupling"),
        _fmt_target("average_loss"),
        _fmt_target("phase_variance"),
        _fmt_target("edge_density"),
    ]

    motif_preferences = dict(priors.get("motif_preferences", {}))
    top_motifs = sorted(
        motif_preferences.items(),
        key=lambda item: float(dict(item[1]).get("score", 0.0)),
        reverse=True,
    )[:3]
    if top_motifs:
        motif_text = ", ".join(
            [f"{name}={float(dict(values).get('score', 0.0)):.3f}" for name, values in top_motifs]
        )
        summary.append(f"motif preference scores (top 3): {motif_text}")

    mismatch_penalties = dict(priors.get("mismatch_penalties", {}))
    non_zero_penalties = [(name, float(value)) for name, value in mismatch_penalties.items() if float(value) > 0.0]
    non_zero_penalties.sort(key=lambda item: item[1], reverse=True)
    if non_zero_penalties:
        penalties_text = ", ".join([f"{name}={value:.3f}" for name, value in non_zero_penalties[:3]])
        summary.append(f"mismatch penalties: {penalties_text}")
    else:
        summary.append("mismatch penalties: none")

    return summary


def resolve_simulation_aligned_prior_controls(priors: dict[str, object], motif_type: str) -> dict[str, object]:
    targets = dict(priors.get("targets", {}))
    motif_preferences = dict(priors.get("motif_preferences", {}))
    mismatch_penalties = dict(priors.get("mismatch_penalties", {}))

    resolved_targets = {}
    for name, bounds in _TARGET_BOUNDS.items():
        target_payload = dict(targets.get(name, {}))
        minimum = _clamp(float(target_payload.get("min", bounds["min"])), float(bounds["min"]), float(bounds["max"]))
        maximum = _clamp(float(target_payload.get("max", bounds["max"])), float(bounds["min"]), float(bounds["max"]))
        if maximum < minimum:
            minimum, maximum = maximum, minimum
        target = _clamp(float(target_payload.get("target", bounds["default_target"])), minimum, maximum)
        resolved_targets[name] = {"min": minimum, "target": target, "max": maximum}

    motif_score = float(dict(motif_preferences.get(motif_type, {})).get("score", 0.5))
    motif_score = _clamp(motif_score, 0.0, 1.0)
    penalty_strength = float(
        np.mean(
            [
                float(mismatch_penalties.get("high_coupling_high_phase_disorder", 0.0)),
                float(mismatch_penalties.get("hub_concentrated_phase_divergent", 0.0)),
                float(mismatch_penalties.get("boundary_vs_fragmented", 0.0)),
            ]
        )
    )
    penalty_strength = _clamp(penalty_strength, 0.0, 1.0)

    edge_density_target = float(resolved_targets["edge_density"]["target"])
    edge_density_scaling = _clamp(0.80 * (edge_density_target / 0.30), 0.60, 0.95)
    hub_backlink_probability = _clamp(
        0.20 * (1.0 - 0.50 * penalty_strength) * (0.85 + 0.30 * motif_score),
        0.05,
        0.30,
    )
    phase_shifter_extra_weight = 2 if penalty_strength >= 0.10 else 1

    return {
        "targets": resolved_targets,
        "motif_preference_score": motif_score,
        "mismatch_penalty_strength": penalty_strength,
        "edge_density_scaling": edge_density_scaling,
        "hub_backlink_probability": hub_backlink_probability,
        "phase_shifter_extra_weight": phase_shifter_extra_weight,
    }
