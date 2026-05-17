from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from experiments.result_utils import write_csv_rows
from sce_photonics.adapters.sce_adapter import analyze_features, is_available as sce_is_available


REFERENCE_CASES: list[dict[str, object]] = [
    {
        "case_name": "unity_symmetric_balanced",
        "faces": 8,
        "geometry": "symmetric",
        "collapse": 1.0,
        "expansion": 1.0,
        "mutation": 0.05,
        "noise": 0.005,
    },
    {
        "case_name": "unity_collapse_dominant",
        "faces": 6,
        "geometry": "symmetric",
        "collapse": 1.4,
        "expansion": 0.8,
        "mutation": 0.05,
        "noise": 0.005,
    },
    {
        "case_name": "boundary_mixed_balanced",
        "faces": 6,
        "geometry": "mixed",
        "collapse": 1.0,
        "expansion": 1.0,
        "mutation": 0.15,
        "noise": 0.03,
    },
    {
        "case_name": "oscillation_band",
        "faces": 4,
        "geometry": "mixed",
        "collapse": 1.0,
        "expansion": 1.0,
        "mutation": 0.30,
        "noise": 0.03,
    },
    {
        "case_name": "fragmentation_expansion_dominant",
        "faces": 4,
        "geometry": "asymmetric",
        "collapse": 0.7,
        "expansion": 1.4,
        "mutation": 0.40,
        "noise": 0.30,
    },
    {
        "case_name": "low_face_fragmentation_probe",
        "faces": 2,
        "geometry": "mixed",
        "collapse": 0.7,
        "expansion": 1.4,
        "mutation": 0.45,
        "noise": 0.30,
    },
    {
        "case_name": "high_buffer_test",
        "faces": 12,
        "geometry": "mixed",
        "collapse": 1.0,
        "expansion": 1.0,
        "mutation": 0.40,
        "noise": 0.30,
    },
]


def _json_cell(value: object) -> str:
    return json.dumps(value, default=str, separators=(",", ":"))


def run_probe(sce_mode: str = "system") -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case in REFERENCE_CASES:
        features = {
            **case,
            "target": case["case_name"],
            "direct_sce_input": True,
        }
        analysis = analyze_features(features, mode=sce_mode, debug=True, profile="default")
        row = {
            "case_name": case["case_name"],
            "faces": case["faces"],
            "geometry": case["geometry"],
            "collapse": case["collapse"],
            "expansion": case["expansion"],
            "mutation": case["mutation"],
            "noise": case["noise"],
            "sce_mode": str(analysis.get("selected_mode", sce_mode)),
            "sce_available": str(sce_is_available()),
            "sce_regime": str(analysis.get("regime", "unknown")),
            "sce_behavior": str(analysis.get("metrics", {}).get("behavior", "unknown")),
            "sce_confidence": float(analysis.get("metrics", {}).get("confidence", 0.0)),
            "photonic_regime": str(analysis.get("photonic_regime", "boundary_like")),
            "photonic_confidence": float(analysis.get("photonic_confidence", 0.0)),
            "photonic_policy_reason": str(analysis.get("photonic_policy_reason", "")),
            "sce_predictor_input_json": _json_cell(analysis.get("predictor_input_dict")),
            "sce_metadata_json": _json_cell(analysis.get("metadata")),
            "sce_structural_prediction_json": _json_cell(analysis.get("structural_prediction")),
            "sce_region_evaluation_json": _json_cell(analysis.get("region_evaluation")),
            "sce_final_prediction_json": _json_cell(analysis.get("final_prediction")),
            "sce_raw_result_json": _json_cell(analysis.get("raw_result")),
        }
        rows.append(row)
    return rows


def run_experiment(
    output_csv: Path = Path("results/reference_sce_calibration_probe.csv"),
    sce_mode: str = "system",
) -> list[dict[str, object]]:
    rows = run_probe(sce_mode=sce_mode)
    write_csv_rows(output_csv, rows)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run reference SCE calibration probe without field simulation.")
    parser.add_argument("--sce-mode", type=str, choices=["structural", "system"], default="system")
    parser.add_argument("--output", dest="output_csv", type=Path, default=Path("results/reference_sce_calibration_probe.csv"))
    parser.add_argument("--output-csv", dest="output_csv", type=Path, help="Alias for --output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_experiment(output_csv=args.output_csv, sce_mode=args.sce_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
