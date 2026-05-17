from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from sce_photonics.adapters.sce_adapter import analyze_field
from sce_photonics.field.metrics import compute_field_metrics
from sce_photonics.field.simulator import FieldSimulator2D
from sce_photonics.field.sources import WaveSource
from sce_photonics.validation.validator import compare_predictions


def build_demo_sources() -> list[WaveSource]:
    return [
        WaveSource(x=-1.2, y=0.0, amplitude=1.0, phase=0.0, wavelength=1.55),
        WaveSource(x=1.2, y=0.0, amplitude=0.95, phase=0.6, wavelength=1.55),
    ]


def run_demo(
    output_path: Path = Path("results/validation_demo.json"),
    sce_mode: str = "system",
) -> dict[str, object]:
    simulator = FieldSimulator2D(x_bounds=(-4.0, 4.0), y_bounds=(-4.0, 4.0), x_points=81, y_points=81)
    sources = build_demo_sources()
    result = simulator.run(sources)
    metrics = compute_field_metrics(result.intensity, result.phase)

    sce_result = analyze_field(
        field=result.field,
        metrics={**asdict(metrics), "source_count": len(sources), "sce_mode": sce_mode},
        mode=sce_mode,
        debug=True,
    )
    photonic_result = {
        "photonic_regime": sce_result.get("photonic_regime", "boundary_like"),
        "photonic_confidence": float(sce_result.get("photonic_confidence", 0.0)),
    }
    simulation_result = {
        "simulation_regime": "boundary_like",
        "simulation_confidence": 0.72,
        "backend": "placeholder_physics",
    }
    validation = compare_predictions(
        photonic_result=photonic_result,
        sce_result=sce_result,
        simulation_result=simulation_result,
    )

    payload: dict[str, object] = {
        "sources": [asdict(source) for source in sources],
        "field_shape": list(result.field.shape),
        "field_metrics": asdict(metrics),
        "sce_result": sce_result,
        "simulation_result": simulation_result,
        "validation": validation,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run simulator-vs-SCE validation layer demo.")
    parser.add_argument("--output", type=Path, default=Path("results/validation_demo.json"))
    parser.add_argument("--sce-mode", type=str, choices=["structural", "system"], default="system")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_demo(output_path=args.output, sce_mode=args.sce_mode)
    print(f"Validation demo written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
