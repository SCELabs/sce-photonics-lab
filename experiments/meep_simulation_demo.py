from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from sce_photonics.adapters.meep_adapter import is_available, simulate_graph
from sce_photonics.circuits.components import Detector, PhaseShifter, Resonator, Splitter, Waveguide
from sce_photonics.circuits.graph import PhotonicCircuitGraph


def build_demo_graph() -> PhotonicCircuitGraph:
    graph = PhotonicCircuitGraph()
    graph.add_component(Splitter(component_id="s0"))
    graph.add_component(Waveguide(component_id="w0"))
    graph.add_component(PhaseShifter(component_id="p0"))
    graph.add_component(Resonator(component_id="r0"))
    graph.add_component(Detector(component_id="d0"))
    graph.connect("s0", "w0", loss=0.04, phase_shift=0.1, coupling=0.9)
    graph.connect("w0", "p0", loss=0.05, phase_shift=0.2, coupling=0.86)
    graph.connect("p0", "r0", loss=0.06, phase_shift=0.25, coupling=0.84)
    graph.connect("r0", "d0", loss=0.07, phase_shift=0.3, coupling=0.82)
    return graph


def run_demo(
    output_path: Path = Path("results/meep_simulation_demo.json"),
    wavelength: float = 1.55,
    resolution: int = 20,
) -> dict[str, object]:
    graph = build_demo_graph()
    result = simulate_graph(graph, wavelength=wavelength, resolution=resolution)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run deterministic MEEP adapter scaffold demo.")
    parser.add_argument("--output", type=Path, default=Path("results/meep_simulation_demo.json"))
    parser.add_argument("--wavelength", type=float, default=1.55)
    parser.add_argument("--resolution", type=int, default=20)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_demo(output_path=args.output, wavelength=args.wavelength, resolution=args.resolution)
    if is_available():
        print(f"MEEP scaffold result written to {args.output}")
    else:
        print(f"MEEP not installed; placeholder scaffold result written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
