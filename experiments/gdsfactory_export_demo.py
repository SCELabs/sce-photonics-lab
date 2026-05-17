from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from sce_photonics.adapters.gdsfactory_adapter import export_graph, is_available
from sce_photonics.circuits.components import Detector, PhaseShifter, Resonator, Splitter, Waveguide
from sce_photonics.circuits.graph import PhotonicCircuitGraph


def build_demo_graph() -> PhotonicCircuitGraph:
    graph = PhotonicCircuitGraph()
    graph.add_component(Splitter(component_id="s0"))
    graph.add_component(Waveguide(component_id="w0"))
    graph.add_component(PhaseShifter(component_id="p0"))
    graph.add_component(Resonator(component_id="r0"))
    graph.add_component(Detector(component_id="d0"))
    graph.connect("s0", "w0", loss=0.05, phase_shift=0.15, coupling=0.9)
    graph.connect("w0", "p0", loss=0.06, phase_shift=0.35, coupling=0.84)
    graph.connect("p0", "r0", loss=0.07, phase_shift=0.25, coupling=0.82)
    graph.connect("r0", "d0", loss=0.08, phase_shift=0.4, coupling=0.8)
    return graph


def run_demo(output_gds: Path = Path("results/demo_circuit.gds")) -> object:
    graph = build_demo_graph()
    return export_graph(graph, output_gds=output_gds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export a deterministic demo circuit via gdsfactory adapter.")
    parser.add_argument("--output", type=Path, default=Path("results/demo_circuit.gds"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = run_demo(output_gds=args.output)
    if is_available():
        print(f"Exported demo circuit to {args.output}")
    else:
        print(f"gdsfactory not installed; placeholder export result returned for {args.output}")
    _ = result
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
