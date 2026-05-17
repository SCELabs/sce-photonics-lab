# SCE Photonics Lab

SCE Photonics Lab is a research and engineering platform for testing whether structural coherence laws discovered by SCE transfer to photonic systems.

## Core Hypothesis

Structural coherence laws are substrate independent.

## What the Platform Does

- Simulates 2D coherent optical fields from controllable source ensembles.
- Computes photonics-native coherence metrics for interference structure and disorder.
- Integrates with real `sce-engine` predictions through a stable adapter layer.
- Applies a photonic regime policy that complements raw SCE outputs.
- Runs reproducible experiment suites: phase sweeps, ensembles, probes, phase maps, and optimization demos.
- Represents photonic circuits as graphs and computes circuit-structural metrics.
- Performs target-aware topology search with motif analysis and motif-guided generation.
- Exports best circuit candidates to GDS using `gdsfactory` when available.
- Provides a MEEP simulation scaffold for future physics-based validation.
- Scores agreement between photonic interpretation, SCE prediction, and simulation via a validation layer.
- Executes an end-to-end discovery showcase from search to report artifacts.

## Architecture

```text
Photonic Sources / Circuit Graphs
                |
                v
      Field + Circuit Simulation
                |
                v
     Photonics-Native Metric Layer
                |
                v
   SCE Adapter (PredictorInput Mapping)
                |
                v
      SCE Prediction + Policy Layer
                |
                v
 Validation Scoring + Topology Ranking
                |
                v
 Reports / CSV / PNG / GDS / JSON
```

## Key Results So Far

- Best motif-guided boundary topology currently reaches:
  - photonic confidence approximately `0.91`
  - validation score approximately `0.96`
- Successful GDS export of best-ranked topologies when `gdsfactory` is available.
- End-to-end showcase pipeline runs from topology search through validation and report generation.

## Installation

Python `3.12` is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install private `sce-engine` (editable):

```powershell
pip install -e <path-to-sce-engine>
```

Install `sce-photonics-lab` (editable):

```powershell
pip install -e .
```

Optional dependencies:

```powershell
pip install gdsfactory
pip install meep
```

## Quick Start

Run tests:

```powershell
python -m pytest -q
```

Run end-to-end showcase:

```powershell
python -m experiments.end_to_end_discovery_demo
```

## Example Outputs

Typical artifacts written under `results/`:

- Markdown reports (`*_report.md`, `end_to_end_discovery_report.md`)
- CSV experiment outputs (`*.csv`)
- PNG topology visualizations (`*_top/rank_*.png`)
- GDS layout exports (`*_best.gds`)
- Validation JSON summaries (`*_validation.json`)
- Motif summary JSON (`*_motif_summary.json`)

## Research Roadmap

- Couple circuit candidates to full-wave simulation for physics-grounded score calibration.
- Improve photonic-to-SCE translation with learned calibration profiles.
- Add closed-loop, simulation-in-the-loop circuit optimization.
- Expand motif priors into reusable topology templates for targeted regime synthesis.

## Why This Matters

If coherence laws are truly substrate independent, a structural predictor trained outside photonics can still guide photonic design search efficiently. This platform operationalizes that idea: it links optical behavior, structural inference, and engineering artifacts into one reproducible workflow for rapid hypothesis testing and device discovery.
