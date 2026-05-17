# SCE Photonics Lab

Application and research-layer sandbox for optical coherence experiments built around lightweight local simulation utilities.  
This repo stays domain-focused and standalone without depending on private `sce-engine` internals for Phase 1.

## Project Purpose

- Build deterministic optical field experiments for coherence analysis.
- Provide simple, readable Phase 1 simulation APIs (`WaveSource`, `FieldSimulator2D`, fallback metrics, plotting helpers).
- Generate reproducible CSV outputs for rapid iteration before external solver integration.

## Local Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Optional (GDS export adapter):

```powershell
python -m pip install gdsfactory
```

Optional (MEEP scaffold adapter):

```powershell
python -m pip install meep
```

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Run Phase 1 Experiments

Two-source phase sweep (writes CSV to `results/two_source_phase_sweep.csv`):

```powershell
.\.venv\Scripts\python.exe experiments\two_source_phase_sweep.py
```

Two-source phase sweep with saved plots:

```powershell
.\.venv\Scripts\python.exe experiments\two_source_phase_sweep.py --save-plots
```

Random source ensemble sweep (writes CSV to `results/random_source_ensemble.csv`):

```powershell
.\.venv\Scripts\python.exe experiments\random_source_ensemble.py
```

Two-source phase sweep with SCE adapter enabled:

```powershell
.\.venv\Scripts\python.exe -m experiments.two_source_phase_sweep --use-sce --output-csv results/two_source_phase_sweep_sce_v2.csv
```

## Photonics-Native Metrics

To bridge optical fields into SCE-friendly features, the field metrics now include:
- `fringe_visibility`: global interference modulation strength
- `intensity_contrast`: relative spread of intensity values
- `peak_concentration`: dominance of highest-intensity regions
- `spectral_concentration`: concentration of energy in spatial-frequency space
- `spatial_autocorrelation`: central autocorrelation peak relative to off-center structure

These complement entropy/coherence so the adapter can encode stronger optical-structure cues before mapping to SCE predictor inputs.

## Regime Outputs

- `sce_regime`: raw regime returned by `sce-engine` (`run_predict` path).
- `photonic_regime`: photonics-domain interpretation policy layered on top of raw SCE output to surface unity-like/boundary-like/fragmentation-like optical states.

## Current Status

Phase 1 MVP is complete:
- Wave source representation and validation
- Deterministic 2D complex field simulation
- Intensity and phase extraction
- Fallback local coherence metrics
- Basic visualization helpers
- Reproducible Phase 1B experiment harness for coherence sweeps
- Phase 1C SCE adapter integration with expanded photonics-native metric bridge

## Phase 2 Circuit Graphs

Phase 2 starts with a lightweight photonic circuit graph layer:
- Typed circuit components (`Waveguide`, `Splitter`, `Coupler`, `Resonator`, `PhaseShifter`, `Detector`)
- Directed component connections with validated `loss`, `phase_shift`, and `coupling`
- Deterministic structural metrics:
  - `component_count`, `connection_count`, `edge_density`
  - `average_loss`, `average_phase_shift`, `average_coupling`, `phase_variance`
  - `detector_count`, `resonator_count`, `phase_shifter_count`
- Circuit feature mapping into SCE input space for early structural regime analysis

Run the Phase 2 graph demo:

```powershell
.\.venv\Scripts\python.exe -m experiments.circuit_graph_demo --output results/circuit_graph_demo.csv
```

Run with SCE adapter:

```powershell
.\.venv\Scripts\python.exe -m experiments.circuit_graph_demo --use-sce --sce-mode system --output results/circuit_graph_demo.csv
```

## MEEP Adapter Scaffold

An initial MEEP adapter scaffold is available for future physics-based validation:
- `sce_photonics.adapters.meep_adapter.is_available()`
- `sce_photonics.adapters.meep_adapter.simulate_graph(...)`

Current behavior is intentionally lightweight:
- If MEEP is unavailable, a deterministic placeholder result is returned.
- If MEEP is available, the adapter returns scaffold metadata only.
- Full FDTD/physics simulation wiring is not implemented yet in this phase.

Run the scaffold demo:

```powershell
python -m experiments.meep_simulation_demo
```

## Validation Layer

The simulator-agnostic validation layer compares domain interpretation against SCE output and optional physics-simulation outputs:
- `sce_photonics.validation.validator.compare_predictions(...)`

It reports:
- regime agreement (`photonic` vs `SCE`, and `SCE` vs `simulation` when available)
- confidence gap
- bounded validation score in `[0, 1]`
- concise validation notes

Run the validation demo:

```powershell
python -m experiments.validation_demo
```
