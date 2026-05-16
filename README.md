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

## Current Status

Phase 1 MVP is complete:
- Wave source representation and validation
- Deterministic 2D complex field simulation
- Intensity and phase extraction
- Fallback local coherence metrics
- Basic visualization helpers
- Reproducible Phase 1B experiment harness for coherence sweeps
