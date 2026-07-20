# Reproduction Guide

## Requirements

- Linux
- Python 3.11
- Python packages: `numpy`, `PyYAML`, `h3`, `matplotlib`, `Basilisk`, and `pytest`

Run all commands from this directory unless a command starts with `cd Project`.

## Architecture

```text
AST_reproducibility_materials/
├── Project/
│   ├── algorithms/                   # Scheduler implementations and registry
│   ├── data/
│   │   ├── benchmark/EAGI/          # Constellation, point-target, and area-target inputs
│   │   ├── eagi/                    # Grid, coverage, mapping, and candidate code
│   │   ├── models/                  # Input and output data models
│   │   └── services/                # Geometry, orbit-state, and resource checks
│   ├── evaluators/                  # Schedule metrics
│   ├── experiments/
│   │   ├── configs/eagi/final_line_charts/  # Final YAML configurations
│   │   └── scripts/                 # Experiment entry points
│   └── tests/                       # Structural and functional checks
└── results/
    ├── 01_candidate_generation/       # Task-scale summaries
    ├── 02_constellation_scale/        # Constellation-scale summaries
    ├── 03_area_targets/               # Area-target summaries
    ├── 04_scheduling/                 # Scheduling summaries
    ├── 05_figures/                    # Plotting script and generated figures
    └── raw_key_outputs/               # Detailed result records
```

## Software Entry Points

| Entry point | Output |
|---|---|
| `Project/experiments/scripts/run_eagi_candidate_matrix.py` | Task- and constellation-scale candidate results |
| `Project/experiments/scripts/run_eagi_memory_matrix.py` | Memory-constrained scheduling results |
| `Project/experiments/scripts/compare_eagi_area_target_recall.py` | Area-target results |
| `results/05_figures/plot_experiment_results.py` | PDF and SVG figures |

## Quick Check

```bash
cd Project && python -m pytest -q
```

## Reproduce Each Result Group

Candidate-generation results:

```bash
cd Project && python experiments/scripts/run_eagi_candidate_matrix.py experiments/configs/eagi/final_line_charts/*.yaml --output-dir outputs/reproduction/candidates
```

Scheduling results:

```bash
cd Project && python experiments/scripts/run_eagi_memory_matrix.py --task-counts 5000 --satellite-counts 10 30 50 70 100 --sources full simple h3 --output-dir outputs/reproduction/scheduling && python experiments/scripts/run_eagi_memory_matrix.py --task-counts 10000 --satellite-counts 10 30 50 70 100 --sources full simple h3 --taskset-pattern data/benchmark/EAGI/taskset_10000_balanced_realistic.json --output-dir outputs/reproduction/scheduling
```

Area-target results:

```bash
cd Project && for f in data/benchmark/EAGI/area_targets_*.json; do n="$(basename "$f" .json)"; python experiments/scripts/compare_eagi_area_target_recall.py experiments/configs/eagi/final_line_charts/final_taskscale_eagi_10sat_1000task_step300_refine60.yaml --area-targets "$f" --name "$n" --output-dir outputs/reproduction/area_targets || exit 1; done
```

Figures from the included summary files:

```bash
python results/05_figures/plot_experiment_results.py
```

## One-Line Full Reproduction

The full-scale runs are computationally intensive. This command runs the checks, all configured candidate cases, scheduling cases, area-target cases, and figure generation:

```bash
cd Project && python -m pytest -q && python experiments/scripts/run_eagi_candidate_matrix.py experiments/configs/eagi/final_line_charts/*.yaml --output-dir outputs/reproduction/candidates && python experiments/scripts/run_eagi_memory_matrix.py --task-counts 5000 --satellite-counts 10 30 50 70 100 --sources full simple h3 --output-dir outputs/reproduction/scheduling && python experiments/scripts/run_eagi_memory_matrix.py --task-counts 10000 --satellite-counts 10 30 50 70 100 --sources full simple h3 --taskset-pattern data/benchmark/EAGI/taskset_10000_balanced_realistic.json --output-dir outputs/reproduction/scheduling && for f in data/benchmark/EAGI/area_targets_*.json; do n="$(basename "$f" .json)"; python experiments/scripts/compare_eagi_area_target_recall.py experiments/configs/eagi/final_line_charts/final_taskscale_eagi_10sat_1000task_step300_refine60.yaml --area-targets "$f" --name "$n" --output-dir outputs/reproduction/area_targets || exit 1; done && cd .. && python results/05_figures/plot_experiment_results.py
```

New experiment files are written under `Project/outputs/reproduction/`. Figure files are written under `results/05_figures/`.
