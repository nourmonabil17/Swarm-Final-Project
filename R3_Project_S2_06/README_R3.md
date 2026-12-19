# R3 — Experiments & decision analysis (S2–06, seed 2614)

## Run
Put these in one folder: R1 (`data_generator.py`, `objectives.py`, `constraints.py`, `instance.npz`), R2 (`mopso.py`), and `r3_experiments.py` (plus `mogwo.py` from R4 when available).

```bash
python -m pip install -r requirements.txt
python r3_experiments.py
```

## Outputs (`r3_results/`)
- `results.json` — per-run metrics, median/IQR, convergence, decisions (unchanged format).
- `per_run_metrics.csv`, `rastrigin_results.csv` — run-level tables.
- `archive_points.csv` — f1/f2/f3, V, stressed f1 and coordinates of every archived point (method, seed).
- `extras_results.json` — whole-archive stress re-selection and feasibility checks of the selected solutions.
- `pareto_comparison.png` (seed 0), `pareto_pooled_with_selected.png` (all seeds + selected points), `hypervolume_convergence.png`, `selected_solution.png`.

## Notes
- MOGWO is included automatically if `mogwo.py` exposes `run_mogwo(seed, init_x=..., cap=100)` returning `evals`, `archive`, `history`, `feasible_fraction`.
- Report: `R3_Report.md` (original text plus an Addendum).
