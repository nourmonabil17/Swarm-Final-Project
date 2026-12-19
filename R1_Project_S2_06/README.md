# S2–06 Event Crowd Safety Monitoring — R1 Deliverables

**R1:** Mourad Ahmed Abdelrahman Mohamed (مراد أحمد عبد الرحمن محمد)  
**Team:** S2–06  
**Assigned seed:** 2614  
**Application:** Event crowd safety monitoring

## Scope of this folder

This folder completes the R1 work only: exact synthetic data generation, the three objective functions, the shared constraint-violation reference function, the hand-checkable evaluation, reproducibility and edge-case tests, and Figures 1, 2 and 4. It does not implement MOPSO, MOGWO, random search, the shared Pareto archive, or the final experiment/decision analysis; those belong to the other team roles.

## Files

- `R1_Mourad_Report.ipynb` — formal notebook with alternating explanation/code/explanation cells.
- `data_generator.py` — exact generator for seed 2614.
- `instance.npz` — generated arrays: `nodes`, `D`, `g`, `R`, `depot`, `forbidden`.
- `seed.txt` — assigned seed record.
- `constraints.py` — clipping, total violation `V`, and feasibility test.
- `objectives.py` — vectorized objective evaluator and demand-stress helper.
- `plot_r1_figures.py` — creates Figures 1, 2 and 4.
- `validate_r1.py` — dimension, exact reproducibility, interpolation orientation, boundary and vectorization checks.
- `figures/` — generated figures.

## Run

From this folder, install dependencies and run:

```bash
python -m pip install -r requirements.txt
python data_generator.py
python validate_r1.py
python plot_r1_figures.py
```

Open `R1_Mourad_Report.ipynb` in Jupyter to follow the explanation and code blocks.

## Interface for R2, R3 and R4

```python
from data_generator import load_instance
from objectives import ObjectiveEvaluator, constraint_violation, is_feasible

instance = load_instance("instance.npz")
evaluator = ObjectiveEvaluator(instance)       # build once; reuse
F = evaluator.evaluate(candidate_positions)    # [..., 3] = [f1, f2, f3]
V = constraint_violation(candidate_positions, instance["forbidden"])
feasible = is_feasible(candidate_positions, instance["forbidden"])
```

`candidate_positions` may have shape `(6, 2)` or a batch shape `(..., 6, 2)`. Coordinates are clipped to `[0, 1]`. Feasibility is `V <= 1e-9`.

## Role split for the four-member team

- **R1 — 231010357, Mourad:** data, mathematical objectives and landscape plots.
- **R2 — 231010214, Maryam:** MOPSO and the Rastrigin single-objective sanity check.
- **R3 — 231012188, Moaz:** random-search baseline, repeated experiments, metrics, Pareto/convergence plots, decision and stress analysis.
- **R4 — 231010254, Nour El-Din:** MOGWO and shared constraint/archive validation.

R1 and R4 should agree on the shared `constraint_violation(positions, forbidden)` interface and validate feasibility-first handling together. The objective evaluator is the common source of `f1`, `f2`, and `f3` for all methods.
