# Event Crowd Safety Monitoring — Team S2-06
<<<<<<< HEAD

Multi-objective optimization of **6 safety-monitoring units** at a crowded event, solved with **Random Search, MOPSO and MOGWO** (seed **2614**).

| Role | Student | ID | Part |
|---|---|---|---|
| **R1** | Mourad Ahmed Abdelrahman Mohamed | 231010357 | Data generation and mathematical objectives |
| **R2** | Maryam | 231010214 | MOPSO + Rastrigin sanity check |
| **R3** | Moaz | 231012188 | Random Search, experiments, metrics, plots, final decision |
| **R4** | Nour Eldeen Mohamed Nabil | 231010254 | MOGWO + constraints + archive validation |

---

## 1. Problem

Place 6 units on the unit square [0, 1]² to watch an event area.

=======
 
Multi-objective optimization of **6 safety-monitoring units** at a crowded event, solved with **Random Search, MOPSO and MOGWO** (seed **2614**).
 
| Role | Student | ID | Part |
|---|---|---|---|
| **R1** | Mourad | 231010357 | Data generation and mathematical objectives |
| **R2** | Maryam | 231010214 | MOPSO + Rastrigin sanity check |
| **R3** | Moaz | 231012188 | Random Search, experiments, metrics, plots, final decision |
| **R4** | Nour Eldeen Mohamed Nabil | 231010254 | MOGWO + constraints + archive validation |
 
---
 
## 1. Problem
 
Place 6 units on the unit square [0, 1]² to watch an event area.
 
>>>>>>> 8acc25209416b7e57ce6f42d48cdcd1fa5d4b421
- **Data:** 30 demand points, 24-hour demand profile, 40×40 risk map, 1 depot at (0.5, 0.5), 2 forbidden zones.
- **Decision variables:** 12 numbers = 6 units × (x, y), clipped to [0, 1].
- **Objectives (all minimized):**
  - `f1` — worst-hour unmet demand (coverage)
  - `f2` — mean risk at the 6 unit positions
  - `f3` — mean distance to the depot (normalized)
- **Constraints:** unit-to-unit distance ≥ 0.08, unit-to-forbidden-center distance ≥ 0.09.
  Total violation `V` is the sum of the shortfalls. Feasible means `V ≤ 1e-9`.
- **Budget:** 3,000 evaluations per run, 5 runs (seeds 0–4) per method, archive size 100.
<<<<<<< HEAD

---

## 2. Role explanations

=======
 
---
 
## 2. Role explanations
 
>>>>>>> 8acc25209416b7e57ce6f42d48cdcd1fa5d4b421
### R1 — Data and objectives
Builds everything the other roles depend on.
- `data_generator.py` creates the instance with seed 2614 in the exact order required by the workbook and saves `instance.npz` (`nodes`, `D`, `g`, `R`, `depot`, `forbidden`).
- `objectives.py` has `ObjectiveEvaluator`, a vectorized evaluator that returns `[f1, f2, f3]` for one layout `(6, 2)` or a batch `(..., 6, 2)`.
  - `f1`: each demand point gets a Gaussian coverage score from its nearest unit; the worst of the 24 hours is kept.
  - `f2`: the risk map is bilinearly interpolated at each unit; the mean is used.
  - `f3`: mean depot distance divided by the square diagonal.
- `constraints.py` has `constraint_violation` (V) and `is_feasible`.
- `plot_r1_figures.py` makes the risk map, 24-hour demand and objective-slice figures; `validate_r1.py` checks the data.
<<<<<<< HEAD

=======
 
>>>>>>> 8acc25209416b7e57ce6f42d48cdcd1fa5d4b421
### R2 — MOPSO and Rastrigin check
- `mopso.py` implements Multi-Objective Particle Swarm Optimization: 30 particles, `w = 0.7`, `c1 = c2 = 1.5`, velocity limited to ±0.2, 3,000 evaluations.
- Leaders come from the Pareto archive using a crowding-distance tournament.
- Comparison is feasibility first, then Pareto dominance.
- It also provides the shared tools `Archive` (feasible, non-dominated, capped at 100), `crowding_distance`, `dominates` and `initial_positions`.
- `rastrigin.ipynb` tests PSO on the 2-D Rastrigin function (known minimum 0).
<<<<<<< HEAD

=======
 
>>>>>>> 8acc25209416b7e57ce6f42d48cdcd1fa5d4b421
### R3 — Experiments and decision
- `r3_experiments.py` runs the **Random Search** baseline (3,000 random layouts per run) and the experiments for every method.
- Metrics: hypervolume (reference point [1.1, 1.1, 1.1]), archive size, feasible fraction, runtime; reported as median and IQR over 5 runs.
- Plots: Pareto fronts, hypervolume convergence, selected solution on the map.
- **Decision rule:** among all pooled archive points, require `f2 ≤ 0.35`, minimize `f1`, tie-break by `f3`. A stricter cap of `f2 ≤ 0.25` is also tested.
- **Stress test:** demand in `D[8:12, 0:10]` is multiplied by 1.5 with the selected coordinates held fixed.
- Picks up `mogwo.py` automatically when it is in the same folder.
<<<<<<< HEAD

=======
 
>>>>>>> 8acc25209416b7e57ce6f42d48cdcd1fa5d4b421
### R4 — MOGWO, constraints and archive validation
- `mogwo.py` implements the Multi-Objective Grey Wolf Optimizer: 30 wolves, 3,000 evaluations.
  - Alpha, beta and delta leaders are chosen from the archive by crowding-distance tournament.
  - Each wolf moves to the average of three leader-guided positions; `a` falls from 2 to 0.
  - If the archive is empty, the 3 least-violating wolves lead.
- Feasibility first: infeasible solutions never enter the archive but still count as evaluations.
- `archive_utils.py` checks an archive (size ≤ 100, all feasible, non-dominated, no duplicates, stored F equals re-evaluated F, coordinates in [0, 1]) and saves it to CSV.
- `validate_r4.py` runs 27 tests, including the same checks on MOPSO's archive.
- `run_r4.py` compares MOGWO and MOPSO from the same starting pack and writes tables and plots to `r4_results/`.
<<<<<<< HEAD

---

## 3. Results (5 runs, median / IQR)

=======
 
---
 
## 3. Results (5 runs, median / IQR)
 
>>>>>>> 8acc25209416b7e57ce6f42d48cdcd1fa5d4b421
| Metric | Random Search | MOPSO | MOGWO |
|---|---:|---:|---:|
| Hypervolume | 0.5693 / 0.0103 | 0.5962 / 0.0186 | **0.6266** / 0.0124 |
| Archive size | 48 / 7 | 78 / 9 | **80** / 4 |
| Feasible fraction | **0.544** / 0.007 | 0.389 / 0.013 | 0.459 / 0.022 |
<<<<<<< HEAD

=======
 
>>>>>>> 8acc25209416b7e57ce6f42d48cdcd1fa5d4b421
- MOGWO has the highest median hypervolume on this instance. Random Search samples the most feasible layouts but covers the trade-off front worst.
- Selected solution (`f2 ≤ 0.35`): MOPSO, seed 3, `[f1, f2, f3] = [0.4099, 0.2982, 0.2158]`. With the stricter cap `f2 ≤ 0.25` it becomes `[0.4721, 0.2301, 0.2196]`: lower risk, but higher worst-hour unmet demand.
- Under the 1.5× demand stress, the selected point's objectives did not change.
- These are results for this instance and budget with 5 runs, not a general ranking of the algorithms.
<<<<<<< HEAD

---

## 4. Repository structure

=======
 
---
 
## 4. Repository structure
 
>>>>>>> 8acc25209416b7e57ce6f42d48cdcd1fa5d4b421
```
.
├── README.md
├── requirements.txt
├── seed.txt                  # 2614
├── instance.npz              # shared data (R1)
├── data_generator.py         # R1
├── objectives.py             # R1
├── constraints.py            # R1 (shared with R4)
├── plot_r1_figures.py        # R1
├── validate_r1.py            # R1
├── mopso.py                  # R2
├── rastrigin.ipynb           # R2
├── r3_experiments.py         # R3
├── mogwo.py                  # R4
├── archive_utils.py          # R4
├── validate_r4.py            # R4
└── run_r4.py                 # R4
```
<<<<<<< HEAD

---

## 5. How to run

```bash
python -m pip install -r requirements.txt   # numpy, scipy, matplotlib, jupyter

=======
 
---
 
## 5. How to run
 
```bash
python -m pip install -r requirements.txt   # numpy, scipy, matplotlib, jupyter
 
>>>>>>> 8acc25209416b7e57ce6f42d48cdcd1fa5d4b421
python data_generator.py     # (optional) regenerate instance.npz
python validate_r4.py        # 27 tests, all should pass
python run_r4.py             # MOGWO vs MOPSO -> r4_results/
python r3_experiments.py     # full comparison: Random Search + MOPSO + MOGWO -> r3_results/
```
<<<<<<< HEAD

All files must be in the same folder (the code loads `instance.npz` from the current directory).

---

## 6. Known note
`validate_r1.py` can stop at its exact-equality check on array `R`: the saved `instance.npz` and a fresh generation differ by about 1e-16 (floating-point round-off). All team code uses the supplied `instance.npz` as is. Replacing the check with `np.allclose` would fix it.
=======
 
All files must be in the same folder (the code loads `instance.npz` from the current directory).
 
---
 
## 6. Known note
`validate_r1.py` can stop at its exact-equality check on array `R`: the saved `instance.npz` and a fresh generation differ by about 1e-16 (floating-point round-off). All team code uses the supplied `instance.npz` as is. Replacing the check with `np.allclose` would fix it.
 
>>>>>>> 8acc25209416b7e57ce6f42d48cdcd1fa5d4b421
