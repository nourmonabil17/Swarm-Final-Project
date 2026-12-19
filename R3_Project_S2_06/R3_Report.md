# R3 — Experiments & Decision Analysis

## Scope and protocol

This report uses the shared S2-06 instance (seed 2614), the R1 objective/constraint evaluator, and the R2 MOPSO implementation. Each method is run with seeds 0–4 and a budget of 3,000 candidate evaluations per run. Random Search evaluates 3,000 independent uniform layouts. MOPSO uses 30 particles and 99 updates (30 + 99×30 = 3,000). Infeasible candidates count toward the evaluation budget and feasible fraction. Feasibility is V ≤ 1e-9.

Final metrics use feasible non-dominated archives capped at 100. Hypervolume is for minimization with reference point [1.1, 1.1, 1.1]. Convergence is median best-so-far hypervolume at evaluations 300, 600, …, 3,000, with an interquartile band. Tables report median and IQR over five seeds.

## Results — implementations currently supplied

| Metric | Random Search | MOPSO |
|---|---:|---:|
| Median archive size | 48 (IQR 7) | 78 (IQR 9) |
| Median hypervolume | 0.569254 (IQR 0.010265) | 0.596191 (IQR 0.018556) |
| Median feasible fraction | 0.543667 (IQR 0.007333) | 0.388667 (IQR 0.013000) |
| Median runtime (s) | 0.481275 (IQR 0.008019) | 0.326070 (IQR 0.008556) |

MOPSO has the higher median hypervolume and larger archive in these runs, while Random Search has the higher feasible-evaluation fraction. These are empirical results for this instance and budget, not a universal ranking.

## Rastrigin sanity check

The two-dimensional Rastrigin function has known global minimum 0 at (0, 0). The PSO check uses 30 particles and 1,500 evaluations per seed (five seeds), with w=0.7, c1=c2=1.5 and velocity limit 0.2×(5.12−(−5.12)). The median best objective was 0.00071820. Per-seed best values: 0.02610073, 0.00071820, 0.00731162, 0.00000820, 0.00003287. This supports that the PSO implementation can approach the known optimum; it does not prove exact convergence for every seed.

## Decision analysis

Baseline rule: among pooled feasible archived points, require f2 ≤ 0.35, minimize f1, and break ties using f3. The selected point came from MOPSO and had [f1, f2, f3] = [0.409901, 0.298226, 0.215806].

A changed risk cap of f2 ≤ 0.25 selects a different feasible point: [0.472099, 0.230130, 0.219609]. The stricter cap reduces risk but increases worst-hour unmet demand and slightly increases deployment effort. This is an explicit risk-versus-coverage trade-off.

## Demand stress test

Holding the baseline selected coordinates fixed, D[8:12, 0:10] was multiplied by 1.5 and all objectives recomputed. The result remained [0.409901, 0.298226, 0.215806]. Thus, for this selected placement and this specific stress slice, the worst-hour unmet-demand objective did not change; f2 and f3 are unchanged by construction because only D was modified. Interpret this as robustness to this particular stress scenario, not proof that every demand increase has no effect.

## Limitations and pending integration

The supplied folder contains R1 and R2 artifacts but no `mogwo.py`. MOGWO has deliberately not been fabricated or approximated; the three-way comparison is pending R4's implementation. Once R4 supplies `mogwo.py` with `run_mogwo(seed, init_x=..., cap=100)` and a result interface matching MOPSO (`evals`, `archive`, `history`, `feasible_fraction`), this script includes it automatically. For a strict MOPSO–MOGWO shared-start comparison, both must receive `initial_positions(seed)`.

**R1 validation note:** running `validate_r1.py` stops at its exact reproducibility assertion for array `R`. The supplied `instance.npz` and a fresh generation agree to within 1.11×10⁻¹⁶, but not bit-for-bit. The other five arrays match exactly. This is a floating-point round-off-level mismatch, not a meaningful change in the risk raster; R1 should consider `np.allclose` with a tight tolerance or align the saved raster's generation expression. R3 uses the supplied shared `instance.npz` consistently.

## Output files

- `results.json`: per-run metrics, aggregate summaries, convergence values and decision coordinates.
- `per_run_metrics.csv`: run-level comparison data.
- `rastrigin_results.csv`: five Rastrigin PSO runs.
- `pareto_comparison.png`: pairwise objective projections for seed 0.
- `hypervolume_convergence.png`: median convergence and IQR bands.


---

# Addendum (R3 update)

The sections above are unchanged. This addendum completes the stress test, documents the selected solution and adds the explanations the project brief asks for. All numbers come from `r3_experiments.py` (outputs in `r3_results/`: `extras_results.json`, `archive_points.csv`, `selected_solution.png`, `pareto_pooled_with_selected.png`).

## A. Scope notes

- **Decision pool.** The decision test is applied to the pooled final (capped) archives of all methods and all five seeds (593 feasible non-dominated points at the time of writing: Random Search + MOPSO). This is a design choice, stated explicitly. When R4's MOGWO archives are added the pool changes, so the selected point must be re-checked.
- **Rastrigin.** The brief asks for one single-objective PSO run. The sanity check above was repeated over five seeds as an extra; seed 0 (best value 0.02610073) is the single run and matches R2's notebook. Rastrigin is owned by R2 in the four-member split.
- **Pareto figure.** `pareto_comparison.png` shows seed 0 only. `pareto_pooled_with_selected.png` pools all five seeds and marks the two selected operating points.

## B. Selected solution: values and feasibility checks

| Rule | Method | f1 | f2 | f3 | V | Min unit gap (≥0.08) | Min zone gap (≥0.09) |
|---|---|---:|---:|---:|---:|---:|---:|
| f2 ≤ 0.35 (baseline) | MOPSO | 0.409901 | 0.298226 | 0.215806 | 0 | 0.2067 | 0.1000 |
| f2 ≤ 0.25 (changed cap) | MOPSO | 0.472099 | 0.230130 | 0.219609 | 0 | 0.2206 | 0.1104 |

Both are feasible (V ≤ 1e-9, all coordinates inside [0, 1]). Their six-unit positions relative to the exclusion zones are drawn in `selected_solution.png`; the coordinates are in `results.json` and `extras_results.json`.

## C. Demand stress test on the whole archive

The brief asks to multiply D[8:12, 0:10] by 1.5, keep coordinates fixed, recompute the original archive's f1 and the selected point, and compare the decisions. This was done for all 593 archived points.

- f2 and f3 are unchanged for every point (they do not depend on D).
- f1 changed for 58 of 593 points. Among them the largest increase is +0.0276 and the median increase is +0.0056. A few points even improve slightly (largest decrease −0.0065).
- Re-applying the same decision rule on the stressed f1 selects the **same point** for both risk caps (0.35 and 0.25). The decision is therefore unchanged by this stress scenario.

Why the selected point does not move: its worst hour is hour 4 (unmet ratio 0.4099, hour 3 is almost tied at 0.4099 − 0.00005), and the stress only touches hours 8–11. In those hours its unmet ratio actually drops a little (hour 8: 0.3849 → 0.3844; hour 11: 0.3580 → 0.3535). The ratio is normalised by hourly total demand and the stressed points (indices 0–9) are well covered by this layout, so extra demand there raises their weight in the covered part more than in the uncovered part. For the 0.25-cap point the worst hour is hour 14 and the same reasoning applies.

Interpretation limit: this shows robustness to this specific scenario, not to every demand increase. The two nearly tied worst hours (3 and 4) mean this point is close to a switch in worst hour under a different stress pattern.

## D. Trade-off between the two risk caps

Tightening the cap from 0.35 to 0.25 lowers risk f2 by 0.0681 (−22.8 %), raises the worst-hour unmet demand f1 by 0.0622 (+15.2 %) and raises deployment effort f3 by 0.0038 (+1.8 %). Safer positions are away from the high-risk ridges (see Figure 1), which are also close to many demand points, so coverage in the hardest hour is paid for with exposure. The change in f3 is small, so the main trade-off is f1 versus f2.

## E. Feasible vs non-dominated vs selected operating solution

- **Feasible:** satisfies all constraints (box, unit separation ≥ 0.08, exclusion zones ≥ 0.09), i.e. V ≤ 1e-9. Feasibility says nothing about quality.
- **Non-dominated:** feasible and no other feasible solution is at least as good in f1, f2 and f3 and strictly better in one. The final archive is the set of such points found by one method in one run.
- **Selected operating solution:** one archived point chosen by a decision rule that adds a preference the optimiser did not use: f2 ≤ 0.35, then minimum f1, tie-break f3. It is non-dominated and feasible, but it is one of many equally "optimal" trade-offs; changing the cap changes the selection (0.25 gives a different point).

## F. Pending items and reproduction

- MOGWO comparison (15 runs) is pending R4's `mogwo.py`. The script includes it automatically; after that, re-run to refresh all tables, the pooled decision and the stress analysis.
- Run command (from the folder holding R1's, R2's and this file): `python r3_experiments.py`. It regenerates every file in `r3_results/`, including `per_run_metrics.csv` and `rastrigin_results.csv`. Runtime columns vary slightly between machines; all other values are seed-determined.

## G. Individual contribution summary (draft, 105 words)

R3 (Moaz Kamel Saadallah): I implemented the uniform random-search baseline, the five-seed run protocol (seeds 0–4, 3,000 evaluations per run), an exact 3-D hypervolume routine (reference [1.1, 1.1, 1.1]), the median/IQR metric tables, and the convergence and Pareto plots. I built the decision and stress analysis: risk caps 0.35 and 0.25, and demand stress on D[8:12, 0:10] × 1.5 with re-selection over the whole archive, plus feasibility checks of the selected layouts. I validated the pipeline against R1's evaluator and R2's MOPSO, repeated the Rastrigin check over five seeds, and documented that the MOGWO comparison awaits R4. I can explain the hypervolume code and selection rule and change the cap or stress factor live.
