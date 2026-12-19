"""R3 experiments for S2-06: random-search baseline, metrics, plots and decisions.

Run from the project folder:
    python r3_experiments.py

R1 files (data_generator.py, objectives.py, constraints.py) and R2's mopso.py
must be in the same folder. MOGWO is included automatically when mogwo.py exposes
run_mogwo(seed, init_x=..., cap=100) with the same result interface as MOPSO.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from data_generator import load_instance
from objectives import ObjectiveEvaluator, apply_demand_stress
from constraints import constraint_violation
from mopso import Archive, initial_positions, CHECKPOINT_STEP, N_PARTICLES, N_ITERS

SEEDS = range(5)
BUDGET = 3000
CHECKPOINTS = list(range(300, BUDGET + 1, 300))
REFERENCE = np.array([1.1, 1.1, 1.1])
ARCHIVE_CAP = 100
TOL = 1e-9
OUT = Path("r3_results")


def hypervolume_3d(F: np.ndarray, reference=REFERENCE) -> float:
    """Exact minimization hypervolume in 3D for points dominated by reference."""
    F = np.asarray(F, dtype=float)
    if F.size == 0:
        return 0.0
    F = F.reshape(-1, 3)
    F = F[np.all(np.isfinite(F), axis=1) & np.all(F < reference, axis=1)]
    if len(F) == 0:
        return 0.0
    # Remove dominated points; this also removes duplicate vectors.
    keep = []
    for i, p in enumerate(F):
        if not any(i != j and np.all(q <= p) and np.any(q < p) for j, q in enumerate(F)):
            keep.append(p)
    F = np.unique(np.asarray(keep), axis=0)
    xs = np.unique(F[:, 0])
    total = 0.0
    for i, x in enumerate(xs):
        x_next = xs[i + 1] if i + 1 < len(xs) else reference[0]
        width = max(0.0, x_next - x)
        active = F[F[:, 0] <= x + 1e-15, 1:]
        # 2-D union area of rectangles [y, ref_y] x [z, ref_z].
        ys = np.unique(active[:, 0])
        area = 0.0
        for j, y in enumerate(ys):
            y_next = ys[j + 1] if j + 1 < len(ys) else reference[1]
            min_z = active[active[:, 0] <= y + 1e-15, 1].min()
            area += max(0.0, y_next - y) * max(0.0, reference[2] - min_z)
        total += width * area
    return float(total)


def summarize(values):
    a = np.asarray(values, dtype=float)
    return {"median": float(np.median(a)), "q1": float(np.percentile(a, 25)),
            "q3": float(np.percentile(a, 75)), "iqr": float(np.percentile(a, 75)-np.percentile(a, 25))}


def rastrigin(point):
    x, y = point
    return float(20 + x*x + y*y - 10*(np.cos(2*np.pi*x) + np.cos(2*np.pi*y)))


def run_rastrigin_pso(seed, w=0.7, c1=1.5, c2=1.5):
    """Rastrigin sanity check: 30 particles, 50 batches = 1,500 evaluations."""
    rng = np.random.default_rng(seed)
    n, lo, hi = 30, -5.12, 5.12
    x = rng.uniform(lo, hi, (n, 2))
    velocity = np.zeros_like(x)
    f = np.array([rastrigin(p) for p in x])
    pbest, pbest_f = x.copy(), f.copy()
    leader_i = int(np.argmin(pbest_f))
    gbest, gbest_f = pbest[leader_i].copy(), float(pbest_f[leader_i])
    vmax = 0.2 * (hi - lo)
    evaluations = n
    for _ in range(49):
        r1, r2 = rng.random((n, 2)), rng.random((n, 2))
        velocity = np.clip(w*velocity + c1*r1*(pbest-x) + c2*r2*(gbest-x), -vmax, vmax)
        x = np.clip(x + velocity, lo, hi)
        f = np.array([rastrigin(p) for p in x])
        evaluations += n
        improved = f < pbest_f
        pbest[improved], pbest_f[improved] = x[improved], f[improved]
        leader_i = int(np.argmin(pbest_f))
        if pbest_f[leader_i] < gbest_f:
            gbest, gbest_f = pbest[leader_i].copy(), float(pbest_f[leader_i])
    return {"seed": seed, "evaluations": evaluations, "best_position": gbest.tolist(),
            "best_value": gbest_f, "known_global_minimum": 0.0,
            "absolute_error": abs(gbest_f)}


def run_random_search(seed, evaluator, forbidden):
    rng = np.random.default_rng(seed)
    archive = Archive(cap=ARCHIVE_CAP, rng=rng)
    history = Archive(cap=None, rng=rng)
    feasible_count = 0
    snapshots = {}
    start = time.perf_counter()
    for k in range(1, BUDGET + 1):
        x = rng.uniform(0.0, 1.0, 12)
        pos = x.reshape(6, 2)
        F = evaluator.evaluate(pos)
        V = float(constraint_violation(pos, forbidden))
        feasible_count += int(V <= TOL)
        archive.try_add(x, F, V)
        history.try_add(x, F, V)
        if k in CHECKPOINTS:
            snapshots[k] = np.asarray(history.F, dtype=float).reshape(-1, 3).copy()
    runtime = time.perf_counter() - start
    return {"evals": BUDGET, "archive": archive, "history": snapshots,
            "feasible_fraction": feasible_count / BUDGET, "runtime": runtime}


def run_all():
    OUT.mkdir(exist_ok=True)
    instance = load_instance("instance.npz")
    evaluator = ObjectiveEvaluator(instance)
    rastrigin_runs = [run_rastrigin_pso(seed) for seed in SEEDS]
    methods = {"Random Search": [], "MOPSO": []}
    # Optional R4 handoff. Do not fabricate MOGWO results if its implementation is absent.
    mogwo_runner = None
    try:
        from mogwo import run_mogwo as mogwo_runner
        methods["MOGWO"] = []
    except ImportError:
        print("NOTE: mogwo.py not found; MOGWO will be added when R4's file is available.")

    for seed in SEEDS:
        print(f"Running seed {seed} ...")
        methods["Random Search"].append(run_random_search(seed, evaluator, instance["forbidden"]))
        # Time the full optimizer call (R2 implementation uses 30 + 99*30 = 3000 evals).
        t0 = time.perf_counter()
        mopso_result = __import__("mopso").run_mopso(seed)
        mopso_result["runtime"] = time.perf_counter() - t0
        methods["MOPSO"].append(mopso_result)
        if mogwo_runner is not None:
            init = initial_positions(seed)
            t0 = time.perf_counter()
            gr = mogwo_runner(seed, init_x=init, cap=ARCHIVE_CAP)
            gr["runtime"] = time.perf_counter() - t0
            methods["MOGWO"].append(gr)

    # Metrics per run and aggregate median/IQR.
    per_run = {}
    aggregate = {}
    for method, runs in methods.items():
        per_run[method] = []
        for seed, r in zip(SEEDS, runs):
            F = np.asarray(r["archive"].F, dtype=float).reshape(-1, 3)
            rec = {"seed": seed, "evaluations": int(r["evals"]),
                   "archive_size": int(len(F)),
                   "hypervolume": hypervolume_3d(F),
                   "feasible_fraction": float(r["feasible_fraction"]),
                   "runtime_seconds": float(r["runtime"])}
            per_run[method].append(rec)
        if runs:
            aggregate[method] = {key: summarize([r[key] for r in per_run[method]])
                                for key in ("archive_size", "hypervolume", "feasible_fraction", "runtime_seconds")}

    # Convergence: median best-so-far HV at each 300-evaluation checkpoint.
    convergence = {}
    for method, runs in methods.items():
        if not runs: continue
        curves = []
        for r in runs:
            vals = []
            for checkpoint in CHECKPOINTS:
                snap = r["history"].get(checkpoint, np.empty((0, 3)))
                vals.append(hypervolume_3d(snap))
            curves.append(vals)
        curves = np.asarray(curves)
        convergence[method] = {"median": np.median(curves, axis=0).tolist(),
                               "q1": np.percentile(curves, 25, axis=0).tolist(),
                               "q3": np.percentile(curves, 75, axis=0).tolist()}

    # Pareto plot: combine run-0 final archives for an at-a-glance comparison.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    pairs = [(0, 1), (0, 2), (1, 2)]
    labels = ["f1 — unmet demand", "f2 — risk", "f3 — depot effort"]
    for method, runs in methods.items():
        if not runs: continue
        F = np.asarray(runs[0]["archive"].F, dtype=float).reshape(-1, 3)
        for ax, (a, b) in zip(axes, pairs):
            if len(F): ax.scatter(F[:, a], F[:, b], s=22, alpha=.75, label=method)
    for ax, (a, b) in zip(axes, pairs):
        ax.set_xlabel(labels[a]); ax.set_ylabel(labels[b]); ax.grid(alpha=.25); ax.legend()
    fig.suptitle("Final feasible Pareto archives — seed 0")
    fig.tight_layout(); fig.savefig(OUT / "pareto_comparison.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for method, c in convergence.items():
        med = np.asarray(c["median"]); q1 = np.asarray(c["q1"]); q3 = np.asarray(c["q3"])
        ax.plot(CHECKPOINTS, med, marker="o", label=method)
        ax.fill_between(CHECKPOINTS, q1, q3, alpha=.15)
    ax.set(xlabel="Function evaluations", ylabel="Hypervolume (ref. [1.1, 1.1, 1.1])",
           title="Convergence: median hypervolume with IQR band")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "hypervolume_convergence.png", dpi=180); plt.close(fig)

    # Decision pool: all final feasible archives across methods and seeds.
    pool_F, pool_X, pool_method = [], [], []
    for method, runs in methods.items():
        for r in runs:
            for x, f in zip(r["archive"].x, r["archive"].F):
                pool_X.append(np.asarray(x).copy()); pool_F.append(np.asarray(f).copy()); pool_method.append(method)
    decisions = {}
    if pool_F:
        PF, PX = np.asarray(pool_F), np.asarray(pool_X)
        for cap in (0.35, 0.25):
            eligible = np.flatnonzero(PF[:, 1] <= cap)
            fallback = len(eligible) == 0
            candidates = eligible if not fallback else np.arange(len(PF))
            if fallback:
                idx = candidates[np.lexsort((PF[candidates, 0], PF[candidates, 2], PF[candidates, 1]))[0]]
            else:
                idx = candidates[np.lexsort((PF[candidates, 2], PF[candidates, 0]))[0]]
            decisions[f"risk_cap_{cap:.2f}"] = {"method": pool_method[idx], "objectives": PF[idx].tolist(),
                "positions": PX[idx].reshape(6, 2).tolist(), "fallback_used": fallback}
        chosen = np.asarray(decisions["risk_cap_0.35"]["positions"])
        stressed_instance = apply_demand_stress(instance, factor=1.5)
        stressed_F = ObjectiveEvaluator(stressed_instance).evaluate(chosen)
        decisions["demand_stress_factor_1.5"] = {"baseline_objectives": evaluator.evaluate(chosen).tolist(),
            "stressed_objectives": stressed_F.tolist(), "coordinates_held_fixed": True,
            "only_D_slice_changed": "D[8:12, 0:10] multiplied by 1.5"}

    payload = {"protocol": {"seeds": list(SEEDS), "evaluations_per_run": BUDGET,
                "checkpoints": CHECKPOINTS, "hypervolume_reference": REFERENCE.tolist(),
                "archive_capacity": ARCHIVE_CAP, "feasibility_tolerance": TOL},
               "rastrigin_sanity_check": {"runs": rastrigin_runs, "median_best_value": float(np.median([r["best_value"] for r in rastrigin_runs])), "median_absolute_error": float(np.median([r["absolute_error"] for r in rastrigin_runs]))},
               "per_run": per_run, "aggregate_median_iqr": aggregate,
               "convergence": convergence, "decisions": decisions}
    (OUT / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSUMMARY (median [IQR])")
    for method, metrics in aggregate.items():
        print(method)
        for metric, s in metrics.items():
            print(f"  {metric}: {s['median']:.6f} [IQR {s['iqr']:.6f}]")
    print("\nRastrigin sanity check (5 seeds, 1500 evaluations each):")
    print("  median best value:", payload["rastrigin_sanity_check"]["median_best_value"])
    print("  per-seed:", [round(r["best_value"], 8) for r in rastrigin_runs])
    print("\nDecision analysis:")
    print(json.dumps(decisions, indent=2))
    print(f"\nSaved outputs in: {OUT.resolve()}")
    # --- ADDENDUM call (added in R3 update) ---
    run_addendum(methods, instance, evaluator, per_run, rastrigin_runs)
    return payload


# =============================================================================
# ADDENDUM (R3 update) -- everything above this block is unchanged.
# Adds: (1) full-archive stress re-selection, (2) feasibility checks of the
# selected solutions, (3) selected-solution figure, (4) archive-level CSV
# (f1/f2/f3 of every archived point), (5) pooled Pareto plot with the selected
# points, (6) run-level CSVs so the script regenerates every deliverable.
# New files only: nothing already produced (results.json, PNGs) is altered.
# =============================================================================
def _select_point(F, cap):
    """Same rule as the original decision test: f2 <= cap, min f1, tie-break f3.
    If nobody qualifies: report fallback and take min f2 (ties: f3, then f1)."""
    eligible = np.flatnonzero(F[:, 1] <= cap)
    if len(eligible):
        return int(eligible[np.lexsort((F[eligible, 2], F[eligible, 0]))[0]]), False
    return int(np.lexsort((F[:, 0], F[:, 2], F[:, 1]))[0]), True


def _feasibility_report(pos, forbidden):
    pos = np.asarray(pos, dtype=float)
    pair = [float(np.linalg.norm(pos[i] - pos[j])) for i in range(6) for j in range(i + 1, 6)]
    zone = [float(np.linalg.norm(p - z)) for p in pos for z in forbidden]
    V = float(constraint_violation(pos, forbidden))
    return {"V": V, "feasible": bool(V <= TOL),
            "min_pairwise_distance": min(pair), "pairwise_limit": 0.08,
            "min_forbidden_distance": min(zone), "forbidden_limit": 0.09,
            "inside_unit_square": bool(((pos >= 0) & (pos <= 1)).all())}


def run_addendum(methods, instance, evaluator, per_run, rastrigin_runs):
    import csv
    from matplotlib.patches import Circle

    # ---- (6) run-level CSVs (same columns as the CSVs already delivered) ----
    with open(OUT / "per_run_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "seed", "evaluations", "archive_size", "hypervolume",
                    "feasible_fraction", "runtime_seconds"])
        for method, recs in per_run.items():
            for r in recs:
                w.writerow([method, r["seed"], r["evaluations"], r["archive_size"],
                            round(r["hypervolume"], 9), r["feasible_fraction"],
                            round(r["runtime_seconds"], 9)])
    with open(OUT / "rastrigin_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "evaluations", "best_position", "best_value",
                    "known_global_minimum", "absolute_error"])
        for r in rastrigin_runs:
            w.writerow([r["seed"], r["evaluations"], r["best_position"],
                        round(r["best_value"], 8), 0, round(r["absolute_error"], 8)])

    # ---- pooled final archives (same pool/order as the original decision test) ----
    meta, raw = [], []
    for method, runs in methods.items():
        for seed, r in zip(SEEDS, runs):
            for x in r["archive"].x:
                raw.append(np.asarray(x, dtype=float)); meta.append((method, seed))
    if not raw:
        return None
    X = np.clip(np.asarray(raw), 0.0, 1.0).reshape(-1, 6, 2)
    F = evaluator.evaluate(X)
    V = constraint_violation(X, instance["forbidden"])
    stressed_eval = ObjectiveEvaluator(apply_demand_stress(instance, factor=1.5))
    Fs = stressed_eval.evaluate(X)          # coordinates fixed, only D[8:12,0:10] x1.5

    # ---- (4) archive-level CSV: f1/f2/f3 of every archived point ----
    cols = ["method", "seed", "f1", "f2", "f3", "V", "f1_stressed"] + \
           [f"{a}{i+1}" for i in range(6) for a in ("x", "y")]
    with open(OUT / "archive_points.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(cols)
        for (m, s), f, fs, v, p in zip(meta, F, Fs, V, X):
            w.writerow([m, s, f"{f[0]:.9f}", f"{f[1]:.9f}", f"{f[2]:.9f}", f"{v:.3g}",
                        f"{fs[0]:.9f}"] + [f"{c:.9f}" for c in p.reshape(-1)])

    # ---- (1)+(2) stress test on the WHOLE archive, re-selection, checks ----
    changed = np.abs(F[:, 0] - Fs[:, 0]) > 1e-12
    inc = (Fs[:, 0] - F[:, 0])
    out = {"pool_size": int(len(F)),
           "f2_f3_unchanged_by_stress": bool(np.allclose(F[:, 1:], Fs[:, 1:])),
           "archive_points_with_changed_f1": int(changed.sum()),
           "f1_change_among_changed": {
               "max_increase": float(inc[changed].max()) if changed.any() else 0.0,
               "median_increase": float(np.median(inc[changed])) if changed.any() else 0.0,
               "min_change": float(inc[changed].min()) if changed.any() else 0.0},
           "decisions": {}}
    for cap in (0.35, 0.25):
        i, fb = _select_point(F, cap)            # original decision
        j, fb2 = _select_point(Fs, cap)          # decision after stress (re-selected)
        d0 = evaluator.coverage_details(X[i]); d1 = stressed_eval.coverage_details(X[i])
        hr0, hr1 = d0["hourly_unmet_ratio"], d1["hourly_unmet_ratio"]
        top2 = np.sort(hr0)[::-1][:2]
        out["decisions"][f"risk_cap_{cap:.2f}"] = {
            "original_selection": {"method": meta[i][0], "seed": meta[i][1],
                                   "objectives": F[i].tolist(), "fallback_used": fb,
                                   "positions": X[i].tolist(),
                                   "feasibility_checks": _feasibility_report(X[i], instance["forbidden"])},
            "stressed_reselection": {"method": meta[j][0], "seed": meta[j][1],
                                     "objectives_under_stress": Fs[j].tolist(),
                                     "fallback_used": fb2, "positions": X[j].tolist()},
            "same_point_after_stress": bool(i == j),
            "original_point_objectives_under_stress": Fs[i].tolist(),
            "worst_hour_baseline": int(d0["worst_hour_index"]),
            "worst_hour_stressed": int(d1["worst_hour_index"]),
            "gap_between_top2_hours_baseline": float(top2[0] - top2[1]),
            "hourly_unmet_hours_8_to_11": {"baseline": hr0[8:12].tolist(),
                                           "stressed": hr1[8:12].tolist()}}
    (OUT / "extras_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # ---- (3) selected solutions on the map with forbidden zones ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    for ax, cap in zip(axes, (0.35, 0.25)):
        dec = out["decisions"][f"risk_cap_{cap:.2f}"]["original_selection"]
        pos = np.asarray(dec["positions"]); fv = dec["objectives"]; chk = dec["feasibility_checks"]
        g = instance["g"]
        im = ax.imshow(instance["R"].T, origin="lower", extent=(g[0], g[-1], g[0], g[-1]),
                       cmap="magma", alpha=.85)
        ax.scatter(instance["nodes"][:, 0], instance["nodes"][:, 1], c="cyan", s=22,
                   edgecolors="black", linewidths=.4, label="demand points", zorder=3)
        ax.scatter(*instance["depot"], marker="*", s=220, c="lime", edgecolors="black",
                   label="depot", zorder=5)
        for z in instance["forbidden"]:
            ax.add_patch(Circle(z, 0.09, fill=False, ls="--", lw=1.6, ec="white"))
        ax.scatter(instance["forbidden"][:, 0], instance["forbidden"][:, 1], marker="X", s=90,
                   c="white", edgecolors="red", label="forbidden centers", zorder=5)
        ax.scatter(pos[:, 0], pos[:, 1], marker="s", s=90, c="gold", edgecolors="black",
                   label="selected units", zorder=6)
        for k, (px, py) in enumerate(pos, 1):
            ax.annotate(str(k), (px, py), ha="center", va="center", fontsize=7, zorder=7)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="x (normalized)", ylabel="y (normalized)",
               title=(f"Selected solution, risk cap f2 <= {cap:.2f} ({dec['method']})\n"
                      f"f1={fv[0]:.4f}  f2={fv[1]:.4f}  f3={fv[2]:.4f}  V={chk['V']:.1e}  feasible={chk['feasible']}\n"
                      f"min unit gap={chk['min_pairwise_distance']:.3f} (>=0.08), "
                      f"min zone gap={chk['min_forbidden_distance']:.3f} (>=0.09)"))
        ax.legend(loc="upper right", fontsize=7, framealpha=.9)
        fig.colorbar(im, ax=ax, shrink=.75, label="risk R")
    fig.savefig(OUT / "selected_solution.png", dpi=180); plt.close(fig)

    # ---- (5) pooled Pareto projections (all seeds) with selected points ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    pairs = [(0, 1), (0, 2), (1, 2)]; labels = ["f1 - unmet demand", "f2 - risk", "f3 - depot effort"]
    meta_m = np.array([m for m, _ in meta])
    for method in methods:
        mask = meta_m == method
        for ax, (a, b) in zip(axes, pairs):
            ax.scatter(F[mask, a], F[mask, b], s=10, alpha=.45, label=f"{method} (5 seeds pooled)")
    for cap, mk in ((0.35, "*"), (0.25, "D")):
        i, _ = _select_point(F, cap)
        for ax, (a, b) in zip(axes, pairs):
            ax.scatter(F[i, a], F[i, b], marker=mk, s=170, c="red", edgecolors="black",
                       zorder=5, label=f"selected, f2<={cap:.2f}")
    for ax, (a, b) in zip(axes, pairs):
        ax.set_xlabel(labels[a]); ax.set_ylabel(labels[b]); ax.grid(alpha=.25)
    axes[0].legend(fontsize=7)
    fig.suptitle("Pooled final feasible archives (seeds 0-4) with selected operating points")
    fig.tight_layout(); fig.savefig(OUT / "pareto_pooled_with_selected.png", dpi=180); plt.close(fig)

    print("\nADDENDUM outputs: extras_results.json, archive_points.csv, selected_solution.png, "
          "pareto_pooled_with_selected.png, per_run_metrics.csv, rastrigin_results.csv")
    return out


if __name__ == "__main__":
    run_all()
