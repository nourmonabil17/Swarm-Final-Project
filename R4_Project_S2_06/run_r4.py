"""Run MOGWO (5 seeds) and compare with MOPSO. Saves tables and plots.

Student : Nour Eldeen Mohamed Nabil
Reg. No.: 231010254
Team    : S2-06  (seed 2614)

Run:  python run_r4.py        -> creates the folder r4_results/
"""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mopso import run_mopso, initial_positions, evaluator, instance
from mogwo import run_mogwo
from archive_utils import check_archive, save_archive_csv
from r3_experiments import hypervolume_3d          # same HV function as R3

OUT = Path("r4_results")
OUT.mkdir(exist_ok=True)
SEEDS = range(5)
CHECKPOINTS = list(range(300, 3001, 300))
FORB = instance["forbidden"]

runs = {"MOGWO": [], "MOPSO": []}
rows = []
for s in SEEDS:
    init = initial_positions(s)                     # SAME start for both methods
    runs["MOGWO"].append(run_mogwo(s, init_x=init.copy()))
    runs["MOPSO"].append(run_mopso(s, init_x=init.copy()))

for method, rs in runs.items():
    for s, r in zip(SEEDS, rs):
        F = np.array(r["archive"].F).reshape(-1, 3)
        ok = all(check_archive(r["archive"], evaluator, FORB).values())
        rows.append({"method": method, "seed": s, "evaluations": r["evals"],
                     "archive_size": len(F), "hypervolume": hypervolume_3d(F),
                     "feasible_fraction": r["feasible_fraction"],
                     "best_f1": F[:, 0].min(), "best_f2": F[:, 1].min(),
                     "best_f3": F[:, 2].min(), "archive_checks_ok": ok})

with open(OUT / "mogwo_vs_mopso_runs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys())
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})

# --- median / IQR summary ---
summary = {}
for method in runs:
    mine = [r for r in rows if r["method"] == method]
    summary[method] = {}
    for key in ("archive_size", "hypervolume", "feasible_fraction"):
        v = np.array([r[key] for r in mine], dtype=float)
        summary[method][key] = {"median": float(np.median(v)),
                                "iqr": float(np.percentile(v, 75) - np.percentile(v, 25))}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))

# --- MOGWO archive of seed 0 (CSV) ---
save_archive_csv(runs["MOGWO"][0]["archive"], evaluator, FORB, OUT / "mogwo_archive_seed0.csv")

# --- Figure 1: Pareto projections (seed 0) ---
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
pairs, labels = [(0, 1), (0, 2), (1, 2)], ["f1 unmet demand", "f2 risk", "f3 depot effort"]
for method in runs:
    F = np.array(runs[method][0]["archive"].F).reshape(-1, 3)
    for ax, (a, b) in zip(axes, pairs):
        ax.scatter(F[:, a], F[:, b], s=22, alpha=.75, label=method)
for ax, (a, b) in zip(axes, pairs):
    ax.set_xlabel(labels[a]); ax.set_ylabel(labels[b]); ax.grid(alpha=.25); ax.legend()
fig.suptitle("MOGWO vs MOPSO - final feasible archives (seed 0)")
fig.tight_layout(); fig.savefig(OUT / "mogwo_pareto_seed0.png", dpi=160); plt.close(fig)

# --- Figure 2: convergence (median HV, IQR band) ---
fig, ax = plt.subplots(figsize=(8, 5))
for method, rs in runs.items():
    curves = np.array([[hypervolume_3d(r["history"][c]) for c in CHECKPOINTS] for r in rs])
    ax.plot(CHECKPOINTS, np.median(curves, 0), marker="o", label=method)
    ax.fill_between(CHECKPOINTS, np.percentile(curves, 25, 0), np.percentile(curves, 75, 0), alpha=.15)
ax.set(xlabel="Function evaluations", ylabel="Hypervolume (ref 1.1,1.1,1.1)",
       title="Convergence: median HV with IQR band")
ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
fig.savefig(OUT / "mogwo_convergence.png", dpi=160); plt.close(fig)

print("\nMedian over 5 seeds (IQR)")
for m, d in summary.items():
    print(f"{m:6s} HV {d['hypervolume']['median']:.4f} ({d['hypervolume']['iqr']:.4f}) | "
          f"archive {d['archive_size']['median']:.0f} | "
          f"feasible frac {d['feasible_fraction']['median']:.3f}")
print("All archive checks OK:", all(r["archive_checks_ok"] for r in rows))
print("Saved to", OUT.resolve())
