"""Archive utilities and checks (Role R4).

Student : Nour Eldeen Mohamed Nabil
Reg. No.: 231010254
Team    : S2-06  (seed 2614)

Small helper functions used to CHECK any Pareto archive (MOGWO, MOPSO,
Random Search) and to save it to a CSV file.
"""
import csv
import numpy as np

from constraints import constraint_violation
from mopso import dominates

TOL = 1e-9


def non_dominated(F):
    """True if no point in F dominates another point (minimization)."""
    F = np.asarray(F, dtype=float).reshape(-1, 3)
    for i in range(len(F)):
        for j in range(len(F)):
            if i != j and dominates(F[i], F[j]):
                return False
    return True


def check_archive(archive, evaluator, forbidden, cap=100):
    """Run the 6 archive checks. Returns {check name: True/False}."""
    X = np.clip(np.array(archive.x, dtype=float).reshape(-1, 6, 2), 0.0, 1.0)
    F = np.array(archive.F, dtype=float).reshape(-1, 3)
    V = np.atleast_1d(constraint_violation(X, forbidden))
    F_again = evaluator.evaluate(X).reshape(-1, 3)

    return {
        "size <= cap (100)":               len(F) <= cap,
        "all solutions feasible (V<=1e-9)": bool(np.all(V <= TOL)),
        "no solution dominates another":    non_dominated(F),
        "no duplicate objective vectors":   len(np.unique(F, axis=0)) == len(F),
        "stored F matches re-evaluation":   bool(np.allclose(F, F_again, atol=1e-12)),
        "coordinates inside [0,1]":         bool(np.all((X >= 0) & (X <= 1))),
    }


def save_archive_csv(archive, evaluator, forbidden, path):
    """Save f1, f2, f3, V and the 12 coordinates of every archived solution."""
    X = np.clip(np.array(archive.x, dtype=float).reshape(-1, 6, 2), 0.0, 1.0)
    F = evaluator.evaluate(X).reshape(-1, 3)
    V = np.atleast_1d(constraint_violation(X, forbidden))
    head = ["f1", "f2", "f3", "V"] + [f"{a}{i+1}" for i in range(6) for a in "xy"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for f, v, p in zip(F, V, X):
            w.writerow([f"{f[0]:.9f}", f"{f[1]:.9f}", f"{f[2]:.9f}", f"{v:.3g}"]
                       + [f"{c:.9f}" for c in p.reshape(-1)])
