"""MOGWO - Multi-Objective Grey Wolf Optimizer with constraints (Role R4).

Student : Nour Eldeen Mohamed Nabil
Reg. No.: 231010254
Team    : S2-06  (seed 2614)  -  Event Crowd Safety Monitoring

What it does (in simple words)
------------------------------
* 30 wolves, each wolf = 12 numbers = 6 units x (x, y).
* 3,000 evaluations in total  ->  30 (start) + 99 iterations x 30 wolves.
* The 3 leaders (alpha, beta, delta) are picked from the Pareto archive.
* Every wolf moves towards the average of the 3 leader-guided positions.
* Constraints: feasibility first (V <= 1e-9 is feasible), then Pareto dominance.
* Archive: only feasible, non-dominated solutions, max 100 (crowding distance).

The function run_mogwo() returns the same dictionary as R2's run_mopso(),
so R3's experiments script can use it without any change.
"""
import numpy as np

# Shared pieces written by teammates (R1 = data/objectives/constraints,
# R2 = Archive, crowding distance, dominance, shared start swarm).
from mopso import (Archive, initial_positions, crowding_distance, dominates,
                   evaluator, instance, TOL, N_PARTICLES, N_ITERS,
                   ARCHIVE_CAP, CHECKPOINT_STEP)
from constraints import constraint_violation

N_WOLVES = N_PARTICLES          # 30 wolves (same as MOPSO's 30 particles)
DIM = 12                        # 6 units x 2 coordinates


def evaluate(xmat):
    """Clip to [0,1], then return objectives F (n,3) and violation V (n,)."""
    pos = np.clip(xmat, 0.0, 1.0).reshape(-1, 6, 2)
    return evaluator.evaluate(pos), constraint_violation(pos, instance["forbidden"])


def pick_leaders(archive, F, V, x, rng):
    """Return 3 leaders (alpha, beta, delta).

    Normal case : the archive has feasible solutions -> choose from it with a
                  crowding-distance tournament (prefers less crowded regions).
    Early case  : the archive is empty -> use the 3 least-violating wolves.
    """
    if len(archive.F) == 0:
        best = np.argsort(V)[:3]
        return [x[k].copy() for k in best]

    cd = crowding_distance(np.array(archive.F))
    leaders = []
    for _ in range(3):
        leaders.append(np.array(archive.select_leader(cd, rng)))
    return leaders


def run_mogwo(seed, init_x=None, cap=ARCHIVE_CAP):
    """Run one MOGWO run (3,000 evaluations).

    Returns {"evals", "archive", "history", "feasible_fraction"} like MOPSO.
    """
    rng = np.random.default_rng([seed, 4])          # R4's own random stream
    archive = Archive(cap, rng)                     # capped at 100 -> final result
    history = Archive(None, rng)                    # uncapped -> convergence curve
    snapshots = {}
    feasible_evals = 0

    x = initial_positions(seed) if init_x is None else np.array(init_x, dtype=float)
    n = x.shape[0]

    # --- evaluate the starting pack (counts as 30 evaluations) ---
    F, V = evaluate(x)
    evals = n
    feasible_evals += int((V <= TOL).sum())
    for i in range(n):
        archive.try_add(x[i], F[i], V[i])
        history.try_add(x[i], F[i], V[i])

    # --- main loop: 99 iterations x 30 wolves = 2,970 evaluations ---
    for it in range(N_ITERS):
        a = 2.0 * (1.0 - it / N_ITERS)              # a goes 2 -> 0 (explore -> exploit)
        leaders = pick_leaders(archive, F, V, x, rng)

        for i in range(n):
            candidates = []
            for lead in leaders:
                A = 2.0 * a * rng.random(DIM) - a   # in [-a, a]
                C = 2.0 * rng.random(DIM)           # in [0, 2]
                D = np.abs(C * lead - x[i])
                candidates.append(lead - A * D)
            x[i] = np.clip(np.mean(candidates, axis=0), 0.0, 1.0)

        F, V = evaluate(x)
        evals += n
        feasible_evals += int((V <= TOL).sum())
        for i in range(n):
            archive.try_add(x[i], F[i], V[i])
            history.try_add(x[i], F[i], V[i])

        if evals % CHECKPOINT_STEP == 0:
            snapshots[evals] = np.array(history.F).reshape(-1, 3).copy()

    return {
        "evals": evals,
        "archive": archive,
        "history": snapshots,
        "feasible_fraction": feasible_evals / evals,
    }


if __name__ == "__main__":
    for s in range(5):
        r = run_mogwo(s)
        print("seed", s, "| evals", r["evals"], "| archive", len(r["archive"].F),
              "| feasible fraction %.3f" % r["feasible_fraction"])
