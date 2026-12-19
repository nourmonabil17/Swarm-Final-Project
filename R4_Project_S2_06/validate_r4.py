"""Validation tests for R4 (constraints + archive + MOGWO).

Student : Nour Eldeen Mohamed Nabil
Reg. No.: 231010254
Team    : S2-06  (seed 2614)

Run:  python validate_r4.py      (prints PASS / FAIL for every test)
"""
import numpy as np

from mopso import Archive, run_mopso, evaluator, instance
from constraints import constraint_violation, is_feasible
from archive_utils import check_archive
from mogwo import run_mogwo

FORB = instance["forbidden"]
results = []


def test(name, ok):
    results.append(bool(ok))
    print(("PASS  " if ok else "FAIL  ") + name)


# ---------- 1. Constraint function (hand-checked cases) ----------
good = np.array([[.10, .10], [.10, .50], [.10, .90],
                 [.50, .10], [.50, .50], [.90, .90]])
test("1a feasible layout has V = 0", constraint_violation(good, FORB) == 0.0)

two_same = good.copy(); two_same[1] = two_same[0]            # distance 0 -> penalty 0.08
test("1b two units at same spot: V = 0.08",
     abs(constraint_violation(two_same, FORB) - 0.08) < 1e-12)

on_zone = good.copy(); on_zone[4] = FORB[0]                  # distance 0 -> penalty 0.09
test("1c unit on forbidden centre: V = 0.09",
     abs(constraint_violation(on_zone, FORB) - 0.09) < 1e-12)

edge = good.copy(); edge[1] = edge[0] + [0.08, 0.0]          # exactly 0.08 apart
test("1d distance exactly 0.08 is feasible", is_feasible(edge, FORB))

test("1e batch input (3,6,2) gives 3 values",
     np.shape(constraint_violation(np.stack([good, two_same, on_zone]), FORB)) == (3,))

# ---------- 2. Archive rules (feasibility first) ----------
rng = np.random.default_rng(0)
x = np.zeros(12)

a = Archive(cap=100, rng=rng)
a.try_add(x, np.array([0.1, 0.1, 0.1]), 0.5)                 # infeasible
test("2a infeasible solution is rejected", len(a.F) == 0)

a.try_add(x, np.array([0.5, 0.5, 0.5]), 0.0)
a.try_add(x, np.array([0.6, 0.6, 0.6]), 0.0)                 # dominated
test("2b dominated solution is rejected", len(a.F) == 1)

a.try_add(x, np.array([0.4, 0.4, 0.4]), 0.0)                 # dominates the old one
test("2c new dominator removes the old one",
     len(a.F) == 1 and np.allclose(a.F[0], 0.4))

a.try_add(x, np.array([0.3, 0.6, 0.4]), 0.0)                 # trade-off
test("2d trade-off solution is kept (2 members)", len(a.F) == 2)

big = Archive(cap=100, rng=np.random.default_rng(1))
for t in np.linspace(0, 1, 150):                             # 150 non-dominated points
    big.try_add(x, np.array([t, 1 - t, 0.5]), 0.0)
test("2e archive never grows over 100", len(big.F) == 100)

# ---------- 3. MOGWO run ----------
r = run_mogwo(0)
test("3a MOGWO uses exactly 3000 evaluations", r["evals"] == 3000)
test("3b MOGWO archive has solutions (1..100)", 1 <= len(r["archive"].F) <= 100)
checks = check_archive(r["archive"], evaluator, FORB)
for k, v in checks.items():
    test(f"3c MOGWO archive: {k}", v)
test("3d feasible fraction between 0 and 1", 0 < r["feasible_fraction"] < 1)
test("3e history has 10 checkpoints (300..3000)",
     sorted(r["history"].keys()) == list(range(300, 3001, 300)))

r2 = run_mogwo(0)
test("3f same seed gives identical archive",
     np.array_equal(np.array(r["archive"].F), np.array(r2["archive"].F)))

# ---------- 4. Same checks on the teammate's MOPSO archive ----------
m = run_mopso(0)
for k, v in check_archive(m["archive"], evaluator, FORB).items():
    test(f"4  MOPSO archive: {k}", v)

print(f"\n{sum(results)} / {len(results)} tests passed")
raise SystemExit(0 if all(results) else 1)
