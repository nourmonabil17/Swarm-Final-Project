# R4 - MOGWO + Constraints
**Nour Eldeen Mohamed Nabil - Reg. No. 231010254**
Team S2-06 | Seed 2614 | Event Crowd Safety Monitoring

## What R4 does
1. **MOGWO** - Multi-Objective Grey Wolf Optimizer (30 wolves, 3,000 evaluations).
2. **Constraints** - feasibility first: a solution is feasible when `V <= 1e-9`
   (unit gap >= 0.08, forbidden-zone gap >= 0.09).
3. **Pareto archive** - only feasible, non-dominated solutions, max 100, pruned by crowding distance.
4. **Validation** - 27 tests for the constraint function, archive rules and MOGWO.

## My files (R4)
| File | Purpose |
|---|---|
| `mogwo.py` | MOGWO algorithm - `run_mogwo(seed, init_x=None, cap=100)` |
| `archive_utils.py` | `check_archive()` (6 checks) and `save_archive_csv()` |
| `validate_r4.py` | All tests - prints PASS / FAIL |
| `run_r4.py` | Runs 5 seeds, MOGWO vs MOPSO, saves tables + plots |
| `R4_Report.md` | Short report + my contribution paragraph |
| `r4_results/` | CSV tables and PNG plots |

## Teammate files (copied here so everything runs - do not edit)
- **R1:** `data_generator.py`, `objectives.py`, `constraints.py`, `instance.npz`, `seed.txt`, `requirements.txt`
- **R2:** `mopso.py` (I reuse its `Archive`, `crowding_distance`, `dominates`, `initial_positions`)
- **R3:** `r3_experiments.py` (I reuse its `hypervolume_3d`; it also runs MOGWO automatically)

## How to run
```bash
python -m pip install -r requirements.txt
python validate_r4.py      # 27 / 27 tests should pass
python run_r4.py           # creates r4_results/
python r3_experiments.py   # (optional) full team comparison: Random Search + MOPSO + MOGWO
```

## How MOGWO works (short)
- Each wolf = 12 numbers (6 units x x,y), clipped to [0, 1].
- Each iteration: pick 3 leaders (alpha, beta, delta) from the archive with a crowding-distance tournament.
- Each wolf moves to the average of three positions `leader - A*|C*leader - x|`; `a` falls from 2 to 0.
- All 30 wolves are evaluated (30 + 99 x 30 = 3,000), then feasible non-dominated ones enter the archive.
- If the archive is still empty, the 3 least-violating wolves are the leaders.

## Handoff to R3
`run_mogwo(seed, init_x=..., cap=100)` returns `evals`, `archive`, `history`, `feasible_fraction`
(same as MOPSO). Put `mogwo.py` in the same folder as R1/R2/R3 files - R3's script uses it automatically.
Both MOGWO and MOPSO start from `initial_positions(seed)`.
