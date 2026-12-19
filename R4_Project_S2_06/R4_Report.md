# R4 Report - MOGWO + Constraints
**Nour Eldeen Mohamed Nabil - Reg. No. 231010254** | Team S2-06 | Seed 2614

## 1. Method
MOGWO uses 30 wolves and 12 decision variables (6 units x 2 coordinates). Budget: 30 + 99 x 30 = 3,000 evaluations per run, 5 runs (seeds 0-4). Leaders (alpha, beta, delta) come from the Pareto archive by crowding-distance tournament; wolves move to the mean of the three leader-guided positions with `a` falling linearly 2 -> 0. Coordinates are clipped to [0, 1].

## 2. Constraints
V = sum of unit-spacing violations (< 0.08) + forbidden-zone violations (< 0.09). A solution is feasible if V <= 1e-9. Feasible always beats infeasible; infeasible solutions never enter the archive but still count in the 3,000 evaluations and in the feasible fraction.

## 3. Archive
Feasible, non-dominated, max 100 members. When it overflows, the most crowded member is removed (crowding distance). `archive_utils.check_archive()` verifies: size <= 100, all feasible, mutually non-dominated, no duplicates, stored F equals re-evaluated F, coordinates in [0, 1]. All checks pass for every MOGWO and MOPSO archive. `validate_r4.py`: 27 / 27 tests pass.

## 4. Results (5 seeds, shared start, median / IQR)
| Metric | MOGWO | MOPSO |
|---|---:|---:|
| Hypervolume (ref 1.1,1.1,1.1) | 0.6266 / 0.0124 | 0.5962 / 0.0186 |
| Archive size | 80 | 78 |
| Feasible fraction | 0.459 | 0.389 |

MOGWO has the higher median hypervolume and reaches lower f2 (risk) values (best f2 about 0.07-0.11 vs 0.09-0.17 for MOPSO). Figures: `r4_results/mogwo_pareto_seed0.png`, `r4_results/mogwo_convergence.png`. These results are for this instance and budget only, with 5 runs; they are not a general ranking.

## 5. Individual contribution (81 words)
I implemented MOGWO with a feasibility-first constraint rule and a crowding-distance Pareto archive of size 100. I wrote the archive checks and 27 validation tests for the shared constraint function, the archive rules and the MOGWO run, and applied the same checks to the MOPSO archive. I ran MOGWO and MOPSO for five seeds from the same starting pack and produced the comparison table, Pareto plot and convergence plot. `run_mogwo` matches MOPSO's output format, so R3's script runs MOGWO without changes.

## 6. Note for the team
R3 found that `validate_r1.py` fails an exact equality check on array R (difference about 1e-16). I did not change R1's files; MOGWO uses the shared `instance.npz` as supplied.
