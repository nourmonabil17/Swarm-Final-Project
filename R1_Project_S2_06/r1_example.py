"""Print the hand-checkable R1 objective and constraint example."""
from data_generator import load_instance
from objectives import ObjectiveEvaluator
from constraints import constraint_violation, is_feasible
import numpy as np

instance = load_instance("instance.npz")
evaluator = ObjectiveEvaluator(instance)
positions = np.array([
    [0.10, 0.10],
    [0.10, 0.50],
    [0.10, 0.90],
    [0.50, 0.10],
    [0.50, 0.50],
    [0.90, 0.90],
])

details = evaluator.coverage_details(positions)
F = evaluator.evaluate(positions)
V = constraint_violation(positions, instance["forbidden"])

np.set_printoptions(precision=6, suppress=True)
print("Six fixed unit positions (normalized simulation units):")
print(positions)
print("Nearest-unit distances d_j for 30 demand points:")
print(details["d_j"])
print("Gaussian coverage scores c_j for 30 demand points:")
print(details["c_j"])
print("Hourly unmet-demand ratios:")
print(details["hourly_unmet_ratio"])
print(f"Worst unmet-demand hour index: {details['worst_hour_index']}")
print(f"f1 = {F[0]:.9f}")
print(f"f2 = {F[1]:.9f}")
print(f"f3 = {F[2]:.9f}")
print(f"V  = {V:.12f}")
print(f"Feasible (V <= 1e-9): {is_feasible(positions, instance['forbidden'])}")
