"""Reproducibility, boundary, interpolation and objective checks for R1."""
from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np

from data_generator import TEAM_SEED, generate_instance, load_instance
from objectives import ObjectiveEvaluator
from constraints import constraint_violation, is_feasible, clip_positions


def run_validation(instance_path: str | Path = "instance.npz") -> dict[str, object]:
    data = load_instance(instance_path)

    # Required data shapes and normalized coordinate/risk domains.
    assert data["nodes"].shape == (30, 2)
    assert data["D"].shape == (24, 30)
    assert data["g"].shape == (40,)
    assert data["R"].shape == (40, 40)
    assert data["depot"].shape == (2,)
    assert data["forbidden"].shape == (2, 2)
    assert np.all((data["nodes"] >= 0.0) & (data["nodes"] <= 1.0))
    assert np.all((data["R"] >= 0.0) & (data["R"] <= 1.0 + 1e-12))

    # Regenerate with seed 2614 and compare every saved array exactly.
    with tempfile.TemporaryDirectory() as temp_dir:
        regenerated = generate_instance(TEAM_SEED, Path(temp_dir) / "instance.npz")
        for key in ("nodes", "D", "g", "R", "depot", "forbidden"):
            assert np.array_equal(data[key], regenerated[key]), f"Reproducibility failed for {key}."

    evaluator = ObjectiveEvaluator(data)

    # Test RegularGridInterpolator orientation at actual grid nodes.
    grid_queries = np.array([
        [data["g"][10], data["g"][20]],
        [data["g"][30], data["g"][5]],
    ])
    interpolated = evaluator.risk_interpolator(grid_queries)
    expected = np.array([data["R"][10, 20], data["R"][30, 5]])
    assert np.allclose(interpolated, expected, atol=1e-12)

    # A hand-checkable, well-spaced six-unit layout.
    example = np.array([
        [0.10, 0.10],
        [0.10, 0.50],
        [0.10, 0.90],
        [0.50, 0.10],
        [0.50, 0.50],
        [0.90, 0.90],
    ])
    example_F = evaluator.evaluate(example)
    example_V = constraint_violation(example, data["forbidden"])
    assert example_F.shape == (3,)
    assert is_feasible(example, data["forbidden"])
    assert example_V <= 1e-9
    assert np.all((example_F >= 0.0) & (example_F <= 1.0 + 1e-12))

    # Edge case 1: all six units coincide — many pairwise penalties.
    coincident = np.repeat(np.array([[0.5, 0.5]]), 6, axis=0)
    coincident_V = constraint_violation(coincident, data["forbidden"])
    assert coincident_V > 0.0 and not is_feasible(coincident, data["forbidden"])

    # Edge case 2: a unit exactly at a forbidden center — at least 0.09 penalty.
    on_forbidden = example.copy()
    on_forbidden[0] = data["forbidden"][0]
    forbidden_V = constraint_violation(on_forbidden, data["forbidden"])
    assert forbidden_V >= 0.09 - 1e-12
    assert not is_feasible(on_forbidden, data["forbidden"])

    # Edge case 3: out-of-box coordinate is clipped to a valid corner.
    outside = example.copy()
    outside[0] = [-0.4, 1.3]
    clipped = clip_positions(outside)
    assert np.array_equal(clipped[0], np.array([0.0, 1.0]))
    corner_F = evaluator.evaluate(outside)
    assert corner_F.shape == (3,)

    # Batch/vectorization: two candidate layouts at once.
    batch = np.stack((example, coincident), axis=0)
    batch_F = evaluator.evaluate(batch)
    batch_V = constraint_violation(batch, data["forbidden"])
    assert batch_F.shape == (2, 3)
    assert batch_V.shape == (2,)

    return {
        "example_objectives": example_F,
        "example_violation": example_V,
        "coincident_violation": coincident_V,
        "forbidden_violation": forbidden_V,
        "corner_objectives": corner_F,
        "batch_objectives_shape": batch_F.shape,
        "batch_violation_shape": batch_V.shape,
        "interpolation_test": "passed",
        "reproducibility_test": "passed",
        "all_assertions": "passed",
    }


if __name__ == "__main__":
    results = run_validation()
    print("R1 validation summary")
    for key, value in results.items():
        print(f"{key}: {value}")
