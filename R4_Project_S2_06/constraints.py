"""Shared feasibility functions for the S2-06 six-unit placement problem.

R1 supplies this reference implementation alongside the objective model.
R4 is responsible for integrating and jointly validating the feasibility-first
comparison and archive behavior used by MOGWO and the shared optimizers.
"""
from __future__ import annotations

import numpy as np

N_UNITS = 6
UNIT_MIN_DISTANCE = 0.08
FORBIDDEN_MIN_DISTANCE = 0.09
FEASIBILITY_TOLERANCE = 1e-9
DEFAULT_FORBIDDEN = np.array([[0.25, 0.75], [0.75, 0.25]], dtype=float)


def clip_positions(positions: np.ndarray) -> np.ndarray:
    """Validate a (..., 6, 2) position array and clip coordinates to [0, 1]."""
    values = np.asarray(positions, dtype=float)
    if values.shape[-2:] != (N_UNITS, 2):
        raise ValueError(
            f"Expected positions with trailing shape (6, 2); got {values.shape}."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("All unit coordinates must be finite numbers.")
    return np.clip(values, 0.0, 1.0)


def constraint_violation(
    positions: np.ndarray,
    forbidden: np.ndarray = DEFAULT_FORBIDDEN,
) -> np.ndarray | float:
    """Return total spacing/exclusion violation V for one or many candidates.

    Input shape: (6, 2) or (..., 6, 2).
    Output: scalar for one candidate, otherwise one V value per candidate.

    Bound constraints are enforced by clipping coordinates to [0, 1], as
    required by the assignment. V contains the two distance-penalty sums.
    """
    pos = clip_positions(positions)
    blocked = np.asarray(forbidden, dtype=float)
    if blocked.shape != (2, 2):
        raise ValueError(f"Expected forbidden centers with shape (2, 2); got {blocked.shape}.")

    # Pairwise distances for the 15 unique unit pairs (i < j).
    pairwise = np.linalg.norm(pos[..., :, None, :] - pos[..., None, :, :], axis=-1)
    upper_i, upper_j = np.triu_indices(N_UNITS, k=1)
    pair_distances = pairwise[..., upper_i, upper_j]
    pair_penalty = np.maximum(0.0, UNIT_MIN_DISTANCE - pair_distances).sum(axis=-1)

    # Distances from each of the six units to each of the two exclusion centers.
    blocked_distances = np.linalg.norm(pos[..., :, None, :] - blocked, axis=-1)
    blocked_penalty = np.maximum(
        0.0, FORBIDDEN_MIN_DISTANCE - blocked_distances
    ).sum(axis=(-2, -1))

    total = pair_penalty + blocked_penalty
    if np.ndim(total) == 0:
        return float(total)
    return total


def is_feasible(
    positions: np.ndarray,
    forbidden: np.ndarray = DEFAULT_FORBIDDEN,
    tolerance: float = FEASIBILITY_TOLERANCE,
) -> np.ndarray | bool:
    """Return True exactly when V <= 1e-9 (the default project rule)."""
    violation = constraint_violation(positions, forbidden=forbidden)
    result = np.asarray(violation) <= tolerance
    if result.ndim == 0:
        return bool(result)
    return result
