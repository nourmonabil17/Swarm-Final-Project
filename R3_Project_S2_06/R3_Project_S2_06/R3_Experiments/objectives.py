"""Three minimization objectives for S2-06 event crowd safety monitoring.

The evaluator accepts one candidate with shape (6, 2), or a batch with shape
(..., 6, 2). It returns objective vectors in the order [f1, f2, f3].
All spatial coordinates and objectives are normalized simulation units.
"""
from __future__ import annotations

from typing import Mapping
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from constraints import (
    FEASIBILITY_TOLERANCE,
    clip_positions,
    constraint_violation,
    is_feasible,
)

DEFAULT_KERNEL_WIDTH = 0.12
N_UNITS = 6


class ObjectiveEvaluator:
    """Pre-built evaluator; construct once and reuse inside optimizer loops."""

    def __init__(
        self,
        instance: Mapping[str, np.ndarray],
        kernel_width: float = DEFAULT_KERNEL_WIDTH,
    ) -> None:
        required = ("nodes", "D", "g", "R", "depot", "forbidden")
        missing = [key for key in required if key not in instance]
        if missing:
            raise KeyError(f"Instance is missing required arrays: {missing}")

        self.nodes = np.asarray(instance["nodes"], dtype=float)
        self.D = np.asarray(instance["D"], dtype=float)
        self.g = np.asarray(instance["g"], dtype=float)
        self.R = np.asarray(instance["R"], dtype=float)
        self.depot = np.asarray(instance["depot"], dtype=float)
        self.forbidden = np.asarray(instance["forbidden"], dtype=float)
        self.kernel_width = float(kernel_width)

        if self.nodes.shape != (30, 2):
            raise ValueError(f"nodes must have shape (30, 2), got {self.nodes.shape}.")
        if self.D.shape != (24, 30):
            raise ValueError(f"D must have shape (24, 30), got {self.D.shape}.")
        if self.g.shape != (40,) or self.R.shape != (40, 40):
            raise ValueError("g and R must have shapes (40,) and (40, 40).")
        if self.depot.shape != (2,) or self.forbidden.shape != (2, 2):
            raise ValueError("depot must be (2,) and forbidden must be (2, 2).")
        if not np.isfinite(self.kernel_width) or self.kernel_width <= 0:
            raise ValueError("kernel_width must be a positive finite number.")
        if np.any(self.D < 0) or np.any(self.D.sum(axis=1) <= 0):
            raise ValueError("Demand values must be non-negative with positive hourly totals.")

        # IMPORTANT: R is constructed with meshgrid(indexing='ij'). Its first
        # axis is x and its second axis is y, so query points must be [x, y].
        self.risk_interpolator = RegularGridInterpolator(
            (self.g, self.g),
            self.R,
            method="linear",
            bounds_error=True,
        )
        self._hourly_demand_totals = self.D.sum(axis=1)

    def coverage_details(self, positions: np.ndarray) -> dict[str, np.ndarray | float]:
        """Return d_j, c_j and unmet-demand ratio for all 24 hours.

        This detailed method is intended for the R1 hand-calculation example;
        it accepts one (6, 2) solution rather than a batch.
        """
        pos = clip_positions(positions)
        if pos.ndim != 2:
            raise ValueError("coverage_details expects one candidate with shape (6, 2).")

        # distances[i, j] is the distance from unit i to demand node j.
        distances = np.linalg.norm(pos[:, None, :] - self.nodes[None, :, :], axis=-1)
        d_j = distances.min(axis=0)
        c_j = np.exp(-(d_j**2) / (2.0 * self.kernel_width**2))
        hourly_unmet_ratio = (self.D * (1.0 - c_j)[None, :]).sum(axis=1) / self._hourly_demand_totals
        return {
            "d_j": d_j,
            "c_j": c_j,
            "hourly_unmet_ratio": hourly_unmet_ratio,
            "worst_hour_index": int(np.argmax(hourly_unmet_ratio)),
            "f1": float(np.max(hourly_unmet_ratio)),
        }

    def evaluate_components(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (f1, f2, f3), each scalar or shaped like the batch dimensions."""
        pos = clip_positions(positions)
        batch_shape = pos.shape[:-2]

        # f1: distance to nearest unit for every demand node, then worst hour.
        distances = np.linalg.norm(pos[..., :, None, :] - self.nodes, axis=-1)
        d_j = distances.min(axis=-2)
        coverage = np.exp(-(d_j**2) / (2.0 * self.kernel_width**2))
        hourly_unmet_ratio = (
            self.D * (1.0 - coverage)[..., None, :]
        ).sum(axis=-1) / self._hourly_demand_totals
        f1 = hourly_unmet_ratio.max(axis=-1)

        # f2: bilinear interpolation at the six unit positions, then mean risk.
        flat_points = pos.reshape(-1, 2)
        interpolated_risk = self.risk_interpolator(flat_points)
        interpolated_risk = interpolated_risk.reshape(batch_shape + (N_UNITS,))
        f2 = interpolated_risk.mean(axis=-1)

        # f3: mean depot distance normalized by the maximum square diagonal.
        depot_distances = np.linalg.norm(pos - self.depot, axis=-1)
        f3 = depot_distances.sum(axis=-1) / (N_UNITS * np.sqrt(2.0))

        return np.asarray(f1), np.asarray(f2), np.asarray(f3)

    def evaluate(self, positions: np.ndarray) -> np.ndarray:
        """Return [..., 3] objective array in the order [f1, f2, f3]."""
        f1, f2, f3 = self.evaluate_components(positions)
        return np.stack((f1, f2, f3), axis=-1)

    def evaluate_with_violation(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray | float]:
        """Convenience interface for optimizers: objective vector(s) and V."""
        return self.evaluate(positions), constraint_violation(positions, self.forbidden)


def apply_demand_stress(
    instance: Mapping[str, np.ndarray],
    factor: float = 1.5,
) -> dict[str, np.ndarray]:
    """Copy the instance and apply the assignment's demand stress scenario.

    The baseline instance is never modified. Only D[8:12, 0:10] is multiplied.
    Use this after the team has an archived/selected placement, holding its
    coordinates fixed while recomputing f1.
    """
    if factor <= 0 or not np.isfinite(factor):
        raise ValueError("factor must be a positive finite number.")
    stressed = {key: np.array(value, copy=True) for key, value in instance.items()}
    stressed["D"][8:12, 0:10] *= factor
    return stressed


__all__ = [
    "ObjectiveEvaluator",
    "DEFAULT_KERNEL_WIDTH",
    "apply_demand_stress",
    "constraint_violation",
    "is_feasible",
    "clip_positions",
    "FEASIBILITY_TOLERANCE",
]
