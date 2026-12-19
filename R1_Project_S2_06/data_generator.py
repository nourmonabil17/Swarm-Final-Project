"""Reproducible synthetic data generator for team S2-06 (seed 2614).

The random-draw order below follows the course workbook exactly. Do not
reorder, combine, or add random draws before the saved arrays are generated.
All coordinates and raster values are normalized simulation units.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

TEAM_SEED = 2614


def generate_instance(
    seed: int = TEAM_SEED,
    output_path: str | Path = "instance.npz",
) -> dict[str, np.ndarray]:
    """Generate and save the S2-06 multimodal instance.

    Random draw order (as prescribed in the workbook):
      1) demand-node coordinates, 2) base demand,
      3) peak hours, 4) four risk hot-spots.

    Returns a dictionary containing exactly the six arrays saved in NPZ.
    """
    rng = np.random.default_rng(seed)

    # 1. Thirty venue observation / crowd-demand points in [0, 1]^2.
    nodes = rng.uniform(0.05, 0.95, (30, 2))
    base = rng.uniform(0.5, 1.5, 30)

    # 2. Cyclic 24-hour demand profile for each observation point.
    peak = rng.integers(0, 24, 30)
    t = np.arange(24)[:, None]
    dt = np.minimum(abs(t - peak), 24 - abs(t - peak))
    D = base[None, :] * (0.25 + np.exp(-dt**2 / 18))

    # 3. Four risk hot-spots and a 40 x 40 risk raster.
    hot = rng.uniform(0.15, 0.85, (4, 2))
    g = np.linspace(0, 1, 40)
    X, Y = np.meshgrid(g, g, indexing="ij")
    xy = np.stack([X, Y], axis=-1)
    bumps = np.exp(
        -np.sum((xy[:, :, None, :] - hot) ** 2, axis=-1)
        / (2 * 0.10**2)
    ).max(axis=2)
    R = 0.6 * bumps + 0.2 * (
        np.sin(6 * np.pi * X) ** 2 + np.sin(6 * np.pi * Y) ** 2
    )

    # 4. Common depot and two exclusion-zone centers.
    depot = np.array([0.5, 0.5])
    forbidden = np.array([[0.25, 0.75], [0.75, 0.25]])

    # Keep the exact key names and array order specified in the assignment.
    np.savez(
        output_path,
        nodes=nodes,
        D=D,
        g=g,
        R=R,
        depot=depot,
        forbidden=forbidden,
    )

    return {
        "nodes": nodes,
        "D": D,
        "g": g,
        "R": R,
        "depot": depot,
        "forbidden": forbidden,
    }


def load_instance(path: str | Path = "instance.npz") -> dict[str, np.ndarray]:
    """Load the six project arrays without allowing pickled objects."""
    with np.load(path, allow_pickle=False) as saved:
        required = ("nodes", "D", "g", "R", "depot", "forbidden")
        missing = [key for key in required if key not in saved.files]
        if missing:
            raise KeyError(f"Missing required arrays in {path}: {missing}")
        return {key: np.array(saved[key]) for key in required}


if __name__ == "__main__":
    data = generate_instance()
    Path("seed.txt").write_text(f"{TEAM_SEED}\n", encoding="utf-8")
    print(f"Generated instance.npz using seed {TEAM_SEED}.")
    for name, array in data.items():
        print(f"{name:10s} shape={array.shape!s:10s} dtype={array.dtype}")
