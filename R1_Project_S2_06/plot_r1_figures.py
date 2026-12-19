"""Create the three figures owned by R1 for the S2-06 project."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import Normalize

from data_generator import load_instance
from objectives import ObjectiveEvaluator


def make_figures(
    instance_path: str | Path = "instance.npz",
    output_dir: str | Path = "figures",
) -> dict[str, Path]:
    data = load_instance(instance_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    evaluator = ObjectiveEvaluator(data)

    saved: dict[str, Path] = {}

    # Figure 1 — points over the 40 x 40 risk raster.
    fig, ax = plt.subplots(figsize=(8.2, 6.5), constrained_layout=True)
    image = ax.imshow(
        data["R"].T,
        origin="lower",
        extent=(data["g"][0], data["g"][-1], data["g"][0], data["g"][-1]),
        aspect="equal",
        cmap="magma",
    )
    points = ax.scatter(
        data["nodes"][:, 0], data["nodes"][:, 1],
        c="cyan", edgecolors="black", linewidths=0.55,
        s=42, label="30 demand / observation points", zorder=3,
    )
    depot = ax.scatter(
        data["depot"][0], data["depot"][1],
        marker="*", s=230, c="lime", edgecolors="black",
        linewidths=0.8, label="Depot", zorder=5,
    )
    forbidden = ax.scatter(
        data["forbidden"][:, 0], data["forbidden"][:, 1],
        marker="X", s=130, c="white", edgecolors="red",
        linewidths=1.5, label="Forbidden-zone centers", zorder=5,
    )
    for center in data["forbidden"]:
        ax.add_patch(Circle(center, 0.09, fill=False, linestyle="--", linewidth=1.4, edgecolor="white"))
    fig.colorbar(image, ax=ax, label="Risk raster R (normalized simulation units)")
    ax.set(
        title="Figure 1 — S2-06 Venue Demand Points and Congestion-Risk Map",
        xlabel="Normalized x coordinate",
        ylabel="Normalized y coordinate",
        xlim=(0, 1), ylim=(0, 1),
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.text(
        0.01, -0.16,
        "All coordinates and raster values are normalized simulation units. Dashed circles show 0.09 exclusion radii.",
        transform=ax.transAxes, fontsize=8,
    )
    path = out / "figure1_risk_map.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    saved["figure1"] = path

    # Figure 2 — all node-level profiles plus total demand and the peak hour.
    hourly_total = data["D"].sum(axis=1)
    worst_hour = int(np.argmax(hourly_total))
    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    hours = np.arange(24)
    node_norm = Normalize(vmin=1, vmax=data["D"].shape[1])
    node_cmap = plt.get_cmap("viridis")
    for j in range(data["D"].shape[1]):
        ax.plot(hours, data["D"][:, j], color=node_cmap(node_norm(j + 1)),
                alpha=0.55, linewidth=0.85)
    node_mappable = plt.cm.ScalarMappable(norm=node_norm, cmap=node_cmap)
    node_mappable.set_array([])
    colorbar_axis = fig.add_axes([0.87, 0.20, 0.025, 0.66])
    fig.colorbar(node_mappable, cax=colorbar_axis, label="Demand-point index (1–30)")
    ax.plot(hours, hourly_total, color="black", linewidth=2.6, marker="o", markersize=4,
            label="Total demand across 30 points")
    ax.axvline(worst_hour, color="crimson", linestyle="--", linewidth=1.6,
               label=f"Highest total-demand hour: {worst_hour}")
    ax.scatter([worst_hour], [hourly_total[worst_hour]], s=80, color="crimson", zorder=5)
    ax.set(
        title="Figure 2 — Crowd-Monitoring Demand over 24 Hours",
        xlabel="Hour of simulated day (0–23)",
        ylabel="Demand (normalized simulation units)",
        xlim=(0, 23),
    )
    ax.set_xticks(np.arange(0, 24, 2))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.subplots_adjust(left=0.10, right=0.83, bottom=0.18, top=0.90)
    fig.text(
        0.10, 0.035,
        "Colored curves: individual demand points (indexed by the colorbar). The black curve is total hourly demand. f1 uses the maximum unmet-demand ratio, not this total-demand peak automatically.",
        fontsize=8,
    )
    path = out / "figure2_demand_24h.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    saved["figure2"] = path

    # Figure 4 — objective slice: five fixed units, one unit moved over the grid.
    fixed_five = np.array([
        [0.10, 0.10],
        [0.10, 0.90],
        [0.90, 0.10],
        [0.90, 0.90],
        [0.50, 0.50],
    ])
    gx, gy = np.meshgrid(data["g"], data["g"], indexing="xy")
    variable_positions = np.column_stack((gx.ravel(), gy.ravel()))
    candidates = np.repeat(fixed_five[None, :, :], variable_positions.shape[0], axis=0)
    candidates = np.concatenate((candidates, variable_positions[:, None, :]), axis=1)
    objective_values = evaluator.evaluate(candidates)
    f1_slice = objective_values[:, 0].reshape(gx.shape)
    f2_slice = objective_values[:, 1].reshape(gx.shape)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.7), constrained_layout=True)
    for ax, surface, label, title, cmap in [
        (axes[0], f2_slice, r"$f_2$ (mean interpolated risk)", "Exposure-risk slice", "viridis"),
        (axes[1], f1_slice, r"$f_1$ (worst-hour unmet demand)", "Worst-hour coverage slice", "plasma"),
    ]:
        contour = ax.contourf(gx, gy, surface, levels=24, cmap=cmap)
        fig.colorbar(contour, ax=ax, label=f"{label} (normalized)")
        ax.scatter(fixed_five[:, 0], fixed_five[:, 1], marker="^", s=65,
                   c="white", edgecolors="black", linewidths=0.8,
                   label="Five fixed units", zorder=4)
        for center in fixed_five:
            ax.add_patch(Circle(center, 0.08, fill=False, linestyle=":", linewidth=0.9,
                                edgecolor="white", alpha=0.9))
        for center in data["forbidden"]:
            ax.add_patch(Circle(center, 0.09, fill=False, linestyle="--", linewidth=1.1,
                                edgecolor="red"))
        ax.scatter(data["forbidden"][:, 0], data["forbidden"][:, 1], marker="x",
                   c="red", s=50, linewidths=1.3, label="Forbidden centers", zorder=5)
        ax.set(
            title=f"Figure 4 — {title}\nFive units fixed; sixth unit moves over [0, 1]²",
            xlabel="Movable unit x coordinate",
            ylabel="Movable unit y coordinate",
            xlim=(0, 1), ylim=(0, 1), aspect="equal",
        )
        ax.legend(loc="upper right", fontsize=7, framealpha=0.85)
    fig.suptitle("Two-dimensional objective landscape slice — normalized simulation units", fontsize=12)
    path = out / "figure4_objective_slice.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    saved["figure4"] = path

    return saved


if __name__ == "__main__":
    outputs = make_figures()
    for name, path in outputs.items():
        print(f"{name}: {path}")
