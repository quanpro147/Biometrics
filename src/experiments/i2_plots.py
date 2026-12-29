"""Biểu đồ của cải tiến I2. Không chứa ảnh vân tay."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.experiments.plot_panels import INK, make_panels, save_figure


BAR_WIDTH = 0.38
STYLES = {"jipnet": ("JIPNet", "#257de0", ""), "jipnet_ridge": ("JIPNet + đối chiếu đường vân (I2)", "#f47230", "//")}


def plot_frr_by_distance(results: dict[str, dict], path: Path) -> None:
    """FRR của JIPNet và I2 theo khoảng cách giữa tâm hai mảnh, mỗi cơ sở dữ liệu một khung."""
    plt, figure, axes = make_panels(list(results))
    for axis, result in zip(axes, results.values()):
        bins = result["frr_by_center_distance"]["bins"]
        place = np.arange(len(bins))
        for side, (name, (text, color, hatch)) in zip((-0.5, 0.5), STYLES.items()):
            values = [100 * group[name] for group in bins]
            bars = axis.bar(place + side * (BAR_WIDTH + 0.03), values, BAR_WIDTH, color=color,
                            hatch=hatch, edgecolor="white", linewidth=0, label=text)
            axis.bar_label(bars, [f"{value:.1f}".replace(".", ",") for value in values],
                           fontsize=8, color=INK, padding=2)
        labels = [f"{group['from_px']}–{group['to_px']}" for group in bins[:-1]]
        axis.set_xticks(place, [*labels, f"trên {bins[-1]['from_px']}"])
        axis.grid(axis="x", visible=False)
        axis.set_xlabel("Khoảng cách giữa tâm hai mảnh (pixel)", fontsize=9, color=INK)
    axes[0].set_ylim(0, 1.08 * axes[0].get_ylim()[1])  # chừa chỗ cho số trên cột cao nhất
    axes[0].set_ylabel("FRR tại FAR 1% (%)", fontsize=9, color=INK)
    save_figure(plt, figure, axes, path)
