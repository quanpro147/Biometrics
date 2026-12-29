"""Khung biểu đồ dùng chung: mỗi cơ sở dữ liệu một ô, chú giải ở dưới."""

from __future__ import annotations

from pathlib import Path


INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def make_panels(databases: list[str]):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(databases), figsize=(4.2 * len(databases), 3.7),
                                sharey=True, squeeze=False)
    for axis, db in zip(axes[0], databases):
        axis.set_title(f"FVC2002 {db[:-1]}_{db[-1]}", fontsize=10, color=INK)
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(GRID)
    return plt, figure, axes[0]


def save_figure(plt, figure, axes, path: Path) -> None:
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=2, frameon=False, fontsize=8.5,
                  handlelength=3)
    figure.tight_layout(rect=(0, 0.13, 1, 1))
    figure.savefig(path, dpi=220, facecolor="white")
    plt.close(figure)
