"""Biểu đồ của ablation I1: đường DET và FRR theo tỉ lệ quét lại. Không chứa ảnh vân tay."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.experiments.plot_panels import INK, MUTED, make_panels, save_figure
from src.experiments.score_metrics import error_curve


# Thứ tự màu cố định, phân biệt được với người mù màu; nét khác nhau để đọc được khi in đen trắng.
DET_STYLES = {
    "baseline": ("Gốc p(A, B)", "#257de0", "-"),
    "sym_mean": ("Trung bình hai chiều", "#f47230", "--"),
    "sym_min": ("Nhỏ nhất hai chiều", "#00b894", "-."),
    "sym_mean_pose": ("Trung bình, phạt tư thế", "#f2a600", ":"),
}
RESCAN_STYLES = {
    "pose_gap": ("Lệch tư thế hai chiều (I1)", "#257de0", "-"),
    "score_gap": ("Lệch điểm hai chiều", "#f47230", "--"),
    "margin": ("Điểm gần ngưỡng", "#00b894", "-."),
}


def plot_det(data: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]], path: Path) -> None:
    plt, figure, axes = make_panels(list(data))
    for axis, variants in zip(axes, data.values()):
        for name, (text, color, style) in DET_STYLES.items():
            _, far, frr = error_curve(*variants[name])
            shown = (far > 0) & (frr > 0)
            axis.plot(100 * far[shown], 100 * frr[shown], color=color, linestyle=style, linewidth=1.8,
                      label=text)
        axis.set(xscale="log", yscale="log", xlim=(0.02, 100), ylim=(0.02, 100))
        for set_ticks, set_labels in ((axis.set_xticks, axis.set_xticklabels),
                                      (axis.set_yticks, axis.set_yticklabels)):
            set_ticks([0.1, 1, 10, 100])
            set_labels(["0,1", "1", "10", "100"])
        axis.minorticks_off()
        axis.set_xlabel("FAR (%)", fontsize=9, color=INK)
    axes[0].set_ylabel("FRR (%)", fontsize=9, color=INK)
    save_figure(plt, figure, axes, path)


def plot_rescan(curves: dict[str, dict], path: Path) -> None:
    plt, figure, axes = make_panels(list(curves))
    for axis, curve in zip(axes, curves.values()):
        rate = 100 * np.array(curve["genuine_rescan_rate"])
        for name, (text, color, style) in RESCAN_STYLES.items():
            axis.plot(rate, 100 * np.array(curve["frr"][name]), color=color, linestyle=style,
                      linewidth=2, label=text)
        # Bỏ ngẫu nhiên thì FRR kỳ vọng không đổi.
        axis.axhline(100 * curve["frr"]["margin"][0], color=MUTED, linewidth=1.5, dashes=(6, 4),
                     label="Bỏ ngẫu nhiên")
        axis.set(xlim=(0, rate[-1]), ylim=(0, None), xticks=np.arange(0, rate[-1] + 1, 5))
        axis.set_xlabel("Cặp genuine phải quét lại (%)", fontsize=9, color=INK)
    axes[0].set_ylabel("FRR của các cặp còn lại (%)", fontsize=9, color=INK)
    save_figure(plt, figure, axes, path)
