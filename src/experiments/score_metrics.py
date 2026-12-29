"""Độ đo trên mảng điểm, dùng chung cho các thí nghiệm cải tiến và mở rộng (I1, I2, X1).

Quy tắc: chấp nhận khi score ≥ ngưỡng. Độ đo chung của báo cáo thuộc src/metrics.py.
"""

from __future__ import annotations

import numpy as np


def error_curve(label: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ngưỡng, FAR, FRR) với quy tắc chấp nhận khi score ≥ ngưỡng; ngưỡng cuối từ chối tất cả."""
    genuine, impostor = np.sort(score[label == 1]), np.sort(score[label == 0])
    if not len(genuine) or not len(impostor):
        raise ValueError("Cần cả cặp genuine và cặp impostor.")
    thresholds = np.append(np.unique(score), np.inf)
    # Đếm rồi mới chia: 1 - 396/400 lớn hơn 0,01 một chút vì sai số dấu phẩy động.
    far = (len(impostor) - np.searchsorted(impostor, thresholds, "left")) / len(impostor)
    frr = np.searchsorted(genuine, thresholds, "left") / len(genuine)
    return thresholds, far, frr


def summarize(label: np.ndarray, score: np.ndarray, far_levels: list[float]) -> dict[str, float]:
    _, far, frr = error_curve(label, score)
    closest = np.argmin(np.abs(far - frr))
    result = {"eer": float((far[closest] + frr[closest]) / 2)}
    # FRR tăng theo ngưỡng nên ngưỡng đầu tiên đạt FAR cho TAR lớn nhất.
    return result | {f"tar@{level:g}": float(1 - frr[np.argmax(far <= level)]) for level in far_levels}


def threshold_at_far(label: np.ndarray, score: np.ndarray, level: float) -> float:
    thresholds, far, _ = error_curve(label, score)
    return float(thresholds[np.argmax(far <= level)])
