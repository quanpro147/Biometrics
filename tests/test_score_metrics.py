"""Kiểm thử độ đo dùng chung trên các ví dụ tính tay được."""

import numpy as np
import pytest

from src.experiments.score_metrics import summarize, threshold_at_far


def test_metrics_on_a_hand_computed_example():
    label = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    score = np.array([0.9, 0.8, 0.6, 0.3, 0.7, 0.2, 0.1, 0.0])

    actual = summarize(label, score, [0.25, 0.01])

    # Ngưỡng 0,6: FAR = 1/4, FRR = 1/4. FAR ≤ 1% buộc ngưỡng 0,8 nên TAR = 2/4.
    assert actual["eer"] == pytest.approx(0.25)
    assert actual["tar@0.25"] == pytest.approx(1.0)
    assert actual["tar@0.01"] == pytest.approx(0.5)


def test_tar_is_zero_when_an_impostor_has_the_highest_score():
    assert summarize(np.array([1, 0]), np.array([0.5, 0.9]), [0.01])["tar@0.01"] == 0


def test_metrics_match_scikit_learn():
    metrics = pytest.importorskip("sklearn.metrics")
    label = np.repeat([1, 0], 400)
    score = np.random.default_rng(3).normal(np.where(label, 0.7, 0.3), 0.15)
    far, tar, _ = metrics.roc_curve(label, score, drop_intermediate=False)

    actual = summarize(label, score, [0.01])

    assert actual["tar@0.01"] == pytest.approx(tar[far <= 0.01].max())


def test_metrics_need_both_classes():
    with pytest.raises(ValueError):
        summarize(np.array([1, 1]), np.array([0.5, 0.9]), [])


def test_threshold_is_the_lowest_that_meets_the_far_level():
    label = np.array([1, 1, 1, 0, 0, 0, 0])
    score = np.array([0.9, 0.6, 0.3, 0.7, 0.2, 0.1, 0.0])

    # Từ 0,3 trở lên chỉ còn impostor 0,7 lọt (FAR = 1/4); muốn FAR = 0 phải lên 0,9.
    assert threshold_at_far(label, score, 0.25) == pytest.approx(0.3)
    assert threshold_at_far(label, score, 0.01) == pytest.approx(0.9)
