"""Kiểm thử phần tính tư thế của demo/demo.py bằng số liệu giả, không cần ảnh hay trọng số."""

import numpy as np
import pytest

from demo import demo


def random_info(rng: np.random.Generator) -> tuple[float, float, float]:
    """(hàng, cột, góc) của một mảnh, cùng định dạng với info/ của tác giả."""
    row, col = rng.uniform(100, 300, size=2)
    return float(row), float(col), float(rng.integers(-180, 180))


def test_pose_inconsistency_is_zero_for_true_inverse_poses():
    rng = np.random.default_rng(7)
    for _ in range(50):
        info1, info2 = random_info(rng), random_info(rng)
        pose_ab = demo.pose_from_info(info1, info2)
        pose_ba = demo.pose_from_info(info2, info1)

        actual = demo.pose_inconsistency(pose_ab, pose_ba)

        assert actual["rotation_deg"] == pytest.approx(0, abs=1e-6)
        assert actual["translation_px"] == pytest.approx(0, abs=1e-6)


def test_pose_inconsistency_measures_known_deviation():
    info1, info2 = (150.0, 200.0, 30.0), (180.0, 160.0, -45.0)
    pose_ab = demo.pose_from_info(info1, info2)
    pose_ba = demo.pose_from_info(info2, info1)
    angle = np.arctan2(pose_ba[1], pose_ba[0]) + np.deg2rad(10)
    rotated = np.array([np.cos(angle), np.sin(angle), pose_ba[2], pose_ba[3]])
    shifted = pose_ba + np.array([0, 0, 3, 4])

    assert demo.pose_inconsistency(pose_ab, rotated)["rotation_deg"] == pytest.approx(10)
    assert demo.pose_inconsistency(pose_ab, shifted)["translation_px"] == pytest.approx(5)
