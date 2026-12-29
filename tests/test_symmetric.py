"""Kiểm thử cải tiến I1 bằng số liệu giả, không cần ảnh vân tay hay trọng số."""

import numpy as np
import pytest
import torch

from demo.demo import pose_from_info
from src.improvements import symmetric
from src.models import REPO_ROOT, ModelBundle, read_yaml


I1_CONFIG = REPO_ROOT / "configs" / "experiments" / "I1_symmetric_score.yaml"


def inverse_poses(n: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """n cặp tư thế thật H(A→B), H(B→A), dựng từ (hàng, cột, góc) ngẫu nhiên."""
    rng = np.random.default_rng(7)
    infos = np.column_stack([rng.uniform(100, 300, (2 * n, 2)), rng.integers(-180, 180, 2 * n)])
    first, second = infos[:n], infos[n:]
    return (np.array([pose_from_info(a, b) for a, b in zip(first, second)]),
            np.array([pose_from_info(b, a) for a, b in zip(first, second)]))


def two_way(p_ab, p_ba, d_rotation=None, d_translation=None) -> symmetric.TwoWayScores:
    """Điểm hai chiều với độ lệch tư thế cho trước: B→A lệch khỏi phép đồng nhất."""
    n = len(p_ab)
    angle = np.deg2rad(np.zeros(n) if d_rotation is None else np.asarray(d_rotation, float))
    shift = np.zeros(n) if d_translation is None else np.asarray(d_translation, float)
    identity = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    pose_ba = np.column_stack([np.cos(angle), np.sin(angle), shift, np.zeros(n)])
    return symmetric.TwoWayScores(p_ab, p_ba, identity, pose_ba)


# ---------------------------------------------------------------- độ bất định tư thế
def test_pose_gap_is_zero_for_true_inverse_poses():
    pose_ab, pose_ba = inverse_poses()

    d_rotation, d_translation = symmetric.pose_gap(pose_ab, pose_ba)

    assert d_rotation == pytest.approx(np.zeros(50), abs=1e-6)
    assert d_translation == pytest.approx(np.zeros(50), abs=1e-6)


def test_pose_gap_measures_known_rotation_and_shift():
    pose_ab, pose_ba = inverse_poses(1)
    angle = np.arctan2(pose_ba[0, 1], pose_ba[0, 0]) + np.deg2rad(10)
    rotated = [[np.cos(angle), np.sin(angle), *pose_ba[0, 2:]]]
    shifted = pose_ba + [0, 0, 3, 4]

    assert symmetric.pose_gap(pose_ab, rotated)[0] == pytest.approx([10])
    assert symmetric.pose_gap(pose_ab, shifted)[1] == pytest.approx([5])


def test_pose_gap_does_not_depend_on_image_order():
    # Tư thế ngẫu nhiên, hai chiều không nghịch đảo nhau: d_t một chiều sẽ khác nhau.
    rng = np.random.default_rng(7)
    pose_ab, pose_ba = rng.normal(size=(2, 30, 4)) * [1, 1, 50, 50]

    forward = symmetric.pose_gap(pose_ab, pose_ba)
    backward = symmetric.pose_gap(pose_ba, pose_ab)

    assert forward[0] == pytest.approx(backward[0])
    assert forward[1] == pytest.approx(backward[1])


def test_translation_gap_averages_both_directions():
    # Ghép theo hai chiều cho độ dịch còn lại (20, 0) và (10, 10).
    _, d_translation = symmetric.pose_gap([[0, 1, 10, 0]], [[1, 0, 0, 10]])

    assert d_translation == pytest.approx([(20 + np.hypot(10, 10)) / 2])


def test_pose_gap_wraps_angles_and_ignores_vector_length():
    # 179° + 179° = 358°, tức lệch 2° chứ không phải 358°; (cos, sin) của mạng chưa chuẩn hóa.
    angle = np.deg2rad(179)
    pose = [[0.5 * np.cos(angle), 0.5 * np.sin(angle), 0.0, 0.0]]

    d_rotation, _ = symmetric.pose_gap(pose, pose)

    assert d_rotation == pytest.approx([2])


# ---------------------------------------------------------------- các biến thể điểm
def test_mean_and_min_do_not_depend_on_image_order():
    forward = two_way([0.9, 0.2], [0.5, 0.4])
    backward = two_way([0.5, 0.4], [0.9, 0.2])

    assert symmetric.sym_mean(forward) == pytest.approx([0.7, 0.3])
    assert symmetric.sym_min(forward) == pytest.approx([0.5, 0.2])
    assert symmetric.sym_mean(forward) == pytest.approx(symmetric.sym_mean(backward))
    assert symmetric.sym_min(forward) == pytest.approx(symmetric.sym_min(backward))


def test_pose_penalty_keeps_consistent_pairs_and_lowers_the_rest():
    scores = two_way([0.8] * 3, [0.8] * 3, d_rotation=[0, 10, 0], d_translation=[0, 0, 20])

    actual = symmetric.sym_mean_pose(scores, tau_rotation_deg=10, tau_translation_px=10)

    assert actual == pytest.approx([0.8, 0.8 * np.exp(-1), 0.8 * np.exp(-2)])


def test_rescan_when_either_limit_is_exceeded():
    scores = two_way([0.8] * 4, [0.8] * 4, d_rotation=[5, 15, 5, 15], d_translation=[5, 5, 15, 15])

    actual = symmetric.needs_rescan(scores, max_rotation_deg=10, max_translation_px=10)

    assert actual.tolist() == [False, True, True, True]


def test_rescan_limit_itself_is_still_accepted():
    scores = two_way([0.8], [0.8], d_translation=[10])

    assert not symmetric.needs_rescan(scores, 10, 10).any()


# ---------------------------------------------------------------- kiểm tra đầu vào
@pytest.mark.parametrize("p_ab, p_ba", [
    ([0.5, 0.5], [0.5]),
    ([1.2], [0.5]),
    ([0.5], [float("nan")]),
])
def test_invalid_probabilities_are_rejected(p_ab, p_ba):
    with pytest.raises(ValueError):
        two_way(p_ab, p_ba)


def test_invalid_poses_are_rejected():
    good = np.array([[1.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        symmetric.TwoWayScores([0.5], [0.5], good, good[:, :3])
    with pytest.raises(ValueError):
        symmetric.TwoWayScores([0.5], [0.5], good, np.full((1, 4), np.inf))


@pytest.mark.parametrize("tau", [0, -1, float("nan")])
def test_invalid_parameters_are_rejected(tau):
    scores = two_way([0.8], [0.8])
    with pytest.raises(ValueError):
        symmetric.sym_mean_pose(scores, tau, 10)
    with pytest.raises(ValueError):
        symmetric.sym_mean_pose(scores, 10, tau)


# ---------------------------------------------------------------- ghép với cấu hình và mô hình
def test_every_variant_of_the_config_is_available():
    config = read_yaml(I1_CONFIG)
    names = {variant["name"] for variant in config["variants"]}

    scores = two_way([0.9, 0.2], [0.5, 0.4], d_rotation=[0, config["pose_consistency"]["tau_rotation_deg"]])

    actual = symmetric.score_variants(scores, **config["pose_consistency"])

    # sym_mean_rescan dùng điểm sym_mean, phần quét lại do needs_rescan quyết định.
    assert set(actual) == names - {"sym_mean_rescan"}
    assert actual["baseline"] == pytest.approx([0.9, 0.2])
    assert actual["sym_mean"] == pytest.approx([0.7, 0.3])
    assert actual["sym_min"] == pytest.approx([0.5, 0.2])
    assert actual["sym_mean_pose"] == pytest.approx([0.7, 0.3 * np.exp(-1)])


def test_predict_two_way_runs_both_orders():
    calls = []

    def matcher(inputs):
        assert not torch.is_grad_enabled()
        calls.append([float(image.mean()) for image in inputs])
        forward = len(calls) == 1
        return (torch.tensor(0.8 if forward else 0.6),
                torch.tensor([0.0, 2.0 if forward else -2.0, 5.0, 0.0]))

    black = np.zeros((160, 160), np.uint8)
    bundle = ModelBundle("JIPNet", matcher, 160, "cpu")

    actual = symmetric.predict_two_way(bundle, black, 255 - black)

    # Ảnh đen thành 1 sau (255 - I) / 255; lần chạy thứ hai phải đảo thứ tự.
    assert calls == [[1.0, 0.0], [0.0, 1.0]]
    assert actual.p_ab == pytest.approx([0.8])
    assert actual.p_ba == pytest.approx([0.6])
    assert actual.pose_ab == pytest.approx(np.array([[0.0, 2.0, 5.0, 0.0]]))
    assert actual.pose_ba == pytest.approx(np.array([[0.0, -2.0, 5.0, 0.0]]))


def test_predict_two_way_rejects_models_without_pose():
    blank = np.zeros((160, 160), np.uint8)
    with pytest.raises(ValueError, match="JIPNet"):
        symmetric.predict_two_way(ModelBundle("PFVNet", None, 160, "cpu"), blank, blank)


def test_predict_two_way_accepts_a_batch():
    def matcher(inputs):
        first, second = [image.mean(dim=(1, 2, 3)) for image in inputs]
        zero = torch.zeros_like(first)
        return first, torch.stack([zero + 1, zero, first - second, zero], dim=1)

    first = np.stack([np.full((160, 160), value, np.uint8) for value in (0, 255, 51)])
    second = np.stack([np.full((160, 160), value, np.uint8) for value in (255, 0, 102)])
    bundle = ModelBundle("JIPNet", matcher, 160, "cpu")

    actual = symmetric.predict_two_way(bundle, first, second)

    assert actual.p_ab == pytest.approx([1, 0, 0.8])
    assert actual.p_ba == pytest.approx([0, 1, 0.6])
    assert actual.pose_ab[:, 2] == pytest.approx([1, -1, 0.2], abs=1e-6)
    assert actual.pose_ba[:, 2] == pytest.approx([-1, 1, -0.2], abs=1e-6)


def test_predict_two_way_rejects_mismatched_images():
    bundle = ModelBundle("JIPNet", None, 160, "cpu")
    with pytest.raises(ValueError, match="cùng kích thước"):
        symmetric.predict_two_way(bundle, np.zeros((2, 160, 160)), np.zeros((3, 160, 160)))
