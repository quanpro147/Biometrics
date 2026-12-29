"""Kiểm thử ablation I1 trên dữ liệu giả."""

import csv
import json

import numpy as np
import pytest

from src.experiments import i1_ablation as ablation
from src.experiments import two_way_scores as export
from src.improvements.symmetric import TwoWayScores
from src.models import read_yaml


IDENTITY = [1.0, 0.0, 0.0, 0.0]
CONFIG = read_yaml(ablation.CONFIG_PATH)
RESCAN = {"d_rotation_deg": [10, 30], "d_translation_px": [10, 30]}
TUNING = {"tau_rotation_deg": [10, 80], "tau_translation_px": [10, 80], "far_level": 0.01,
          "max_genuine_rescan_rate": 0.05}


def dataset(label, p_ab, p_ba=None, shift=None) -> ablation.Dataset:
    """Cặp có hai tư thế đồng nhất, trừ độ dịch cho trước ở chiều B→A."""
    n = len(label)
    pose_ba = np.tile(IDENTITY, (n, 1))
    pose_ba[:, 2] = 0 if shift is None else shift
    scores = TwoWayScores(p_ab, p_ab if p_ba is None else p_ba, np.tile(IDENTITY, (n, 1)), pose_ba)
    return ablation.Dataset(np.asarray(label), scores)


def random_dataset(seed: int, n: int = 400) -> ablation.Dataset:
    """Genuine điểm cao và tư thế khớp, impostor điểm thấp và tư thế lệch."""
    rng = np.random.default_rng(seed)
    label = np.repeat([1, 0], n)
    p_ab, p_ba = np.clip(rng.normal(np.where(label, 0.7, 0.3), 0.15, (2, 2 * n)), 0, 1)
    return dataset(label, p_ab, p_ba, rng.exponential(np.where(label, 5, 40)))


# ---------------------------------------------------------------- chọn tham số và đánh giá
def test_rescan_limit_respects_the_allowed_genuine_rate():
    # 10% genuine lệch 20 px: giới hạn 10 px vượt mức 5% nên phải chọn 30 px.
    label = np.repeat([1, 0], 10)
    shift = np.where(np.arange(20) == 0, 20.0, 0.0)
    data = dataset(label, np.where(label, 0.9, 0.1), shift=shift)

    actual = ablation.choose_parameters(data, TUNING, RESCAN)

    assert actual.rescan_translation_px == 30
    assert actual.rescan_rate_within_limit


def test_unmet_rescan_rate_is_flagged():
    label = np.repeat([1, 0], 10)
    data = dataset(label, np.where(label, 0.9, 0.1), shift=np.full(20, 50.0))

    assert not ablation.choose_parameters(data, TUNING, RESCAN).rescan_rate_within_limit


def test_threshold_comes_from_the_tuning_database():
    label = np.repeat([1, 0], 4)
    tune = dataset(label, [0.9, 0.9, 0.8, 0.8, 0.5, 0.1, 0.1, 0.1])
    test = dataset(label, [0.9, 0.7, 0.9, 0.9, 0.85, 0.1, 0.1, 0.1])
    params = ablation.Parameters(10, 10, 30, 30, True)

    actual = ablation.evaluate(test, tune, params, [0.01])["baseline"]["cross_database_threshold"]

    assert actual["0.01"] == pytest.approx({"threshold": 0.8, "far": 0.25, "frr": 0.25})


def test_rescanned_pairs_are_excluded_or_counted_as_not_accepted():
    label = np.array([1, 1, 0, 0])
    data = dataset(label, [0.9, 0.8, 0.95, 0.1], shift=[0, 50, 50, 0])
    params = ablation.Parameters(10, 10, 30, 30, True)

    actual = ablation.evaluate(data, data, params, [0.01])

    assert actual["sym_mean_rescan"]["eer"] == 0
    assert actual["sym_mean_rescan"]["rescan_rate_genuine"] == 0.5
    assert actual["sym_mean_rescan"]["rescan_rate_impostor"] == 0.5
    assert actual["sym_mean_rescan_as_reject"]["tar@0.01"] == 0.5
    # Điểm gốc trên cùng các cặp còn lại là mốc so sánh của biến thể quét lại.
    assert actual["baseline_same_pairs"]["n_kept_genuine"] == 1
    assert actual["baseline_same_pairs"]["n_kept_impostor"] == 1


def test_bootstrap_difference_of_the_baseline_is_zero():
    actual = ablation.bootstrap(random_dataset(1), ablation.Parameters(10, 10, 30, 30, True), [0.01], 20, 7)

    assert actual["baseline"]["eer"]["diff_vs_baseline_ci95"] == [0, 0]
    low, high = actual["sym_mean"]["eer"]["ci95"]
    assert low < high


def test_order_effect_counts_flipped_decisions():
    actual = ablation.order_effect(dataset([1, 1, 0], [0.9, 0.6, 0.2], [0.8, 0.4, 0.1]), 0.5)

    assert (actual["flipped_genuine"], actual["flipped_impostor"]) == (1, 0)
    assert actual["gap_quantiles"]["1"] == pytest.approx(0.2)


def test_rescan_curve_drops_the_least_reliable_pairs_first():
    # Cặp genuine duy nhất bị từ chối cũng là cặp có tư thế lệch nhất.
    label = np.repeat([1, 0], 10)
    p_ab = np.where(label, 0.9, 0.1)
    p_ab[0] = 0.2
    data = dataset(label, p_ab, shift=np.where(np.arange(20) == 0, 50, 0))
    params = ablation.Parameters(10, 10, 30, 30, True)

    actual = ablation.rescan_curves(data, dataset(label, np.where(label, 0.9, 0.1)), params, 0.01,
                                    max_rate=0.1, n_points=2)

    assert actual["frr"]["pose_gap"] == pytest.approx([0.1, 0])
    assert actual["impostor_rescan_rate"]["pose_gap"] == [0, 0]
    assert actual["far"]["pose_gap"] == [0, 0]


def test_margin_is_measured_on_the_logit_scale():
    # Ngưỡng 0,99: cặp bị từ chối 0,98 gần ngưỡng hơn cặp được chấp nhận 0,9999.
    label = np.array([1, 1, 1, 0])
    data = dataset(label, [0.98, 0.9999, 0.9999, 0.0])
    tune = dataset(label, [0.99, 0.999, 0.999, 0.0])
    params = ablation.Parameters(10, 10, 30, 30, True)

    actual = ablation.rescan_curves(data, tune, params, 0.01, max_rate=0.4, n_points=2)

    assert actual["frr"]["margin"] == pytest.approx([1 / 3, 0])


# ---------------------------------------------------------------- toàn bộ quy trình
def test_ablation_writes_metrics_and_figures(tmp_path):
    path = tmp_path / "two_way.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(export.COLUMNS)
        for seed, db in enumerate(CONFIG["data"]["databases"]):
            data = random_dataset(seed)
            columns = (data.scores.p_ab, data.scores.p_ba, data.scores.pose_ab, data.scores.pose_ba)
            for i, (label, p_ab, p_ba, pose_ab, pose_ba) in enumerate(zip(data.label, *columns)):
                writer.writerow((db, i, label, p_ab, p_ba, *pose_ab, *pose_ba))
    config = CONFIG | {"bootstrap": {"n_resamples": 5, "seed": 7}}

    results = ablation.run(path, tmp_path / "out", config)

    assert results["DB1A"]["tuned_on"] == "DB3A" and results["DB3A"]["tuned_on"] == "DB1A"
    assert {"baseline", "sym_mean", "sym_min", "sym_mean_pose", "sym_mean_rescan"} <= set(
        results["DB1A"]["variants"])
    assert json.loads((tmp_path / "out" / "metrics.json").read_text("utf-8")) == results
    assert {p.name for p in (tmp_path / "out" / "figures").iterdir()} == {
        "det.png", "frr_vs_rescan_rate.png"}
