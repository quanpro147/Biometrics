"""Kiểm thử kết hợp điểm X1 trên dữ liệu giả."""

import csv
import json

import numpy as np
import pytest

from src.experiments import x1_fusion as fusion
from src.models import read_yaml


CONFIG = read_yaml(fusion.CONFIG_PATH)
MATCHERS = CONFIG["matchers"]


def random_set(seed: int, n: int = 300) -> fusion.ScoreSet:
    """Hai điểm độc lập cùng mang tín hiệu, một điểm chỉ là nhiễu."""
    rng = np.random.default_rng(seed)
    label = np.repeat([1, 0], n)
    return fusion.ScoreSet(label, {
        "a": label * 2 + rng.normal(size=2 * n), "b": label * 20 + 10 * rng.normal(size=2 * n),
        "noise": rng.normal(size=2 * n)})


def write_scores(folder, prefix, suffix, rows):
    with (folder / f"{prefix}_{suffix}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["pair_id", "label", "score"])
        writer.writerows(rows)


def test_logit_handles_scores_of_exactly_zero_and_one():
    actual = fusion.transform(np.array([0.0, 0.5, 1.0]), "logit")

    assert np.isfinite(actual).all()
    assert actual[1] == pytest.approx(0)
    assert actual[0] == pytest.approx(-actual[2])


def test_transform_rejects_non_probabilities_and_unknown_kinds():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fusion.transform(np.array([-3.0, 0.5]), "logit")
    with pytest.raises(ValueError, match="không hỗ trợ"):
        fusion.transform(np.array([0.5]), "sqrt")


def test_load_aligns_methods_by_pair_id(tmp_path):
    write_scores(tmp_path, "jip", "x", [("1", 1, 0.9), ("2", 0, 0.1)])
    write_scores(tmp_path, "akaze", "x", [("2", 0, ""), ("1", 1, -5)])

    data = fusion.load(tmp_path, "x", {name: MATCHERS[name] for name in ("jipnet", "akaze")})

    assert data.label.tolist() == [1, 0]
    assert data.scores["akaze"][0] == -5 and np.isnan(data.scores["akaze"][1])


@pytest.mark.parametrize("rows", [[("1", 1, -5)], [("1", 1, -5), ("2", 1, -9)]])
def test_load_rejects_missing_pairs_and_conflicting_labels(tmp_path, rows):
    write_scores(tmp_path, "jip", "x", [("1", 1, 0.9), ("2", 0, 0.1)])
    write_scores(tmp_path, "akaze", "x", rows)

    with pytest.raises(ValueError, match="không khớp"):
        fusion.load(tmp_path, "x", {name: MATCHERS[name] for name in ("jipnet", "akaze")})


@pytest.mark.parametrize("rows, message", [([], "rỗng"), ([("1", 1, 0.5)] * 2, "trùng"),
                                           ([("1", 2, 0.5)], "nhãn")])
def test_read_scores_rejects_bad_files(tmp_path, rows, message):
    write_scores(tmp_path, "jip", "x", rows)
    with pytest.raises(ValueError, match=message):
        fusion.read_scores(tmp_path / "jip_x.csv")


def test_missing_score_counts_as_the_lowest_training_score():
    train = fusion.ScoreSet(np.array([1, 0, 0]), {"a": np.array([3.0, -7.0, np.nan])})
    combine = fusion.fit(train, ["a"], "mean", 1.0)

    missing, lowest = combine({"a": np.array([np.nan, -7.0])})

    assert missing == lowest


def test_test_scores_do_not_change_the_fitted_rule():
    train, test = random_set(0), random_set(1)
    combine = fusion.fit(train, ["a", "b"], "logistic", 1.0)

    # Điểm của một cặp không phụ thuộc các cặp kiểm thử khác.
    whole = combine(test.scores)
    alone = combine({name: values[:1] for name, values in test.scores.items()})

    assert alone[0] == pytest.approx(whole[0])


def test_logistic_weights_ignore_noise_and_fusion_beats_single_scores():
    train, test = random_set(0, 3000), random_set(1, 3000)
    combine = fusion.fit(train, ["a", "b", "noise"], "logistic", 1.0)

    assert abs(combine.weights[2]) < 0.15 * min(combine.weights[:2])
    fused = fusion.summarize(test.label, combine(test.scores), [0.01])
    for name in ("a", "b"):
        single = fusion.summarize(test.label, test.scores[name], [0.01])
        assert fused["eer"] < single["eer"] and fused["tar@0.01"] > single["tar@0.01"]


def test_single_input_keeps_the_ranking_of_the_raw_score():
    train, test = random_set(0), random_set(1)

    score = fusion.fit(train, ["b"], "mean", 1.0)(test.scores)

    assert fusion.summarize(test.label, score, [0.01]) == fusion.summarize(
        test.label, test.scores["b"], [0.01])


def test_unknown_rule_is_rejected():
    with pytest.raises(ValueError, match="Quy tắc"):
        fusion.fit(random_set(0), ["a"], "max", 1.0)


def test_bootstrap_difference_is_zero_for_the_baseline_and_an_equal_score():
    data = random_set(0)
    scores = {"base": data.scores["a"], "same": data.scores["a"] * 3 + 1, "noise": data.scores["noise"]}

    actual = fusion.bootstrap_difference(data.label, scores, "base", [0.01], 30, 0)

    assert actual["same"]["eer"]["diff_vs_baseline_ci95"] == [0, 0]
    assert actual["noise"]["eer"]["diff_vs_baseline_ci95"][0] > 0


def test_load_rejects_missing_scores_unless_the_method_allows_them(tmp_path):
    write_scores(tmp_path, "jip", "x", [("1", 1, 0.9), ("2", 0, "")])
    with pytest.raises(ValueError, match="1 cặp thiếu điểm"):
        fusion.load(tmp_path, "x", {"jipnet": MATCHERS["jipnet"]})


def test_evaluate_learns_weights_and_thresholds_from_the_training_set_only():
    config = {"far_levels": [0.1], "bootstrap": {"n_resamples": 2, "seed": 0}, "fusion": {
        "logistic_c": 1.0, "baseline": "a", "variants": {
            "a": {"inputs": ["a"], "rule": "mean"},
            "both": {"inputs": ["a", "noise"], "rule": "logistic"}}}}
    train, other = random_set(0, 1000), random_set(1, 1000)
    # Tập kiểm thử: điểm a dời hẳn lên cao và hai điểm đổi vai trò cho nhau.
    test = fusion.ScoreSet(other.label, {"a": other.scores["noise"] + 100, "noise": other.scores["a"]})

    actual = fusion.evaluate(train, test, config)["variants"]

    assert actual["both"]["weights"]["a"] > 5 * abs(actual["both"]["weights"]["noise"])
    # Ngưỡng của tập học thấp hơn mọi điểm kiểm thử nên mọi cặp đều được chấp nhận.
    assert actual["a"]["train_threshold"]["0.1"] == {"far": 1.0, "frr": 0.0}


def test_error_overlap_counts_recovered_and_lost_genuine_pairs():
    label = np.array([1, 1, 1, 1, 0, 0])
    scores = {"base": np.array([9, 8, 1, 0, 5, 4]), "other": np.array([9, 0, 8, 7, 5, 4])}

    actual = fusion.error_overlap(label, scores, "base", 0.01)

    assert actual == {"other": {"baseline_rejected": 2, "recovered": 2, "lost": 1}}


def write_full_run(folder, seed=0):
    rng = np.random.default_rng(seed)
    label = np.repeat([1, 0], 60)
    for suffix in ("db1a", "db3a", "2002db2", "2000db2", "2004db3"):
        for prefix in ("jip", "pfv", "akaze"):
            if prefix == "pfv" and suffix.startswith("20"):
                continue
            score = np.clip(rng.normal(0.3 + 0.4 * label, 0.15), 0, 1)
            values = score * 25 - 28 if prefix == "akaze" else score
            write_scores(folder, prefix, suffix, list(zip(range(120), label, values)))


def test_main_trains_across_databases_and_writes_metrics(tmp_path):
    scores, output = tmp_path / "scores", tmp_path / "out"
    scores.mkdir()
    write_full_run(scores)
    config = CONFIG | {"data": CONFIG["data"] | {"scores_dir": str(scores)},
                       "bootstrap": {"n_resamples": 5, "seed": 0}}
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps(config), encoding="utf-8")

    assert fusion.main(["--config", str(path), "--out-dir", str(output)]) == 0

    results = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    cross = results["cross_database"]
    assert cross["DB1A"]["trained_on"] == "DB3A" and cross["DB3A"]["trained_on"] == "DB1A"
    assert set(cross["DB1A"]["variants"]) == set(CONFIG["fusion"]["variants"])
    assert cross["DB1A"]["added_value"]["over"] == "jipnet_pfvnet"
    # Bộ ngoài không có điểm PFVNet.
    assert "added_value" not in results["external"]["FVC2002_DB2A"]
    assert set(results["external"]["FVC2002_DB2A"]["variants"]) == {"jipnet", "akaze", "jipnet_akaze"}


def test_main_reports_missing_files(tmp_path, capsys):
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps(CONFIG | {"data": CONFIG["data"] | {"scores_dir": str(tmp_path)}}),
                    encoding="utf-8")

    assert fusion.main(["--config", str(path), "--out-dir", str(tmp_path / "out")]) == 1
    assert "X1" in capsys.readouterr().err
