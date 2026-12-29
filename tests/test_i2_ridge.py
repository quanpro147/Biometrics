"""Kiểm thử phần đánh giá của I2 trên điểm giả."""

import csv
import json

import numpy as np
import pytest

from src.experiments import i2_ridge as i2
from src.experiments.ridge_scores import COLUMNS
from src.models import read_yaml


CONFIG = read_yaml(i2.CONFIG_PATH)


def write_scores(path, seed, full_search=False, n=80, with_finger=False):
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for i in range(2 * n):
            label = 1 - i % 2
            ridge = 10 + 15 * label + rng.normal(0, 5)
            writer.writerow([i, label, np.clip(0.3 + 0.4 * label + rng.normal(0, 0.15), 0, 1), ridge,
                             ridge / 2 + rng.normal(), ridge / 40, ridge if full_search else "", 3000, 0, 0,
                             (i * 1.1) % 150, i // 16 if with_finger else ""])


@pytest.fixture
def raw(tmp_path):
    for seed, db in enumerate(CONFIG["data"]["databases"] + CONFIG["data"]["external"]):
        write_scores(tmp_path / "raw" / f"{db}.csv", seed, with_finger=db in CONFIG["data"]["external"])
    for seed, db in enumerate(CONFIG["data"]["databases"] + CONFIG["data"]["external"]):
        write_scores(tmp_path / "raw" / "full_search" / f"{db}.csv", seed, full_search=True)
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps(CONFIG | {"bootstrap": {"n_resamples": 5, "seed": 0}}), encoding="utf-8")
    return ["--config", str(config), "--raw-dir", str(tmp_path / "raw"), "--out-dir", str(tmp_path / "out")]


def test_main_writes_metrics_and_figure(raw, tmp_path):
    assert i2.main([*raw, "--external"]) == 0

    results = json.loads((tmp_path / "out" / "metrics.json").read_text(encoding="utf-8"))
    assert results["cross_database"]["DB1A"]["trained_on"] == "DB3A"
    assert set(results["cross_database"]["DB1A"]["variants"]) == set(CONFIG["fusion"]["variants"])
    assert set(results["full_search"]["DB3A"]["variants"]) == set(CONFIG["full_search"]["variants"])
    assert list(results["external"]) == CONFIG["data"]["external"]
    assert "jipnet_full_search" in results["external_full_search"]["FVC2004_DB3A"]["variants"]
    assert results["external"]["FVC2002_DB2A"]["trained_on"] == "DB1A+DB3A"
    assert set(results["external"]["FVC2002_DB2A"]["diff_ci95_by_finger"]) == {"eer", "tar@0.01", "tar@0.001"}
    assert "diff_ci95_by_finger" not in results["cross_database"]["DB1A"]
    assert sum(b["n"] for b in results["cross_database"]["DB1A"]["frr_by_center_distance"]["bins"]) == 80
    assert (tmp_path / "out" / "figures" / "frr_by_distance.png").stat().st_size > 1000


def test_external_sets_are_not_read_unless_asked(raw, tmp_path):
    for db in CONFIG["data"]["external"]:
        (tmp_path / "raw" / f"{db}.csv").unlink()

    assert i2.main(raw) == 0
    assert i2.main([*raw, "--external"]) == 1


def test_error_by_distance_counts_each_group():
    label = np.array([1, 1, 1, 1, 0, 0])
    scores = {"jipnet": np.array([9.0, 1, 8, 0, 5, 4]), "jipnet_ridge": np.array([9.0, 9, 8, 0, 1, 2])}
    distance = np.array([10.0, 50, 10, 50, 10, 10])

    actual = i2.error_by_distance(label, scores, distance, [0, 40, 80, 200], 0.01)

    # Nhóm 80–200 không có cặp nào nên không xuất hiện.
    assert actual == [{"from_px": 0, "to_px": 40, "n": 2, "jipnet": 0.0, "jipnet_ridge": 0.0},
                      {"from_px": 40, "to_px": 80, "n": 2, "jipnet": 1.0, "jipnet_ridge": 0.5}]


def test_finger_bootstrap_is_wider_when_pairs_of_a_finger_agree():
    rng = np.random.default_rng(0)
    finger = np.repeat(np.arange(20), 40)
    label = np.tile([1, 0], 400)
    baseline = label + rng.normal(0, 1, 800)
    # Mức cải thiện giống nhau trong một ngón, khác nhau giữa các ngón.
    score = baseline + label * rng.normal(0.5, 1.5, 20)[finger]

    def width(groups):
        low, high = i2.finger_bootstrap(label, groups, baseline, score, [0.1], 200, 0)["eer"]
        return high - low

    assert width(finger) > 1.3 * width(np.arange(800) // 2)
    same = i2.finger_bootstrap(label, finger, baseline, baseline, [0.1], 20, 0)
    assert same == {"eer": [0, 0], "tar@0.1": [0, 0]}


def test_bad_score_files_are_rejected(tmp_path):
    path = tmp_path / "X.csv"
    path.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rỗng"):
        i2.read_ridge_csv(path)
    path.write_text(",".join(COLUMNS) + "\n0,1,0.5,nan,1,1,,1,0,0,5,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hữu hạn"):
        i2.read_ridge_csv(path)
