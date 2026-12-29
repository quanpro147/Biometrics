"""Đánh giá cải tiến I2: điểm JIPNet cộng điểm đối chiếu đường vân theo tư thế.

Cách dùng (từ gốc repo, sau src.experiments.ridge_scores):
    python -m src.experiments.i2_ridge              # học chéo giữa DB1A và DB3A
    python -m src.experiments.i2_ridge --external   # thêm ba bộ ngoài, học trên cả DB1A và DB3A

Chuẩn hóa, trọng số và ngưỡng chỉ lấy từ tập học (xem x1_fusion). Ghi metrics.json và biểu đồ vào
output_dir của configs/experiments/I2_pose_guided_ridge.yaml.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.experiments.ridge_scores import CONFIG_PATH
from src.experiments.score_metrics import summarize, threshold_at_far
from src.experiments.x1_fusion import ScoreSet, evaluate, fit, pool, transform
from src.models import REPO_ROOT, read_yaml


MAIN_VARIANT = "jipnet_ridge"


@dataclass(frozen=True)
class RidgeSet:
    scores: ScoreSet
    distance: np.ndarray        # khoảng cách thật giữa tâm hai mảnh, pixel
    finger: np.ndarray | None   # ngón của ảnh thứ nhất; bộ của tác giả không cho biết


def read_ridge_csv(path: Path) -> RidgeSet:
    """Đọc điểm do ridge_scores xuất. Cột full_search có thể để trống."""
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or len({row["pair_id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: tệp rỗng hoặc pair_id bị trùng.")

    def column(name: str) -> np.ndarray:
        return np.array([float(row[name]) for row in rows])

    names = ["ridge", "no_refine", "no_area"] + (["full_search"] if rows[0]["full_search"] else [])
    scores = {name: column(name) for name in names}
    if not all(np.isfinite(score).all() for score in scores.values()):
        raise ValueError(f"{path}: có điểm không hữu hạn.")
    finger = np.array([row.get("finger") or "" for row in rows])
    return RidgeSet(ScoreSet(column("label").astype(int),
                             {"jipnet": transform(column("p_ab"), "logit"), **scores}),
                    column("center_distance_px"), finger if (finger != "").all() else None)


def finger_bootstrap(label: np.ndarray, finger: np.ndarray, baseline: np.ndarray, score: np.ndarray,
                     far_levels: list[float], n_resamples: int, seed: int) -> dict:
    """Khoảng tin cậy 95% của chênh lệch (score trừ baseline) khi lấy mẫu lại cả ngón.

    Các cặp của một ngón dùng chung ảnh nên phụ thuộc nhau; lấy mẫu theo ngón giữ sự phụ thuộc đó.
    """
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(finger == name) for name in np.unique(finger)]
    differences = []
    for _ in range(n_resamples):
        index = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        old, new = (summarize(label[index], values[index], far_levels) for values in (baseline, score))
        differences.append([new[key] - old[key] for key in new])
    low, high = np.quantile(differences, [0.025, 0.975], axis=0)
    return {key: [float(a), float(b)] for key, a, b in zip(new, low, high)}


def fused_scores(train: ScoreSet, test: ScoreSet, config: dict) -> dict[str, np.ndarray]:
    """Điểm của JIPNet và của biến thể chính trên tập kiểm thử, học trên train."""
    fusion = config["fusion"]
    return {name: fit(train, spec["inputs"], spec["rule"], fusion["logistic_c"])(test.scores)
            for name, spec in fusion["variants"].items() if name in (fusion["baseline"], MAIN_VARIANT)}


def error_by_distance(label: np.ndarray, scores: dict[str, np.ndarray], distance: np.ndarray,
                      edges: list[float], level: float) -> list[dict]:
    """FRR theo khoảng cách tâm; mỗi phương pháp dùng ngưỡng của nó tại mức FAR trên tập kiểm thử."""
    genuine = label == 1
    rejected = {name: score < threshold_at_far(label, score, level) for name, score in scores.items()}
    groups = [(low, high, genuine & (distance >= low) & (distance < high))
              for low, high in zip(edges, edges[1:])]
    return [{"from_px": low, "to_px": high, "n": int(group.sum()),
             **{name: float(values[group].mean()) for name, values in rejected.items()}}
            for low, high, group in groups if group.any()]


def assess(train: ScoreSet, test: RidgeSet, config: dict) -> dict:
    level, label = max(config["far_levels"]), test.scores.label
    scores = fused_scores(train, test.scores, config)
    result = evaluate(train, test.scores, config) | {"frr_by_center_distance": {
        "far_level": level,
        "bins": error_by_distance(label, scores, test.distance, config["center_distance_bins_px"], level)}}
    if test.finger is not None:
        boot = config["bootstrap"]
        result["diff_ci95_by_finger"] = finger_bootstrap(
            label, test.finger, scores[config["fusion"]["baseline"]], scores[MAIN_VARIANT],
            config["far_levels"], boot["n_resamples"], boot["seed"])
    return result


def run(config: dict, raw_dir: Path, output: Path, external: bool) -> dict:
    databases = config["data"]["databases"]
    if len(databases) != 2:
        raise ValueError("I2 học chéo nên cần đúng hai cơ sở dữ liệu.")
    sets = {db: read_ridge_csv(raw_dir / f"{db}.csv") for db in databases}
    searched = {db: read_ridge_csv(raw_dir / "full_search" / f"{db}.csv").scores for db in databases}
    search_config = config | {"fusion": config["fusion"] | {
        key: config["full_search"][key] for key in ("variants", "added_value")}}
    results: dict = {"cross_database": {}, "full_search": {}}
    for test, train in (databases, databases[::-1]):
        results["cross_database"][test] = {"trained_on": train} | assess(
            sets[train].scores, sets[test], config)
        results["full_search"][test] = {"trained_on": train} | evaluate(
            searched[train], searched[test], search_config)
    if external:
        pooled = pool([data.scores for data in sets.values()])
        pooled_search = pool(list(searched.values()))
        results["external_full_search"] = {db: {"trained_on": "+".join(databases)} | evaluate(
            pooled_search, read_ridge_csv(raw_dir / "full_search" / f"{db}.csv").scores, search_config)
            for db in config["data"]["external"]}
        results["external"] = {db: {"trained_on": "+".join(databases)} | assess(
            pooled, read_ridge_csv(raw_dir / f"{db}.csv"), config) for db in config["data"]["external"]}
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    from src.experiments.i2_plots import plot_frr_by_distance

    (output / "figures").mkdir(exist_ok=True)
    plot_frr_by_distance(results["cross_database"], output / "figures" / "frr_by_distance.png")
    return results


def print_table(results: dict) -> None:
    for group, databases in results.items():
        for db, result in databases.items():
            print(f"\n[{group}] {db} (học trên {result['trained_on']})")
            for name, values in result["variants"].items():
                cells = []
                for key, interval in values["bootstrap"].items():
                    low, high = interval["diff_vs_baseline_ci95"]
                    cells.append(f"{key} {values[key]:.4f} (Δ [{low:+.4f}, {high:+.4f}])")
                print(f"  {name:19s} " + "  ".join(cells))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--raw-dir", type=Path, help="Mặc định là raw trong output_dir.")
    parser.add_argument("--out-dir", type=Path, help="Mặc định lấy output_dir trong cấu hình.")
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = read_yaml(args.config)
        output = args.out_dir or REPO_ROOT / config["output_dir"]
        results = run(config, args.raw_dir or output / "raw", output, args.external)
    except (ValueError, OSError, KeyError) as error:
        print(f"Lỗi đánh giá I2: {error}", file=sys.stderr)
        return 1
    print_table(results)
    print(f"\nĐã lưu {output}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
