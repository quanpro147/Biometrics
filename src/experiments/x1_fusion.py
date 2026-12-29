"""X1, mở rộng Bảng VI của bài báo: kết hợp điểm JIPNet, PFVNet và A-KAZE, không chạy lại mạng.

Cách dùng (từ gốc repo, cần các tệp điểm trong data.scores_dir của cấu hình):
    python -m src.experiments.x1_fusion

Chuẩn hóa, trọng số và ngưỡng quyết định đều lấy từ tập học, theo
configs/experiments/X1_score_fusion.yaml. Ghi metrics.json vào output_dir.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.experiments.score_metrics import summarize, threshold_at_far
from src.models import REPO_ROOT, read_yaml


CONFIG_PATH = REPO_ROOT / "configs" / "experiments" / "X1_score_fusion.yaml"
PROBABILITY_MARGIN = 1e-6  # PFVNet có điểm đúng bằng 1 nên phải cắt trước khi lấy logit


@dataclass(frozen=True)
class ScoreSet:
    """Điểm thô của các phương pháp trên cùng một danh sách cặp."""

    label: np.ndarray
    scores: dict[str, np.ndarray]


@dataclass(frozen=True)
class Fusion:
    """Quy tắc kết hợp: tổng có trọng số của các điểm đã chuẩn hóa."""

    inputs: tuple[str, ...]
    lowest: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def __call__(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        return self.standardize(scores) @ self.weights

    def standardize(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        raw = np.column_stack([scores[name] for name in self.inputs])
        return (np.where(np.isnan(raw), self.lowest, raw) - self.mean) / self.scale


# ---------------------------------------------------------------- đọc điểm
def read_scores(path: Path) -> dict[str, tuple[int, float]]:
    """pair_id → (nhãn, điểm); ô trống hoặc nan là cặp không tính được điểm."""
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    table = {row["pair_id"]: (int(row["label"]), float(row["score"] or "nan")) for row in rows}
    if not table or len(table) != len(rows):
        raise ValueError(f"{path.name}: tệp rỗng hoặc pair_id bị trùng.")
    if not {label for label, _ in table.values()} <= {0, 1}:
        raise ValueError(f"{path.name}: nhãn phải là 0 hoặc 1.")
    return table


def transform(score: np.ndarray, kind: str) -> np.ndarray:
    if kind == "identity":
        return score
    if kind != "logit":
        raise ValueError(f"Phép biến đổi không hỗ trợ: {kind}")
    if np.nanmin(score) < 0 or np.nanmax(score) > 1:
        raise ValueError("Logit cần điểm trong [0, 1].")
    clipped = np.clip(score, PROBABILITY_MARGIN, 1 - PROBABILITY_MARGIN)
    return np.log(clipped / (1 - clipped))


def load(scores_dir: Path, suffix: str, matchers: dict[str, dict]) -> ScoreSet:
    """Ghép điểm theo pair_id; các phương pháp phải có đúng cùng các cặp và cùng nhãn."""
    tables = {name: read_scores(scores_dir / f"{spec['prefix']}_{suffix}.csv")
              for name, spec in matchers.items()}
    first = next(iter(tables.values()))
    label = {pair: value for pair, (value, _) in first.items()}
    for name, table in tables.items():
        if {pair: value for pair, (value, _) in table.items()} != label:
            raise ValueError(f"{suffix}: cặp hoặc nhãn của {name} không khớp phương pháp khác.")
    scores = {name: np.array([table[pair][1] for pair in label]) for name, table in tables.items()}
    for name, score in scores.items():
        if np.isnan(score).any() and not matchers[name].get("allow_missing", False):
            raise ValueError(f"{suffix}: {name} có {int(np.isnan(score).sum())} cặp thiếu điểm.")
    return ScoreSet(np.array(list(label.values())), {
        name: transform(score, matchers[name]["transform"]) for name, score in scores.items()})


def pool(sets: list[ScoreSet]) -> ScoreSet:
    return ScoreSet(np.concatenate([s.label for s in sets]), {
        name: np.concatenate([s.scores[name] for s in sets]) for name in sets[0].scores})


# ---------------------------------------------------------------- học và đánh giá
def fit(train: ScoreSet, inputs: list[str], rule: str, logistic_c: float) -> Fusion:
    """Chuẩn hóa và trọng số chỉ lấy từ tập học."""
    raw = np.column_stack([train.scores[name] for name in inputs])
    lowest = np.nanmin(raw, axis=0)
    filled = np.where(np.isnan(raw), lowest, raw)
    equal = Fusion(tuple(inputs), lowest, filled.mean(axis=0), filled.std(axis=0),
                   np.full(len(inputs), 1 / len(inputs)))
    if rule == "mean":
        return equal
    if rule != "logistic":
        raise ValueError(f"Quy tắc kết hợp không hỗ trợ: {rule}")
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(C=logistic_c).fit(equal.standardize(train.scores), train.label)
    # Hệ số chặn chỉ dời ngưỡng, không đổi thứ hạng nên bỏ qua.
    return Fusion(equal.inputs, lowest, equal.mean, equal.scale, model.coef_[0])


def bootstrap_difference(label: np.ndarray, scores: dict[str, np.ndarray], baseline: str,
                         far_levels: list[float], n_resamples: int, seed: int) -> dict:
    """Khoảng tin cậy 95% của độ đo và của chênh lệch so với baseline, ghép cặp theo cặp mẫu."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(label == value) for value in (1, 0)]
    rows: dict[str, list[dict[str, float]]] = {name: [] for name in scores}
    for _ in range(n_resamples):
        index = np.concatenate([rng.choice(group, len(group)) for group in groups])
        for name, score in scores.items():
            rows[name].append(summarize(label[index], score[index], far_levels))
    table = {name: {key: np.array([row[key] for row in values]) for key in values[0]}
             for name, values in rows.items()}

    def interval(values: np.ndarray) -> list[float]:
        return [float(value) for value in np.quantile(values, [0.025, 0.975])]

    return {name: {key: {"ci95": interval(values),
                         "diff_vs_baseline_ci95": interval(values - table[baseline][key])}
                   for key, values in metrics.items()} for name, metrics in table.items()}


def error_overlap(label: np.ndarray, scores: dict[str, np.ndarray], baseline: str,
                  level: float) -> dict:
    """Genuine bị baseline từ chối thì các biến thể khác có nhận không, và ngược lại.

    Mỗi biến thể dùng ngưỡng của chính nó tại mức FAR cho trước trên tập đang xét, nên đây là phân
    tích lỗi, không phải kết quả vận hành.
    """
    accepted = {name: score[label == 1] >= threshold_at_far(label, score, level)
                for name, score in scores.items()}
    base = accepted[baseline]
    return {name: {"baseline_rejected": int((~base).sum()),
                   "recovered": int((values & ~base).sum()), "lost": int((~values & base).sum())}
            for name, values in accepted.items() if name != baseline}


def evaluate(train: ScoreSet, test: ScoreSet, config: dict) -> dict:
    """Mọi biến thể có đủ đầu vào: học trên train, đo trên test."""
    levels, fusion = config["far_levels"], config["fusion"]
    fitted = {name: fit(train, spec["inputs"], spec["rule"], fusion["logistic_c"])
              for name, spec in fusion["variants"].items() if set(spec["inputs"]) <= set(test.scores)}
    scores = {name: combine(test.scores) for name, combine in fitted.items()}
    boot = config["bootstrap"]
    intervals = bootstrap_difference(test.label, scores, fusion["baseline"], levels,
                                     boot["n_resamples"], boot["seed"])
    variants = {}
    for name, combine in fitted.items():
        operating = {}
        for level in levels:
            threshold = threshold_at_far(train.label, combine(train.scores), level)
            accepted = scores[name] >= threshold
            operating[f"{level:g}"] = {"far": float(accepted[test.label == 0].mean()),
                                       "frr": float(1 - accepted[test.label == 1].mean())}
        variants[name] = summarize(test.label, scores[name], levels) | {
            "weights": dict(zip(combine.inputs, map(float, combine.weights))),
            "train_threshold": operating, "bootstrap": intervals[name]}
    result = {"n_genuine": int((test.label == 1).sum()), "n_impostor": int((test.label == 0).sum()),
              "variants": variants,
              "error_overlap": {f"{level:g}": error_overlap(
                  test.label, scores, fusion["baseline"], level) for level in levels}}
    added = fusion.get("added_value")
    if added and {added["variant"], added["over"]} <= set(scores):
        pair = {name: scores[name] for name in (added["over"], added["variant"])}
        values = bootstrap_difference(test.label, pair, added["over"], levels,
                                      boot["n_resamples"], boot["seed"])[added["variant"]]
        result["added_value"] = added | {
            key: value["diff_vs_baseline_ci95"] for key, value in values.items()}
    return result


def run(config: dict, output: Path) -> dict:
    data, matchers = config["data"], config["matchers"]
    scores_dir = REPO_ROOT / data["scores_dir"]
    if len(data["databases"]) != 2:
        raise ValueError("X1 học chéo nên cần đúng hai cơ sở dữ liệu.")
    sets = {db: load(scores_dir, suffix, matchers) for db, suffix in data["databases"].items()}
    first, second = sets
    results = {"cross_database": {
        test: {"trained_on": train} | evaluate(sets[train], sets[test], config)
        for test, train in ((first, second), (second, first))}, "external": {}}
    pooled = pool(list(sets.values()))
    available = {name: matchers[name] for name in data["external_matchers"]}
    for db, suffix in data["external"].items():
        results["external"][db] = {"trained_on": f"{first}+{second}"} | evaluate(
            pooled, load(scores_dir, suffix, available), config)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return results


def print_table(results: dict) -> None:
    for group in results.values():
        for db, result in group.items():
            print(f"\n{db} (học trên {result['trained_on']})")
            for name, values in result["variants"].items():
                cells = []
                for key in values["bootstrap"]:
                    low, high = values["bootstrap"][key]["diff_vs_baseline_ci95"]
                    cells.append(f"{key} {values[key]:.4f} (Δ [{low:+.4f}, {high:+.4f}])")
                print(f"  {name:14s} " + "  ".join(cells))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, help="Mặc định lấy output_dir trong cấu hình.")
    args = parser.parse_args(argv)
    try:
        config = read_yaml(args.config)
        output = args.out_dir or REPO_ROOT / config["output_dir"]
        results = run(config, output)
    except (ValueError, OSError, KeyError) as error:
        print(f"Lỗi kết hợp điểm X1: {error}", file=sys.stderr)
        return 1
    print_table(results)
    print(f"\nĐã lưu {output}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
