"""Ablation của cải tiến I1 trên điểm hai chiều đã xuất, không chạy lại mạng.

Cách dùng (từ gốc repo, sau src.experiments.two_way_scores):
    python -m src.experiments.i1_ablation

Mọi tham số (τ, giới hạn quét lại) và ngưỡng quyết định được chọn trên cơ sở dữ liệu còn lại,
theo mục tuning của configs/experiments/I1_symmetric_score.yaml. Ghi metrics.json và biểu đồ
vào output_dir.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from src.experiments.score_metrics import error_curve, summarize, threshold_at_far
from src.experiments.two_way_scores import DEFAULT_OUTPUT, read_two_way_csv
from src.improvements import symmetric
from src.improvements.symmetric import TwoWayScores
from src.models import REPO_ROOT, read_yaml


CONFIG_PATH = REPO_ROOT / "configs" / "experiments" / "I1_symmetric_score.yaml"
RESCAN_SCORE = -1.0  # thấp hơn mọi xác suất: cặp quét lại được tính là chưa chấp nhận
# Biến thể bỏ bớt cặp phải so với điểm gốc trên đúng những cặp còn lại.
REFERENCES = {"sym_mean_rescan": "baseline_same_pairs"}


@dataclass(frozen=True)
class Dataset:
    label: np.ndarray
    scores: TwoWayScores


@dataclass(frozen=True)
class Parameters:
    """Tham số chọn trên cơ sở dữ liệu còn lại."""

    tau_rotation_deg: float
    tau_translation_px: float
    rescan_rotation_deg: float
    rescan_translation_px: float
    rescan_rate_within_limit: bool  # False nếu mọi giới hạn trong lưới đều vượt mức cho phép


# ---------------------------------------------------------------- chọn tham số
def choose_parameters(data: Dataset, tuning: dict, rescan: dict) -> Parameters:
    """Chọn τ theo TAR ở mức FAR cho trước; chọn giới hạn quét lại theo EER của phần còn lại."""
    level = tuning["far_level"]

    def penalty_rank(tau: tuple[float, float]) -> tuple[float, float]:
        values = summarize(data.label, symmetric.sym_mean_pose(data.scores, *tau), [level])
        return -values[f"tar@{level:g}"], values["eer"]

    tau = min(product(tuning["tau_rotation_deg"], tuning["tau_translation_px"]), key=penalty_rank)

    score, genuine = symmetric.sym_mean(data.scores), data.label == 1

    def rescan_rank(limits: tuple[float, float]) -> tuple[bool, float, float]:
        dropped = symmetric.needs_rescan(data.scores, *limits)
        rate = float(dropped[genuine].mean())
        if rate > tuning["max_genuine_rescan_rate"]:
            return True, rate, 0.0
        return False, summarize(data.label[~dropped], score[~dropped], [])["eer"], rate

    limits = min(product(rescan["d_rotation_deg"], rescan["d_translation_px"]), key=rescan_rank)
    return Parameters(*map(float, (*tau, *limits)), rescan_rate_within_limit=not rescan_rank(limits)[0])


# ---------------------------------------------------------------- đánh giá
def variant_scores(scores: TwoWayScores, params: Parameters) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Tên biến thể → (điểm, mặt nạ các cặp được đưa ra quyết định)."""
    everyone = np.ones(len(scores.p_ab), dtype=bool)
    variants = {name: (score, everyone) for name, score in symmetric.score_variants(
        scores, params.tau_rotation_deg, params.tau_translation_px).items()}
    rescan = symmetric.needs_rescan(scores, params.rescan_rotation_deg, params.rescan_translation_px)
    mean = symmetric.sym_mean(scores)
    return variants | {
        "sym_mean_rescan": (mean, ~rescan),
        "baseline_same_pairs": (scores.p_ab, ~rescan),
        "sym_mean_rescan_as_reject": (np.where(rescan, RESCAN_SCORE, mean), everyone),
    }


def evaluate(test: Dataset, tune: Dataset, params: Parameters, far_levels: list[float]) -> dict:
    """Độ đo trên tập kiểm thử; FAR, FRR vận hành dùng ngưỡng lấy từ tập chọn tham số."""
    tuned = variant_scores(tune.scores, params)
    result = {}
    for name, (score, kept) in variant_scores(test.scores, params).items():
        label = test.label
        values = summarize(label[kept], score[kept], far_levels)
        tune_score, tune_kept = tuned[name]
        operating = {}
        for level in far_levels:
            threshold = threshold_at_far(tune.label[tune_kept], tune_score[tune_kept], level)
            accepted = score[kept] >= threshold
            operating[f"{level:g}"] = {
                "threshold": threshold,
                "far": float(accepted[label[kept] == 0].mean()),
                "frr": float(1 - accepted[label[kept] == 1].mean()),
            }
        result[name] = values | {
            "rescan_rate_genuine": float(1 - kept[label == 1].mean()),
            "rescan_rate_impostor": float(1 - kept[label == 0].mean()),
            "n_kept_genuine": int(kept[label == 1].sum()),
            "n_kept_impostor": int(kept[label == 0].sum()),
            "cross_database_threshold": operating,
        }
    return result


def bootstrap(data: Dataset, params: Parameters, far_levels: list[float], n_resamples: int,
              seed: int) -> dict:
    """Khoảng tin cậy 95% của độ đo và của chênh lệch so với điểm gốc, lấy mẫu lại theo cặp.

    Mọi biến thể dùng cùng mẫu bootstrap nên chênh lệch được so ghép cặp. Các cặp dùng chung ảnh
    gốc mà tệp info không cho biết mã ngón, nên khoảng này hẹp hơn thực tế.
    """
    rng = np.random.default_rng(seed)
    variants = variant_scores(data.scores, params)
    groups = [np.flatnonzero(data.label == value) for value in (1, 0)]
    samples: dict[str, list[dict[str, float]]] = {name: [] for name in variants}
    for _ in range(n_resamples):
        index = np.concatenate([rng.choice(group, len(group)) for group in groups])
        for name, (score, kept) in variants.items():
            chosen = index[kept[index]]
            samples[name].append(summarize(data.label[chosen], score[chosen], far_levels))

    def interval(values: np.ndarray) -> list[float]:
        return [float(value) for value in np.quantile(values, [0.025, 0.975])]

    table = {name: {key: np.array([row[key] for row in rows]) for key in rows[0]}
             for name, rows in samples.items()}
    return {name: {key: {"ci95": interval(values),
                         "diff_vs_baseline_ci95": interval(
                             values - table[REFERENCES.get(name, "baseline")][key])}
                   for key, values in metrics.items()}
            for name, metrics in table.items()}


def order_effect(data: Dataset, threshold: float) -> dict:
    """Độ lệch do đảo thứ tự ảnh của điểm gốc, và số cặp đổi quyết định tại một ngưỡng."""
    scores = data.scores
    gap = np.abs(scores.p_ab - scores.p_ba)
    flipped = (scores.p_ab >= threshold) != (scores.p_ba >= threshold)
    return {"gap_quantiles": {f"{q:g}": float(np.quantile(gap, q)) for q in (0.5, 0.9, 0.99, 1)},
            "threshold": threshold, "flipped_genuine": int(flipped[data.label == 1].sum()),
            "flipped_impostor": int(flipped[data.label == 0].sum())}


def gap_quantiles(data: Dataset) -> dict:
    """Phân vị của (d_θ, d_t) theo từng loại cặp."""
    gaps = dict(zip(("d_rotation_deg", "d_translation_px"),
                    symmetric.pose_gap(data.scores.pose_ab, data.scores.pose_ba)))
    return {kind: {name: {f"{q:g}": float(np.quantile(gap[data.label == value], q))
                          for q in (0.1, 0.5, 0.9, 0.95)} for name, gap in gaps.items()}
            for kind, value in (("genuine", 1), ("impostor", 0))}


def rescan_curves(test: Dataset, tune: Dataset, params: Parameters, level: float,
                  max_rate: float = 0.2, n_points: int = 41) -> dict:
    """FRR, FAR của các cặp còn lại khi quét lại những cặp kém tin cậy nhất.

    So độ lệch tư thế với hai tín hiệu không cần tư thế: độ lệch điểm giữa hai chiều, và khoảng
    cách từ điểm tới ngưỡng (đo trên thang logit, vì xác suất bị nén gần 0 và 1). Mỗi điểm của
    đường cong dùng một giới hạn chung cho cả genuine và impostor; trục hoành là tỉ lệ genuine
    phải quét lại. Ngưỡng quyết định cố định, lấy từ tập chọn tham số.
    """
    threshold = threshold_at_far(tune.label, symmetric.sym_mean(tune.scores), level)
    scores, genuine = test.scores, test.label == 1
    mean = symmetric.sym_mean(scores)
    d_rotation, d_translation = symmetric.pose_gap(scores.pose_ab, scores.pose_ba)
    unreliable = {
        "pose_gap": np.maximum(d_rotation / params.rescan_rotation_deg,
                               d_translation / params.rescan_translation_px),
        "score_gap": np.abs(scores.p_ab - scores.p_ba),
        "margin": -np.abs(_logit(mean) - _logit(threshold)),
    }
    accepted = mean >= threshold
    rates = np.linspace(0, max_rate, n_points)
    curves = {"frr": {}, "far": {}, "impostor_rescan_rate": {}}
    for name, signal in unreliable.items():
        limits = np.quantile(signal[genuine], 1 - rates)
        limits[0] = np.inf  # tỉ lệ 0: không cặp nào phải quét lại, kể cả impostor
        kept = [signal <= limit for limit in limits]
        curves["frr"][name] = [float(1 - accepted[genuine & k].mean()) for k in kept]
        curves["far"][name] = [float(accepted[~genuine & k].mean()) if (~genuine & k).any() else 0.0
                               for k in kept]
        curves["impostor_rescan_rate"][name] = [float(1 - k[~genuine].mean()) for k in kept]
    return {"far_level": level, "threshold": threshold, "genuine_rescan_rate": rates.tolist(),
            **curves}


def run(scores_path: Path, output: Path, config: dict) -> dict:
    databases = config["data"]["databases"]
    if len(databases) != 2:
        raise ValueError("I1 chọn tham số chéo nên cần đúng hai cơ sở dữ liệu.")
    data = {}
    for db in databases:
        _, label, scores = read_two_way_csv(scores_path, db)
        data[db] = Dataset(label, scores)
    levels, boot = config["far_levels"], config["bootstrap"]
    rescan = next(v["rescan"] for v in config["variants"] if v["name"] == "sym_mean_rescan")
    results = {}
    for db, other in (databases, databases[::-1]):
        test, tune = data[db], data[other]
        params = choose_parameters(tune, config["tuning"], rescan)
        eer_threshold = _eer_threshold(tune)
        results[db] = {
            "n_genuine": int((test.label == 1).sum()), "n_impostor": int((test.label == 0).sum()),
            "tuned_on": other, "parameters": vars(params),
            "variants": evaluate(test, tune, params, levels),
            "bootstrap": bootstrap(test, params, levels, boot["n_resamples"], boot["seed"]),
            "order_effect": order_effect(test, eer_threshold),
            "pose_gap": gap_quantiles(test),
            "rescan_curves": rescan_curves(test, tune, params, min(levels)),
        }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    from src.experiments.i1_plots import plot_det, plot_rescan

    (output / "figures").mkdir(exist_ok=True)
    plot_det({db: {name: (data[db].label, score) for name, (score, _) in variant_scores(
        data[db].scores, Parameters(**results[db]["parameters"])).items()} for db in databases},
        output / "figures" / "det.png")
    plot_rescan({db: results[db]["rescan_curves"] for db in databases},
                output / "figures" / "frr_vs_rescan_rate.png")
    return results


def _logit(probability: np.ndarray | float) -> np.ndarray:
    clipped = np.clip(probability, 1e-7, 1 - 1e-7)
    return np.log(clipped / (1 - clipped))


def _eer_threshold(data: Dataset) -> float:
    thresholds, far, frr = error_curve(data.label, data.scores.p_ab)
    return float(thresholds[np.argmin(np.abs(far - frr))])


def print_table(results: dict, far_levels: list[float]) -> None:
    for db, result in results.items():
        print(f"\n{db} (tham số chọn trên {result['tuned_on']}: {result['parameters']})")
        for name, values in result["variants"].items():
            tars = "  ".join(f"TAR@{level:g} {values[f'tar@{level:g}']:.4f}" for level in far_levels)
            low, high = result["bootstrap"][name]["eer"]["diff_vs_baseline_ci95"]
            print(f"  {name:26s} EER {values['eer']:.4f} (Δ [{low:+.4f}, {high:+.4f}])  {tars}  "
                  f"quét lại {values['rescan_rate_genuine']:.3f}/{values['rescan_rate_impostor']:.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT_OUTPUT / "two_way.csv")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, help="Mặc định lấy output_dir trong cấu hình.")
    args = parser.parse_args(argv)
    try:
        config = read_yaml(args.config)
        output = args.out_dir or REPO_ROOT / config["output_dir"]
        results = run(args.scores, output, config)
    except (ValueError, OSError, KeyError) as error:
        print(f"Lỗi ablation I1: {error}", file=sys.stderr)
        return 1
    print_table(results, config["far_levels"])
    print(f"\nĐã lưu {output}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
