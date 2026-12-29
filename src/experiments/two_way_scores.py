"""Xuất p(A, B), p(B, A) và tư thế hai chiều của JIPNet cho mọi cặp, dùng chung cho E3 và I1.

Cách dùng (từ gốc repo, sau khi chạy src.pairs):
    python -m src.experiments.two_way_scores --db DB1A DB3A --device cuda:0

Ghi results/E3_order_symmetry/raw/two_way.csv (một dòng một cặp) và run.json. Chạy theo lô nên
điểm có thể lệch ở chữ số thứ tư so với src.run_eval (batch 1).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.improvements.symmetric import TwoWayScores, predict_two_way
from src.models import DEFAULT_CONFIG_PATH, REPO_ROOT, ModelBundle, load_model, read_yaml
from src.pairs import PatchPair, count_pairs, read_pairs_csv
from src.run_eval import read_patch
from src.utils.seed import set_seed


POSE_FIELDS = ("cos", "sin", "tx", "ty")
COLUMNS = ("db", "pair_id", "label", "p_ab", "p_ba",
           *(f"{name}_ab" for name in POSE_FIELDS), *(f"{name}_ba" for name in POSE_FIELDS))
DEFAULT_OUTPUT = REPO_ROOT / "results" / "E3_order_symmetry" / "raw"


def score_batches(bundle: ModelBundle, root: Path, pairs: list[PatchPair],
                  batch_size: int) -> Iterator[tuple[list[PatchPair], TwoWayScores]]:
    """Đọc ảnh bằng nhiều luồng và chấm điểm hai chiều theo từng lô."""
    def read(name: str) -> np.ndarray:
        return read_patch(root, name, bundle.patch_size)

    with ThreadPoolExecutor() as pool:
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            first = np.stack(list(pool.map(read, [pair.img1 for pair in batch])))
            second = np.stack(list(pool.map(read, [pair.img2 for pair in batch])))
            yield batch, predict_two_way(bundle, first, second)


def read_two_way_csv(path: str | Path, db: str) -> tuple[np.ndarray, np.ndarray, TwoWayScores]:
    """Đọc lại (pair_id, label, điểm hai chiều) của một cơ sở dữ liệu."""
    with open(path, encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["db"] == db]
    if not rows:
        raise ValueError(f"{path}: không có cặp nào của {db}.")
    pair_id = np.array([int(row["pair_id"]) for row in rows])
    label = np.array([int(row["label"]) for row in rows])
    if len(set(pair_id.tolist())) != len(pair_id) or not set(label.tolist()) <= {0, 1}:
        raise ValueError(f"{path}: mã cặp bị lặp hoặc nhãn khác 0, 1.")

    def column(*names: str) -> np.ndarray:
        return np.array([[float(row[name]) for name in names] for row in rows])

    return pair_id, label, TwoWayScores(
        column("p_ab")[:, 0], column("p_ba")[:, 0],
        column(*(f"{name}_ab" for name in POSE_FIELDS)),
        column(*(f"{name}_ba" for name in POSE_FIELDS)),
    )


def run(args: argparse.Namespace) -> Path:
    import torch

    config = read_yaml(DEFAULT_CONFIG_PATH)
    set_seed(config["seed"])
    data_dir = args.data_dir or REPO_ROOT / config["paths"]["data_dir"]
    output = args.out_dir / "two_way.csv"
    if output.exists():
        raise FileExistsError(f"Đã có {output}. Hãy chọn --out-dir khác.")
    bundle = load_model("JIPNet", device=args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial")
    started, start, datasets = datetime.now(timezone.utc), time.perf_counter(), {}
    with partial.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for db in args.db:
            folder = config["protocol"]["databases"][db] + ("_sample1" if args.sample else "")
            manifest = data_dir / "pairs" / f"{folder}.csv"
            pairs = read_pairs_csv(manifest)
            done = 0
            for batch, scores in score_batches(bundle, data_dir / folder, pairs, args.batch_size):
                for i, pair in enumerate(batch):
                    writer.writerow((db, pair.pair_id, pair.label, *(
                        f"{value:.7g}" for value in (scores.p_ab[i], scores.p_ba[i],
                                                     *scores.pose_ab[i], *scores.pose_ba[i]))))
                done += len(batch)
                print(f"\r{db}: {done}/{len(pairs)} cặp, {time.perf_counter() - start:.0f} s",
                      end="", flush=True)
            print()
            datasets[db] = {**count_pairs(pairs),
                            "pairs_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    device_name = torch.cuda.get_device_name(0) if bundle.device.startswith("cuda") else "cpu"
    (args.out_dir / "run.json").write_text(json.dumps({
        "model": bundle.name, "seed": config["seed"], "device": device_name,
        "batch_size": args.batch_size, "sample": args.sample, "started_utc": started.isoformat(),
        "elapsed_seconds": round(time.perf_counter() - start, 1), "python": platform.python_version(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
        "datasets": datasets,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Chỉ có tên tệp chính thức khi mọi cặp đã được chấm.
    partial.rename(output)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", nargs="+", default=["DB1A", "DB3A"])
    parser.add_argument("--sample", action="store_true", help="Dùng bản mẫu 4 000 cặp.")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", help="Ví dụ cpu hoặc cuda:0.")
    args = parser.parse_args(argv)
    try:
        output = run(args)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as error:
        print(f"Lỗi khi xuất điểm hai chiều: {error}", file=sys.stderr)
        return 1
    print(f"Đã lưu {output}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
