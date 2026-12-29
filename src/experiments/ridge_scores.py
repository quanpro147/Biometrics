"""Xuất điểm đối chiếu đường vân (I2) cho mọi cặp đã có tư thế JIPNet. Chỉ dùng CPU.

Cách dùng (từ gốc repo, sau src.experiments.two_way_scores):
    python -m src.experiments.ridge_scores --db DB1A --images data/raw/FVC2002_DB1A_160.zip

--images là thư mục đã giải nén hoặc tệp zip của bộ mảnh. Ghi
results/I2_pose_guided_ridge/raw/<db>.csv, một dòng một cặp. Cột finger chỉ có ở bộ do nhóm tự cắt.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from collections.abc import Callable
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from src.experiments.two_way_scores import DEFAULT_OUTPUT as TWO_WAY_DIR
from src.experiments.two_way_scores import read_two_way_csv
from src.improvements.ridge_match import RidgeConfig, match_ridges
from src.models import REPO_ROOT, read_yaml


CONFIG_PATH = REPO_ROOT / "configs" / "experiments" / "I2_pose_guided_ridge.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "I2_pose_guided_ridge" / "raw"
COLUMNS = ("pair_id", "label", "p_ab", "ridge", "no_refine", "no_area", "full_search", "overlap",
           "rotation_deg", "shift_px", "center_distance_px", "finger")
_read: Callable[[str], bytes]  # đặt trong từng tiến trình


def open_images(source: Path) -> Callable[[str], bytes]:
    """Hàm đọc tệp theo đường dẫn cuối dạng img/12_1.png hoặc info/12.txt."""
    if source.is_dir():
        return lambda name: (source / name).read_bytes()
    archive = ZipFile(source)
    names = {"/".join(name.split("/")[-2:]): name for name in archive.namelist()
             if re.search(r"(^|/)(img|info)/[^/]+$", name)}
    return lambda name: archive.read(names[name])


def _start(source: Path) -> None:
    global _read
    cv2.setNumThreads(1)  # mỗi tiến trình một luồng, tránh tranh nhân
    _read = open_images(source)


def read_image(name: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(_read(name), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError(f"Cần ảnh xám 8 bit: {name}")
    return image


def score_pair(task: tuple[int, int, float, np.ndarray], config: RidgeConfig,
               full_search: bool) -> tuple:
    pair_id, label, p_ab, pose = task
    info = _read(f"info/{pair_id}.txt").decode("utf-8").split("\n")
    first, second = (np.array(line.split()[:2], dtype=float) for line in info[3:5])
    if round(float(info[5])) != label:
        raise ValueError(f"Cặp {pair_id}: nhãn trong info khác nhãn trong tệp điểm.")
    scores = match_ridges(read_image(f"img/{pair_id}_1.png"), read_image(f"img/{pair_id}_2.png"),
                          pose, config, full_search)
    best, finger = scores.refined, re.search(r"finger=(\d+)", info[0])
    return (pair_id, label, p_ab, best.score, scores.no_refine.score, best.correlation,
            scores.full_search.score if scores.full_search else "", best.overlap,
            best.rotation_deg, best.shift_px, float(np.hypot(*(first - second))),
            finger[1] if finger else "")


def run(args: argparse.Namespace) -> Path:
    if args.out_dir is None:  # bản chạy một phần không được ghi đè điểm của đủ cặp
        partial_run = args.full_search or args.every > 1
        args.out_dir = DEFAULT_OUTPUT / "full_search" if partial_run else DEFAULT_OUTPUT
    config = RidgeConfig(**read_yaml(args.config)["ridge_match"])
    pair_id, label, scores = read_two_way_csv(args.poses, args.db)
    chosen = np.arange(len(pair_id))
    if args.every > 1:  # giữ cả genuine lẫn impostor của mỗi cặp liền nhau
        chosen = chosen[(chosen // 2) % args.every == 0]
    tasks = [(int(pair_id[i]), int(label[i]), float(scores.p_ab[i]), scores.pose_ab[i]) for i in chosen]
    score = partial(score_pair, config=config, full_search=args.full_search)
    start = time.perf_counter()
    with Pool(args.workers, _start, (args.images,)) as pool:
        rows = pool.map(score, tasks, chunksize=32)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / f"{args.db}.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows([f"{v:.7g}" if isinstance(v, float) else v for v in row] for row in rows)
    elapsed = time.perf_counter() - start
    print(f"{args.db}: {len(rows)} cặp, {elapsed:.0f} s, "
          f"{1000 * elapsed * args.workers / len(rows):.0f} ms mỗi cặp trên một tiến trình")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--poses", type=Path, default=TWO_WAY_DIR / "two_way.csv")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path,
                        help="Mặc định raw/, hoặc raw/full_search/ khi có --full-search hay --every.")
    parser.add_argument("--full-search", action="store_true",
                        help="Tính thêm biến thể bỏ tư thế, tìm mọi vị trí (chậm).")
    parser.add_argument("--every", type=int, default=1, help="Chỉ lấy 1/n số cặp.")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    if args.every < 1 or args.workers < 1:
        parser.error("--every và --workers phải từ 1 trở lên.")
    try:
        output = run(args)
    except (ValueError, OSError, KeyError, BadZipFile) as error:
        print(f"Lỗi đối chiếu đường vân: {error}", file=sys.stderr)
        return 1
    print(f"Đã lưu {output}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
