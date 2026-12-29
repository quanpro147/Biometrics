"""Cắt bộ cặp mảnh 160 × 160 từ ảnh FVC gốc rồi chấm bằng JIPNet, để kiểm chứng ngoài DB1A, DB3A.

Cách dùng (từ gốc repo):
    python -m src.experiments.external_pairs cut --archive FVC.zip --db FVC2002_DB2A --out data/FVC2002_DB2A.zip
    python -m src.experiments.external_pairs score --db FVC2002_DB2A --images data/FVC2002_DB2A.zip \
        --out results/I2_pose_guided_ridge/raw/poses/FVC2002_DB2A.csv --device cuda:0

FVC.zip là tài liệu bổ sung của Handbook of Fingerprint Recognition (xem scripts/download.py). Vị
trí cắt và cách ghép cặp dùng generate_patch.py của tác giả. Khác tác giả ở hai bước: căn các lần
lấy của một ngón bằng SIFT + RANSAC thay cho VeriFinger, và tách vùng vân bằng năng lượng dải tần.
Ảnh giữ độ phân giải gốc. Không đưa tệp zip kết quả lên GitHub vì chứa ảnh vân tay.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import warnings
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from src.models import REPO_ROOT


MAKE_DATA = REPO_ROOT / "third_party" / "JIPNet" / "make_data"
PATCH_SIZE = 160
PAD = 200               # lề thêm trước khi căn, để ảnh không bị cắt
MASK_EROSION = 90       # như extract_mask.py: tâm mảnh cách mép vùng vân
MIN_MATCHES, MIN_INLIERS = 8, 12
MAX_SCALE_CHANGE = 0.15
LOWE_RATIO = 0.8

Aligned = dict[str, tuple[np.ndarray, np.ndarray]]  # "ngón_lần" → (ảnh đã căn, vùng đặt tâm mảnh)


def find_images(archive: ZipFile, db: str) -> dict[str, dict[int, bytes]]:
    """Ngón → lần lấy → dữ liệu ảnh, với db dạng FVC2002_DB2A."""
    matched = re.fullmatch(r"(FVC\d{4})_(DB\d)([AB])", db)
    if not matched:
        raise ValueError(f"Tên bộ phải có dạng FVC2002_DB2A: {db}")
    year, base, part = (text.lower() for text in matched.groups())
    pattern = re.compile(rf"(?:^|/){year}/(?:.*/)?{base}_{part}/(?:.*/)?(\d+)_(\d+)\.\w+$")
    fingers: dict[str, dict[int, bytes]] = {}
    for name in archive.namelist():
        found = pattern.search(name.replace("\\", "/").lower())
        if found:
            fingers.setdefault(found[1], {})[int(found[2])] = archive.read(name)
    if not fingers:
        raise ValueError(f"Không thấy ảnh của {db} trong tệp nén.")
    return fingers


def ridge_region(image: np.ndarray, fraction: float = 0.4, window: float = 12.0) -> np.ndarray:
    """Vùng vân: năng lượng trong dải chu kỳ 5–15 pixel, giữ vùng lớn nhất rồi lấy bao lồi."""
    gray = image.astype(np.float32)
    band = cv2.GaussianBlur(gray, (0, 0), 1.5) - cv2.GaussianBlur(gray, (0, 0), 5.0)
    energy = np.sqrt(cv2.GaussianBlur(band * band, (0, 0), window))
    mask = np.uint8(energy > fraction * np.percentile(energy, 95))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    region = np.zeros(image.shape, np.uint8)
    if count > 1:
        largest = labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        cv2.fillConvexPoly(region, cv2.convexHull(np.argwhere(largest)[:, ::-1].astype(np.int32)), 1)
    return region


def _nearest(reference: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chỉ số (query, reference) của các đặc trưng SIFT khớp theo tỉ số Lowe."""
    similarity = query @ reference.T
    order = np.argsort(-similarity, axis=1)[:, :2]
    best = np.take_along_axis(similarity, order, 1)
    distance = np.sqrt(np.maximum(2 - 2 * best, 0))
    good = distance[:, 0] < LOWE_RATIO * distance[:, 1]
    return np.flatnonzero(good), order[good, 0]


def _pairwise_transforms(features: dict[int, tuple[np.ndarray, np.ndarray]]) -> list[tuple]:
    """(số điểm khớp, a, b, ma trận đưa b về a) cho mọi cặp lần lấy khớp đủ tốt."""
    edges, keys = [], sorted(features)
    for index, a in enumerate(keys):
        for b in keys[index + 1:]:
            in_b, in_a = _nearest(features[a][1], features[b][1])
            if len(in_b) < MIN_MATCHES:
                continue
            matrix, inliers = cv2.estimateAffinePartial2D(
                features[b][0][in_b], features[a][0][in_a], method=cv2.RANSAC,
                ransacReprojThreshold=8.0, maxIters=3000)
            if matrix is None or inliers.sum() < MIN_INLIERS:
                continue
            if abs(1 - np.hypot(*matrix[0, :2])) <= MAX_SCALE_CHANGE:
                edges.append((int(inliers.sum()), a, b, np.vstack([matrix, [0, 0, 1]])))
    return edges


def align_finger(item: tuple[str, dict[int, bytes]]) -> Aligned:
    """Đưa các lần lấy của một ngón về khung của lần đầu, theo cây khung khớp nhiều điểm nhất."""
    finger, raw = item
    cv2.setNumThreads(1)
    images = {k: cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) for k, data in raw.items()}
    regions = {k: ridge_region(image) for k, image in images.items()}
    sift, features = cv2.SIFT_create(contrastThreshold=0.02), {}
    for k, image in images.items():
        points, vectors = sift.detectAndCompute(cv2.GaussianBlur(image, (0, 0), 1.0), regions[k])
        if vectors is not None and len(points) > 10:
            length = np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
            features[k] = np.float32([p.pt for p in points]) + PAD, vectors / length
    if not features:
        return {}
    edges, to_first = _pairwise_transforms(features), {min(features): np.eye(3)}
    while reachable := [e for e in edges if (e[1] in to_first) != (e[2] in to_first)]:
        _, a, b, matrix = max(reachable, key=lambda edge: edge[0])
        if a in to_first:
            to_first[b] = to_first[a] @ matrix
        else:
            to_first[a] = to_first[b] @ np.linalg.inv(matrix)
    aligned = {}
    for k, matrix in to_first.items():
        padded = np.pad(images[k], PAD, constant_values=255)
        size = padded.shape[::-1]
        region = cv2.warpAffine(np.pad(regions[k], PAD), matrix[:2], size, flags=cv2.INTER_NEAREST)
        centers = cv2.erode(region, np.ones((MASK_EROSION, MASK_EROSION), np.uint8), borderValue=0)
        aligned[f"{finger}_{k}"] = (cv2.warpAffine(padded, matrix[:2], size, borderValue=255), centers > 0)
    return aligned


_images: Aligned  # đặt trong từng tiến trình


def _start(prefix: str, names: list[str]) -> None:
    global _images
    images, centers = (np.load(f"{prefix}_{part}.npy", mmap_mode="r") for part in ("image", "center"))
    _images = {name: (images[i], centers[i]) for i, name in enumerate(names)}
    cv2.setNumThreads(1)


def cut_finger(finger: str, seed: int) -> list[tuple[bytes, bytes, str]]:
    """Các cặp genuine của một ngón, mỗi cặp kèm một impostor dùng chung ảnh thứ nhất."""
    sys.path.insert(0, str(MAKE_DATA))
    import generate_patch as authors

    random.seed(seed * 1000 + int(finger))
    np.random.seed(seed * 1000 + int(finger))
    names = sorted(_images, key=lambda name: tuple(map(int, name.split("_"))))

    def turn() -> int:
        return random.randint(-180, 180)

    def cut(name: str, info: np.ndarray) -> bytes:
        patch = authors.cut_patch(_images[name][0].astype(np.float32), info, PATCH_SIZE)
        return cv2.imencode(".png", np.uint8(np.clip(np.rint(patch), 0, 255)))[1].tobytes()

    pairs, own = [], [name for name in names if name.split("_")[0] == finger]
    for first, second in ((a, b) for a in own for b in own if a != b):
        common = _images[first][1] * _images[second][1]
        if common.sum() < 100:
            continue
        try:
            center1, center2 = authors.generate_pos(common, ring_r=random.randint(0, 100))
        except (ValueError, IndexError):  # mã tác giả không tìm được vị trí trong vùng chung
            continue
        info1, info2 = np.array([*center1, turn()]), np.array([*center2, turn()])
        while True:
            other = random.choice(names)
            if other.split("_")[0] != finger and _images[other][1].any():
                break
        info3 = np.array([*authors.generate_pos_single(_images[other][1]), turn()])
        for name, info, label in ((second, info2, 1), (other, info3, 0)):
            text = "\n".join(" ".join(f"{value:.4f}" for value in row) for row in (info1, info))
            pairs.append((cut(first, info1), cut(name, info), f"{text}\n{label}\n"))
    return pairs


def cut_database(archive: Path, db: str, output: Path, seed: int, workers: int) -> None:
    with ZipFile(archive) as source:
        fingers = find_images(source, db)
    with Pool(workers) as pool:
        aligned = {name: value for part in pool.imap(align_finger, sorted(fingers.items()))
                   for name, value in part.items()}
    print(f"{db}: căn được {len(aligned)}/{sum(map(len, fingers.values()))} ảnh")
    output.parent.mkdir(parents=True, exist_ok=True)
    prefix, names = str(output.with_suffix("")), list(aligned)
    # Các tiến trình đọc chung ảnh từ tệp tạm thay vì mỗi tiến trình một bản.
    temporary = [Path(f"{prefix}_{part}.npy") for part in ("image", "center")]
    try:
        for index, path in enumerate(temporary):
            np.save(path, np.stack([aligned[name][index] for name in names]))
        with Pool(workers, _start, (prefix, names)) as pool:
            parts = pool.map(partial(cut_finger, seed=seed), sorted(fingers, key=int), chunksize=1)
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
    pairs = [(finger, *pair) for finger, part in zip(sorted(fingers, key=int), parts) for pair in part]
    with ZipFile(output, "w") as target:
        for i, (finger, first, second, info) in enumerate(pairs):
            target.writestr(f"{db}/img/{i}_1.png", first)
            target.writestr(f"{db}/img/{i}_2.png", second)
            target.writestr(f"{db}/info/{i}.txt", f"{db} seed={seed} finger={finger}\n{i}_1.png\n{i}_2.png\n{info}")
    print(f"{db}: {len(pairs)} cặp, một nửa là genuine")


def score_database(db: str, images: Path, output: Path, device: str | None, batch_size: int) -> None:
    """Chạy JIPNet hai chiều, ghi cùng định dạng với two_way_scores."""
    from src.experiments.ridge_scores import open_images
    from src.experiments.two_way_scores import COLUMNS
    from src.improvements.symmetric import predict_two_way
    from src.models import load_model

    read = open_images(images)
    with ZipFile(images) as archive:
        count = sum(name.endswith(".txt") for name in archive.namelist())
    bundle = load_model("JIPNet", device=device)
    output.parent.mkdir(parents=True, exist_ok=True)

    def patch(name: str) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(read(name), np.uint8), cv2.IMREAD_UNCHANGED)

    partial_output = output.with_suffix(".partial")
    with partial_output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for start in range(0, count, batch_size):
            ids = range(start, min(start + batch_size, count))
            first, second = (np.stack([patch(f"img/{i}_{side}.png") for i in ids]) for side in (1, 2))
            scores = predict_two_way(bundle, first, second)
            for k, i in enumerate(ids):
                label = read(f"info/{i}.txt").decode("utf-8").split("\n")[5].strip()
                values = scores.p_ab[k], scores.p_ba[k], *scores.pose_ab[k], *scores.pose_ba[k]
                writer.writerow((db, i, label, *(f"{value:.7g}" for value in values)))
    # Chỉ có tên chính thức khi mọi cặp đã được chấm.
    partial_output.replace(output)
    print(f"{db}: đã chấm {count} cặp")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cut = commands.add_parser("cut", help="Cắt bộ cặp mảnh từ ảnh FVC gốc.")
    cut.add_argument("--archive", type=Path, required=True)
    cut.add_argument("--seed", type=int, default=7)
    cut.add_argument("--workers", type=int, default=2)
    score = commands.add_parser("score", help="Chạy JIPNet hai chiều trên bộ đã cắt.")
    score.add_argument("--images", type=Path, required=True)
    score.add_argument("--device")
    score.add_argument("--batch-size", type=int, default=64)
    for command in (cut, score):
        command.add_argument("--db", required=True)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    try:
        if args.command == "cut":
            cut_database(args.archive, args.db, args.out, args.seed, args.workers)
        else:
            score_database(args.db, args.images, args.out, args.device, args.batch_size)
    except (ValueError, OSError, RuntimeError, KeyError, BadZipFile) as error:
        print(f"Lỗi bộ kiểm chứng: {error}", file=sys.stderr)
        return 1
    print(f"Đã lưu {args.out}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
