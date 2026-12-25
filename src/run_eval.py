"""Xuất điểm so khớp cho các cặp ảnh cắt sẵn do src.pairs lập."""

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.models import DEFAULT_CONFIG_PATH, MODEL_NAMES, REPO_ROOT, ModelBundle, load_model, read_yaml
from src.pairs import PatchPair, count_pairs, read_pairs_csv
from src.utils.seed import set_seed


AKAZE_FALLBACK_SCORE = -1000.0


class AkazeMatchError(ValueError):
    """Cặp ảnh không đủ đặc trưng hoặc đối sánh để A-KAZE căn chỉnh."""


def read_patch(root: Path, filename: str, size: int) -> np.ndarray:
    path = (root / filename).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Ảnh ngoài thư mục dữ liệu: {filename}")
    # imdecode đọc được cả đường dẫn Unicode trên Windows.
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
    if image is None or image.dtype != np.uint8 or image.shape != (size, size):
        raise ValueError(f"Cần ảnh xám 8 bit {size}x{size}: {filename}")
    return image


def _cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    denominator = (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-6)
    return ((a * b).sum(dim=1) / denominator).clamp(-1, 1)


def _baseline(bundle: ModelBundle, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    # load_model đăng ký gói other_models trỏ vào bản mã tác giả.
    from other_models.PFVNet.utils import AffinePatch, TransformAffinePred

    net = bundle.matcher
    if bundle.name == "DeepPrint":
        # Tác giả tính căn chỉnh để vẽ, nhưng dùng ảnh ban đầu để so khớp.
        pad = 285 - bundle.patch_size
        a, b = [net.get_embedding(F.pad(x, (0, pad, 0, pad)), True)[0] for x in (first, second)]
        return _cosine(a, b)

    enhanced = bundle.enhancer([first, second])
    pose = TransformAffinePred()(bundle.aligner(enhanced))
    warp = AffinePatch()
    if bundle.name == "PFVNet":
        features = torch.cat([enhanced[0], warp(enhanced[1], pose)], dim=1)
        return net(features)[0]

    if bundle.name == "DesNet":
        pad = (200 - bundle.patch_size) // 2
        inputs = [1 - first, warp(1 - second, pose)]
        a, b = [net.get_embedding(1 - 2 * F.pad(x, (pad,) * 4)) for x in inputs]
        return _cosine(a, b)
    if bundle.name == "AFRNet":
        pad = (224 - bundle.patch_size) // 2
        features = []
        for x in (first, warp(second, pose)):
            image = 2 * F.pad(x, (pad,) * 4) - 1
            features.append(torch.cat(net(image.repeat(1, 3, 1, 1)), dim=-1))
        a, b = features
        return 0.2 * _cosine(a[:, :384], b[:, :384]) + 0.8 * _cosine(a[:, 384:], b[:, 384:])
    raise ValueError(f"Thiếu cách so khớp cho {bundle.name}")


@torch.inference_mode()
def score_pair(bundle: ModelBundle, img1: np.ndarray, img2: np.ndarray) -> float:
    """Điểm lớn hơn ủng hộ cùng ngón. Giữ thứ tự ảnh như CSV của Khoa."""
    if bundle.name == "AKAZE":
        clahe = cv2.createCLAHE(clipLimit=5, tileGridSize=(32, 32))
        detector = cv2.AKAZE_create()
        kp1, des1 = detector.detectAndCompute(clahe.apply(img1), None)
        kp2, des2 = detector.detectAndCompute(clahe.apply(img2), None)
        if des1 is None or des2 is None:
            raise AkazeMatchError("AKAZE không tìm được đặc trưng ở một trong hai ảnh.")
        center = np.array([[bundle.patch_size // 2] * 2])
        # matchDes yêu cầu đủ 15 đối sánh sau lọc không gian.
        try:
            score, _ = bundle.matcher(kp1, kp2, des1, des2, bundle.patch_size, center)
        except (IndexError, cv2.error, AttributeError, TypeError) as exc:
            raise AkazeMatchError("AKAZE thiếu đối sánh hoặc không căn chỉnh được cặp.") from exc
        return float(score)

    inputs = [torch.as_tensor(img, device=bundle.device, dtype=torch.float32)[None, None]
              for img in (img1, img2)]
    if bundle.name == "JIPNet":
        # JIPNet.forward đã sigmoid. Pose chỉ phục vụ căn chỉnh.
        score, _ = bundle.matcher([(255.0 - image) / 255.0 for image in inputs])
    else:
        score = _baseline(bundle, inputs[0] / 255.0, inputs[1] / 255.0)
    return score.item()


def write_scores(bundle: ModelBundle, db: str, root: Path, pairs: list[PatchPair], writer) -> list[int]:
    seen = set()
    fallback_pair_ids: list[int] = []
    for pair in pairs:
        if pair.label not in (0, 1) or pair.pair_id in seen:
            raise ValueError(f"{db}/{pair.pair_id}: nhãn không hợp lệ hoặc mã cặp bị lặp.")
        seen.add(pair.pair_id)
        try:
            first = read_patch(root, pair.img1, bundle.patch_size)
            second = read_patch(root, pair.img2, bundle.patch_size)
            try:
                score = score_pair(bundle, first, second)
            except AkazeMatchError:
                if bundle.name != "AKAZE":
                    raise
                score = AKAZE_FALLBACK_SCORE
                fallback_pair_ids.append(pair.pair_id)
            if not math.isfinite(score):
                raise ValueError("Điểm không hữu hạn.")
            if bundle.name in ("JIPNet", "PFVNet") and not 0 <= score <= 1:
                raise ValueError("Điểm sigmoid ngoài [0, 1].")
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            raise ValueError(f"{bundle.name} {db}/{pair.pair_id}: {error}") from error
        writer.writerow((db, pair.pair_id, pair.label, score))
    return fallback_pair_ids


def run(args: argparse.Namespace) -> Path:
    cfg = read_yaml(args.config)
    protocol = cfg["protocol"]
    seed = cfg["seed"]
    if len(set(args.db)) != len(args.db):
        raise ValueError("Mỗi cơ sở dữ liệu chỉ được chọn một lần.")
    if cfg["input"]["patch_size"] != 160:
        raise ValueError("Giao thức cặp FVC2002 hiện dùng ảnh 160x160.")
    set_seed(seed)
    cv2.setRNGSeed(seed if seed < 2**31 else seed - 2**32)
    data_dir = args.data_dir or REPO_ROOT / cfg["paths"]["data_dir"]
    suffix = "_sample1" if args.sample else ""
    started = datetime.now(timezone.utc)
    output = args.out_dir or (REPO_ROOT / cfg["paths"]["results_dir"] / args.model
                              / started.strftime("%Y%m%dT%H%M%S%fZ") / "raw")
    if output.exists():
        raise FileExistsError(f"Thư mục đã tồn tại: {output}. Hãy chọn --out-dir mới.")
    manifests = {}
    for db in args.db:
        if db not in protocol["databases"]:
            raise ValueError(f"Chưa cấu hình cơ sở dữ liệu {db}.")
        folder = protocol["databases"][db] + suffix
        path = data_dir / "pairs" / (folder + ".csv")
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu {path}. Hãy chạy python -m src.pairs trước.")
        manifests[db] = (data_dir / folder, path)

    start = time.perf_counter()
    bundle = load_model(args.model, args.config, args.device)
    metadata = {
        "model": bundle.name, "seed": seed, "device": bundle.device, "sample": args.sample,
        "batch_size": 1, "patch_size": bundle.patch_size, "started_utc": started.isoformat(),
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "numpy": np.__version__, "opencv": cv2.__version__,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(), "datasets": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Chỉ công bố thư mục khi mọi cặp đều có điểm hợp lệ.
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch) / "raw"
        staging.mkdir()
        with (staging / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["db", "pair_id", "label", "score"])
            for db, (root, path) in manifests.items():
                pairs = read_pairs_csv(path)
                if not pairs:
                    raise ValueError(f"{path}: danh sách cặp rỗng.")
                fallback_pair_ids = write_scores(bundle, db, root, pairs, writer)
                dataset_meta = {
                    **count_pairs(pairs), "pairs_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
                }
                if bundle.name == "AKAZE":
                    dataset_meta["fallback_score"] = AKAZE_FALLBACK_SCORE
                    dataset_meta["fallback_count"] = len(fallback_pair_ids)
                    dataset_meta["fallback_pair_ids"] = fallback_pair_ids
                metadata["datasets"][db] = dataset_meta
                note = f" (fallback {len(fallback_pair_ids)} cặp)" if fallback_pair_ids else ""
                print(f"{db}: {len(pairs)} cặp{note}.")
        metadata["elapsed_seconds"] = time.perf_counter() - start
        (staging / "run.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        staging.rename(output)
    return output / "scores.csv"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="JIPNet")
    parser.add_argument("--db", nargs="+", required=True, help="Mã cơ sở dữ liệu đã xuất cặp.")
    parser.add_argument("--sample", action="store_true", help="Đọc CSV và ảnh bản mẫu.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, help="Thư mục mới để lưu scores.csv và run.json.")
    parser.add_argument("--device", help="Ví dụ cpu hoặc cuda:0.")
    args = parser.parse_args(argv)
    try:
        output = run(args)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        print(f"Lỗi đánh giá: {exc}", file=sys.stderr)
        return 1
    print(f"Đã lưu {output}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
