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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.models import (
    ALIGNNET_FILE,
    CKPT_FILES,
    DEFAULT_CONFIG_PATH,
    MODEL_NAMES,
    REPO_ROOT,
    RIDGENET_FILE,
    ModelBundle,
    load_model,
    read_yaml,
)
from src.pairs import PatchPair, count_pairs, read_pairs_csv
from src.utils.seed import set_seed


AKAZE_FALLBACK_SCORE = -1000.0
_ORIGINAL_LOAD_MODEL = load_model
VALID_ORDERS = ("as_is", "swapped", "both")
VALID_APPLY_TO = ("both", "img1", "img2")
ALLOWED_EXP_KEYS = frozenset({
    "id", "type", "status", "owner", "question", "seed",
    "models", "data", "input", "threshold", "metrics",
    "far_levels", "plots", "output_dir", "paper_reference",
    "expected", "analysis", "strata",
})
ALLOWED_DATA_KEYS = frozenset({"databases", "pairs_dir", "sample", "labels"})
ALLOWED_INPUT_KEYS = frozenset({"patch_size", "order", "perturbation"})


class AkazeMatchError(ValueError):
    """Cặp ảnh không đủ đặc trưng hoặc đối sánh để A-KAZE căn chỉnh."""


@dataclass(frozen=True)
class EvalVariant:
    """Một biến thể đầu vào áp lên mỗi cặp ảnh."""

    name: str | None = None
    swap: bool = False
    crop_size: int | None = None
    crop_apply_to: str = "both"


@dataclass(frozen=True)
class EvalPlan:
    """Kế hoạch đánh giá đã hợp nhất từ configs/default.yaml, E*.yaml và CLI."""

    models: list[str]
    databases: list[str]
    sample: bool
    seed: int
    patch_size: int
    data_dir: Path
    pairs_dir: Path
    output_dir: Path
    variants: list[EvalVariant]
    labels_filter: tuple[int, ...] | None
    exp_id: str | None
    exp_path: Path | None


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


def apply_center_crop_pad(image: np.ndarray, crop_size: int) -> np.ndarray:
    """Giữ phần giữa crop_size x crop_size, đệm viền trắng (255) về kích thước gốc.

    Nền ảnh vân tay gốc là 255 nên sau bước đảo cường độ (255 - I) / 255 của JIPNet,
    vùng đệm có giá trị 0.0 (khớp make_data/generate_patch.py).
    """
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Cần ảnh xám 2D kiểu uint8 để center_crop_pad.")
    h, w = image.shape
    if isinstance(crop_size, bool) or not isinstance(crop_size, int) or not 1 <= crop_size <= min(h, w):
        raise ValueError(f"crop_size phải là số nguyên trong [1, {min(h, w)}]: {crop_size}")
    if crop_size == h == w:
        return image
    top = (h - crop_size) // 2
    left = (w - crop_size) // 2
    out = np.full_like(image, 255)
    out[top:top + crop_size, left:left + crop_size] = image[top:top + crop_size, left:left + crop_size]
    return out


def _resolve_repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _build_variants(input_cfg: dict[str, Any], patch_size: int) -> list[EvalVariant]:
    order = input_cfg.get("order", "as_is")
    if order not in VALID_ORDERS:
        raise ValueError(f"input.order không hợp lệ: {order!r}. Chọn một trong {VALID_ORDERS}.")
    if order == "as_is":
        order_options: list[tuple[str | None, bool]] = [(None, False)]
    elif order == "swapped":
        order_options = [("order=swapped", True)]
    else:
        order_options = [("order=as_is", False), ("order=swapped", True)]

    perturbation = input_cfg.get("perturbation")
    if perturbation is None:
        perturb_options: list[tuple[str | None, int | None, str]] = [(None, None, "both")]
    elif isinstance(perturbation, dict) and perturbation.get("type") == "center_crop_pad":
        crop_sizes = perturbation.get("crop_sizes")
        if not isinstance(crop_sizes, list) or not crop_sizes:
            raise ValueError("input.perturbation.crop_sizes phải là danh sách không rỗng.")
        if any(isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= patch_size for k in crop_sizes):
            raise ValueError(f"input.perturbation.crop_sizes phải là số nguyên trong [1, {patch_size}].")
        if len(set(crop_sizes)) != len(crop_sizes):
            raise ValueError("input.perturbation.crop_sizes chứa giá trị lặp.")
        apply_to = perturbation.get("apply_to", "both")
        if apply_to not in VALID_APPLY_TO:
            raise ValueError(
                f"input.perturbation.apply_to không hợp lệ: {apply_to!r}. Chọn một trong {VALID_APPLY_TO}."
            )
        perturb_options = [(f"patch={k}", k, apply_to) for k in crop_sizes]
    else:
        kind = perturbation.get("type") if isinstance(perturbation, dict) else perturbation
        raise ValueError(f"Chưa hỗ trợ input.perturbation: {kind!r}.")

    variants: list[EvalVariant] = []
    for order_tag, swap in order_options:
        for perturb_tag, crop_size, apply_to in perturb_options:
            parts = [tag for tag in (order_tag, perturb_tag) if tag is not None]
            name = ";".join(parts) if parts else None
            variants.append(EvalVariant(name=name, swap=swap, crop_size=crop_size, crop_apply_to=apply_to))
    return variants


def _parse_labels_filter(raw: Any) -> tuple[int, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        raise ValueError("data.labels phải là danh sách không rỗng chỉ gồm 0 hoặc 1.")
    if any(isinstance(v, bool) or v not in (0, 1) for v in raw):
        raise ValueError("data.labels chỉ nhận các giá trị 0 hoặc 1.")
    return tuple(sorted(set(raw)))


def build_eval_plan(args: argparse.Namespace, cfg: dict[str, Any], started: datetime) -> EvalPlan:
    """Hợp nhất cấu hình chung, cấu hình thí nghiệm (--exp) và tham số ghi đè từ CLI."""
    exp: dict[str, Any] | None = None
    exp_path: Path | None = args.exp
    if exp_path is not None:
        if not exp_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy cấu hình thí nghiệm: {exp_path}")
        loaded = read_yaml(exp_path)
        if not isinstance(loaded, dict):
            raise ValueError(f"{exp_path}: cấu hình thí nghiệm phải là ánh xạ YAML.")
        exp = loaded

    exp_data = (exp.get("data") or {}) if exp is not None else {}
    if not isinstance(exp_data, dict):
        raise ValueError("Khóa data trong cấu hình thí nghiệm phải là ánh xạ.")

    if exp is not None:
        unsupported_top = sorted(set(exp) - ALLOWED_EXP_KEYS)
        if unsupported_top:
            hints = []
            if "pose" in unsupported_top:
                hints.append("E2 cần xuất tư thế — dùng lại two_way.csv từ src.experiments.two_way_scores hoặc script riêng")
            if "variants" in unsupported_top or "timing" in unsupported_top:
                hints.append("E9 cần script đo độ trễ/bộ nhớ và lượng tử hóa riêng")
            suffix = f" ({'; '.join(hints)})" if hints else ""
            raise ValueError(
                f"{exp_path}: khóa chưa được run_eval hỗ trợ: {', '.join(unsupported_top)}{suffix}."
            )
        unsupported_data = sorted(set(exp_data) - ALLOWED_DATA_KEYS)
        if unsupported_data:
            raise ValueError(
                f"{exp_path}: khóa data chưa được run_eval hỗ trợ: {', '.join(unsupported_data)}."
            )
        raw_input = exp.get("input")
        if raw_input is not None:
            if not isinstance(raw_input, dict):
                raise ValueError("Khóa input trong cấu hình thí nghiệm phải là ánh xạ.")
            unsupported_input = sorted(set(raw_input) - ALLOWED_INPUT_KEYS)
            if unsupported_input:
                raise ValueError(
                    f"{exp_path}: khóa input chưa được run_eval hỗ trợ: {', '.join(unsupported_input)}."
                )

    # Danh sách mô hình: CLI ghi đè cấu hình thí nghiệm.
    if args.model is not None:
        models = list(args.model)
    elif exp is not None and exp.get("models") is not None:
        raw_models = exp["models"]
        if not isinstance(raw_models, list) or not raw_models:
            raise ValueError("models trong cấu hình thí nghiệm phải là danh sách không rỗng.")
        models = list(raw_models)
    else:
        models = ["JIPNet"]
    unknown_models = [name for name in models if name not in MODEL_NAMES]
    if unknown_models:
        raise ValueError(f"Mô hình không hợp lệ: {', '.join(map(str, unknown_models))}. Chọn trong {MODEL_NAMES}.")
    if len(set(models)) != len(models):
        raise ValueError("Mỗi mô hình chỉ được chọn một lần.")

    # Danh sách cơ sở dữ liệu: CLI ghi đè cấu hình thí nghiệm.
    if args.db is not None:
        databases = list(args.db)
    elif exp is not None:
        raw_dbs = exp_data.get("databases")
        if not isinstance(raw_dbs, list) or not raw_dbs:
            raise ValueError(
                f"{exp_path}: thiếu khóa data.databases (run_eval chỉ chạy trực tiếp với CSV cặp cắt sẵn)."
            )
        databases = list(raw_dbs)
    else:
        raise ValueError("Cần truyền --db hoặc --exp có khóa data.databases.")
    if len(set(databases)) != len(databases):
        raise ValueError("Mỗi cơ sở dữ liệu chỉ được chọn một lần.")

    protocol = cfg["protocol"]
    for db in databases:
        if db not in protocol["databases"]:
            raise ValueError(f"Chưa cấu hình cơ sở dữ liệu {db}.")

    if args.sample is not None:
        sample = bool(args.sample)
    elif exp is not None:
        sample = bool(exp_data.get("sample", False))
    else:
        sample = False

    seed = exp.get("seed", cfg["seed"]) if exp is not None else cfg["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed phải là số nguyên: {seed!r}")

    input_cfg = dict(cfg.get("input") or {})
    if exp is not None and exp.get("input") is not None:
        if not isinstance(exp["input"], dict):
            raise ValueError("Khóa input trong cấu hình thí nghiệm phải là ánh xạ.")
        input_cfg.update(exp["input"])
    patch_size = input_cfg.get("patch_size", 160)
    if patch_size != 160:
        raise ValueError("Giao thức cặp FVC2002 hiện dùng ảnh 160x160.")
    variants = _build_variants(input_cfg, patch_size)
    labels_filter = _parse_labels_filter(exp_data.get("labels")) if exp is not None else None

    if args.data_dir is not None:
        data_dir = args.data_dir
        pairs_dir = data_dir / "pairs"
    else:
        data_dir = _resolve_repo_path(cfg["paths"]["data_dir"])
        pairs_dir = (
            _resolve_repo_path(exp_data["pairs_dir"])
            if exp is not None and exp_data.get("pairs_dir")
            else data_dir / "pairs"
        )

    timestamp = started.strftime("%Y%m%dT%H%M%S%fZ")
    model_tag = models[0] if len(models) == 1 else "multi"
    if args.out_dir is not None:
        output_dir = args.out_dir
    elif exp is not None and exp.get("output_dir"):
        output_dir = _resolve_repo_path(exp["output_dir"]) / "raw" / f"{model_tag}_{timestamp}"
    else:
        output_dir = _resolve_repo_path(cfg["paths"]["results_dir"]) / model_tag / timestamp / "raw"

    exp_id = str(exp["id"]) if exp is not None and exp.get("id") is not None else None
    return EvalPlan(
        models=models,
        databases=databases,
        sample=sample,
        seed=seed,
        patch_size=patch_size,
        data_dir=data_dir,
        pairs_dir=pairs_dir,
        output_dir=output_dir,
        variants=variants,
        labels_filter=labels_filter,
        exp_id=exp_id,
        exp_path=exp_path,
    )


def _apply_variant(img1: np.ndarray, img2: np.ndarray, variant: EvalVariant) -> tuple[np.ndarray, np.ndarray]:
    if variant.crop_size is not None:
        if variant.crop_apply_to in ("both", "img1"):
            img1 = apply_center_crop_pad(img1, variant.crop_size)
        if variant.crop_apply_to in ("both", "img2"):
            img2 = apply_center_crop_pad(img2, variant.crop_size)
    if variant.swap:
        return img2, img1
    return img1, img2


def _validate_pairs(db: str, pairs: list[PatchPair]) -> None:
    seen = set()
    for pair in pairs:
        if pair.label not in (0, 1) or pair.pair_id in seen:
            raise ValueError(f"{db}/{pair.pair_id}: nhãn không hợp lệ hoặc mã cặp bị lặp.")
        seen.add(pair.pair_id)


def write_scores(
    bundle: ModelBundle,
    db: str,
    root: Path,
    pairs: list[PatchPair],
    writer,
    variants: list[EvalVariant] | None = None,
    has_variant_col: bool = False,
) -> list[int]:
    if variants is None:
        variants = [EvalVariant()]
    _validate_pairs(db, pairs)
    fallback_pair_ids: list[int] = []
    for pair in pairs:
        try:
            raw_first = read_patch(root, pair.img1, bundle.patch_size)
            raw_second = read_patch(root, pair.img2, bundle.patch_size)
            for variant in variants:
                first, second = _apply_variant(raw_first, raw_second, variant)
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
                row: tuple[Any, ...] = (pair.pair_id, db, bundle.name, pair.label, score)
                if has_variant_col:
                    row = (*row, variant.name or "")
                writer.writerow(row)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            raise ValueError(f"{bundle.name} {db}/{pair.pair_id}: {error}") from error
    return fallback_pair_ids


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT.resolve()):
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    return str(path)


def check_model_files(models: list[str], config_path: Path) -> None:
    """Kiểm tra đủ tệp trọng số và cấu hình kiến trúc của mọi mô hình trước khi chạy."""
    settings = read_yaml(config_path)
    ckpt_dir = _resolve_repo_path(settings["paths"]["ckpt_dir"])
    model_entries = settings.get("models") or {}
    missing: list[str] = []

    for name in models:
        if name == "AKAZE":
            continue
        entry = model_entries.get(name, {}) if isinstance(model_entries, dict) else {}
        required: list[Path] = [_resolve_repo_path(entry.get("ckpt", ckpt_dir / CKPT_FILES[name]))]
        if name in ("JIPNet", "PFVNet"):
            required.append(_resolve_repo_path(entry.get("config", ckpt_dir / name / "config.yaml")))
        if name != "JIPNet":
            required.append(ckpt_dir / ALIGNNET_FILE)
            required.append(ckpt_dir / RIDGENET_FILE)
        model_missing = [str(p) for p in required if not p.is_file()]
        if model_missing:
            missing.append(f"{name}: {', '.join(model_missing)}")

    if missing:
        raise FileNotFoundError(
            "Thiếu tệp trọng số/cấu hình trước khi chạy: "
            + " | ".join(missing)
            + ". Xem scripts/download.py --what ckpt."
        )


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _build_datasets_meta(
    manifests: dict[str, tuple[Path, Path]],
    loaded_pairs: dict[str, list[PatchPair]],
    total_counts: dict[str, int],
    labels_filter: tuple[int, ...] | None,
    akaze_fallbacks: dict[str, list[int]],
) -> dict[str, dict[str, Any]]:
    datasets_meta: dict[str, dict[str, Any]] = {}
    for db, (_, path) in manifests.items():
        dataset_meta: dict[str, Any] = {
            **count_pairs(loaded_pairs[db]),
            "pairs_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        if labels_filter is not None:
            dataset_meta["n_pairs_total"] = total_counts[db]
        if db in akaze_fallbacks:
            fallback_ids = akaze_fallbacks[db]
            dataset_meta["fallback_score"] = AKAZE_FALLBACK_SCORE
            dataset_meta["fallback_count"] = len(fallback_ids)
            dataset_meta["fallback_pair_ids"] = fallback_ids
        datasets_meta[db] = dataset_meta
    return datasets_meta


def _merge_model_csvs(per_model_files: dict[str, Path], header: list[str], destination: Path) -> None:
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as out_stream:
        writer = csv.writer(out_stream)
        writer.writerow(header)
        for csv_path in per_model_files.values():
            with csv_path.open(encoding="utf-8", newline="") as in_stream:
                reader = csv.reader(in_stream)
                next(reader, None)  # bỏ dòng tiêu đề của từng tệp con
                writer.writerows(reader)
    tmp_path.replace(destination)


def run(args: argparse.Namespace) -> Path:
    cfg = read_yaml(args.config)
    protocol = cfg["protocol"]
    started = datetime.now(timezone.utc)
    plan = build_eval_plan(args, cfg, started)

    set_seed(plan.seed)
    cv2.setRNGSeed(plan.seed if plan.seed < 2**31 else plan.seed - 2**32)

    if plan.output_dir.exists():
        raise FileExistsError(f"Thư mục đã tồn tại: {plan.output_dir}. Hãy chọn --out-dir mới.")

    suffix = "_sample1" if plan.sample else ""
    manifests: dict[str, tuple[Path, Path]] = {}
    for db in plan.databases:
        folder = protocol["databases"][db] + suffix
        path = plan.pairs_dir / (folder + ".csv")
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu {path}. Hãy chạy python -m src.pairs trước.")
        manifests[db] = (plan.data_dir / folder, path)

    # Đọc và kiểm tra CSV trước khi nạp mô hình để lỗi lộ sớm.
    loaded_pairs: dict[str, list[PatchPair]] = {}
    total_counts: dict[str, int] = {}
    for db, (_, path) in manifests.items():
        all_pairs = read_pairs_csv(path)
        if not all_pairs:
            raise ValueError(f"{path}: danh sách cặp rỗng.")
        _validate_pairs(db, all_pairs)
        total_counts[db] = len(all_pairs)
        if plan.labels_filter is not None:
            filtered = [p for p in all_pairs if p.label in plan.labels_filter]
            if not filtered:
                raise ValueError(f"{path}: không còn cặp nào sau khi lọc data.labels={list(plan.labels_filter)}.")
            loaded_pairs[db] = filtered
        else:
            loaded_pairs[db] = all_pairs

    # Kiểm tra đủ trọng số của mọi mô hình trước khi chạy để tránh mất thời gian vô ích.
    if load_model is _ORIGINAL_LOAD_MODEL:
        check_model_files(plan.models, args.config)

    has_variants = any(v.name is not None for v in plan.variants)
    header = ["pair_id", "db", "model", "label", "score"]
    if has_variants:
        header.append("variant")

    start = time.perf_counter()
    devices: dict[str, str] = {}
    akaze_fallbacks: dict[str, list[int]] = {}
    metadata: dict[str, Any] = {
        "model": plan.models[0] if len(plan.models) == 1 else plan.models,
        "models": plan.models,
        "seed": plan.seed,
        "sample": plan.sample,
        "batch_size": 1,
        "patch_size": plan.patch_size,
        "started_utc": started.isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "datasets": {},
    }
    if plan.exp_path is not None:
        metadata["experiment_id"] = plan.exp_id
        metadata["experiment_config"] = _display_path(plan.exp_path)
        metadata["experiment_config_sha256"] = hashlib.sha256(plan.exp_path.read_bytes()).hexdigest()
    if has_variants:
        metadata["variants"] = [v.name for v in plan.variants]
    if plan.labels_filter is not None:
        metadata["labels_filter"] = list(plan.labels_filter)

    plan.output_dir.parent.mkdir(parents=True, exist_ok=True)
    if len(plan.models) == 1:
        # Một mô hình: chỉ công bố thư mục khi mọi cặp đều có điểm hợp lệ.
        with tempfile.TemporaryDirectory(dir=plan.output_dir.parent) as scratch:
            staging = Path(scratch) / "raw"
            staging.mkdir()
            with (staging / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                bundle = load_model(plan.models[0], args.config, args.device)
                devices[bundle.name] = bundle.device
                for db, (root, _) in manifests.items():
                    pairs = loaded_pairs[db]
                    fallback_pair_ids = write_scores(
                        bundle, db, root, pairs, writer,
                        variants=plan.variants, has_variant_col=has_variants,
                    )
                    if bundle.name == "AKAZE":
                        akaze_fallbacks[db] = fallback_pair_ids
                    note = f" (fallback {len(fallback_pair_ids)} cặp)" if fallback_pair_ids else ""
                    print(f"{bundle.name} / {db}: {len(pairs)} cặp{note}.")

            metadata["datasets"] = _build_datasets_meta(
                manifests, loaded_pairs, total_counts, plan.labels_filter, akaze_fallbacks
            )
            metadata["device"] = devices[plan.models[0]]
            metadata["devices"] = devices
            metadata["status"] = "completed"
            metadata["completed_models"] = [plan.models[0]]
            metadata["elapsed_seconds"] = time.perf_counter() - start
            (staging / "run.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            staging.rename(plan.output_dir)
        return plan.output_dir / "scores.csv"

    # Nhiều mô hình: lưu kết quả riêng và cập nhật run.json ngay sau mỗi mô hình
    # để lỗi ở mô hình sau không làm mất điểm đã chạy xong.
    plan.output_dir.mkdir()
    completed_models: list[str] = []
    per_model_files: dict[str, Path] = {}
    for model_name in plan.models:
        model_csv = plan.output_dir / f"scores_{model_name}.csv"
        tmp_csv = plan.output_dir / f".scores_{model_name}.csv.tmp"
        try:
            with tmp_csv.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                bundle = load_model(model_name, args.config, args.device)
                devices[bundle.name] = bundle.device
                for db, (root, _) in manifests.items():
                    pairs = loaded_pairs[db]
                    fallback_pair_ids = write_scores(
                        bundle, db, root, pairs, writer,
                        variants=plan.variants, has_variant_col=has_variants,
                    )
                    if bundle.name == "AKAZE":
                        akaze_fallbacks[db] = fallback_pair_ids
                    note = f" (fallback {len(fallback_pair_ids)} cặp)" if fallback_pair_ids else ""
                    print(f"{bundle.name} / {db}: {len(pairs)} cặp{note}.")
            tmp_csv.replace(model_csv)
            completed_models.append(model_name)
            per_model_files[model_name] = model_csv
            metadata["datasets"] = _build_datasets_meta(
                manifests, loaded_pairs, total_counts, plan.labels_filter, akaze_fallbacks
            )
            metadata["device"] = devices
            metadata["devices"] = devices
            metadata["status"] = "partial"
            metadata["completed_models"] = list(completed_models)
            metadata["per_model_files"] = {name: path.name for name, path in per_model_files.items()}
            metadata["elapsed_seconds"] = time.perf_counter() - start
            _write_json_atomic(plan.output_dir / "run.json", metadata)
        except Exception as exc:
            tmp_csv.unlink(missing_ok=True)
            if not completed_models:
                plan.output_dir.rmdir()
                raise
            saved = ", ".join(completed_models)
            raise RuntimeError(
                f"Lỗi ở mô hình {model_name}: {exc}. "
                f"Đã lưu an toàn kết quả của [{saved}] tại {plan.output_dir}."
            ) from exc

    _merge_model_csvs(per_model_files, header, plan.output_dir / "scores.csv")
    metadata["status"] = "completed"
    metadata["elapsed_seconds"] = time.perf_counter() - start
    _write_json_atomic(plan.output_dir / "run.json", metadata)
    return plan.output_dir / "scores.csv"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, help="Tệp cấu hình thí nghiệm configs/experiments/E*.yaml.")
    parser.add_argument("--model", nargs="+", choices=MODEL_NAMES,
                        help="Một hoặc nhiều mô hình (ghi đè models trong --exp).")
    parser.add_argument("--db", nargs="+", help="Mã cơ sở dữ liệu đã xuất cặp (ghi đè data.databases trong --exp).")
    parser.add_argument("--sample", action=argparse.BooleanOptionalAction, default=None,
                        help="Bật/tắt bản mẫu _sample1 (ghi đè data.sample trong --exp).")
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
