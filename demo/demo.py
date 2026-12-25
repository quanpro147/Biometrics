"""Demo xác thực 1:1 và căn chỉnh tư thế một cặp ảnh vân tay một phần bằng JIPNet.

Khung demo cho video cuối kỳ (kịch bản: demo/SCRIPT.md). Chạy từ gốc repo:

    # một cặp trong tập cắt sẵn của tác giả (có nhãn và tư thế thật trong info/)
    python demo/demo.py --db DB1A --pair-id 12
    python demo/demo.py --db DB1A --sample --pair-id 12      # bản mẫu 4 000 cặp

    # hai ảnh bất kỳ (xám, sẽ được cắt giữa hoặc đệm về 160 × 160)
    python demo/demo.py --img1 a.png --img2 b.png

    # thêm --swap để chạy cả hai thứ tự: minh họa hạn chế 1, điểm đối xứng và độ bất định
    # tư thế của I1 (Pose-aware Decision Calibration, đề xuất ở báo cáo Seminar 1)
    python demo/demo.py --db DB1A --pair-id 12 --swap

Kết quả: in xác suất, quyết định theo ngưỡng và tư thế; ghi ảnh chồng sau căn chỉnh và
tệp JSON vào demo/outputs/ (bị .gitignore vì chứa ảnh vân tay, không đưa lên GitHub).

Tiền xử lý, chuẩn hóa tư thế và cách vẽ ảnh chồng phỏng theo third_party/JIPNet/inference.py;
tư thế thật tính như reverse_info trong third_party/JIPNet/data_loader.py
(Xiongjun Guan, giấy phép MIT). Cần TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 (README, mục 3).

TODO (cuối kỳ):
  * thay ngưỡng mặc định bằng ngưỡng EER chọn chéo từ results/E1_reproduce_fvc2002/;
  * điểm đối xứng: chuyển sang dùng src/improvements/symmetric.py khi I1 xong;
  * (tùy chọn) thêm baseline PFVNet để so sánh trên cùng cặp.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Ngưỡng tạm thời cho demo. Sẽ thay bằng ngưỡng chọn chéo của E1 (DB3A → DB1A).
DEFAULT_THRESHOLD = 0.5
PAD_WIDTH = 100  # lề khi vẽ ảnh chồng, như inference.py
DEFAULT_OUT_DIR = REPO_ROOT / "demo" / "outputs"


# ---------------------------------------------------------------- đọc ảnh và tiền xử lý
def read_gray(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    return img


def fit_to_size(img: np.ndarray, size: int) -> np.ndarray:
    """Cắt giữa nếu ảnh lớn hơn, đệm trắng (255) nếu nhỏ hơn, để được size × size.

    Đệm 255 vì sau bước đảo cường độ (255 - I) phần đệm trở thành 0, giống nền ảnh.
    """
    h, w = img.shape
    top, left = max(0, (h - size) // 2), max(0, (w - size) // 2)
    img = img[top:top + size, left:left + size]
    h, w = img.shape
    pad_h, pad_w = size - h, size - w
    if pad_h or pad_w:
        img = np.pad(
            img,
            ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
            mode="constant",
            constant_values=255,
        )
    return img


def to_tensor(img: np.ndarray, device: str):
    """(255 - I) / 255, thêm chiều batch và kênh: như inference.py của tác giả."""
    import torch

    arr = ((255.0 - img.astype(np.float32)) / 255.0)[np.newaxis, np.newaxis]
    return torch.from_numpy(arr).float().to(device)


# ---------------------------------------------------------------- tư thế
def norm_pose(pose: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Chuẩn hóa (cos, sin) về vector đơn vị; giữ nguyên (tx, ty). Như norm_pred."""
    pose = np.asarray(pose, dtype=np.float64).reshape(4)
    length = eps + np.hypot(pose[0], pose[1])
    return np.array([pose[0] / length, pose[1] / length, pose[2], pose[3]])


def pose_from_info(info1: tuple[float, float, float],
                   info2: tuple[float, float, float]) -> np.ndarray:
    """Tư thế thật [cos, sin, tx, ty] của ảnh 2 so với ảnh 1 từ (row, col, theta) trong info.

    Chép lại reverse_info và cách dựng align_target của load_dataset_train.__getitem__.
    """
    r = np.asarray(info2, dtype=np.float64) - np.asarray(info1, dtype=np.float64)
    r[2] = -r[2]
    y, x = r[0], r[1]
    theta = np.deg2rad(info1[2])
    row = -x * np.sin(theta) + y * np.cos(theta)
    col = x * np.cos(theta) + y * np.sin(theta)
    angle = np.deg2rad(r[2])
    return np.array([np.cos(angle), np.sin(angle), col, row])


def pose_summary(pose: np.ndarray) -> dict:
    return {
        "angle_deg": float(np.degrees(np.arctan2(pose[1], pose[0]))),
        "tx_px": float(pose[2]),
        "ty_px": float(pose[3]),
    }


def pose_error(pred: np.ndarray, true: np.ndarray) -> dict:
    d_angle = np.degrees(np.arctan2(pred[1], pred[0]) - np.arctan2(true[1], true[0]))
    d_angle = (d_angle + 180.0) % 360.0 - 180.0
    return {
        "rotation_error_deg": float(abs(d_angle)),
        "translation_error_px": float(np.hypot(pred[2] - true[2], pred[3] - true[3])),
    }


def pose_inconsistency(pose_ab: np.ndarray, pose_ba: np.ndarray) -> dict:
    """Độ bất định tư thế của I1: H(A→B) ghép với H(B→A) lệch khỏi phép đồng nhất bao nhiêu.

    Giả sử tư thế là phép cứng x' = R(θ) x + t quanh tâm ảnh. Ghép hai chiều cho góc
    θ_ab + θ_ba và độ dịch R(θ_ab) t_ba + t_ab; cả hai bằng 0 nếu hai tư thế nghịch đảo nhau.
    Sai lệch góc không phụ thuộc quy ước; quy ước dấu của độ dịch cần kiểm chứng cùng E2.
    """
    a_ab = np.arctan2(pose_ab[1], pose_ab[0])
    a_ba = np.arctan2(pose_ba[1], pose_ba[0])
    d_angle = (np.degrees(a_ab + a_ba) + 180.0) % 360.0 - 180.0
    rot_ab = np.array([[np.cos(a_ab), -np.sin(a_ab)], [np.sin(a_ab), np.cos(a_ab)]])
    d_shift = rot_ab @ np.asarray(pose_ba[2:4]) + np.asarray(pose_ab[2:4])
    return {"rotation_deg": float(abs(d_angle)), "translation_px": float(np.hypot(*d_shift))}


# ---------------------------------------------------------------- mô hình
def predict(model, img1: np.ndarray, img2: np.ndarray, device: str) -> tuple[float, np.ndarray]:
    """Trả về (xác suất cùng ngón, tư thế đã chuẩn hóa của ảnh 2 so với ảnh 1)."""
    import torch

    with torch.no_grad():
        cla_pred, align_pred = model([to_tensor(img1, device), to_tensor(img2, device)])
    # ClassificationHead/AlignHead gọi squeeze() nên batch 1 có thể mất chiều batch.
    prob = float(cla_pred.detach().cpu().numpy().reshape(-1)[0])
    pose = norm_pose(align_pred.detach().cpu().numpy().reshape(-1)[:4])
    return prob, pose


def overlay(img1: np.ndarray, img2: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Biến đổi ảnh 2 theo tư thế dự đoán rồi chồng lên ảnh 1 (đỏ: ảnh 1, xanh lam: ảnh 2).

    Phép biến đổi dùng AffinePatch của tác giả; inference.py trộn xám 50/50, ở đây tô màu
    để dễ thấy trong video.
    """
    import torch

    from src.models import _import_upstream, read_yaml

    jipnet_dir = (REPO_ROOT / read_yaml(REPO_ROOT / "configs" / "default.yaml")["paths"]["jipnet_dir"])
    affine = _import_upstream("models.utils", jipnet_dir.resolve()).AffinePatch()
    warped = affine(
        torch.tensor(np.float32(img2)[None, None] / 255.0),
        torch.tensor(pose[None], dtype=torch.float32),
        pad_width=PAD_WIDTH,
    ).squeeze().numpy()
    # grid_sample đệm 0 (màu đen); đổi vùng ngoài ảnh thành nền trắng.
    valid = affine(
        torch.ones((1, 1, *img2.shape)),
        torch.tensor(pose[None], dtype=torch.float32),
        pad_width=PAD_WIDTH,
    ).squeeze().numpy() > 0.5
    warped = np.where(valid, np.clip(warped * 255.0, 0, 255), 255).astype(np.uint8)
    base = np.pad(img1, PAD_WIDTH, mode="constant", constant_values=255)

    # Ảnh BGR: B = ảnh 1, R = ảnh 2, G = min của hai ảnh. Vân chỉ có ở ảnh 1 hiện đỏ,
    # chỉ có ở ảnh 2 hiện xanh lam, trùng nhau hiện đen, nền chung giữ trắng.
    return np.stack([base, np.minimum(base, warped), warped], axis=-1).astype(np.uint8)


# ---------------------------------------------------------------- đầu vào từ tập của tác giả
def load_pair_from_db(db: str, pair_id: int, sample: bool) -> dict:
    from src.pairs import load_config, read_info

    config = load_config()
    if db not in config["databases"]:
        raise ValueError(f"Không biết cơ sở dữ liệu '{db}'. Chọn một trong {list(config['databases'])}.")
    folder = config["databases"][db] + ("_sample1" if sample else "")
    db_dir = REPO_ROOT / "data" / folder
    info_path = db_dir / "info" / f"{pair_id}.txt"
    if not info_path.is_file():
        raise FileNotFoundError(
            f"Không có {info_path}. Tải dữ liệu bằng scripts/download.py --what fvc2002 (README, mục 4)."
        )
    pair = read_info(info_path)
    return {
        "img1": db_dir / "img" / pair.img1,
        "img2": db_dir / "img" / pair.img2,
        "label": pair.label,
        "true_pose": pose_from_info(pair.pose1, pair.pose2),
        "name": f"{db}_{pair_id}",
    }


# ---------------------------------------------------------------- chương trình chính
def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demo JIPNet trên một cặp ảnh vân tay một phần.")
    parser.add_argument("--db", help="Mã cơ sở dữ liệu cắt sẵn, ví dụ DB1A (dùng với --pair-id).")
    parser.add_argument("--pair-id", type=int, help="Mã cặp trong info/ của tác giả.")
    parser.add_argument("--sample", action="store_true", help="Dùng bản FVC2002 mẫu 4 000 cặp.")
    parser.add_argument("--img1", type=Path, help="Ảnh thứ nhất (ảnh đăng ký).")
    parser.add_argument("--img2", type=Path, help="Ảnh thứ hai (ảnh xác thực).")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"Ngưỡng chấp nhận p ≥ ngưỡng (mặc định {DEFAULT_THRESHOLD}, tạm thời).")
    parser.add_argument("--swap", action="store_true",
                        help="Chạy thêm thứ tự (ảnh 2, ảnh 1) và in điểm đối xứng.")
    parser.add_argument("--device", help="Ghi đè khóa device của configs/default.yaml, ví dụ cpu.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Thư mục ghi kết quả.")
    parser.add_argument("--no-image", action="store_true", help="Không ghi ảnh chồng.")
    args = parser.parse_args(argv)

    from_db = args.db is not None or args.pair_id is not None
    from_files = args.img1 is not None or args.img2 is not None
    if from_db == from_files:
        parser.error("Chọn đúng một nguồn: (--db và --pair-id) hoặc (--img1 và --img2).")
    if from_db and (args.db is None or args.pair_id is None):
        parser.error("Cần cả --db và --pair-id.")
    if from_files and (args.img1 is None or args.img2 is None):
        parser.error("Cần cả --img1 và --img2.")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("Ngưỡng phải thuộc [0, 1].")
    return args


def main(argv: list[str] | None = None) -> int:
    # Giữ dấu tiếng Việt khi Windows dùng bảng mã khác UTF-8 (kể cả khi gọi main() từ notebook).
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    try:
        result = run(args)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Lỗi khi chạy demo: {error}", file=sys.stderr)
        return 1
    print_result(result)
    return 0


def run(args: argparse.Namespace) -> dict:
    if args.db is not None:
        source = load_pair_from_db(args.db, args.pair_id, args.sample)
    else:
        source = {"img1": args.img1, "img2": args.img2, "label": None, "true_pose": None,
                  "name": f"{args.img1.stem}__{args.img2.stem}"}

    from src.models import load_model

    bundle = load_model("JIPNet", device=args.device)
    size = bundle.patch_size
    img1 = fit_to_size(read_gray(Path(source["img1"])), size)
    img2 = fit_to_size(read_gray(Path(source["img2"])), size)

    prob, pose = predict(bundle.matcher, img1, img2, bundle.device)
    result = {
        "pair": source["name"],
        "img1": str(source["img1"]),
        "img2": str(source["img2"]),
        "threshold": args.threshold,
        "probability": prob,
        "decision": "CHẤP NHẬN (cùng ngón)" if prob >= args.threshold else "TỪ CHỐI (khác ngón)",
        "pred_pose": pose_summary(pose),
    }
    if source["label"] is not None:
        result["label"] = "genuine" if source["label"] == 1 else "impostor"
        result["correct"] = (prob >= args.threshold) == (source["label"] == 1)
        if source["label"] == 1:  # impostor không có tư thế tương đối đúng
            result["true_pose"] = pose_summary(source["true_pose"])
            result["pose_error"] = pose_error(pose, source["true_pose"])

    if args.swap:
        prob_ba, pose_ba = predict(bundle.matcher, img2, img1, bundle.device)
        sym = (prob + prob_ba) / 2.0
        result["swap"] = {
            "probability_ba": prob_ba,
            "gap": abs(prob - prob_ba),
            "symmetric_mean": sym,
            "decision_symmetric": "CHẤP NHẬN" if sym >= args.threshold else "TỪ CHỐI",
            "pred_pose_ba": pose_summary(pose_ba),
            "pose_inconsistency": pose_inconsistency(pose, pose_ba),
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_image:
        import cv2

        image_path = args.out_dir / f"{source['name']}_overlay.png"
        cv2.imwrite(str(image_path), overlay(img1, img2, pose))
        result["overlay"] = str(image_path)
    with (args.out_dir / f"{source['name']}.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    return result


def print_result(result: dict) -> None:
    print(f"Cặp: {result['pair']}")
    if "label" in result:
        print(f"  Nhãn thật         : {result['label']}")
    print(f"  Xác suất cùng ngón: {result['probability']:.4f}  (ngưỡng {result['threshold']:.3f})")
    mark = ""
    if "correct" in result:
        mark = "  ✓ đúng" if result["correct"] else "  ✗ sai"
    print(f"  Quyết định        : {result['decision']}{mark}")
    p = result["pred_pose"]
    print(f"  Tư thế dự đoán    : góc {p['angle_deg']:7.1f}°, tx {p['tx_px']:6.1f} px, ty {p['ty_px']:6.1f} px")
    if "true_pose" in result:
        t, e = result["true_pose"], result["pose_error"]
        print(f"  Tư thế thật       : góc {t['angle_deg']:7.1f}°, tx {t['tx_px']:6.1f} px, ty {t['ty_px']:6.1f} px")
        print(f"  Sai số            : {e['rotation_error_deg']:.1f}°, {e['translation_error_px']:.1f} px")
    if "swap" in result:
        s = result["swap"]
        print(f"  Đảo thứ tự p(B,A) : {s['probability_ba']:.4f}  (lệch {s['gap']:.4f})")
        print(f"  Điểm đối xứng     : {s['symmetric_mean']:.4f} → {s['decision_symmetric']}")
        d = s["pose_inconsistency"]
        print(f"  Bất định tư thế   : {d['rotation_deg']:.1f}°, {d['translation_px']:.1f} px"
              "  (lớn → nên yêu cầu quét lại, I1)")
    if "overlay" in result:
        print(f"  Ảnh chồng         : {result['overlay']}")


if __name__ == "__main__":
    raise SystemExit(main())
