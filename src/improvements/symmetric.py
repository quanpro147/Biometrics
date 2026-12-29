"""Cải tiến I1: điểm đối xứng và hiệu chỉnh quyết định theo độ tin cậy của tư thế.

JIPNet cho p(A, B) khác p(B, A) vì cross-attention chạy tuần tự (hạn chế 1). I1 chạy mạng
hai chiều, không huấn luyện lại, rồi:
  * gộp hai xác suất thành một điểm không phụ thuộc thứ tự (sym_mean, sym_min);
  * đo độ bất định tư thế bằng mức lệch giữa H(A→B) và nghịch đảo của H(B→A) (pose_gap);
  * dùng độ lệch đó để giảm điểm (sym_mean_pose) hoặc yêu cầu quét lại (needs_rescan).
Tên biến thể và tham số theo configs/experiments/I1_symmetric_score.yaml.

Cách dùng (từ gốc repo):
    from src.improvements import symmetric
    scores = symmetric.predict_two_way(load_model("JIPNet"), img1, img2)
    variants = symmetric.score_variants(scores, tau_rotation_deg=10, tau_translation_px=10)
    rescan = symmetric.needs_rescan(scores, max_rotation_deg=20, max_translation_px=20)

Mọi hàm tính điểm nhận cả tập cặp một lúc, nên ablation dùng lại được điểm hai chiều của E3.
Module này không chọn tham số: τ và ngưỡng phải chọn trên cơ sở dữ liệu còn lại.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from src.models import ModelBundle


@dataclass(frozen=True)
class TwoWayScores:
    """Kết quả chạy JIPNet theo cả hai thứ tự trên n cặp.

    p_ab, p_ba: xác suất cùng ngón, dạng (n,).
    pose_ab, pose_ba: tư thế [cos, sin, tx, ty] dạng (n, 4), theo quy ước reverse_info của
    tác giả; (cos, sin) không cần chuẩn hóa. pose_ab là tư thế của B so với A.
    """

    p_ab: np.ndarray
    p_ba: np.ndarray
    pose_ab: np.ndarray
    pose_ba: np.ndarray

    def __post_init__(self) -> None:
        for name in ("p_ab", "p_ba", "pose_ab", "pose_ba"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.float64))
        n = self.p_ab.size
        if self.p_ab.shape != (n,) or self.p_ba.shape != (n,):
            raise ValueError("p_ab và p_ba phải là hai mảng một chiều cùng số cặp.")
        if self.pose_ab.shape != (n, 4) or self.pose_ba.shape != (n, 4):
            raise ValueError(f"Tư thế phải có dạng ({n}, 4), gồm cos, sin, tx, ty.")
        for probability in (self.p_ab, self.p_ba):
            # So sánh theo chiều này để NaN cũng bị loại.
            if not np.all((probability >= 0) & (probability <= 1)):
                raise ValueError("Xác suất phải hữu hạn và thuộc [0, 1].")
        if not (np.isfinite(self.pose_ab).all() and np.isfinite(self.pose_ba).all()):
            raise ValueError("Tư thế phải hữu hạn.")


def _composed_shift(pose_first: np.ndarray, pose_second: np.ndarray) -> np.ndarray:
    """Độ dài R(-θ₁)·t₂ + t₁: độ dịch còn lại khi ghép hai tư thế, bằng 0 nếu nghịch đảo nhau."""
    angle = np.arctan2(pose_first[:, 1], pose_first[:, 0])
    cos, sin = np.cos(angle), np.sin(angle)
    tx, ty = pose_second[:, 2], pose_second[:, 3]
    return np.hypot(cos * tx + sin * ty + pose_first[:, 2],
                    -sin * tx + cos * ty + pose_first[:, 3])


def pose_gap(pose_ab: ArrayLike, pose_ba: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Độ bất định tư thế (d_θ theo độ, d_t theo pixel) của từng cặp.

    Góc của reverse_info ngược dấu với phép quay của độ dịch, nên hai tư thế nghịch đảo nhau
    khi θ_ab + θ_ba = 0 và R(-θ_ab)·t_ba + t_ab = 0. Nếu hai góc không khớp, độ dịch còn lại
    phụ thuộc chiều ghép; lấy trung bình hai chiều để d_t không phụ thuộc thứ tự ảnh.
    """
    first = np.asarray(pose_ab, dtype=np.float64)
    second = np.asarray(pose_ba, dtype=np.float64)
    total = np.degrees(np.arctan2(first[:, 1], first[:, 0]) + np.arctan2(second[:, 1], second[:, 0]))
    d_rotation = np.abs((total + 180.0) % 360.0 - 180.0)
    d_translation = (_composed_shift(first, second) + _composed_shift(second, first)) / 2.0
    return d_rotation, d_translation


def sym_mean(scores: TwoWayScores) -> np.ndarray:
    """s = (p(A, B) + p(B, A)) / 2."""
    return (scores.p_ab + scores.p_ba) / 2.0


def sym_min(scores: TwoWayScores) -> np.ndarray:
    """min(p(A, B), p(B, A)): chỉ chấp nhận khi cả hai chiều cùng ủng hộ."""
    return np.minimum(scores.p_ab, scores.p_ba)


def sym_mean_pose(scores: TwoWayScores, tau_rotation_deg: float,
                  tau_translation_px: float) -> np.ndarray:
    """s · exp(-d_θ/τ_θ - d_t/τ_t): giảm điểm của cặp có tư thế hai chiều không khớp."""
    if not (tau_rotation_deg > 0 and tau_translation_px > 0):
        raise ValueError("τ_θ và τ_t phải lớn hơn 0.")
    d_rotation, d_translation = pose_gap(scores.pose_ab, scores.pose_ba)
    return sym_mean(scores) * np.exp(-d_rotation / tau_rotation_deg
                                     - d_translation / tau_translation_px)


def needs_rescan(scores: TwoWayScores, max_rotation_deg: float,
                 max_translation_px: float) -> np.ndarray:
    """True ở cặp phải quét lại: d_θ hoặc d_t vượt giới hạn.

    Cặp quét lại bị bỏ khỏi quyết định, nên luôn báo cáo kèm tỉ lệ quét lại.
    """
    if not (max_rotation_deg >= 0 and max_translation_px >= 0):
        raise ValueError("Giới hạn quét lại không được âm.")
    d_rotation, d_translation = pose_gap(scores.pose_ab, scores.pose_ba)
    return (d_rotation > max_rotation_deg) | (d_translation > max_translation_px)


def score_variants(scores: TwoWayScores, tau_rotation_deg: float,
                   tau_translation_px: float) -> dict[str, np.ndarray]:
    """Điểm của các biến thể trong ablation, theo tên trong tệp cấu hình I1.

    sym_mean_rescan không có mặt vì dùng chính điểm sym_mean kèm needs_rescan.
    """
    return {
        "baseline": scores.p_ab,
        "sym_mean": sym_mean(scores),
        "sym_min": sym_min(scores),
        "sym_mean_pose": sym_mean_pose(scores, tau_rotation_deg, tau_translation_px),
    }


def predict_two_way(bundle: ModelBundle, img1: np.ndarray, img2: np.ndarray) -> TwoWayScores:
    """Chạy JIPNet theo thứ tự (img1, img2) rồi (img2, img1).

    Nhận một cặp ảnh xám 8 bit dạng (H, W), hoặc một lô n cặp dạng (n, H, W).
    """
    import torch

    if bundle.name != "JIPNet":
        raise ValueError(f"I1 cần tư thế do JIPNet dự đoán, không dùng được với {bundle.name}.")
    batches = [np.asarray(img)[None] if np.ndim(img) == 2 else np.asarray(img) for img in (img1, img2)]
    if batches[0].ndim != 3 or batches[0].shape != batches[1].shape:
        raise ValueError("Hai ảnh (hoặc hai lô ảnh) phải cùng kích thước.")
    n = len(batches[0])
    # Tiền xử lý như score_pair trong src/run_eval.py.
    first, second = [
        (255.0 - torch.as_tensor(batch, device=bundle.device, dtype=torch.float32)[:, None]) / 255.0
        for batch in batches
    ]
    with torch.inference_mode():
        outputs = [bundle.matcher(pair) for pair in ([first, second], [second, first])]
    # Hai nhánh đầu ra gọi squeeze() nên batch 1 mất chiều batch.
    (p_ab, pose_ab), (p_ba, pose_ba) = [
        (probability.cpu().numpy().reshape(n), pose.cpu().numpy().reshape(n, 4))
        for probability, pose in outputs
    ]
    return TwoWayScores(p_ab, p_ba, pose_ab, pose_ba)
