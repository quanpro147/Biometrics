"""Cải tiến I2: đối chiếu đường vân của hai mảnh theo tư thế JIPNet dự đoán.

JIPNet dự đoán tư thế nhưng không dùng khi quyết định. Ở đây tư thế đó dùng để chồng ảnh 2 lên
ảnh 1. Tư thế của mạng sai cỡ một chu kỳ vân nên trước khi đo phải tìm quanh vị trí dự đoán chỗ
hai lớp vân trùng nhau nhất. Điểm là tương quan chuẩn hóa nhân căn bậc hai diện tích chồng lấn:
cùng một tương quan thì vùng chồng lấn lớn đáng tin hơn.

Cách dùng (từ gốc repo):
    from src.improvements.ridge_match import RidgeConfig, match_ridges
    result = match_ridges(img1, img2, pose, RidgeConfig())   # pose = [cos, sin, tx, ty]

Không cần mạng hay GPU. Tham số theo mục ridge_match của
configs/experiments/I2_pose_guided_ridge.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import fft


ENERGY_FLOOR = 1e-3  # tránh chia cho 0 ở vùng ảnh trơn


@dataclass(frozen=True)
class RidgeConfig:
    band_sigmas: tuple[float, float] = (1.5, 5.0)
    energy_sigma: float = 8.0
    mask_fraction: float = 0.25
    scale: float = 0.5
    rotation_window_deg: float = 24.0
    rotation_step_deg: float = 2.0
    shift_window_px: float = 24.0
    min_overlap_px: float = 1000.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "band_sigmas", tuple(self.band_sigmas))
        if not 0 < self.band_sigmas[0] < self.band_sigmas[1]:
            raise ValueError("band_sigmas phải dương và tăng dần.")
        if not 0 < self.scale <= 1 or self.rotation_step_deg <= 0 or self.min_overlap_px <= 0:
            raise ValueError("scale phải thuộc (0, 1]; bước góc và diện tích tối thiểu phải dương.")
        if self.rotation_window_deg < 0 or self.shift_window_px < 0:
            raise ValueError("Cửa sổ tìm kiếm không được âm.")


@dataclass(frozen=True)
class RidgeMatch:
    """Vị trí trùng nhất. Điểm bằng 0 khi không có vị trí nào đủ diện tích chồng lấn."""

    score: float = 0.0          # correlation · sqrt(overlap)
    correlation: float = 0.0
    overlap: float = 0.0        # điểm ảnh ở độ phân giải đã thu nhỏ
    rotation_deg: float = 0.0   # góc lệch so với tư thế dự đoán
    shift_px: float = 0.0       # độ dịch so với tư thế dự đoán, pixel ảnh gốc


@dataclass(frozen=True)
class RidgeScores:
    """Điểm của phương pháp chính và của các biến thể ablation."""

    refined: RidgeMatch
    no_refine: RidgeMatch
    full_search: RidgeMatch | None


def ridge_texture(image: np.ndarray, config: RidgeConfig) -> tuple[np.ndarray, np.ndarray]:
    """(đường vân đã chuẩn hóa biên độ, mặt nạ vùng vân), đã thu nhỏ theo config.scale."""
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError("Cần ảnh xám vuông.")
    dark = 255.0 - image.astype(np.float32)
    fine, coarse = (cv2.GaussianBlur(dark, (0, 0), sigma) for sigma in config.band_sigmas)
    band = fine - coarse
    energy = np.sqrt(cv2.GaussianBlur(band * band, (0, 0), config.energy_sigma))
    mask = (energy > config.mask_fraction * np.percentile(energy, 95)).astype(np.float32)
    texture = band / (energy + ENERGY_FLOOR) * mask
    size = (round(image.shape[0] * config.scale),) * 2
    return (cv2.resize(texture, size, interpolation=cv2.INTER_AREA),
            cv2.resize(mask, size, interpolation=cv2.INTER_AREA))


def _rotated(image: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Ảnh quay quanh tâm theo quy ước của AffinePatch: điểm q lấy từ R(θ)·q."""
    size = image.shape[0]
    center = (size - 1) / 2
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) - center
    return np.stack([cv2.remap(
        image, (np.cos(a) * x - np.sin(a) * y + center).astype(np.float32),
        (np.sin(a) * x + np.cos(a) * y + center).astype(np.float32), cv2.INTER_LINEAR)
        for a in angles])


def _correlate(first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray],
               angles: np.ndarray, rows: np.ndarray, cols: np.ndarray,
               min_overlap: float) -> tuple[np.ndarray, np.ndarray]:
    """(tương quan, diện tích chồng lấn) theo [góc, dịch dọc, dịch ngang] của ảnh 2."""
    (a, mask_a), size = first, 2 * first[0].shape[0]
    b, mask_b = (_rotated(image, angles) for image in second)

    def transform(image: np.ndarray) -> np.ndarray:
        return fft.rfft2(image, (size, size))

    window = np.ix_(np.arange(len(angles)), rows % size, cols % size)

    def cross(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return fft.irfft2(left * np.conj(right), (size, size))[window]

    f_mask_a, f_mask_b = transform(mask_a), transform(mask_b)
    overlap = np.maximum(cross(f_mask_a, f_mask_b), 0)
    # Năng lượng của mỗi ảnh chỉ tính trong vùng chồng lấn.
    energy = cross(transform(a * a), f_mask_b) * cross(f_mask_a, transform(b * b))
    product = cross(transform(a), transform(b))
    correlation = product / np.sqrt(np.maximum(energy, ENERGY_FLOOR))
    return np.where(overlap > min_overlap, correlation, 0), overlap


def match_ridges(img1: np.ndarray, img2: np.ndarray, pose: np.ndarray, config: RidgeConfig,
                 full_search: bool = False) -> RidgeScores:
    """So đường vân của img2 với img1 quanh tư thế [cos, sin, tx, ty] của img2 so với img1.

    full_search tính thêm điểm khi bỏ tư thế và tìm mọi góc, mọi độ dịch (chậm hơn nhiều).
    """
    if img1.shape != img2.shape:
        raise ValueError("Hai ảnh phải cùng kích thước.")
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (4,) or not np.isfinite(pose).all():
        raise ValueError("Tư thế phải gồm bốn số hữu hạn: cos, sin, tx, ty.")
    first, second = ridge_texture(img1, config), ridge_texture(img2, config)
    minimum = config.min_overlap_px * config.scale**2
    limit = first[0].shape[0] - 1
    steps = int(config.rotation_window_deg // config.rotation_step_deg)
    offsets = np.arange(-steps, steps + 1) * config.rotation_step_deg
    angles = np.arctan2(pose[1], pose[0]) + np.deg2rad(offsets)
    radius = round(config.shift_window_px * config.scale)
    center = np.round(pose[[3, 2]] * config.scale).astype(int)  # (dọc, ngang)
    rows, cols = (c + np.arange(-radius, radius + 1) for c in center)
    rows, cols = rows[np.abs(rows) <= limit], cols[np.abs(cols) <= limit]
    refined = no_refine = RidgeMatch()
    if len(rows) and len(cols):
        surface = _correlate(first, second, angles, rows, cols, minimum)

        def at(index: tuple[int, int, int]) -> RidgeMatch:
            moved = np.hypot(rows[index[1]] - center[0], cols[index[2]] - center[1])
            return _result(surface, index, offsets[index[0]], moved / config.scale)

        refined = at(_best(surface))
        if center[0] in rows and center[1] in cols:
            no_refine = at((steps, int(np.argmax(rows == center[0])), int(np.argmax(cols == center[1]))))
    everywhere = None
    if full_search:
        every_angle = np.arange(0, 360, config.rotation_step_deg)
        every_shift = np.arange(-limit, limit + 1)
        surface = _correlate(first, second, np.deg2rad(every_angle), every_shift, every_shift, minimum)
        index = _best(surface)
        everywhere = _result(surface, index, float("nan"), float("nan"))
    return RidgeScores(refined, no_refine, everywhere)


def _best(surface: tuple[np.ndarray, np.ndarray]) -> tuple[int, int, int]:
    correlation, overlap = surface
    return np.unravel_index(np.argmax(correlation * np.sqrt(overlap)), correlation.shape)


def _result(surface: tuple[np.ndarray, np.ndarray], index: tuple[int, int, int],
            rotation_deg: float, shift_px: float) -> RidgeMatch:
    correlation, overlap = float(surface[0][index]), float(surface[1][index])
    return RidgeMatch(correlation * overlap**0.5, correlation, overlap, float(rotation_deg),
                      float(shift_px))
