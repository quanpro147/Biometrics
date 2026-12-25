"""Cố định các nguồn ngẫu nhiên dùng khi đánh giá."""

import random

import numpy as np
import torch


# Phỏng theo Xiongjun Guan, JIPNet, inference.py:set_seed và train_JIPNet.py:set_seed.
# Nguồn: third_party/JIPNet/inference.py:44-51 (commit ghi trong UPSTREAM.md).
# Giấy phép MIT và bản quyền gốc: third_party/JIPNet/LICENSE.
def set_seed(seed: int = 7) -> None:
    """Đặt trước khi nạp mô hình. Không bảo đảm đồng nhất giữa các phiên bản/GPU."""
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("Seed phải là số nguyên từ 0 đến 2**32 - 1.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
