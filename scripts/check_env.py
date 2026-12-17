"""In thông tin môi trường chạy để ghi vào báo cáo (mục Môi trường chạy).

Cách dùng:
    python scripts/check_env.py
"""

import importlib
import platform
import sys

PACKAGES = [
    "torch",
    "numpy",
    "einops",
    "timm",
    "cv2",
    "yaml",
    "scipy",
    "skimage",
    "sklearn",
    "matplotlib",
]


def package_version(name: str) -> str:
    try:
        module = importlib.import_module(name)
    except ImportError:
        return "CHƯA CÀI"
    return getattr(module, "__version__", "không rõ")


def gpu_info() -> str:
    try:
        import torch
    except ImportError:
        return "không kiểm tra được (thiếu torch)"
    if not torch.cuda.is_available():
        return "không có GPU (chạy trên CPU)"
    props = torch.cuda.get_device_properties(0)
    return (
        f"{props.name}, {props.total_memory / 1024**3:.1f} GB VRAM, "
        f"CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}"
    )


def main() -> None:
    print(f"Python   : {sys.version.split()[0]}")
    print(f"Hệ điều hành: {platform.platform()}")
    print(f"CPU      : {platform.processor() or platform.machine()}")
    print(f"GPU      : {gpu_info()}")
    print("Thư viện :")
    for name in PACKAGES:
        print(f"  {name:<11} {package_version(name)}")


if __name__ == "__main__":
    main()
