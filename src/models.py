"""Nạp JIPNet và các baseline từ third_party/JIPNet/ mà không sửa mã gốc.

Đường dẫn và tham số đọc từ configs/default.yaml; kiến trúc JIPNet và PFVNet đọc từ
config.yaml đi kèm trọng số của tác giả. Cách dựng mô hình và nạp checkpoint phỏng
theo third_party/JIPNet/inference*.py (Xiongjun Guan, giấy phép MIT).

Cách dùng (từ gốc repo):
    from src.models import load_model
    bundle = load_model("JIPNet")

Module này chỉ nạp mô hình. Tiền xử lý và tính điểm thuộc src/run_eval.py.
Checkpoint cũ cần TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 (xem README, mục 3).
"""

import importlib
import sys
import types
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"

# Tên tệp trọng số theo cấu trúc ckpts/ của tác giả.
CKPT_FILES = {
    "JIPNet": "JIPNet/best.pth",
    "PFVNet": "PFVNet/best.pth",
    "DeepPrint": "DeepPrint/best.pth.tar",
    "DesNet": "DesNet/best.pth",
    "AFRNet": "AFRNet/best.pth",
}
ALIGNNET_FILE = "PFVNet/alignnet.pth"
RIDGENET_FILE = "RidgeNet/best.pth"
MODEL_NAMES = (*CKPT_FILES, "AKAZE")


@dataclass
class ModelBundle:
    """Một phương pháp đã nạp xong, ở chế độ eval.

    matcher: mạng so khớp; với AKAZE là hàm matchDes.
    aligner: AlignNet dùng chung cho các baseline học sâu, None với JIPNet và AKAZE.
    enhancer: RidgeNet dùng chung cho các baseline học sâu, None với JIPNet và AKAZE.
    """

    name: str
    matcher: Any
    patch_size: int
    device: str
    aligner: Any = None
    enhancer: Any = None


def read_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def _resolve(path: str | Path) -> Path:
    """Đường dẫn tương đối trong cấu hình tính từ gốc repo."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _import_upstream(module: str, jipnet_dir: Path) -> types.ModuleType:
    """Nhập một mô-đun của mã gốc (models.*, other_models.*).

    Mã gốc dùng gói `models` không có __init__.py. Nếu chỉ thêm vào sys.path thì
    src/models.py có thể che mất gói này, nên gói được đăng ký trực tiếp vào
    sys.modules với đường dẫn chỉ tới mã gốc.
    """
    package_name = module.split(".")[0]
    package_dir = str(jipnet_dir / package_name)
    existing = sys.modules.get(package_name)
    if existing is None:
        package = types.ModuleType(package_name)
        package.__path__ = [package_dir]
        sys.modules[package_name] = package
    elif package_dir not in list(getattr(existing, "__path__", [])):
        raise ImportError(
            f"Đã có mô-đun khác tên '{package_name}' trong sys.modules. "
            "Hãy nhập tệp này bằng 'src.models', không phải 'models'."
        )
    return importlib.import_module(module)


def _read_state_dict(path: Path, device: str) -> Mapping:
    """Đọc checkpoint, bỏ lớp bọc 'model' và thành phần 'module' của DataParallel."""
    import torch

    if not path.is_file():
        raise FileNotFoundError(
            f"Thiếu trọng số: {path}. Xem scripts/download.py --what ckpt."
        )
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint.get("model", checkpoint)
    return {
        ".".join(part for part in key.split(".") if part != "module"): value
        for key, value in state.items()
    }


def _ready(net: Any, state: Mapping, device: str) -> Any:
    net.load_state_dict(state)
    return net.to(device).eval()


def _build_jipnet(jipnet_dir: Path, arch_config: Path, patch_size: int) -> Any:
    cls = _import_upstream("models.JIPNet", jipnet_dir).JIPNet
    cfg = read_yaml(arch_config)["model_cfg"]
    keys = (
        "img_channel", "num_classes", "width", "enc_blk_nums", "dw_expand",
        "ffn_expand", "mid_blk_nums", "mid_blk_strides", "mid_embed_dims",
        "dec_hidden_dim", "dec_nhead", "dec_local_num",
    )
    return cls(input_size=patch_size, **{key: cfg[key] for key in keys})


def _build_pfvnet(jipnet_dir: Path, arch_config: Path) -> Any:
    cls = _import_upstream("other_models.PFVNet.PFVNet_CompareNet", jipnet_dir).CompareNet
    cfg = read_yaml(arch_config)["model_cfg"]
    return cls(**{key: cfg[key] for key in ("p1", "p2", "pw1", "pw2")})


def _build_baseline(name: str, jipnet_dir: Path) -> Any:
    if name == "DeepPrint":
        return _import_upstream("other_models.DeepPrint.DeepPrint", jipnet_dir).DeepPrint_stn()
    if name == "DesNet":
        return _import_upstream("other_models.DesNet.PatchMatching", jipnet_dir).DesNet()
    module = _import_upstream("other_models.AFRNet.AFRNet", jipnet_dir)
    return module.AFRNet(input_size=224, pretrained=False, num_classes=384, is_stn=True)


def _load_desnet(net: Any, state: Mapping, device: str) -> Any:
    """Như load_desnet của tác giả (bỏ khóa thừa), nhưng báo lỗi nếu thiếu bộ trích đặc trưng.

    get_embedding chỉ dùng embedding_net; nếu thiếu khóa của phần này thì mô hình
    sẽ chạy với trọng số ngẫu nhiên mà không báo gì.
    """
    expected = net.state_dict()
    matched = {key: value for key, value in state.items() if key in expected}
    missing = [key for key in expected if key.startswith("embedding_net.") and key not in matched]
    if missing:
        raise ValueError(f"Checkpoint DesNet thiếu {len(missing)} khóa, ví dụ {missing[0]}.")
    return _ready(net, {**expected, **matched}, device)


def _resolve_device(requested: str) -> str:
    if requested.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                'Cấu hình yêu cầu GPU nhưng không có CUDA. Đặt device: "cpu" trong default.yaml.'
            )
    return requested


def load_model(
    name: str,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    device: str | None = None,
) -> ModelBundle:
    """Nạp một phương pháp theo tên: một trong MODEL_NAMES.

    Mục models.<tên> trong tệp cấu hình (khóa ckpt, config) nếu có sẽ thay đường dẫn
    mặc định. device ghi đè khóa device của tệp cấu hình.
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"Không biết mô hình '{name}'. Chọn một trong {MODEL_NAMES}.")

    settings = read_yaml(config_path)
    jipnet_dir = _resolve(settings["paths"]["jipnet_dir"]).resolve()
    ckpt_dir = _resolve(settings["paths"]["ckpt_dir"])
    patch_size = settings["input"]["patch_size"]

    if name == "AKAZE":
        matcher = _import_upstream("other_models.AKAZE.match", jipnet_dir).matchDes
        return ModelBundle(name, matcher, patch_size, "cpu")

    device = _resolve_device(device or settings["device"])
    entry = (settings.get("models") or {}).get(name, {})
    ckpt = _resolve(entry.get("ckpt", ckpt_dir / CKPT_FILES[name]))
    arch_config = _resolve(entry.get("config", ckpt_dir / name / "config.yaml"))

    if name == "JIPNet":
        net = _build_jipnet(jipnet_dir, arch_config, patch_size)
        return ModelBundle(name, _ready(net, _read_state_dict(ckpt, device), device),
                           patch_size, device)

    if name == "PFVNet":
        matcher = _ready(_build_pfvnet(jipnet_dir, arch_config),
                         _read_state_dict(ckpt, device), device)
    elif name == "DesNet":
        matcher = _load_desnet(_build_baseline(name, jipnet_dir),
                               _read_state_dict(ckpt, device), device)
    else:
        matcher = _ready(_build_baseline(name, jipnet_dir),
                         _read_state_dict(ckpt, device), device)

    align_cls = _import_upstream("other_models.PFVNet.PFVNet_AlignNet", jipnet_dir).AlignNet
    ridge_cls = _import_upstream("other_models.RidgeNet.RidgeNet", jipnet_dir).RidgeNet
    aligner = _ready(align_cls(), _read_state_dict(ckpt_dir / ALIGNNET_FILE, device), device)
    enhancer = _ready(ridge_cls(), _read_state_dict(ckpt_dir / RIDGENET_FILE, device), device)
    return ModelBundle(name, matcher, patch_size, device, aligner, enhancer)
