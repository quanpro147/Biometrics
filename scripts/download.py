"""Tải các tệp công bố của JIPNet và kiểm tra trước khi sử dụng.

PFVNet luôn đi kèm alignnet.pth vì DeepPrint, DesNet và AFRNet cũng
dùng trọng số căn chỉnh này.
"""

import argparse
import shutil
import stat
import sys
import time
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


ID_FVC2002 = {
    ("DB1A", False): "1zKCRKGsWJsoxoJhN9_8Q9mgGxrNdNkUu",
    ("DB1A", True): "1R2Z0T2D_fCDZX9s3i-o2bWNSjqEZMT_g",
    ("DB3A", False): "1e6KStp_aU5BHRaJtO7cQr7_k01x8HFw_",
    ("DB3A", True): "1vShvWGaKR8tLZSWg4WoM8KveaLdz4YrE",
}
ID_TRONG_SO = {
    "AFRNet": {"best.pth": "1UYC7VaAXM-hh7TWg5hcnQglL87h0gtEc"},
    "DeepPrint": {"best.pth.tar": "1aYssEZmthGm7d_qNuIDIuKcEMHIYX5L2"},
    "DesNet": {"best.pth": "145TKIoNrCiBpnWmsZqjLtcG8za6wpvdf"},
    "JIPNet": {
        "best.pth": "1ZXCREfDHm2ooP80tmEXmvbJAp_luAERX",
        "encoder_base.pth": "17O8kRdDMokVqvPJXcBV-cg-6R2MNjzap",
    },
    "PFVNet": {
        "best.pth": "1hS47STCn1XGpyw7vdzXFlhU55wSIVPRK",
        "alignnet.pth": "1CQuiAQek66uNA1IzDpWbuuG3CDoCrjVj",
    },
    "RidgeNet": {"best.pth": "1QiUB4958-yTEI6Mx1Xb_HZIbJGgqeYQl"},
}
THU_MUC_CKPT = Path(__file__).resolve().parents[1] / "third_party/JIPNet/ckpts"
HUONG_DAN = """FVC2006 (BiDA Lab, UAM)
https://bidalab.eps.uam.es/listdatabases?id=FVC2006
Tải thỏa thuận giấy phép, ký và gửi bản quét qua email cho đơn vị quản lý.
Sau khi được duyệt, nhận tên đăng nhập, mật khẩu và khung giờ tải.
Đặt dữ liệu vào data/FVC2006/DB2_A/ hoặc theo cấu trúc nhận được.

NIST Special Database 302 (N2N)
https://www.nist.gov/itl/iad/btg/nist-special-database-302
Gửi yêu cầu qua trang yêu cầu dữ liệu của NIST bằng email cơ quan hoặc trường.
Chỉ dùng cho nghiên cứu sinh trắc học, không phân phối lại.
DOI 10.18434/M31943. Liên hệ fingerprint_data@nist.gov.

Lưu ý: quy trình có thể thay đổi, kiểm tra lại trang chính thức.
"""


@dataclass(frozen=True)
class MucTai:
    """Mô tả tệp tải và đích giải nén nếu là bộ dữ liệu."""

    ma_drive: str
    tep: Path
    dich: Path | None = None


def tao_ke_hoach(tuy_chon: argparse.Namespace) -> list[MucTai]:
    """Lập danh sách tệp cần tải mà không truy cập đĩa hoặc mạng."""
    if tuy_chon.what == "fvc2002":
        ke_hoach = []
        for ten_db in tuy_chon.db:
            ten_chuan = f"FVC2002_{ten_db}_160"
            if tuy_chon.mau:
                ten_chuan += "_sample1"
            ke_hoach.append(MucTai(
                ID_FVC2002[ten_db, tuy_chon.mau],
                tuy_chon.data_dir / "raw" / f"{ten_chuan}.zip",
                tuy_chon.data_dir / ten_chuan,
            ))
        return ke_hoach
    if tuy_chon.what == "ckpt":
        return [
            MucTai(ma_drive, THU_MUC_CKPT / mo_hinh / ten_tep)
            for mo_hinh in tuy_chon.mo_hinh
            for ten_tep, ma_drive in ID_TRONG_SO[mo_hinh].items()
            if ten_tep != "encoder_base.pth" or tuy_chon.kem_encoder
        ]
    return []


def kiem_tra_zip(zip_path: Path, so_cap: int) -> list[str]:
    """Kiểm tra CRC và trả về cảnh báo về số lượng ảnh, tệp nhãn."""
    with ZipFile(zip_path) as tep_zip:
        tep_loi = tep_zip.testzip()
        if tep_loi is not None:
            raise ValueError(f"{zip_path}: Tệp thành viên bị lỗi CRC: {tep_loi}")
        tep = [
            Path(muc.filename.replace("\\", "/"))
            for muc in tep_zip.infolist()
            if not muc.is_dir()
        ]
    canh_bao = []
    for thu_muc, duoi, ky_vong in (("img", ".png", 2 * so_cap), ("info", ".txt", so_cap)):
        so_tep = sum(ten.parent.name == thu_muc and ten.suffix == duoi for ten in tep)
        if so_tep != ky_vong:
            canh_bao.append(
                f"{zip_path}: {thu_muc}/*{duoi} có {so_tep} tệp, số lý thuyết theo bài báo là {ky_vong}."
            )
    return canh_bao


def giai_nen_an_toan(zip_path: Path, dich: Path) -> None:
    """Kiểm tra toàn bộ đường dẫn trước khi ghi bất kỳ thành viên nào."""
    dich = Path(dich).resolve()
    with ZipFile(zip_path) as tep_zip:
        cac_dich = []
        for muc in tep_zip.infolist():
            ten = muc.orig_filename
            duong_dan = PureWindowsPath(ten)
            dich_tep = dich.joinpath(*duong_dan.parts)
            if (
                not duong_dan.parts
                or duong_dan.anchor
                or "\x00" in ten
                or any(
                    phan == ".." or any(ky_tu in phan for ky_tu in ':<>|"?*')
                    or phan.endswith((" ", "."))
                    or PureWindowsPath(phan).is_reserved()
                    for phan in duong_dan.parts
                )
                or not dich_tep.resolve().is_relative_to(dich)
                or stat.S_ISLNK(muc.external_attr >> 16)
            ):
                raise ValueError(f"{zip_path}: Đường dẫn giải nén không an toàn: {ten!r}")
            cac_dich.append((muc, dich_tep))
        dich.mkdir(parents=True, exist_ok=True)
        for muc, dich_tep in cac_dich:
            if muc.is_dir() or muc.filename.endswith("\\"):
                dich_tep.mkdir(parents=True, exist_ok=True)
            else:
                dich_tep.parent.mkdir(parents=True, exist_ok=True)
                with tep_zip.open(muc) as nguon, dich_tep.open("wb") as tep:
                    shutil.copyfileobj(nguon, tep)


def doi_ten_thu_muc(nguon: Path, dich: Path, so_lan_thu: int = 5) -> None:
    """Đổi tên thư mục, thử lại khi Windows tạm khóa tệp vừa giải nén.

    Trình quét virus thường giữ tệp trong vài giây sau khi ghi, khiến Path.rename
    báo PermissionError. Thử lại có giãn cách khắc phục sự cố nhất thời này mà
    không che giấu lỗi thật: sau lần thử cuối, ngoại lệ được ném lại.
    """
    for lan in range(so_lan_thu):
        try:
            nguon.rename(dich)
            return
        except PermissionError:
            if lan == so_lan_thu - 1:
                raise
            time.sleep(2 * (lan + 1))


def chon_thu_muc_goc(thu_muc: Path) -> Path:
    """Xác định thư mục sẽ được chuyển sang tên chuẩn của bộ dữ liệu."""
    cac_muc = list(thu_muc.iterdir())
    if len(cac_muc) == 1 and cac_muc[0].is_dir() and cac_muc[0].name not in {"img", "info"}:
        return cac_muc[0]
    return thu_muc


def tai_tep(ma_drive: str, dich: Path) -> None:
    """Chỉ đưa tệp tải về vào thư mục đích sau khi kiểm tra kích thước."""
    import gdown

    dich.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dich.parent) as ten_tam:
        tep_tam = Path(ten_tam) / dich.name
        try:
            gdown.download(id=ma_drive, output=str(tep_tam), quiet=True)
        except Exception as loi:
            raise ValueError(f"Không tải được tệp Drive có mã {ma_drive}.") from loi
        if not tep_tam.is_file() or tep_tam.stat().st_size == 0:
            raise ValueError(f"Tệp tải về bị thiếu hoặc rỗng: {dich}")
        tep_tam.replace(dich)
    print(f"Đã tải {dich}")


def xu_ly_muc(muc: MucTai, tuy_chon: argparse.Namespace) -> None:
    """Thực hiện một mục tải và giữ lại dữ liệu cũ nếu giải nén thất bại."""
    dich = muc.dich if muc.dich is not None else muc.tep
    if (dich.exists() or dich.is_symlink()) and not tuy_chon.ghi_de:
        print(f"Bỏ qua đích đã tồn tại: {dich}")
        return
    if muc.dich is None or tuy_chon.ghi_de or not muc.tep.is_file():
        tai_tep(muc.ma_drive, muc.tep)
    if muc.dich is None:
        return

    for canh_bao in kiem_tra_zip(muc.tep, 4000 if tuy_chon.mau else 11200):
        print(f"Cảnh báo: {canh_bao}", file=sys.stderr)
    with TemporaryDirectory(dir=dich.parent) as ten_tam:
        thu_muc_tam = Path(ten_tam) / "giai_nen"
        giai_nen_an_toan(muc.tep, thu_muc_tam)
        goc = chon_thu_muc_goc(thu_muc_tam)
        ban_cu = Path(ten_tam) / "ban_cu"
        if dich.exists() or dich.is_symlink():
            dich.rename(ban_cu)
        try:
            doi_ten_thu_muc(goc, dich)
        except OSError:
            if ban_cu.exists() or ban_cu.is_symlink():
                ban_cu.rename(dich)
            raise
    print(f"Đã giải nén vào {dich}")
    if tuy_chon.xoa_zip:
        muc.tep.unlink()


def main(tham_so: list[str] | None = None) -> int:
    """Đọc tùy chọn và thực hiện kế hoạch tải."""
    bo_phan_tich = argparse.ArgumentParser(description="Tải dữ liệu và trọng số JIPNet.")
    bo_phan_tich.add_argument("--what", required=True, choices=("ckpt", "fvc2002", "huong-dan"),
                             help="Chọn trọng số, dữ liệu FVC2002 hoặc hướng dẫn đăng ký.")
    bo_phan_tich.add_argument("--db", nargs="+", choices=("DB1A", "DB3A"),
                             default=["DB1A", "DB3A"], help="Các cơ sở dữ liệu FVC2002.")
    bo_phan_tich.add_argument("--mau", action="store_true", help="Chọn bộ dữ liệu mẫu.")
    bo_phan_tich.add_argument("--mo-hinh", nargs="+", choices=ID_TRONG_SO,
                             default=["JIPNet"], help="Các mô hình cần tải trọng số.")
    bo_phan_tich.add_argument("--data-dir", type=Path, default=Path("data"),
                             help="Thư mục chứa dữ liệu.")
    bo_phan_tich.add_argument("--kem-encoder", action="store_true",
                             help="Tải thêm trọng số bộ mã hóa JIPNet để huấn luyện.")
    bo_phan_tich.add_argument("--ghi-de", action="store_true", help="Cho phép thay thế đích.")
    bo_phan_tich.add_argument("--xoa-zip", action="store_true",
                             help="Xóa ZIP sau khi giải nén thành công.")
    bo_phan_tich.add_argument("--dry-run", action="store_true", help="Chỉ in kế hoạch tải.")
    tuy_chon = bo_phan_tich.parse_args(tham_so)
    if tuy_chon.what == "huong-dan":
        print(HUONG_DAN, end="")
        return 0
    try:
        for muc in tao_ke_hoach(tuy_chon):
            if tuy_chon.dry_run:
                print(f"https://drive.google.com/uc?id={muc.ma_drive} -> {muc.tep}")
                if muc.dich is not None:
                    print(f"Giải nén vào {muc.dich}")
            else:
                xu_ly_muc(muc, tuy_chon)
    except (OSError, ValueError, BadZipFile, RuntimeError, ImportError) as loi:
        print(f"Lỗi khi chuẩn bị dữ liệu hoặc trọng số: {loi}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # Giữ nguyên dấu tiếng Việt khi Windows chuyển hướng đầu ra.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
