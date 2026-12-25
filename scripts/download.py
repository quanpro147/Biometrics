"""Tải trọng số và dữ liệu đã công bố của JIPNet, kiểm tra trước khi sử dụng.

PFVNet luôn đi kèm alignnet.pth vì DeepPrint, DesNet và AFRNet cũng dùng
trọng số căn chỉnh này.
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


# Mã tệp trên Google Drive của tác giả: khóa là (cơ sở dữ liệu, bản mẫu hay không).
FVC2002_DRIVE_IDS = {
    ("DB1A", False): "1zKCRKGsWJsoxoJhN9_8Q9mgGxrNdNkUu",
    ("DB1A", True): "1R2Z0T2D_fCDZX9s3i-o2bWNSjqEZMT_g",
    ("DB3A", False): "1e6KStp_aU5BHRaJtO7cQr7_k01x8HFw_",
    ("DB3A", True): "1vShvWGaKR8tLZSWg4WoM8KveaLdz4YrE",
}
CKPT_DRIVE_IDS = {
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
REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = REPO_ROOT / "third_party/JIPNet/ckpts"
# Bản đầy đủ: số cặp lý thuyết theo bài báo. Bản mẫu: số cặp trong tệp tác giả công bố.
EXPECTED_PAIRS = {False: 11200, True: 4000}
MANUAL_GUIDE = """FVC2002 bản đầy đủ (dùng DB2_A cho E7)
http://bias.csr.unibo.it/fvc2002/download.asp
Trang trên dẫn tới tài liệu bổ sung chương 4 của Handbook of Fingerprint Recognition
(ấn bản 3, Springer), một tệp zip gồm FVC2000, FVC2002 và FVC2004.
Chép ảnh trong FVC2002/Dbs/Db2_a của tệp zip vào data/FVC2002/DB2_A/.

NIST Special Database 302 (N2N)
https://www.nist.gov/itl/iad/btg/nist-special-database-302
Gửi yêu cầu qua trang yêu cầu dữ liệu của NIST bằng email cơ quan hoặc trường.
Chỉ dùng cho nghiên cứu sinh trắc học, không phân phối lại.
DOI 10.18434/M31943. Liên hệ fingerprint_data@nist.gov.

Lưu ý: quy trình có thể thay đổi, kiểm tra lại trang chính thức.
"""


@dataclass(frozen=True)
class DownloadItem:
    """Một tệp cần tải; nếu là bộ dữ liệu thì có thêm thư mục giải nén."""

    drive_id: str
    file: Path
    extract_to: Path | None = None


def build_plan(args: argparse.Namespace) -> list[DownloadItem]:
    """Lập danh sách tệp cần tải, không truy cập đĩa hoặc mạng."""
    if args.what == "fvc2002":
        plan = []
        for db in args.db:
            name = f"FVC2002_{db}_160"
            if args.sample:
                name += "_sample1"
            plan.append(DownloadItem(
                FVC2002_DRIVE_IDS[db, args.sample],
                args.data_dir / "raw" / f"{name}.zip",
                args.data_dir / name,
            ))
        return plan
    if args.what == "ckpt":
        return [
            DownloadItem(drive_id, CKPT_DIR / model / filename)
            for model in args.models
            for filename, drive_id in CKPT_DRIVE_IDS[model].items()
            if filename != "encoder_base.pth" or args.with_encoder
        ]
    return []


def check_zip(zip_path: Path, n_pairs: int) -> list[str]:
    """Kiểm tra CRC và trả về cảnh báo nếu số ảnh, số tệp nhãn lệch so với dự kiến."""
    with ZipFile(zip_path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"{zip_path}: Tệp thành viên bị lỗi CRC: {bad_member}")
        members = [
            Path(info.filename.replace("\\", "/"))
            for info in archive.infolist()
            if not info.is_dir()
        ]
    warnings = []
    for folder, suffix, expected in (("img", ".png", 2 * n_pairs), ("info", ".txt", n_pairs)):
        count = sum(m.parent.name == folder and m.suffix == suffix for m in members)
        if count != expected:
            warnings.append(
                f"{zip_path}: {folder}/*{suffix} có {count} tệp, số dự kiến là {expected}."
            )
    return warnings


def safe_extract(zip_path: Path, dest: Path) -> None:
    """Giải nén sau khi kiểm tra toàn bộ đường dẫn, chặn zip-slip và liên kết tượng trưng."""
    dest = Path(dest).resolve()
    with ZipFile(zip_path) as archive:
        targets = []
        for info in archive.infolist():
            name = info.orig_filename
            win_path = PureWindowsPath(name)
            target = dest.joinpath(*win_path.parts)
            if (
                not win_path.parts
                or win_path.anchor
                or "\x00" in name
                or any(
                    part == ".." or any(ch in part for ch in ':<>|"?*')
                    or part.endswith((" ", "."))
                    or PureWindowsPath(part).is_reserved()
                    for part in win_path.parts
                )
                or not target.resolve().is_relative_to(dest)
                or stat.S_ISLNK(info.external_attr >> 16)
            ):
                raise ValueError(f"{zip_path}: Đường dẫn giải nén không an toàn: {name!r}")
            targets.append((info, target))
        dest.mkdir(parents=True, exist_ok=True)
        for info, target in targets:
            if info.is_dir() or info.filename.endswith("\\"):
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)


def rename_with_retry(src: Path, dst: Path, retries: int = 5) -> None:
    """Đổi tên thư mục, thử lại khi Windows tạm khóa tệp vừa giải nén.

    Trình quét virus thường giữ tệp trong vài giây sau khi ghi, khiến Path.rename
    báo PermissionError. Thử lại có giãn cách khắc phục sự cố nhất thời này mà
    không che giấu lỗi thật: sau lần thử cuối, ngoại lệ được ném lại.
    """
    for attempt in range(retries):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def pick_root_dir(folder: Path) -> Path:
    """Chọn thư mục sẽ được đổi sang tên chuẩn (bỏ qua một cấp bọc ngoài nếu có)."""
    entries = list(folder.iterdir())
    if len(entries) == 1 and entries[0].is_dir() and entries[0].name not in {"img", "info"}:
        return entries[0]
    return folder


def download_file(drive_id: str, dest: Path) -> None:
    """Tải về thư mục tạm, chỉ chuyển vào đích sau khi kiểm tra tệp không rỗng."""
    import gdown

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp_name:
        tmp_file = Path(tmp_name) / dest.name
        try:
            gdown.download(id=drive_id, output=str(tmp_file), quiet=True)
        except Exception as error:
            raise ValueError(f"Không tải được tệp Drive có mã {drive_id}.") from error
        if not tmp_file.is_file() or tmp_file.stat().st_size == 0:
            raise ValueError(f"Tệp tải về bị thiếu hoặc rỗng: {dest}")
        tmp_file.replace(dest)
    print(f"Đã tải {dest}")


def process_item(item: DownloadItem, args: argparse.Namespace) -> None:
    """Tải và giải nén một mục; giữ lại dữ liệu cũ nếu giải nén thất bại."""
    dest = item.extract_to if item.extract_to is not None else item.file
    if (dest.exists() or dest.is_symlink()) and not args.overwrite:
        print(f"Bỏ qua đích đã tồn tại: {dest}")
        return
    if item.extract_to is None or args.overwrite or not item.file.is_file():
        download_file(item.drive_id, item.file)
    if item.extract_to is None:
        return

    for warning in check_zip(item.file, EXPECTED_PAIRS[args.sample]):
        print(f"Cảnh báo: {warning}", file=sys.stderr)
    with TemporaryDirectory(dir=dest.parent) as tmp_name:
        extracted = Path(tmp_name) / "extracted"
        safe_extract(item.file, extracted)
        root = pick_root_dir(extracted)
        backup = Path(tmp_name) / "backup"
        if dest.exists() or dest.is_symlink():
            dest.rename(backup)
        try:
            rename_with_retry(root, dest)
        except OSError:
            if backup.exists() or backup.is_symlink():
                backup.rename(dest)
            raise
    print(f"Đã giải nén vào {dest}")
    if args.delete_zip:
        item.file.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tải dữ liệu và trọng số JIPNet.")
    parser.add_argument("--what", required=True, choices=("ckpt", "fvc2002", "guide"),
                        help="Chọn trọng số, dữ liệu FVC2002 hoặc hướng dẫn đăng ký.")
    parser.add_argument("--db", nargs="+", choices=("DB1A", "DB3A"),
                        default=["DB1A", "DB3A"], help="Các cơ sở dữ liệu FVC2002.")
    parser.add_argument("--sample", action="store_true", help="Chọn bộ dữ liệu mẫu.")
    parser.add_argument("--models", nargs="+", choices=CKPT_DRIVE_IDS,
                        default=["JIPNet"], help="Các mô hình cần tải trọng số.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data",
                        help="Thư mục chứa dữ liệu.")
    parser.add_argument("--with-encoder", action="store_true",
                        help="Tải thêm trọng số bộ mã hóa JIPNet để huấn luyện.")
    parser.add_argument("--overwrite", action="store_true", help="Cho phép thay thế đích.")
    parser.add_argument("--delete-zip", action="store_true",
                        help="Xóa ZIP sau khi giải nén thành công.")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in kế hoạch tải.")
    args = parser.parse_args(argv)
    if args.what == "guide":
        print(MANUAL_GUIDE, end="")
        return 0
    try:
        for item in build_plan(args):
            if args.dry_run:
                print(f"https://drive.google.com/uc?id={item.drive_id} -> {item.file}")
                if item.extract_to is not None:
                    print(f"Giải nén vào {item.extract_to}")
            else:
                process_item(item, args)
    except (OSError, ValueError, BadZipFile, RuntimeError, ImportError) as error:
        print(f"Lỗi khi chuẩn bị dữ liệu hoặc trọng số: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # Giữ nguyên dấu tiếng Việt khi Windows chuyển hướng đầu ra.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
