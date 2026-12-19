"""Đọc nhãn cặp ảnh và chuẩn bị giao thức đánh giá vân tay."""

import argparse
import csv
import json
import random
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import TypedDict

import yaml


class LuotDanhGia(TypedDict):
    kiem_thu: str
    xac_thuc: list[str]


class CauHinhGiaoThuc(TypedDict):
    seed: int
    ti_le_xac_thuc: float
    che_do_nguong: str
    nguon_nhan: str
    co_so_du_lieu: dict[str, str]


CAU_HINH_MAC_DINH: CauHinhGiaoThuc = {
    "seed": 7,
    "ti_le_xac_thuc": 0.3,
    "che_do_nguong": "cheo_co_so_du_lieu",
    "nguon_nhan": "info",
    "co_so_du_lieu": {"DB1A": "FVC2002_DB1A_160", "DB3A": "FVC2002_DB3A_160"},
}
COT_CAP_CAT = (
    "ma_cap", "anh1", "anh2", "nhan", "row1", "col1", "theta1", "row2", "col2", "theta2",
)
COT_CAP_THO = ("anh1", "anh2", "nhan", "ngon1", "ngon2")


@dataclass(frozen=True)
class BanGhiCap:
    """Lưu nhãn, đường dẫn ảnh và tư thế cắt theo thứ tự hàng, cột, góc."""

    ma_cap: int
    anh1: str
    anh2: str
    nhan: int
    toa_do1: tuple[float, float, float]
    toa_do2: tuple[float, float, float]


def doc_info(duong_dan: str | Path) -> BanGhiCap:
    """Đọc sáu dòng nhãn của tác giả và đối chiếu tên ảnh với mã cặp."""
    tep = Path(duong_dan)
    try:
        dong = tep.read_text(encoding="utf-8").splitlines()
    except UnicodeError as loi:
        raise ValueError(f"{tep}: Nội dung phải dùng mã hóa UTF-8.") from loi
    if len(dong) != 6:
        raise ValueError(f"{tep}: Tệp thông tin phải có đúng 6 dòng.")
    if not re.fullmatch(r"[0-9]+", tep.stem):
        raise ValueError(f"{tep}: Tên tệp phải là mã cặp dạng số.")
    anh1, anh2 = dong[1].strip(), dong[2].strip()
    if (anh1, anh2) != (f"{tep.stem}_1.png", f"{tep.stem}_2.png"):
        raise ValueError(f"{tep}: Tên ảnh không khớp với mã cặp.")
    try:
        hang1, cot1, goc1 = map(float, dong[3].split())
        hang2, cot2, goc2 = map(float, dong[4].split())
        nhan = float(dong[5])
    except ValueError as loi:
        raise ValueError(f"{tep}: Tọa độ phải gồm ba số và nhãn phải là số.") from loi
    if nhan not in {0, 1}:
        raise ValueError(f"{tep}: Nhãn phải bằng 0 hoặc 1.")
    return BanGhiCap(int(tep.stem), anh1, anh2, int(nhan),
                     (hang1, cot1, goc1), (hang2, cot2, goc2))


def quet_co_so_du_lieu(
    thu_muc_db: str | Path, kiem_tra_kich_thuoc: bool = False
) -> list[BanGhiCap]:
    """Đọc các cặp theo mã số và kiểm tra các ảnh được tham chiếu."""
    thu_muc = Path(thu_muc_db)
    if not (thu_muc / "info").is_dir():
        raise ValueError(f"Thiếu thư mục thông tin: {thu_muc / 'info'}")
    if kiem_tra_kich_thuoc:
        from PIL import Image

    ket_qua = []
    for tep in (thu_muc / "info").glob("*.txt"):
        cap = doc_info(tep)
        anh1, anh2 = f"img/{cap.anh1}", f"img/{cap.anh2}"
        for ten_anh in (anh1, anh2):
            anh = thu_muc / ten_anh
            if not anh.is_file():
                raise ValueError(f"{tep}: Thiếu ảnh {anh}.")
            if kiem_tra_kich_thuoc:
                try:
                    with Image.open(anh) as hinh:
                        hop_le = hinh.size == (160, 160) and hinh.mode == "L"
                except OSError as loi:
                    raise ValueError(f"Không đọc được ảnh: {anh}") from loi
                if not hop_le:
                    raise ValueError(f"{anh}: Ảnh phải có kích thước 160 × 160 và chế độ L.")
        ket_qua.append(BanGhiCap(cap.ma_cap, anh1, anh2, cap.nhan, cap.toa_do1, cap.toa_do2))
    return sorted(ket_qua, key=lambda cap: cap.ma_cap)


def thong_ke(ban_ghi: Iterable[BanGhiCap]) -> dict[str, int]:
    """Đếm số cặp theo nhãn nhị phân."""
    so_luong = {"so_cap": 0, "genuine": 0, "impostor": 0}
    for cap in ban_ghi:
        so_luong["so_cap"] += 1
        so_luong["genuine" if cap.nhan == 1 else "impostor"] += 1
    return so_luong


def doi_chieu_bai_bao(thong_ke_db: Mapping[str, int], ten_db: str) -> list[str]:
    """Báo chênh lệch so với số cặp lý thuyết của FVC2002 trong bài báo.

    Chênh lệch không đồng nghĩa dữ liệu hỏng: bản tác giả công bố có thể đã loại
    một số cặp khi sinh mảnh cắt. Hàm chỉ cảnh báo, không dừng chương trình.
    """
    if ten_db not in {"DB1A", "DB3A"}:
        return []
    return [
        f"{ten_db}: {khoa} có {thong_ke_db[khoa]} cặp, số lý thuyết theo bài báo là {ky_vong}."
        for khoa, ky_vong in (("so_cap", 11200), ("genuine", 5600), ("impostor", 5600))
        if thong_ke_db[khoa] != ky_vong
    ]


def ghi_csv(ban_ghi: Iterable[BanGhiCap], duong_dan: str | Path) -> None:
    """Xuất cặp cắt sẵn với tọa độ của cả hai ảnh."""
    with Path(duong_dan).open("w", encoding="utf-8", newline="") as tep:
        bo_ghi = csv.writer(tep)
        bo_ghi.writerow(COT_CAP_CAT)
        for cap in ban_ghi:
            bo_ghi.writerow((cap.ma_cap, cap.anh1, cap.anh2, cap.nhan, *cap.toa_do1, *cap.toa_do2))


def doc_csv(duong_dan: str | Path) -> list[BanGhiCap]:
    """Khôi phục kiểu dữ liệu của bản ghi từ CSV."""
    ket_qua = []
    with Path(duong_dan).open(encoding="utf-8", newline="") as tep:
        bo_doc = csv.DictReader(tep)
        if bo_doc.fieldnames != list(COT_CAP_CAT):
            raise ValueError(f"{duong_dan}: Tiêu đề CSV không hợp lệ.")
        for dong in bo_doc:
            try:
                ket_qua.append(BanGhiCap(
                    int(dong["ma_cap"]), dong["anh1"], dong["anh2"], int(dong["nhan"]),
                    (float(dong["row1"]), float(dong["col1"]), float(dong["theta1"])),
                    (float(dong["row2"]), float(dong["col2"]), float(dong["theta2"])),
                ))
            except (TypeError, ValueError) as loi:
                raise ValueError(f"{duong_dan}: Dòng CSV {bo_doc.line_num} không hợp lệ.") from loi
    return ket_qua


def tao_giao_thuc_cheo(ds_db: Sequence[str]) -> list[LuotDanhGia]:
    """Lần lượt giữ một cơ sở dữ liệu để kiểm thử và dùng phần còn lại chọn ngưỡng."""
    if len(set(ds_db)) < 2:
        raise ValueError("Giao thức chéo cần ít nhất hai cơ sở dữ liệu khác nhau.")
    if len(set(ds_db)) != len(ds_db):
        raise ValueError("Danh sách cơ sở dữ liệu chứa mã lặp.")
    return [
        {"kiem_thu": ten_db, "xac_thuc": [ten_khac for ten_khac in ds_db if ten_khac != ten_db]}
        for ten_db in ds_db
    ]


def chia_theo_nhom(ma_nhom: Iterable[str], ti_le_xac_thuc: float, seed: int) -> dict[str, str]:
    """Chia mã nhóm duy nhất bằng bộ sinh số ngẫu nhiên độc lập."""
    cac_nhom = sorted(set(ma_nhom))
    if len(cac_nhom) < 2:
        raise ValueError("Cần ít nhất hai nhóm để chia tập.")
    if not 0 < ti_le_xac_thuc < 1:
        raise ValueError("Tỉ lệ xác thực phải thuộc khoảng (0, 1).")
    random.Random(seed).shuffle(cac_nhom)
    so_nhom_xac_thuc = max(1, min(len(cac_nhom) - 1, round(ti_le_xac_thuc * len(cac_nhom))))
    return {
        nhom: "xac_thuc" if vi_tri < so_nhom_xac_thuc else "kiem_thu"
        for vi_tri, nhom in enumerate(cac_nhom)
    }


def kiem_tra_khong_trung(nhom_xac_thuc: Iterable[str], nhom_kiem_thu: Iterable[str]) -> None:
    """Phát hiện mã nhóm xuất hiện đồng thời ở hai tập."""
    trung = set(nhom_xac_thuc).intersection(nhom_kiem_thu)
    if trung:
        raise ValueError(f"Các mã nhóm trùng giữa hai tập: {', '.join(sorted(trung))}")


def phan_tich_ten_fvc(ten_tep: str | Path) -> tuple[str, str]:
    """Tách mã ngón và số lần lấy từ tên tệp ảnh FVC."""
    ten = PureWindowsPath(ten_tep).stem
    khop = re.fullmatch(r"([0-9]+)_([0-9]+)", ten)
    if khop is None:
        raise ValueError(f"{ten_tep}: Tên ảnh phải có dạng mã ngón_số lần lấy.")
    return khop[1], khop[2]


def quet_thu_muc_fvc(
    thu_muc: str | Path, duoi: Sequence[str] = (".bmp", ".tif", ".tiff", ".png")
) -> dict[str, list[str]]:
    """Gom ảnh trong thư mục theo ngón và sắp theo số lần lấy."""
    goc = Path(thu_muc)
    duoi_hop_le = {duoi_tep.lower() for duoi_tep in duoi}
    theo_ngon: dict[str, list[tuple[int, str]]] = {}
    for tep in goc.iterdir():
        if tep.is_file() and tep.suffix.lower() in duoi_hop_le:
            ngon, lan_lay = phan_tich_ten_fvc(tep.name)
            theo_ngon.setdefault(ngon, []).append((int(lan_lay), tep.name))
    return {ngon: [ten for _, ten in sorted(anh)] for ngon, anh in sorted(theo_ngon.items())}


@dataclass(frozen=True)
class CapAnh:
    """Lưu đường dẫn ảnh và mã ngón để kiểm tra sự rời nhau giữa hai tập."""

    anh1: str
    anh2: str
    nhan: int
    ngon1: str
    ngon2: str


def sinh_cap_fvc(anh_theo_ngon: Mapping[str, Sequence[str]], seed: int) -> list[CapAnh]:
    """Ghép mỗi cặp genuine có thứ tự với một cặp impostor chung ảnh đầu."""
    if len(anh_theo_ngon) < 2:
        raise ValueError("Cần ít nhất hai ngón trong mỗi tập để sinh cặp impostor.")
    if any(not anh for anh in anh_theo_ngon.values()):
        raise ValueError("Mỗi ngón phải có ít nhất một ảnh.")
    cac_ngon = sorted(anh_theo_ngon)
    bo_sinh = random.Random(seed)
    ket_qua = []
    for ngon in cac_ngon:
        cac_anh = anh_theo_ngon[ngon]
        cac_ngon_khac = [ngon_khac for ngon_khac in cac_ngon if ngon_khac != ngon]
        for vi_tri1, anh1 in enumerate(cac_anh):
            for vi_tri2, anh2 in enumerate(cac_anh):
                if vi_tri1 == vi_tri2:
                    continue
                ngon_khac = bo_sinh.choice(cac_ngon_khac)
                anh_khac = bo_sinh.choice(anh_theo_ngon[ngon_khac])
                ket_qua.append(CapAnh(anh1, anh2, 1, ngon, ngon))
                ket_qua.append(CapAnh(anh1, anh_khac, 0, ngon, ngon_khac))
    return ket_qua


def tao_cap_theo_phan_chia(
    anh_theo_ngon: Mapping[str, Sequence[str]], ti_le_xac_thuc: float, seed: int
) -> dict[str, list[CapAnh]]:
    """Giới hạn nguồn ảnh genuine và impostor trong từng tập đã chia."""
    phan_chia = chia_theo_nhom(anh_theo_ngon, ti_le_xac_thuc, seed)
    xac_thuc = {ngon: anh for ngon, anh in anh_theo_ngon.items() if phan_chia[ngon] == "xac_thuc"}
    kiem_thu = {ngon: anh for ngon, anh in anh_theo_ngon.items() if phan_chia[ngon] == "kiem_thu"}
    kiem_tra_khong_trung(xac_thuc, kiem_thu)
    return {"xac_thuc": sinh_cap_fvc(xac_thuc, seed), "kiem_thu": sinh_cap_fvc(kiem_thu, seed)}


GOC_REPO = Path(__file__).resolve().parents[1]


def doc_cau_hinh(duong_dan: str | Path = GOC_REPO / "configs" / "default.yaml") -> CauHinhGiaoThuc:
    """Đọc mục protocol và bổ sung giá trị mặc định cho các khóa còn thiếu."""
    try:
        with Path(duong_dan).open(encoding="utf-8") as tep:
            noi_dung = yaml.safe_load(tep)
    except FileNotFoundError:
        noi_dung = None
    except yaml.YAMLError as loi:
        raise ValueError(f"{duong_dan}: Cấu hình YAML không hợp lệ.") from loi
    if noi_dung is None:
        noi_dung = {}
    if not isinstance(noi_dung, dict):
        raise ValueError(f"{duong_dan}: Cấu hình phải là ánh xạ.")
    giao_thuc = noi_dung.get("protocol", {})
    if not isinstance(giao_thuc, dict):
        raise ValueError(f"{duong_dan}: Mục protocol phải là ánh xạ.")
    co_so_du_lieu = giao_thuc.get("co_so_du_lieu", {})
    if not isinstance(co_so_du_lieu, dict):
        raise ValueError(f"{duong_dan}: Mục co_so_du_lieu phải là ánh xạ.")
    return {
        **CAU_HINH_MAC_DINH,
        **giao_thuc,
        "co_so_du_lieu": {**CAU_HINH_MAC_DINH["co_so_du_lieu"], **co_so_du_lieu},
    }


def xuat_cap_tho(
    tuy_chon: argparse.Namespace, thu_muc_xuat: Path, cau_hinh: CauHinhGiaoThuc
) -> None:
    """Ghi CSV của từng tập từ ảnh thô đã được chia theo ngón."""
    ti_le = tuy_chon.ti_le_xac_thuc
    if ti_le is None:
        ti_le = cau_hinh["ti_le_xac_thuc"]
    cac_tap = tao_cap_theo_phan_chia(quet_thu_muc_fvc(tuy_chon.fvc_raw), ti_le, cau_hinh["seed"])
    thu_muc_xuat.mkdir(parents=True, exist_ok=True)
    for ten_tap, cac_cap in cac_tap.items():
        dich = thu_muc_xuat / f"pairs_{ten_tap}.csv"
        with dich.open("w", encoding="utf-8", newline="") as tep:
            bo_ghi = csv.writer(tep)
            bo_ghi.writerow(COT_CAP_THO)
            bo_ghi.writerows((cap.anh1, cap.anh2, cap.nhan, cap.ngon1, cap.ngon2) for cap in cac_cap)
        print(f"{ten_tap}: {len(cac_cap)} cặp, đã ghi {dich}")


def xuat_cap_cat(
    tuy_chon: argparse.Namespace, thu_muc_xuat: Path, cau_hinh: CauHinhGiaoThuc
) -> None:
    """Xuất nhãn của từng cơ sở dữ liệu và mô tả các lượt đánh giá chéo."""
    # Fold chéo chỉ có nghĩa khi có từ hai cơ sở dữ liệu trở lên; quét một DB vẫn hợp lệ.
    cac_luot = tao_giao_thuc_cheo(tuy_chon.db) if len(tuy_chon.db) >= 2 else []
    cac_thong_ke = {}
    cac_canh_bao = []
    for ten_db in tuy_chon.db:
        ten_thu_muc = cau_hinh["co_so_du_lieu"][ten_db]
        if tuy_chon.mau:
            ten_thu_muc += "_sample1"
        ban_ghi = quet_co_so_du_lieu(tuy_chon.data_dir / ten_thu_muc, tuy_chon.kiem_tra_kich_thuoc)
        thu_muc_xuat.mkdir(parents=True, exist_ok=True)
        ghi_csv(ban_ghi, thu_muc_xuat / f"{ten_thu_muc}.csv")
        so_luong = thong_ke(ban_ghi)
        cac_thong_ke[ten_db] = so_luong
        print(
            f"{ten_db}: {so_luong['so_cap']} cặp, "
            f"{so_luong['genuine']} genuine, {so_luong['impostor']} impostor."
        )
        for canh_bao in doi_chieu_bai_bao(so_luong, ten_db):
            print(f"Cảnh báo: {canh_bao}", file=sys.stderr)
            cac_canh_bao.append(canh_bao)
    giao_thuc = {
        "seed": cau_hinh["seed"],
        "che_do_nguong": cau_hinh["che_do_nguong"],
        "cac_luot": cac_luot,
        "thong_ke": cac_thong_ke,
        "canh_bao": cac_canh_bao,
        "nguon_nhan": cau_hinh["nguon_nhan"],
    }
    with (thu_muc_xuat / "giao_thuc.json").open("w", encoding="utf-8") as tep:
        json.dump(giao_thuc, tep, ensure_ascii=False, indent=2)
        tep.write("\n")


def main(tham_so: list[str] | None = None) -> int:
    """Chạy giao thức phù hợp với nguồn ảnh đã chọn."""
    bo_phan_tich = argparse.ArgumentParser(description="Chuẩn bị các cặp ảnh để đánh giá JIPNet.")
    nguon = bo_phan_tich.add_mutually_exclusive_group(required=True)
    nguon.add_argument("--db", nargs="+", metavar="MA_DB", help="Các cơ sở ảnh cắt sẵn.")
    nguon.add_argument("--fvc-raw", type=Path, metavar="THU_MUC", help="Thư mục ảnh FVC đặt tên thô.")
    bo_phan_tich.add_argument("--mau", action="store_true", help="Dùng bản FVC2002 mẫu.")
    bo_phan_tich.add_argument("--data-dir", type=Path, default=Path("data"),
                             help="Thư mục chứa dữ liệu và kết quả xuất cặp.")
    bo_phan_tich.add_argument("--kiem-tra-kich-thuoc", action="store_true",
                             help="Kiểm tra ảnh cắt sẵn có kích thước 160 × 160 và chế độ L.")
    bo_phan_tich.add_argument("--ti-le-xac-thuc", type=float, help="Tỉ lệ ngón dành cho xác thực.")
    tuy_chon = bo_phan_tich.parse_args(tham_so)
    try:
        cau_hinh = doc_cau_hinh()
        thu_muc_xuat = tuy_chon.data_dir / "pairs"
        if tuy_chon.fvc_raw is not None:
            xuat_cap_tho(tuy_chon, thu_muc_xuat, cau_hinh)
        else:
            ma_la = set(tuy_chon.db).difference(cau_hinh["co_so_du_lieu"])
            if ma_la:
                raise ValueError(f"Mã cơ sở dữ liệu chưa được cấu hình: {', '.join(sorted(ma_la))}")
            xuat_cap_cat(tuy_chon, thu_muc_xuat, cau_hinh)
    except (OSError, ValueError, ImportError) as loi:
        print(f"Lỗi khi chuẩn bị cặp ảnh: {loi}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # Giữ nguyên dấu tiếng Việt khi Windows chuyển hướng đầu ra.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
