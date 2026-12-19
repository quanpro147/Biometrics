"""Kiểm thử giao thức trên cặp ảnh và ảnh thô giả lập."""

import json
from pathlib import Path

import pytest

from src import pairs


def tao_info(tep: Path, nhan: str = "1.0", dong_moi: str = "\n") -> list[str]:
    dong = [
        "File for patch_info. from top to left: img_path1/2, info1/2, gt, "
        "info from left to right: row col theta.",
        f"{tep.stem}_1.png", f"{tep.stem}_2.png", "442.0000 507.0000 -2.0000",
        "406.0000 490.0000 55.0000", nhan,
    ]
    tep.write_bytes((dong_moi.join(dong) + dong_moi).encode("utf-8"))
    return dong


def tao_db(thu_muc: Path) -> Path:
    (thu_muc / "info").mkdir(parents=True)
    (thu_muc / "img").mkdir()
    for ma_cap, nhan in ((10, "0.0"), (2, "1.0")):
        tao_info(thu_muc / "info" / f"{ma_cap}.txt", nhan)
        for so_anh in (1, 2):
            (thu_muc / "img" / f"{ma_cap}_{so_anh}.png").touch()
    return thu_muc


@pytest.mark.parametrize("dong_moi", ["\n", "\r\n"])
def test_doc_info(tmp_path, dong_moi):
    tep = tmp_path / "3203.txt"
    tao_info(tep, "0.0", dong_moi)
    assert pairs.doc_info(tep) == pairs.BanGhiCap(
        3203, "3203_1.png", "3203_2.png", 0, (442.0, 507.0, -2.0), (406.0, 490.0, 55.0)
    )


@pytest.mark.parametrize(
    ("chi_so", "thay_the", "loi"),
    [(5, "2.0", "Nhãn"), (5, None, "6 dòng"), (1, "3_1.png", "Tên ảnh"),
     (3, "1 2", "Tọa độ")],
)
def test_doc_info_sai(tmp_path, chi_so, thay_the, loi):
    tep = tmp_path / "2.txt"
    dong = tao_info(tep)
    if thay_the is None:
        del dong[chi_so]
    else:
        dong[chi_so] = thay_the
    tep.write_text("\n".join(dong), encoding="utf-8")
    with pytest.raises(ValueError, match=loi) as ngoai_le:
        pairs.doc_info(tep)
    assert str(tep) in str(ngoai_le.value)


def test_quet_va_ghi_doc_csv(tmp_path):
    thu_muc_db = tao_db(tmp_path / "db")
    ban_ghi = pairs.quet_co_so_du_lieu(thu_muc_db)
    assert [cap.ma_cap for cap in ban_ghi] == [2, 10]
    assert ban_ghi[0].anh1 == "img/2_1.png"
    assert ban_ghi[0].anh2 == "img/2_2.png"
    thong_ke = pairs.thong_ke(ban_ghi)
    assert thong_ke == {"so_cap": 2, "genuine": 1, "impostor": 1}
    assert len(pairs.doi_chieu_bai_bao(thong_ke, "DB1A")) == 3
    assert pairs.doi_chieu_bai_bao({"so_cap": 11200, "genuine": 5600, "impostor": 5600}, "DB3A") == []
    tep_csv = tmp_path / "cap.csv"
    pairs.ghi_csv(ban_ghi, tep_csv)
    assert pairs.doc_csv(tep_csv) == ban_ghi
    (thu_muc_db / "img/2_1.png").unlink()
    with pytest.raises(ValueError, match="Thiếu ảnh"):
        pairs.quet_co_so_du_lieu(thu_muc_db)


@pytest.mark.parametrize(("kich_thuoc", "che_do"), [((159, 160), "L"), ((160, 160), "RGB")])
def test_kiem_tra_kich_thuoc(tmp_path, kich_thuoc, che_do):
    pytest.importorskip("PIL")
    from PIL import Image

    thu_muc_db = tao_db(tmp_path / "db")
    for tep in (thu_muc_db / "img").iterdir():
        Image.new("L", (160, 160)).save(tep)
    assert len(pairs.quet_co_so_du_lieu(thu_muc_db, kiem_tra_kich_thuoc=True)) == 2
    Image.new(che_do, kich_thuoc).save(thu_muc_db / "img/2_1.png")
    with pytest.raises(ValueError, match="160 × 160"):
        pairs.quet_co_so_du_lieu(thu_muc_db, kiem_tra_kich_thuoc=True)


def test_tao_giao_thuc_cheo():
    assert pairs.tao_giao_thuc_cheo(["DB1A", "DB3A"]) == [
        {"kiem_thu": "DB1A", "xac_thuc": ["DB3A"]},
        {"kiem_thu": "DB3A", "xac_thuc": ["DB1A"]},
    ]
    with pytest.raises(ValueError, match="ít nhất hai"):
        pairs.tao_giao_thuc_cheo(["DB1A"])


def test_chia_theo_nhom():
    nhom = [str(so) for so in range(20)]
    phan_chia = pairs.chia_theo_nhom(nhom, 0.3, 7)
    assert phan_chia == pairs.chia_theo_nhom(nhom[::-1] + nhom[:2], 0.3, 7)
    assert phan_chia != pairs.chia_theo_nhom(nhom, 0.3, 8)
    xac_thuc = {ma for ma, tap in phan_chia.items() if tap == "xac_thuc"}
    kiem_thu = {ma for ma, tap in phan_chia.items() if tap == "kiem_thu"}
    pairs.kiem_tra_khong_trung(xac_thuc, kiem_thu)
    assert len(xac_thuc) == 6
    assert xac_thuc | kiem_thu == set(nhom)
    with pytest.raises(ValueError, match="a, b"):
        pairs.kiem_tra_khong_trung(["b", "a"], ["a", "b", "c"])


@pytest.mark.parametrize("ti_le", [0.001, 0.999])
def test_chia_giu_hai_tap(ti_le):
    assert set(pairs.chia_theo_nhom(["1", "2"], ti_le, 7).values()) == {"xac_thuc", "kiem_thu"}


@pytest.mark.parametrize(("nhom", "ti_le"), [(["1", "1"], 0.3), (["1", "2"], 0), (["1", "2"], 1)])
def test_chia_dau_vao_sai(nhom, ti_le):
    with pytest.raises(ValueError):
        pairs.chia_theo_nhom(nhom, ti_le, 7)


@pytest.mark.parametrize("ten", ["12_3.tif", "12_3", "db/12_3.tif", r"db\12_3.tif"])
def test_phan_tich_ten_fvc(ten):
    assert pairs.phan_tich_ten_fvc(ten) == ("12", "3")
    with pytest.raises(ValueError, match="Tên ảnh"):
        pairs.phan_tich_ten_fvc("12_3_1.tif")


def test_quet_thu_muc_fvc(tmp_path):
    for ten in ("1_10.TIF", "1_2.bmp", "1_1.png", "2_1.tiff", "ghi_chu.txt"):
        (tmp_path / ten).touch()
    assert pairs.quet_thu_muc_fvc(tmp_path) == {
        "1": ["1_1.png", "1_2.bmp", "1_10.TIF"], "2": ["2_1.tiff"],
    }


def test_sinh_cap_fvc():
    anh = {"1": ["1_1.bmp", "1_2.bmp", "1_3.bmp"], "2": ["2_1.bmp", "2_2.bmp"]}
    cac_cap = pairs.sinh_cap_fvc(anh, 7)
    genuine = [cap for cap in cac_cap if cap.nhan == 1]
    impostor = [cap for cap in cac_cap if cap.nhan == 0]
    assert len(genuine) == len(impostor) == 3 * 2 + 2 * 1
    assert {(cap.anh1, cap.anh2) for cap in genuine} == {
        (anh1, anh2) for cac_anh in anh.values() for anh1 in cac_anh for anh2 in cac_anh
        if anh1 != anh2
    }
    for cap_that, cap_khac in zip(genuine, impostor):
        assert cap_that.anh1 == cap_khac.anh1
        assert cap_khac.ngon1 != cap_khac.ngon2
        assert cap_khac.anh2 in anh[cap_khac.ngon2]
    assert cac_cap == pairs.sinh_cap_fvc(anh, 7)
    with pytest.raises(ValueError, match="ít nhất hai ngón"):
        pairs.sinh_cap_fvc({"1": anh["1"]}, 7)


def test_tao_cap_theo_phan_chia():
    anh = {str(so): [f"{so}_1.bmp", f"{so}_2.bmp"] for so in range(10)}
    phan_chia = pairs.chia_theo_nhom(anh, 0.3, 7)
    cac_tap = pairs.tao_cap_theo_phan_chia(anh, 0.3, 7)
    assert set(cac_tap) == {"xac_thuc", "kiem_thu"}
    for ten_tap, cac_cap in cac_tap.items():
        assert {ma for cap in cac_cap for ma in (cap.ngon1, cap.ngon2)} == {
            ma for ma, tap in phan_chia.items() if tap == ten_tap
        }
        assert all(phan_chia[cap.ngon1] == phan_chia[cap.ngon2] == ten_tap for cap in cac_cap)


def test_cli_cap_cat(tmp_path):
    for ten_db in ("DB1A", "DB3A"):
        tao_db(tmp_path / f"FVC2002_{ten_db}_160_sample1")
    assert pairs.main(["--db", "DB1A", "DB3A", "--mau", "--data-dir", str(tmp_path)]) == 0
    thu_muc_xuat = tmp_path / "pairs"
    assert len(pairs.doc_csv(thu_muc_xuat / "FVC2002_DB1A_160_sample1.csv")) == 2
    giao_thuc = json.loads((thu_muc_xuat / "giao_thuc.json").read_text(encoding="utf-8"))
    assert giao_thuc["seed"] == 7
    assert giao_thuc["nguon_nhan"] == "info"
    assert giao_thuc["cac_luot"] == pairs.tao_giao_thuc_cheo(["DB1A", "DB3A"])
    assert len(giao_thuc["canh_bao"]) == 6


def test_cli_cap_tho(tmp_path):
    anh = tmp_path / "anh"
    anh.mkdir()
    for ngon in range(1, 5):
        for lan_lay in (1, 2):
            (anh / f"{ngon}_{lan_lay}.bmp").touch()
    assert pairs.main([
        "--fvc-raw", str(anh), "--ti-le-xac-thuc", "0.5", "--data-dir", str(tmp_path)
    ]) == 0
    for tap in ("xac_thuc", "kiem_thu"):
        tep = tmp_path / "pairs" / f"pairs_{tap}.csv"
        assert len(tep.read_text(encoding="utf-8").splitlines()) == 9


def test_cli_mot_db_khong_co_fold_cheo(tmp_path):
    tao_db(tmp_path / "FVC2002_DB1A_160_sample1")
    assert pairs.main(["--db", "DB1A", "--mau", "--data-dir", str(tmp_path)]) == 0
    giao_thuc = json.loads((tmp_path / "pairs" / "giao_thuc.json").read_text(encoding="utf-8"))
    assert giao_thuc["cac_luot"] == []
