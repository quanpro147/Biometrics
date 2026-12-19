"""Kiểm thử xử lý ZIP và kế hoạch tải bằng dữ liệu cục bộ."""

import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts import download


@pytest.mark.parametrize("ten_thanh_vien", ["../x", "/x", r"C:\x", r"..\x"])
def test_chan_duong_dan_zip(tmp_path, ten_thanh_vien):
    tep = tmp_path / "du_lieu.zip"
    dich = tmp_path / "giai_nen"
    with ZipFile(tep, "w") as tep_zip:
        tep_zip.writestr("goc/info/0.txt", "nhãn giả")
        tep_zip.writestr(ten_thanh_vien, "nội dung giả")
    with pytest.raises(ValueError, match="không an toàn"):
        download.giai_nen_an_toan(tep, dich)
    assert not dich.exists()
    assert not (tmp_path / "x").exists()


def cam_tai(**_):
    pytest.fail("Phép thử không được gọi thao tác tải qua mạng.")


def test_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=cam_tai))
    dich = tmp_path / "data"
    assert download.main(["--what", "fvc2002", "--db", "DB1A", "--mau",
                          "--data-dir", str(dich), "--dry-run"]) == 0
    du_lieu_in = capsys.readouterr().out
    assert "1R2Z0T2D_fCDZX9s3i-o2bWNSjqEZMT_g" in du_lieu_in
    assert "FVC2002_DB1A_160_sample1.zip" in du_lieu_in
    assert not dich.exists()


def test_chuan_hoa_thu_muc_zip(tmp_path, monkeypatch, capsys):
    def tai_gia(id: str, output: str, quiet: bool) -> str:
        assert id == "1R2Z0T2D_fCDZX9s3i-o2bWNSjqEZMT_g"
        with ZipFile(output, "w") as tep_zip:
            tep_zip.writestr("ten_khac/img/0_1.png", "ảnh giả")
            tep_zip.writestr("ten_khac/img/0_2.png", "ảnh giả")
            tep_zip.writestr("ten_khac/info/0.txt", "nhãn giả")
        return output

    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=tai_gia))
    assert download.main(["--what", "fvc2002", "--db", "DB1A", "--mau",
                          "--data-dir", str(tmp_path)]) == 0
    ten_chuan = "FVC2002_DB1A_160_sample1"
    assert (tmp_path / ten_chuan / "info/0.txt").is_file()
    assert (tmp_path / ten_chuan / "img/0_1.png").is_file()
    assert not (tmp_path / ten_chuan / "ten_khac").exists()
    assert (tmp_path / "raw" / f"{ten_chuan}.zip").is_file()
    assert "Cảnh báo" in capsys.readouterr().err


def test_bo_qua_dich_da_ton_tai(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=cam_tai))
    dich = tmp_path / "FVC2002_DB1A_160"
    dich.mkdir()
    assert download.main(["--what", "fvc2002", "--db", "DB1A",
                          "--data-dir", str(tmp_path)]) == 0
    assert "Bỏ qua" in capsys.readouterr().out
    assert not (tmp_path / "raw").exists()


def test_doi_ten_thu_muc_thu_lai_khi_bi_khoa(tmp_path, monkeypatch):
    nguon, dich = tmp_path / "a", tmp_path / "b"
    nguon.mkdir()
    so_lan = []
    goc_rename = Path.rename

    def rename_loi_hai_lan(self, muc_tieu):
        so_lan.append(1)
        if len(so_lan) <= 2:
            raise PermissionError("giả lập tệp bị khóa")
        return goc_rename(self, muc_tieu)

    monkeypatch.setattr(Path, "rename", rename_loi_hai_lan)
    monkeypatch.setattr(download.time, "sleep", lambda _giay: None)
    download.doi_ten_thu_muc(nguon, dich)
    assert dich.is_dir() and len(so_lan) == 3


def test_doi_ten_thu_muc_nem_lai_loi_that(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "rename", lambda self, muc_tieu: (_ for _ in ()).throw(PermissionError("khóa")))
    monkeypatch.setattr(download.time, "sleep", lambda _giay: None)
    with pytest.raises(PermissionError):
        download.doi_ten_thu_muc(tmp_path / "a", tmp_path / "b", so_lan_thu=3)
