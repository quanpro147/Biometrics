"""Kiểm thử xử lý ZIP và kế hoạch tải bằng dữ liệu cục bộ."""

import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts import download

SAMPLE_ID = "1R2Z0T2D_fCDZX9s3i-o2bWNSjqEZMT_g"


@pytest.mark.parametrize("member", ["../x", "/x", r"C:\x", r"..\x"])
def test_safe_extract_blocks_unsafe_paths(tmp_path, member):
    zip_file = tmp_path / "data.zip"
    dest = tmp_path / "extracted"
    with ZipFile(zip_file, "w") as archive:
        archive.writestr("root/info/0.txt", "nhãn giả")
        archive.writestr(member, "nội dung giả")
    with pytest.raises(ValueError, match="không an toàn"):
        download.safe_extract(zip_file, dest)
    assert not dest.exists()
    assert not (tmp_path / "x").exists()


def forbid_download(**_):
    pytest.fail("Phép thử không được gọi thao tác tải qua mạng.")


def test_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=forbid_download))
    data_dir = tmp_path / "data"
    assert download.main(["--what", "fvc2002", "--db", "DB1A", "--sample",
                          "--data-dir", str(data_dir), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert SAMPLE_ID in out
    assert "FVC2002_DB1A_160_sample1.zip" in out
    assert not data_dir.exists()


def test_default_data_dir_does_not_depend_on_cwd(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert download.main(["--what", "fvc2002", "--db", "DB1A", "--dry-run"]) == 0
    assert str(download.REPO_ROOT / "data" / "raw") in capsys.readouterr().out


def test_extract_normalizes_root_dir(tmp_path, monkeypatch, capsys):
    def fake_download(id: str, output: str, quiet: bool) -> str:
        assert id == SAMPLE_ID
        with ZipFile(output, "w") as archive:
            archive.writestr("other_name/img/0_1.png", "ảnh giả")
            archive.writestr("other_name/img/0_2.png", "ảnh giả")
            archive.writestr("other_name/info/0.txt", "nhãn giả")
        return output

    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=fake_download))
    assert download.main(["--what", "fvc2002", "--db", "DB1A", "--sample",
                          "--data-dir", str(tmp_path)]) == 0
    name = "FVC2002_DB1A_160_sample1"
    assert (tmp_path / name / "info/0.txt").is_file()
    assert (tmp_path / name / "img/0_1.png").is_file()
    assert not (tmp_path / name / "other_name").exists()
    assert (tmp_path / "raw" / f"{name}.zip").is_file()
    assert "Cảnh báo" in capsys.readouterr().err


def test_skip_existing_destination(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=forbid_download))
    (tmp_path / "FVC2002_DB1A_160").mkdir()
    assert download.main(["--what", "fvc2002", "--db", "DB1A",
                          "--data-dir", str(tmp_path)]) == 0
    assert "Bỏ qua" in capsys.readouterr().out
    assert not (tmp_path / "raw").exists()


def test_rename_with_retry_recovers_when_locked(tmp_path, monkeypatch):
    src, dst = tmp_path / "a", tmp_path / "b"
    src.mkdir()
    calls = []
    original_rename = Path.rename

    def rename_fail_twice(self, target):
        calls.append(1)
        if len(calls) <= 2:
            raise PermissionError("giả lập tệp bị khóa")
        return original_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename_fail_twice)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)
    download.rename_with_retry(src, dst)
    assert dst.is_dir() and len(calls) == 3


def test_rename_with_retry_reraises_real_error(tmp_path, monkeypatch):
    def always_locked(self, target):
        raise PermissionError("khóa")

    monkeypatch.setattr(Path, "rename", always_locked)
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)
    with pytest.raises(PermissionError):
        download.rename_with_retry(tmp_path / "a", tmp_path / "b", retries=3)
