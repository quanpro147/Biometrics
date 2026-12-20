"""Kiểm thử giao thức trên cặp ảnh và ảnh thô giả lập."""

import json
from pathlib import Path

import pytest

from src import pairs


def make_info(file: Path, label: str = "1.0", newline: str = "\n") -> list[str]:
    lines = [
        "File for patch_info. from top to left: img_path1/2, info1/2, gt, "
        "info from left to right: row col theta.",
        f"{file.stem}_1.png", f"{file.stem}_2.png", "442.0000 507.0000 -2.0000",
        "406.0000 490.0000 55.0000", label,
    ]
    file.write_bytes((newline.join(lines) + newline).encode("utf-8"))
    return lines


def make_db(folder: Path) -> Path:
    (folder / "info").mkdir(parents=True)
    (folder / "img").mkdir()
    for pair_id, label in ((10, "0.0"), (2, "1.0")):
        make_info(folder / "info" / f"{pair_id}.txt", label)
        for index in (1, 2):
            (folder / "img" / f"{pair_id}_{index}.png").touch()
    return folder


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_read_info(tmp_path, newline):
    file = tmp_path / "3203.txt"
    make_info(file, "0.0", newline)
    assert pairs.read_info(file) == pairs.PatchPair(
        3203, "3203_1.png", "3203_2.png", 0, (442.0, 507.0, -2.0), (406.0, 490.0, 55.0)
    )


@pytest.mark.parametrize(
    ("index", "replacement", "message"),
    [(5, "2.0", "Nhãn"), (5, None, "6 dòng"), (1, "3_1.png", "Tên ảnh"),
     (3, "1 2", "Tọa độ")],
)
def test_read_info_invalid(tmp_path, index, replacement, message):
    file = tmp_path / "2.txt"
    lines = make_info(file)
    if replacement is None:
        del lines[index]
    else:
        lines[index] = replacement
    file.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match=message) as error:
        pairs.read_info(file)
    assert str(file) in str(error.value)


def test_scan_database_and_csv_roundtrip(tmp_path):
    db_dir = make_db(tmp_path / "db")
    scanned = pairs.scan_database(db_dir)
    assert [pair.pair_id for pair in scanned] == [2, 10]
    assert scanned[0].img1 == "img/2_1.png"
    assert scanned[0].img2 == "img/2_2.png"
    counts = pairs.count_pairs(scanned)
    assert counts == {"n_pairs": 2, "genuine": 1, "impostor": 1}
    assert len(pairs.compare_with_expected(counts, "DB1A")) == 3
    csv_file = tmp_path / "pairs.csv"
    pairs.write_pairs_csv(scanned, csv_file)
    assert pairs.read_pairs_csv(csv_file) == scanned
    (db_dir / "img/2_1.png").unlink()
    with pytest.raises(ValueError, match="Thiếu ảnh"):
        pairs.scan_database(db_dir)


@pytest.mark.parametrize(("size", "mode"), [((159, 160), "L"), ((160, 160), "RGB")])
def test_scan_database_check_size(tmp_path, size, mode):
    pytest.importorskip("PIL")
    from PIL import Image

    db_dir = make_db(tmp_path / "db")
    for file in (db_dir / "img").iterdir():
        Image.new("L", (160, 160)).save(file)
    assert len(pairs.scan_database(db_dir, check_size=True)) == 2
    Image.new(mode, size).save(db_dir / "img/2_1.png")
    with pytest.raises(ValueError, match="160 × 160"):
        pairs.scan_database(db_dir, check_size=True)


def test_compare_with_expected_uses_sample_counts():
    full = {"n_pairs": 11200, "genuine": 5600, "impostor": 5600}
    sample = {"n_pairs": 4000, "genuine": 2000, "impostor": 2000}
    assert pairs.compare_with_expected(full, "DB3A") == []
    assert pairs.compare_with_expected(sample, "DB3A", sample=True) == []
    assert len(pairs.compare_with_expected(sample, "DB3A")) == 3


def test_make_cross_folds():
    assert pairs.make_cross_folds(["DB1A", "DB3A"]) == [
        {"test": "DB1A", "val": ["DB3A"]},
        {"test": "DB3A", "val": ["DB1A"]},
    ]
    with pytest.raises(ValueError, match="ít nhất hai"):
        pairs.make_cross_folds(["DB1A"])


def test_split_groups():
    groups = [str(n) for n in range(20)]
    split = pairs.split_groups(groups, 0.3, 7)
    assert split == pairs.split_groups(groups[::-1] + groups[:2], 0.3, 7)
    assert split != pairs.split_groups(groups, 0.3, 8)
    val = {g for g, name in split.items() if name == "val"}
    test = {g for g, name in split.items() if name == "test"}
    pairs.check_disjoint(val, test)
    assert len(val) == 6
    assert val | test == set(groups)
    with pytest.raises(ValueError, match="a, b"):
        pairs.check_disjoint(["b", "a"], ["a", "b", "c"])


@pytest.mark.parametrize("ratio", [0.001, 0.999])
def test_split_groups_keeps_both_sets(ratio):
    assert set(pairs.split_groups(["1", "2"], ratio, 7).values()) == {"val", "test"}


@pytest.mark.parametrize(("groups", "ratio"), [(["1", "1"], 0.3), (["1", "2"], 0), (["1", "2"], 1)])
def test_split_groups_invalid(groups, ratio):
    with pytest.raises(ValueError):
        pairs.split_groups(groups, ratio, 7)


@pytest.mark.parametrize("name", ["12_3.tif", "12_3", "db/12_3.tif", r"db\12_3.tif"])
def test_parse_fvc_name(name):
    assert pairs.parse_fvc_name(name) == ("12", "3")
    with pytest.raises(ValueError, match="Tên ảnh"):
        pairs.parse_fvc_name("12_3_1.tif")


def test_scan_raw_dir(tmp_path):
    for name in ("1_10.TIF", "1_2.bmp", "1_1.png", "2_1.tiff", "ghi_chu.txt"):
        (tmp_path / name).touch()
    assert pairs.scan_raw_dir(tmp_path) == {
        "1": ["1_1.png", "1_2.bmp", "1_10.TIF"], "2": ["2_1.tiff"],
    }


def test_scan_raw_dir_merges_zero_padded_fingers(tmp_path):
    for name in ("1_1.bmp", "01_2.bmp", "2_1.bmp"):
        (tmp_path / name).touch()
    assert pairs.scan_raw_dir(tmp_path) == {"1": ["1_1.bmp", "01_2.bmp"], "2": ["2_1.bmp"]}


@pytest.mark.parametrize("duplicate", ["1_1.png", "01_1.bmp"])
def test_scan_raw_dir_rejects_duplicate_impression(tmp_path, duplicate):
    for name in ("1_1.bmp", duplicate):
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="cùng một ngón"):
        pairs.scan_raw_dir(tmp_path)


def test_make_raw_pairs():
    images = {"1": ["1_1.bmp", "1_2.bmp", "1_3.bmp"], "2": ["2_1.bmp", "2_2.bmp"]}
    raw_pairs = pairs.make_raw_pairs(images, 7)
    genuine = [p for p in raw_pairs if p.label == 1]
    impostor = [p for p in raw_pairs if p.label == 0]
    assert len(genuine) == len(impostor) == 3 * 2 + 2 * 1
    assert {(p.img1, p.img2) for p in genuine} == {
        (a, b) for group in images.values() for a in group for b in group if a != b
    }
    for real, fake in zip(genuine, impostor):
        assert real.img1 == fake.img1
        assert fake.finger1 != fake.finger2
        assert fake.img2 in images[fake.finger2]
    assert raw_pairs == pairs.make_raw_pairs(images, 7)
    with pytest.raises(ValueError, match="ít nhất hai ngón"):
        pairs.make_raw_pairs({"1": images["1"]}, 7)


def test_make_split_pairs():
    images = {str(n): [f"{n}_1.bmp", f"{n}_2.bmp"] for n in range(10)}
    split = pairs.split_groups(images, 0.3, 7)
    by_set = pairs.make_split_pairs(images, 0.3, 7)
    assert set(by_set) == {"val", "test"}
    for set_name, raw_pairs in by_set.items():
        assert {f for p in raw_pairs for f in (p.finger1, p.finger2)} == {
            f for f, name in split.items() if name == set_name
        }
        assert all(split[p.finger1] == split[p.finger2] == set_name for p in raw_pairs)


def test_cli_patch_pairs(tmp_path):
    for db in ("DB1A", "DB3A"):
        make_db(tmp_path / f"FVC2002_{db}_160_sample1")
    assert pairs.main(["--db", "DB1A", "DB3A", "--sample", "--data-dir", str(tmp_path)]) == 0
    out_dir = tmp_path / "pairs"
    assert len(pairs.read_pairs_csv(out_dir / "FVC2002_DB1A_160_sample1.csv")) == 2
    protocol = json.loads((out_dir / "protocol_sample1.json").read_text(encoding="utf-8"))
    assert protocol["seed"] == 7
    assert protocol["label_source"] == "info"
    assert protocol["folds"] == pairs.make_cross_folds(["DB1A", "DB3A"])
    assert len(protocol["warnings"]) == 6


def test_cli_raw_pairs(tmp_path):
    # Hai bộ cùng tên DB2_A phải ghi ra tệp riêng, không đè lên nhau.
    for dataset, n_fingers in (("FVC2004", 4), ("FVC2006", 6)):
        raw_dir = tmp_path / dataset / "DB2_A"
        raw_dir.mkdir(parents=True)
        for finger in range(1, n_fingers + 1):
            for impression in (1, 2):
                (raw_dir / f"{finger}_{impression}.bmp").touch()
        assert pairs.main([
            "--fvc-raw", str(raw_dir), "--val-ratio", "0.5", "--data-dir", str(tmp_path)
        ]) == 0
    for dataset, n_lines in (("FVC2004", 9), ("FVC2006", 13)):
        for set_name in ("val", "test"):
            csv_file = tmp_path / "pairs" / f"{dataset}_DB2_A_{set_name}.csv"
            assert len(csv_file.read_text(encoding="utf-8").splitlines()) == n_lines


def test_raw_dataset_name_outside_data_dir(tmp_path):
    assert pairs.raw_dataset_name(tmp_path / "other" / "DB2_A", tmp_path / "data") == "DB2_A"


def test_cli_single_db_keeps_existing_protocol(tmp_path):
    make_db(tmp_path / "FVC2002_DB1A_160")
    protocol_file = tmp_path / "pairs" / "protocol.json"
    protocol_file.parent.mkdir()
    protocol_file.write_text("{}", encoding="utf-8")
    assert pairs.main(["--db", "DB1A", "--data-dir", str(tmp_path)]) == 0
    assert (tmp_path / "pairs" / "FVC2002_DB1A_160.csv").is_file()
    assert protocol_file.read_text(encoding="utf-8") == "{}"
