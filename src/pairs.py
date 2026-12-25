"""Đọc nhãn cặp ảnh và chuẩn bị giao thức đánh giá vân tay.

Hai nguồn dữ liệu được hỗ trợ:
  * ảnh cắt sẵn của tác giả (img/ và info/): nhãn lấy từ info, vì info không có
    mã ngón nên ngưỡng được chọn chéo giữa hai cơ sở dữ liệu;
  * ảnh thô đặt tên {ngón}_{lần lấy} (FVC2002 DB2_A, ...): chia theo ngón để hai tập
    validation và test không chung đối tượng.
"""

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


class Fold(TypedDict):
    test: str
    val: list[str]


class ProtocolConfig(TypedDict):
    seed: int
    val_ratio: float
    threshold_mode: str
    label_source: str
    databases: dict[str, str]


DEFAULT_CONFIG: ProtocolConfig = {
    "seed": 7,
    "val_ratio": 0.3,
    "threshold_mode": "cross_database",
    "label_source": "info",
    "databases": {"DB1A": "FVC2002_DB1A_160", "DB3A": "FVC2002_DB3A_160"},
}
PATCH_COLUMNS = (
    "pair_id", "img1", "img2", "label", "row1", "col1", "theta1", "row2", "col2", "theta2",
)
RAW_COLUMNS = ("img1", "img2", "label", "finger1", "finger2")
REPO_ROOT = Path(__file__).resolve().parents[1]
# Bản đầy đủ: số lý thuyết theo bài báo. Bản mẫu: số cặp trong tệp tác giả công bố.
EXPECTED_COUNTS = {
    False: {"n_pairs": 11200, "genuine": 5600, "impostor": 5600},
    True: {"n_pairs": 4000, "genuine": 2000, "impostor": 2000},
}


@dataclass(frozen=True)
class PatchPair:
    """Một cặp ảnh cắt sẵn: nhãn (1 = genuine, 0 = impostor) và tư thế (row, col, theta)."""

    pair_id: int
    img1: str
    img2: str
    label: int
    pose1: tuple[float, float, float]
    pose2: tuple[float, float, float]


@dataclass(frozen=True)
class RawPair:
    """Một cặp ảnh thô kèm mã ngón, dùng để kiểm tra hai tập không chung ngón."""

    img1: str
    img2: str
    label: int
    finger1: str
    finger2: str


def read_info(path: str | Path) -> PatchPair:
    """Đọc tệp info sáu dòng của tác giả và đối chiếu tên ảnh với mã cặp."""
    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeError as error:
        raise ValueError(f"{path}: Nội dung phải dùng mã hóa UTF-8.") from error
    if len(lines) != 6:
        raise ValueError(f"{path}: Tệp thông tin phải có đúng 6 dòng.")
    if not re.fullmatch(r"[0-9]+", path.stem):
        raise ValueError(f"{path}: Tên tệp phải là mã cặp dạng số.")
    img1, img2 = lines[1].strip(), lines[2].strip()
    if (img1, img2) != (f"{path.stem}_1.png", f"{path.stem}_2.png"):
        raise ValueError(f"{path}: Tên ảnh không khớp với mã cặp.")
    try:
        row1, col1, theta1 = map(float, lines[3].split())
        row2, col2, theta2 = map(float, lines[4].split())
        label = float(lines[5])
    except ValueError as error:
        raise ValueError(f"{path}: Tọa độ phải gồm ba số và nhãn phải là số.") from error
    if label not in {0, 1}:
        raise ValueError(f"{path}: Nhãn phải bằng 0 hoặc 1.")
    return PatchPair(int(path.stem), img1, img2, int(label),
                     (row1, col1, theta1), (row2, col2, theta2))


def scan_database(db_dir: str | Path, check_size: bool = False) -> list[PatchPair]:
    """Đọc mọi cặp trong một cơ sở dữ liệu cắt sẵn và kiểm tra các ảnh được tham chiếu."""
    db_dir = Path(db_dir)
    if not (db_dir / "info").is_dir():
        raise ValueError(f"Thiếu thư mục thông tin: {db_dir / 'info'}")
    if check_size:
        from PIL import Image

    pairs = []
    for info_file in (db_dir / "info").glob("*.txt"):
        pair = read_info(info_file)
        img1, img2 = f"img/{pair.img1}", f"img/{pair.img2}"
        for name in (img1, img2):
            image_path = db_dir / name
            if not image_path.is_file():
                raise ValueError(f"{info_file}: Thiếu ảnh {image_path}.")
            if check_size:
                try:
                    with Image.open(image_path) as image:
                        valid = image.size == (160, 160) and image.mode == "L"
                except OSError as error:
                    raise ValueError(f"Không đọc được ảnh: {image_path}") from error
                if not valid:
                    raise ValueError(f"{image_path}: Ảnh phải có kích thước 160 × 160 và chế độ L.")
        pairs.append(PatchPair(pair.pair_id, img1, img2, pair.label, pair.pose1, pair.pose2))
    return sorted(pairs, key=lambda pair: pair.pair_id)


def count_pairs(pairs: Iterable[PatchPair]) -> dict[str, int]:
    counts = {"n_pairs": 0, "genuine": 0, "impostor": 0}
    for pair in pairs:
        counts["n_pairs"] += 1
        counts["genuine" if pair.label == 1 else "impostor"] += 1
    return counts


def compare_with_expected(counts: Mapping[str, int], db: str, sample: bool = False) -> list[str]:
    """Báo chênh lệch so với số cặp dự kiến của FVC2002 (bản đầy đủ hoặc bản mẫu).

    Chênh lệch không đồng nghĩa dữ liệu hỏng: bản tác giả công bố có thể đã loại
    một số cặp khi sinh mảnh cắt. Hàm chỉ cảnh báo, không dừng chương trình.
    """
    if db not in {"DB1A", "DB3A"}:
        return []
    return [
        f"{db}: {key} là {counts[key]}, số dự kiến là {expected}."
        for key, expected in EXPECTED_COUNTS[sample].items()
        if counts[key] != expected
    ]


def write_pairs_csv(pairs: Iterable[PatchPair], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(PATCH_COLUMNS)
        for pair in pairs:
            writer.writerow((pair.pair_id, pair.img1, pair.img2, pair.label, *pair.pose1, *pair.pose2))


def read_pairs_csv(path: str | Path) -> list[PatchPair]:
    pairs = []
    with Path(path).open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(PATCH_COLUMNS):
            raise ValueError(f"{path}: Tiêu đề CSV không hợp lệ.")
        for row in reader:
            try:
                pairs.append(PatchPair(
                    int(row["pair_id"]), row["img1"], row["img2"], int(row["label"]),
                    (float(row["row1"]), float(row["col1"]), float(row["theta1"])),
                    (float(row["row2"]), float(row["col2"]), float(row["theta2"])),
                ))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}: Dòng CSV {reader.line_num} không hợp lệ.") from error
    return pairs


def make_cross_folds(databases: Sequence[str]) -> list[Fold]:
    """Chọn ngưỡng chéo: lần lượt giữ một cơ sở dữ liệu làm test, phần còn lại làm validation."""
    if len(set(databases)) < 2:
        raise ValueError("Giao thức chéo cần ít nhất hai cơ sở dữ liệu khác nhau.")
    if len(set(databases)) != len(databases):
        raise ValueError("Danh sách cơ sở dữ liệu chứa mã lặp.")
    return [
        {"test": db, "val": [other for other in databases if other != db]}
        for db in databases
    ]


def split_groups(groups: Iterable[str], val_ratio: float, seed: int) -> dict[str, str]:
    """Chia các mã nhóm (ngón) duy nhất thành "val" và "test", tái lập được theo seed."""
    unique = sorted(set(groups))
    if len(unique) < 2:
        raise ValueError("Cần ít nhất hai nhóm để chia tập.")
    if not 0 < val_ratio < 1:
        raise ValueError("Tỉ lệ validation phải thuộc khoảng (0, 1).")
    random.Random(seed).shuffle(unique)
    n_val = max(1, min(len(unique) - 1, round(val_ratio * len(unique))))
    return {group: "val" if index < n_val else "test" for index, group in enumerate(unique)}


def check_disjoint(val_groups: Iterable[str], test_groups: Iterable[str]) -> None:
    overlap = set(val_groups).intersection(test_groups)
    if overlap:
        raise ValueError(f"Các mã nhóm trùng giữa hai tập: {', '.join(sorted(overlap))}")


def parse_fvc_name(filename: str | Path) -> tuple[str, str]:
    """Tách (mã ngón, số lần lấy) từ tên ảnh FVC dạng {ngón}_{lần lấy}."""
    stem = PureWindowsPath(filename).stem
    match = re.fullmatch(r"([0-9]+)_([0-9]+)", stem)
    if match is None:
        raise ValueError(f"{filename}: Tên ảnh phải có dạng mã ngón_số lần lấy.")
    return match[1], match[2]


def scan_raw_dir(
    folder: str | Path, suffixes: Sequence[str] = (".bmp", ".tif", ".tiff", ".png")
) -> dict[str, list[str]]:
    """Gom ảnh trong thư mục theo ngón, sắp theo số lần lấy.

    Mã ngón được chuẩn hóa ("01" và "1" là một ngón) và mỗi lần lấy chỉ được có
    một ảnh; nếu không, một ngón có thể lọt vào cả hai tập hoặc bị ghép với chính nó.
    """
    valid_suffixes = {suffix.lower() for suffix in suffixes}
    by_finger: dict[str, dict[int, str]] = {}
    for file in sorted(Path(folder).iterdir()):
        if file.is_file() and file.suffix.lower() in valid_suffixes:
            finger, impression = parse_fvc_name(file.name)
            images = by_finger.setdefault(str(int(finger)), {})
            previous = images.setdefault(int(impression), file.name)
            if previous != file.name:
                raise ValueError(f"{folder}: {previous} và {file.name} cùng một ngón và lần lấy.")
    return {finger: [images[i] for i in sorted(images)] for finger, images in sorted(by_finger.items())}


def make_raw_pairs(images_by_finger: Mapping[str, Sequence[str]], seed: int) -> list[RawPair]:
    """Sinh mọi cặp genuine có thứ tự; mỗi cặp đi kèm một cặp impostor chung ảnh đầu.

    Ảnh thứ hai của cặp impostor lấy ngẫu nhiên từ một ngón khác, theo giao thức
    của bài báo (mục IV-B).
    """
    if len(images_by_finger) < 2:
        raise ValueError("Cần ít nhất hai ngón trong mỗi tập để sinh cặp impostor.")
    if any(not images for images in images_by_finger.values()):
        raise ValueError("Mỗi ngón phải có ít nhất một ảnh.")
    fingers = sorted(images_by_finger)
    rng = random.Random(seed)
    pairs = []
    for finger in fingers:
        images = images_by_finger[finger]
        other_fingers = [other for other in fingers if other != finger]
        for i, img1 in enumerate(images):
            for j, img2 in enumerate(images):
                if i == j:
                    continue
                other = rng.choice(other_fingers)
                other_img = rng.choice(images_by_finger[other])
                pairs.append(RawPair(img1, img2, 1, finger, finger))
                pairs.append(RawPair(img1, other_img, 0, finger, other))
    return pairs


def make_split_pairs(
    images_by_finger: Mapping[str, Sequence[str]], val_ratio: float, seed: int
) -> dict[str, list[RawPair]]:
    """Chia ngón thành val/test rồi sinh cặp trong từng tập, đảm bảo hai tập rời nhau."""
    split = split_groups(images_by_finger, val_ratio, seed)
    val = {finger: images for finger, images in images_by_finger.items() if split[finger] == "val"}
    test = {finger: images for finger, images in images_by_finger.items() if split[finger] == "test"}
    check_disjoint(val, test)
    return {"val": make_raw_pairs(val, seed), "test": make_raw_pairs(test, seed)}


def load_config(path: str | Path = REPO_ROOT / "configs" / "default.yaml") -> ProtocolConfig:
    """Đọc mục protocol trong YAML và bổ sung giá trị mặc định cho các khóa còn thiếu."""
    try:
        with Path(path).open(encoding="utf-8") as file:
            content = yaml.safe_load(file)
    except FileNotFoundError:
        content = None
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: Cấu hình YAML không hợp lệ.") from error
    if content is None:
        content = {}
    if not isinstance(content, dict):
        raise ValueError(f"{path}: Cấu hình phải là ánh xạ.")
    protocol = content.get("protocol", {})
    if not isinstance(protocol, dict):
        raise ValueError(f"{path}: Mục protocol phải là ánh xạ.")
    databases = protocol.get("databases", {})
    if not isinstance(databases, dict):
        raise ValueError(f"{path}: Mục databases phải là ánh xạ.")
    return {
        **DEFAULT_CONFIG,
        **protocol,
        "databases": {**DEFAULT_CONFIG["databases"], **databases},
    }


def raw_dataset_name(raw_dir: Path, data_dir: Path) -> str:
    """Đặt tên theo đường dẫn trong data_dir: FVC2002/DB2_A thành FVC2002_DB2_A."""
    raw_dir, data_dir = raw_dir.resolve(), data_dir.resolve()
    if raw_dir != data_dir and raw_dir.is_relative_to(data_dir):
        return "_".join(raw_dir.relative_to(data_dir).parts)
    return raw_dir.name


def export_raw_pairs(args: argparse.Namespace, out_dir: Path, config: ProtocolConfig) -> None:
    """Chia ảnh thô theo ngón và ghi <tên bộ>_val.csv, <tên bộ>_test.csv."""
    val_ratio = args.val_ratio
    if val_ratio is None:
        val_ratio = config["val_ratio"]
    splits = make_split_pairs(scan_raw_dir(args.fvc_raw), val_ratio, config["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = raw_dataset_name(args.fvc_raw, args.data_dir)
    for split_name, pairs in splits.items():
        dest = out_dir / f"{dataset}_{split_name}.csv"
        with dest.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(RAW_COLUMNS)
            writer.writerows((p.img1, p.img2, p.label, p.finger1, p.finger2) for p in pairs)
        print(f"{split_name}: {len(pairs)} cặp, đã ghi {dest}")


def export_patch_pairs(args: argparse.Namespace, out_dir: Path, config: ProtocolConfig) -> None:
    """Ghi nhãn của từng cơ sở dữ liệu cắt sẵn; có từ hai DB thì ghi thêm tệp giao thức.

    Quét một DB không tạo fold chéo nên không ghi tệp giao thức, tránh đè tệp đã có.
    """
    folds = make_cross_folds(args.db) if len(args.db) >= 2 else []
    stats = {}
    warnings = []
    for db in args.db:
        folder_name = config["databases"][db]
        if args.sample:
            folder_name += "_sample1"
        pairs = scan_database(args.data_dir / folder_name, args.check_size)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_pairs_csv(pairs, out_dir / f"{folder_name}.csv")
        counts = count_pairs(pairs)
        stats[db] = counts
        print(
            f"{db}: {counts['n_pairs']} cặp, "
            f"{counts['genuine']} genuine, {counts['impostor']} impostor."
        )
        for warning in compare_with_expected(counts, db, args.sample):
            print(f"Cảnh báo: {warning}", file=sys.stderr)
            warnings.append(warning)
    if not folds:
        return
    protocol = {
        "seed": config["seed"],
        "threshold_mode": config["threshold_mode"],
        "folds": folds,
        "stats": stats,
        "warnings": warnings,
        "label_source": config["label_source"],
    }
    filename = "protocol_sample1.json" if args.sample else "protocol.json"
    with (out_dir / filename).open("w", encoding="utf-8") as file:
        json.dump(protocol, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chuẩn bị các cặp ảnh để đánh giá JIPNet.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--db", nargs="+", metavar="DB", help="Các cơ sở dữ liệu ảnh cắt sẵn.")
    source.add_argument("--fvc-raw", type=Path, metavar="DIR", help="Thư mục ảnh FVC đặt tên thô.")
    parser.add_argument("--sample", action="store_true", help="Dùng bản FVC2002 mẫu.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data",
                        help="Thư mục chứa dữ liệu và kết quả xuất cặp.")
    parser.add_argument("--check-size", action="store_true",
                        help="Kiểm tra ảnh cắt sẵn có kích thước 160 × 160 và chế độ L.")
    parser.add_argument("--val-ratio", type=float, help="Tỉ lệ ngón dành cho validation.")
    args = parser.parse_args(argv)
    try:
        config = load_config()
        out_dir = args.data_dir / "pairs"
        if args.fvc_raw is not None:
            export_raw_pairs(args, out_dir, config)
        else:
            unknown = set(args.db).difference(config["databases"])
            if unknown:
                raise ValueError(f"Mã cơ sở dữ liệu chưa được cấu hình: {', '.join(sorted(unknown))}")
            export_patch_pairs(args, out_dir, config)
    except (OSError, ValueError, ImportError) as error:
        print(f"Lỗi khi chuẩn bị cặp ảnh: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # Giữ nguyên dấu tiếng Việt khi Windows chuyển hướng đầu ra.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
