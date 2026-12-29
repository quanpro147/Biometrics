"""Kiểm thử đối chiếu đường vân I2 trên ảnh sóng giả, không dùng ảnh vân tay."""

import csv
import zipfile

import cv2
import numpy as np
import pytest

from src.experiments import ridge_scores
from src.improvements.ridge_match import RidgeConfig, RidgeMatch, match_ridges, ridge_texture


CONFIG = RidgeConfig()
SIZE = 160


def finger(seed: int, size: int = 480) -> np.ndarray:
    """Vân giả chu kỳ khoảng 9 pixel: nhiễu trắng lọc theo dải tần."""
    noise = np.random.default_rng(seed).normal(size=(size, size))
    radius = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.fftfreq(size)[None])
    band = np.fft.ifft2(np.fft.fft2(noise) * np.exp(-((radius - 1 / 9) / 0.015) ** 2)).real
    return np.uint8(np.clip(127 + 60 * band / band.std(), 0, 255))


def patch(image: np.ndarray, x: float, y: float, angle_deg: float) -> np.ndarray:
    """Mảnh có tâm (x, y) so với tâm ảnh; điểm q của mảnh lấy ở (x, y) + R(-θ)·q."""
    q = np.mgrid[0:SIZE, 0:SIZE][::-1].astype(np.float32) - (SIZE - 1) / 2
    c, s = np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))
    middle = (image.shape[0] - 1) / 2
    return cv2.remap(image, (c * q[0] + s * q[1] + x + middle).astype(np.float32),
                     (-s * q[0] + c * q[1] + y + middle).astype(np.float32), cv2.INTER_LINEAR)


def pose(angle_deg: float, x: float, y: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    return np.array([np.cos(angle), np.sin(angle), x, y])


@pytest.mark.parametrize("angle, x, y", [(0, 0, 0), (0, 40, -20), (70, 30, 24), (-150, -50, 10)])
def test_the_true_pose_gives_high_correlation(angle, x, y):
    image = finger(0)
    first, second = patch(image, 0, 0, 0), patch(image, x, y, angle)

    result = match_ridges(first, second, pose(angle, x, y), CONFIG)

    assert result.no_refine.correlation > 0.9
    assert abs(result.refined.rotation_deg) <= 4 and result.refined.shift_px <= 3


def test_pose_convention_matches_the_authors_affine_patch():
    torch = pytest.importorskip("torch")
    from src.models import _import_upstream, read_yaml, DEFAULT_CONFIG_PATH, REPO_ROOT

    root = REPO_ROOT / read_yaml(DEFAULT_CONFIG_PATH)["paths"]["jipnet_dir"]
    affine = _import_upstream("models.utils", root.resolve()).AffinePatch()
    image = finger(1)
    second, truth = patch(image, 30, -16, 40), pose(40, 30, -16)

    warped = affine(torch.tensor(np.float32(second)[None, None]),
                    torch.tensor(truth[None], dtype=torch.float32)).numpy()[0, 0]

    # Ảnh 2 chồng bằng mã tác giả phải trùng ảnh 1, đúng vị trí mà match_ridges cho là khớp.
    valid = warped > 0
    assert valid.sum() > 5000
    assert np.corrcoef(warped[valid], patch(image, 0, 0, 0)[valid])[0, 1] > 0.9


def test_refinement_recovers_a_pose_that_is_one_ridge_off():
    image = finger(2)
    first, second = patch(image, 0, 0, 0), patch(image, 36, 20, 50)

    result = match_ridges(first, second, pose(50 + 8, 36 + 8, 20 - 6), CONFIG)

    assert result.refined.correlation > 0.85 > 0.5 > result.no_refine.correlation
    assert result.refined.rotation_deg == -8
    assert result.refined.shift_px == pytest.approx(10, abs=3)


def test_different_fingers_score_far_below_the_same_finger():
    image = finger(3)
    first, second = patch(image, 0, 0, 0), patch(image, 20, 20, 30)
    same = match_ridges(first, second, pose(30, 20, 20), CONFIG, full_search=True)
    other = match_ridges(first, patch(finger(4), 20, 20, 30), pose(30, 20, 20), CONFIG, full_search=True)

    assert same.refined.score > 2 * other.refined.score
    # Tìm toàn bộ thấy lại vị trí đúng, nhưng cũng nâng điểm của cặp khác ngón.
    assert same.full_search.score == pytest.approx(same.refined.score, rel=0.1)
    assert other.full_search.score > other.refined.score


def test_no_overlap_and_blank_images_score_zero():
    image = patch(finger(5), 0, 0, 0)
    blank = np.full((SIZE, SIZE), 255, np.uint8)

    assert match_ridges(image, image, pose(0, 400, 0), CONFIG).refined == RidgeMatch()
    assert match_ridges(image, blank, pose(0, 0, 0), CONFIG).refined.score == 0
    assert match_ridges(blank, blank, pose(0, 0, 0), CONFIG, full_search=True).full_search.score == 0


def test_pose_length_does_not_matter():
    image = finger(6)
    first, second = patch(image, 0, 0, 0), patch(image, 10, 4, 20)
    unit = pose(20, 10, 4)

    # Đầu ra (cos, sin) của mạng chưa chuẩn hóa.
    assert match_ridges(first, second, unit * [3, 3, 1, 1], CONFIG) == match_ridges(
        first, second, unit, CONFIG)


def test_texture_ignores_brightness_and_contrast():
    image = patch(finger(7), 0, 0, 0)
    faded = np.uint8(image * 0.4 + 90)

    texture, mask = ridge_texture(image, CONFIG)
    faded_texture, _ = ridge_texture(faded, CONFIG)

    assert texture.shape == mask.shape == (80, 80)
    assert np.corrcoef(texture.ravel(), faded_texture.ravel())[0, 1] > 0.99


@pytest.mark.parametrize("bad", [{"band_sigmas": (5, 1)}, {"scale": 0}, {"rotation_step_deg": 0},
                                 {"shift_window_px": -1}])
def test_bad_configuration_is_rejected(bad):
    with pytest.raises(ValueError):
        RidgeConfig(**bad)


def test_bad_inputs_are_rejected():
    image = np.zeros((SIZE, SIZE), np.uint8)
    with pytest.raises(ValueError, match="kích thước"):
        match_ridges(image, image[:80, :80], pose(0, 0, 0), CONFIG)
    with pytest.raises(ValueError, match="hữu hạn"):
        match_ridges(image, image, np.array([1, 0, np.nan, 0]), CONFIG)
    with pytest.raises(ValueError, match="vuông"):
        ridge_texture(image[:80], CONFIG)


# ---------------------------------------------------------------- xuất điểm
def write_database(folder, zipped: bool, label_in_info=(1, 0)):
    same, other = finger(8), finger(9)
    files = {}
    for pair_id, second in enumerate((patch(same, 30, 40, 0), patch(other, 30, 40, 0))):
        for side, image in ((1, patch(same, 0, 0, 0)), (2, second)):
            files[f"img/{pair_id}_{side}.png"] = cv2.imencode(".png", image)[1].tobytes()
        files[f"info/{pair_id}.txt"] = (f"DB\n{pair_id}_1.png\n{pair_id}_2.png\n100 100 0\n140 130 0\n"
                                        f"{label_in_info[pair_id]}\n").encode()
    if zipped:
        with zipfile.ZipFile(folder / "db.zip", "w") as archive:
            for name, data in files.items():
                archive.writestr(f"top/{name}", data)
        return folder / "db.zip"
    for name, data in files.items():
        (folder / "db" / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / "db" / name).write_bytes(data)
    return folder / "db"


def write_poses(folder):
    path = folder / "two_way.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["db", "pair_id", "label", "p_ab", "p_ba", "cos_ab", "sin_ab", "tx_ab", "ty_ab",
                         "cos_ba", "sin_ba", "tx_ba", "ty_ba"])
        writer.writerow(["X", 0, 1, 0.9, 0.9, 1, 0, 30, 40, 1, 0, 0, 0])
        writer.writerow(["X", 1, 0, 0.1, 0.1, 1, 0, 30, 40, 1, 0, 0, 0])
    return path


@pytest.mark.parametrize("zipped", [True, False])
def test_export_writes_one_row_per_pair(tmp_path, zipped):
    source = write_database(tmp_path, zipped)

    assert ridge_scores.main(["--db", "X", "--images", str(source), "--poses", str(write_poses(tmp_path)),
                              "--out-dir", str(tmp_path / "out"), "--workers", "1", "--full-search"]) == 0

    with (tmp_path / "out" / "X.csv").open(encoding="utf-8") as file:
        genuine, impostor = csv.DictReader(file)
    assert (genuine["pair_id"], genuine["label"], genuine["p_ab"]) == ("0", "1", "0.9")
    assert float(genuine["center_distance_px"]) == pytest.approx(50)
    for name in ("ridge", "no_refine", "no_area", "full_search"):
        assert float(genuine[name]) > float(impostor[name])


def test_export_rejects_labels_that_disagree_with_info(tmp_path, capsys):
    source = write_database(tmp_path, False, label_in_info=(0, 0))

    assert ridge_scores.main(["--db", "X", "--images", str(source), "--poses", str(write_poses(tmp_path)),
                              "--out-dir", str(tmp_path / "out"), "--workers", "1"]) == 1
    assert "nhãn" in capsys.readouterr().err


def test_partial_runs_do_not_overwrite_the_full_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(ridge_scores, "DEFAULT_OUTPUT", tmp_path / "raw")
    source, poses = write_database(tmp_path, True), write_poses(tmp_path)

    for extra in ([], ["--every", "2"]):
        assert ridge_scores.main(["--db", "X", "--images", str(source), "--poses", str(poses),
                                  "--workers", "1", *extra]) == 0

    assert (tmp_path / "raw" / "X.csv").exists() and (tmp_path / "raw" / "full_search" / "X.csv").exists()
