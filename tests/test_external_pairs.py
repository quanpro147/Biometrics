"""Kiểm thử bộ kiểm chứng ngoài trên vân giả, không dùng ảnh vân tay."""

import csv
import zipfile

import cv2
import numpy as np
import pytest

from src.experiments import external_pairs as external
from src.experiments.ridge_scores import open_images
from src.improvements.symmetric import TwoWayScores
from tests.test_ridge_match import finger


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    """Hai ngón, mỗi ngón hai lần lấy; lần hai là lần một dịch đi (12, 7) pixel."""
    path = tmp_path_factory.mktemp("fvc") / "fvc.zip"
    with zipfile.ZipFile(path, "w") as file:
        for number in (1, 2):
            image = finger(20 + number, 420)
            for impression, view in ((1, image[20:380, 20:380]), (2, image[27:387, 32:392])):
                data = cv2.imencode(".png", view)[1].tobytes()
                file.writestr(f"FVC2002/Dbs/Db2_a/{number}_{impression}.png", data)
                file.writestr(f"FVC2002/Dbs/Db2_b/{number}_{impression}.png", b"")
                file.writestr(f"FVC2004/Dbs/Db2_a/{number}_{impression}.png", b"")
    return path


def test_find_images_selects_one_database(archive):
    with zipfile.ZipFile(archive) as file:
        found = external.find_images(file, "FVC2002_DB2A")
        assert {name: sorted(images) for name, images in found.items()} == {"1": [1, 2], "2": [1, 2]}
        assert all(data for images in found.values() for data in images.values())
        with pytest.raises(ValueError, match="Không thấy"):
            external.find_images(file, "FVC2000_DB2A")
        with pytest.raises(ValueError, match="dạng"):
            external.find_images(file, "2002/DB2")


def test_alignment_recovers_the_shift_between_impressions(archive):
    with zipfile.ZipFile(archive) as file:
        aligned = external.align_finger(("1", external.find_images(file, "FVC2002_DB2A")["1"]))

    first, second = (np.float32(aligned[name][0])[300:460, 300:460] for name in ("1_1", "1_2"))
    assert np.corrcoef(first.ravel(), second.ravel())[0, 1] > 0.95


def test_cut_writes_matching_genuine_and_impostor_pairs(archive, tmp_path):
    output = tmp_path / "out" / "db.zip"

    assert external.main(["cut", "--archive", str(archive), "--db", "FVC2002_DB2A", "--out", str(output),
                          "--workers", "1"]) == 0

    read = open_images(output)
    infos = [read(f"info/{i}.txt").decode().split("\n") for i in range(8)]
    # Hai ngón, mỗi ngón hai cặp có thứ tự, mỗi cặp genuine kèm một impostor.
    assert [info[5] for info in infos] == ["1", "0"] * 4
    assert read("img/0_1.png") == read("img/1_1.png")
    assert [info[0].split("finger=")[1] for info in infos] == ["1"] * 4 + ["2"] * 4
    assert cv2.imdecode(np.frombuffer(read("img/0_2.png"), np.uint8), -1).shape == (160, 160)
    assert [path.name for path in output.parent.iterdir()] == ["db.zip"]


def test_score_writes_the_two_way_format(archive, tmp_path, monkeypatch):
    from src.experiments.two_way_scores import read_two_way_csv

    images, output = tmp_path / "db.zip", tmp_path / "poses" / "db.csv"
    external.cut_database(archive, "FVC2002_DB2A", images, seed=1, workers=1)

    def predict(bundle, first, second):
        n = len(first)
        return TwoWayScores(np.full(n, 0.9), np.full(n, 0.8), np.tile([1, 0, 5, 6], (n, 1)),
                            np.tile([1, 0, 0, 0], (n, 1)))

    monkeypatch.setattr("src.models.load_model", lambda name, device: None)
    monkeypatch.setattr("src.improvements.symmetric.predict_two_way", predict)
    assert external.main(["score", "--db", "FVC2002_DB2A", "--images", str(images), "--out", str(output),
                          "--batch-size", "3"]) == 0

    pair_id, label, scores = read_two_way_csv(output, "FVC2002_DB2A")
    assert pair_id.tolist() == list(range(8)) and label.tolist() == [1, 0] * 4
    assert scores.pose_ab[7].tolist() == [1, 0, 5, 6]
