"""Dữ liệu tổng hợp, không tải trọng số hoặc ảnh sinh trắc."""

import csv
import importlib.util
import json
import random

import cv2
import numpy as np
import pytest
import torch

from src import pairs, run_eval
from src.models import DEFAULT_CONFIG_PATH, ModelBundle, load_model, read_yaml
from src.utils.seed import set_seed


def test_seed():
    def sample():
        return random.random(), np.random.random(), torch.rand(1).item()

    set_seed(7)
    expected = sample()
    set_seed(7)
    assert sample() == expected
    assert not torch.backends.cudnn.benchmark
    assert torch.backends.cudnn.deterministic
    with pytest.raises(ValueError):
        set_seed(-1)


def test_jipnet_score_is_direct_and_ordered():
    def predict(inputs):
        assert not torch.is_grad_enabled()
        a, b = inputs
        assert a.shape == b.shape == (1, 1, 160, 160)
        assert torch.all(a == 1) and torch.all(b == 0)
        return torch.tensor([0.81937]), torch.zeros(4)

    black = np.zeros((160, 160), np.uint8)
    net = ModelBundle("JIPNet", predict, 160, "cpu")
    assert run_eval.score_pair(net, black, 255 - black) == pytest.approx(0.81937)


def test_akaze_rejects_blank_input():
    net = load_model("AKAZE")
    blank = np.zeros((160, 160), np.uint8)
    with pytest.raises(ValueError, match="AKAZE"):
        run_eval.score_pair(net, blank, blank)


def test_akaze_fallback_writes_all_pairs(tmp_path, monkeypatch):
    (tmp_path / "pairs").mkdir()
    name = read_yaml(DEFAULT_CONFIG_PATH)["protocol"]["databases"]["DB1A"]
    folder = tmp_path / name / "img"
    folder.mkdir(parents=True)
    blank = np.zeros((160, 160), dtype=np.uint8)
    for filename in ("a.png", "b.png"):
        cv2.imencode(".png", blank)[1].tofile(folder / filename)
    pose = (0., 0., 0.)
    records = [
        pairs.PatchPair(0, "img/a.png", "img/b.png", 1, pose, pose),
        pairs.PatchPair(1, "img/a.png", "img/b.png", 0, pose, pose),
    ]
    pairs.write_pairs_csv(records, tmp_path / "pairs" / f"{name}.csv")

    real_score_pair = run_eval.score_pair
    calls = 0

    def fake_score_pair(bundle, img1, img2):
        nonlocal calls
        calls += 1
        if calls == 1:
            return -5.25
        return real_score_pair(bundle, img1, img2)

    monkeypatch.setattr(run_eval, "score_pair", fake_score_pair)
    out_dir = tmp_path / "raw"
    code = run_eval.main([
        "--model", "AKAZE",
        "--data-dir", str(tmp_path),
        "--out-dir", str(out_dir),
        "--db", "DB1A",
    ])
    assert code == 0

    with (out_dir / "scores.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(r["db"], r["pair_id"], r["label"]) for r in rows] == [
        ("DB1A", "0", "1"), ("DB1A", "1", "0")
    ]
    assert float(rows[0]["score"]) == pytest.approx(-5.25)
    assert float(rows[1]["score"]) == pytest.approx(run_eval.AKAZE_FALLBACK_SCORE)

    metadata = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert metadata["datasets"]["DB1A"]["fallback_score"] == -1000.0
    assert metadata["datasets"]["DB1A"]["fallback_count"] == 1
    assert metadata["datasets"]["DB1A"]["fallback_pair_ids"] == [1]


@pytest.mark.parametrize("name", ["PFVNet", "DeepPrint", "DesNet", "AFRNet"])
def test_baseline_scores(name):
    # Dùng phép biến đổi hình học của tác giả và các nhánh giả có đầu ra biết trước.
    from src import models

    upstream = models.REPO_ROOT / "third_party" / "JIPNet"
    models._import_upstream("other_models.PFVNet.utils", upstream)

    class Matcher:
        def get_embedding(self, x, *args):
            assert x.shape[-1] == (285 if name == "DeepPrint" else 200)
            assert args == ((True,) if name == "DeepPrint" else ())
            feature = x.flatten(1)[:, :64]
            return (feature, None) if name == "DeepPrint" else feature

        def __call__(self, x):
            if name == "PFVNet":
                assert x.shape == (1, 2, 160, 160)
                return torch.tensor([[0.7]]), None, None, None
            assert x.shape == (1, 3, 224, 224)
            return torch.ones(1, 384), torch.ones(1, 384)

    bundle = ModelBundle(name, Matcher(), 160, "cpu",
                         aligner=lambda _: torch.tensor([[1., 0., 0., 0.]]),
                         enhancer=lambda inputs: inputs)
    image = np.full((160, 160), 100, dtype=np.uint8)
    actual = run_eval.score_pair(bundle, image, image)
    assert actual == pytest.approx(0.7 if name == "PFVNet" else 1.0, abs=1e-5)


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    (tmp_path / "pairs").mkdir()
    pose = (0., 0., 0.)
    for db in ("DB1A", "DB3A"):
        name = read_yaml(DEFAULT_CONFIG_PATH)["protocol"]["databases"][db]
        folder = tmp_path / name / "img"
        folder.mkdir(parents=True)
        for filename in ("a.png", "b.png"):
            image = np.full((160, 160), 31, dtype=np.uint8)
            cv2.imencode(".png", image)[1].tofile(folder / filename)
        records = [pairs.PatchPair(i, "img/a.png", "img/b.png", i, pose, pose) for i in (0, 1)]
        pairs.write_pairs_csv(records, tmp_path / "pairs" / f"{name}.csv")

    bundle = ModelBundle("JIPNet", lambda _: (torch.tensor([.501234]), None), 160, "cpu")
    monkeypatch.setattr(run_eval, "load_model", lambda *args: bundle)
    return ["--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "raw"),
            "--db", "DB1A", "DB3A"]


def test_cross_database_scores(tmp_path, dataset):
    assert run_eval.main(dataset) == 0
    output = tmp_path / "raw" / "scores.csv"
    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(r["db"], r["pair_id"], r["label"]) for r in rows] == [
        ("DB1A", "0", "0"), ("DB1A", "1", "1"), ("DB3A", "0", "0"), ("DB3A", "1", "1")
    ]
    assert float(rows[0]["score"]) == pytest.approx(.501234)
    metadata = json.loads((output.parent / "run.json").read_text(encoding="utf-8"))
    assert metadata["datasets"]["DB3A"]["genuine"] == 1
    assert metadata["seed"] == 7
    assert run_eval.main(dataset) == 1


@pytest.mark.parametrize("bad", ["duplicate", "label", "missing", "nan", "size"])
def test_reject_incomplete_results(tmp_path, dataset, monkeypatch, bad):
    path = next((tmp_path / "pairs").glob("*DB3A*.csv"))
    first, second = pairs.read_pairs_csv(path)
    if bad == "duplicate":
        pairs.write_pairs_csv([first, first], path)
    if bad == "label":
        from dataclasses import replace
        pairs.write_pairs_csv([first, replace(second, label=2)], path)
    if bad == "missing":
        path.unlink()
    if bad == "nan":
        monkeypatch.setattr(run_eval, "score_pair", lambda *_: float("nan"))
    if bad == "size":
        img = next(tmp_path.glob("*DB3A*/img/a.png"))
        cv2.imencode(".png", np.zeros((8, 8), dtype=np.uint8))[1].tofile(img)
    assert run_eval.main(dataset) == 1
    assert not (tmp_path / "raw").exists()


def test_upstream_pose_mask():
    # Dùng đúng hàm của tác giả. Chỉ nhập tệp loss, không sửa mã gốc.
    path = DEFAULT_CONFIG_PATH.parents[1] / "third_party" / "JIPNet" / "loss.py"
    spec = importlib.util.spec_from_file_location("jipnet_loss", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    criterion = module.CompareAlignLoss()
    scores = torch.tensor([[0.8], [0.2]])
    pred = torch.tensor([[1., 0., 2., 0.], [1., 0., 0., 100.]])
    target = torch.tensor([[1., 0., 0., 0.]] * 2)
    mixed = torch.tensor([[1.], [0.]])
    total, terms = criterion(scores, mixed, pred, target)
    assert terms["Lr"] == pytest.approx(0.04, abs=1e-6)
    assert total.item() == pytest.approx(terms["focal"] + .002 * terms["Lr"])
    total, terms = criterion(scores, torch.zeros_like(mixed), pred, target)
    assert terms["Lr"] == 0
    assert total.item() == terms["focal"]
