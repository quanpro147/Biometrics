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
        reader = csv.DictReader(file)
        assert reader.fieldnames == ["pair_id", "db", "model", "label", "score"]
        rows = list(reader)
    assert [(r["db"], r["pair_id"], r["model"], r["label"]) for r in rows] == [
        ("DB1A", "0", "AKAZE", "1"), ("DB1A", "1", "AKAZE", "0")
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
        reader = csv.DictReader(file)
        assert reader.fieldnames == ["pair_id", "db", "model", "label", "score"]
        rows = list(reader)
    assert [(r["db"], r["pair_id"], r["model"], r["label"]) for r in rows] == [
        ("DB1A", "0", "JIPNet", "0"),
        ("DB1A", "1", "JIPNet", "1"),
        ("DB3A", "0", "JIPNet", "0"),
        ("DB3A", "1", "JIPNet", "1"),
    ]
    assert float(rows[0]["score"]) == pytest.approx(.501234)
    metadata = json.loads((output.parent / "run.json").read_text(encoding="utf-8"))
    assert metadata["datasets"]["DB3A"]["genuine"] == 1
    assert metadata["seed"] == 7
    assert metadata["models"] == ["JIPNet"]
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


EXP_DIR = DEFAULT_CONFIG_PATH.parents[1] / "configs" / "experiments"


def _make_synthetic_dataset(root, dbs=("DB1A", "DB3A"), sample=False, img1_val=20, img2_val=200):
    (root / "pairs").mkdir(exist_ok=True)
    suffix = "_sample1" if sample else ""
    pose = (0., 0., 0.)
    for db in dbs:
        name = read_yaml(DEFAULT_CONFIG_PATH)["protocol"]["databases"][db] + suffix
        folder = root / name / "img"
        folder.mkdir(parents=True, exist_ok=True)
        for filename, value in (("a.png", img1_val), ("b.png", img2_val)):
            image = np.full((160, 160), value, dtype=np.uint8)
            cv2.imencode(".png", image)[1].tofile(folder / filename)
        records = [pairs.PatchPair(i, "img/a.png", "img/b.png", i, pose, pose) for i in (0, 1)]
        pairs.write_pairs_csv(records, root / "pairs" / f"{name}.csv")


def test_exp_e1_multi_model(tmp_path, monkeypatch):
    _make_synthetic_dataset(tmp_path)

    def fake_load(name, config_path, device):
        return ModelBundle(name, object(), 160, "cpu")

    monkeypatch.setattr(run_eval, "load_model", fake_load)
    monkeypatch.setattr(
        run_eval,
        "score_pair",
        lambda bundle, img1, img2: 0.8 if bundle.name == "JIPNet" else 0.4,
    )
    out_dir = tmp_path / "e1_out"
    code = run_eval.main([
        "--exp", str(EXP_DIR / "E1_reproduce_fvc2002.yaml"),
        "--model", "JIPNet", "PFVNet",
        "--data-dir", str(tmp_path),
        "--out-dir", str(out_dir),
    ])
    assert code == 0

    with (out_dir / "scores.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == ["pair_id", "db", "model", "label", "score"]
        rows = list(reader)
    assert len(rows) == 8
    assert {r["model"] for r in rows} == {"JIPNet", "PFVNet"}
    assert {float(r["score"]) for r in rows if r["model"] == "JIPNet"} == {0.8}
    assert {float(r["score"]) for r in rows if r["model"] == "PFVNet"} == {0.4}

    meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["experiment_id"] == "E1"
    assert meta["experiment_config"] == "configs/experiments/E1_reproduce_fvc2002.yaml"
    assert len(meta["experiment_config_sha256"]) == 64
    assert meta["models"] == ["JIPNet", "PFVNet"]
    assert meta["completed_models"] == ["JIPNet", "PFVNet"]
    assert meta["status"] == "completed"
    assert (out_dir / "scores_JIPNet.csv").is_file()
    assert (out_dir / "scores_PFVNet.csv").is_file()
    assert meta["seed"] == 7
    assert "variants" not in meta


def test_data_labels_filter_and_validates_all_labels(tmp_path, monkeypatch):
    _make_synthetic_dataset(tmp_path)
    monkeypatch.setattr(run_eval, "load_model", lambda name, *_: ModelBundle(name, object(), 160, "cpu"))
    monkeypatch.setattr(run_eval, "score_pair", lambda *_: 0.9)

    labels_exp = tmp_path / "labels_only.yaml"
    labels_exp.write_text(
        "id: LABELS_TEST\nmodels: [JIPNet]\ndata:\n  databases: [DB1A, DB3A]\n  labels: [1]\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "labels_out"
    code = run_eval.main([
        "--exp", str(labels_exp),
        "--data-dir", str(tmp_path),
        "--out-dir", str(out_dir),
    ])
    assert code == 0
    with (out_dir / "scores.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(r["db"], r["pair_id"], r["label"]) for r in rows] == [
        ("DB1A", "1", "1"), ("DB3A", "1", "1")
    ]
    meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["experiment_id"] == "LABELS_TEST"
    assert meta["labels_filter"] == [1]
    assert meta["datasets"]["DB1A"]["n_pairs"] == 1
    assert meta["datasets"]["DB1A"]["n_pairs_total"] == 2

    # Nhãn lỗi trên dòng impostor vẫn phải bị chặn trước khi lọc.
    from dataclasses import replace
    csv_path = next((tmp_path / "pairs").glob("*DB3A*.csv"))
    first, second = pairs.read_pairs_csv(csv_path)
    pairs.write_pairs_csv([replace(first, label=2), second], csv_path)
    bad_out = tmp_path / "labels_bad"
    assert run_eval.main([
        "--exp", str(labels_exp),
        "--data-dir", str(tmp_path),
        "--out-dir", str(bad_out),
    ]) == 1
    assert not bad_out.exists()


@pytest.mark.parametrize("filename", [
    "E2_pose_accuracy.yaml",
    "E6_noise_robustness.yaml",
    "E7_cross_dataset_fvc2002_db2.yaml",
    "E8_threshold_bootstrap.yaml",
    "E9_efficiency.yaml",
    "I1_symmetric_score.yaml",
    "I2_pose_guided_ridge.yaml",
    "X1_score_fusion.yaml",
])
def test_rejects_unsupported_exp_configs(tmp_path, capsys, filename):
    _make_synthetic_dataset(tmp_path)
    out_dir = tmp_path / f"out_{filename}"
    assert run_eval.main([
        "--exp", str(EXP_DIR / filename),
        "--data-dir", str(tmp_path),
        "--out-dir", str(out_dir),
    ]) == 1
    assert not out_dir.exists()
    assert "chưa" in capsys.readouterr().err.lower()


def test_preflight_checks_all_model_files_before_running(tmp_path, monkeypatch, capsys):
    _make_synthetic_dataset(tmp_path, dbs=("DB1A",))
    ckpt_dir = tmp_path / "ckpts"
    (ckpt_dir / "JIPNet").mkdir(parents=True)
    (ckpt_dir / "JIPNet" / "best.pth").write_bytes(b"fake")
    (ckpt_dir / "JIPNet" / "config.yaml").write_text("model_cfg: {}\n", encoding="utf-8")

    cfg_path = tmp_path / "default.yaml"
    cfg_data = read_yaml(DEFAULT_CONFIG_PATH)
    cfg_data["paths"]["ckpt_dir"] = str(ckpt_dir)
    cfg_data.pop("models", None)
    import yaml
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    calls = 0

    def spy_score_pair(*args):
        nonlocal calls
        calls += 1
        return 0.5

    monkeypatch.setattr(run_eval, "score_pair", spy_score_pair)
    out_dir = tmp_path / "preflight_out"
    code = run_eval.main([
        "--model", "JIPNet", "DesNet",
        "--db", "DB1A",
        "--config", str(cfg_path),
        "--data-dir", str(tmp_path),
        "--out-dir", str(out_dir),
    ])
    assert code == 1
    assert calls == 0
    assert not out_dir.exists()
    err = capsys.readouterr().err
    assert "DesNet" in err
    assert "alignnet.pth" in err


def test_multi_model_preserves_completed_models_on_midrun_failure(tmp_path, monkeypatch, capsys):
    _make_synthetic_dataset(tmp_path, dbs=("DB1A",))

    def fake_load(name, config_path, device):
        if name == "DesNet":
            raise RuntimeError("hỏng khi nạp DesNet")
        return ModelBundle(name, object(), 160, "cpu")

    monkeypatch.setattr(run_eval, "load_model", fake_load)
    monkeypatch.setattr(run_eval, "score_pair", lambda *_: 0.77)

    out_dir = tmp_path / "partial_out"
    code = run_eval.main([
        "--model", "JIPNet", "DesNet",
        "--db", "DB1A",
        "--data-dir", str(tmp_path),
        "--out-dir", str(out_dir),
    ])
    assert code == 1
    assert "JIPNet" in capsys.readouterr().err
    assert (out_dir / "scores_JIPNet.csv").is_file()
    assert not (out_dir / "scores.csv").exists()
    assert not list(out_dir.glob("*.tmp"))
    meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"
    assert meta["completed_models"] == ["JIPNet"]
    assert meta["per_model_files"] == {"JIPNet": "scores_JIPNet.csv"}


def test_exp_e3_order_both_variants(tmp_path, monkeypatch):
    _make_synthetic_dataset(tmp_path, dbs=("DB1A",), img1_val=10, img2_val=210)
    monkeypatch.setattr(run_eval, "load_model", lambda name, *_: ModelBundle(name, object(), 160, "cpu"))
    monkeypatch.setattr(
        run_eval,
        "score_pair",
        lambda _bundle, img1, _img2: float(img1[0, 0]) / 255.0,
    )

    out_dir = tmp_path / "e3_out"
    code = run_eval.main([
        "--exp", str(EXP_DIR / "E3_order_symmetry.yaml"),
        "--db", "DB1A",
        "--data-dir", str(tmp_path),
        "--out-dir", str(out_dir),
    ])
    assert code == 0
    with (out_dir / "scores.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == ["pair_id", "db", "model", "label", "score", "variant"]
        rows = list(reader)
    assert len(rows) == 4
    as_is = [float(r["score"]) for r in rows if r["variant"] == "order=as_is"]
    swapped = [float(r["score"]) for r in rows if r["variant"] == "order=swapped"]
    assert as_is == pytest.approx([10 / 255.0, 10 / 255.0])
    assert swapped == pytest.approx([210 / 255.0, 210 / 255.0])
    meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["variants"] == ["order=as_is", "order=swapped"]


def test_apply_center_crop_pad_uses_white_border():
    image = np.full((160, 160), 40, dtype=np.uint8)
    cropped = run_eval.apply_center_crop_pad(image, 96)
    assert cropped.shape == (160, 160)
    assert cropped.dtype == np.uint8
    # Vùng trung tâm 96x96 giữ nguyên giá trị 40.
    assert np.all(cropped[32:128, 32:128] == 40)
    # Bốn viền đệm phải bằng 255 (trắng -> 0.0 sau (255 - I) / 255 của JIPNet).
    assert np.all(cropped[:32, :] == 255)
    assert np.all(cropped[128:, :] == 255)
    assert np.all(cropped[:, :32] == 255)
    assert np.all(cropped[:, 128:] == 255)
    # crop_size == kích thước gốc giữ nguyên không đổi.
    assert np.all(run_eval.apply_center_crop_pad(image, 160) == 40)


def test_exp_e5_patch_sizes(tmp_path, monkeypatch):
    _make_synthetic_dataset(tmp_path, dbs=("DB1A",), img1_val=0, img2_val=0)
    monkeypatch.setattr(run_eval, "load_model", lambda name, *_: ModelBundle(name, object(), 160, "cpu"))
    # Tỉ lệ pixel vùng không phải viền trắng xấp xỉ (crop / 160)^2.
    monkeypatch.setattr(
        run_eval,
        "score_pair",
        lambda _bundle, img1, _img2: float(np.mean(img1 == 0)),
    )

    out_dir = tmp_path / "e5_out"
    code = run_eval.main([
        "--exp", str(EXP_DIR / "E5_patch_size.yaml"),
        "--db", "DB1A",
        "--data-dir", str(tmp_path),
        "--out-dir", str(out_dir),
    ])
    assert code == 0
    with (out_dir / "scores.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == ["pair_id", "db", "model", "label", "score", "variant"]
        rows = list(reader)
    by_variant = {}
    for row in rows:
        by_variant.setdefault(row["variant"], []).append(float(row["score"]))
    assert list(by_variant) == ["patch=160", "patch=128", "patch=96"]
    assert by_variant["patch=160"] == pytest.approx([1.0, 1.0])
    assert by_variant["patch=128"] == pytest.approx([(128 / 160) ** 2] * 2)
    assert by_variant["patch=96"] == pytest.approx([(96 / 160) ** 2] * 2)


def test_cli_sample_override_and_rejects_exp_without_databases(tmp_path, monkeypatch):
    _make_synthetic_dataset(tmp_path, dbs=("DB1A",), sample=True)
    monkeypatch.setattr(run_eval, "load_model", lambda name, *_: ModelBundle(name, object(), 160, "cpu"))
    monkeypatch.setattr(run_eval, "score_pair", lambda *_: 0.5)

    # --sample ghi đè sample: false của E1.
    out_sample = tmp_path / "sample_override"
    assert run_eval.main([
        "--exp", str(EXP_DIR / "E1_reproduce_fvc2002.yaml"),
        "--model", "JIPNet",
        "--db", "DB1A",
        "--sample",
        "--data-dir", str(tmp_path),
        "--out-dir", str(out_sample),
    ]) == 0
    meta = json.loads((out_sample / "run.json").read_text(encoding="utf-8"))
    assert meta["sample"] is True

    # --no-sample ghi đè sample: true trong cấu hình.
    custom_exp = tmp_path / "custom_sample.yaml"
    custom_exp.write_text(
        "id: TMP\nmodels: [JIPNet]\ndata:\n  databases: [DB1A]\n  sample: true\n",
        encoding="utf-8",
    )
    out_no_sample = tmp_path / "no_sample_override"
    assert run_eval.main([
        "--exp", str(custom_exp),
        "--no-sample",
        "--data-dir", str(tmp_path),
        "--out-dir", str(out_no_sample),
    ]) == 1  # thiếu DB1A đầy đủ vì --no-sample đã ghi đè sample: true

    # E8 dùng reuse_scores_from, không có data.databases.
    assert run_eval.main([
        "--exp", str(EXP_DIR / "E8_threshold_bootstrap.yaml"),
        "--data-dir", str(tmp_path),
        "--out-dir", str(tmp_path / "e8_out"),
    ]) == 1


def test_seed_determinism_across_runs(tmp_path, monkeypatch):
    _make_synthetic_dataset(tmp_path, dbs=("DB1A",))
    monkeypatch.setattr(run_eval, "load_model", lambda name, *_: ModelBundle(name, object(), 160, "cpu"))
    monkeypatch.setattr(
        run_eval,
        "score_pair",
        lambda *_: (random.random() + np.random.random() + torch.rand(1).item()) / 3.0,
    )
    out1, out2 = tmp_path / "run1", tmp_path / "run2"
    base = ["--model", "JIPNet", "--db", "DB1A", "--data-dir", str(tmp_path)]
    assert run_eval.main([*base, "--out-dir", str(out1)]) == 0
    assert run_eval.main([*base, "--out-dir", str(out2)]) == 0
    assert (out1 / "scores.csv").read_bytes() == (out2 / "scores.csv").read_bytes()
