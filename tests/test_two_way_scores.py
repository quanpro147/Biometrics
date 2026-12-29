"""Kiểm thử script xuất điểm và tư thế hai chiều trên mô hình giả."""

import csv
import json

import cv2
import numpy as np
import pytest
import torch

from src.experiments import two_way_scores as export
from src.models import ModelBundle
from src.pairs import PATCH_COLUMNS


IDENTITY = [1.0, 0.0, 0.0, 0.0]


def write_dataset(tmp_path, n=5):
    root = tmp_path / "FVC2002_DB1A_160"
    (root / "img").mkdir(parents=True)
    (tmp_path / "pairs").mkdir()
    with (tmp_path / "pairs" / "FVC2002_DB1A_160.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(PATCH_COLUMNS)
        for i in range(n):
            names = [f"img/{i}_{k}.png" for k in (1, 2)]
            for k, name in enumerate(names):
                cv2.imencode(".png", np.full((160, 160), 51 * (i % 3 + k), np.uint8))[1].tofile(root / name)
            writer.writerow((i, *names, i % 2, 0, 0, 0, 0, 0, 0))


def test_export_round_trip(tmp_path, monkeypatch):
    def matcher(inputs):
        first = inputs[0].mean(dim=(1, 2, 3))
        return first, torch.tensor([IDENTITY] * len(first))

    monkeypatch.setattr(export, "load_model", lambda *_, **__: ModelBundle("JIPNet", matcher, 160, "cpu"))
    write_dataset(tmp_path)
    arguments = ["--db", "DB1A", "--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "raw"),
                 "--batch-size", "2"]

    assert export.main(arguments) == 0

    pair_id, label, scores = export.read_two_way_csv(tmp_path / "raw" / "two_way.csv", "DB1A")
    assert pair_id.tolist() == [0, 1, 2, 3, 4]
    assert label.tolist() == [0, 1, 0, 1, 0]
    assert scores.p_ab == pytest.approx([1, 0.8, 0.6, 1, 0.8])
    assert scores.p_ba == pytest.approx([0.8, 0.6, 0.4, 0.8, 0.6])
    assert json.loads((tmp_path / "raw" / "run.json").read_text("utf-8"))["datasets"]["DB1A"]["n_pairs"] == 5
    # Không ghi đè kết quả đã có.
    assert export.main(arguments) == 1
