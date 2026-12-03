"""Smoke test for ``train_object_detector.py``.

Runs one epoch of training against a tiny local YOLOv8-format detection
dataset (no Roboflow download), and checks that the script writes ``best.pt``
and returns a finite mAP50-95 metric.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from footy_track.scripts import train_object_detector
from footy_track.scripts.train_object_detector import (
    model_label,
    resolve_model_path,
    resolve_warmup_bias_lr,
    train_detector,
)


@pytest.mark.slow
def test_train_detector_smoke(detection_dataset: Path, staged_workdir: Path) -> None:
    metric, weights_path = train_detector(
        model_name="yolo11n",
        dataset_version=3,
        freeze_layers=9,
        epochs=1,
        local_dataset=str(detection_dataset),
    )
    assert Path(weights_path).is_file(), f"best.pt not written at {weights_path}"
    # One epoch on a single labelled frame is not enough for the head to
    # converge, so mAP50-95 may legitimately be 0. The smoke test only checks
    # that the pipeline returns a finite, non-negative number — i.e. that
    # training, validation, and the metrics dict are all wired up correctly.
    assert isinstance(metric, float) and math.isfinite(metric) and metric >= 0, (
        f"expected finite non-negative mAP50-95, got {metric!r}"
    )


def test_model_path_and_run_label() -> None:
    assert resolve_model_path("yolo11n") == "yolo11n.pt"
    assert resolve_model_path("rtdetr-l") == "rtdetr-l.pt"
    ckpt = "/mnt/storage/models/rtdetr_1920_v11/best.pt"
    assert resolve_model_path(ckpt) == ckpt
    # no path separators in the run-name tag
    assert model_label(ckpt) == "rtdetr_1920_v11_best"
    assert model_label("yolo11n") == "yolo11n"


def test_warmup_bias_lr_default() -> None:
    # explicit optimizer: ultralytics would keep 0.1, so default to 0.0
    assert resolve_warmup_bias_lr("AdamW", None) == 0.0
    assert resolve_warmup_bias_lr("SGD", None) == 0.0
    # auto: ultralytics handles it
    assert resolve_warmup_bias_lr("auto", None) is None
    # an explicit value always wins
    assert resolve_warmup_bias_lr("AdamW", 0.05) == 0.05
    assert resolve_warmup_bias_lr("auto", 0.0) == 0.0


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"optimizer": "AdamW"}, 0.0),
        ({"optimizer": "AdamW", "warmup_bias_lr": 0.02}, 0.02),
        ({}, None),
    ],
)
def test_warmup_bias_lr_reaches_ultralytics(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    kwargs: dict,
    expected: float | None,
) -> None:
    seen: dict = {}

    class FakeYOLO:
        def __init__(self, _path: str) -> None:
            pass

        def train(self, **train_kwargs):
            seen.update(train_kwargs)
            return SimpleNamespace(
                results_dict={"metrics/mAP50-95(B)": 0.0}, save_dir=str(tmp_path)
            )

    monkeypatch.setattr(train_object_detector, "YOLO", FakeYOLO)
    train_detector(
        model_name="yolo11n",
        dataset_version=3,
        freeze_layers=0,
        epochs=1,
        local_dataset=str(tmp_path),
        device="cpu",
        **kwargs,
    )
    assert seen.get("warmup_bias_lr") == expected
    assert ("warmup_bias_lr" in seen) is (expected is not None)
