"""Pipeline tests with a fake detector and a tiny synthetic video (no weights)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from footy_track.inference.fake_detector import GAP, STRAY_FRAME, FakeDetector
from footy_track.inference.jobs import make_real_detector_factory
from footy_track.inference.pipeline import (
    InferenceConfig,
    apply_kit_roles,
    detect_video,
    finish_video,
    iter_frames,
    load_detected,
    run_inference,
    save_detected,
    select_device,
)
from footy_track.scripts.run_inference import main as run_inference_cli
from footy_track.scripts.track_detections import label_of

W, H, N = 320, 180, 30


def _make_video(path: Path) -> None:
    """Grey video; frame i is painted with its index so the fake can read it."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for i in range(N):
        writer.write(np.full((H, W, 3), i * 8, dtype=np.uint8))
    writer.release()


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    return path


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_writes_expected_files_and_formats(video, tmp_path):
    out = tmp_path / "out"
    summary = run_inference(
        video, out, FakeDetector(), InferenceConfig(batch_size=4, overlay=True)
    )
    for name in (
        "detections.jsonl",
        "tracklets.jsonl",
        "ball_track.jsonl",
        "summary.json",
        "overlay.mp4",
    ):
        assert (out / name).exists(), name

    dets = _read(out / "detections.jsonl")
    # machine-label format: tags are [label, source] and label_of() recovers the label
    assert {
        "frame_index",
        "bbox",
        "center",
        "tags",
        "confidence",
        "model_id",
        "run_id",
        "reviewed",
    } <= set(dets[0])
    assert {label_of(d["tags"]) for d in dets} == {"player", "in_play_ball"}
    assert len(dets) == summary["detections"]

    ball = _read(out / "ball_track.jsonl")
    assert len(ball) == N
    assert summary["frames_processed"] == N
    assert json.loads((out / "summary.json").read_text())["config"]["stride"] == 1


def test_person_only_is_off_by_default_and_roles_come_from_colour(video, tmp_path):
    default = run_inference(
        video, tmp_path / "a", FakeDetector(), InferenceConfig(batch_size=4)
    )
    assert "kit_roles" not in default
    out = tmp_path / "b"
    summary = run_inference(
        video, out, FakeDetector(), InferenceConfig(batch_size=4, person_only=True)
    )
    rows = _read(out / "tracklets.jsonl")
    assert rows and {r["tags"][0] for r in rows} <= {"player", "referee", "goalkeeper"}
    assert summary["kit_roles"]["status"] in {"ok", "skipped", "failed"}
    assert summary["players"] == default["players"]  # same people tracked either way


def test_ball_gap_is_interpolated_and_stray_ignored(video, tmp_path):
    out = tmp_path / "out"
    run_inference(video, out, FakeDetector())
    ball = _read(out / "ball_track.jsonl")
    assert {b["track_id"] for b in ball} == {1}
    assert [b["source"] for b in ball if b["frame_index"] in GAP] == [
        "interpolated"
    ] * len(GAP)
    stray = ball[STRAY_FRAME]
    assert stray["source"] == "detected" and stray["center"]["x"] < 0.8


@pytest.mark.parametrize("kind", ["bidirectional", "viterbi", "consensus"])
def test_offline_ball_trackers_write_the_same_format(video, tmp_path, kind):
    out = tmp_path / "out"
    summary = run_inference(
        video, out, FakeDetector(), InferenceConfig(ball_tracker=kind)
    )
    assert summary["config"]["ball_tracker"] == kind
    ball = _read(out / "ball_track.jsonl")
    assert len(ball) == summary["frames_processed"]
    assert set(ball[0]) == {
        "frame_index", "track_id", "source", "bbox", "center", "confidence"
    }  # fmt: skip
    assert sum(b["source"] != "none" for b in ball) > len(ball) // 2


def test_cli_ball_tracker_choice_is_validated():
    with pytest.raises(SystemExit):
        run_inference_cli(["--video", "x.mp4", "--out", "o", "--ball-tracker", "nope"])


def test_player_ids_are_stable(video, tmp_path):
    out = tmp_path / "out"
    summary = run_inference(video, out, FakeDetector())
    rows = _read(out / "tracklets.jsonl")
    assert {r["track_id"] for r in rows} == {1, 2}
    assert len(rows) == 2 * N
    assert summary["players"]["tracklets"] == 2


def test_start_stride_and_max_frames(video, tmp_path):
    out = tmp_path / "out"
    cfg = InferenceConfig(start=4, stride=3, max_frames=5)
    summary = run_inference(video, out, FakeDetector(), cfg)
    assert [b["frame_index"] for b in _read(out / "ball_track.jsonl")] == [
        4,
        7,
        10,
        13,
        16,
    ]
    assert summary["frames_processed"] == 5


def test_iter_frames_stops_at_end(video):
    cap = cv2.VideoCapture(str(video))
    assert len(list(iter_frames(cap, N - 2, 10, 1))) == 2


def test_select_device_is_valid():
    assert select_device() in {"cuda", "mps", "cpu"}


def test_cli_rejects_missing_weights(video, tmp_path):
    with pytest.raises(SystemExit):
        run_inference_cli(
            [
                "--video",
                str(video),
                "--out",
                str(tmp_path),
                "--weights",
                str(tmp_path / "nope.pt"),
            ]
        )


REAL_WEIGHTS = Path("/mnt/storage/models/rtdetr_1920_v11/best.pt")


@pytest.mark.slow
@pytest.mark.skipif(
    not REAL_WEIGHTS.exists(), reason="RT-DETR weights not on this machine"
)
def test_real_detector_smoke(video, tmp_path):
    exit_code = run_inference_cli(
        [
            "--video",
            str(video),
            "--out",
            str(tmp_path / "out"),
            "--weights",
            str(REAL_WEIGHTS),
            "--max-frames",
            "2",
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "out" / "summary.json").exists()


def test_person_only_roles_survive_the_two_stages(video, tmp_path):
    """The job runner detects and saves, later reloads to give roles and finish, then reloads and finishes again."""
    out = tmp_path / "out"
    out.mkdir()
    cfg = InferenceConfig(person_only=True)
    save_detected(detect_video(video, out, FakeDetector(), cfg))
    detected = load_detected(video, out)
    assert {r["tags"][0] for r in detected.tracklets} == {"person"}
    apply_kit_roles(detected, None, "why there is no model")
    first = finish_video(detected, calibrate=False)
    assert first["kit_roles"]["reason"] == "why there is no model"
    again = finish_video(load_detected(video, out), calibrate=False)
    assert again["kit_roles"] == first["kit_roles"]
    assert {r["tags"][0] for r in _read(out / "tracklets.jsonl")} == {"player"}


def test_file_inference_defaults_to_the_offline_vote_at_1920(video, tmp_path, monkeypatch):
    """What a match job and the CLI run unless told otherwise (T-90); ``online`` stays available for live output."""
    summary = run_inference(video, tmp_path / "out", FakeDetector())
    assert (summary["config"]["imgsz"], summary["config"]["ball_tracker"]) == (1920, "consensus")

    built = {}
    monkeypatch.setattr(
        "footy_track.detectors.ultralytics.UltralyticsObjectDetector", lambda **kw: built.update(kw)
    )
    make_real_detector_factory(tmp_path / "best.pt", device="cpu")()
    assert built["imgsz"] == 1920  # the job's detector, not only what its summary claims


def test_cli_refuses_online_thresholds_it_would_ignore(tmp_path, capsys):
    (tmp_path / "w.pt").write_bytes(b"")
    args = ["--video", "x.mp4", "--out", "o", "--weights", str(tmp_path / "w.pt"), "--ball-start-conf", "0.4"]
    with pytest.raises(SystemExit):
        run_inference_cli(args)
    assert "--ball-tracker online only" in capsys.readouterr().err
