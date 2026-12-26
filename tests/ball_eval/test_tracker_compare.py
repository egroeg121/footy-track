"""The tracker comparison: what it keeps of a pipeline run, and what it measures from a replay."""

import json

import cv2
import numpy as np
import pytest

from footy_track.ball_eval import detection_replay as dr
from footy_track.ball_eval import path_flags as pf
from footy_track.ball_eval import tracker_compare as tc
from footy_track.scripts import ball_tracker_compare as script

SIZE = (1920, 1080)


def _box(x, y, w=0.006, h=0.011):
    return {"x": x - w / 2, "y": y - h / 2, "w": w, "h": h}


def _run_dir(path, ball_frames, n=100):
    """A pipeline output folder: a ball drifting right on ``ball_frames``, one player on every frame."""
    path.mkdir()
    rows = [
        {"frame_index": f, "tags": ["in_play_ball"], "confidence": 0.9,
         "bbox": _box(0.3 + 0.001 * f, 0.5)}
        for f in ball_frames
    ]  # fmt: skip
    (path / "detections.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (path / "tracklets.jsonl").write_text(
        "".join(
            json.dumps({"frame_index": f, "track_id": 1, "bbox": _box(0.7, 0.6, 0.02, 0.1)})
            + "\n"
            for f in range(n)
        )
    )  # fmt: skip
    (path / "summary.json").write_text(
        json.dumps({"video_fps": 50.0, "frames_processed": n, "config": {}})
    )
    return path


def test_extract_replay_and_measure(tmp_path):
    run = _run_dir(tmp_path / "c001", range(0, 50))
    (tmp_path / "data" / "m").mkdir(parents=True)
    tc.extract_clip(run, tmp_path / "data" / "m", "m_seg001", SIZE)
    [(match, path)] = tc.clip_paths(tmp_path / "data")
    cache = dr.read_cache(path)
    assert (match, len(cache.frames), cache.meta["fps"]) == ("m", 100, 50.0)

    gt = dr.ClipGT("m_seg001")
    gt.marks[dr.HUMAN] = {
        10: [(0.31, 0.5)],  # followed
        20: [(0.6, 0.2)],  # the tracker is elsewhere
        90: [(0.4, 0.5)],  # no detection: a miss
    }
    res = tc.run_clip(
        match, cache, pf.load_players(tc.players_of(path)),
        script.tracker_fn("online"), gt,
    )  # fmt: skip
    s = tc.summarise([res])
    assert (s["hit"], s["wrong"], s["miss"]) == (1, 1, 1)
    assert s["coverage"] == pytest.approx(0.5)
    assert s["minutes"] == pytest.approx(100 / 50 / 60)
    assert s["flags"] == 0
    assert "| m | online |" in tc.table([("m", "online", s)])


def test_parse_config():
    assert script.parse_config("viterbi") == ("viterbi", {})
    assert script.parse_config("viterbi:enter_cost=6,max_gap=8") == (
        "viterbi",
        {"enter_cost": 6.0, "max_gap": 8.0},
    )


def test_marks_leave_out_panel_repeats(tmp_path):
    row = {"frame_index": 3, "tags": ["in_play_ball", "labeller"], "bbox": _box(0.5, 0.5)}
    for name in ("m_seg001", "m_seg001__b"):
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
    marks = script.load_marks([tmp_path])
    assert list(marks) == ["m_seg001"]
    assert len(marks["m_seg001"].marks[dr.HUMAN][3]) == 1


def _video(path, offset):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    for i in range(12):
        img = np.zeros((180, 320, 3), np.uint8)
        x = 20 * (i + offset)
        img[:, x : x + 40] = 255  # a bar that moves every frame
        out.write(img)
    out.release()


@pytest.mark.parametrize(("offset", "same"), [(0, True), (1, False)])
def test_check_frames_sees_an_off_by_one(tmp_path, offset, same):
    for folder, off in (("marked", 0), ("replayed", offset)):
        (tmp_path / folder).mkdir()
        _video(tmp_path / folder / "m_seg001.mp4", off)
    gt = dr.ClipGT("m_seg001")
    gt.marks[dr.HUMAN] = {5: [(0.5, 0.5)]}
    ok = script.check_frames({"m_seg001": gt}, tmp_path / "marked", tmp_path / "replayed")
    assert ok is same
