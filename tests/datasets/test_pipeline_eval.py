"""``datasets.pipeline_run`` / ``pipeline_eval``: the real online pipeline stored per (weights, config) and scored
with the panel estimators. Synthetic video, fake detector, no weights."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from footy_track import splits
from footy_track.ball_eval import panel as P
from footy_track.datasets import detector_run as dr
from footy_track.datasets import panel_eval as pe
from footy_track.datasets import pipeline_eval as pv
from footy_track.datasets import pipeline_run as pr
from footy_track.datasets.items import Item, canonical_json
from footy_track.inference.fake_detector import GAP, FakeDetector, _bounce
from footy_track.inference.pipeline import InferenceConfig
from tests.datasets.test_panel_eval import write_version

HELD = splits.EVAL_HELDOUT
W, H, N = 320, 180, 30
CLIP = "a_seg001"
SHA = "f" * 64


@pytest.fixture
def video(tmp_path):
    path = tmp_path / f"{CLIP}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for i in range(N):
        writer.write(np.full((H, W, 3), i * 8, dtype=np.uint8))
    writer.release()
    return path


def dets_dir(tmp_path, video, config=None):
    """What ``detector_run`` stores for the clip."""
    config = config or InferenceConfig()
    stored, _ = dr.detect_clip(video, FakeDetector(), CLIP)
    stored.meta["settings"] = dr.settings(config.imgsz, config.detect_conf)
    stored.save(tmp_path / "dets" / f"{CLIP}.npz")
    return tmp_path / "dets"


def rows(run_dir, name):
    return [json.loads(x) for x in (run_dir / CLIP / name).read_text().splitlines()]


def test_replaying_stored_detections_gives_the_models_outputs_and_runs_resume(tmp_path, video):
    def no_model():
        raise AssertionError("the detector must not run when its output is stored")

    model = pr.run_clips({CLIP: video}, tmp_path / "m", weights_sha256=SHA, make_detector=FakeDetector)
    replay = pr.run_clips({CLIP: video}, tmp_path / "r", weights_sha256=SHA, dets_dir=dets_dir(tmp_path, video),
                          make_detector=no_model)  # fmt: skip
    assert model["done"] == replay["done"] == [CLIP] and (model["replayed"], replay["replayed"]) == (0, 1)
    a, b = pr.run_dir(tmp_path / "m", SHA), pr.run_dir(tmp_path / "r", SHA)
    assert a.parts[-2:] == (SHA[:12], pr.config_hash()) and not list(a.glob(".*"))
    for name in ("tracklets.jsonl", "ball_track.jsonl"):
        one, two = rows(a, name), rows(b, name)
        assert one and len(one) == len(two)
        for x, y in zip(one, two, strict=True):
            assert {k: v for k, v in x.items() if k not in ("bbox", "center", "confidence")} == {
                k: v for k, v in y.items() if k not in ("bbox", "center", "confidence")
            }
            assert (x["bbox"] is None) == (y["bbox"] is None)
            if x["bbox"]:
                assert x["bbox"] == pytest.approx(y["bbox"], abs=1e-6)
    again = pr.run_clips({CLIP: video}, tmp_path / "r", weights_sha256=SHA)
    assert again["skipped"] == [CLIP] and not again["done"]


def test_unusable_detections_fall_back_to_the_model_and_a_failure_is_per_clip(tmp_path, video):
    other = dets_dir(tmp_path, video, InferenceConfig(imgsz=640))  # another size: not this pipeline's detector pass
    st = pr.run_clips({CLIP: video}, tmp_path / "o", weights_sha256=SHA, dets_dir=other)
    assert CLIP in st["failed"] and not pr.read_run(pr.run_dir(tmp_path / "o", SHA) / CLIP)
    st = pr.run_clips({"bad": tmp_path / "none.mp4", CLIP: video}, tmp_path / "o", weights_sha256=SHA, dets_dir=other,
                      make_detector=FakeDetector)  # fmt: skip
    assert st["done"] == [CLIP] and list(st["failed"]) == ["bad"] and st["replayed"] == 0
    assert sorted(p.name for p in pr.run_dir(tmp_path / "o", SHA).iterdir()) == [CLIP]


def test_a_config_or_code_change_is_a_new_model_version(tmp_path):
    base = pr.config_hash()
    assert pr.config_hash(InferenceConfig(track_iou=0.2)) != base
    assert pr.config_hash(InferenceConfig(ball_max_missed=5)) != base
    assert pr.config_hash(InferenceConfig(overlay=True, batch_size=2)) == base
    assert pr.config_hash(fingerprint="changed code") != base
    assert pr.model_version(SHA) == f"{SHA[:12]}-{base}"
    assert pr.default_config() == InferenceConfig()
    for name in ("bidirectional", "viterbi", "consensus"):  # the default tracker's code is part of the version
        assert f"ball_trackers/{name}.py" in pr.CODE_FILES


def panel_items(boxes_of):
    """One 5-frame panel window (frames 0, 5, .., 20) of the synthetic clip; ball and players complete."""
    out = []
    for i in range(P.WINDOW_FRAMES):
        f = i * 5
        payload = {
            "boxes": boxes_of(f), "checks": [], "marker": None,
            "panel": {
                "panel": "ball-eval-v1", "match": "a", "window_id": "a:w00000", "n_windows": 1,
                "n_windows_total": 10, "width": W, "height": H, "suggest": "blind", "labelled": True,
                "players_complete": True, "accepted_suggestion": False, "player_prefill": "blind",
            },
        }  # fmt: skip
        out.append(Item(f"{CLIP}:{f}", HELD, "a", CLIP, CLIP, f, "ball", 1, canonical_json(payload)))
    return out


def truth(f):
    """Exactly what the fake detector saw, plus the ball where it was (also during its gap)."""
    fake = FakeDetector()
    fake.seen = f
    (frame,) = fake.predict_frames([np.zeros((H, W, 3))])
    boxes = [(d.label, (d.x, d.y, d.w, d.h)) for d in frame.detections if d.confidence > 0.5]
    if f in GAP:
        boxes.append(("in_play_ball", (_bounce(0.1 + 0.02 * f, 0.1, 0.9), 0.3, 0.012, 0.02)))
    return [{"label": label, "tier": 1, "rejected": False, "source": "hand_label",
             **dict(zip("xywh", xywh, strict=True))} for label, xywh in boxes]  # fmt: skip


def test_pipeline_outputs_are_scored_with_the_panel_estimators(tmp_path, video):
    pr.run_clips({CLIP: video}, tmp_path / "out", weights_sha256=SHA, make_detector=FakeDetector)
    run = pv.PipelineRun.of(tmp_path / "out", SHA)
    assert (run.name, run.version) == ("pipeline", pr.model_version(SHA))
    dv = write_version(tmp_path, 1, panel_items(truth))
    assert pr.pipeline_clips(dv) == {CLIP: {CLIP}}
    ball = pe.PanelBallAdapter(draws=10).evaluate(run, dv, HELD)
    assert ball.metrics["panel_precision_r10"] == 1.0 and ball.n_items == 5
    players = pv.PipelinePlayerAdapter(draws=10).evaluate(run, dv, HELD)
    assert players.metrics["panel_players_player_recall"] == 1.0
    assert players.metrics["panel_players_player_precision"] == 1.0
    assert not [k for k in players.metrics if "coach" in k or "ap50" in k]


def test_an_unprocessed_clip_or_another_config_is_never_scored(tmp_path, video):
    dv = write_version(tmp_path, 1, panel_items(truth))
    pr.run_clips({CLIP: video}, tmp_path / "out", weights_sha256=SHA, make_detector=FakeDetector)
    for run in (
        pv.PipelineRun.of(tmp_path / "nowhere", SHA),
        pv.PipelineRun(pr.run_dir(tmp_path / "out", SHA), f"{SHA[:12]}-00000000"),
    ):
        with pytest.raises(pe.PanelCoverageError):
            pe.PanelBallAdapter(draws=5).evaluate(run, dv, HELD)
        with pytest.raises(pe.PanelCoverageError):
            pv.PipelinePlayerAdapter(draws=5).evaluate(run, dv, HELD)
