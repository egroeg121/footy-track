import json
import random

import cv2
import numpy as np
import pytest

from footy_track import splits
from footy_track.ball_detector import autolabel, human, items, scoring, tiles
from footy_track.ball_detector.items import TRAIN, VAL, Item, LeakageError
from footy_track.scripts import ball_detector

HELDOUT = "everton-vs-crystal-palace-2026-27_seg001"
TRAIN_MATCH = "everton-vs-chelsea-2026-27"


@pytest.fixture(autouse=True)
def _seed_registers(monkeypatch, tmp_path):
    reg = tmp_path / "match_splits.json"
    reg.write_text(json.dumps({
        TRAIN_MATCH: {"split": "train", "aliases": [], "assigned": "2026-01-01T00:00:00+00:00", "reason": "t"},
        "everton-vs-crystal-palace-2026-27": {"split": "heldout", "aliases": [], "assigned": "2026-01-01T00:00:00+00:00",
                                              "reason": "t"},
    }))
    monkeypatch.setenv("FOOTY_MATCH_SPLITS", str(reg))
    monkeypatch.setenv("FOOTY_MATCH_SPLITS_ALLOW_SEED", "1")
    splits.clear_cache()
    yield
    splits.clear_cache()


def _clip(pred) -> str:
    return next(c for n in range(500) if pred(c := f"{TRAIN_MATCH}_seg{n:03d}"))


def _train_clip() -> str:
    return _clip(lambda c: items.role_for(c) == TRAIN)


@pytest.mark.parametrize("role", [TRAIN, VAL])
def test_heldout_match_is_refused(role):
    assert items.role_for(HELDOUT) is None
    with pytest.raises(LeakageError):
        items.check(HELDOUT, role)


def test_eval_and_held_back_clips_never_train(tmp_path):
    eval_clip = _clip(lambda c: splits.split_of_name(c) == splits.EVAL_IN_MATCH)
    held = _clip(lambda c: splits.split_of_name(c) == splits.TRAIN and items.held_back(c))
    for clip in (eval_clip, held):
        assert items.role_for(clip) == VAL
        with pytest.raises(LeakageError):
            items.write(tmp_path / "items.jsonl", [Item(clip, 1, TRAIN, "x")])
    with pytest.raises(LeakageError):
        items.check(_train_clip(), VAL)


def test_read_rechecks_a_tampered_store(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_text(json.dumps({"clip": HELDOUT, "frame": 1, "role": TRAIN, "source": "x"}) + "\n")
    with pytest.raises(LeakageError):
        items.read(path)


def _cands(xs, conf):
    return [autolabel.Candidate(f, (x, 500.0, 12.0, 12.0), conf[f]) for f, x in enumerate(xs)]


def test_autolabel_keeps_low_confidence_frames_of_a_moving_track_and_drops_a_static_box():
    n = 30
    conf = [0.8] * n
    conf[10:13] = [0.15] * 3
    ball = _cands([200 + 15 * f for f in range(n)], conf)
    boot = [autolabel.Candidate(f, (1500.0, 900.0, 14.0, 14.0), 0.7) for f in range(n)]  # parked spare ball
    got = autolabel.agreed(ball + boot, [(0.0, 0.0)] * n)
    assert {c.box for c in got.values()} == {c.box for c in ball}
    assert got[11].conf == 0.15
    assert 11 in autolabel.pick_frames(got, {}, cap=5)


def test_camera_motion_does_not_make_a_static_box_look_moving():
    n = 30
    players = {f: {t: (100.0 * t + 12 * f, 300.0) for t in range(5)} for f in range(n)}
    offsets = autolabel.camera_offsets(players, n)
    parked = _cands([300 + 12 * f for f in range(n)], [0.8] * n)
    assert autolabel.agreed(parked, offsets) == {}


def test_tile_keeps_the_ball_at_native_size():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    item = Item(_train_clip(), 3, TRAIN, "t", balls=[[1900.0, 1060.0, 12.0, 12.0]])
    out = tiles.make(item, frame, random.Random(1), per_ball=5, background=0)
    for _, image, rows in out:
        assert image.shape == (960, 960, 3)
        _, _, _, w, h = map(float, rows[0].split())
        assert (round(w * 960), round(h * 960)) == (12, 12)


def test_frame_with_only_a_rejected_box_gives_a_small_grey_padded_negative():
    frame = np.full((1080, 1920, 3), 7, np.uint8)
    item = Item(_train_clip(), 3, TRAIN, "t", negatives=[[50.0, 50.0, 10.0, 10.0]], full_known=False)
    [(_, image, rows)] = tiles.make(item, frame, random.Random(0))
    assert rows == []
    assert (image == 7).any(axis=2).sum() == tiles.NEG_CROP**2


def test_score_counts_top1_hits_and_candidate_recall():
    truth = [[100.0, 100.0, 10.0, 10.0]]
    frames = [(truth, [([101.0, 100.0, 10.0, 10.0], 0.9)]),
              (truth, [([500.0, 500.0, 10.0, 10.0], 0.8), ([100.0, 100.0, 10.0, 10.0], 0.1)])]
    s = scoring.score(frames)
    assert (s["precision"], s["recall"], s["candidate_recall"]) == (1.0, 0.5, 1.0)


def test_sources_are_switchable_families():
    assert items.family("ball_gt_marks_ball_train_v1/checks") == items.HAND_SAMPLED
    assert items.family("ball_v4/v11/train") == items.V11
    assert items.family("ball_v4/ball_v2/train") == items.family("ball_gt_marks") == items.HUMAN
    assert items.family("pseudo_hard") == items.PSEUDO
    assert items.family("external/T-75") == items.EXTERNAL


def test_external_labels_only_reach_training_clips(tmp_path):
    row = json.dumps({"frame_index": 4, "bbox": {"x": 0.5, "y": 0.5, "w": 0.01, "h": 0.01}, "tags": ["in_play_ball"]})
    eval_clip = _clip(lambda c: splits.split_of_name(c) == splits.EVAL_IN_MATCH)
    for clip in (HELDOUT, eval_clip, _train_clip()):
        (tmp_path / f"{clip}.jsonl").write_text(row + "\n")
    got, skipped = human.sidecar_items(tmp_path, "t75")
    assert [(it.clip, it.role, it.source) for _, it in got] == [(_train_clip(), TRAIN, "external/t75")]
    assert skipped["rows of clips that are not for training"] == 2


def test_external_labels_find_the_video_under_an_alias_name_and_warn_on_a_skip(tmp_path, capsys):
    clip = next(c for n in range(500) if items.role_for(c := f"arsenal_mancity_seg{n:03d}") == TRAIN)
    lost = _train_clip()
    labels, clips = tmp_path / "labels", tmp_path / "root" / "clips"
    labels.mkdir()
    clips.mkdir(parents=True)
    video = cv2.VideoWriter(str(clips / f"{clip.replace('mancity', 'mancity_20250925')}.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"), 25, (192, 108))
    for _ in range(5):
        video.write(np.zeros((108, 192, 3), np.uint8))
    video.release()
    row = json.dumps({"frame_index": 2, "bbox": {"x": 0.5, "y": 0.5, "w": 0.01, "h": 0.01}, "tags": ["in_play_ball"]})
    for name in (clip, lost):
        (labels / f"{name}.jsonl").write_text(row + "\n")
    ball_detector.main(["external", "--data-root", str(tmp_path / "root"), "--labels", str(labels), "--name", "t",
                        "--out", str(tmp_path / "out")])
    assert [(i.clip, i.frame) for i in items.read(tmp_path / "out" / "items.jsonl")] == [(clip, 2)]
    assert f"WARNING: {lost}: no video" in capsys.readouterr().err
