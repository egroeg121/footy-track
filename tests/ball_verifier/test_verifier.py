"""The verifier's pieces on a synthetic panning shot with a parked and a moving ball."""

from dataclasses import replace

import numpy as np

from footy_track.ball_eval.detection_replay import (
    CandidateCache,
    read_cache,
    write_cache,
)
from footy_track.ball_trackers.detection_tracker import BallCandidate
from footy_track.ball_trackers.viterbi import ViterbiBallTracker
from footy_track.ball_verifier.data import candidate_label, ranges
from footy_track.ball_verifier.features import NAMES, clip_features
from footy_track.ball_verifier.union import union
from footy_track.ball_verifier.video import camera_steps, move, stack, transform

W, H = 960, 540
PAN = 6  # px a frame


def _shot(n=20):
    rng = np.random.default_rng(0)
    pitch = rng.integers(0, 255, (H // 8, (W + PAN * n) // 8 + 1), np.uint8)
    pitch = np.repeat(np.repeat(pitch, 8, 0), 8, 1)
    return {
        t: np.dstack([pitch[:, PAN * t : PAN * t + W]] * 3).copy() for t in range(n)
    }


def test_camera_motion_keeps_a_pitch_spot_still():
    frames = _shot()
    steps = camera_steps(frames)
    x, _ = move(transform(steps, 8, 4), 500, 200)
    assert abs(x - (500 - 4 * PAN)) < 1.5
    crops = stack(frames, steps, 8, 500, 200).astype(int)
    assert np.abs(crops - crops[2]).mean() < 8  # same texture in all five


def test_features_tell_a_parked_ball_from_a_moving_one():
    steps = camera_steps(_shot(40))

    def box(x, y):
        return BallCandidate((x - 5) / W, (y - 5) / H, 10 / W, 10 / H, 0.5)

    frames = [(t, [box(600 - PAN * t, 100), box(100 + 20 * t, 300)]) for t in range(40)]
    f = clip_features(CandidateCache("c", (W, H), frames), steps)
    static = NAMES.index("static")
    assert f[20][0, static] > 0.9
    assert f[20][1, static] < 0.1


def test_labels():
    lab = {"ball": [[0.5, 0.5]], "not_ball": [[0.1, 0.1]], "full": False}
    size = (1920, 1080)
    assert candidate_label((0.501, 0.5), lab, size, 14) == 1
    assert candidate_label((0.51, 0.5), lab, size, 14) == -1  # near, not on
    assert candidate_label((0.1, 0.1), lab, size, 14) == 0
    assert candidate_label((0.8, 0.8), lab, size, 14) == -1  # unreviewed
    assert candidate_label((0.8, 0.8), {**lab, "full": True}, size, 14) == 0
    assert ranges([100, 40, 90], 10) == [[30, 50], [80, 110]]


def test_viterbi_follows_p_ball_over_detector_confidence(tmp_path):
    tracker = ViterbiBallTracker(min_conf=0.02)
    for t in range(12):
        boot = BallCandidate(0.2, 0.2, 0.01, 0.01, 0.9, p_ball=0.02)
        ball = BallCandidate(0.6 + 0.005 * t, 0.6, 0.01, 0.01, 0.05, p_ball=0.95)
        tracker.update(t, [boot, ball])
    assert all(abs(p.x - 0.6) < 0.1 for p in tracker.points())
    cache = CandidateCache(
        "c", (1920, 1080), [(0, [BallCandidate(0, 0, 0.1, 0.1, 0.5, 0.25)])]
    )
    write_cache(tmp_path / "c.jsonl", cache)
    assert read_cache(tmp_path / "c.jsonl").frames == cache.frames


def test_union_averages_agreeing_boxes_and_halves_lone_ones():
    meta = {"weights_sha8": "x"}
    near = BallCandidate(0.5, 0.5, 0.01, 0.01, 0.4)
    a = CandidateCache("c", (1000, 1000), [(0, [near])], meta)
    b = CandidateCache(
        "c",
        (1000, 1000),
        [(0, [replace(near, x=0.505, confidence=0.8), replace(near, x=0.9)])],
        meta,
    )
    cands = union(a, b).frames[0][1]
    assert [round(c.confidence, 2) for c in cands] == [0.6, 0.2]
    assert cands[0].x == 0.505
