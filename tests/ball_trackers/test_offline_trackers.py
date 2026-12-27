"""Synthetic tests for the bidirectional and Viterbi ball trackers (no GPU, no video)."""

from __future__ import annotations

import math

import pytest

from footy_track.ball_trackers.bidirectional import (
    BidirectionalBallTracker,
    run_reversed,
)
from footy_track.ball_trackers.consensus import vote
from footy_track.ball_trackers.despike import drop_excursions
from footy_track.ball_trackers.detection_tracker import (
    DETECTED,
    INTERPOLATED,
    NONE,
    BallCandidate,
    BallPoint,
    DetectionBallTracker,
)
from footy_track.ball_trackers.factory import TRACKER_KINDS, make_ball_tracker
from footy_track.ball_trackers.viterbi import ViterbiBallTracker, confidence_logodds

W, H = 1920, 1080
OFFLINE = ("bidirectional", "viterbi", "consensus")


def cand(cx: float, cy: float, conf: float) -> BallCandidate:
    """Candidate centred at pixel (cx, cy); 10 px box."""
    return BallCandidate((cx - 5) / W, (cy - 5) / H, 10 / W, 10 / H, conf)


def ball_xy(f: int) -> tuple[float, float]:
    return 400 + 10 * f, 600 - 2 * f  # real ball: slow, steady


def run(kind: str, frames: dict[int, list[BallCandidate]], n: int, **params):
    tracker = make_ball_tracker(kind, (W, H), **params)
    for f in range(n):
        tracker.update(f, frames.get(f, []))
    return tracker.points()


def err_px(p, f: int) -> float:
    gx, gy = ball_xy(f)
    return math.hypot((p.x + p.w / 2) * W - gx, (p.y + p.h / 2) * H - gy)


def fp_first_then_ball(early_conf: float = 0.3) -> dict[int, list[BallCandidate]]:
    """A confident crowd FP first, weak followers near it, the real ball only
    weakly visible (``early_conf``) until it becomes confident at frame 20."""
    frames: dict[int, list[BallCandidate]] = {f: [] for f in range(30)}
    for f in range(30):
        x, y = ball_xy(f)
        frames[f].append(cand(x, y, early_conf if f < 20 else 0.85))
    for f in range(5):
        frames[f].append(cand(1500, 80, 0.9))  # steward at the hoarding
    for f in range(5, 20):  # weak candidates that keep following the FP
        frames[f].append(cand(1500 + 3 * (f - 5), 80, 0.25))
    return frames


def test_factory_kinds_and_unknown():
    for kind in TRACKER_KINDS:
        assert make_ball_tracker(kind, (W, H)) is not None
    with pytest.raises(ValueError):
        make_ball_tracker("nope", (W, H))


@pytest.mark.parametrize("kind", ["online", *OFFLINE])
def test_empty_input(kind):
    assert make_ball_tracker(kind, (W, H)).points() == []
    pts = run(kind, {}, 5)
    assert [p.source for p in pts] == [NONE] * 5


@pytest.mark.parametrize("kind", OFFLINE)
def test_recovers_early_real_ball_after_false_positive(kind):
    # Viterbi only believes a candidate that is better than a coin flip or sits on
    # a consistent path, so its real ball is a notch stronger than for the
    # bidirectional tracker (which follows weak candidates from a strong anchor).
    frames = fp_first_then_ball(0.3 if kind == "bidirectional" else 0.55)
    online = run("online", frames, 30)
    # the online tracker starts on the FP and never sees the weak real ball early
    assert all(
        p.source == NONE or err_px(p, f) > 100 for f, p in enumerate(online[:20])
    )
    pts = run(kind, frames, 30)
    good = [f for f in range(30) if pts[f].source != NONE and err_px(pts[f], f) < 10]
    assert set(range(5, 30)) <= set(good)
    # frames 0-4 hold a confident FP and a weak real ball: Viterbi may take either
    assert len(good) >= (28 if kind == "bidirectional" else 25)


@pytest.mark.parametrize("kind", OFFLINE)
def test_follows_one_ball_through_clean_sequence(kind):
    frames = {f: [cand(*ball_xy(f), 0.9)] for f in range(20)}
    pts = run(kind, frames, 20)
    assert all(p.source == DETECTED and err_px(p, f) < 1 for f, p in enumerate(pts))
    assert len({p.track_id for p in pts}) == 1


@pytest.mark.parametrize("kind", OFFLINE)
def test_short_gap_is_interpolated(kind):
    frames = {f: [cand(*ball_xy(f), 0.9)] for f in range(20) if not 8 <= f < 12}
    pts = run(kind, frames, 20)
    for f in range(8, 12):
        assert pts[f].source == INTERPOLATED
        assert err_px(pts[f], f) < 2
        assert pts[f].confidence is None


@pytest.mark.parametrize("kind", ["online", *OFFLINE])
def test_no_interpolation_across_a_very_long_gap(kind):
    frames = {f: [cand(*ball_xy(f), 0.9)] for f in range(60) if not 10 <= f < 50}
    pts = run(kind, frames, 60, **({"max_missed": 12} if kind == "online" else {}))
    assert all(pts[f].source == NONE for f in range(15, 45))


@pytest.mark.parametrize("kind", OFFLINE)
def test_camera_cut_keeps_both_sides_without_bridging(kind):
    frames = {}
    for f in range(30):
        pos = (400 + 8 * f, 500) if f < 15 else (1500 - 8 * (f - 15), 300)
        frames[f] = [cand(*pos, 0.9)]
    pts = run(kind, frames, 30)
    assert all(p.source == DETECTED for p in pts)
    assert pts[0].track_id != pts[29].track_id or kind == "viterbi"
    # no point is dragged between the two camera positions
    assert all(
        abs((p.x + p.w / 2) * W - ((400 + 8 * f) if f < 15 else (1500 - 8 * (f - 15))))
        < 2
        for f, p in enumerate(pts)
    )


@pytest.mark.parametrize("kind", OFFLINE)
def test_lone_weak_candidates_are_not_a_track(kind):
    frames = {f: [cand(300 + 400 * (f % 3), 200 + 50 * f, 0.15)] for f in range(10)}
    pts = run(kind, frames, 10)
    assert all(p.source == NONE for p in pts)


def test_reversed_run_matches_frame_indices_and_order():
    frames = [(f, [cand(*ball_xy(f), 0.9)]) for f in range(10, 20)]
    pts = run_reversed(frames, frame_size=(W, H))
    assert [p.frame_index for p in pts] == list(range(10, 20))
    assert all(p.source == DETECTED for p in pts)


def test_bidirectional_matches_online_when_online_is_right():
    frames = {f: [cand(*ball_xy(f), 0.9)] for f in range(20)}
    a = run("online", frames, 20)
    b = run("bidirectional", frames, 20)
    assert [(p.frame_index, p.source) for p in a] == [
        (p.frame_index, p.source) for p in b
    ]


def test_bidirectional_support_rules():
    frames = fp_first_then_ball()
    by_count = run("bidirectional", frames, 30, support="strong_count")
    assert sum(1 for f in range(5, 20) if err_px(by_count[f], f) < 10) >= 14
    with pytest.raises(ValueError):
        run("bidirectional", frames, 30, support="bogus")


def test_viterbi_and_bidirectional_write_the_same_row_format():
    frames = {f: [cand(*ball_xy(f), 0.9)] for f in range(5)}
    for kind in OFFLINE:
        row = run(kind, frames, 5)[0].to_row()
        assert set(row) == {
            "frame_index",
            "track_id",
            "source",
            "bbox",
            "center",
            "confidence",
        }


def test_confidence_logodds_is_monotone_and_follows_the_bands():
    xs = [0.1, 0.15, 0.3, 0.55, 0.65, 0.75, 0.85, 0.99]
    ys = [float(confidence_logodds(x)) for x in xs]
    assert ys == sorted(ys)
    assert confidence_logodds(0.55) < 0 < confidence_logodds(0.65)


def test_offline_trackers_accept_irregular_frame_indices():
    tracker = ViterbiBallTracker((W, H))
    for f in range(0, 40, 2):  # stride 2
        tracker.update(f, [cand(*ball_xy(f), 0.9)])
    pts = tracker.points()
    assert [p.frame_index for p in pts] == list(range(0, 40, 2))
    assert all(p.source == DETECTED for p in pts)


def test_online_tracker_is_unchanged_by_the_new_modules():
    t = DetectionBallTracker((W, H))
    t.update(0, [cand(100, 100, 0.9)])
    assert t.points()[0].source == DETECTED
    assert isinstance(BidirectionalBallTracker((W, H)), BidirectionalBallTracker)


# ---------------------------------------------------------------- constrained Viterbi

from footy_track.ball_trackers.viterbi import Anchor, ForbiddenDisc  # noqa: E402


def _tracker(frames: dict[int, list[BallCandidate]], n: int) -> ViterbiBallTracker:
    t = ViterbiBallTracker((W, H))
    for f in range(n):
        t.update(f, frames.get(f, []))
    return t


def _centre(p) -> tuple[float, float]:
    return (p.x + p.w / 2) * W, (p.y + p.h / 2) * H


def _rows(pts):
    return [p.to_row() for p in pts]


def test_constrained_without_constraints_is_identical_to_points():
    frames = fp_first_then_ball()
    frames[12] = []  # a hole too
    t = _tracker(frames, 30)
    assert _rows(t.constrained_points().points) == _rows(t.points())
    t2 = _tracker({}, 5)
    assert _rows(t2.constrained_points().points) == _rows(t2.points())


def test_anchor_frame_returns_the_anchor_even_without_a_detector_candidate():
    frames = {f: [cand(*ball_xy(f), 0.9)] for f in range(20)}
    frames[10] = []  # detector missed it
    ax, ay = ball_xy(10)
    res = _tracker(frames, 20).constrained_points([Anchor(10, (ax / W, ay / H))])
    px, py = _centre(res.points[10])
    assert (px, py) == pytest.approx((ax, ay))
    assert res.points[10].source == DETECTED
    assert not res.unreachable[10]


def test_anchor_overrides_a_confident_false_positive_both_directions():
    frames = fp_first_then_ball(early_conf=0.3)
    for f in range(30):  # a confident FP everywhere
        frames[f].append(cand(1500, 80, 0.95))
    t = _tracker(frames, 30)
    free = t.points()
    ax, ay = ball_xy(15)
    res = t.constrained_points([Anchor(15, (ax / W, ay / H))])
    assert err_px(res.points[15], 15) < 1
    # the anchor in the middle pulls both earlier and later frames onto the ball
    # never the FP, on either side of the anchor; confident later frames are the ball
    assert all(err_px(q, q.frame_index) < 1 for q in res.points if q.x is not None)
    assert all(err_px(res.points[f], f) < 1 for f in (16, 22, 25))
    assert res.points[15].track_id == res.points[25].track_id
    assert any(err_px(free[f], f) > 100 for f in range(30))  # unconstrained is fooled


def test_forbidden_disc_is_never_chosen():
    frames = {f: [cand(*ball_xy(f), 0.9)] for f in range(20)}
    t = _tracker(frames, 20)
    assert err_px(t.points()[8], 8) < 1
    bx, by = ball_xy(8)
    res = t.constrained_points(forbidden=[ForbiddenDisc(8, (bx / W, by / H), 15.0)])
    p = res.points[8]
    # the only candidate was rejected: no forced pick (interpolated across the hole at most)
    assert p.source != DETECTED
    assert res.points[7].source == DETECTED and res.points[9].source == DETECTED


def test_forbidden_disc_lets_a_weaker_candidate_win():
    frames = {f: [cand(*ball_xy(f), 0.9)] for f in range(20)}
    bx, by = ball_xy(8)
    frames[8].append(cand(bx + 25, by, 0.7))
    res = _tracker(frames, 20).constrained_points(
        forbidden=[ForbiddenDisc(8, (bx / W, by / H), 10.0)]
    )
    assert res.points[8].source == DETECTED
    assert _centre(res.points[8])[0] == pytest.approx(bx + 25)


def test_out_of_gate_candidate_is_dropped_and_frame_interpolated():
    frames = {f: [cand(*ball_xy(f), 0.9)] for f in range(20)}
    frames[6] = [cand(1800, 1000, 0.9)]  # far outside the anchor gate
    frames[7] = []
    a0, a1 = ball_xy(2), ball_xy(14)
    res = _tracker(frames, 20).constrained_points(
        [Anchor(2, (a0[0] / W, a0[1] / H)), Anchor(14, (a1[0] / W, a1[1] / H))]
    )
    # the far candidate is gated out, so frame 6 has no eligible candidate; the
    # path (5 -> 8, gap 3 <= max_gap) interpolates it, so it is not unreachable
    assert res.points[6].source == INTERPOLATED
    assert not res.unreachable[6] and 6 not in res.unreachable_frames
    assert err_px(res.points[6], 6) < 1  # on the ball's line, not at (1800, 1000)
    assert res.points[7].source == INTERPOLATED


def test_unreachable_frame_marker_when_window_has_no_eligible_candidates():
    frames = {0: [cand(*ball_xy(0), 0.9)], 12: [cand(1800, 1000, 0.9)]}
    a = ball_xy(0)
    t = _tracker(frames, 14)
    res = t.constrained_points([Anchor(0, (a[0] / W, a[1] / H))])
    assert res.points[12].source == "none" and res.unreachable[12]
    assert 12 in res.unreachable_frames
    assert not res.unreachable[0]


def test_margin_is_small_for_ambiguous_and_large_for_clear_frames():
    frames = {f: [cand(*ball_xy(f), 0.9)] for f in range(20)}
    bx, by = ball_xy(10)
    frames[10].append(cand(bx, by + 14, 0.88))  # near-identical rival
    frames[5].append(cand(1700, 900, 0.3))  # clearly worse rival
    res = _tracker(frames, 20).constrained_points()
    assert res.margin[10] is not None and res.margin[5] is not None
    assert 0 <= res.margin[10] < res.margin[5]
    assert res.margin[0] == float("inf")  # single candidate


def test_anchor_on_unknown_frame_raises():
    with pytest.raises(ValueError):
        _tracker({}, 3).constrained_points([Anchor(99, (0.5, 0.5))])


def test_viterbi_foot_penalty_leaves_a_shoe_and_is_off_by_default():
    player = (0.40, 0.40, 0.02, 0.10)  # its foot is at (0.41, 0.50)
    shoe = BallCandidate(0.407, 0.491, 0.006, 0.010, 0.75)
    ball = BallCandidate(0.60, 0.30, 0.006, 0.010, 0.70)
    frames = {f: [shoe, ball] for f in range(30)}

    def followed(**params):
        tracker = ViterbiBallTracker((1920, 1080), **params)
        tracker.set_players({f: [player] for f in frames})
        for f, cands in frames.items():
            tracker.update(f, cands)
        return tracker.points()[15].x

    assert followed() == shoe.x  # the stronger candidate
    assert followed(foot_penalty=3.0) == ball.x


def _detected(frame, px):
    return BallPoint(frame, "detected", 1, px / 1920, 0.5, 0.006, 0.010, 0.8)


def test_drop_excursions_removes_a_short_teleport_and_keeps_play():
    # the ball rolls right; for 10 frames the track sits on something 900 px away
    points = [_detected(f, 400 + 4 * f + (900 if 40 <= f < 50 else 0)) for f in range(100)]
    out = drop_excursions(points, (1920, 1080), 50.0)
    assert [p.frame_index for p in out if p.source == "none"] == list(range(40, 50))
    assert [p for p in out if p.source != "none"] == points[:40] + points[50:]


def test_drop_excursions_keeps_a_long_run_and_a_fast_pass():
    shot = [_detected(f, 100 + 30 * f) for f in range(40)]  # 0.8 widths a second
    assert drop_excursions(shot, (1920, 1080), 50.0) == shot
    two_long = [_detected(f, 300 if f < 100 else 1500) for f in range(200)]
    assert drop_excursions(two_long, (1920, 1080), 50.0) == two_long


def point(f: int, x: float | None, source: str = DETECTED, tid: int = 1) -> BallPoint:
    if x is None:
        return BallPoint(f)
    c = cand(x, 500, 0.9)
    return BallPoint(f, source, tid, c.x, c.y, c.w, c.h, 0.9 if source == DETECTED else None)


def xs(points) -> list[float | None]:
    return [None if p.source == NONE else round((p.x + p.w / 2) * W) for p in points]


def test_vote_keeps_only_what_two_passes_agree_on():
    a = [point(0, 100), point(1, 100), point(2, 900), point(3, None)]
    b = [point(0, 130), point(1, None), point(2, 400), point(3, None)]
    c = [point(0, None), point(1, None), point(2, 420), point(3, 700)]
    out = vote([a, b, c], (W, H), agree_px=60)
    # frame 0: two within 60 px; 1 and 3: one pass only; 2: the preferred pass is outvoted
    assert xs(out) == [100, None, 400, None]
    assert xs(vote([a, b, c], (W, H), agree_px=60, min_votes=3)) == [None] * 4


def test_vote_prefers_a_detected_box_and_numbers_tracks():
    a = [point(0, 100, INTERPOLATED), point(1, None), point(2, 100), point(3, 100, tid=2)]
    b = [point(0, 110), point(1, None), point(2, 100), point(3, 100, tid=2)]
    out = vote([a, b], (W, H))
    assert (out[0].source, xs(out)[0]) == (DETECTED, 110)
    # a gap starts a new track, so does the winning pass starting one
    assert [p.track_id for p in out] == [1, None, 2, 3]


def test_consensus_is_a_two_of_three_vote_by_default():
    # one confident false box, then nothing: two of the three trackers commit on sight, so only unanimity drops it
    frames = {f: [] for f in range(20)}
    frames[3] = [cand(1500, 80, 0.65)]
    assert run("online", frames, 20)[3].source == DETECTED
    assert run("viterbi", frames, 20)[3].source == NONE
    assert run("bidirectional", frames, 20)[3].source == DETECTED
    assert run("consensus", frames, 20)[3].source == DETECTED
    assert run("consensus", frames, 20, min_votes=3)[3].source == NONE


def test_vote_starts_a_new_track_when_another_pass_takes_over_elsewhere():
    a = [point(0, 100), point(1, 300), point(2, 300)]
    b = [point(0, 100), point(1, 900), point(2, 920)]
    c = [point(0, None), point(1, 900), point(2, 920)]
    assert [p.track_id for p in vote([a, b, c], (W, H))] == [1, 2, 2]
