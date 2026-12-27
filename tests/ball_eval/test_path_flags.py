"""Synthetic tracks for the ball path flags: what must be flagged, and what normal play must not be."""

import json
import random

import cv2
import numpy as np
import pytest

from footy_track import splits
from footy_track.ball_eval import ball_look as bl
from footy_track.ball_eval import path_flags as pf
from footy_track.scripts import ball_path_flags as script

#: Player boxes are 40 x 100 px, so one player height is 100 px.
PW, PH = 40, 100
STANDING = [
    (200, 500),
    (500, 450),
    (800, 600),
    (1100, 500),
    (1400, 650),
    (1700, 550),
]  # feet


def _player(fx, fy):
    return (
        (fx - PW / 2) / pf.FRAME_W,
        (fy - PH) / pf.FRAME_H,
        PW / pf.FRAME_W,
        PH / pf.FRAME_H,
    )


def _ball(frame, px, py, source="detected"):
    return pf.BallAt(
        frame,
        (
            (px - 6) / pf.FRAME_W,
            (py - 6) / pf.FRAME_H,
            12 / pf.FRAME_W,
            12 / pf.FRAME_H,
        ),
        source,
    )


def _players(n, pan=0.0):
    """``pan``: pixels per frame the whole picture shifts."""
    return {
        f: {i: _player(x + pan * f, y) for i, (x, y) in enumerate(STANDING)}
        for f in range(n)
    }


def _types(flags):
    return [f.type for f in flags]


@pytest.mark.parametrize("fps", [25, 60])
def test_normal_pass_is_not_flagged(fps):
    # 20 player heights a second, a hard pass: faster than most play
    ball = [_ball(f, 300 + 2000 / fps * f, 300) for f in range(int(fps * 0.6))]
    assert pf.find_flags(ball, _players(60), fps) == []


def test_camera_pan_is_not_flagged_but_would_be_without_compensation():
    pan = 180.0  # px per frame at 25 fps = 45 heights a second
    ball = [_ball(f, 100 + pan * f, 300) for f in range(12)]
    assert pf.find_flags(ball, _players(12, pan=pan), 25) == []
    assert "jump" in _types(pf.find_flags(ball, _players(12), 25))


def test_zoom_is_removed():
    a = {i: _player(x, y) for i, (x, y) in enumerate(STANDING)}
    b = {}
    for i, (x, y) in enumerate(STANDING):
        bx, by, bw, bh = _player(x * 1.1 + 30, y * 1.1)
        b[i] = (bx - bw * 0.05, by - bh * 0.1, bw * 1.1, bh * 1.1)
    got = pf.compensate((1000, 300), 0, 1, {0: a, 1: b})
    assert got == pytest.approx((1130, 330), abs=2)


@pytest.mark.parametrize("fps", [25, 50])
def test_teleport_is_a_jump_and_cards_both_sides(fps):
    ball = [_ball(f, 300 + 2 * f, 300) for f in range(10)] + [
        _ball(f, 1300 + 2 * f, 300) for f in range(10, 20)
    ]
    (flag,) = pf.find_flags(ball, _players(20), fps)
    assert (flag.type, flag.frames) == ("jump", (9, 10))


def test_jump_after_a_long_gap_is_not_judged():
    ball = [_ball(0, 300, 300), _ball(100, 1300, 300)]
    assert pf.find_flags(ball, _players(101), 25) == []


def test_interpolated_points_do_not_hide_a_jump():
    ball = [_ball(0, 300, 300)]
    ball += [_ball(f, 300 + 100 * f, 300, "interpolated") for f in range(1, 8)]
    ball += [_ball(8, 1900, 300)]
    assert _types(pf.find_flags(ball, _players(9), 50)) == ["jump"]


def test_out_and_back_is_one_spike_not_two_jumps():
    ball = [_ball(f, 300, 300) for f in range(20)]
    ball[10] = _ball(10, 800, 300)
    ball[11] = _ball(11, 805, 300)
    (flag,) = pf.find_flags(ball, _players(20), 25)
    assert flag.type == "spike"
    assert (flag.start, flag.end) == (9, 12)
    assert flag.frames[0] == 9 and flag.frames[1] in (10, 11)


def test_one_two_pass_is_not_a_spike():
    out = [_ball(f, 300 + 60 * f, 300) for f in range(12)]
    back = [_ball(12 + f, 960 - 60 * f, 300) for f in range(12)]
    assert pf.find_flags(out + back, _players(24), 25) == []


def _walking(n, step=4):
    return {
        f: {
            0: _player(400 + step * f, 600),
            **{i: _player(x, y) for i, (x, y) in enumerate(STANDING, 1)},
        }
        for f in range(n)
    }


def test_ball_riding_a_shoe_for_two_seconds_is_flagged():
    ball = [_ball(f, 412 + 4 * f, 594) for f in range(60)]
    (flag,) = pf.find_flags(ball, _walking(60), 25)
    assert (flag.type, flag.start, flag.end) == ("foot", 0, 59)
    assert flag.score == pytest.approx(2.4)


def test_short_touch_is_not_a_foot_flag():
    ball = [_ball(f, 412 + 4 * f, 594) for f in range(40)]  # 1.6 s
    assert pf.find_flags(ball, _walking(40), 25) == []


def test_dribble_with_the_ball_beside_the_foot_is_not_flagged():
    # the ball keeps rolling ahead of the player's box and coming back
    ball = [
        _ball(f, 400 + 4 * f + (26 if (f // 5) % 2 else 10), 594) for f in range(60)
    ]
    assert pf.find_flags(ball, _walking(60), 25) == []


def test_load_reads_the_pipeline_files(tmp_path):
    box = {"x": 0.1, "y": 0.2, "w": 0.01, "h": 0.02}
    (tmp_path / "ball_track.jsonl").write_text(
        json.dumps({"frame_index": 0, "source": "none", "bbox": None})
        + "\n"
        + json.dumps({"frame_index": 1, "source": "detected", "bbox": box})
        + "\n"
    )
    (tmp_path / "tracklets.jsonl").write_text(
        json.dumps({"frame_index": 1, "track_id": 7, "bbox": box}) + "\n"
    )
    assert [b.frame for b in pf.load_ball(tmp_path / "ball_track.jsonl")] == [1]
    assert pf.load_players(tmp_path / "tracklets.jsonl") == {
        1: {7: (0.1, 0.2, 0.01, 0.02)}
    }


def test_cards_cover_every_stratum_keep_pairs_and_hide_why(tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "split_of_name", lambda _: splits.EVAL_HELDOUT)
    row = {"source": "detected", "bbox": {"x": 0.1, "y": 0.2, "w": 0.01, "h": 0.02}}
    (tmp_path / "ball_track.jsonl").write_text(
        "".join(json.dumps({"frame_index": f, **row}) + "\n" for f in range(1000))
    )
    clips = {
        f"m{m}_seg{s:03d}": {
            "match": f"m{m}",
            "dir": str(tmp_path),
            "fps": 25,
            "minutes": 1,
        }
        for m in range(2)
        for s in range(40)
    }
    flags = []
    for clip, c in clips.items():
        flags.append(
            {
                "clip": clip,
                "match": c["match"],
                "type": "jump",
                "start": 10,
                "end": 11,
                "frames": [10, 11],
                "score": 30,
            }
        )
    # a rare stratum: it must be used up, not drowned by the common ones
    flags += [
        {
            "clip": f"m0_seg{s:03d}",
            "match": "m0",
            "type": "foot",
            "start": 500,
            "end": 560,
            "frames": [530],
            "score": 2,
        }
        for s in range(3)
    ]
    items = script.cards({"clips": clips, "flags": flags}, n=60)

    by = lambda t: [i for i in items if i["flag_type"] == t]  # noqa: E731
    assert 59 <= len(items) <= 61 and len(by("control")) == 9
    assert len(by("foot")) == 3
    assert {i["match"] for i in by("jump")} == {"m0", "m1"}
    pairs = {
        i["flag_id"]: sorted(
            j["frame_index"] for j in by("jump") if j["flag_id"] == i["flag_id"]
        )
        for i in by("jump")
    }
    assert all(v == [10, 11] for v in pairs.values())
    assert all(
        not (0 <= i["frame_index"] <= 61 or 450 <= i["frame_index"] <= 610)
        for i in by("control")
    )
    assert len({(i["clip"], i["frame_index"]) for i in items}) == len(items)
    assert not set(items[0]) & {
        "label",
        "note",
        "provenance",
        "role",
        "confidence",
        "sampling",
        "sources",
    }


def test_cards_refuse_clips_that_are_not_held_out(monkeypatch):
    monkeypatch.setattr(splits, "split_of_name", lambda _: splits.TRAIN)
    with pytest.raises(ValueError, match="held-out"):
        script.cards({"clips": {"a_seg000": {}}, "flags": []})


def _train_run(tmp_path, clips, match="m"):
    """A found-dict of clips that each have flagged moments at the same spot and low-confidence boxes."""
    found = {"clips": {}, "flags": []}
    for name in clips:
        d = tmp_path / name
        d.mkdir()
        rows = [
            {
                "frame_index": f,
                "source": "detected",
                "confidence": 0.3,
                # moves along, so different frames are different spots
                "bbox": {"x": 0.001 * f, "y": 0.2, "w": 0.006, "h": 0.011},
            }
            for f in range(600)
        ]
        (d / "ball_track.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "tracklets.jsonl").write_text("")
        found["clips"][name] = {"match": match, "dir": str(d), "fps": 25.0}
        found["flags"] += [
            {"clip": name, "match": match, "type": "jump", "start": f, "end": f + 1,
             "frames": [f, f + 1], "score": 30.0}
            for f in (100, 105, 300)
        ]  # fmt: skip
    return found


def test_train_cards_only_take_train_clips_without_near_duplicates(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        splits,
        "split_of_name",
        lambda c: splits.EVAL_IN_MATCH if c == "m_seg001" else splits.TRAIN,
    )
    found = _train_run(tmp_path, ["m_seg000", "m_seg001"])
    items = script.train_cards(found, n=40)
    assert {i["clip"] for i in items} == {"m_seg000"}
    assert len(items) == 5  # the per-clip cap
    jumps = sorted(i["frame_index"] for i in items if i["flag_type"] == "jump")
    # both sides of a moment; 105 is within a second of 100, so only one of them
    assert jumps in ([100, 101, 300, 301], [105, 106, 300, 301])
    assert all("confidence" not in i and i["det_conf"] == 0.3 for i in items)


def test_train_cards_drop_a_static_false_positive(tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "split_of_name", lambda c: splits.TRAIN)
    found = _train_run(tmp_path, ["m_seg000"])
    track = tmp_path / "m_seg000" / "ball_track.jsonl"
    rows = [json.loads(line) for line in track.read_text().splitlines()]
    for r in rows:
        r["bbox"]["x"] = 0.5
    track.write_text("".join(json.dumps(r) + "\n" for r in rows))
    found["flags"] = []
    assert len(script.train_cards(found, n=40)) == 1


def test_train_cards_refuse_held_out_matches(tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "split_of_name", lambda c: splits.EVAL_HELDOUT)
    with pytest.raises(ValueError, match="held out"):
        script.train_cards(_train_run(tmp_path, ["m_seg000"]))


@pytest.mark.parametrize("fps", [25, 60])
def test_speed_is_judged_per_second_of_the_clips_own_frame_rate(fps):
    gap = round(0.1 * fps)  # 300 px = 3 heights in 0.1 s: a jump
    ball = [_ball(0, 300, 300), _ball(gap, 600, 300)]
    assert _types(pf.find_flags(ball, _players(gap + 1), fps)) == ["jump"]


@pytest.mark.parametrize("fps", [25, 60])
def test_slow_ball_reappearing_far_away_is_not_a_jump(fps):
    gap = round(0.2 * fps)  # 300 px = 3 heights in 0.2 s: 15 heights/s, a hard shot
    ball = [_ball(0, 300, 300), _ball(gap, 600, 300)]
    assert pf.find_flags(ball, _players(gap + 1), fps) == []


def test_foot_run_bridges_short_drop_outs():
    ball = [_ball(f, 412 + 4 * f, 594) for f in range(75) if f % 20 < 15]
    (flag,) = pf.find_flags(ball, _walking(75), 25)
    assert (flag.type, flag.start, flag.end) == ("foot", 0, 74)


def test_two_players_together_give_one_foot_flag():
    players = _walking(60)
    for boxes in players.values():
        x, y, w, h = boxes[0]
        boxes[99] = (x + 4 / pf.FRAME_W, y, w, h)
    ball = [_ball(f, 412 + 4 * f, 594) for f in range(60)]
    assert _types(pf.find_flags(ball, players, 25)) == ["foot"]


def test_cards_take_one_moment_per_clip_and_type():
    flags = [
        {"clip": "a", "match": "m", "type": "jump", "frames": [f, f + 1]}
        for f in (10, 50, 90)
    ]
    assert len(script.pick_flagged(flags, 20, random.Random(0))) == 2


@pytest.mark.parametrize("layout", ["c004", "out/m_seg004"])
def test_find_reads_both_run_layouts(tmp_path, layout):
    d = tmp_path / "job" / layout
    d.mkdir(parents=True)
    (d / "ball_track.jsonl").write_text("")
    (d / "tracklets.jsonl").write_text("")
    (d / "summary.json").write_text('{"video_fps": 50, "frames_processed": 100}')
    if layout.startswith("out"):
        (d.parent / "m_seg008.tmp").mkdir()
        (d.parent / "m_seg008.tmp" / "ball_track.jsonl").write_text("")
    assert list(script.find(tmp_path, {"job": "m"})["clips"]) == ["m_seg004"]


def test_score_judges_moments_and_weights_by_the_real_strata():
    box = {"x": 0.1, "y": 0.1, "w": 0.01, "h": 0.01}
    far = {**box, "x": 0.5}
    nudged = {**box, "x": 0.102}
    cards = [  # flag id, type, verdict, corrected box
        (0, "jump", "ball", None), (0, "jump", "not_ball", None),  # right
        (1, "jump", "box_off", None), (1, "jump", "corrected", nudged),  # wrong
        (2, "jump", "unsure", None), (2, "jump", "ball", None),  # undecided
        (3, "foot", "corrected", far),  # right
        (None, "control", "ball", None), (None, "control", "not_ball", None),
        (None, "control", None, None),
    ]  # fmt: skip
    items, labels = [], []
    for n, (flag_id, kind, verdict, fixed) in enumerate(cards):
        it = {
            "clip": "a",
            "frame_index": n,
            "box_index": n,
            "match": "m",
            "flag_type": kind,
        }
        items.append({"item": {**it, "flag_id": flag_id}})
        if verdict:
            labels.append(
                {**it, "verdict": verdict, "bbox": box, "corrected_bbox": fixed}
            )
    found = {
        "flags": [{"match": "m", "type": "jump"}] * 9 + [{"match": "m", "type": "foot"}]
    }
    got = script.score(found, {"items": items, "labels": labels})
    assert got["types"]["jump"] == {
        "right": 1, "decided": 2, "undecided": 1, "pooled": 0.5, "weighted": 0.5,
    }  # fmt: skip
    assert got["all"]["pooled"] == pytest.approx(2 / 3)
    assert got["all"]["weighted"] == pytest.approx(0.55)
    assert got["controls"] == {"cards": 3, "judged": 2, "not_ball": 1}


# ---------------------------------------------------------------------------
# Foot flags need the video: a dribbled ball and a boot sit at the same place, only what the box shows differs
# ---------------------------------------------------------------------------

GRASS, WHITE, ORANGE = (40, 140, 60), (235, 235, 235), (0, 110, 250)
YELLOW, BLACK, GREY = (0, 230, 255), (20, 20, 20), (130, 130, 130)


def _match_run(tmp_path, ball_colour, at_foot, sock=False, segments=4, match="m"):
    """A match on disk, run and video: the first segments show the ball in the open, the last a track that stays at the
    walking player's foot for 3 s. There the box shows ``at_foot``, carrying on upwards as a ``sock`` does."""
    frames, half = 60, 2  # the video at half the size: boxes are normalised
    run, root = tmp_path / "runs" / match, tmp_path / "data"
    videos = root / match / "split_video_broadcast_frames"
    videos.mkdir(parents=True, exist_ok=True)
    for seg in range(segments):
        foot = seg == segments - 1
        ball = [
            _ball(f, 412 + 4 * f, 594) if foot else _ball(f, 300 + 8 * f, 250)
            for f in range(frames)
        ]
        d = run / f"c{seg:03d}"
        d.mkdir(parents=True)
        (d / "ball_track.jsonl").write_text(
            "".join(
                json.dumps(
                    {"frame_index": b.frame, "source": b.source, "confidence": 0.9,
                     "bbox": dict(zip("xywh", b.box, strict=True))}
                ) + "\n"
                for b in ball
            )
        )  # fmt: skip
        (d / "tracklets.jsonl").write_text(
            "".join(
                json.dumps({"frame_index": f, "track_id": i, "bbox": dict(zip("xywh", box, strict=True))}) + "\n"
                for f, boxes in _walking(frames).items()
                for i, box in boxes.items()
            )
        )  # fmt: skip
        (d / "summary.json").write_text(
            json.dumps({"video_fps": 25, "frames_processed": frames})
        )
        writer = cv2.VideoWriter(
            str(videos / f"{match}_seg{seg:03d}.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            25,
            (int(pf.FRAME_W) // half, int(pf.FRAME_H) // half),
        )
        shade = random.Random(seg)  # a real ball never reads as exactly one colour
        for b in ball:
            image = np.full(
                (int(pf.FRAME_H) // half, int(pf.FRAME_W) // half, 3), GRASS, np.uint8
            )
            x, y = (int(v) // half for v in b.point)
            colour = at_foot if foot else ball_colour
            colour = [min(max(c + shade.randint(-12, 12), 0), 255) for c in colour]
            top = y - 20 if foot and sock else y - 3
            cv2.rectangle(image, (x - 3, top), (x + 2, y + 2), colour, -1)
            writer.write(image)
        writer.release()
    return tmp_path / "runs", root


def _foot_flags(found):
    return [
        (f["clip"], f["start"], f["end"]) for f in found["flags"] if f["type"] == "foot"
    ]


@pytest.mark.parametrize("ball_colour", [WHITE, ORANGE])
def test_a_real_dribble_at_the_foot_is_not_flagged(tmp_path, ball_colour):
    # the track is inside the player's box at his foot the whole time: position alone would flag it
    runs, root = _match_run(tmp_path, ball_colour, at_foot=ball_colour)
    assert _foot_flags(script.find(runs, {"m": "m"})) == [("m_seg003", 0, 59)]
    assert _foot_flags(script.find(runs, {"m": "m"}, data_root=root)) == []


@pytest.mark.parametrize(
    ("ball_colour", "at_foot", "sock"),
    [
        (WHITE, YELLOW, False),
        (ORANGE, YELLOW, False),
        (WHITE, BLACK, False),
        (WHITE, GREY, False),
        (WHITE, WHITE, True),  # a white sock: only its shape gives it away
        (WHITE, GREY, True),
    ],
    ids=["yellow", "yellow-orange-ball", "black", "grey", "white-sock", "grey-sock"],
)
def test_a_track_stuck_on_a_shoe_or_sock_is_flagged(
    tmp_path, ball_colour, at_foot, sock
):
    runs, root = _match_run(tmp_path, ball_colour, at_foot, sock=sock)
    assert _foot_flags(script.find(runs, {"m": "m"}, data_root=root)) == [
        ("m_seg003", 0, 59)
    ]


def test_a_match_with_only_two_clips_still_learns_the_ball(tmp_path):
    runs, root = _match_run(tmp_path, WHITE, at_foot=WHITE, segments=2)
    assert _foot_flags(script.find(runs, {"m": "m"}, data_root=root)) == []


def test_a_match_without_views_or_video_falls_back_and_spares_the_others(tmp_path):
    runs, root = _match_run(tmp_path, WHITE, at_foot=WHITE)
    # one clip only, all of it at the foot: nothing to learn the ball from
    _match_run(tmp_path, WHITE, at_foot=WHITE, segments=1, match="few")
    _match_run(tmp_path, WHITE, at_foot=WHITE, match="gone")
    for video in (root / "gone").rglob("*.mp4"):
        video.unlink()
    with pytest.warns(UserWarning, match="position only"):
        found = script.find(runs, {m: m for m in ("m", "few", "gone")}, data_root=root)
    assert _foot_flags(found) == [("few_seg000", 0, 59), ("gone_seg003", 0, 59)]


def test_a_video_is_not_needed_by_clips_without_a_run_at_a_foot(tmp_path):
    runs, root = _match_run(tmp_path, WHITE, at_foot=YELLOW)
    (root / "m" / "split_video_broadcast_frames" / "m_seg000.mp4").unlink()
    assert _foot_flags(script.find(runs, {"m": "m"}, data_root=root)) == [
        ("m_seg003", 0, 59)
    ]


def test_static_false_positives_and_one_bad_clip_do_not_widen_the_ball():
    ball = [_ball(f, 300, 300) for f in range(100)]  # never moves: a spot on the grass
    ball = [pf.BallAt(b.frame, b.box, b.source, 0.9) for b in ball]
    assert bl.reference_balls(ball, _players(100), 25) == []
    white = [bl.View(0, 0, 80, 1)] * 19 + [bl.View(4, 3, 60, 1)]
    flare = [bl.View(-20, 60, 80, 1)] * 20  # many of one wrong thing, all in one clip
    look = bl.MatchBall.fit([white, white, white, flare])
    assert look.spread == pytest.approx(5, abs=0.1)
    assert look.darkest == 60


def test_the_balls_look_needs_enough_clear_views():
    with pytest.raises(ValueError, match="clear views"):
        bl.MatchBall.fit([[bl.View(0, 0, 50, 1)] * 5])


def test_training_cards_need_position_only_flags(tmp_path):
    with pytest.raises(ValueError, match="position-only"):
        script.train_cards({"foot_rule": "look", "clips": {}, "flags": []})


def test_fresh_cards_leave_out_moments_already_carded(tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "split_of_name", lambda _: splits.EVAL_HELDOUT)
    found = _train_run(tmp_path, ["m_seg000", "m_seg001"])
    for f in found["flags"][::2]:
        f["type"] = "foot"
        f["frames"] = [f["start"]]
    carded = [{"clip": "m_seg000", "frame_index": f} for f in (100, 300)]
    items = script.cards(found, n=10, control_share=0, types=("foot",), carded=carded)
    assert [(i["clip"], i["flag_type"]) for i in items] == [("m_seg001", "foot")]


def test_find_rejects_a_missing_data_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        script.find(tmp_path, {}, data_root=tmp_path / "nope")
