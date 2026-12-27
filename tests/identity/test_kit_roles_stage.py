"""The video stage: coloured boxes on a green pitch -> player / referee / goalkeeper rows."""

import cv2
import numpy as np
import pytest

from footy_track.identity import kit_classes as C
from footy_track.identity import kit_roles as K
from footy_track.identity import match_kits as MK
from footy_track.inference import teams as T

W, H, N = 640, 360, 12
BGR = {
    "red": ((40, 40, 200), (240, 240, 240), (40, 40, 200)),  # shirt, shorts, socks
    "blue": ((200, 150, 60), (240, 240, 240), (200, 150, 60)),
    "black": ((25, 25, 25), (25, 25, 25), (25, 25, 25)),
    "yellow": ((40, 230, 230), (40, 230, 230), (40, 230, 230)),
}


KINDS = ["red"] * 45 + ["blue"] * 45 + ["black"] * 7 + ["yellow"] * 3


def _scene(tmp_path, n=N, kinds=KINDS, name="scene"):
    boxes = []
    for i, kind in enumerate(kinds):
        col, row = i % 20, i // 20  # a grid: boxes must not cover each other
        x = (
            0.01 if kind == "yellow" else 0.08 + 0.84 * col / 20
        )  # the keeper stands at the edge
        boxes.append({"x": x, "y": 0.03 + 0.19 * row, "w": 0.03, "h": 0.17})
    frame = np.full((H, W, 3), (40, 140, 40), np.uint8)  # grass
    for kind, b in zip(kinds, boxes, strict=True):
        x0, y0, w, h = (
            int(b["x"] * W),
            int(b["y"] * H),
            int(b["w"] * W),
            int(b["h"] * H),
        )
        for (a, c), colour in zip(
            ((0.18, 0.48), (0.5, 0.66), (0.8, 0.95)), BGR[kind], strict=True
        ):
            frame[y0 + int(a * h) : y0 + int(c * h), x0 : x0 + w] = colour
    path = tmp_path / f"{name}.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for _ in range(n):
        out.write(frame)
    out.release()
    rows = [
        {
            "frame_index": f,
            "track_id": i,
            "tags": ["person", "lap"],
            "bbox": b,
            "confidence": 0.9,
            "is_interpolated": False,
        }
        for f in range(n)
        for i, b in enumerate(boxes)
    ]
    return path, rows, kinds


def _model(video, rows):
    """A one-fit kit model of this scene."""
    _, feat, off = zip(*K.sample_track_features(video, rows).values(), strict=True)
    return MK.MatchKitModel((C.fit_auto(np.concatenate(feat), np.concatenate(off)),))


def test_stage_reads_kits_from_video(tmp_path):
    video, rows, kinds = _scene(tmp_path)
    rows, summary = K.assign_kit_roles(video, rows, model=_model(video, rows))
    assert summary["status"] == "ok"
    role = {r["track_id"]: r["tags"][0] for r in rows}
    want = {
        "red": "player",
        "blue": "player",
        "black": "referee",
        "yellow": "goalkeeper",
    }
    right = sum(role[i] == want[k] for i, k in enumerate(kinds))
    assert right >= 97  # lossy video: allow a few misses of 100

    # teams are named by inference/teams.py, from the player rows: the officials and keepers never reach it
    result = T.assign(T.track_colours(video, rows))
    team = {
        kind: {result["tracks"].get(str(i)) for i, k in enumerate(kinds) if k == kind}
        for kind in set(kinds)
    }
    assert (
        len(team["red"]) == 1
        and len(team["blue"]) == 1
        and team["red"] | team["blue"] == {"A", "B"}
    )
    assert team["black"] == {None} and team["yellow"] == {None}


@pytest.mark.parametrize("stride", [1, 13, 25])
def test_strided_frames_are_not_gaps_and_nobody_defaults_to_referee(tmp_path, stride):
    video, rows, kinds = _scene(tmp_path, n=12 * stride)
    rows = [r for r in rows if r["frame_index"] % stride == 0]
    rows, summary = K.assign_kit_roles(
        video, rows, model=_model(video, rows), frame_step=stride
    )
    assert summary["status"] == "ok"
    wrong = sum(
        r["tags"][0] == "referee"
        for r in rows
        if kinds[r["track_id"]] in ("red", "blue")
    )
    assert wrong <= 0.03 * len(rows)


def test_a_fragment_after_a_gap_is_read_or_inherits(tmp_path):
    video, rows, kinds = _scene(tmp_path, n=60)
    # every tracklet: frames 0-19, then a two-frame fragment long after
    rows = [r for r in rows if r["frame_index"] < 20 or r["frame_index"] in (50, 51)]
    rows, _ = K.assign_kit_roles(video, rows, model=_model(video, rows))
    late = [
        r
        for r in rows
        if r["frame_index"] >= 50 and kinds[r["track_id"]] in ("red", "blue")
    ]
    assert late and sum(r["tags"][0] == "player" for r in late) >= 0.97 * len(late)


def test_every_gap_free_run_is_sampled():
    frames = [0, 1, 2, 3, 4, 5, 6, 40, 41, 90]
    assert K.sample_positions(frames, stride=5, min_gap=12) == [0, 5, 6, 7, 8, 9]
    assert K.sample_positions(list(range(0, 100, 25)), stride=5, min_gap=12) == [
        0,
        1,
        2,
        3,
    ]


def test_a_box_cut_off_by_the_frame_edge_is_not_read(tmp_path):
    video, rows, _ = _scene(tmp_path, n=20)
    for r in rows:
        if r["track_id"] == 0 and r["frame_index"] < 10:
            r["bbox"] = {**r["bbox"], "y": 0.9, "h": 0.1}  # only the head is in view
        if r["track_id"] == 1:
            r["bbox"] = {**r["bbox"], "y": 0.0}
    samples = K.sample_track_features(video, rows)
    assert samples[0][0].min() >= 10 and 1 not in samples
