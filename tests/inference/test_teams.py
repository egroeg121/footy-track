"""Team assignment from kit colour, the pitch lines on the video, and the camera outline of the pitch view."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from footy_track.inference import overlay_lines, teams, web

GRASS, RED, BLUE, YELLOW = (40, 140, 60), (40, 40, 200), (200, 80, 30), (0, 220, 240)
W, H = 640, 360


def _box(i: int) -> dict:
    return {"x": 0.02 + i * 0.1, "y": 0.3, "w": 0.05, "h": 0.3}


def _clip(tmp_path: Path, kits: list, frames: int = 40) -> tuple[Path, list[dict]]:
    img = np.full((H, W, 3), GRASS, np.uint8)
    for i, kit in enumerate(kits):
        b = _box(i)
        x0, x1 = int(b["x"] * W), int((b["x"] + b["w"]) * W)
        cv2.rectangle(img, (x0 + 6, 130), (x1 - 6, 170), kit, -1)
    video = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for _ in range(frames):
        out.write(img)
    out.release()
    tracklets = [
        {
            "frame_index": f,
            "track_id": i,
            "tags": ["player", "lap"],
            "bbox": _box(i),
            "is_interpolated": False,
        }
        for f in range(frames)
        for i in range(len(kits))
    ]
    return video, tracklets


def test_two_kits_split_and_the_odd_one_out_stays_unknown(tmp_path):
    video, tracklets = _clip(tmp_path, [RED] * 4 + [BLUE] * 4 + [YELLOW])
    result = teams.assign(teams.track_colours(video, tracklets))
    a = {result["tracks"][str(i)] for i in range(4)}
    b = {result["tracks"][str(i)] for i in range(4, 8)}
    assert len(a) == len(b) == 1 and a != b
    assert "8" not in result["tracks"]  # the goalkeeper
    red = result["teams"][a.pop()]["colour"]
    assert int(red[1:3], 16) > 150 and int(red[5:], 16) < 100


def test_a_later_clip_keeps_the_letters_and_one_kit_is_not_split(tmp_path):
    video, tracklets = _clip(tmp_path, [RED] * 4 + [BLUE] * 4)
    first = teams.assign(teams.track_colours(video, tracklets))
    later = tmp_path / "later"
    later.mkdir()
    video2, tracklets2 = _clip(later, [BLUE, BLUE, RED])
    second = teams.assign(teams.track_colours(video2, tracklets2), first)
    assert second["tracks"]["0"] == first["tracks"]["4"]
    assert second["tracks"]["2"] == first["tracks"]["0"]
    one = tmp_path / "one"
    one.mkdir()
    assert teams.assign(teams.track_colours(*_clip(one, [RED] * 8))) is None


def test_short_tracklets_are_left_alone(tmp_path):
    video, tracklets = _clip(tmp_path, [RED] * 4, frames=teams.MIN_FRAMES - 1)
    assert teams.track_colours(video, tracklets) == {}


def test_label_positions_tags_players_only():
    rows = [{"objects": [{"id": 1, "kind": "player"}, {"id": 2, "kind": "referee"}]}]
    teams.label_positions(rows, {"tracks": {"1": "A", "2": "B"}})
    assert rows[0]["objects"] == [
        {"id": 1, "kind": "player", "team": "A"},
        {"id": 2, "kind": "referee"},
    ]


def test_pitch_lines_go_behind_people_and_off_the_stands():
    # a top-down camera: the image is x -20..20 m, y -15..15 m, so the halfway line is the middle column
    cam = np.array([[40.0, 0, -20], [0, -30.0, 15], [0, 0, 1]])
    frame = np.full((H, W, 3), GRASS, np.uint8)
    frame[:60] = (90, 90, 90)  # stands
    cv2.rectangle(frame, (310, 150), (330, 200), BLUE, -1)  # a detected player
    cv2.rectangle(frame, (310, 250), (330, 300), RED, -1)  # an undetected one
    before = frame.copy()
    box = {"x": 300 / W, "y": 140 / H, "w": 40 / W, "h": 70 / H}
    overlay_lines.draw_pitch_lines(frame, cam, None, [box])
    changed = np.any(frame != before, axis=2)
    column = changed[:, 317:323].any(axis=1)
    assert column[100] and column[145]  # open grass, and bare grass inside the box
    assert not changed[:60].any()
    assert not changed[150:200, 310:330].any()
    assert not changed[255:295, 310:330].any()


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_camera_outline_is_clipped_to_the_pitch_and_the_horizon():
    js = (Path(web.__file__).parent / "pitch.js").read_text()
    functions = js[js.index("// Sutherland-Hodgman") : js.index("class PitchView")]
    script = (
        "const PITCH_L=105,PITCH_W=68,ASPECT=16/9,VIEW_MARGIN=3.8;"
        + functions
        # inside the pitch; then with the horizon half way down the image
        + "console.log(JSON.stringify([viewOutline([40,0,-20,0,-30,15,0,0,1],0),"
        + "viewOutline([40,0,-20,0,0,10,0,1,-0.5],0), viewOutline([1,0,0,0,1,0,0,0,-1],0)]))"
    )
    out = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, check=True
    )
    inside, horizon, behind = json.loads(out.stdout)
    xs, ys = zip(*inside, strict=True)
    assert (min(xs), max(xs), min(ys), max(ys)) == pytest.approx((-20, 20, -15, 15))
    assert horizon and all(
        abs(x) <= 56.3 + 1e-6 and abs(y) <= 37.8 + 1e-6 for x, y in horizon
    )
    assert behind is None
