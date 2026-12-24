"""The video stage: coloured boxes on a green pitch -> player / referee / goalkeeper rows."""

import cv2
import numpy as np

from footy_track.identity import kit_roles as K

W, H, N = 640, 360, 12
BGR = {
    "red": ((40, 40, 200), (240, 240, 240), (40, 40, 200)),  # shirt, shorts, socks
    "blue": ((200, 150, 60), (240, 240, 240), (200, 150, 60)),
    "black": ((25, 25, 25), (25, 25, 25), (25, 25, 25)),
    "yellow": ((40, 230, 230), (40, 230, 230), (40, 230, 230)),
}


def _scene(tmp_path):
    kinds = ["red"] * 45 + ["blue"] * 45 + ["black"] * 7 + ["yellow"] * 3
    boxes = []
    for i, kind in enumerate(kinds):
        col, row = i % 20, i // 20  # a grid: boxes must not cover each other
        x = 0.01 if kind == "yellow" else 0.08 + 0.84 * col / 20  # the keeper stands at the edge
        boxes.append({"x": x, "y": 0.03 + 0.19 * row, "w": 0.03, "h": 0.17})
    frame = np.full((H, W, 3), (40, 140, 40), np.uint8)  # grass
    for kind, b in zip(kinds, boxes, strict=True):
        x0, y0, w, h = int(b["x"] * W), int(b["y"] * H), int(b["w"] * W), int(b["h"] * H)
        for (a, c), colour in zip(((0.18, 0.48), (0.5, 0.66), (0.8, 0.95)), BGR[kind], strict=True):
            frame[y0 + int(a * h) : y0 + int(c * h), x0 : x0 + w] = colour
    path = tmp_path / "scene.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for _ in range(N):
        out.write(frame)
    out.release()
    rows = [
        {"frame_index": f, "track_id": i, "tags": ["person", "lap"], "bbox": b, "confidence": 0.9, "is_interpolated": False}
        for f in range(N)
        for i, b in enumerate(boxes)
    ]
    return path, rows, kinds


def test_stage_reads_kits_from_video(tmp_path):
    video, rows, kinds = _scene(tmp_path)
    rows, summary = K.assign_kit_roles(video, rows)
    assert summary["status"] == "ok"
    role = {r["track_id"]: r["tags"][0] for r in rows}
    want = {"red": "player", "blue": "player", "black": "referee", "yellow": "goalkeeper"}
    right = sum(role[i] == want[k] for i, k in enumerate(kinds))
    assert right >= 97  # lossy video: allow a few misses of 100
    teams = {kind: {r["kit_team"] for r in rows if kinds[r["track_id"]] == kind} for kind in ("red", "blue")}
    assert len(teams["red"]) == 1 and len(teams["blue"]) == 1 and teams["red"] != teams["blue"]
