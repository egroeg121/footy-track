"""Crop tiles and contact sheets of tracklet detections (read-only on videos and tracklet files)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

DATA = Path("/mnt/storage/footy_data")
VIDEOS = DATA / "arsenal_mancity" / "split_video_broadcast_frames"
_rows: dict[str, list[dict]] = {}


def rows_of(clip: str, tid: int) -> list[dict]:
    if clip not in _rows:
        _rows[clip] = [
            json.loads(x)
            for x in (DATA / "tracklets" / f"{clip}.jsonl").read_text().splitlines()
        ]
    out = [r for r in _rows[clip] if r["track_id"] == tid]
    out.sort(key=lambda r: r["frame_index"])
    return out


def tile(
    clip: str,
    tid: int,
    frac: float,
    text: str,
    text2: str = "",
    colour=(0, 255, 255),
    size=(120, 200),
):
    """Crop of the detection ``frac`` of the way through the tracklet, with captions."""
    rows = rows_of(clip, tid)
    r = rows[min(int(frac * len(rows)), len(rows) - 1)]
    cap = cv2.VideoCapture(str(VIDEOS / f"{clip}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame_index"])
    ok, img = cap.read()
    cap.release()
    if not ok:
        return np.zeros((size[1], size[0], 3), np.uint8)
    H, W = img.shape[:2]
    b = r["bbox"]
    x0, y0, x1, y1 = (
        int(b["x"] * W),
        int(b["y"] * H),
        int((b["x"] + b["w"]) * W),
        int((b["y"] + b["h"]) * H),
    )
    w, h = x1 - x0, y1 - y0
    c = img[max(y0 - h // 6, 0) : y1 + h // 6, max(x0 - w // 2, 0) : x1 + w // 2]
    c = cv2.resize(c, size) if c.size else np.zeros((size[1], size[0], 3), np.uint8)
    cv2.putText(c, text, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)
    cv2.putText(
        c, text2, (2, size[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1
    )
    return c


def sheet(tiles, cols=8):
    if not tiles:
        return np.zeros((10, 10, 3), np.uint8)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack(
        [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    )
