"""Kit colour of every Nth detection of long tracklets. CPU only, one process; inputs read-only.

    python extract_colour.py --out <dir>

One npz per clip (resumable): track_id, frame, lab (median Lab of the non-grass torso, OpenCV
8-bit scale), grass (share of grass above the head, around the feet), cx, cy (box centre, 0-1).
Class labels are not used: person-only.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import cv2
import numpy as np

DATA = Path("/mnt/storage/footy_data")
VIDEOS = DATA / "arsenal_mancity" / "split_video_broadcast_frames"
STRIDE, MIN_DETS = 5, 25


def is_grass(hsv):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 30) & (h <= 90) & (s >= 50) & (v >= 30)


def torso_lab(frame, x0, y0, x1, y1, band=(0.18, 0.48), mask_grass=True):
    """Median Lab of the non-grass part of a horizontal band of the box (torso, shorts or socks)."""
    w, h = x1 - x0, y1 - y0
    torso = frame[
        y0 + int(band[0] * h) : y0 + max(int(band[1] * h), int(band[0] * h) + 1),
        x0 + int(0.25 * w) : x0 + max(int(0.75 * w), int(0.25 * w) + 1),
    ]
    lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    if (
        not mask_grass
    ):  # a green kit has the hue of grass: the plain median of the band is safer
        return np.median(lab, axis=0)
    keep = ~is_grass(cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)).reshape(-1)
    return np.median(lab[keep] if keep.sum() >= 5 else lab, axis=0)


def grass_share(frame, x0, y0, x1, y1):
    H, W = frame.shape[:2]
    w, h = x1 - x0, y1 - y0

    def g(a, b, c, d):
        reg = frame[max(b, 0) : min(d, H), max(a, 0) : min(c, W)]
        return (
            float(is_grass(cv2.cvtColor(reg, cv2.COLOR_BGR2HSV)).mean())
            if reg.size
            else -1.0
        )

    return g(x0 - w, y0 - h // 2, x1 + w, y0), g(
        x0 - 2 * w, y1 - h // 4, x1 + 2 * w, y1 + h // 4
    )


def clip_job(path: Path, out_dir: Path) -> None:
    out = out_dir / (path.stem + ".npz")
    if out.exists():
        return
    tracks = collections.defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        tracks[r["track_id"]].append(r)
    wanted = collections.defaultdict(list)
    for tid, rows in tracks.items():
        if len(rows) < MIN_DETS:
            continue
        rows.sort(key=lambda r: r["frame_index"])
        for i, r in enumerate(rows):
            if i % STRIDE == 0 or i == len(rows) - 1:
                wanted[r["frame_index"]].append((tid, r["bbox"]))
    cap = cv2.VideoCapture(str(VIDEOS / (path.stem + ".mp4")))
    meta, idx, last = [], 0, max(wanted, default=-1)
    while idx <= last and cap.grab():
        if idx in wanted:
            frame = cap.retrieve()[1]
            H, W = frame.shape[:2]
            for tid, b in wanted[idx]:
                x0, y0 = max(int(b["x"] * W), 0), max(int(b["y"] * H), 0)
                x1 = max(min(int(round((b["x"] + b["w"]) * W)), W), x0 + 2)
                y1 = max(min(int(round((b["y"] + b["h"]) * H)), H), y0 + 4)
                meta.append(
                    (tid, idx, *torso_lab(frame, x0, y0, x1, y1), *grass_share(frame, x0, y0, x1, y1),
                     (b["x"] + b["w"] / 2), (b["y"] + b["h"] / 2),
                     *torso_lab(frame, x0, y0, x1, y1, (0.50, 0.66)), *torso_lab(frame, x0, y0, x1, y1, (0.80, 0.95)),
                     b["w"] * W, b["h"] * H,
                     *torso_lab(frame, x0, y0, x1, y1, mask_grass=False),
                     *torso_lab(frame, x0, y0, x1, y1, (0.50, 0.66), False), *torso_lab(frame, x0, y0, x1, y1, (0.80, 0.95), False))
                )  # fmt: skip
        idx += 1
    cap.release()
    m = np.asarray(meta, np.float32)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, track_id=m[:, 0].astype(np.int32), frame=m[:, 1].astype(np.int32),
             lab=m[:, 2:5], grass=m[:, 5:7], cxy=m[:, 7:9], shorts=m[:, 9:12], socks=m[:, 12:15], size=m[:, 15:17], raw_torso=m[:, 17:20], raw_shorts=m[:, 20:23], raw_socks=m[:, 23:26])  # fmt: skip
    tmp.replace(out)
    print(path.stem, len(m), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--shard", default="0/1", help="i/n: this worker takes every n-th clip"
    )
    a = ap.parse_args()
    shard, n_shards = map(int, a.shard.split("/"))
    cv2.setNumThreads(2)
    a.out.mkdir(parents=True, exist_ok=True)
    # half of the clips (seg number mod 4 in 0, 1: even and odd alike) first, so a partial run is usable
    clips = sorted((DATA / "tracklets").glob("*.jsonl"))
    clips.sort(key=lambda p: (int(p.stem.rsplit("seg", 1)[1]) % 4 > 1, p.stem))
    for i, p in enumerate(clips):
        if i % n_shards == shard:
            clip_job(p, a.out)
