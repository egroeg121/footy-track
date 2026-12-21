"""Contact sheets of colour-role errors: crops of tracklet segments with truth / predicted role.

    python error_sheet.py --features <dir> --out <dir>      # writes missed_officials.png, false_officials.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import score as S  # noqa: E402

from footy_track.identity import kit_roles as K  # noqa: E402

VIDEOS = S.DATA / "arsenal_mancity" / "split_video_broadcast_frames"


def crop(key, t, frame_index, pad=0.4):
    cap = cv2.VideoCapture(str(VIDEOS / (key[0] + ".mp4")))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None
    i = int(np.searchsorted(t.frames, frame_index))
    return img, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--radius", type=float, default=30.0)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    import json

    tracks = S.load(a.features)
    ai = S.E.load_ai(tracks)
    kits = K.fit_team_kits(np.concatenate([t.lab for t in tracks.values()])).with_radius(a.radius)
    labels, names, _ = S.run(tracks, kits)
    boxes = {}
    for key in tracks:
        p = S.DATA / "tracklets" / (key[0] + ".jsonl")
        boxes.setdefault(key[0], p)
    rng = np.random.default_rng(0)
    for name, want_truth, want_pred in (
        ("missed_officials", {"referee", "linesman", "coach"}, "player"),
        ("false_officials", {"player"}, "referee"),
    ):
        picks = []
        for key, (truth, *_rest) in ai.items():
            for i, (tr, pr) in enumerate(zip(truth, names[key], strict=True)):
                if tr in want_truth and pr == want_pred:
                    picks.append((key, i, tr, pr))
                    break
        rng.shuffle(picks)
        tiles = []
        rows_cache = {}
        for key, i, tr, pr in picks[: a.n]:
            clip = key[0]
            if clip not in rows_cache:
                rows_cache[clip] = [json.loads(x) for x in boxes[clip].read_text().splitlines()]
            rows = [r for r in rows_cache[clip] if r["track_id"] == key[1]]
            rows.sort(key=lambda r: r["frame_index"])
            r = rows[min(i, len(rows) - 1)]
            cap = cv2.VideoCapture(str(VIDEOS / (clip + ".mp4")))
            cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame_index"])
            ok, img = cap.read()
            cap.release()
            if not ok:
                continue
            H, W = img.shape[:2]
            b = r["bbox"]
            x0, y0 = int(b["x"] * W), int(b["y"] * H)
            x1, y1 = int((b["x"] + b["w"]) * W), int((b["y"] + b["h"]) * H)
            w, h = x1 - x0, y1 - y0
            c = img[max(y0 - h // 4, 0) : y1 + h // 4, max(x0 - w, 0) : x1 + w]
            c = cv2.resize(c, (160, 240))
            lab = np.round(np.median(tracks[key].lab, axis=0)).astype(int).tolist()
            cv2.putText(c, f"{tr}->{pr}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            cv2.putText(c, f"{clip[-6:]}/{key[1]} Lab{lab}", (2, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)
            tiles.append(c)
        cols = 5
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(str(a.out / (name + ".png")), sheet)
        print(name, len(picks), "candidates")


if __name__ == "__main__":
    main()
