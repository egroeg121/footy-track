"""Pick a stratified sample of tracklets and render contact sheets for ground-truth review.

Run on the desktop after ``extract_prt.py`` (CPU only). Strata are detector composition (mixed /
referee only / player only), with player-only tracklets that PRTReID calls goalkeeper or coach
kept apart so the rare roles can be measured. The sheets show no method's answer.
"""

from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

W = Path(__file__).parent
sys.path.insert(0, str(W))
import roles as R  # noqa: E402  (a copy of src/footy_track/identity/roles.py)

DATA = Path("/home/george/footy/footy_data")
QUOTA = {"mixed": 80, "referee": 50, "player": 50, "player_rare": 30}
SEED, PER_SHEET, CROPS = 20261220, 4, 12


def sample() -> list[dict]:
    strata = collections.defaultdict(list)
    for path in sorted((DATA / "tracklets").glob("*.jsonl")):
        z = np.load(W / "out" / (path.stem + ".npz"))
        tags = collections.defaultdict(set)
        n = collections.Counter()
        for line in path.read_text().splitlines():
            r = json.loads(line)
            tags[r["track_id"]].add(r["tags"][0])
            n[r["track_id"]] += 1
        for tid in sorted(tags):
            if n[tid] < 25:
                continue
            if len(tags[tid]) > 1:
                s = "mixed"
            elif "referee" in tags[tid]:
                s = "referee"
            else:
                rare = R.prt_vote(z["logits"][z["track_id"] == tid])[0] in (
                    "goalkeeper",
                    "coach",
                )
                s = "player_rare" if rare else "player"
            strata[s].append((path.stem, tid))
    rng = random.Random(SEED)
    picked = []
    for s, items in sorted(strata.items()):
        for clip, tid in rng.sample(items, min(QUOTA[s], len(items))):
            picked.append(
                {
                    "clip": clip,
                    "track_id": tid,
                    "stratum": s,
                    "stratum_size": len(items),
                }
            )
    rng.shuffle(picked)
    for i, p in enumerate(picked):
        p["n"] = i
    return picked


def strip(item: dict) -> np.ndarray:
    rows = []
    for line in (
        (DATA / "tracklets" / (item["clip"] + ".jsonl")).read_text().splitlines()
    ):
        r = json.loads(line)
        if r["track_id"] == item["track_id"]:
            rows.append(r)
    rows.sort(key=lambda r: r["frame_index"])
    idx = sorted(set(np.linspace(0, len(rows) - 1, CROPS).round().astype(int).tolist()))
    want = {rows[i]["frame_index"]: rows[i]["bbox"] for i in idx}
    wide = {rows[i]["frame_index"] for i in (idx[1], idx[-2])}
    cap = cv2.VideoCapture(str(DATA / "clips" / (item["clip"] + ".mp4")))
    crops, thumbs, i = [], [], 0
    while i <= max(want) and cap.grab():
        if i in want:
            frame = cap.retrieve()[1]
            H, Wd = frame.shape[:2]
            b = want[i]
            x, y, w, h = b["x"] * Wd, b["y"] * H, b["w"] * Wd, b["h"] * H
            ch, cw = 1.5 * h, max(0.9 * h, 1.3 * w)
            x0, y0 = int(x + w / 2 - cw / 2), int(y + h / 2 - ch / 2)
            x1, y1 = int(x0 + cw), int(y0 + ch)
            pad = int(max(cw, ch))
            big = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
            c = cv2.resize(
                big[y0 + pad : y1 + pad, x0 + pad : x1 + pad],
                (150, 250),
                interpolation=cv2.INTER_CUBIC,
            )
            # tick marks under the target, so nothing is drawn over the person
            cv2.line(c, (60, 249), (90, 249), (0, 255, 255), 3)
            cv2.putText(
                c,
                str(i),
                (3, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            crops.append(c)
            if i in wide:
                f = frame.copy()
                cv2.rectangle(
                    f,
                    (int(x) - 6, int(y) - 6),
                    (int(x + w) + 6, int(y + h) + 6),
                    (0, 255, 255),
                    5,
                )
                thumbs.append(cv2.resize(f, (444, 250), interpolation=cv2.INTER_AREA))
        i += 1
    cap.release()
    crops += [np.zeros((250, 150, 3), np.uint8)] * (CROPS - len(crops))
    head = np.zeros((26, 150 * CROPS, 3), np.uint8)
    cv2.putText(
        head,
        f"#{item['n']}  {item['clip'][-6:]} track {item['track_id']}  frames {rows[0]['frame_index']}-{rows[-1]['frame_index']}  n={len(rows)}",
        (4, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    top = np.vstack([head, np.hstack(crops[:CROPS])])
    side = np.vstack(thumbs + [np.zeros((250, 444, 3), np.uint8)] * (2 - len(thumbs)))
    # two rows of six crops beside the two whole-frame views
    a, b = top[26:, : 150 * 6], top[26:, 150 * 6 :]
    body = np.hstack([np.vstack([a, b]), cv2.resize(side, (888, 500))])
    head = cv2.resize(head[:, : 150 * 6], (900, 26))
    head = np.hstack([head, np.zeros((26, body.shape[1] - 900, 3), np.uint8)])
    return np.vstack([head, body, np.full((8, body.shape[1], 3), 255, np.uint8)])


if __name__ == "__main__":
    cv2.setNumThreads(2)
    picked = sample()
    (W / "sample.json").write_text(json.dumps(picked))
    (W / "sheets").mkdir(exist_ok=True)
    for k in range(0, len(picked), PER_SHEET):
        img = np.vstack([strip(p) for p in picked[k : k + PER_SHEET]])
        cv2.imwrite(
            str(W / "sheets" / f"s{k // PER_SHEET:03d}.jpg"),
            img,
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
    print(len(picked), "tracklets,", collections.Counter(p["stratum"] for p in picked))
