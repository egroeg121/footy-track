"""One contact sheet of predicted referee and goalkeeper tracklets (held-out odd clips), errors marked.

    python final_sheet.py --features <dir> --out predicted_ref_gk.png

Border: green = truth known and right, red = truth known and wrong, yellow = no truth label for it
(judge by eye). Truth: AI-verified roles, human jersey labels, ``gk_truth.json``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import score_v2 as S  # noqa: E402
import sheet_lib as SL  # noqa: E402

from footy_track.identity import kit_classes as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--modes", type=int, default=8)
    a = ap.parse_args()
    tracks = S.load(a.features)
    ai, gk, nongk, _team, _extra = S.load_truth(tracks)
    feat, off = S.all_feat(tracks, 3)
    model = C.fit_auto(feat, off, n_modes=a.modes)
    labels = S.predict(tracks, model, 3)
    rng = np.random.default_rng(7)
    halves = []
    for _want, name in ((C.GK0, "goalkeeper"), (C.REF, "referee")):
        keys = [
            k for k, v in labels.items()
            if len(v) >= 40 and not S.is_even(k[0]) and C.role_of(int(np.median(v))) == name
        ]  # fmt: skip
        pick = [
            keys[i] for i in rng.choice(len(keys), min(a.n, len(keys)), replace=False)
        ]
        tiles, bad = [], 0
        for j, k in enumerate(pick):
            lab = labels[k]
            frac = float((np.array([C.role_of(int(x)) for x in lab]) == name).mean())
            if name == "goalkeeper":
                right, wrong = gk[k].mean() > 0.5, nongk[k].mean() > 0.5
            else:
                truth = np.array(ai[k][0]) if k in ai else None
                right = (
                    truth is not None
                    and np.isin(truth, ["referee", "linesman"]).mean() > 0.5
                )
                wrong = truth is not None and not right
            colour = (0, 200, 0) if right else (0, 0, 255) if wrong else (0, 220, 220)
            bad += bool(wrong)
            t = SL.tile(
                *k,
                0.5,
                f"{name[:3]} {j} {k[0][-3:]}/{k[1]}",
                f"{int(100 * frac)}% n{len(lab)}",
                colour=colour,
            )
            cv2.rectangle(t, (0, 0), (t.shape[1] - 1, t.shape[0] - 1), colour, 3)
            tiles.append(t)
        print(name, "tiles", len(tiles), "known wrong", bad)
        halves.append(SL.sheet(tiles, 8))
    w = max(h.shape[1] for h in halves)
    halves = [np.pad(h, ((0, 0), (0, w - h.shape[1]), (0, 0))) for h in halves]
    cv2.imwrite(str(a.out), np.vstack(halves))


if __name__ == "__main__":
    main()
