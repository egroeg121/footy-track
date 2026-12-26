# ruff: noqa
"""One-off (desktop): match Roboflow dataset v11 boxes of this match to tracklet detections."""

import json, re, collections, glob, os

D = os.path.expanduser("~/footy/footy_data")
R = D + "/detection_dataset/roboflow_dataset_11"
print(open(R + "/data.yaml").read())
T = {}


def load(seg):
    if seg not in T:
        d = collections.defaultdict(list)
        for l in open(f"{D}/tracklets/arsenal_mancity_20250925_seg{seg}.jsonl"):
            r = json.loads(l)
            d[r["frame_index"]].append(r)
        T[seg] = d
    return T[seg]


out = []
stats = collections.Counter()
names = collections.Counter()
for f in glob.glob(R + "/*/labels/arsenal_mancity*.txt"):
    b = os.path.basename(f)
    split = f.split("/")[-3]
    m = re.match(r"arsenal_mancity_(?:20250925_)?seg(\d{3})_(\d+)_", b)
    if not m:
        names["other"] += 1
        continue
    names["seg" if "20250925" not in b else "seg_dated"] += 1
    seg, fr = m.group(1), int(m.group(2))
    gts = []
    for l in open(f):
        p = l.split()
        c = int(p[0])
        v = list(map(float, p[1:]))
        if len(v) > 4:
            xs, ys = v[::2], v[1::2]
            x, y, w, h = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
        else:
            x, y, w, h = v[0] - v[2] / 2, v[1] - v[3] / 2, v[2], v[3]
        gts.append((c, x, y, w, h))
    best = (0, None)
    for off in (0, -1, 1):
        dets = load(seg)[fr + off]
        ms = []
        for c, x, y, w, h in gts:
            bi, bd = 0, None
            for d in dets:
                q = d["bbox"]
                iw = max(0, min(x + w, q["x"] + q["w"]) - max(x, q["x"]))
                ih = max(0, min(y + h, q["y"] + q["h"]) - max(y, q["y"]))
                i = iw * ih
                iou = i / (w * h + q["w"] * q["h"] - i)
                if iou > bi:
                    bi, bd = iou, d
            if bi >= 0.6:
                ms.append((c, bd["track_id"], fr + off, bi))
        sc = sum(x[3] for x in ms)
        if sc > best[0]:
            best = (sc, ms, off)
    stats["frames"] += 1
    stats["gtboxes"] += len(gts)
    if best[1]:
        stats["off%d" % best[2]] += 1
        for c, t, fi, iou in best[1]:
            out.append(
                dict(
                    clip=f"arsenal_mancity_20250925_seg{seg}",
                    track_id=t,
                    frame=fi,
                    cls=c,
                    iou=round(iou, 3),
                    split=split,
                )
            )
print(
    names,
    stats,
    collections.Counter(o["cls"] for o in out),
    sum(o["iou"] > 0.85 for o in out),
    len(out),
)
with open(
    os.path.expanduser("~/scratch/tracklet_roles/roboflow_matches.json"), "w"
) as fh:
    fh.write(json.dumps(out, separators=(",", ":")) + "\n")
