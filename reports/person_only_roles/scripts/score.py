"""Score colour-only person roles against the AI-verified tracklet roles and human labels. CPU only.

    python score.py --features <dir of extract_colour.py> --out ../results.json

Reuses the scoring of ``reports/tracklet_roles/scripts/evaluate.py``. Parameters are tuned on
even-numbered clips and reported on odd-numbered ones (and on all).
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "reports" / "tracklet_roles" / "scripts")]

import evaluate as E  # noqa: E402

from footy_track.identity import kit_roles as K  # noqa: E402
from footy_track.identity import roles as R  # noqa: E402

DATA = E.DATA


class T:
    def __init__(self, clip, tid, rows, z):
        rows.sort(key=lambda r: r["frame_index"])
        self.key = (clip, tid)
        self.frames = np.array([r["frame_index"] for r in rows])
        self.classes = [r["tags"][0] for r in rows]
        m = z["track_id"] == tid
        o = np.argsort(z["frame"][m])
        self.sf = z["frame"][m][o]
        self.lab = z["lab"][m][o]
        self.grass = z["grass"][m][o, 0]
        self.cx = z["cxy"][m][o, 0]


def load(features: Path):
    out = {}
    for path in sorted((DATA / "tracklets").glob("*.jsonl")):
        z = dict(np.load(features / (path.stem + ".npz")))
        g = collections.defaultdict(list)
        for line in path.read_text().splitlines():
            r = json.loads(line)
            g[r["track_id"]].append(r)
        for tid, rows in g.items():
            if len(rows) >= 25:
                out[(path.stem, tid)] = T(path.stem, tid, rows, z)
    return out


def run(tracks, kits, *, min_run=3, min_gap=12, segment=True, others=False, edge=0.2, median=True):
    """-> per tracklet: labels per detection (0/1/OTHER), role names per detection, cuts."""
    labels, names, cuts = {}, {}, {}
    for k, t in tracks.items():
        sl = K.label_colours(t.lab, kits)
        if segment:
            lab, c = K.segment_kit_labels(t.sf, sl, t.frames, min_gap=min_gap, min_run=min_run, sample_lab=t.lab if median else None, kits=kits)
        else:  # whole-tracklet majority
            v = K.label_colours(np.median(t.lab, axis=0)[None], kits)[0]
            lab, c = np.full(len(t.frames), v), []
        labels[k], cuts[k] = lab, c
        names[k] = [K.role_of(int(v)) for v in lab]
    if others:  # optional rule: split ``other`` segments into linesman / goalkeeper / referee
        for k, t in tracks.items():
            seg_d = R.segment_ids(t.frames, cuts[k])
            seg_s = R.segment_ids(t.sf, cuts[k])
            for s in np.unique(seg_d):
                if labels[k][seg_d == s][0] != K.OTHER:
                    continue
                m = seg_s == s
                name = K.split_others(
                    [{"median_cx": float(np.median(t.cx[m])) if m.any() else .5,
                      "grass_above": float(np.median(t.grass[m])) if m.any() else -1.0}],
                    edge=edge,
                )[0]  # fmt: skip
                for i in np.flatnonzero(seg_d == s):
                    names[k][i] = name
    return labels, names, cuts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-modes", type=int, default=6)
    a = ap.parse_args()
    tracks = load(a.features)
    ai = E.load_ai(tracks)
    spans, _, _ = E.load_human()

    allcol = np.concatenate([t.lab for t in tracks.values()])
    kits = K.fit_team_kits(allcol, n_modes=a.n_modes)
    print("kits (weighted Lab)", kits.centres.round(1).tolist())

    def coarse_pr(names, half):
        items = []
        for key, (truth, w, _, stratum) in ai.items():
            if half is not None and E.is_tune(key[0]) != half:
                continue
            keep = [i for i, x in enumerate(truth) if x in E.CLASSES]
            if keep:
                items.append(([E.COARSE.get(truth[i], truth[i]) for i in keep],
                              [E.COARSE.get(names[key][i], names[key][i]) for i in keep], w, stratum))  # fmt: skip
        pr = E.precision_recall(items, ("player", "referee", "coach"))
        return pr, items

    def f1(pr):
        p, r = pr["referee"]["precision"], pr["referee"]["recall"]
        return 2 * p * r / (p + r) if p and r else 0.0

    # tune the "other" radius on even clips
    grid = [15, 20, 25, 30, 35, 40, 50, 1e9]
    tuned = {}
    for f in grid:
        _, names, _ = run(tracks, kits.with_radius(f))
        tuned[f] = f1(coarse_pr(names, True)[0])
    best = max(tuned, key=tuned.get)
    print("tune F1 by factor", {k: round(v, 3) for k, v in tuned.items()}, "-> best", best)
    kits = kits.with_radius(best)

    res = {"kits": kits.centres.tolist(), "outlier_radius": best, "modes": kits.modes.tolist(), "mode_team": kits.mode_team.tolist(),
           "tune_f1": tuned, "variants": {}}  # fmt: skip
    variants = {
        "colour, segments (gap + kit change)": dict(),
        "colour, whole tracklet": dict(segment=False),
        "colour, gap segments only": dict(min_run=10**6),
        "colour, segments, per-sample vote": dict(median=False),
        "colour + optional GK/linesman rule": dict(others=True),
    }
    saved = {}
    for name, kw in variants.items():
        labels, names, cuts = run(tracks, kits, **kw)
        saved[name] = (labels, names)
        res["variants"][name] = {
            h: {k: v for k, v in coarse_pr(names, half)[0].items()}
            for h, half in (("all", None), ("tune_even", True), ("heldout_odd", False))
        }
    # baselines for reference are the already-published numbers (detector .961/.995, vote .964/.998)
    labels, names = saved["colour, segments (gap + kit change)"]

    # fine-grained: where do goalkeepers / linesmen / coaches land (AI truth, all roles)?
    lands = {}
    for vname in ("colour, segments (gap + kit change)", "colour + optional GK/linesman rule"):
        c = collections.Counter()
        for key, (truth, w, _, _) in ai.items():
            for x, y in zip(truth, saved[vname][1][key], strict=True):
                c[(x, y)] += 1
        lands[vname] = {f"{x}->{y}": n for (x, y), n in sorted(c.items())}
    res["ai_landing_raw_detections"] = lands

    # human labels: team accuracy of players, and where human goalkeepers land
    team_of = {}
    for line in (DATA / "identity_labels" / "jersey_numbers_human.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["kind"] == "jersey_label" and r["verdict"] == "identified":
            team_of[(r["clip"], r["track_id"], r.get("segment_start"))] = (r["team"], r["goalkeeper"])
    conf = collections.Counter()
    gk = collections.Counter()
    for (clip, tid), lo, hi, role in spans:
        k = (clip, tid)
        if k not in tracks:
            continue
        m = (tracks[k].frames >= lo) & (tracks[k].frames <= hi)
        for x, keep in zip(labels[k], m, strict=True):
            if keep:
                gk[(role, int(x))] += 1
    # team confusion needs the team per span: re-read with the same span key order as load_human
    latest = {}
    for line in (DATA / "identity_labels" / "jersey_numbers_human.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r["clip"], r["track_id"], r.get("segment_start"))
        if r["kind"] == "undo":
            latest.pop(key, None)
        elif r["kind"] == "jersey_label":
            latest[key] = r
    for (clip, tid, start), r in latest.items():
        k = (clip, tid)
        if r["verdict"] != "identified" or k not in tracks or r["goalkeeper"]:
            continue
        a0 = start if start is not None else r["start_frame"]
        sw = r.get("switch_frame")
        b0 = sw - 1 if sw is not None else r.get("label_end_frame", r["end_frame"])
        m = (tracks[k].frames >= a0) & (tracks[k].frames <= b0)
        for x in labels[k][m]:
            conf[(r["team"], int(x))] += 1
    res["human_team_confusion_outfield"] = {f"{t}->{x}": n for (t, x), n in sorted(conf.items())}
    res["human_role_vs_label"] = {f"{r}->{x}": n for (r, x), n in sorted(gk.items())}
    # team accuracy, best of the two team <-> id assignments, over detections given team 0/1
    tm = collections.Counter()
    for (t, x), n in conf.items():
        if x in (0, 1):
            tm[(t, x)] += n
    teams = sorted({t for t, _ in tm})
    if len(teams) == 2:
        right = max(
            sum(tm[(teams[i], i)] for i in (0, 1)), sum(tm[(teams[i], 1 - i)] for i in (0, 1))
        )
        res["team_accuracy_where_assigned"] = round(right / sum(tm.values()), 4)
        res["share_of_outfield_people_called_other"] = round(
            sum(n for (t, x), n in conf.items() if x == K.OTHER) / sum(conf.values()), 4
        )
    # concurrent 'other' segments per frame (is "one ref" true?)
    per_frame = collections.Counter()
    for k, lab in labels.items():
        for f, v in zip(tracks[k].frames, lab, strict=True):
            if v == K.OTHER:
                per_frame[(k[0], int(f))] += 1
    hist = collections.Counter(per_frame.values())
    res["other_per_frame_hist"] = {str(n): v for n, v in sorted(hist.items())}
    a.out.write_text(json.dumps(res, indent=1, default=float))
    for name in res["variants"]:
        for h in ("all", "heldout_odd"):
            r = res["variants"][name][h]["referee"]
            print(f"{name:40s} {h:12s} ref P {r['precision']} R {r['recall']}")
    print({k: res[k] for k in res if k.startswith(("human", "team", "share", "other_per"))})


if __name__ == "__main__":
    main()
