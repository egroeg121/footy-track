"""Score the role methods and the segmentation variants. CPU only; every input is read-only.

    python evaluate.py --features <out dir of extract_prt.py> --report results.json

Ground truth: ``../ai_labels.csv`` (AI-verified contact sheets, weighted back to the population),
the human jersey labels (player / goalkeeper spans and switch frames) and Roboflow boxes matched to
tracklet detections (``../roboflow_matches.json``). Parameters are tuned on even-numbered clips and
reported on odd-numbered ones.

Methods: ``frame`` (detector as is), ``vote`` (detector majority), ``prt`` (role head), ``combo``
(vote + role head + kit colour), ``line`` (vote, officials split into linesman by position) and
``kit`` (shirt colour alone, then position). Each runs on whole tracklets or on segments.
"""

from __future__ import annotations

import argparse
import collections
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from footy_track.identity import roles as R

HERE = Path(__file__).resolve().parent.parent
DATA = Path("/mnt/storage/footy_data")
KEEPERS = {"Raya", "Donnarumma"}
CLASSES = ("player", "goalkeeper", "referee", "linesman", "coach")
COARSE = {"goalkeeper": "player", "linesman": "referee"}


def is_tune(clip: str) -> bool:
    return int(clip.rsplit("seg", 1)[1]) % 2 == 0


class Tracklet:
    def __init__(self, clip, tid, rows, z, mask):
        self.key = (clip, tid)
        rows.sort(key=lambda r: r["frame_index"])
        self.frames = np.array([r["frame_index"] for r in rows])
        self.classes = [r["tags"][0] for r in rows]
        self.conf = np.array([r["confidence"] for r in rows])
        self.sf = z["frame"][mask]
        order = np.argsort(self.sf)
        self.sf = self.sf[order]
        self.logits = z["logits"][mask][order]
        self.lab = z["lab"][mask][order]
        self.grass = z["grass"][mask][order, 0]
        self.emb = z["emb"][mask][order].astype(np.float32)


def load(features: Path):
    out = {}
    for path in sorted((DATA / "tracklets").glob("*.jsonl")):
        z = dict(np.load(features / (path.stem + ".npz")))
        groups = collections.defaultdict(list)
        with path.open() as fh:
            for line in fh:
                r = json.loads(line)
                groups[r["track_id"]].append(r)
        for tid, rows in groups.items():
            if len(rows) >= 25:
                out[(path.stem, tid)] = Tracklet(
                    path.stem, tid, rows, z, z["track_id"] == tid
                )
    return out


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------


def cuts_for(t: Tracklet, variant: str, p: dict) -> list[int]:
    if variant == "whole":
        return []
    cuts = R.gap_cuts(t.frames, 12)
    if variant in ("gap+class", "gap+class+emb"):
        cuts = R.merge_cuts(cuts, R.class_cuts(t.frames, t.classes, p["min_run"]))
    if variant == "gap+class+emb":
        cuts = R.merge_cuts(
            cuts,
            R.embedding_cuts(t.sf, t.emb, window=p["window"], threshold=p["threshold"]),
        )
    return cuts


def samples_in(t: Tracklet, frame_mask: np.ndarray) -> np.ndarray:
    """PRTReID samples inside a segment; a segment too short to hold one borrows the nearest."""
    f = t.frames[frame_mask]
    m = (t.sf >= f[0]) & (t.sf <= f[-1])
    if not m.any():
        m = np.zeros(len(t.sf), bool)
        m[np.abs(t.sf - f.mean()).argmin()] = True
    return m


def predict(t: Tracklet, method: str, variant: str, p: dict, kits) -> list[str]:
    if method == "frame":
        return list(t.classes)

    def vote(mask):
        det = R.detector_vote(
            [c for c, k in zip(t.classes, mask, strict=True) if k], t.conf[mask]
        )[0]
        if method == "vote":
            return det
        m = samples_in(t, mask)
        if method in ("line", "kit"):
            # no role head: the detector's vote (line) or the shirt colour (kit), then position
            role = (
                det
                if method == "line"
                else R.kit_role(np.median(t.lab[m], axis=0), kits)
            )
            if role == "referee" and R.is_linesman(t.grass[m], p["grass_" + method]):
                return "linesman"
            return role
        prt = R.prt_vote(t.logits[m])[0]
        if method == "prt":
            return prt
        role = R.combine(
            det,
            prt,
            np.median(t.lab[m], axis=0),
            kits,
            goalkeeper_distance=p["gk_dist"],
        )
        if role == "referee" and R.is_linesman(t.grass[m], p["grass"]):
            return "linesman"
        return role

    return R.per_frame_by_segment(t.frames, cuts_for(t, variant, p), vote)


METHODS = [("frame", "whole")] + [
    (m, v)
    for m in ("vote", "prt", "combo", "line", "kit")
    for v in ("whole", "gap", "gap+class", "gap+class+emb")
]


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------


def load_ai(tracks):
    """``key -> (truth per detection, weight, switch frames, stratum)``."""
    out = {}
    with (HERE / "ai_labels.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    n = collections.Counter(r["stratum"] for r in rows)
    for r in rows:
        key = (r["clip"], int(r["track_id"]))
        spans = [
            (int(a), b) for a, b in (s.split(":") for s in r["segments"].split("|"))
        ]
        t = tracks[key]
        idx = np.searchsorted([a for a, _ in spans], t.frames, side="right") - 1
        truth = [spans[max(i, 0)][1] for i in idx]
        out[key] = (
            truth,
            int(r["stratum_size"]) / n[r["stratum"]],
            [a for a, _ in spans[1:]],
            r["stratum"],
        )
    return out


def load_human():
    latest = {}
    for line in (
        (DATA / "identity_labels" / "jersey_numbers_human.jsonl")
        .read_text()
        .splitlines()
    ):
        r = json.loads(line)
        key = (r["clip"], r["track_id"], r.get("segment_start"))
        if r["kind"] == "undo":
            latest.pop(key, None)
        elif r["kind"] == "jersey_label":
            latest[key] = r
    spans, switches, scored = (
        [],
        collections.defaultdict(list),
        collections.defaultdict(list),
    )
    for (clip, tid, start), r in latest.items():
        a = start if start is not None else r["start_frame"]
        sw = r.get("switch_frame")
        b = sw - 1 if sw is not None else r.get("label_end_frame", r["end_frame"])
        role = None
        if r["verdict"] == "identified":
            role = "goalkeeper" if r.get("name") in KEEPERS else "player"
            spans.append(((clip, tid), a, b, role))
        if sw is not None:
            switches[(clip, tid)].append(sw)
            scored[(clip, tid)].append((a, sw + 15))
        elif role:
            scored[(clip, tid)].append((a, b))
    truth = {k: sorted(switches.get(k, [])) for k in scored}
    return spans, truth, dict(scored)


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def precision_recall(items, classes, draws: int = 1000, seed: int = 0):
    """``items``: per tracklet ``(truth[], predicted[], weight, stratum)``. Weighted, tracklet bootstrap."""
    tp, fp, fn = (np.zeros((len(items), len(classes))) for _ in range(3))
    raw = {c: {"truth_tracklets": 0, "predicted_tracklets": 0} for c in classes}
    for i, (truth, pred, w, _) in enumerate(items):
        t, q = np.array(truth), np.array(pred)
        for j, c in enumerate(classes):
            tp[i, j] = w * ((t == c) & (q == c)).sum()
            fp[i, j] = w * ((t != c) & (q == c)).sum()
            fn[i, j] = w * ((t == c) & (q != c)).sum()
            raw[c]["truth_tracklets"] += bool((t == c).any())
            raw[c]["predicted_tracklets"] += bool((q == c).any())
    rng = np.random.default_rng(seed)
    groups = collections.defaultdict(list)
    for i, item in enumerate(items):
        groups[item[3]].append(i)
    boot = [
        np.concatenate([rng.choice(g, len(g)) for g in groups.values()])
        for _ in range(draws)
    ]

    def ratio(num, den, idx):
        d = den[idx].sum()
        return num[idx].sum() / d if d else np.nan

    out = {}
    for j, c in enumerate(classes):
        out[c] = dict(raw[c])
        for name, other in (("precision", fp), ("recall", fn)):
            num, den = tp[:, j], tp[:, j] + other[:, j]
            point = ratio(num, den, np.arange(len(items)))
            b = np.array([ratio(num, den, idx) for idx in boot])
            b = b[~np.isnan(b)]
            out[c][name] = None if np.isnan(point) else round(float(point), 3)
            out[c][name + "_ci"] = (
                [round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])]
                if len(b)
                else None
            )
    return out


def score_ai(tracks, ai, preds, half=None):
    out = {}
    for name, p in preds.items():
        items = []
        for key, (truth, w, _, stratum) in ai.items():
            if half is not None and is_tune(key[0]) != half:
                continue
            keep = [i for i, t in enumerate(truth) if t in CLASSES]
            if keep:
                items.append(
                    ([truth[i] for i in keep], [p[key][i] for i in keep], w, stratum)
                )
        fine = precision_recall(items, CLASSES)
        coarse = precision_recall(
            [
                ([COARSE.get(x, x) for x in t], [COARSE.get(x, x) for x in q], w, s)
                for t, q, w, s in items
            ],
            ("player", "referee", "coach"),
        )
        num = sum(
            w * sum(a == b for a, b in zip(t, q, strict=True)) for t, q, w, _ in items
        )
        den = sum(w * len(t) for t, _, w, _ in items)
        majority = lambda x: collections.Counter(x).most_common(1)[0][0]  # noqa: E731
        right = sum(majority(t) == majority(q) for t, q, _, _ in items)
        out[name] = {
            "n_tracklets": len(items),
            "tracklets_right_unweighted": right,
            "detection_accuracy_weighted": round(num / den, 4),
            "fine": fine,
            "coarse": coarse,
        }
    return out


def switch_eval(cuts_by_key, truth, ranges):
    pred = {
        k: [c for c in cuts_by_key[k] if any(a < c <= b for a, b in ranges[k])]
        for k in truth
    }
    return R.switch_scores(pred, truth)


def f1(s):
    return (
        2 * s["hit"] / max(2 * s["hit"] + s["false_cuts"] + s["switches"] - s["hit"], 1)
    )


def main() -> None:  # noqa: PLR0912, PLR0915 - one linear report script
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=HERE / "results.json")
    a = ap.parse_args()
    tracks = load(a.features)
    ai = load_ai(tracks)
    spans, h_switch, h_ranges = load_human()
    h_switch = {k: v for k, v in h_switch.items() if k in tracks}

    # kit colours from the tracklets on which detector and PRTReID agree (no labels involved)
    players, refs = [], []
    for t in tracks.values():
        det, share = R.detector_vote(t.classes, t.conf)
        prt, _ = R.prt_vote(t.logits)
        if share > 0.95 and det == prt and det in ("player", "referee"):
            (players if det == "player" else refs).append(np.median(t.lab, axis=0))
    kits = R.fit_kits(np.array(players), np.array(refs))

    # ---- switch detection: AI-verified and human truth, tuned on even clips ----
    a_switch = {k: v[2] for k, v in ai.items()}
    a_ranges = {k: [(tracks[k].frames[0], tracks[k].frames[-1])] for k in ai}
    truth, ranges = dict(a_switch), dict(a_ranges)
    for k in h_switch:  # where both exist, the human's answer stands
        truth[k], ranges[k] = h_switch[k], h_ranges[k]
    half = {h: [k for k in truth if is_tune(k[0]) == h] for h in (True, False)}

    def evaluate_cuts(variant, p, keys, t_map=truth, r_map=ranges):
        keys = [k for k in keys if k in t_map]
        cuts = {k: cuts_for(tracks[k], variant, p) for k in keys}
        return switch_eval(cuts, {k: t_map[k] for k in keys}, r_map)

    base = {"gk_dist": 25.0, "grass": 0.35}
    best_run = max(
        (10, 15, 25, 40),
        key=lambda m: f1(evaluate_cuts("gap+class", {"min_run": m}, half[True])),
    )
    grid = [
        {"min_run": best_run, "window": w, "threshold": th}
        for w, th in itertools.product((6, 10, 16), (0.1, 0.15, 0.2, 0.3, 0.4, 0.5))
    ]
    best = max(grid, key=lambda p: f1(evaluate_cuts("gap+class+emb", p, half[True])))
    params = {**base, **best}

    switches = {}
    for variant in ("gap", "gap+class", "gap+class+emb"):
        switches[variant] = {
            "tune": evaluate_cuts(variant, params, half[True]),
            "report": evaluate_cuts(variant, params, half[False]),
            "report_human_only": evaluate_cuts(
                variant, params, half[False], h_switch, h_ranges
            ),
            "report_ai_only": evaluate_cuts(
                variant, params, half[False], a_switch, a_ranges
            ),
        }
    emb_curve = [
        {
            **p,
            "tune": evaluate_cuts("gap+class+emb", p, half[True]),
            "report": evaluate_cuts("gap+class+emb", p, half[False]),
        }
        for p in grid
    ]

    # ---- colour thresholds, tuned on even clips ----
    def tune_score(gk, grass):
        p = {**params, "gk_dist": gk, "grass": grass}
        preds = {
            "c": {
                k: predict(tracks[k], "combo", "whole", p, kits)
                for k in ai
                if is_tune(k[0])
            }
        }
        preds["c"].update(
            {k: [""] * len(tracks[k].frames) for k in ai if not is_tune(k[0])}
        )
        return score_ai(tracks, ai, preds, half=True)["c"][
            "detection_accuracy_weighted"
        ]

    params["gk_dist"] = max(
        (0.0, 15.0, 20.0, 25.0, 30.0, 40.0),
        key=lambda g: tune_score(g, params["grass"]),
    )
    params["grass"] = max(
        (0.0, 0.05, 0.15, 0.25, 0.35, 0.5, 0.65),
        key=lambda g: tune_score(params["gk_dist"], g),
    )

    for method in ("line", "kit"):

        def score(grass, method=method):
            p = {**params, "grass_" + method: grass}
            preds = {
                "c": {
                    k: predict(tracks[k], method, "gap+class", p, kits)
                    if is_tune(k[0])
                    else [""] * len(tracks[k].frames)
                    for k in ai
                }
            }
            return score_ai(tracks, ai, preds, half=True)["c"][
                "detection_accuracy_weighted"
            ]

        params["grass_" + method] = max(
            (0.0, 0.05, 0.15, 0.25, 0.35, 0.5, 0.65), key=score
        )

    # ---- every method on every tracklet ----
    names = [f"{m}/{v}" for m, v in METHODS]
    preds = {n: {} for n in names}
    for k, t in tracks.items():
        for n, (m, v) in zip(names, METHODS, strict=True):
            preds[n][k] = predict(t, m, v, params, kits)

    changed = {}
    for n in names:
        fine = coarse = majority = split = mixed_after = 0
        frames = 0
        final = collections.Counter()
        for k, t in tracks.items():
            p = preds[n][k]
            diff = [x != y for x, y in zip(p, t.classes, strict=True)]
            fine += any(diff)
            frames += sum(diff)
            cdiff = [COARSE.get(x, x) != y for x, y in zip(p, t.classes, strict=True)]
            coarse += any(cdiff)
            top = collections.Counter(p).most_common(1)[0][0]
            majority += COARSE.get(top, top) != R.detector_vote(t.classes, t.conf)[0]
            final[top] += 1
            mixed_after += len(set(p)) > 1
            split += bool(cuts_for(t, n.split("/")[1], params))
        changed[n] = {
            "tracklets_any_frame_changed": fine,
            "tracklets_any_frame_changed_coarse": coarse,
            "tracklets_majority_changed_vs_detector": majority,
            "detections_changed": frames,
            "tracklets_cut": split,
            "tracklets_with_two_or_more_roles": mixed_after,
            "role_of_tracklet": dict(final),
        }

    # ---- Roboflow boxes: player / referee / coach only ----
    robo_path = HERE / "roboflow_matches.json"
    robo = {}
    if robo_path.exists():
        names_by_id = {3: "coach", 4: "player", 6: "referee"}
        matches = collections.defaultdict(dict)
        for m in json.loads(robo_path.read_text()):
            k = (m["clip"], m["track_id"])
            if k in tracks and m["cls"] in names_by_id:
                i = np.flatnonzero(tracks[k].frames == m["frame"])
                if len(i):
                    matches[k][int(i[0])] = (names_by_id[m["cls"]], m["split"])
        for n in names:
            items = [
                (
                    [v[0] for v in d.values()],
                    [COARSE.get(preds[n][k][i], preds[n][k][i]) for i in d],
                    1.0,
                    "all",
                )
                for k, d in matches.items()
            ]
            robo[n] = precision_recall(items, ("player", "referee", "coach"))
        robo["_n"] = {
            "tracklets": len(matches),
            "boxes": sum(len(d) for d in matches.values()),
            "by_split": dict(
                collections.Counter(v[1] for d in matches.values() for v in d.values())
            ),
        }

    # ---- human labels: which role do the methods give a known player / goalkeeper? ----
    human = {}
    for n in names:
        c = collections.Counter()
        for k, lo, hi, role in spans:
            if k in tracks:
                m = (tracks[k].frames >= lo) & (tracks[k].frames <= hi)
                for x, keep in zip(preds[n][k], m, strict=True):
                    if keep:
                        c[(role, x)] += 1
        human[n] = {f"{a}->{b}": v for (a, b), v in sorted(c.items())}

    mixed = [k for k, t in tracks.items() if len(set(t.classes)) > 1]
    ai_mixed = [v for v in ai.values() if v[3] == "mixed"]
    result = {
        "params": params,
        "n_tracklets": len(tracks),
        "n_mixed": len(mixed),
        "kits_lab_weighted": {
            "teams": kits.teams.round(1).tolist(),
            "referee": kits.referee.round(1).tolist(),
        },
        "ai_mixed": {
            "sampled": len(ai_mixed),
            "with_id_switch": sum(bool(v[2]) for v in ai_mixed),
            "with_role_change": sum(len(set(v[0])) > 1 for v in ai_mixed),
        },
        "ai_switch_by_stratum": {
            s: [
                sum(bool(v[2]) for v in ai.values() if v[3] == s),
                sum(v[3] == s for v in ai.values()),
            ]
            for s in sorted({v[3] for v in ai.values()})
        },
        "switches": switches,
        "embedding_curve": emb_curve,
        "ai_report_half": score_ai(tracks, ai, preds, half=False),
        "ai_all": score_ai(tracks, ai, preds),
        "changed": changed,
        "roboflow": robo,
        "human_roles": human,
    }
    a.report.write_text(json.dumps(result, indent=1))
    print("params", params)
    print("switches", json.dumps(switches, indent=1))
    for n in names:
        r, f = result["ai_report_half"][n], result["ai_all"][n]
        print(
            f"{n:22s} acc report={r['detection_accuracy_weighted']:.4f} all={f['detection_accuracy_weighted']:.4f} "
            f"right={f['tracklets_right_unweighted']}/{f['n_tracklets']} changed={changed[n]['tracklets_any_frame_changed']}"
        )


if __name__ == "__main__":
    main()
