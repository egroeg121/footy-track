"""Colour classes (team, referee, goalkeeper) scored on held-out clips. CPU only; inputs read-only.

    python score_v2.py --features <dir of extract_colour.py> --out results_v2.json [--parts 3]

Truth: referee / linesman from the AI-verified roles (``../tracklet_roles/ai_labels.csv``), goalkeeper
from human jersey labels (Donnarumma) plus ``gk_truth.json`` (tracklets checked by eye on contact
sheets, see the README), teams from the human jersey labels. Seeds and tuning come from even-numbered
clips; every number is on the odd ones unless it says "all".
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "reports" / "tracklet_roles" / "scripts")]

import evaluate as E  # noqa: E402

from footy_track.identity import kit_classes as C  # noqa: E402

DATA = E.DATA


class T:
    def __init__(self, clip, tid, rows, z, crowd, raw=False):
        pre = "raw_" if raw else ""
        torso_key = "raw_torso" if raw else "lab"
        rows.sort(key=lambda r: r["frame_index"])
        self.key = (clip, tid)
        self.frames = np.array([r["frame_index"] for r in rows])
        m = z["track_id"] == tid
        o = np.argsort(z["frame"][m])
        self.sf = z["frame"][m][o]
        self.torso = z[torso_key][m][o]
        self.shorts = z[pre + "shorts"][m][o] if pre + "shorts" in z else None
        self.socks = z[pre + "socks"][m][o] if pre + "socks" in z else None
        self.grass = z["grass"][m][o, 0]
        self.cx = z["cxy"][m][o, 0]
        mu_sd = [crowd[clip].get(int(f), (0.5, 0.3)) for f in self.sf]
        self.offset = np.abs(self.cx - np.array([a for a, _ in mu_sd])) / np.array(
            [b for _, b in mu_sd]
        )

    def feat(self, parts):
        return C.kit_features(self.torso, self.shorts, self.socks, parts)


def load(features: Path, raw=False, clips=None):
    out = {}
    for path in sorted((DATA / "tracklets").glob("*.jsonl")):
        if not (features / (path.stem + ".npz")).exists():
            continue
        z = dict(np.load(features / (path.stem + ".npz")))
        g = collections.defaultdict(list)
        d = collections.defaultdict(list)
        for line in path.read_text().splitlines():
            r = json.loads(line)
            g[r["track_id"]].append(r)
            d[r["frame_index"]].append(r["bbox"]["x"] + r["bbox"]["w"] / 2)
        crowd = {
            path.stem: {
                f: (float(np.median(v)), float(np.std(v)) + 0.05)
                for f, v in d.items()
                if len(v) >= 5
            }
        }
        for tid, rows in g.items():
            if len(rows) >= 25:
                out[(path.stem, tid)] = T(path.stem, tid, rows, z, crowd, raw)
    return out


def is_even(clip):
    return E.is_tune(clip)


def predict(tracks, model, parts, **kw):
    labels = {}
    for k, t in tracks.items():
        labels[k], _ = C.segment_labels(t.sf, t.feat(parts), t.frames, model, **kw)
    return labels


# ---------------------------------------------------------------------------
# Truth
# ---------------------------------------------------------------------------


def load_truth(tracks):  # noqa: PLR0912
    """-> ai (E.load_ai restricted to loaded tracklets), gk (key -> bool array), team (key -> (name, mask)[])."""
    ai_all = {}
    with (REPO / "reports/tracklet_roles/ai_labels.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    n = collections.Counter(r["stratum"] for r in rows)
    for r in rows:
        key = (r["clip"], int(r["track_id"]))
        if key not in tracks:
            continue
        spans = [
            (int(a), b) for a, b in (x.split(":") for x in r["segments"].split("|"))
        ]
        idx = (
            np.searchsorted([a for a, _ in spans], tracks[key].frames, side="right") - 1
        )
        ai_all[key] = (
            [spans[max(i, 0)][1] for i in idx],
            int(r["stratum_size"]) / n[r["stratum"]],
            r["stratum"],
        )
    latest = {}
    for line in (
        (DATA / "identity_labels" / "jersey_numbers_human.jsonl")
        .read_text()
        .splitlines()
    ):
        r = json.loads(line)
        k = (r["clip"], r["track_id"], r.get("segment_start"))
        if r["kind"] == "undo":
            latest.pop(k, None)
        elif r["kind"] == "jersey_label":
            latest[k] = r
    gk = {k: np.zeros(len(t.frames), bool) for k, t in tracks.items()}
    nongk = {k: np.zeros(len(t.frames), bool) for k, t in tracks.items()}
    team = collections.defaultdict(list)
    for (clip, tid, start), r in latest.items():
        k = (clip, tid)
        if r["verdict"] != "identified" or k not in tracks:
            continue
        a0 = start if start is not None else r["start_frame"]
        sw = r.get("switch_frame")
        b0 = sw - 1 if sw is not None else r.get("label_end_frame", r["end_frame"])
        m = (tracks[k].frames >= a0) & (tracks[k].frames <= b0)
        if r.get("name") in E.KEEPERS:
            gk[k] |= m
        else:
            nongk[k] |= m
            team[k].append((r["team"], m))
    for k, (truth, _w, _s) in ai_all.items():
        t = np.array(truth)
        gk[k] |= t == "goalkeeper"
        nongk[k] |= np.isin(t, ["player", "referee", "linesman", "coach"])
    path = HERE.parent / "gk_truth.json"
    extra = json.loads(path.read_text()) if path.exists() else {}
    for kit, lst in extra.items():
        if kit.startswith("_"):
            continue
        for clip, tid in lst:
            if (clip, tid) in tracks:
                gk[(clip, tid)][:] = True
                nongk[(clip, tid)][:] = False
    return ai_all, gk, nongk, team, extra


def kit_of(extra):
    return {
        (c, t): kit
        for kit, lst in extra.items()
        if not kit.startswith("_")
        for c, t in lst
    }


# ---------------------------------------------------------------------------
# Metrics (per detection)
# ---------------------------------------------------------------------------


def metrics(tracks, labels, ai, gk, nongk, team, keep=lambda clip: True):
    role = {k: np.array([C.role_of(int(v)) for v in lab]) for k, lab in labels.items()}
    out = {}
    # referee against the AI roles, weighted back to the population as in tracklet_roles
    items = []
    for k, (truth, w, stratum) in ai.items():
        if not keep(k[0]):
            continue
        t = np.array(truth)
        ok = np.isin(t, ["player", "goalkeeper", "referee", "linesman", "coach"])
        if not ok.any():
            continue
        tt = np.where(
            np.isin(t[ok], ["referee", "linesman"]),
            "referee",
            np.where(t[ok] == "coach", "coach", "player"),
        )
        pp = np.where(role[k][ok] == "referee", "referee", "player")
        items.append((list(tt), list(pp), w, stratum))
    pr = E.precision_recall(items, ("player", "referee"))
    out["referee"] = {
        x: pr["referee"][x]
        for x in ("precision", "recall", "precision_ci", "recall_ci")
    }
    land = collections.defaultdict(collections.Counter)
    for k, (truth, _w, _s) in ai.items():
        if keep(k[0]):
            for t, r in zip(truth, role[k], strict=True):
                land[t][r] += 1
    out["landing_by_ai_role"] = {
        t: dict(c)
        for t, c in land.items()
        if t in ("player", "referee", "linesman", "coach", "goalkeeper")
    }
    # goalkeeper: recall on known keeper detections, false rate on known non-keeper detections
    tp = sum(
        int(((role[k] == "goalkeeper") & gk[k]).sum()) for k in tracks if keep(k[0])
    )
    fn = sum(
        int(((role[k] != "goalkeeper") & gk[k]).sum()) for k in tracks if keep(k[0])
    )
    fp = sum(
        int(((role[k] == "goalkeeper") & nongk[k]).sum()) for k in tracks if keep(k[0])
    )
    n_non = sum(int(nongk[k].sum()) for k in tracks if keep(k[0]))
    unk = sum(
        int(((role[k] == "goalkeeper") & ~nongk[k] & ~gk[k]).sum())
        for k in tracks
        if keep(k[0])
    )
    out["goalkeeper"] = {
        "known_keeper_detections": tp + fn,
        "recall": round(tp / max(tp + fn, 1), 3),
        "precision_on_known": round(tp / max(tp + fp, 1), 3),
        "false_keeper_of_known_others": round(fp / max(n_non, 1), 4),
        "predicted_keeper_detections_unknown_truth": unk,
    }
    # teams (human labels, outfield only)
    conf = collections.Counter()
    for k, lst in team.items():
        if not keep(k[0]):
            continue
        for name, m in lst:
            for v in labels[k][m]:
                conf[(name, int(v))] += 1
    teams = sorted({n for n, _ in conf})
    tm = {(n, v): c for (n, v), c in conf.items() if v in (0, 1)}
    if len(teams) == 2 and tm:
        right = max(
            sum(tm.get((teams[i], i), 0) for i in (0, 1)),
            sum(tm.get((teams[i], 1 - i), 0) for i in (0, 1)),
        )
        out["team_accuracy_where_team_assigned"] = round(right / sum(tm.values()), 4)
        tot = sum(conf.values())
        out["outfield_called_referee"] = round(
            sum(c for (n, v), c in conf.items() if v == C.REF) / tot, 4
        )
        out["outfield_called_keeper"] = round(
            sum(c for (n, v), c in conf.items() if v in C.GK) / tot, 4
        )
    return out


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def all_feat(tracks, parts):
    return np.concatenate([t.feat(parts) for t in tracks.values()]), np.concatenate(
        [t.offset for t in tracks.values()]
    )


def pick_seeds(tracks, ai, kit, k, rng, parts, min_dets=60):
    """k example tracklets per class from even-numbered clips: referee (AI-verified pure referee),
    goalkeeper kit 0 / 1 (the two kits checked by eye in ``gk_truth.json``)."""
    pools = {C.REF: [], C.GK0: [], C.GK1: []}
    for key, (truth, _w, _s) in ai.items():
        if (
            is_even(key[0])
            and set(truth) == {"referee"}
            and len(tracks[key].frames) >= min_dets
        ):
            pools[C.REF].append(key)
    for key, name in kit.items():
        if key in tracks and is_even(key[0]) and len(tracks[key].frames) >= min_dets:
            pools[C.GK0 if name == "yellow" else C.GK1].append(key)
    out = {}
    for c, p in pools.items():
        if p:
            idx = rng.choice(len(p), min(k, len(p)), replace=False)
            out[c] = [tracks[p[i]].feat(parts) for i in idx]
    return out


def brief(m):
    r, g = m["referee"], m["goalkeeper"]
    return {
        "ref_P": r["precision"], "ref_R": r["recall"], "gk_recall": g["recall"],
        "gk_precision_on_known": g["precision_on_known"], "false_keeper_rate": g["false_keeper_of_known_others"],
        "team_acc": m.get("team_accuracy_where_team_assigned"), "outfield_called_referee": m.get("outfield_called_referee"),
        "outfield_called_keeper": m.get("outfield_called_keeper"),
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=6)
    ap.add_argument(
        "--modes", type=int, default=8, help="colour modes of the default model"
    )
    a = ap.parse_args()
    tracks = load(
        a.features
    )  # grass-masked medians: the raw ones were worse (first_sweep.log)
    ai, gk, nongk, team, extra = load_truth(tracks)
    kit = kit_of(extra)
    odd = lambda c: not is_even(c)  # noqa: E731
    res: dict = {"n_tracklets": len(tracks), "n_clips": len({k[0] for k in tracks})}

    def run(tag, model, parts, keep=odd, **kw):
        m = metrics(
            tracks, predict(tracks, model, parts, **kw), ai, gk, nongk, team, keep
        )
        res[tag] = m
        print(tag, json.dumps(brief(m)), flush=True)
        return m

    f1, o1 = all_feat(tracks, 1)
    f3, o3 = all_feat(tracks, 3)
    run("auto, torso only", C.fit_auto(f1, o1, n_modes=a.modes), 1)
    run("auto, torso+shorts+socks (default)", C.fit_auto(f3, o3, n_modes=a.modes), 3)
    run(
        "auto, whole tracklet (no segments)",
        C.fit_auto(f3, o3, n_modes=a.modes),
        3,
        min_gap=10**9,
        min_run=10**9,
    )
    run("auto, no position cue for keepers", C.fit_auto(f3, None, n_modes=a.modes), 3)
    for n in (6, 8, 10, 12, 16, 20):
        run(f"auto, modes={n}", C.fit_auto(f3, o3, n_modes=n), 3)
    for parts, (f, tag) in ((1, (f1, "torso only")), (3, (f3, "torso+shorts+socks"))):
        for k in (1, 3, 5):
            runs = []
            for d in range(a.draws):
                seeds = pick_seeds(
                    tracks, ai, kit, k, np.random.default_rng(100 + d), parts
                )
                model = C.fit_seeded(f, seeds, modes_per_seed_class=6)
                runs.append(
                    metrics(
                        tracks, predict(tracks, model, parts), ai, gk, nongk, team, odd
                    )
                )
            bs = [brief(r) for r in runs]
            res[f"seeded k={k}, {tag}"] = {
                "mean": {
                    x: round(float(np.nanmean([b[x] for b in bs])), 3) for x in bs[0]
                },
                "min": {
                    x: round(float(np.nanmin([b[x] for b in bs])), 3) for x in bs[0]
                },
                "max": {
                    x: round(float(np.nanmax([b[x] for b in bs])), 3) for x in bs[0]
                },
                "draws": runs,
            }
            print(
                f"seeded k={k} {tag}", res[f"seeded k={k}, {tag}"]["mean"], flush=True
            )
    res["all_clips_default"] = metrics(
        tracks,
        predict(tracks, C.fit_auto(f3, o3, n_modes=a.modes), 3),
        ai,
        gk,
        nongk,
        team,
    )
    a.out.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
