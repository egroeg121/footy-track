"""CPU stage: choose the fusion features and the Viterbi weights, on TRAIN-side out-of-fold scores.

Reads what ``train`` left (``cache/`` and ``oof/`` per clip, ``crops/`` for the labels). Every
emission, the detector-confidence baseline included, gets the same halving search of the tracker
weights, so a gain is the emission's and not the tuning's.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from footy_track.ball_eval.detection_replay import (
    HUMAN,
    PROPAGATED,
    Counts,
    load_gt,
    read_cache,
    replay,
    score_clip,
    write_cache,
)
from footy_track.ball_trackers.factory import make_ball_tracker
from footy_track.ball_verifier.apply import corrected
from footy_track.ball_verifier.features import NAMES

DET = ["conf", "rank", "n", "w", "h", "aspect", "y"]
STATIC = ["static", "static_conf"]
NEIGHBOURS = [n for n in NAMES if n not in DET + STATIC]
#: fusion variant -> columns of ``[cnn_logit, *features]``
VARIANTS = {
    "cnn": ["cnn_logit"],
    "cnn+det": ["cnn_logit", *DET],
    "cnn+static": ["cnn_logit", *STATIC],
    "cnn+neighbours": ["cnn_logit", *NEIGHBOURS],
    "fused": ["cnn_logit", *NAMES],
    "no-pixels": [*NAMES],
}
COLUMNS = ["cnn_logit", *NAMES]
#: weights of the CNN logit added to the detector's log-odds (``apply.corrected``)
WEIGHTS = (0.15, 0.3, 0.5, 0.8)
SPACE = {
    "emission_scale": (0.2, 3.0),
    "emission_bias": (-2.0, 4.0),
    "gap_cost": (0.05, 1.5),
    "move_weight": (0.5, 8.0),
    "speed_px": (15.0, 90.0),
    "enter_cost": (0.5, 8.0),
    "jump_cost": (3.0, 20.0),
}


def load(manifest: dict, work: Path, root: Path, gt_dirs: list[str]):
    gts: dict = {}
    for d in gt_dirs:
        for clip, gt in load_gt(root / d).items():
            have = gts.setdefault(clip, gt)
            if have is not gt:
                for tier, marks in gt.marks.items():
                    have.marks[tier].update(marks)
                have.no_ball |= gt.no_ball
    clips = {}
    for clip, entry in manifest["clips"].items():
        if clip not in gts:
            continue
        cache = read_cache(work / "cache" / f"{clip}.jsonl")
        with np.load(work / "oof" / f"{clip}.npz") as z:
            table = np.column_stack([z["logit"], z["feats"]])
        with np.load(work / "crops" / f"{clip}.npz") as z:
            y, where = z["y"], z["where"]
        offsets, n = {}, 0
        for f, cs in cache.frames:
            offsets[f] = n
            n += len(cs)
        rows = np.array([offsets[f] + i for f, i in where.tolist() if i >= 0], int)
        labels = np.array(
            [v for v, (_, i) in zip(y.tolist(), where.tolist(), strict=True) if i >= 0]
        )
        clips[clip] = {
            "cache": cache, "table": table, "rows": rows, "y": labels, "gt": gts[clip],
            "entry": entry,
        }  # fmt: skip
    return clips


def probabilities(clips: dict, fold_of: dict, columns: list[str]):
    """``({clip: p per candidate}, final model)``; each fold's model never saw its matches."""
    from footy_track.ball_verifier.train import N_FOLDS, fusion  # noqa: PLC0415

    idx = [COLUMNS.index(c) for c in columns]

    def fit(keep):
        use = [
            d
            for d in clips.values()
            if d["entry"]["learn"] and keep(d["entry"]["group"])
        ]
        x = np.concatenate([d["table"][d["rows"]][:, idx] for d in use])
        return fusion().fit(x, np.concatenate([d["y"] for d in use]))

    out = {}
    for k in range(N_FOLDS):
        model = fit(lambda g, k=k: fold_of[g] != k)
        for clip, d in clips.items():
            if fold_of[d["entry"]["group"]] == k:
                x = d["table"][:, idx]
                out[clip] = model.predict_proba(x)[:, 1] if len(x) else np.zeros(0)
    return out, fit(lambda _: True)


def with_p(clips: dict, p: dict) -> dict:
    out = {}
    for clip, d in clips.items():
        it = iter(p[clip])
        frames = [
            (f, [replace(c, p_ball=float(next(it))) for c in cs])
            for f, cs in d["cache"].frames
        ]
        out[clip] = replace(d["cache"], frames=frames)
    return out


def split_windows(clips: dict, caches: dict, floor: float) -> list:
    """One item per contiguous window: ``(clip, window cache)``."""
    out = []
    for clip, cache in caches.items():
        for first, last in clips[clip]["entry"]["ranges"]:
            frames = [
                (f, [c for c in cs if c.confidence >= floor])
                for f, cs in cache.frames
                if first <= f <= last
            ]
            if frames:
                out.append((clip, replace(cache, frames=frames)))
    return out


def evaluate(
    clips: dict, windows: list, kind: str, params: dict, radius: float = 10.0
) -> dict:
    pooled = {"all": Counts(), "dense": Counts(), "sparse": Counts()}
    points: dict[str, list] = {}
    for clip, cache in windows:
        points.setdefault(clip, []).extend(
            replay(make_ball_tracker(kind, cache.frame_size, **params), cache)
        )
    for clip, pts in points.items():
        d = clips[clip]
        c = score_clip(
            pts, d["cache"], d["gt"], tiers=(HUMAN, PROPAGATED), radii=(radius,)
        )[radius]
        pooled["all"].add(c)
        pooled["dense" if d["entry"]["dense"] else "sparse"].add(c)
    out = {}
    for name, c in pooled.items():
        r = c.ratios()
        p, rec = r["precision"] or 0.0, r["recall"] or 0.0
        out[name] = {
            "f1": 2 * p * rec / (p + rec) if p + rec else 0.0, "precision": p, "recall": rec,
            "hit": c.hit, "wrong": c.wrong, "miss": c.miss, "false": c.false,
            "ball": c.ball_frames, "ceiling": r["det_upper_bound"] or 0.0,
        }  # fmt: skip
    out["score"] = (out["dense"]["f1"] + out["sparse"]["f1"]) / 2
    return out


DEFAULTS = {
    "emission_scale": 1.0, "emission_bias": 1.0, "gap_cost": 0.3, "move_weight": 3.0,
    "speed_px": 40.0, "enter_cost": 4.0, "jump_cost": 8.0,
}  # fmt: skip


def search(clips: dict, windows: list, start: dict, trials: int) -> tuple[dict, dict]:
    """Successive halving of random Viterbi weights, then small moves about the best two.

    Rung 0 scores ``trials`` settings (the defaults among them) on every third window, the
    best sixth is scored on all of them."""
    rng = np.random.default_rng(0)

    def draw() -> dict:
        out = {}
        for k, (lo, hi) in SPACE.items():
            if lo > 0:  # positive weights: search the ratio
                out[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            else:
                out[k] = float(rng.uniform(lo, hi))
        return out

    def near(params: dict) -> dict:
        out = {}
        for k, (lo, hi) in SPACE.items():
            v = (
                params[k] * np.exp(rng.normal(0, 0.25))
                if lo > 0
                else params[k] + rng.normal(0, 0.4)
            )
            out[k] = float(np.clip(v, lo, hi))
        return out

    def best_of(settings: list[dict], subset: list, n: int) -> list[dict]:
        scored = [
            (evaluate(clips, subset, "viterbi", {**start, **p})["score"], i)
            for i, p in enumerate(settings)
        ]
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [settings[i] for _, i in scored[:n]]

    first = [DEFAULTS] + [draw() for _ in range(trials - 1)]
    keep = best_of(first, windows[::3], max(2, trials // 6))
    keep = best_of([DEFAULTS, *keep], windows, 2)
    moves = [near(p) for p in keep for _ in range(max(2, trials // 10))]
    best = {**start, **best_of([*keep, *moves], windows, 1)[0]}
    return best, evaluate(clips, windows, "viterbi", best)


def run(
    manifest,
    work,
    root,
    gt_dirs,
    model_dir: Path,
    out: Path,
    trials: int,
    write_scored: bool,
):
    import joblib  # noqa: PLC0415

    clips = load(manifest, work, root, gt_dirs)
    report = json.loads((model_dir / "report.json").read_text())
    fold_of = report["folds"]
    raw = {c: d["cache"] for c, d in clips.items()}
    results = []

    def record(label, scores, params):
        results.append({"label": label, "params": params, **scores})
        v = scores
        print(
            f"{label:34s} score {v['score']:.4f} | all F1 {v['all']['f1']:.3f} P {v['all']['precision']:.3f} "
            f"R {v['all']['recall']:.3f} | dense {v['dense']['f1']:.3f} | sparse {v['sparse']['f1']:.3f} "
            f"(hit {v['sparse']['hit']} wrong {v['sparse']['wrong']} miss {v['sparse']['miss']})",
            flush=True,
        )

    record(
        "online (production)",
        evaluate(clips, split_windows(clips, raw, 0.1), "online", {}),
        {},
    )
    for floor in (0.1, 0.02):
        windows = split_windows(clips, raw, floor)
        if floor == 0.1:
            record(
                "viterbi conf (default)", evaluate(clips, windows, "viterbi", {}), {}
            )
        params, scores = search(clips, windows, {"min_conf": floor}, trials)
        record(f"viterbi conf tuned floor={floor}", scores, params)
    scores = evaluate(clips, split_windows(clips, raw, 0.1), "consensus", {})
    record("consensus (detector conf)", scores, {})
    candidates = []  # (score, label, tracker.json, p per clip, final fusion)
    for name, columns in VARIANTS.items():
        p, final = probabilities(clips, fold_of, columns)
        windows = split_windows(clips, with_p(clips, p), 0.02)
        params, scores = search(clips, windows, {"min_conf": 0.02}, trials)
        record(f"viterbi {name} tuned", scores, params)
        if name != "no-pixels":
            meta = {"variant": name, "weight": None, "viterbi": params}
            candidates.append((scores["score"], name, meta, p, final))
    for weight in WEIGHTS:
        p = {
            c: corrected(d["cache"], d["table"][:, 0], weight) for c, d in clips.items()
        }
        caches = with_p(clips, p)
        for kind in ("viterbi", "consensus"):
            scores = evaluate(clips, split_windows(clips, caches, 0.1), kind, {})
            record(f"{kind} conf+{weight}cnn (default)", scores, {})
        windows = split_windows(clips, caches, 0.02)
        params, scores = search(clips, windows, {"min_conf": 0.02}, trials)
        record(f"viterbi conf+{weight}cnn tuned", scores, params)
        meta = {"variant": f"conf+{weight}cnn", "weight": weight, "viterbi": params}
        candidates.append((scores["score"], meta["variant"], meta, p, None))
    _, name, meta, p, final = max(candidates, key=lambda c: c[0])
    if final is not None:
        joblib.dump(
            {"fusion": final, "features": VARIANTS[name]}, model_dir / "fusion.joblib"
        )
    (model_dir / "tracker.json").write_text(json.dumps(meta))
    if write_scored:
        for clip, cache in with_p(clips, p).items():
            write_cache(work / "scored_best" / f"{clip}.jsonl", cache)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"best: {meta}")
