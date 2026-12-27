"""The ball benchmark (todo T-80): a tracker replayed over cached detector candidates, scored on the panel.

Every experiment is judged by this. The statistics are :mod:`~footy_track.ball_eval.panel_score` (Horvitz-Thompson
weights, window bootstrap, match-averaged pooling); this module adds F1, the dev / confirm halves of the panel, the
paired difference between two runs and the path figures (ceiling, coverage, jumps). See ``docs/ball-bench.md``.

A **tracker** is any callable ``CandidateCache -> list[BallPoint]``; it is called once per contiguous stretch of
cached frames. CPU only.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

import numpy as np

from footy_track.ball_eval import panel as P  # noqa: N812
from footy_track.ball_eval import panel_score as PS  # noqa: N812
from footy_track.ball_eval import path_flags as pf
from footy_track.ball_eval import tracker_compare as tc
from footy_track.ball_eval.detection_replay import CandidateCache, read_cache, replay
from footy_track.ball_trackers.detection_tracker import DETECTED, NONE, BallPoint
from footy_track.ball_trackers.factory import TRACKER_KINDS, make_ball_tracker

#: Choose experiments on these; every other panel match is the confirm half (read only to accept a winner).
DEV_MATCHES = frozenset(
    {
        "arsenal_nottinghamforest",
        "brentford-vs-chelsea-2026-27",
        "everton-vs-crystal-palace-2026-27",
        "ipswich-town-vs-liverpool-2026-27",
        "nottingham-forest-vs-leeds-united-2026-27",
    }
)
HALVES = ("dev", "confirm")
RADII = PS.DEFAULT_RADII
#: Candidate floor the built-in trackers get: what inference feeds them (``InferenceConfig.detect_conf``).
CAND_MIN_CONF = 0.1

Tracker = Callable[[CandidateCache], list[BallPoint]]


# ------------------------------------------------------------------------------ trackers


def _value(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(text.lower(), text)


def parse_tracker(spec: str) -> tuple[str, dict]:
    """``name[:key=value,...]`` -> (name, params). ``name`` is ``top1``, a ``factory`` kind or ``module:function``."""
    name, _, rest = spec.partition(":")
    if "." in name:  # module:function[:params]
        func, _, rest = rest.partition(":")
        name = f"{name}:{func}"
    params = {}
    for item in filter(None, rest.split(",")):
        k, sep, v = item.partition("=")
        if not sep:
            raise ValueError(f"tracker parameter {item!r} is not key=value")
        params[k] = _value(v)
    return name, params


def _floor(cache: CandidateCache, min_conf: float) -> CandidateCache:
    frames = list(cache.candidates(min_conf).items())
    return CandidateCache(cache.clip, cache.frame_size, frames, cache.meta)


def top1(cache: CandidateCache, conf: float = 0.5) -> list[BallPoint]:
    """No tracking: the best candidate of each frame at or above ``conf``."""
    out = []
    for f, cands in cache.frames:
        best = max((c for c in cands if c.confidence >= conf), key=lambda c: c.confidence, default=None)
        if best is None:
            out.append(BallPoint(f))
        else:
            out.append(BallPoint(f, DETECTED, None, best.x, best.y, best.w, best.h, best.confidence))
    return out


def make_tracker(spec: str) -> Tracker:
    """A tracker callable from a spec (see :func:`parse_tracker`). The ``factory`` kinds see candidates at or above
    ``cand_min_conf`` (default :data:`CAND_MIN_CONF`); ``top1`` and ``module:function`` trackers get the whole cache."""
    name, params = parse_tracker(spec)
    if name == "top1":
        return lambda cache: top1(cache, **params)
    if name in TRACKER_KINDS:
        floor = params.pop("cand_min_conf", CAND_MIN_CONF)

        def run(cache: CandidateCache) -> list[BallPoint]:
            return replay(make_ball_tracker(name, cache.frame_size, **params), _floor(cache, floor))

        return run
    if ":" in name:
        module, func = name.split(":")
        fn = getattr(importlib.import_module(module), func)
        return lambda cache: fn(cache, **params)
    raise ValueError(f"unknown tracker {name!r}: top1, {', '.join(TRACKER_KINDS)} or module:function")


# ------------------------------------------------------------------------------ inputs


def load_panels(version: str = P.PANEL_VERSION, root: Path | None = None) -> list[dict]:
    panels = [P.read_panel(p) for p in P.list_panels(version, root).values()]
    if not panels:
        raise FileNotFoundError(f"no panel files in {P.panel_dir(version, root)}")
    return panels


def load_human(panels: list[dict], version: str = P.PANEL_VERSION, root: Path | None = None) -> dict:
    clips = {w["clip"] for p in panels for w in p["windows"]}
    return PS.load_human_sidecars(P.marks_dir(version, root), clips)


def half_of(match: str) -> str:
    return "dev" if match in DEV_MATCHES else "confirm"


def segments(cache: CandidateCache) -> list[CandidateCache]:
    """The contiguous stretches of a cache: a tracker must not link across frames the detector never saw."""
    cuts = [0]
    cuts += [i for i, (a, b) in enumerate(pairwise(cache.frames), 1) if b[0] - a[0] > 1]
    cuts.append(len(cache.frames))
    return [
        CandidateCache(cache.clip, cache.frame_size, cache.frames[a:b], cache.meta)
        for a, b in pairwise(cuts)
        if b > a
    ]


def load_caches(cache_dir: Path, panels: list[dict]) -> dict[str, CandidateCache]:
    """The cache of every panel clip. A missing clip or panel frame is an error: an unrun frame is not a miss."""
    want: dict[str, set[int]] = {}
    for p in panels:
        for w in p["windows"]:
            want.setdefault(w["clip"], set()).update(w["frames"])
    out, bad = {}, []
    sizes = {w["clip"]: (p["width"], p["height"]) for p in panels for w in p["windows"]}
    for clip, frames in sorted(want.items()):
        path = Path(cache_dir) / f"{clip}.jsonl"
        if not path.is_file():
            bad.append(f"{clip}: no cache")
            continue
        cache = read_cache(path)
        missing = frames - {f for f, _ in cache.frames}
        if missing:
            bad.append(f"{clip}: {len(missing)} panel frames not detected")
        if cache.frame_size != sizes[clip]:
            bad.append(f"{clip}: cache is {cache.frame_size}, panel is {sizes[clip]}")
        out[clip] = cache
    if bad:
        raise ValueError(f"cache {cache_dir} does not cover the panel: " + "; ".join(bad[:5]) + f" ({len(bad)} problems)")
    return out


# ------------------------------------------------------------------------------ run


def run_tracker(tracker: Tracker, caches: dict[str, CandidateCache]) -> tuple[dict, dict]:
    """``(points per clip, path figures per clip)`` of ``tracker`` over every stretch of every cache."""
    points: dict[str, list[BallPoint]] = {}
    path: dict[str, dict] = {}
    for clip, cache in caches.items():
        fps = cache.meta["fps"]
        stats = {"frames": 0, "covered": 0, "jumps": 0, "minutes": 0.0}
        points[clip] = []
        for seg in segments(cache):
            out = tracker(seg)
            points[clip] += out
            ball = tc.ball_path(out)
            stats["frames"] += len(seg.frames)
            stats["covered"] += sum(p.source != NONE for p in out)
            stats["minutes"] += len(seg.frames) / fps / 60
            # no player boxes: no camera compensation and a fixed player height, the same for every detector
            stats["jumps"] += sum(f.type != "foot" for f in pf.find_flags(ball, {}, fps))
        path[clip] = stats
    return points, path


def panel_predictions(points: dict[str, list[BallPoint]], panels: list[dict]) -> dict:
    """``{(clip, frame): (x_px, y_px, score)}`` on the panel frames, as ``panel_score`` reads predictions."""
    by_clip = {c: {p.frame_index: p for p in ps} for c, ps in points.items()}
    out = {}
    for panel in panels:
        w, h = panel["width"], panel["height"]
        for win in panel["windows"]:
            for f in win["frames"]:
                p = by_clip.get(win["clip"], {}).get(f)
                if p is not None and p.source != NONE:
                    out[(win["clip"], f)] = ((p.x + p.w / 2) * w, (p.y + p.h / 2) * h, p.confidence or 0.0)
    return out


def oracle_predictions(caches: dict, panels: list[dict], human: dict, min_conf: float = 0.0) -> dict:
    """Per marked panel frame, the candidate nearest the human ball: recall of these is the detector ceiling."""
    cands = {c: cache.candidates(min_conf) for c, cache in caches.items()}
    out = {}
    for panel in panels:
        w, h = panel["width"], panel["height"]
        for win in panel["windows"]:
            for f in win["frames"]:
                mark = human.get((win["clip"], f))
                found = cands.get(win["clip"], {}).get(f)
                if mark is None or mark.state != PS.BALL or not found:
                    continue
                px = [(c.center[0] * w, c.center[1] * h, c.confidence) for c in found]
                out[(win["clip"], f)] = min(
                    px, key=lambda q: min(math.hypot(q[0] - x * w, q[1] - y * h) for x, y in mark.centres)
                )
    return out


# ------------------------------------------------------------------------------ score


def f1(precision, recall):
    p, r = np.asarray(precision, float), np.asarray(recall, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p + r > 0, 2 * p * r / (p + r), np.where(np.isnan(p + r), np.nan, 0.0))


def _pooled(panels, human, preds, draws, seed) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Match-averaged ``{metric: (est, draws)}``, F1 computed from the pooled precision and recall of each draw."""
    tables = [PS.match_table(p, human, preds, RADII) for p in panels]
    boot = PS.bootstrap_totals(tables, draws, np.random.default_rng(seed))
    live = [i for i, t in enumerate(tables) if len(t.weights)]
    if not live:
        return {}
    out = PS.match_average([PS._totals(tables[i]) for i in live], [boot[i] for i in live])
    out["f1"] = (f1(out["precision"][0], out["recall"][0]), f1(out["precision"][1], out["recall"][1]))
    return out


def _cells(pooled: dict, metrics) -> dict:
    return {
        f"r{r:g}": {m: PS._cell(pooled[m][0][i], pooled[m][1][:, i]) for m in metrics}
        for i, r in enumerate(RADII)
    }


def _blind_panels(panels: list[dict], human: dict, root: Path | None) -> list[dict]:
    out = []
    for p in panels:
        groups = PS.window_groups(p, human, root)
        out.append({**p, "windows": [w for w in p["windows"] if groups[w["window_id"]] != "shown"]})
    return out


def score_run(
    panels: list[dict],
    human: dict,
    caches: dict[str, CandidateCache],
    preds: dict,
    path: dict[str, dict],
    *,
    baseline: dict | None = None,
    draws: int = PS.DEFAULT_DRAWS,
    seed: int = 0,
    root: Path | None = None,
) -> dict:
    """``{dev|confirm: {metrics, ceiling, coverage, jumps_per_min, blind, diff_f1}}`` of the predictions ``preds``.

    ``baseline`` is another run's predictions on the same frames; ``diff_f1`` is run minus baseline, resampling the
    same windows for both."""
    oracle = oracle_predictions(caches, panels, human)
    oracle_inf = oracle_predictions(caches, panels, human, CAND_MIN_CONF)
    out = {}
    for half in HALVES:
        sub = [p for p in panels if half_of(p["match"]) == half]
        mine = _pooled(sub, human, preds, draws, seed) if sub else {}
        if not mine:
            continue
        res = _cells(mine, ("f1", "recall", "precision", "false_ball"))
        for name, o in (("ceiling", oracle), ("ceiling_at_0.1", oracle_inf)):
            recall = _pooled(sub, human, o, 0, seed)["recall"][0]
            for i, r in enumerate(RADII):
                res[f"r{r:g}"][name] = PS._round(recall[i])
        cov, jumps = [], []
        for p in sub:
            stats = [path[c] for c in sorted({w["clip"] for w in p["windows"]})]
            cov.append(sum(s["covered"] for s in stats) / sum(s["frames"] for s in stats))
            jumps.append(sum(s["jumps"] for s in stats) / sum(s["minutes"] for s in stats))
        res["coverage"] = round(float(np.mean(cov)), 4)
        res["jumps_per_min"] = round(float(np.mean(jumps)), 2)
        res["matches"] = len(sub)
        tables = [PS.match_table(p, human, preds, RADII) for p in sub]
        res["windows"] = int(sum(len(t.weights) for t in tables))
        res["windows_unlabelled"] = int(sum(t.n_dropped_windows for t in tables))
        blind = _pooled(_blind_panels(sub, human, root), human, preds, draws, seed)
        if blind:
            res["blind"] = _cells(blind, ("f1", "recall", "precision"))
        if baseline is not None:
            base = _pooled(sub, human, baseline, draws, seed)
            res["diff_f1"] = {
                f"r{r:g}": PS._cell(mine["f1"][0][i] - base["f1"][0][i], mine["f1"][1][:, i] - base["f1"][1][:, i])
                for i, r in enumerate(RADII)
            }
        out[half] = res
    return out
