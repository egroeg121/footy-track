"""Weighted scoring of ball models on the evaluation panel items of a ``tracking`` dataset version (CPU).

The panel is a probability sample, so it is never pooled with hand-picked labels. This module rebuilds the
sample from the snapshot's panel items (``payload["panel"]``) and hands it to the one estimator,
:mod:`footy_track.ball_eval.panel_score` (Horvitz-Thompson, match-averaged headline, cluster bootstrap CIs,
blind-only beside all). Nothing is read from the panel files or sidecars, so a number is tied to a version.

Models (``predict(data)`` -> predictions + frames the model never processed), all from the candidate cache of
``detector_run`` (``cache/<canonical clip>.jsonl``, every frame of the clip):

* :class:`CachedDetector`: the detector's top-1 ball per frame (confidence >= 0.1, the panel's convention);
* :class:`CachedTracker`: a tracker replayed over the **whole segment clip**, read at the sampled frames;
* :class:`StoredPredictions`: a ``{clip, frame, x, y, score}`` file in pixels (dry runs, other models).

What counts (so a growing panel stays honest):

* a window counts when all its frames are labelled; ``not_broadcast`` is a label and is dropped by the estimator;
* a match counts once at least :data:`MIN_COMPLETE_WINDOW_FRAC` of its sampled windows are complete;
* every counted frame must have been processed by the model, else nothing is scored (:class:`PanelCoverageError`);
* ``cohort = N``: only the windows that already counted in version N, with today's labels.

    python -m footy_track.datasets.panel_eval --version N --cache <ball_tracking_cache/sha12>
    python -m footy_track.datasets.panel_eval --version N --pred preds.jsonl --matches a,b

prints the numbers and records nothing; the nightly records them through :class:`PanelBallAdapter`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from footy_track import splits
from footy_track.ball_eval import panel as P  # noqa: N812
from footy_track.ball_eval import panel_score as PS  # noqa: N812
from footy_track.ball_eval.detection_replay import read_cache, replay
from footy_track.ball_trackers.detection_tracker import DETECTED, INTERPOLATED
from footy_track.ball_trackers.factory import TRACKER_KINDS
from footy_track.datasets import snapshot as snap
from footy_track.datasets.detector_eval import CONF_FLOOR
from footy_track.datasets.eval_adapters import BallTrackerReplay, EvalOutput
from footy_track.labeller.constants import BALL_LABELS

#: share of a match's sampled windows that must be fully labelled before the match is counted
MIN_COMPLETE_WINDOW_FRAC = 0.9
METRIC_PREFIX = "panel_"
RESULT_SPLIT = splits.EVAL_HELDOUT  # the panel samples held-out matches only


class PanelEvalError(RuntimeError):
    """The panel cannot be scored (message says why)."""


class PanelCoverageError(PanelEvalError):
    """The model did not process every counted frame: a score would not be comparable."""


# --------------------------------------------------------------------------------------------
# the sample, rebuilt from dataset items
# --------------------------------------------------------------------------------------------
@dataclass
class PanelData:
    panels: list[dict]  # ``panel_score`` panel documents: counted windows only, matches and windows sorted
    human: dict[PS.Key, PS.Human]  # keyed by (game_id, frame_index)
    groups: dict[str, dict[str, str]]  # match -> {window_id: blind | blind_equiv | shown}
    clips: dict[str, str]  # game_id -> canonical clip (the cache file name)
    incomplete: dict[str, tuple[int, int]] = field(default_factory=dict)  # match not counted: (complete, sampled)

    @property
    def window_ids(self) -> set[str]:
        return {w["window_id"] for p in self.panels for w in p["windows"]}

    def frames(self, panel: dict) -> list[PS.Key]:
        return [(w["clip"], f) for w in panel["windows"] for f in w["frames"]]


def human_of(payload: dict) -> PS.Human | None:
    """The item's ball decision as ``panel_score`` reads a sidecar: tier-1 balls beat a marker; else the marker;
    ``None`` = unlabelled."""
    centres = [
        (b["x"] + b["w"] / 2, b["y"] + b["h"] / 2)
        for b in payload.get("boxes", ())
        if b["tier"] == 1 and not b.get("rejected") and b["label"].lower() in BALL_LABELS
    ]
    if not payload["panel"]["labelled"]:
        return None
    if centres:
        return PS.Human(PS.BALL, centres, bool(payload["panel"].get("accepted_suggestion")))
    marker = payload.get("marker")
    return PS.Human(marker, []) if marker in (PS.NO_BALL, PS.NOT_BROADCAST) else None


def panel_data(
    dv: snap.DatasetVersion, panel_version: str = P.PANEL_VERSION, *, windows: Collection[str] | None = None
) -> PanelData:
    """The counted part of panel ``panel_version`` in ``dv``. ``windows`` (a cohort) restricts to those window ids
    and skips the match completeness rule, which they already passed."""
    human: dict[PS.Key, PS.Human] = {}
    clips: dict[str, str] = {}
    meta: dict[str, dict] = {}  # match -> any item's sampling payload
    wins: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in dv.select(RESULT_SPLIT, panel="only"):
        payload = json.loads(r["payload"])
        s = payload["panel"]
        if s["panel"] != panel_version:
            continue
        key = (r["game_id"], int(r["frame_index"]))
        clips[r["game_id"]] = r["clip"]
        meta.setdefault(s["match"], s)
        w = wins[s["match"]].setdefault(
            s["window_id"], {"window_id": s["window_id"], "clip": r["game_id"], "frames": [], "group": s["suggest"]}
        )
        w["frames"].append(key[1])
        h = human_of(payload)
        if h is not None:
            human[key] = h

    panels: list[dict] = []
    groups: dict[str, dict[str, str]] = {}
    incomplete: dict[str, tuple[int, int]] = {}
    for match in sorted(wins):
        s = meta[match]
        complete = [
            w
            for _, w in sorted(wins[match].items())
            if len(w["frames"]) == P.WINDOW_FRAMES and all((w["clip"], f) in human for f in w["frames"])
        ]
        if windows is not None:
            complete = [w for w in complete if w["window_id"] in windows]
        elif len(complete) < MIN_COMPLETE_WINDOW_FRAC * s["n_windows"]:
            incomplete[match] = (len(complete), s["n_windows"])
            continue
        if not complete:
            continue
        pi = s["n_windows"] / s["n_windows_total"]  # the stored pi floats are rounded
        panels.append(
            {
                "match": match,
                "panel_version": panel_version,
                "width": s["width"],
                "height": s["height"],
                "qa": [],  # QA cards are not in the dataset
                "windows": [
                    {"window_id": w["window_id"], "clip": w["clip"], "frames": sorted(w["frames"]),
                     "pi_window": pi, "pi_frame": pi}
                    for w in complete
                ],
            }
        )
        groups[match] = {w["window_id"]: w["group"] for w in complete}
    return PanelData(panels, human, groups, clips, incomplete)


# --------------------------------------------------------------------------------------------
# cohorts
# --------------------------------------------------------------------------------------------
def _root_of(dv: snap.DatasetVersion) -> Path:
    return dv.path.parents[2]  # <root>/datasets/<dataset>/v<N>


def base_cohort(dv: snap.DatasetVersion, panel_version: str = P.PANEL_VERSION) -> int | None:
    """The first version up to ``dv`` in which any panel match counted: the fixed set every later model is
    also scored on."""
    root = _root_of(dv)
    for v in snap.list_versions(dv.dataset, root):
        if v > dv.version:
            break
        old = dv if v == dv.version else snap.load_version(dv.dataset, v, root)
        if panel_data(old, panel_version).panels:
            return v
    return None


def cohorts(dv: snap.DatasetVersion, panel_version: str = P.PANEL_VERSION) -> tuple[int, ...]:
    base = base_cohort(dv, panel_version)
    return () if base is None else (base,)


# --------------------------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------------------------
@dataclass
class Predictions:
    preds: dict[PS.Key, PS.Pred]  # (game_id, frame) -> (x_px, y_px, score), in the panel's frame size
    uncovered: set[PS.Key] = field(default_factory=set)  # counted frames the model never processed


class PanelModel(Protocol):
    name: str
    version: str

    def predict(self, data: PanelData) -> Predictions: ...


def _by_clip(data: PanelData) -> dict[str, list[tuple[PS.Key, tuple[int, int]]]]:
    out: dict[str, list] = defaultdict(list)
    for p in data.panels:
        for key in data.frames(p):
            out[data.clips[key[0]]].append((key, (p["width"], p["height"])))
    return out


def _from_cache(data: PanelData, cache_dir: Path, clip_points) -> Predictions:
    """``clip_points(cache)`` -> ``{frame: (x, y, w, h, score) | None}`` over every processed frame of a clip."""
    out = Predictions({})
    for clip, wanted in sorted(_by_clip(data).items()):
        path = Path(cache_dir) / f"{clip}.jsonl"
        points = clip_points(read_cache(path)) if path.is_file() else {}
        for key, (width, height) in wanted:
            if key[1] not in points:
                out.uncovered.add(key)
            elif (b := points[key[1]]) is not None:
                out.preds[key] = ((b[0] + b[2] / 2) * width, (b[1] + b[3] / 2) * height, b[4])
    return out


@dataclass
class CachedDetector:
    cache_dir: Path
    version: str = "unknown"
    min_score: float = CONF_FLOOR
    name: str = "detector"

    def predict(self, data: PanelData) -> Predictions:
        def points(cache) -> dict:
            out = {}
            for f, cands in cache.frames:
                live = [c for c in cands if c.confidence >= self.min_score]
                c = max(live, key=lambda c: c.confidence, default=None)
                out[f] = None if c is None else (c.x, c.y, c.w, c.h, c.confidence)
            return out

        return _from_cache(data, self.cache_dir, points)


@dataclass
class CachedTracker:
    """A :class:`BallTrackerReplay` read at the panel frames, after replaying each whole segment clip."""

    replay_model: BallTrackerReplay

    @property
    def name(self) -> str:
        return self.replay_model.name

    @property
    def version(self) -> str:
        return self.replay_model.version

    def predict(self, data: PanelData) -> Predictions:
        def points(cache) -> dict:
            return {
                p.frame_index: (p.x, p.y, p.w, p.h, p.confidence or 0.0)
                if p.source in (DETECTED, INTERPOLATED)
                else None
                for p in replay(self.replay_model.tracker_for(cache.frame_size), cache)
            }

        return _from_cache(data, self.replay_model.cache_dir, points)


@dataclass
class StoredPredictions:
    """Predictions already in panel pixels. A file cannot say "processed, nothing found", so a match with no
    prediction at all is taken as never run."""

    preds: dict[PS.Key, PS.Pred]
    name: str = "stored"
    version: str = "unknown"

    def predict(self, data: PanelData) -> Predictions:
        out = Predictions(self.preds)
        for p in data.panels:
            if not PS.predictions_on_panel(p, self.preds):
                out.uncovered.update(data.frames(p))
        return out


# --------------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------------
def score_data(
    data: PanelData, model: PanelModel, *, draws: int = PS.DEFAULT_DRAWS, seed: int = 0
) -> tuple[dict, dict]:
    """``(all-windows report, blind-only report)`` of ``panel_score.score``."""
    if not data.panels:
        raise PanelEvalError(f"no panel match is labelled enough to count (incomplete: {data.incomplete})")
    out = model.predict(data)
    if out.uncovered:
        clips = sorted({data.clips[g] for g, _ in out.uncovered})
        raise PanelCoverageError(
            f"{model.name}: {len(out.uncovered)} panel frames in {len(clips)} clips were not processed "
            f"(run detector_run on this dataset version): {clips[:5]}"
        )
    return tuple(
        PS.score(data.panels, data.human, out.preds, draws=draws, seed=seed, blind_only=b,
                 model=f"{model.name}@{model.version}", groups=data.groups)
        for b in (False, True)
    )  # fmt: skip


def metrics_of(everything: dict, blind: dict) -> dict[str, float | None]:
    """``eval_result`` metrics: ``panel_[blind_][fw_]<recall|precision|false_ball>_r<R>[_lo|_hi]`` (no ``fw_`` =
    match-averaged, the headline) plus the sizes behind them."""
    out: dict[str, float | None] = {}
    for prefix, rep in ((METRIC_PREFIX, everything), (f"{METRIC_PREFIX}blind_", blind)):
        for pool, tag in (("match_averaged", ""), ("frame_weighted", "fw_")):
            for r, cells in rep["pooled"].get(pool, {}).items():
                for metric, c in cells.items():
                    name = f"{prefix}{tag}{metric}_{r}"
                    out[name], out[f"{name}_lo"], out[f"{name}_hi"] = c["est"], c["lo"], c["hi"]
        ms = [m for m in rep["matches"].values() if m["n_windows_scored"]]
        out[f"{prefix}n_matches"] = float(len(ms))
        out[f"{prefix}n_windows"] = float(sum(m["n_windows_scored"] for m in ms))
        out[f"{prefix}n_frames"] = float(sum(_scored_frames(m) for m in ms))
    return out


def _scored_frames(match_report: dict) -> int:
    return sum(next(iter(match_report["counts"].values())).values())


class PanelBallAdapter:
    """:class:`~footy_track.datasets.eval_adapters.EvalAdapter` for the panel. Only the held-out split exists;
    ``cohort`` fixes the window set (see the module docstring)."""

    task = "tracking"
    dataset = "tracking"

    def __init__(self, panel_version: str = P.PANEL_VERSION, draws: int = PS.DEFAULT_DRAWS, seed: int = 0) -> None:
        self.panel_version, self.draws, self.seed = panel_version, draws, seed

    def data(self, dv: snap.DatasetVersion, cohort: int | None = None) -> PanelData:
        windows = None
        if cohort is not None:
            old = dv if cohort == dv.version else snap.load_version(dv.dataset, cohort, _root_of(dv))
            windows = panel_data(old, self.panel_version).window_ids
        return panel_data(dv, self.panel_version, windows=windows)

    def evaluate(
        self, model: PanelModel, dataset_version: snap.DatasetVersion, split: str, cohort: int | None = None
    ) -> EvalOutput:
        if split != RESULT_SPLIT:
            raise ValueError(f"the eval panel is {RESULT_SPLIT} only, not {split!r}")
        data = self.data(dataset_version, cohort)
        metrics = metrics_of(*score_data(data, model, draws=self.draws, seed=self.seed))
        metrics[f"{METRIC_PREFIX}n_matches_incomplete"] = float(len(data.incomplete))
        return EvalOutput(metrics, int(metrics[f"{METRIC_PREFIX}n_frames"]))


def cache_models(cache_dir: Path, detector_version: str, trackers: Sequence[str] = TRACKER_KINDS) -> list[PanelModel]:
    """The detector and every tracker over one candidate cache."""
    return [
        CachedDetector(cache_dir, detector_version),
        *(CachedTracker(BallTrackerReplay(kind=k, cache_dir=cache_dir, detector_version=detector_version))
          for k in trackers),
    ]  # fmt: skip


# --------------------------------------------------------------------------------------------
# CLI (prints; records nothing)
# --------------------------------------------------------------------------------------------
def _cell(rep: dict, pool: str, metric: str) -> str:
    c = rep["pooled"].get(pool, {}).get("r10", {}).get(metric)
    return "n/a" if not c or c["est"] is None else f"{c['est']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m footy_track.datasets.panel_eval", description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=None, help="datasets root (default $FOOTY_DATASETS_ROOT / $FOOTY_DATA)")
    ap.add_argument("--version", type=int, default=None)
    ap.add_argument("--panel-version", default=P.PANEL_VERSION)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cache", type=Path, help="candidate cache dir: scores the detector and the trackers")
    src.add_argument("--pred", type=Path, help="jsonl {clip, frame, x, y, score} in panel pixels")
    ap.add_argument("--model", default="stored", help="name for --pred, or the detector version for --cache")
    ap.add_argument("--matches", default="", help="comma-separated: score these matches only")
    ap.add_argument("--cohort", type=int, default=None)
    ap.add_argument("--draws", type=int, default=PS.DEFAULT_DRAWS)
    a = ap.parse_args(argv)
    adapter = PanelBallAdapter(a.panel_version, draws=a.draws)
    dv = snap.load_version("tracking", a.version, a.root)
    data = adapter.data(dv, a.cohort)
    if a.matches:
        data.panels = [p for p in data.panels if p["match"] in set(a.matches.split(","))]
    print(f"tracking v{dv.version} {a.panel_version}: {len(data.panels)} matches, {len(data.window_ids)} windows; "
          f"not counted (complete/sampled windows): {data.incomplete}")
    models = cache_models(a.cache, a.model) if a.cache else [StoredPredictions(PS.load_predictions(a.pred), a.model)]
    rc = 0
    for model in models:
        try:
            reps = score_data(data, model, draws=a.draws)
        except PanelEvalError as e:
            print(f"{model.name}: not scored: {e}", file=sys.stderr)
            rc = 1
            continue
        for label, rep in zip(("all", "blind"), reps, strict=True):
            for pool in ("match_averaged", "frame_weighted"):
                print(f"{model.name} {label:5s} {pool:14s} r10 recall {_cell(rep, pool, 'recall')}  "
                      f"precision {_cell(rep, pool, 'precision')}  false_ball {_cell(rep, pool, 'false_ball')}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
