"""Weighted PLAYER detection scores on the evaluation panel items of a ``tracking`` dataset version (CPU).

The sample is the ball panel's: the same windows, ``pi = n_windows / n_windows_total``, match-averaged headline,
window bootstrap CIs (:mod:`footy_track.datasets.panel_eval`). What differs is the ground truth and the metrics.

What counts:

* a frame is labelled when it carries the explicit ``players_complete`` marker ("all players boxed", key ``P``) and
  no unconfirmed machine box, or is ``not_broadcast`` (out of the population, dropped). Having player boxes is not
  enough: a pre-filled frame has them before anyone looked;
* a window counts when all its frames are labelled; a match once :data:`MIN_COMPLETE_WINDOW_FRAC` of its sampled
  windows are;
* every counted frame must have stored detections, else nothing is scored (:class:`PanelCoverageError`).

Classes: ``player``, ``referee``, ``coach``, each ground-truth label against the detector label of the same name.
Ground-truth ``player_sub`` / ``person`` boxes are ignore regions (a detection on one is neither hit nor false
positive). Matching is greedy at IoU >= 0.5; precision / recall at confidence >= 0.3, AP50 over every stored
detection (floor 0.1).

Groups: ``all`` counted windows, ``blind`` (never pre-filled, ``payload.panel.player_prefill``), and the anchoring
gap = pre-filled minus blind, averaged over the matches that have both. Pre-filled windows were seeded by the
production detector, so for it (and its relatives) only the ``blind`` numbers are honest.

    python -m footy_track.datasets.panel_players_eval --status [--version N]
    python -m footy_track.datasets.panel_players_eval --version N --dets <ball_tracking_cache/sha12/dets>

prints and records nothing; the nightly records through :class:`PanelPlayerAdapter`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from footy_track.ball_eval import panel as P  # noqa: N812
from footy_track.ball_eval import panel_score as PS  # noqa: N812
from footy_track.ball_eval import player_regime as R  # noqa: N812
from footy_track.datasets import snapshot as snap
from footy_track.datasets.detector_eval import CONF_THRESHOLD, DetectionStore, Tally
from footy_track.datasets.eval_adapters import EvalOutput
from footy_track.datasets.panel_eval import (
    MIN_COMPLETE_WINDOW_FRAC,
    RESULT_SPLIT,
    PanelCoverageError,
    PanelEvalError,
)
from footy_track.labeller.constants import NOT_BROADCAST_TAG, PLAYER_LABELS

CLASSES = ("player", "referee", "coach")
IGNORE_LABELS = frozenset(PLAYER_LABELS) - frozenset(CLASSES)  # player_sub, person
METRICS = ("precision", "recall", "ap50")
PREFIX = "panel_players_"  # model name stays "detector": the prefix tells these rows from the ball panel's
GROUPS = ("all", "blind")

Box = tuple[float, float, float, float]


@dataclass
class Frame:
    game_id: str
    frame: int
    boxes: dict[str, list[Box]]  # label -> ground truth (``IGNORE_LABELS`` under their own names)


@dataclass
class Window:
    window_id: str
    regime: str  # blind | shown
    frames: list[Frame]  # broadcast frames only (may be empty)


@dataclass
class Match:
    match: str
    pi: float
    windows: list[Window]


@dataclass
class PlayerData:
    matches: list[Match]  # counted matches, sorted
    clips: dict[str, str]  # game_id -> canonical clip (the detections file name)
    incomplete: dict[str, tuple[int, int]] = field(default_factory=dict)  # not counted: (complete, sampled)
    progress: dict[str, dict[str, int]] = field(default_factory=dict)  # per match, every panel match

    @property
    def window_ids(self) -> set[str]:
        return {w.window_id for m in self.matches for w in m.windows}


def frame_truth(payload: dict) -> tuple[bool, dict[str, list[Box]] | None]:
    """``(labelled, ground truth)``; ground truth is ``None`` for a frame out of the population (not broadcast)."""
    if payload.get("marker") == NOT_BROADCAST_TAG:
        return True, None
    boxes: dict[str, list[Box]] = defaultdict(list)
    unconfirmed = False
    for b in payload.get("boxes", ()):
        label = str(b["label"]).lower()
        if label not in PLAYER_LABELS or b.get("rejected"):
            continue
        unconfirmed |= int(b["tier"]) == 3
        boxes[label].append((float(b["x"]), float(b["y"]), float(b["w"]), float(b["h"])))
    if not payload["panel"].get("players_complete") or unconfirmed:
        return False, None
    return True, dict(boxes)


def player_data(
    dv: snap.DatasetVersion, panel_version: str = P.PANEL_VERSION, *, windows: Collection[str] | None = None
) -> PlayerData:
    """The counted part of panel ``panel_version`` in ``dv``. ``windows`` (a cohort) restricts to those window ids
    and skips the match completeness rule, which they already passed."""
    clips: dict[str, str] = {}
    meta: dict[str, dict] = {}
    raw: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in dv.select(RESULT_SPLIT, panel="only"):
        payload = json.loads(r["payload"])
        s = payload["panel"]
        if s["panel"] != panel_version:
            continue
        game, frame = r["game_id"], int(r["frame_index"])
        clips[game] = r["clip"]
        meta.setdefault(s["match"], s)
        w = raw[s["match"]].setdefault(
            s["window_id"], {"regime": s.get("player_prefill") or R.SHOWN, "frames": []}
        )
        w["frames"].append((game, frame, *frame_truth(payload)))

    out = PlayerData([], clips)
    for match in sorted(raw):
        s = meta[match]
        complete = [
            Window(wid, w["regime"], [Frame(g, f, gt) for g, f, _, gt in sorted(w["frames"], key=lambda x: x[:2])
                                      if gt is not None])
            for wid, w in sorted(raw[match].items())
            if len(w["frames"]) == P.WINDOW_FRAMES and all(x[2] for x in w["frames"])
        ]  # fmt: skip
        frames = [x for w in raw[match].values() for x in w["frames"]]
        out.progress[match] = {
            "windows": s["n_windows"],
            "windows_complete": len(complete),
            "windows_blind": sum(w["regime"] == R.BLIND for w in raw[match].values()),
            "frames": len(frames),
            "frames_labelled": sum(x[2] for x in frames),
        }
        if windows is not None:
            complete = [w for w in complete if w.window_id in windows]
        elif len(complete) < MIN_COMPLETE_WINDOW_FRAC * s["n_windows"]:
            out.incomplete[match] = (len(complete), s["n_windows"])
            continue
        if complete:
            out.matches.append(Match(match, s["n_windows"] / s["n_windows_total"], complete))
    return out


def base_cohort(dv: snap.DatasetVersion, panel_version: str = P.PANEL_VERSION) -> int | None:
    """The first version up to ``dv`` in which any panel match counted for players."""
    root = dv.path.parents[2]  # <root>/datasets/<dataset>/v<N>
    for v in snap.list_versions(dv.dataset, root):
        if v > dv.version:
            break
        old = dv if v == dv.version else snap.load_version(dv.dataset, v, root)
        if player_data(old, panel_version).matches:
            return v
    return None


def cohorts(dv: snap.DatasetVersion, panel_version: str = P.PANEL_VERSION) -> tuple[int, ...]:
    base = base_cohort(dv, panel_version)
    return () if base is None else (base,)


# --------------------------------------------------------------------------------------------
# matching
# --------------------------------------------------------------------------------------------
@dataclass
class Cell:
    """One window x class: its detections (score, hit) and ground-truth count."""

    scores: np.ndarray
    hits: np.ndarray
    n_gt: int


def match_window(window: Window, clips: dict[str, str], store: DetectionStore) -> dict[str, Cell]:
    tallies = {c: Tally() for c in CLASSES}
    for fr in window.frames:
        clip = store.get(clips[fr.game_id])
        labels, boxes, conf = clip.frame(fr.frame)
        ignore = [b for lab in IGNORE_LABELS for b in fr.boxes.get(lab, ())]
        for c, t in tallies.items():
            m = np.array([x == c for x in labels], dtype=bool)
            t.add_frame(boxes[m], conf[m], fr.boxes.get(c, []), ignore, clip.size, radius_px=None)
    return {
        c: Cell(np.array(t.scores, dtype=float), np.array(t.hits, dtype=bool), t.n_gt) for c, t in tallies.items()
    }


def uncovered(data: PlayerData, store: DetectionStore) -> list[tuple[str, int]]:
    """Counted frames without stored detections."""
    out = []
    for m in data.matches:
        for fr in (f for w in m.windows for f in w.frames):
            clip = store.get(data.clips[fr.game_id])
            if clip is None or not clip.has_frame(fr.frame):
                out.append((data.clips[fr.game_id], fr.frame))
    return out


# --------------------------------------------------------------------------------------------
# estimator
# --------------------------------------------------------------------------------------------
@dataclass
class Pool:
    """Detections of some windows, sorted by score, each knowing its window, with its HT weight."""

    hits: np.ndarray
    win: np.ndarray  # window index of each detection
    conf: np.ndarray
    n_gt: np.ndarray  # per window
    weight: np.ndarray  # per window: 1 / pi

    @classmethod
    def of(cls, cells: list[Cell], weights: list[float]) -> Pool:
        scores = np.concatenate([c.scores for c in cells] or [np.zeros(0)])
        hits = np.concatenate([c.hits for c in cells] or [np.zeros(0, bool)])
        win = np.concatenate([np.full(len(c.scores), i) for i, c in enumerate(cells)] or [np.zeros(0, int)])
        order = np.argsort(-scores, kind="stable")
        return cls(hits[order].astype(bool), win[order].astype(int), scores[order],
                   np.array([c.n_gt for c in cells], dtype=float), np.array(weights, dtype=float))

    def metrics(self, multiplicity: np.ndarray) -> np.ndarray:
        """``(precision, recall, ap50)`` (NaN when undefined) with window ``i`` counted ``multiplicity[i]`` times."""
        w_win = self.weight * multiplicity
        total_gt = float((w_win * self.n_gt).sum())
        w = w_win[self.win]
        live = w > 0
        w, hit, conf = w[live], self.hits[live], self.conf[live]
        at = conf >= CONF_THRESHOLD
        tp, n = float(w[at & hit].sum()), float(w[at].sum())
        precision = tp / n if n else math.nan
        recall = tp / total_gt if total_gt else math.nan
        return np.array([precision, recall, _ap(w, hit, total_gt)])


def _ap(w: np.ndarray, hit: np.ndarray, total_gt: float) -> float:
    """Weighted 101-point AP of score-sorted detections: :meth:`detector_eval.Tally.ap` with weights."""
    if not total_gt:
        return math.nan
    if not len(w):
        return 0.0
    tp, fp = np.cumsum(w * hit), np.cumsum(w * ~hit)
    recall, precision = tp / total_gt, tp / (tp + fp)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def _nanmean(stack: np.ndarray) -> np.ndarray:
    """Mean over axis 0 ignoring NaN; NaN where nothing is defined (no warning)."""
    ok = ~np.isnan(stack)
    n = ok.sum(0)
    return np.where(n > 0, np.where(ok, stack, 0).sum(0) / np.maximum(n, 1), math.nan)


def _cell(est: float, draws: np.ndarray) -> tuple[float | None, float | None, float | None]:
    c = PS._cell(est, draws)  # noqa: SLF001 - one rounding / percentile convention for the panel
    return c["est"], c["lo"], c["hi"]


def score(data: PlayerData, store: DetectionStore, *, draws: int = PS.DEFAULT_DRAWS, seed: int = 0) -> dict:
    """``{metric name: value}`` of one model (names: module docstring and :data:`PREFIX`)."""
    if not data.matches:
        raise PanelEvalError(f"no panel match has enough players_complete windows (incomplete: {data.incomplete})")
    if missing := uncovered(data, store):
        raise PanelCoverageError(
            f"player detections: {len(missing)} panel frames were not processed (run detector_run on this dataset "
            f"version and ship its dets/): {sorted({c for c, _ in missing})[:5]}"
        )
    matched = {m.match: [match_window(w, data.clips, store) for w in m.windows] for m in data.matches}
    rng = np.random.default_rng(seed)
    out: dict[str, float | None] = {}

    def put(name: str, est: float, boot: np.ndarray) -> None:
        out[name], out[f"{name}_lo"], out[f"{name}_hi"] = _cell(est, boot)

    # the same window resamples serve every class, so differences between groups are paired within a draw
    per_match: dict[tuple[str, str], np.ndarray] = {}  # (group, match) -> draws x windows multiplicities
    members: dict[tuple[str, str], list[int]] = {}
    for group in ("all", R.BLIND, R.SHOWN):
        for m in data.matches:
            idx = [i for i, w in enumerate(m.windows) if group == "all" or w.regime == group]
            if idx:
                members[group, m.match] = idx
                per_match[group, m.match] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=draws)
    pi = {m.match: m.pi for m in data.matches}

    for cls_name in CLASSES:
        values: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}  # (group, match) -> est, draws x 3
        pools: dict[tuple[str, str], Pool] = {}
        for key, idx in members.items():
            cells = [matched[key[1]][i][cls_name] for i in idx]
            pools[key] = pool = Pool.of(cells, [1 / pi[key[1]]] * len(idx))
            values[key] = pool.metrics(np.ones(len(idx))), np.stack([pool.metrics(k) for k in per_match[key]])
        for group in GROUPS:
            tag = "" if group == "all" else f"{group}_"
            keys = [k for k in values if k[0] == group]
            if keys:
                est = _nanmean(np.stack([values[k][0] for k in keys]))
                boot = _nanmean(np.stack([values[k][1] for k in keys]))
                # frame-weighted: every window of every match in one pool, weight 1 / pi
                cells = [matched[k[1]][i][cls_name] for k in keys for i in members[k]]
                whole = Pool.of(cells, [1 / pi[k[1]] for k in keys for _ in members[k]])
                fw = whole.metrics(np.ones(len(cells)))
                fw_boot = np.stack([
                    whole.metrics(np.concatenate([per_match[k][d] for k in keys])) for d in range(draws)
                ])
            else:
                est = fw = np.full(3, math.nan)
                boot = fw_boot = np.full((draws, 3), math.nan)
            for j, metric in enumerate(METRICS):
                put(f"{PREFIX}{tag}{cls_name}_{metric}", est[j], boot[:, j])
                put(f"{PREFIX}{tag}fw_{cls_name}_{metric}", fw[j], fw_boot[:, j])
            out[f"{PREFIX}{tag}{cls_name}_n_gt"] = float(sum(pools[k].n_gt.sum() for k in keys))
        both = [m.match for m in data.matches if (R.BLIND, m.match) in values and (R.SHOWN, m.match) in values]
        for j, metric in enumerate(METRICS):
            if both:
                gap = _nanmean(np.stack([values[R.SHOWN, m][0] - values[R.BLIND, m][0] for m in both]))[j]
                boot = _nanmean(np.stack([values[R.SHOWN, m][1] - values[R.BLIND, m][1] for m in both]))[:, j]
            else:
                gap, boot = math.nan, np.full(draws, math.nan)
            put(f"{PREFIX}anchor_gap_{cls_name}_{metric}", gap, boot)

    for group in GROUPS:
        tag = "" if group == "all" else f"{group}_"
        chosen = [
            [w for w in m.windows if group == "all" or w.regime == group] for m in data.matches
        ]
        out[f"{PREFIX}{tag}n_matches"] = float(sum(bool(c) for c in chosen))
        out[f"{PREFIX}{tag}n_windows"] = float(sum(len(c) for c in chosen))
        out[f"{PREFIX}{tag}n_frames"] = float(sum(len(w.frames) for c in chosen for w in c))
    out[f"{PREFIX}anchor_gap_n_matches"] = float(len(both))
    out[f"{PREFIX}n_matches_incomplete"] = float(len(data.incomplete))
    # "complete, nobody there" frames: worth a look, an accidental P on a blank blind frame looks like this
    out[f"{PREFIX}n_empty_frames"] = float(
        sum(not f.boxes for m in data.matches for w in m.windows for f in w.frames)
    )
    return out


class PanelPlayerAdapter:
    """:class:`~footy_track.datasets.eval_adapters.EvalAdapter` for panel players. The model is a
    :class:`~footy_track.datasets.detector_eval.DetectionStore`. Only the held-out split exists."""

    task = "tracking"
    dataset = "tracking"

    def __init__(self, panel_version: str = P.PANEL_VERSION, draws: int = PS.DEFAULT_DRAWS, seed: int = 0) -> None:
        self.panel_version, self.draws, self.seed = panel_version, draws, seed

    def data(self, dv: snap.DatasetVersion, cohort: int | None = None) -> PlayerData:
        windows = None
        if cohort is not None:
            old = dv if cohort == dv.version else snap.load_version(dv.dataset, cohort, dv.path.parents[2])
            windows = player_data(old, self.panel_version).window_ids
        return player_data(dv, self.panel_version, windows=windows)

    def evaluate(
        self, model: DetectionStore, dataset_version: snap.DatasetVersion, split: str, cohort: int | None = None
    ) -> EvalOutput:
        if split != RESULT_SPLIT:
            raise ValueError(f"the eval panel is {RESULT_SPLIT} only, not {split!r}")
        metrics = score(self.data(dataset_version, cohort), model, draws=self.draws, seed=self.seed)
        return EvalOutput(metrics, int(metrics[f"{PREFIX}n_frames"]))


# --------------------------------------------------------------------------------------------
# CLI (prints; records nothing)
# --------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m footy_track.datasets.panel_players_eval", description=__doc__.split("\n")[0]
    )
    ap.add_argument("--root", type=Path, default=None, help="datasets root (default $FOOTY_DATASETS_ROOT / $FOOTY_DATA)")
    ap.add_argument("--version", type=int, default=None)
    ap.add_argument("--panel-version", default=P.PANEL_VERSION)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dets", type=Path, help="dir of <clip>.npz (detector_run)")
    src.add_argument("--status", action="store_true", help="labelling progress per match only")
    ap.add_argument("--model", default="stored", help="detector version label")
    ap.add_argument("--cohort", type=int, default=None)
    ap.add_argument("--draws", type=int, default=PS.DEFAULT_DRAWS)
    a = ap.parse_args(argv)
    adapter = PanelPlayerAdapter(a.panel_version, draws=a.draws)
    dv = snap.load_version("tracking", a.version, a.root)
    data = adapter.data(dv, a.cohort)
    print(f"tracking v{dv.version} {a.panel_version}: {len(data.matches)} matches, {len(data.window_ids)} windows")
    if a.status:
        for match, p in data.progress.items():
            print(f"{match}: {json.dumps(p)}")
        return 0
    try:
        metrics = score(data, DetectionStore(a.dets, "detector", a.model), draws=a.draws)
    except PanelEvalError as e:
        print(f"not scored: {e}", file=sys.stderr)
        return 1
    for group in GROUPS:
        tag = "" if group == "all" else f"{group}_"
        print(f"{group}: " + " ".join(f"{k}={metrics[f'{PREFIX}{tag}n_{k}']:.0f}" for k in ("matches", "windows", "frames")))
        for c in CLASSES:
            for pool, fw in (("match_averaged", ""), ("frame_weighted", "fw_")):
                cells = []
                for metric in METRICS:
                    name = f"{PREFIX}{tag}{fw}{c}_{metric}"
                    est, lo, hi = metrics[name], metrics[f"{name}_lo"], metrics[f"{name}_hi"]
                    cells.append(f"{metric} " + ("n/a" if est is None else f"{est:.3f} [{lo}, {hi}]"))
                print(f"  {c:8s} {pool:14s} n_gt={metrics[f'{PREFIX}{tag}{c}_n_gt']:.0f}  " + "  ".join(cells))
    gaps = {k.removeprefix(f"{PREFIX}anchor_gap_"): v for k, v in metrics.items() if k.startswith(f"{PREFIX}anchor_gap_")}
    print("anchoring gap (pre-filled - blind): " + json.dumps(gaps))
    return 0


if __name__ == "__main__":
    sys.exit(main())
