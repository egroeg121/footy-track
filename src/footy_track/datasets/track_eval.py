"""Player / referee TRACK metrics (HOTA, DetA, AssA, IDF1) of the ``pipeline`` model on dense ground-truth windows.

The metric code is `TrackEval <https://pypi.org/project/trackeval/>`_ (optional: ``uv sync --extra track-metrics``,
imported lazily). Without it, or without any track ground truth, nothing is scored and nothing fails.

Ground truth (the contract labelling and sampling must produce)
---------------------------------------------------------------
Items of a ``tracking`` dataset version, split ``eval_heldout_match``, one per frame of a sampled window::

    payload["track"] = {
        "set": "track-eval-v1",      # sampling frame; scores are per set
        "match": str,                # stratum
        "window_id": str,            # unique within the set
        "pi_window": float,          # inclusion probability of the window, 0 < pi <= 1
        "n_windows": int,            # windows sampled in this match
        "n_frames": int,             # frames in this window (= its number of items)
        "width": int, "height": int, # of the video, pixels
        "complete": bool,            # a human boxed every player and referee AND set their ids
        "prefill": "blind" | "shown", # were boxes and ids proposed? (not read here: for anchoring analysis)
    }
    payload["boxes"][i] = {..., "label", "tier", "rejected", "x", "y", "w", "h",   # normalised top-left xywh
                           "track_id": int}    # required on player / referee boxes, >= 1
    payload["marker"] = "not_broadcast"        # instead of boxes: the frame is out of the population

``track_id`` is scoped to the window: the same person keeps it on every frame of the window (also after leaving and
returning), two people never share it within a window, and it means nothing across windows. ``coach``,
``player_sub`` and ``person`` boxes need no id: they are ignore regions. ``game_id`` / ``frame_index`` of the item
must index the clip video the pipeline processes. These items come from ``track_label`` jobs
(``ball_eval.track_windows``, ``feature_store.ingest_track``); pooled metrics leave them out.

A frame counts when ``complete`` with no unconfirmed (tier 3) player-class box, or ``not_broadcast`` (dropped). A
window counts when all ``n_frames`` do; a match once :data:`MIN_COMPLETE_WINDOW_FRAC` of its ``n_windows`` do.
A match's sample can grow (``ball_eval.track_sampler``): its items then carry the new ``n_windows`` / ``pi_window``,
so the match is not counted again until the added windows are labelled (the cohort keeps its own weights).

Scoring
-------
``player`` and ``referee`` together, class-agnostic. Per frame, predictions are matched one-to-one to ground truth
at IoU >= 0.5; an unmatched prediction with IoU >= 0.5 against an ignore box is removed. Each window is one
TrackEval sequence. Its *counts* (HOTA TP / FN / FP and TP-weighted AssA per alpha; IDTP / IDFN / IDFP) are summed
with weight ``1 / pi_window`` and only then turned into ratios: window scores are never averaged. Headline =
unweighted mean over matches of each match's ratio; ``fw_`` = all windows in one weighted pool. 95 % CIs bootstrap
windows within each match.

    python -m footy_track.datasets.track_eval --version N --run <pipeline out>/<sha12>/<config> [--export-mot DIR]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from footy_track.ball_eval import panel_score as PS  # noqa: N812
from footy_track.datasets import snapshot as snap
from footy_track.datasets.detector_eval import IOU_THR, iou_matrix
from footy_track.datasets.eval_adapters import EvalOutput
from footy_track.datasets.panel_eval import (
    MIN_COMPLETE_WINDOW_FRAC,
    RESULT_SPLIT,
    PanelCoverageError,
    PanelEvalError,
)
from footy_track.datasets.pipeline_eval import PipelineRun
from footy_track.labeller.constants import NOT_BROADCAST_TAG, PLAYER_LABELS

TRACK_SET = "track-eval-v1"
PREFIX = "track_"
CLASSES = ("player", "referee")
IGNORE_LABELS = frozenset(PLAYER_LABELS) - frozenset(CLASSES)  # coach, player_sub, person
METRICS = ("hota", "deta", "assa", "idf1", "idp", "idr")
N_ALPHA = 19  # HOTA's localisation thresholds 0.05 .. 0.95
# columns of a window's count vector: HOTA TP, FN, FP, AssA x TP (each per alpha), then IDTP, IDFN, IDFP
_TP, _FN, _FP, _ASS = (slice(i * N_ALPHA, (i + 1) * N_ALPHA) for i in range(4))
_IDTP, _IDFN, _IDFP = 4 * N_ALPHA, 4 * N_ALPHA + 1, 4 * N_ALPHA + 2

Box = tuple[float, float, float, float]  # normalised top-left x, y, w, h
Tracked = tuple[int, Box]  # (track_id, box)


class TrackGTError(PanelEvalError):
    """The track ground truth breaks the contract (module docstring)."""


class NoTrackGT(PanelEvalError):
    """No window is labelled enough to score."""


class TrackEvalUnavailable(PanelEvalError):
    """TrackEval is not installed."""


def available() -> bool:
    return importlib.util.find_spec("trackeval") is not None


# --------------------------------------------------------------------------------------------
# ground truth
# --------------------------------------------------------------------------------------------
@dataclass
class Frame:
    game_id: str
    frame: int
    gt: list[Tracked]
    ignore: list[Box]


@dataclass
class Window:
    window_id: str
    pi: float
    size: tuple[int, int]
    clip: str
    frames: list[Frame]  # broadcast frames only, in frame order (may be empty)


@dataclass
class TrackData:
    matches: dict[str, list[Window]]  # counted matches -> counted windows, both sorted
    incomplete: dict[str, tuple[int, int]] = field(default_factory=dict)  # not counted: (complete, sampled)

    @property
    def window_ids(self) -> set[str]:
        return {w.window_id for ws in self.matches.values() for w in ws}


def frame_truth(game_id: str, frame: int, payload: dict) -> tuple[bool, Frame | None]:
    """``(labelled, ground truth)``; ground truth is ``None`` for a frame out of the population."""
    if payload.get("marker") == NOT_BROADCAST_TAG:
        return True, None
    boxes = [
        b for b in payload.get("boxes", ())
        if str(b["label"]).lower() in PLAYER_LABELS and not b.get("rejected")
    ]  # fmt: skip
    if not payload["track"].get("complete") or any(int(b["tier"]) == 3 for b in boxes):
        return False, None
    out = Frame(game_id, frame, [], [])
    for b in boxes:
        box = (float(b["x"]), float(b["y"]), float(b["w"]), float(b["h"]))
        if str(b["label"]).lower() in IGNORE_LABELS:
            out.ignore.append(box)
            continue
        track_id = b.get("track_id")
        if not isinstance(track_id, int) or track_id < 1:
            raise TrackGTError(f"{game_id}:{frame}: a {b['label']} box of a complete frame has no track_id")
        out.gt.append((track_id, box))
    ids = [i for i, _ in out.gt]
    if len(ids) != len(set(ids)):
        raise TrackGTError(f"{game_id}:{frame}: duplicate track_id")
    return True, out


def track_data(
    dv: snap.DatasetVersion, track_set: str = TRACK_SET, *, windows: Collection[str] | None = None
) -> TrackData:
    """The counted part of ``track_set`` in ``dv``. ``windows`` (a cohort) restricts to those window ids and skips
    the match completeness rule, which they already passed."""
    raw: dict[tuple[str, str], list[tuple[str, int, str, dict]]] = defaultdict(list)
    for r in dv.select(RESULT_SPLIT, panel="include"):
        payload = json.loads(r["payload"])
        t = payload.get("track")
        if t and t["set"] == track_set:
            raw[t["match"], t["window_id"]].append((r["game_id"], int(r["frame_index"]), r["clip"], payload))

    complete: dict[str, list[Window]] = defaultdict(list)
    sampled: dict[str, int] = {}
    for (match, window_id), items in sorted(raw.items()):
        t = items[0][3]["track"]
        sampled[match] = int(t["n_windows"])
        complete[match]  # noqa: B018 - a match with no complete window is still reported
        if not 0 < float(t["pi_window"]) <= 1:
            raise TrackGTError(f"{window_id}: pi_window {t['pi_window']} is not in (0, 1]")
        if len({i[2] for i in items}) != 1 or len(items) > int(t["n_frames"]):
            raise TrackGTError(f"{window_id}: a window is n_frames frames of one clip")
        truth = [frame_truth(g, f, p) for g, f, _, p in sorted(items, key=lambda i: i[1])]
        if len(items) == int(t["n_frames"]) and all(ok for ok, _ in truth):
            complete[match].append(
                Window(window_id, float(t["pi_window"]), (int(t["width"]), int(t["height"])), items[0][2],
                       [fr for _, fr in truth if fr is not None])
            )  # fmt: skip

    out = TrackData({})
    for match, found in complete.items():
        ws = found if windows is None else [w for w in found if w.window_id in windows]
        if windows is None and len(ws) < MIN_COMPLETE_WINDOW_FRAC * sampled[match]:
            out.incomplete[match] = (len(ws), sampled[match])
            continue
        if ws:
            out.matches[match] = ws
    return out


def base_cohort(dv: snap.DatasetVersion, track_set: str = TRACK_SET) -> int | None:
    """The first version up to ``dv`` in which any match counted."""
    root = dv.path.parents[2]  # <root>/datasets/<dataset>/v<N>
    for v in snap.list_versions(dv.dataset, root):
        if v > dv.version:
            break
        old = dv if v == dv.version else snap.load_version(dv.dataset, v, root)
        if track_data(old, track_set).matches:
            return v
    return None


def cohorts(dv: snap.DatasetVersion, track_set: str = TRACK_SET) -> tuple[int, ...]:
    base = base_cohort(dv, track_set)
    return () if base is None else (base,)


# --------------------------------------------------------------------------------------------
# predictions of a window, after the ignore rule
# --------------------------------------------------------------------------------------------
def remove_ignored(preds: list[Tracked], gt: list[Tracked], ignore: list[Box]) -> list[Tracked]:
    """Drop predictions that match no ground truth (one-to-one, IoU >= 0.5) but do lie on an ignore box."""
    if not preds or not ignore:
        return preds
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

    boxes = np.array([b for _, b in preds])
    matched: set[int] = set()
    if gt:
        iou = iou_matrix(boxes, np.array([b for _, b in gt]))
        # a pair at the threshold always outweighs any IoU difference: most matches first, then best overlap
        score = np.where(iou >= IOU_THR, 1000 + iou, 0)
        matched = {int(i) for i, j in zip(*linear_sum_assignment(-score), strict=True) if score[i, j] > 0}
    on_ignore = (iou_matrix(boxes, np.array(ignore)) >= IOU_THR).any(axis=1)
    return [p for i, p in enumerate(preds) if i in matched or not on_ignore[i]]


def predictions(window: Window, run: PipelineRun) -> list[list[Tracked]]:
    """The pipeline's player / referee tracks on each frame of ``window``, ignored boxes removed."""
    processed, rows = run.processed(window.clip), run.tracks(window.clip)
    if missing := [f.frame for f in window.frames if f.frame not in processed]:
        raise PanelCoverageError(f"{run.name}@{run.version}: {window.clip} frames {missing[:5]} were not processed")
    out = []
    for fr in window.frames:
        preds = [
            (int(r["track_id"]), (r["bbox"]["x"], r["bbox"]["y"], r["bbox"]["w"], r["bbox"]["h"]))
            for r in rows.get(fr.frame, ())
            if r["tags"][0] in CLASSES
        ]
        out.append(remove_ignored(preds, fr.gt, fr.ignore))
    return out


# --------------------------------------------------------------------------------------------
# TrackEval
# --------------------------------------------------------------------------------------------
def sequence_data(gt: list[list[Tracked]], preds: list[list[Tracked]]) -> dict:
    """One window as TrackEval's per-sequence ``data`` (ids relabelled 0..n-1, IoU similarity)."""

    def side(frames: list[list[Tracked]]) -> tuple[list[np.ndarray], int, int]:
        index = {i: n for n, i in enumerate(sorted({i for f in frames for i, _ in f}))}
        ids = [np.array([index[i] for i, _ in f], dtype=int) for f in frames]
        return ids, len(index), sum(len(f) for f in frames)

    def boxes(frame: list[Tracked]) -> np.ndarray:
        return np.array([b for _, b in frame], dtype=float).reshape(-1, 4)

    gt_ids, n_gt_ids, n_gt = side(gt)
    tr_ids, n_tr_ids, n_tr = side(preds)
    return {
        "gt_ids": gt_ids, "tracker_ids": tr_ids, "num_gt_ids": n_gt_ids, "num_tracker_ids": n_tr_ids,
        "num_gt_dets": n_gt, "num_tracker_dets": n_tr, "num_timesteps": len(gt),
        "similarity_scores": [iou_matrix(boxes(g), boxes(p)) for g, p in zip(gt, preds, strict=True)],
    }  # fmt: skip


def window_counts(window: Window, preds: list[list[Tracked]]) -> np.ndarray:
    """The additive count vector of one window (column layout: ``_TP`` .. ``_IDFP``)."""
    if not available():
        raise TrackEvalUnavailable("trackeval is not installed (uv sync --extra track-metrics)")
    from trackeval.metrics import HOTA, Identity  # noqa: PLC0415

    data = sequence_data([f.gt for f in window.frames], preds)
    hota = HOTA().eval_sequence(data)
    ident = Identity({"THRESHOLD": IOU_THR, "PRINT_CONFIG": False}).eval_sequence(data)
    return np.concatenate([
        hota["HOTA_TP"], hota["HOTA_FN"], hota["HOTA_FP"], hota["AssA"] * hota["HOTA_TP"],
        [ident["IDTP"], ident["IDFN"], ident["IDFP"]],
    ]).astype(float)  # fmt: skip


def _div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full(np.shape(a), math.nan), where=b > 0)


def ratios(totals: np.ndarray) -> np.ndarray:
    """``(..., len(METRICS))`` from weighted count totals ``(..., 4 * N_ALPHA + 3)`` (TrackEval's combination)."""
    tp = totals[..., _TP]
    deta = _div(tp, tp + totals[..., _FN] + totals[..., _FP])
    assa = np.where(tp > 0, _div(totals[..., _ASS], tp), np.where(np.isnan(deta), math.nan, 0.0))
    hota = np.sqrt(deta * assa)
    idtp, idfn, idfp = totals[..., _IDTP], totals[..., _IDFN], totals[..., _IDFP]
    return np.stack([
        hota.mean(-1), deta.mean(-1), assa.mean(-1),
        _div(idtp, idtp + 0.5 * idfn + 0.5 * idfp), _div(idtp, idtp + idfp), _div(idtp, idtp + idfn),
    ], axis=-1)  # fmt: skip


def _nanmean(stack: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(stack)
    n = ok.sum(0)
    return np.where(n > 0, np.where(ok, stack, 0).sum(0) / np.maximum(n, 1), math.nan)


def combine(counts: dict[str, np.ndarray], pi: dict[str, np.ndarray], *, draws: int, seed: int = 0) -> dict:
    """``{metric: value}`` from per-match ``(n_windows, columns)`` counts and their windows' ``pi``."""
    rng = np.random.default_rng(seed)
    est, boot = [], []
    total, total_boot = 0.0, 0.0
    for match in sorted(counts):
        weighted = counts[match] / pi[match][:, None]
        n = len(weighted)
        multiplicity = rng.multinomial(n, np.full(n, 1 / n), size=draws)
        t, tb = weighted.sum(0), multiplicity @ weighted
        est.append(ratios(t))
        boot.append(ratios(tb))
        total, total_boot = total + t, total_boot + tb
    out: dict[str, float | None] = {}
    for tag, value, spread in (
        ("", _nanmean(np.stack(est)), _nanmean(np.stack(boot))),
        ("fw_", ratios(total), ratios(total_boot)),
    ):
        for j, metric in enumerate(METRICS):
            c = PS._cell(value[j], spread[:, j])  # noqa: SLF001 - one rounding / percentile convention
            name = f"{PREFIX}{tag}{metric}"
            out[name], out[f"{name}_lo"], out[f"{name}_hi"] = c["est"], c["lo"], c["hi"]
    return out


def score(data: TrackData, run: PipelineRun, *, draws: int = PS.DEFAULT_DRAWS, seed: int = 0) -> dict:
    """``{metric name: value}`` of one pipeline run."""
    if not data.matches:
        raise NoTrackGT(f"no track ground truth to score (incomplete matches: {data.incomplete})")
    counts, pi = {}, {}
    for match, ws in data.matches.items():
        counts[match] = np.stack([window_counts(w, predictions(w, run)) for w in ws])
        pi[match] = np.array([w.pi for w in ws])
    out = combine(counts, pi, draws=draws, seed=seed)
    windows = [w for ws in data.matches.values() for w in ws]
    out[f"{PREFIX}n_matches"] = float(len(data.matches))
    out[f"{PREFIX}n_windows"] = float(len(windows))
    out[f"{PREFIX}n_frames"] = float(sum(len(w.frames) for w in windows))
    out[f"{PREFIX}n_gt_boxes"] = float(sum(len(f.gt) for w in windows for f in w.frames))
    out[f"{PREFIX}n_gt_tracks"] = float(sum(len({i for f in w.frames for i, _ in f.gt}) for w in windows))
    out[f"{PREFIX}n_matches_incomplete"] = float(len(data.incomplete))
    return out


class TrackAdapter:
    """:class:`~footy_track.datasets.eval_adapters.EvalAdapter` for tracks. The model is a
    :class:`~footy_track.datasets.pipeline_eval.PipelineRun`. Only the held-out split exists."""

    task = "tracking"
    dataset = "tracking"

    def __init__(self, track_set: str = TRACK_SET, draws: int = PS.DEFAULT_DRAWS, seed: int = 0) -> None:
        self.track_set, self.draws, self.seed = track_set, draws, seed

    def data(self, dv: snap.DatasetVersion, cohort: int | None = None) -> TrackData:
        if cohort is None:
            return track_data(dv, self.track_set)
        old = dv if cohort == dv.version else snap.load_version(dv.dataset, cohort, dv.path.parents[2])
        base = track_data(old, self.track_set)
        data = track_data(dv, self.track_set, windows=base.window_ids)
        # labels as they are now, weights as the cohort was drawn: a later release raises pi_window of every window
        # of its match, which is right for the whole sample and wrong for the earlier subset
        pi = {w.window_id: w.pi for ws in base.matches.values() for w in ws}
        for ws in data.matches.values():
            for w in ws:
                w.pi = pi[w.window_id]
        return data

    def evaluate(
        self, model: PipelineRun, dataset_version: snap.DatasetVersion, split: str, cohort: int | None = None
    ) -> EvalOutput:
        if split != RESULT_SPLIT:
            raise ValueError(f"track windows are {RESULT_SPLIT} only, not {split!r}")
        metrics = score(self.data(dataset_version, cohort), model, draws=self.draws, seed=self.seed)
        return EvalOutput(metrics, int(metrics[f"{PREFIX}n_frames"]))


# --------------------------------------------------------------------------------------------
# MOTChallenge export
# --------------------------------------------------------------------------------------------
def export_mot(data: TrackData, run: PipelineRun, out: Path) -> int:
    """MOTChallenge files per window, as scored (ignore rule already applied)::

        gt/<seq>/gt/gt.txt, gt/<seq>/seqinfo.ini   frame,id,left,top,width,height,1,1,1
        trackers/pipeline/<seq>.txt                frame,id,left,top,width,height,1,-1,-1,-1
        windows.json                               {seq: {match, window_id, pi_window, clip, frames}}

    ``frame`` is 1-based over the window's broadcast frames, pixels. Returns the number of windows written."""
    index = {}
    trackers = Path(out) / "trackers" / run.name
    trackers.mkdir(parents=True, exist_ok=True)
    for match, ws in data.matches.items():
        for w in ws:
            seq = re.sub(r"[^A-Za-z0-9._-]", "_", w.window_id)
            width, height = w.size

            def line(n: int, track_id: int, box: Box, tail: str, size: tuple[int, int] = (width, height)) -> str:
                x, y, bw, bh = box
                return f"{n},{track_id},{x * size[0]:.2f},{y * size[1]:.2f},{bw * size[0]:.2f},{bh * size[1]:.2f},{tail}\n"

            preds = predictions(w, run)
            gt_dir = Path(out) / "gt" / seq
            (gt_dir / "gt").mkdir(parents=True, exist_ok=True)
            (gt_dir / "gt" / "gt.txt").write_text(
                "".join(line(n, i, b, "1,1,1") for n, f in enumerate(w.frames, 1) for i, b in f.gt)
            )
            (gt_dir / "seqinfo.ini").write_text(
                f"[Sequence]\nname={seq}\nseqLength={len(w.frames)}\nimWidth={width}\nimHeight={height}\n"
            )
            (trackers / f"{seq}.txt").write_text(
                "".join(line(n, i, b, "1,-1,-1,-1") for n, frame in enumerate(preds, 1) for i, b in frame)
            )
            index[seq] = {"match": match, "window_id": w.window_id, "pi_window": w.pi, "clip": w.clip,
                          "frames": [f.frame for f in w.frames]}  # fmt: skip
    (Path(out) / "windows.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    return len(index)


# --------------------------------------------------------------------------------------------
# CLI (prints; records nothing)
# --------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m footy_track.datasets.track_eval", description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=None, help="datasets root (default $FOOTY_DATASETS_ROOT / $FOOTY_DATA)")
    ap.add_argument("--version", type=int, default=None)
    ap.add_argument("--set", dest="track_set", default=TRACK_SET)
    ap.add_argument("--run", type=Path, required=True, help="<pipeline out>/<weights sha12>/<config hash>")
    ap.add_argument("--export-mot", type=Path, default=None)
    ap.add_argument("--draws", type=int, default=PS.DEFAULT_DRAWS)
    a = ap.parse_args(argv)
    dv = snap.load_version("tracking", a.version, a.root)
    run = PipelineRun(a.run, f"{a.run.parent.name}-{a.run.name}")
    try:
        data = track_data(dv, a.track_set)
        if not data.matches:
            print(f"tracking v{dv.version}: no track ground truth, skipped (incomplete: {data.incomplete})")
            return 0
        if a.export_mot:
            print(f"wrote {export_mot(data, run, a.export_mot)} windows to {a.export_mot}")
        if not available():
            print("trackeval is not installed, not scored (uv sync --extra track-metrics)")
            return 0
        print(json.dumps(score(data, run, draws=a.draws), indent=2, sort_keys=True))
    except PanelEvalError as e:
        print(f"not scored: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
