"""Compare ball trackers on the saved detections of whole inference runs (todo T-54).

:mod:`~footy_track.ball_eval.detection_replay` replays a tracker over one detector cache and scores it against
human marks. This module adds what the path goal needs on top of that: the caches and player boxes of full
inference runs (:func:`extract_clip`), and per match the bad-path flags per minute (``path_flags``), coverage and
position accuracy (:func:`run_clip`, :func:`summarise`).

A data set is a folder ``<match>/<clip>.jsonl`` (candidate cache) plus ``<match>/<clip>.players.jsonl`` (the
``tracklets.jsonl`` rows, boxes only).
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from footy_track.ball_eval import detection_replay as dr
from footy_track.ball_eval import path_flags as pf
from footy_track.ball_trackers.detection_tracker import NONE, BallPoint

FLAG_TYPES = ("jump", "spike", "foot")

# ------------------------------------------------------------------------------ extract


def extract_clip(
    run_dir: Path, out_dir: Path, clip: str, frame_size: tuple[int, int]
) -> None:
    """Keep what a replay needs of one clip's pipeline output (``run_dir``), dropping everything else."""
    summary = json.loads((run_dir / "summary.json").read_text())
    start = summary["config"].get("start", 0)
    stride = summary["config"].get("stride", 1)
    cache = dr.cache_from_detections_jsonl(
        run_dir / "detections.jsonl", frame_size, clip
    )
    found = dict(cache.frames)
    # A frame without any detection has no row, but it was processed: it counts against coverage.
    cache.frames = [
        (f, found.get(f, []))
        for f in range(start, start + summary["frames_processed"] * stride, stride)
    ]
    cache.meta = {"fps": summary["video_fps"]}
    dr.write_cache(out_dir / f"{clip}.jsonl", cache)
    with (out_dir / f"{clip}.players.jsonl").open("w") as fh:
        for frame, boxes in pf.load_players(run_dir / "tracklets.jsonl").items():
            for tid, box in boxes.items():
                x, y, w, h = (round(v, 4) for v in box)
                row = {"frame_index": frame, "track_id": tid}
                row["bbox"] = {"x": x, "y": y, "w": w, "h": h}
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")


def clip_paths(data: Path) -> list[tuple[str, Path]]:
    """``(match, cache path)`` of every clip of a data set."""
    return [
        (p.parent.name, p)
        for p in sorted(data.glob("*/*.jsonl"))
        if not p.name.endswith(".players.jsonl")
    ]


def players_of(cache_path: Path) -> Path:
    return cache_path.with_name(cache_path.stem + ".players.jsonl")


# ------------------------------------------------------------------------------ run


def ball_path(points: list[BallPoint]) -> list[pf.BallAt]:
    """Tracker output as the finder reads it: the frames that have a box."""
    return [
        pf.BallAt(p.frame_index, (p.x, p.y, p.w, p.h), p.source)
        for p in points
        if p.source != NONE
    ]


@dataclass
class ClipResult:
    clip: str
    match: str
    frames: int = 0
    minutes: float = 0.0
    covered: int = 0  # frames with a position
    seen: int = 0  # of those, frames where it is a detection, not an interpolation
    flags: list[pf.Flag] = field(default_factory=list)
    counts: dict[float, dr.Counts] = field(default_factory=dict)
    errors: list[float] = field(default_factory=list)  # px, every predicted marked frame


def run_clip(
    match: str,
    cache: dr.CandidateCache,
    players: dict,
    track: Callable[[dr.CandidateCache, dict], list[BallPoint]],
    gt: dr.ClipGT | None,
    radii: tuple[float, ...] = dr.DEFAULT_RADII_PX,
) -> ClipResult:
    """Track one clip with ``track(cache, players)`` and measure the result."""
    fps = cache.meta["fps"]
    points = track(cache, players)
    path = ball_path(points)
    res = ClipResult(
        cache.clip,
        match,
        frames=len(cache.frames),
        minutes=len(cache.frames) / fps / 60,
        covered=len(path),
        seen=sum(b.source == "detected" for b in path),
        flags=pf.find_flags(path, players, fps),
    )
    if gt is None:
        return res
    res.counts = dr.score_clip(points, cache, gt, radii=radii)
    ball, _ = gt.scored((dr.HUMAN,))
    w, h = cache.frame_size
    at = {b.frame: b.box for b in path}
    for f, marks in ball.items():
        if f in at:
            x, y, bw, bh = at[f]
            res.errors.append(
                min(
                    math.hypot((x + bw / 2 - mx) * w, (y + bh / 2 - my) * h)
                    for mx, my in marks
                )
            )
    return res


def summarise(results: list[ClipResult], radius: float = 25.0) -> dict:
    """Pooled numbers of some clips. Accuracy figures are None without human marks."""
    minutes = sum(r.minutes for r in results)
    n = Counter(f.type for r in results for f in r.flags)
    c = dr.Counts()
    for r in results:
        if radius in r.counts:
            c.add(r.counts[radius])
    ratios = c.ratios()
    errors = [e for r in results for e in r.errors]
    return {
        "clips": len(results),
        "minutes": minutes,
        **{t: n[t] / minutes if minutes else 0.0 for t in FLAG_TYPES},
        "flags": sum(n.values()) / minutes if minutes else 0.0,
        "coverage": sum(r.covered for r in results)
        / max(sum(r.frames for r in results), 1),
        "detected": sum(r.seen for r in results)
        / max(sum(r.frames for r in results), 1),
        "ball_frames": c.ball_frames,
        "hit": c.hit,
        "wrong": c.wrong,
        "miss": c.miss,
        "no_ball_frames": c.no_ball_frames,
        "false": c.false,
        "precision": ratios["precision"],
        "recall": ratios["recall"],
        "median_err_px": statistics.median(errors) if errors else None,
    }


def table(rows: list[tuple[str, str, dict]]) -> str:
    """Markdown table of ``(scope, tracker, summary)`` rows."""
    out = [
        "| scope | tracker | min | jump/min | spike/min | foot/min | all/min | coverage | detected "
        "| marked | HIT | WRONG | MISS | FALSE | precision | recall | median err px |",
        "|---" * 17 + "|",
    ]

    def f(v, spec: str) -> str:
        return "-" if v is None else format(v, spec)

    for scope, tracker, s in rows:
        out.append(
            f"| {scope} | {tracker} | {s['minutes']:.1f} | {s['jump']:.2f} | {s['spike']:.2f} | {s['foot']:.2f} "
            f"| {s['flags']:.2f} | {s['coverage']:.3f} | {s['detected']:.3f} | {s['ball_frames']} | {s['hit']} | {s['wrong']} "
            f"| {s['miss']} | {s['false']}/{s['no_ball_frames']} | {f(s['precision'], '.3f')} "
            f"| {f(s['recall'], '.3f')} | {f(s['median_err_px'], '.1f')} |"
        )
    return "\n".join(out)
