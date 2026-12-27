"""Pseudo-labels from unlabelled TRAIN video: confident, moving, consistent stretches of the offline path.

Positives are the path's candidate where the detector is sure, and (worth more) the weak
candidate that sits on the path's interpolation through a gap. Every other candidate of
such a frame is a negative. Only clips named in ``allow`` are read: build that list with
the split register, this module does not have it.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from footy_track.ball_eval.detection_replay import cache_from_detections_jsonl
from footy_track.ball_trackers.detection_tracker import DETECTED, INTERPOLATED
from footy_track.ball_trackers.viterbi import ViterbiBallTracker
from footy_track.ball_verifier.extract import labelled_crops
from footy_track.ball_verifier.video import camera_steps, read_frames

SIZE = (1920, 1080)
SURE = 0.7
MIN_LEN = 15  # frames in the track
MIN_TRAVEL = 150.0  # px: a parked ball or a shoe does not go this far
ON_PATH_PX = 8.0
PER_CLIP = 10


def pick(cache) -> list[tuple[int, tuple[float, float], bool]]:
    """``[(frame, normalised centre, weak)]``: the frames worth learning from."""
    tracker = ViterbiBallTracker(SIZE)
    for f, cs in cache.frames:
        tracker.update(f, cs)
    tracks: dict[int, list] = {}
    for p in tracker.points():
        if p.source in (DETECTED, INTERPOLATED):
            tracks.setdefault(p.track_id, []).append(p)
    cands = dict(cache.frames)
    out = []
    for pts in tracks.values():
        xy = np.array(
            [[(p.x + p.w / 2) * SIZE[0], (p.y + p.h / 2) * SIZE[1]] for p in pts]
        )
        if len(pts) < MIN_LEN or np.linalg.norm(xy.max(0) - xy.min(0)) < MIN_TRAVEL:
            continue
        sure = [p.source == DETECTED and p.confidence >= SURE for p in pts]
        if np.mean(sure) < 0.3:
            continue
        for i, p in enumerate(pts):
            if sure[i]:
                out.append((p.frame_index, (p.x + p.w / 2, p.y + p.h / 2), False))
                continue
            # weak: needs a sure candidate close on both sides to be trusted
            if not (any(sure[max(0, i - 8) : i]) and any(sure[i + 1 : i + 9])):
                continue
            centre = (p.x + p.w / 2, p.y + p.h / 2)
            for c in cands.get(p.frame_index, []):
                d = math.hypot(
                    (c.center[0] - centre[0]) * SIZE[0],
                    (c.center[1] - centre[1]) * SIZE[1],
                )
                if d <= ON_PATH_PX:
                    out.append((p.frame_index, c.center, True))
                    break
    return out


def spread(picks: list, n: int = PER_CLIP) -> list:
    """Up to ``n`` picks, weak ones first, no two within 10 frames."""
    rng = np.random.default_rng(len(picks))
    order = sorted(rng.permutation(len(picks)), key=lambda i: not picks[i][2])
    chosen: list = []
    weak = 0
    for i in order:
        f, _, w = picks[i]
        if len(chosen) >= n or (w and weak >= n * 2 // 3):
            continue
        if all(abs(f - g) >= 10 for g, _, _ in chosen):
            chosen.append(picks[i])
            weak += w
    return chosen


def autolabel(root: Path, allow: list[str], out: Path) -> None:
    """``root/<match>/{clips,out}`` as ball mining writes them; ``out/crops/<clip>.npz``."""
    (out / "crops").mkdir(parents=True, exist_ok=True)
    n_crops = n_pos = 0
    for k, clip in enumerate(allow):
        match = clip.rsplit("_seg", 1)[0]
        dets = root / match / "out" / clip / "detections.jsonl"
        video = root / match / "clips" / f"{clip}.mp4"
        done = out / "crops" / f"{clip}.npz"
        if done.exists() or not dets.exists() or not video.exists():
            continue
        cache = cache_from_detections_jsonl(dets, SIZE, clip)
        chosen = spread(pick(cache))
        if not chosen:
            continue
        frames = read_frames(
            video, {g for f, _, _ in chosen for g in range(max(0, f - 4), f + 5)}
        )
        entry = {
            "frames": {
                str(f): {"ball": [list(c)], "not_ball": [], "full": True}
                for f, c, _ in chosen
            }
        }
        crops, y, where = labelled_crops(entry, cache, frames, camera_steps(frames))
        np.savez(
            done,
            x=np.stack(crops),
            y=np.array(y, np.int8),
            where=np.array(where, np.int32).reshape(-1, 2),
        )
        n_crops += len(y)
        n_pos += sum(y)
        print(
            f"{k + 1}/{len(allow)} {clip} frames={len(chosen)} weak={sum(w for _, _, w in chosen)} crops={len(y)}",
            flush=True,
        )
    print(f"auto-labelled crops {n_crops} pos {n_pos}")
