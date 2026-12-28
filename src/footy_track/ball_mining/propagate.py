"""Propagate human-confirmed balls to neighbouring frames (T-75). Pure logic: no video, no GPU.

From every human ball label on a train-split clip the ball is followed forwards and backwards by two methods that
share only that label:

A. **detector linking** (:func:`link`): the nearest RT-DETR ball candidate to a camera-compensated constant-velocity
   prediction;
B. **SAM2.1** video propagation on a 512 px crop (``ball_mining.propagate_track``), which never sees the detector.

A frame becomes an automatic label only where both put the ball in the same place (:func:`accept`). A direction stops
at the first disagreement, a camera cut, a human "no ball" / "not broadcast" frame, another human ball label or a
human-rejected position. A human "not ball" beats a human ball at the same spot: that box is never an anchor.

All pixel values are in 1920 x 1080 space. Automatic labels carry the tag :data:`PROVENANCE` and are never tagged
``labeller`` / ``human_checked``, never hold a ``frame_label_state`` and never come from an evaluation clip.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from footy_track import splits
from footy_track.ball_mining.clips import read_live_verdicts
from footy_track.clip_id import canonical_clip_id

WIDTH, HEIGHT = 1920, 1080
PROVENANCE = "ball_auto_prop"
METHOD = "det_link+sam2.1_small_crop512"
LABEL = "in_play_ball"
#: Marks directories holding training labels (eval, panel, held-out and backup directories are never read).
MARK_DIRS = ("ball_gt_marks", "ball_gt_marks_ball_train_v1", "ball_gt_marks_ball_mining_train")
HUMAN_TAGS = frozenset({"labeller", "human_checked"})
BALL_TAGS = frozenset({"ball", "in_play_ball"})

MIN_CONF = 0.1  # detector floor for method A
BASE_GATE = 22.0  # px around the prediction
GATE_PER_STEP = 18.0  # extra px per 1/25 s without a match (or without a velocity yet)
MAX_MISS_S = 0.24  # either method may be silent this long (occlusion), then the direction ends
AGREE_PX = 8.0  # A and B centres closer than this (or 0.6 of the box) agree
DISAGREE_PX = 25.0  # both present and further apart than this: stop
MAX_AREA_RATIO = 4.0  # SAM2 mask this much larger than the anchor box has bled into something else
FORBID_PX = 15.0  # an accepted ball this close to a human "not ball" box is wrong
DISTINCT_S = 0.2  # frames closer than this to another counted frame are near-duplicates
STILL_S = 1.0  # within this, a ball that has also not moved on screen is the same picture
MOVED_PX = 16.0


@dataclass
class ClipLabels:
    """What people have said about one clip."""

    clip: str  # canonical id
    stem: str  # file stem the labels were found under
    balls: dict[int, list[float]] = field(default_factory=dict)  # frame -> [x, y, w, h] px
    no_ball: set[int] = field(default_factory=set)  # includes not_broadcast
    forbidden: dict[int, list[list[float]]] = field(default_factory=dict)

    @property
    def known(self) -> set[int]:
        return set(self.balls) | self.no_ball


def px(box: dict) -> list[float]:
    return [box["x"] * WIDTH, box["y"] * HEIGHT, box["w"] * WIDTH, box["h"] * HEIGHT]


def centre(box) -> tuple[float, float]:
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def is_trainable(clip: str) -> bool:
    """Train split of a *registered* match only (an unregistered clip fails closed)."""
    return splits.match_key_of(clip) is not None and splits.split_of_name(clip) == splits.TRAIN


def human_labels(data_root: Path, *, trainable=is_trainable) -> dict[str, ClipLabels]:
    """``{canonical clip: ClipLabels}`` of every trainable clip with at least one confirmed ball."""
    out: dict[str, ClipLabels] = {}
    said: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))  # clip -> frame -> confirmed boxes

    def entry(stem: str) -> ClipLabels:
        cid = canonical_clip_id(stem)
        return out.setdefault(cid, ClipLabels(cid, stem))

    for name in MARK_DIRS:
        root = data_root / name
        for path in sorted(root.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                tags = set(row.get("tags") or [])
                box = row.get("bbox")
                if box and tags & BALL_TAGS and tags & HUMAN_TAGS:
                    said[entry(path.stem).clip][int(row["frame_index"])].append(px(box))
                elif not box and tags & {"no_ball", "not_broadcast"}:
                    entry(path.stem).no_ball.add(int(row["frame_index"]))
        for rec in read_live_verdicts(root):  # newer than the sidecars: they win
            verdict = rec.get("verdict")
            box = rec.get("corrected_bbox") if verdict == "corrected" else rec.get("bbox")
            if not box:
                continue
            e, frame = entry(rec["clip"]), int(rec["frame_index"])
            if verdict in ("ball", "corrected"):
                said[e.clip][frame].append(px(box))
            elif verdict == "not_ball":
                e.forbidden.setdefault(frame, []).append(px(box))
    for cid, frames in said.items():  # a "not ball" wins: a confirmed box at a rejected spot is not an anchor
        for frame, boxes in frames.items():
            rejected = out[cid].forbidden.get(frame, [])
            kept = [b for b in boxes if all(dist(centre(b), centre(x)) > FORBID_PX for x in rejected)]
            if kept:
                out[cid].balls[frame] = kept[-1]  # the newest
    return {c: e for c, e in sorted(out.items()) if e.balls and trainable(c)}


def step_of(fps: float) -> int:
    """Process every ``step``-th frame, so 50 fps footage advances like 25 fps."""
    return max(1, round(fps / 25.0))


def direction_frames(labels: ClipLabels, anchor: int, direction: int, reach: int, step: int, n_frames: int) -> list[int]:
    """Frames to visit from ``anchor`` (excluded): every ``step``-th, up to ``reach``, stopping short of the next
    human ball label (it propagates from there itself) or a human no-ball frame."""
    out = []
    for f in range(anchor + direction * step, anchor + direction * (reach + 1), direction * step):
        if not 0 <= f < n_frames:
            break
        span = range(min(f, f - direction * (step - 1)), max(f, f - direction * (step - 1)) + 1)
        if any(g in labels.no_ball or g in labels.balls for g in span):
            break
        out.append(f)
    return out


def link(anchor_box, frames: list[int], cands: dict[int, list], shifts: dict[int, tuple[float, float]], cuts: set[int],
         *, anchor: int, fps: float) -> list[tuple[int, list | None]]:
    """Method A. ``[(frame, candidate [x, y, w, h, conf] or None)]`` along ``frames`` (ordered away from the anchor).

    ``shifts[f]`` is the camera movement from the previously processed frame (towards the anchor) to ``f``;
    ``cuts`` are frames that do not continue the shot."""
    out: list[tuple[int, list | None]] = []
    pos, vel, last, seen = centre(anchor_box), (0.0, 0.0), anchor, False
    pred_shift = [0.0, 0.0]
    for f in frames:
        if f in cuts:
            break
        sx, sy = shifts.get(f, (0.0, 0.0))
        pred_shift[0] += sx
        pred_shift[1] += sy
        steps = abs(f - last) * 25.0 / fps  # elapsed 1/25 s units since the last match
        pred = (pos[0] + pred_shift[0] + vel[0] * steps, pos[1] + pred_shift[1] + vel[1] * steps)
        gate = BASE_GATE + GATE_PER_STEP * (steps if not seen else steps - 1) + 0.5 * math.hypot(*vel)
        near = sorted(
            ((dist(centre(c), pred) - 15.0 * c[4], c) for c in cands.get(f, []) if c[4] >= MIN_CONF
             and dist(centre(c), pred) <= gate),
            key=lambda t: t[0],
        )  # fmt: skip
        # two plausible candidates close in score: this method cannot say which, so it stays silent
        hit = near[0][1] if near and (len(near) == 1 or near[1][0] - near[0][0] > 10.0) else None
        out.append((f, hit))
        if hit is None:
            if steps > MAX_MISS_S * 25.0:
                break
            continue
        c = centre(hit)
        vel = ((c[0] - pos[0] - pred_shift[0]) / steps, (c[1] - pos[1] - pred_shift[1]) / steps)
        pos, last, seen, pred_shift = c, f, True, [0.0, 0.0]
    return out


def accept(anchor_box, linked: list[tuple[int, list | None]], sam: dict[int, list | None], labels: ClipLabels,
           *, anchor: int, fps: float) -> list[dict]:
    """Frames of one direction where A and B agree, up to the first disagreement. ``labels`` are what people say
    *now*, which may be more than when the clip was tracked: the direction also ends at any other human ball or
    no-ball frame.

    ``sam[f]`` is ``[cx, cy, mask area]`` or None (SAM2 says the ball is not visible)."""
    out, last_agree = [], anchor
    area = max(anchor_box[2] * anchor_box[3], 64.0)
    known = labels.known - {anchor}
    for f, cand in linked:
        if any(min(anchor, f) <= g <= max(anchor, f) for g in known):
            break
        if abs(f - last_agree) / fps > MAX_MISS_S + 1e-6:
            break
        b = sam.get(f)
        if cand is None or b is None:
            continue
        if b[2] > MAX_AREA_RATIO * area:
            break
        d = dist(centre(cand), b[:2])
        if d > DISAGREE_PX:
            break
        if d > max(AGREE_PX, 0.6 * max(cand[2], cand[3])):
            continue
        if any(dist(centre(cand), centre(x)) <= FORBID_PX for x in labels.forbidden.get(f, [])):
            break
        last_agree = f
        out.append({"frame": f, "box": cand[:4], "det_conf": cand[4], "agree_px": round(d, 2), "anchor": anchor})
    return out


def merge(hits: list[dict], labels: ClipLabels) -> list[dict]:
    """One label per frame over every anchor's two directions. Tracks that put the ball in different places drop the
    frame; frames a person already labelled are left out."""
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for h in hits:
        by_frame[h["frame"]].append(h)
    out = []
    for f, hs in sorted(by_frame.items()):
        if f in labels.known:
            continue
        if any(dist(centre(hs[0]["box"]), centre(h["box"])) > AGREE_PX * 1.5 for h in hs[1:]):
            continue
        out.append(min(hs, key=lambda h: abs(h["frame"] - h["anchor"])))
    return out


def distinct_frames(auto: dict[int, list], human: dict[int, list], fps: float) -> set[int]:
    """The automatic frames (``{frame: box}``) that add a picture: compared with every human label and every frame
    already counted, at least :data:`DISTINCT_S` away, and either at least :data:`STILL_S` away or with the ball
    :data:`MOVED_PX` or more elsewhere on screen (a resting ball under a still camera counts once a second)."""
    counted = dict(human)
    kept: set[int] = set()
    for f in sorted(auto):
        c = centre(auto[f])
        if any(abs(f - g) / fps < DISTINCT_S - 1e-6
               or (abs(f - g) / fps < STILL_S - 1e-6 and dist(c, centre(box)) < MOVED_PX)
               for g, box in counted.items()):  # fmt: skip
            continue
        counted[f] = auto[f]
        kept.add(f)
    return kept
