"""What people have said about the ball in the training clips: the one reader of hand marks and Ball Check verdicts.

Used by the auto-label propagation (``ball_mining.propagate``) and the ball detector's training frames
(``ball_detector.human``), so both train on, and keep away from, the same boxes. It reads files only and applies
no split rule: each caller refuses evaluation clips itself.

Conflicts follow the feature store (``feature_store.ball_checks``):

* per Ball Check card ``(source, frame, box_index)`` the last line wins and ``verdict: null`` retracts it;
* between cards on the same spot of a frame the later verdict (``ts``) wins, so a correction replaces what it
  corrects and a later "not ball" rejects an earlier confirmation, and the other way round;
* a verdict is newer than a hand mark, except that "not ball" on a raw detector candidate (``source: cand``) never
  rejects a box a person drew: the question was about another box;
* a later "unsure" or "box off" withdraws an earlier confirmation from a card, not a hand mark.

Boxes are ``[x, y, w, h]`` pixels at 1920x1080.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from footy_track.ball_mining.clips import read_live_verdicts
from footy_track.ball_mining.traindata import ClipResolver
from footy_track.clip_id import canonical_clip_id

WIDTH, HEIGHT = 1920, 1080
#: Marks directories holding training labels (eval, panel, held-out and backup directories are never read).
MARK_DIRS = ("ball_gt_marks", "ball_gt_marks_ball_train_v1", "ball_gt_marks_ball_mining_train")
HUMAN_TAGS = frozenset({"labeller", "human_checked"})
BALL_TAGS = frozenset({"ball", "in_play_ball"})
#: Where the videos of labelled clips live under the data root.
CLIP_DIRS = ("ball_train/clips", "eval_clips_kf10", "ballcheck_clips_kf10", "clips", "ballcheck_clips")
SAME_PX = 15.0  # box centres closer than this are the same spot


@dataclass
class FrameLabels:
    stem: str  # file stem the labels were first found under
    source: str  # marks directory of the first label, ``/checks`` when it is a verdict
    balls: list[list[float]] = field(default_factory=list)  # confirmed, oldest first
    rejected: list[list[float]] = field(default_factory=list)  # "not ball"
    no_ball: bool = False
    not_broadcast: bool = False
    drawn: list[list[float]] = field(default_factory=list)  # the hand-marked boxes among what was said


def px(box: dict) -> list[float]:
    return [box["x"] * WIDTH, box["y"] * HEIGHT, box["w"] * WIDTH, box["h"] * HEIGHT]


def centre(box) -> tuple[float, float]:
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def same_spot(a, b) -> bool:
    (ax, ay), (bx, by) = centre(a), centre(b)
    return math.hypot(ax - bx, ay - by) <= SAME_PX


def _away(boxes: list, box) -> list:
    return [b for b in boxes if not same_spot(b, box)]


def _apply(rec: FrameLabels, verdict: dict) -> None:
    answer = verdict.get("verdict")
    original = verdict.get("bbox")
    raw = verdict.get("corrected_bbox") if answer == "corrected" else original
    if not raw:
        return
    box = px(raw)
    if answer in ("ball", "corrected"):
        rec.balls = _away(rec.balls, box)
        if answer == "corrected" and original:
            rec.balls = _away(rec.balls, px(original))
        rec.balls.append(box)
        rec.rejected = _away(rec.rejected, box)
    elif answer == "not_ball":
        if verdict.get("source") == "cand" and any(same_spot(box, d) for d in rec.drawn):
            return
        rec.balls = _away(rec.balls, box)
        rec.rejected = [*_away(rec.rejected, box), box]
    elif answer in ("unsure", "box_off"):
        rec.balls = [b for b in rec.balls if b in rec.drawn or not same_spot(b, box)]


def read(data_root: Path) -> dict[tuple[str, int], FrameLabels]:
    """``{(canonical clip, frame): FrameLabels}`` over every training marks directory. Player-only rows say nothing
    about the ball and are ignored."""
    out: dict[tuple[str, int], FrameLabels] = {}
    verdicts: list[tuple[float, str, dict]] = []

    def entry(clip: str, frame: int, source: str) -> FrameLabels:
        return out.setdefault((canonical_clip_id(clip), int(frame)), FrameLabels(clip, source))

    for name in MARK_DIRS:
        root = data_root / name
        for path in sorted(root.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                tags = set(row.get("tags") or [])
                box = row.get("bbox")
                if box and tags & BALL_TAGS and tags & HUMAN_TAGS:
                    rec = entry(path.stem, row["frame_index"], name)
                    rec.balls = [*_away(rec.balls, px(box)), px(box)]
                    rec.drawn.append(px(box))
                elif not box and tags & {"no_ball", "not_broadcast"}:
                    rec = entry(path.stem, row["frame_index"], name)
                    rec.no_ball |= "no_ball" in tags
                    rec.not_broadcast |= "not_broadcast" in tags
        verdicts += [(float(v.get("ts") or 0.0), name, v) for v in read_live_verdicts(root)]
    for _, name, verdict in sorted(verdicts, key=lambda v: v[0]):
        _apply(entry(verdict["clip"], verdict["frame_index"], name + "/checks"), verdict)
    return out


def clip_resolver(data_root: Path) -> ClipResolver:
    """Finds a clip's video by any of its names (``arsenal_mancity_seg047`` -> ``arsenal_mancity_20250925_seg047``)."""
    return ClipResolver([data_root / d for d in CLIP_DIRS] + sorted(data_root.glob("*/split_video_broadcast_frames")))
