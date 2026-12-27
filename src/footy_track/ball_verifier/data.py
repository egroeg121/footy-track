"""What the verifier learns from: train-split labelled frames only.

``build_manifest`` runs where the labels and the split registers are. It writes one
entry per clip (video, match group, labelled frames, frame ranges to detect), and
refuses any clip whose :func:`footy_track.splits.split_of_name` is not TRAIN.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

from footy_track import splits
from footy_track.ball_eval.detection_replay import HUMAN, PROPAGATED, load_gt
from footy_track.clip_id import canonical_clip_id

CONTEXT = 30  # frames of detector context either side of a labelled frame
POS_PX = 8.0
IGNORE_PX = (
    30.0  # between POS_PX and this a candidate is neither: a loose box of the ball
)
#: Split ``train``, but the project's clean dense test clip: scored, never learned from.
NEVER_LEARN = ("arsenal_example",)


def match_group(clip: str) -> str:
    """Folds are by match; aliases of one fixture share a group."""
    m = re.sub(r"_seg\d+.*$", "", clip).lower()
    for key in ("mancity", "astonvilla", "bournemouth", "bournmouth"):
        if key in m and "-vs-" not in m:
            return "bournemouth" if key == "bournmouth" else key
    return m


def ranges(frames: list[int], context: int = CONTEXT) -> list[list[int]]:
    """Merged ``[first, last]`` spans covering every frame ± ``context``."""
    out: list[list[int]] = []
    for f in sorted(frames):
        a, b = max(0, f - context), f + context
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _videos(root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for sub in ("clips", "ball_train/clips", "eval_clips_kf10", "ballcheck_clips_kf10"):
        for p in sorted((root / sub).glob("*.mp4")):
            if p.exists():
                out.setdefault(canonical_clip_id(p.stem), p.resolve())
    return out


def _verdicts(folder: Path) -> dict[str, dict[int, dict[str, list]]]:
    """Ball Check answers: ``{clip: {frame: {"ball": [xy], "not_ball": [xy]}}}``."""
    out: dict = defaultdict(lambda: defaultdict(lambda: {"ball": [], "not_ball": []}))
    for path in sorted(folder.glob("*.jsonl")):
        latest = {}
        for line in path.read_text().splitlines():
            d = json.loads(line)
            latest[(d["frame_index"], d["box_index"])] = d
        for d in latest.values():
            v = d.get("verdict")
            b = d.get("corrected_bbox") or d.get("bbox")
            if v not in ("ball", "corrected", "not_ball") or not b:
                continue
            kind = "not_ball" if v == "not_ball" else "ball"
            xy = [b["x"] + b["w"] / 2, b["y"] + b["h"] / 2]
            out[canonical_clip_id(d["clip"])][int(d["frame_index"])][kind].append(xy)
    return out


def build_manifest(root: Path, gt_dirs: list[str]) -> dict:
    videos = _videos(root)
    clips: dict[str, dict] = {}

    def entry(clip: str) -> dict | None:
        if clip not in clips:
            if splits.split_of_name(clip) != splits.TRAIN or clip not in videos:
                return None
            clips[clip] = {
                "video": str(videos[clip]),
                "group": match_group(clip),
                "learn": clip not in NEVER_LEARN,
                "frames": {},
            }
        return clips[clip]

    def label(e: dict, f: int) -> dict:
        return e["frames"].setdefault(
            str(f), {"ball": [], "not_ball": [], "full": False}
        )

    for name in gt_dirs:
        for clip, gt in load_gt(root / name).items():
            ball, no_ball = gt.scored((HUMAN, PROPAGATED))
            if not (ball or no_ball) or (e := entry(clip)) is None:
                continue
            for f, marks in ball.items():
                lab = label(e, f)
                lab["ball"] += [list(m) for m in marks]
                lab["full"] = True  # every other candidate of the frame is not the ball
            for f in no_ball:
                label(e, f)["full"] = True
    for clip, frames in _verdicts(root / "ball_gt_marks" / "ball_checks").items():
        if (e := entry(clip)) is None:
            continue
        for f, v in frames.items():
            lab = label(e, f)
            lab["ball"] += v["ball"]
            lab["not_ball"] += v["not_ball"]
    for e in clips.values():
        e["ranges"] = ranges([int(f) for f in e["frames"]])
        e["dense"] = len(e["frames"]) >= 40
    return {"gt_dirs": gt_dirs, "clips": clips}


def candidate_label(
    centre: tuple[float, float], lab: dict, size: tuple[int, int], box_px: float
) -> int:
    """1 ball, 0 not the ball, -1 unknown or too close to call."""
    w, h = size

    def near(points, r) -> bool:
        return any(
            math.hypot((centre[0] - x) * w, (centre[1] - y) * h) <= r for x, y in points
        )

    pos = max(POS_PX, 0.6 * box_px)
    if near(lab["ball"], pos):
        return 1
    if near(lab["not_ball"], pos):
        return 0
    if near(lab["ball"], IGNORE_PX):
        return -1
    return 0 if lab["full"] else -1
