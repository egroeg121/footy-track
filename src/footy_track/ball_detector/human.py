"""Frames with human ball labels: hand marks, Ball Check verdicts and the already built ``ball_v4`` dataset."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from footy_track.ball_detector.items import HEIGHT, TRAIN, WIDTH, Item, role_for
from footy_track.clip_id import canonical_clip_id

#: Marks directories that hold training labels. Eval, panel, held-out and backup directories are never listed.
MARK_DIRS = ("ball_gt_marks", "ball_gt_marks_ball_train_v1", "ball_gt_marks_ball_mining_train")
BALL_TAGS = {"ball", "in_play_ball"}
CLIP_DIRS = ("ball_train/clips", "eval_clips_kf10", "ballcheck_clips_kf10", "clips", "ballcheck_clips")


def px(box: dict) -> list[float]:
    return [box["x"] * WIDTH, box["y"] * HEIGHT, box["w"] * WIDTH, box["h"] * HEIGHT]


def _same(a: list[float], b: list[float]) -> bool:
    """Two boxes of one ball: centres closer than 12 px."""
    return abs((a[0] + a[2] / 2) - (b[0] + b[2] / 2)) < 12 and abs((a[1] + a[3] / 2) - (b[1] + b[3] / 2)) < 12


def _add(boxes: list[list[float]], box: list[float]) -> None:
    if not any(_same(box, other) for other in boxes):
        boxes.append(box)


def frame_labels(data_root: Path) -> dict[tuple[str, int], dict]:
    """``{(clip file stem, frame): {balls, negatives, no_ball, source}}`` over every training marks directory.

    A frame appears when it has a ball box, a "no ball" mark, or a rejected box. Player-only rows say nothing
    about the ball and are ignored.
    """
    out: dict[tuple[str, int], dict] = defaultdict(lambda: {"balls": [], "negatives": [], "no_ball": False, "source": ""})
    keys: dict[tuple[str, int], tuple[str, int]] = {}

    def entry(clip: str, frame: int, source: str) -> dict:
        key = keys.setdefault((canonical_clip_id(clip), frame), (clip, frame))
        rec = out[key]
        rec["source"] = rec["source"] or source
        return rec

    for name in MARK_DIRS:
        root = data_root / name
        for path in sorted(root.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                tags = set(row.get("tags") or [])
                box = row.get("bbox")
                if box and tags & BALL_TAGS and ("labeller" in tags or "human_checked" in tags):
                    _add(entry(path.stem, row["frame_index"], name)["balls"], px(box))
                elif not box and "no_ball" in tags:
                    entry(path.stem, row["frame_index"], name)["no_ball"] = True
        for path in sorted((root / "ball_checks").glob("*.jsonl")):
            latest: dict = {}
            for line in path.read_text().splitlines():
                row = json.loads(line)
                latest[(row["frame_index"], row.get("box_index"))] = row
            for row in latest.values():
                verdict = row.get("verdict")
                box = row.get("corrected_bbox") if verdict == "corrected" else row.get("bbox")
                if not box or verdict not in ("ball", "corrected", "not_ball"):
                    continue
                rec = entry(path.stem, row["frame_index"], name + "/checks")
                if verdict == "not_ball":
                    _add(rec["negatives"], px(box))
                else:
                    _add(rec["balls"], px(box))
    return dict(out)


def clip_video(data_root: Path, stem: str) -> Path | None:
    for name in CLIP_DIRS:
        path = data_root / name / f"{stem}.mp4"
        if path.exists():
            return path
    for path in data_root.glob(f"*/split_video_broadcast_frames/{stem}.mp4"):
        return path
    return None


def mark_items(data_root: Path) -> list[tuple[str, Item]]:
    """``[(clip file stem, item)]`` for every usable labelled frame; frames of held-out matches are dropped."""
    out = []
    for (stem, frame), rec in sorted(frame_labels(data_root).items()):
        role = role_for(stem)
        if role is None:
            continue
        negatives = [n for n in rec["negatives"] if not any(_same(n, b) for b in rec["balls"])]
        known = bool(rec["balls"]) or rec["no_ball"]
        if not known and not negatives:
            continue
        out.append((stem, Item(stem, frame, role, rec["source"], rec["balls"], negatives, known)))
    return out


def v4_items(dataset: Path) -> list[tuple[Path, Item]]:
    """``[(image path, item)]`` of ``ball_v4`` frames that carry a ball; roles are re-derived from today's splits."""
    out = []
    for line in (dataset / "provenance.jsonl").read_text().splitlines():
        row = json.loads(line)
        role = role_for(row["clip"])
        image = dataset / "images" / row["split"] / row["name"]
        label = dataset / "labels" / row["split"] / f"{Path(row['name']).stem}.txt"
        if role is None or not image.exists() or not label.exists():
            continue
        balls = []
        for text in label.read_text().split("\n"):
            if text.strip():
                _, cx, cy, w, h = map(float, text.split())
                balls.append([(cx - w / 2) * WIDTH, (cy - h / 2) * HEIGHT, w * WIDTH, h * HEIGHT])
        if balls:
            out.append((image, Item(row["clip"], int(row["frame"]), role, "ball_v4/" + row["source"], balls)))
    return out


def sidecar_items(data_root: Path, labels: Path, name: str) -> list[tuple[str, Item]]:
    """Another producer's labels in the labeller's sidecar form (``<clip>.jsonl`` rows of ``frame_index``, normalised
    ``bbox``, ``tags``). Training only: anything that is not a training clip is dropped."""
    out = []
    for path in sorted(labels.glob("*.jsonl")):
        if role_for(path.stem) != TRAIN:
            continue
        balls: dict[int, list] = defaultdict(list)
        for line in path.read_text().splitlines():
            row = json.loads(line)
            # ``distinct: false`` marks a near-duplicate of a neighbouring or already labelled frame
            if row.get("bbox") and row.get("distinct", True) and set(row.get("tags") or []) & BALL_TAGS:
                _add(balls[row["frame_index"]], px(row["bbox"]))
        out += [(path.stem, Item(path.stem, f, TRAIN, f"external/{name}", b)) for f, b in sorted(balls.items())]
    return out
