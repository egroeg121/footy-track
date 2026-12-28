"""Frames with human ball labels: hand marks and Ball Check verdicts (read by ``footy_track.ball_labels``) and the
already built ``ball_v4`` dataset."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from footy_track import ball_labels
from footy_track.ball_detector.items import HEIGHT, TRAIN, WIDTH, Item, role_for


def _same(a: list[float], b: list[float]) -> bool:
    return ball_labels.same_spot(a, b)


def _add(boxes: list[list[float]], box: list[float]) -> None:
    if not any(_same(box, other) for other in boxes):
        boxes.append(box)


def clip_video(data_root: Path, stem: str) -> Path | None:
    return ball_labels.clip_resolver(data_root).find(stem)


def mark_items(data_root: Path) -> list[tuple[str, Item]]:
    """``[(clip file stem, item)]`` for every usable labelled frame; frames of held-out matches are dropped."""
    out = []
    for (_, frame), said in sorted(ball_labels.read(data_root).items()):
        role = role_for(said.stem)
        if role is None:
            continue
        known = bool(said.balls) or said.no_ball
        if not known and not said.rejected:
            continue
        out.append((said.stem, Item(said.stem, frame, role, said.source, said.balls, said.rejected, known)))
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


def sidecar_items(labels: Path, name: str) -> tuple[list[tuple[str, Item]], Counter]:
    """Another producer's labels in the labeller's sidecar form (``<clip>.jsonl`` rows of ``frame_index``, normalised
    ``bbox``, ``tags``), and what was left out. Training only: anything that is not a training clip is dropped."""
    out, skipped = [], Counter()
    for path in sorted(labels.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if role_for(path.stem) != TRAIN:
            skipped["rows of clips that are not for training"] += len(rows)
            continue
        balls: dict[int, list] = defaultdict(list)
        for row in rows:
            # ``distinct: false`` marks a near-duplicate of a neighbouring or already labelled frame
            if not row.get("distinct", True):
                skipped["near-duplicate rows"] += 1
            elif not (row.get("bbox") and set(row.get("tags") or []) & ball_labels.BALL_TAGS):
                skipped["rows without a ball box"] += 1
            else:
                _add(balls[row["frame_index"]], ball_labels.px(row["bbox"]))
        out += [(path.stem, Item(path.stem, f, TRAIN, f"external/{name}", b)) for f, b in sorted(balls.items())]
    return out, skipped
