"""Window-scoped player track ids in the GT sidecar: the one definition every reader and writer shares.

A sidecar box line may carry an optional ``"track_id": int >= 1`` next to ``frame_index`` / ``bbox`` / ``tags``. It
is only meaningful on :data:`ID_LABELS` boxes and is scoped to one ``track_label`` window (contract:
``datasets/track_eval.py``). A frame is **done** when it is ``not_broadcast``, or carries ``players_complete``, has
no unconfirmed machine player box and every player / referee box has an id used once on the frame.

Used by the sidecar reader / writer (``session.py``), the ``track_label`` page API (``track_label.py``), job progress
(``jobs.py``) and ingest.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable

from pydantic import Field

from footy_track.labeller.constants import (
    NOT_BROADCAST_TAG,
    PLAYER_LABELS,
    PLAYERS_COMPLETE_TAG,
    PROV_LABELLER,
    PROVENANCE_TAGS,
)
from footy_track.schema import ObjectDetection

#: labels whose boxes carry a track id; the other player-class labels are ignore regions
ID_LABELS = ("player", "referee")
CHECKED_TAG = "human_checked"


class TrackedBox(ObjectDetection):
    """A labeller timeline box that has a track id. Boxes without one stay plain ``ObjectDetection``."""

    track_id: int = Field(..., ge=1)


def valid_id(value: object) -> int | None:
    """``value`` as a track id, else ``None``."""
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 1
        else None
    )


def line_id(record: dict, label: str) -> int | None:
    """The track id of a parsed sidecar line, if its label can have one."""
    return valid_id(record.get("track_id")) if label in ID_LABELS else None


def with_id(box: ObjectDetection, track_id: int | None) -> ObjectDetection:
    """``box`` carrying ``track_id`` (or none: no id given, or a label that cannot have one)."""
    fields = {k: getattr(box, k) for k in ObjectDetection.model_fields}
    tid = valid_id(track_id) if box.label in ID_LABELS else None
    return (
        ObjectDetection(**fields) if tid is None else TrackedBox(**fields, track_id=tid)
    )


def id_of(box: ObjectDetection) -> int | None:
    return getattr(box, "track_id", None)


def confirmed(provenance: str, markers: Collection[str] = ()) -> bool:
    """A human drew or confirmed the box (ingest tiers 1 and 2)."""
    return provenance == PROV_LABELLER or CHECKED_TAG in markers


def id_problems(boxes: Iterable[tuple[str, int | None]]) -> list[str]:
    """What is wrong with the ids of one frame's ``(label, track_id)`` boxes."""
    missing, seen, twice = 0, set(), set()
    for label, tid in boxes:
        if label not in ID_LABELS:
            continue
        if valid_id(tid) is None:
            missing += 1
        elif tid in seen:
            twice.add(tid)
        else:
            seen.add(tid)
    out = [f"{missing} player/referee box(es) without an id"] if missing else []
    return out + [f"id {t} used twice" for t in sorted(twice)]


# --------------------------------------------------------------------------------------------
# sidecar lines
# --------------------------------------------------------------------------------------------
def _parse(line: str) -> tuple[int, dict] | None:
    try:
        d = json.loads(line)
        return int(d["frame_index"]), d
    except (ValueError, KeyError, TypeError):
        return None


def _player_label(d: dict) -> str | None:
    return next((t for t in d.get("tags") or [] if t in PLAYER_LABELS), None)


def _owned(d: dict) -> bool:
    """A line the track page rewrites: a player-class box or a player / not-broadcast frame marker."""
    tags = d.get("tags") or []
    if PLAYERS_COMPLETE_TAG in tags or NOT_BROADCAST_TAG in tags:
        return True
    return d.get("bbox") is not None and _player_label(d) is not None


def empty_frame() -> dict:
    return {"boxes": [], "complete": False, "not_broadcast": False}


def parse_frames(
    lines: Iterable[str], frames: Collection[int] | None = None
) -> dict[int, dict]:
    """``{frame: {boxes, complete, not_broadcast}}`` of the player side of a sidecar (``frames`` restricts)."""
    out: dict[int, dict] = {}
    for line in lines:
        parsed = _parse(line)
        if (
            parsed is None
            or (frames is not None and parsed[0] not in frames)
            or not _owned(parsed[1])
        ):
            continue
        frame, d = parsed
        tags = d.get("tags") or []
        state = out.setdefault(frame, empty_frame())
        if PLAYERS_COMPLETE_TAG in tags:
            state["complete"] = True
        elif NOT_BROADCAST_TAG in tags:
            state["not_broadcast"] = True
        else:
            label = _player_label(d)
            prov = next((t for t in tags if t in PROVENANCE_TAGS), PROV_LABELLER)
            bbox = d["bbox"]
            xywh = [bbox[k] for k in "xywh"] if isinstance(bbox, dict) else bbox
            state["boxes"].append(
                {
                    "label": label,
                    **dict(zip("xywh", (float(v) for v in xywh), strict=True)),
                    "track_id": line_id(d, label),
                    "provenance": prov,
                    "markers": [t for t in tags if t not in (label, prov)],
                }
            )
    return out


def frame_problems(state: dict) -> list[str]:
    """Why a frame that has the completion marker does not count (empty: it is fine)."""
    boxes = state["boxes"]
    n = sum(1 for b in boxes if not confirmed(b["provenance"], b["markers"]))
    out = [f"{n} unconfirmed box(es)"] if n else []
    return out + id_problems((b["label"], b["track_id"]) for b in boxes)


def frame_done(state: dict | None) -> bool:
    if state is None:
        return False
    return state["not_broadcast"] or (state["complete"] and not frame_problems(state))


def _box_line(frame: int, box: dict) -> str:
    x, y = max(0.0, min(1.0, float(box["x"]))), max(0.0, min(1.0, float(box["y"])))
    w, h = (
        max(0.0, min(1.0 - x, float(box["w"]))),
        max(0.0, min(1.0 - y, float(box["h"]))),
    )
    out = {
        "frame_index": frame,
        "bbox": {"x": x, "y": y, "w": w, "h": h},
        "center": {"x": x + w / 2, "y": y + h / 2},
        "tags": [box["label"], box["provenance"], *box["markers"]],
    }
    tid = line_id({"track_id": box.get("track_id")}, box["label"])
    if tid is not None:
        out["track_id"] = tid
    return json.dumps(out)


def _marker_line(frame: int, tag: str) -> str:
    return json.dumps(
        {"frame_index": frame, "bbox": None, "center": None, "tags": [tag]}
    )


def frame_lines(frame: int, state: dict) -> list[str]:
    if state[
        "not_broadcast"
    ]:  # a not_broadcast frame holds no boxes (same rule as the labeller's flush)
        return [_marker_line(frame, NOT_BROADCAST_TAG)]
    marker = [_marker_line(frame, PLAYERS_COMPLETE_TAG)] if state["complete"] else []
    return marker + [_box_line(frame, b) for b in state["boxes"]]


def rewrite_frames(lines: list[str], updates: dict[int, dict]) -> list[str]:
    """``lines`` with the player side of every frame in ``updates`` replaced. Every other line (ball boxes,
    ``no_ball``, other frames, unparseable lines) is kept unchanged and in order."""
    kept = []
    for line in lines:
        parsed = _parse(line)
        if parsed is None or parsed[0] not in updates or not _owned(parsed[1]):
            kept.append(line)
    return kept + [ln for f in sorted(updates) for ln in frame_lines(f, updates[f])]


def revision(lines: Iterable[str], frames: Collection[int]) -> str:
    """Change marker of the player side of ``frames``: independent of line order."""
    mine = sorted(
        line.strip()
        for line in lines
        if (p := _parse(line)) is not None and p[0] in frames and _owned(p[1])
    )
    return hashlib.sha256("\n".join(mine).encode()).hexdigest()[:16]
