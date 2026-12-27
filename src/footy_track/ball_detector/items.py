"""The one record every ball-detector data source produces, and the leakage guard every writer and reader runs.

A frame is stored once at 1920x1080 (``frames/<id>.jpg``); boxes are ``[x, y, w, h]`` in those pixels.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from footy_track import splits
from footy_track.clip_id import canonical_clip_id

WIDTH, HEIGHT = 1920, 1080
TRAIN, VAL = "train", "val"
#: One train-split clip in this many is held back from training to pick the model (unbiased 2026-27 frames).
HOLDBACK_MODULUS = 4


#: Label sources that can be switched on and off when tiles are built.
HUMAN, HAND_SAMPLED, V11, PSEUDO, EXTERNAL = "human", "hand_sampled", "v11", "pseudo", "external"
FAMILIES = (HUMAN, HAND_SAMPLED, V11, PSEUDO, EXTERNAL)


def family(source: str) -> str:
    """The switch an item's provenance string belongs to."""
    if source.startswith("external"):
        return EXTERNAL
    if source.startswith("pseudo"):
        return PSEUDO
    if source.startswith("ball_v4/v11"):
        return V11
    if "ball_train_v1" in source:
        return HAND_SAMPLED
    return HUMAN


class LeakageError(ValueError):
    """An item would put evaluation footage into training or validation."""


@dataclass
class Item:
    clip: str
    frame: int
    role: str  # TRAIN or VAL
    source: str
    balls: list[list[float]] = field(default_factory=list)
    negatives: list[list[float]] = field(default_factory=list)  # boxes a human or the track rejected
    full_known: bool = True  # False: only the neighbourhood of ``negatives`` is known to hold no ball

    @property
    def id(self) -> str:
        return f"{canonical_clip_id(self.clip).replace(' ', '_')}__{self.frame:06d}"


def held_back(clip: str) -> bool:
    """A train clip reserved for validation. Salted, so it is independent of the eval-in-match hash."""
    digest = hashlib.sha1(f"ball-val:{canonical_clip_id(clip)}".encode()).hexdigest()  # noqa: S324
    return int(digest, 16) % HOLDBACK_MODULUS == 0


def check(clip: str, role: str) -> None:
    """Raise :class:`LeakageError` unless ``clip`` may be used in ``role``.

    Training takes only ``train``-split clips that are not held back; validation takes held-back train clips and
    in-match eval clips. A held-out match is never allowed in either.
    """
    split = splits.split_of_name(clip)
    if split == splits.EVAL_HELDOUT:
        raise LeakageError(f"{clip}: held-out match")
    if role == TRAIN:
        if split != splits.TRAIN:
            raise LeakageError(f"{clip}: split {split} must not be trained on")
        if held_back(clip):
            raise LeakageError(f"{clip}: held back for validation")
    elif role == VAL:
        if split == splits.TRAIN and not held_back(clip):
            raise LeakageError(f"{clip}: a training clip cannot validate")
    else:
        raise LeakageError(f"unknown role {role!r}")


def role_for(clip: str) -> str | None:
    """The only role ``clip`` may have, or ``None`` (held-out match)."""
    split = splits.split_of_name(clip)
    if split == splits.EVAL_HELDOUT:
        return None
    if split == splits.TRAIN:
        return VAL if held_back(clip) else TRAIN
    return VAL


def write(path: Path, items: Iterable[Item]) -> int:
    rows = list(items)
    for it in rows:
        check(it.clip, it.role)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(it)) + "\n" for it in rows))
    return len(rows)


def read(path: Path) -> list[Item]:
    rows = [Item(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
    for it in rows:
        check(it.clip, it.role)
    return rows
