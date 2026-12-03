"""The player-labelling blind control of the eval panel: which windows get NO pre-filled player boxes.

``panel_players prefill`` draws a seeded share (:data:`BLIND_FRAC`) of a panel's windows that is never pre-filled, so
the effect of anchoring on the machine boxes can be measured (design: ``docs/design/ball_sampling.md`` 2.2.2). The draw
is **stored**, once, in ``<panel dir>/player_prefill/<match>.json`` and never redrawn: after labelling, an accepted
machine box and a hand box look alike, so the sidecars cannot say afterwards how a window was labelled. The draw has
its own seed, independent of the ball pass's blind windows (``panel.blind_windows``).

A window is ``blind`` only if the record says so. No record (everything pre-filled before the control existed) means
``shown``. A match that already carries traces of a pre-fill when the record is made is recorded all ``shown``, and a
window that already holds a machine player box is never recorded ``blind``.

The record sits in a sub-directory so code that lists the panel dir's ``*.json`` as panels does not see it.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable
from hashlib import sha1
from pathlib import Path

from footy_track.ball_eval import panel as P  # noqa: N812
from footy_track.labeller.constants import (
    PLAYER_LABELS,
    PROV_LABELLER,
    PROVENANCE_TAGS,
    SUGGEST_MARKER_TAG,
)

SCHEMA = "panel-player-prefill/v1"
DIRNAME = "player_prefill"
#: share of a panel's windows that get no pre-filled player boxes
BLIND_FRAC = 0.25
BLIND = "blind"
SHOWN = "shown"
#: marker tag of a row written by ``panel_players prefill``
PREFILL_TAG = "prefill:rtdetr"


def record_path(match: str, version: str = P.PANEL_VERSION, root: Path | None = None) -> Path:
    return P.panel_dir(version, root) / DIRNAME / f"{match}.json"


def seed(version: str, match: str) -> int:
    return int(sha1(f"player-prefill:{version}:{match}".encode()).hexdigest()[:15], 16)  # noqa: S324 (not security)


def draw(doc: dict, blind_frac: float = BLIND_FRAC) -> set[str]:
    """Window ids of the blind control: ``round(blind_frac * n)`` windows of the panel document ``doc``."""
    ids = [w["window_id"] for w in doc["windows"]]
    n = round(blind_frac * len(ids))  # 0 switches the control off
    rng = random.Random(seed(doc["panel_version"], doc["match"]))
    return {ids[i] for i in rng.sample(range(len(ids)), n)}


def blind_position(index: int, blind_frac: float = BLIND_FRAC) -> bool:
    """Whether the ``index``-th entry (0-based) of a RANDOMLY ORDERED, growing sample is blind: the positions are
    fixed (at 25 %: 1, 5, 9, ...), so growth never changes an earlier draw, ``n`` entries hold ``round(frac * n)``
    blind ones (halves round up: one of a 2-window pilot) and the random order makes the choice random."""
    return math.floor((index + 1) * blind_frac + 0.5) > math.floor(index * blind_frac + 0.5)


def _player_rows(lines: Iterable[str], frames: set[int]):
    """Tags of every player-class box line on ``frames``."""
    for line in lines:
        try:
            d = json.loads(line)
            frame, tags = int(d["frame_index"]), d.get("tags") or []
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if frame in frames and d.get("bbox") is not None and any(t in PLAYER_LABELS for t in tags):
            yield tags


def has_machine_boxes(lines: Iterable[str], frames: set[int]) -> bool:
    """Whether ``frames`` hold a player box a machine made: untouched, or accepted from a proposal."""
    return any(
        SUGGEST_MARKER_TAG in tags or any(t in PROVENANCE_TAGS and t != PROV_LABELLER for t in tags)
        for tags in _player_rows(lines, frames)
    )


def has_prefill_trace(lines: Iterable[str], frames: set[int]) -> bool:
    """Whether a pre-fill has run on ``frames`` before: its own rows, or accepted proposals."""
    return any(PREFILL_TAG in tags or SUGGEST_MARKER_TAG in tags for tags in _player_rows(lines, frames))


def read(match: str, version: str = P.PANEL_VERSION, root: Path | None = None) -> dict | None:
    path = record_path(match, version, root)
    if not path.is_file():
        return None
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise P.PanelError(f"{path}: not a {SCHEMA} document")
    return doc


def window_regimes(match: str, version: str = P.PANEL_VERSION, root: Path | None = None) -> dict[str, str]:
    """``{window_id: blind | shown}`` of the stored record; empty when there is none (= all ``shown``)."""
    doc = read(match, version, root)
    return dict(doc["windows"]) if doc else {}


def ensure(
    doc: dict, marks_dir: Path, *, root: Path | None = None, blind_frac: float = BLIND_FRAC
) -> dict:
    """The record of panel ``doc``, created (once) from the draw and the state of its sidecars when missing."""
    if not 0.0 <= blind_frac <= 1.0:
        raise P.PanelError(f"blind fraction {blind_frac} is not within 0..1")
    match, version = doc["match"], doc["panel_version"]
    if old := read(match, version, root):
        return old
    lines: dict[str, list[str]] = {}
    for w in doc["windows"]:
        path = Path(marks_dir) / f"{w['clip']}.jsonl"
        lines.setdefault(w["clip"], path.read_text().splitlines() if path.is_file() else [])
    legacy = any(has_prefill_trace(lines[w["clip"]], set(w["frames"])) for w in doc["windows"])
    blind = set() if legacy else draw(doc, blind_frac)
    record = {
        "schema": SCHEMA,
        "panel_version": version,
        "match": match,
        "created_at": P.now_iso(),
        "code_sha": P.code_sha(),
        "seed": seed(version, match),
        "blind_frac": blind_frac,
        "prefilled_before_control": legacy,
        "windows": {
            w["window_id"]: BLIND
            if w["window_id"] in blind and not has_machine_boxes(lines[w["clip"]], set(w["frames"]))
            else SHOWN
            for w in doc["windows"]
        },
    }
    P._atomic_write(record_path(match, version, root), record, exclusive=True)  # noqa: SLF001
    return read(match, version, root)
