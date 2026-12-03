"""Track-labelling windows' side of ``ingest_all`` (registry entries marked ``"ingest": "track_eval"``).

Same shape as the ball evaluation panel (``ingest_panel``): a frame of a stored window (``ball_eval.track_windows``)
is owned by the track dataset (rows of other marks dirs on it are dropped), only window frames are read from the track
marks dir, and every window frame gets a ``track_frame`` row, labelled or not. That row is what makes the item a
track item (``payload.track``, contract in ``datasets/track_eval.py``), which pooled metrics leave out.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from footy_track.ball_eval import player_regime as R  # noqa: N812
from footy_track.ball_eval import track_windows as W  # noqa: N812
from footy_track.feature_store.store import FeatureStore
from footy_track.labeller.constants import PLAYERS_COMPLETE_TAG

#: ``track_frame`` columns, in table order
COLUMNS = (
    "game_id", "frame_index", "track_set", "match_key", "window_id", "pi_window", "n_windows", "n_frames",
    "width", "height", "players_complete", "prefill",
)  # fmt: skip


@dataclass
class TrackPlan:
    #: ``{clip: window frames}``
    frames: dict[str, set[int]] = field(default_factory=dict)
    #: ``{clip: the track sidecar's lines on window frames}``
    lines: dict[str, list[str]] = field(default_factory=dict)
    rows: list[tuple] = field(default_factory=list)
    #: sets read (their old ``track_frame`` rows are replaced)
    sets: list[str] = field(default_factory=list)
    unsampled_frames: int = 0
    warnings: list[str] = field(default_factory=list)


def _lines_on(path: Path, frames: set[int]) -> tuple[list[str], set[int], set[int]]:
    """``(lines on window frames, frames carrying players_complete, other frames seen)``."""
    lines, complete, other = [], set(), set()
    for line in path.read_text().splitlines():
        try:
            d = json.loads(line)
            f = int(d["frame_index"])
        except (ValueError, KeyError, TypeError):
            continue
        if f not in frames:
            other.add(f)
            continue
        lines.append(line)
        if PLAYERS_COMPLETE_TAG in (d.get("tags") or []):
            complete.add(f)
    return lines, complete, other


def _add_set(plan: TrackPlan, docs: list[dict], marks: Path) -> None:
    sampled: dict[str, set[int]] = {}
    for doc in docs:
        W.require_heldout(doc["match"], {w["clip"] for w in doc["windows"]})
        for w in doc["windows"]:
            frames = set(W.frames_of(w))
            if both := sampled.get(w["clip"], set()) & frames:
                raise W.TrackWindowError(
                    f"{w['clip']}: frames {sorted(both)[:5]} are in two track windows"
                )
            sampled.setdefault(w["clip"], set()).update(frames)
    complete: dict[str, set[int]] = {}
    for clip, frames in sampled.items():
        if plan.frames.get(clip, set()) & frames:
            raise W.TrackWindowError(f"{clip}: frames are in windows of two track sets")
        plan.frames.setdefault(clip, set()).update(frames)
        if (path := marks / f"{clip}.jsonl").is_file():
            plan.lines[clip], complete[clip], other = _lines_on(path, frames)
            plan.unsampled_frames += len(other)
    for doc in docs:
        for w in doc["windows"]:
            clip, frames = w["clip"], W.frames_of(w)
            prefill = w.get("prefill") or R.SHOWN
            if prefill == R.BLIND and R.has_machine_boxes(
                plan.lines.get(clip, []), set(frames)
            ):
                plan.warnings.append(
                    f"track {doc['match']}: window {w['window_id']} is recorded blind but holds machine player boxes; "
                    "counted as shown"
                )
                prefill = R.SHOWN
            plan.rows.extend(
                (clip, f, doc["set"], doc["match"], w["window_id"], float(w["pi_window"]), int(doc["n_windows"]),
                 len(frames), int(w["width"]), int(w["height"]), f in complete.get(clip, set()), prefill)
                for f in frames
            )  # fmt: skip


def load_plan(specs: dict[str, dict]) -> TrackPlan:
    """Read every ``"ingest": "track_eval"`` entry of the registry's ``datasets``. Writes nothing."""
    plan = TrackPlan()
    for name, spec in specs.items():
        if spec.get("ingest") != W.INGEST_MODE:
            continue
        marks = Path(spec.get("marks_dir") or "")
        vdir = Path(spec.get("clips_dir") or "").parent
        if vdir.parent.name != W.DIRNAME:
            raise W.TrackWindowError(
                f"dataset {name!r} is marked {W.INGEST_MODE!r} but its clips_dir is not <root>/{W.DIRNAME}/<set>/clips"
            )
        docs = [W.read_doc(p) for p in sorted(vdir.glob("*.json"))]
        if not (spec.get("marks_dir") and marks.is_dir() and docs):
            plan.warnings.append(
                f"track set {name!r}: no marks dir or no window files; not ingested"
            )
            continue
        _add_set(plan, docs, marks)
        plan.sets.append(vdir.name)
    return plan


def write_rows(store: FeatureStore, plan: TrackPlan) -> None:
    """Replace the ``track_frame`` rows of the sets in ``plan``. Sets not read keep theirs."""
    conn = store._conn  # noqa: SLF001
    with store.transaction():
        for track_set in plan.sets:
            conn.execute("DELETE FROM track_frame WHERE track_set = ?", [track_set])
        if plan.rows:
            marks = ",".join("?" * len(COLUMNS))
            conn.executemany(
                f"INSERT INTO track_frame ({','.join(COLUMNS)}) VALUES ({marks})",
                plan.rows,
            )  # noqa: S608
