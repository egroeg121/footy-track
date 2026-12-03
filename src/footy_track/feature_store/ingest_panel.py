"""The ball evaluation panel's side of ``ingest_all`` (registry entries marked ``"ingest": "eval_panel"``).

The panel (``ball_eval.panel``) is a probability sample of frames from **heldout** matches. Its blind labels join the
``tracking`` data, but must stay apart from hand-picked labels, so:

* a *sampled* frame (a frame of a panel window) is owned by the panel: only the panel sidecar's rows are ingested for
  it, rows of other marks dirs on that frame are dropped (their other frames are untouched);
* only sampled frames are read from the panel marks dir: QA cards (the ``__b`` alias clips: repeats and gold) and stray
  frames never reach the store;
* every sampled frame, labelled or not, gets a ``panel_frame`` row with its sampling metadata, keyed by
  ``(game_id, frame_index)``. That row is what makes an item a panel item;
* ``player_prefill`` says whether a window's player boxes were pre-filled (``shown``) or labelled from scratch
  (``blind``, the control of ``ball_eval.player_regime``); a recorded blind window holding machine boxes is ``shown``;
* a panel match or clip that the split authority does not call heldout aborts the ingest before anything is written.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from footy_track import splits
from footy_track.ball_eval import panel as P  # noqa: N812
from footy_track.ball_eval import panel_score as PS  # noqa: N812
from footy_track.ball_eval import player_regime as R  # noqa: N812
from footy_track.feature_store.store import FeatureStore
from footy_track.labeller.constants import PLAYERS_COMPLETE_TAG

#: value of a labeller-registry entry's ``"ingest"`` key that selects this mode
INGEST_MODE = P.INGEST_EVAL_PANEL

#: ``panel_frame`` columns, in table order
COLUMNS = (
    "game_id", "frame_index", "panel", "match_key", "window_id", "pi_window", "pi_frame", "n_windows",
    "n_windows_total", "width", "height", "suggest", "labelled", "players_complete", "accepted_suggestion",
    "player_prefill",
)  # fmt: skip


@dataclass
class PanelPlan:
    """Everything the panel datasets of the registry contribute to one ingest run."""

    #: ``{clip: sampled frames}``
    frames: dict[str, set[int]] = field(default_factory=dict)
    #: ``{clip: the panel sidecar's lines on sampled frames}`` (clips without a sidecar are absent)
    lines: dict[str, list[str]] = field(default_factory=dict)
    #: ``panel_frame`` rows
    rows: list[tuple] = field(default_factory=list)
    #: panel versions read (their old ``panel_frame`` rows are replaced)
    versions: list[str] = field(default_factory=list)
    unsampled_frames: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def n_labelled(self) -> int:
        return sum(1 for r in self.rows if r[COLUMNS.index("labelled")])


def _frame_of(line: str) -> int | None:
    try:
        return int(json.loads(line)["frame_index"])
    except (ValueError, KeyError, TypeError):
        return None


def drop_frames(text: str, frames: set[int]) -> tuple[list[str], set[int]]:
    """``(lines of a sidecar not on `frames`, the frames that lost lines)``."""
    kept: list[str] = []
    dropped: set[int] = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        f = _frame_of(line)
        if f in frames:
            dropped.add(f)
        else:
            kept.append(line)
    return kept, dropped


def _require_heldout(match: str, clips: set[str]) -> None:
    """Fail closed: the match and every sampled clip must be heldout, or panel labels could reach training."""
    P.require_heldout(match)
    for clip in sorted(clips):
        split = splits.split_of_name(clip)
        if split != splits.EVAL_HELDOUT:
            raise P.PanelError(
                f"panel clip {clip!r} of {match!r} is not heldout (split_of_name -> {split!r}); refusing to ingest"
            )


def _read_sidecar(path: Path, frames: set[int]) -> tuple[list[str], set[int], set[int]]:
    """``(lines on sampled frames, frames carrying players_complete, unsampled frames seen)``."""
    lines: list[str] = []
    complete: set[int] = set()
    unsampled: set[int] = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        f = _frame_of(line)
        if f is None:
            continue
        if f not in frames:
            unsampled.add(f)
            continue
        lines.append(line)
        if PLAYERS_COMPLETE_TAG in (json.loads(line).get("tags") or []):
            complete.add(f)
    return lines, complete, unsampled


def _add_match(plan: PanelPlan, doc: dict, marks: Path, root: Path) -> None:
    match, version = doc["match"], doc["panel_version"]
    sampled: dict[str, set[int]] = {}
    for w in doc["windows"]:
        if not w["clip"].endswith(P.QA_SUFFIX):
            sampled.setdefault(w["clip"], set()).update(int(f) for f in w["frames"])
    _require_heldout(match, set(sampled))

    human = PS.load_human_sidecars(marks, sampled)
    groups = PS.window_groups(doc, human, root)
    complete: dict[str, set[int]] = {}
    for clip, frames in sampled.items():
        overlap = plan.frames.get(clip, set()) & frames
        if overlap:
            raise P.PanelError(
                f"{clip}: frames {sorted(overlap)[:5]} are sampled by more than one panel; "
                "a frame can carry only one panel's metadata"
            )
        plan.frames.setdefault(clip, set()).update(frames)
        path = marks / f"{clip}.jsonl"
        if path.is_file():
            plan.lines[clip], complete[clip], unsampled = _read_sidecar(
                path, plan.frames[clip]
            )
            plan.unsampled_frames += len(unsampled)

    regimes = R.window_regimes(match, version, root)
    for w in doc["windows"]:
        clip = w["clip"]
        if clip.endswith(P.QA_SUFFIX):
            continue
        prefill = regimes.get(w["window_id"], R.SHOWN)
        if prefill == R.BLIND and R.has_machine_boxes(plan.lines.get(clip, []), {int(f) for f in w["frames"]}):
            plan.warnings.append(
                f"eval panel {match}: window {w['window_id']} is recorded blind but holds machine player boxes; "
                "counted as shown"
            )
            prefill = R.SHOWN
        for f in w["frames"]:
            h = human.get((clip, int(f)))
            plan.rows.append(
                (
                    clip,
                    int(f),
                    version,
                    match,
                    w["window_id"],
                    float(w["pi_window"]),
                    float(w["pi_frame"]),
                    int(doc["n_windows"]),
                    int(doc["N_windows"]),
                    doc.get("width"),
                    doc.get("height"),
                    groups[w["window_id"]],
                    h is not None,
                    int(f) in complete.get(clip, set()),
                    bool(h and h.accepted),
                    prefill,
                )  # fmt: skip
            )


def load_plan(specs: dict[str, dict]) -> PanelPlan:
    """Read every ``"ingest": "eval_panel"`` entry of the registry's ``datasets``. Writes nothing.

    The panel version directory is the parent of the entry's ``clips_dir``
    (``<FD>/ball_eval_panel/<version>/clips``), as ``panel.register_dataset`` lays it out.
    """
    plan = PanelPlan()
    for name, spec in specs.items():
        if spec.get("ingest") != INGEST_MODE:
            continue
        marks = Path(spec.get("marks_dir") or "")
        vdir = Path(spec.get("clips_dir") or "").parent
        if vdir.parent.name != P.PANEL_DIRNAME:
            raise P.PanelError(
                f"dataset {name!r} is marked {INGEST_MODE!r} but its clips_dir is not "
                f"<root>/{P.PANEL_DIRNAME}/<version>/clips"
            )
        if not (spec.get("marks_dir") and marks.is_dir()):
            plan.warnings.append(
                f"eval panel {name!r}: marks dir {marks} is missing; panel not ingested"
            )
            continue
        root = vdir.parent.parent
        panels = P.list_panels(vdir.name, root)
        if not panels:
            plan.warnings.append(
                f"eval panel {name!r}: no panel files under {vdir}; panel not ingested"
            )
            continue
        for path in panels.values():
            _add_match(plan, P.read_panel(path), marks, root)
        plan.versions.append(vdir.name)
        if (marks / "ball_checks").is_dir():
            plan.warnings.append(
                f"eval panel {name!r}: Ball Check logs in {marks / 'ball_checks'} are not ingested"
            )
    return plan


def write_rows(store: FeatureStore, plan: PanelPlan) -> None:
    """Replace the ``panel_frame`` rows of the panel versions in ``plan``. Versions not read keep theirs."""
    conn = store._conn  # noqa: SLF001
    with store.transaction():
        for version in plan.versions:
            conn.execute("DELETE FROM panel_frame WHERE panel = ?", [version])
        if plan.rows:
            marks = ",".join("?" * len(COLUMNS))
            conn.executemany(
                f"INSERT INTO panel_frame ({','.join(COLUMNS)}) VALUES ({marks})",
                plan.rows,
            )  # noqa: S608
