"""Flush driver: GT/labeller marks + the Roboflow hand-label dataset into the
DuckDB feature store (ft-lzx).

CLI:
    uv run python -m footy_track.feature_store.ingest_gt \\
        --gt-dir /mnt/storage/footy_data/ball_gt_marks \\
        --video-dir /home/george/code/footy_track/refinery/rig/eval_data/clips \\
        --db data/feature_store.duckdb \\
        [--dry-run] [--clip <stem>] [--roboflow-dir <path>] [--legacy-all-reviewed] \\
        [--legacy-complete-clips a,b] [--legacy-complete-file clips.txt]

Each ``<clip_stem>.jsonl`` in ``--gt-dir`` holds one JSON object per line:
    {"frame_index": int, "bbox": {x,y,w,h} | null, "center": {...} | null,
     "tags": [<object-class-or-skip-tag>, <provenance>]}

Object-class tags observed: player, referee, coach, person, player_sub,
in_play_ball, out_of_play_ball. Skip markers: no_ball, not_broadcast (no
detection emitted, but the frame is still recorded on the spine).

Provenance tags and their tier mapping (default, per-tag tiering):
    labeller -> source=hand_label, reviewed=True   (human ground truth)
    vittrack -> source=vittrack,   reviewed=False  (VitTrack-propagated box;
                                                     counts as a real label at
                                                     model tier, not human)
    yolo     -> source=yolo,       reviewed=False
    sam3     -> source=sam3,       reviewed=False

Frame label state (``frame_label_state``, method ``sidecar_marker``): a ``no_ball`` tag gives ball
``absent``; a ``labeller`` ball box gives ball ``complete``. A ``players_complete`` marker ("all players
boxed", set by the labeller) gives player ``complete`` when the frame holds >= 1 player-class box
(player/player_sub/referee/coach/person, any provenance) and player ``absent`` when it holds none. Frames
WITHOUT the marker get no player state (no back-fill). The human assertion is written as
``sidecar_marker`` rather than ``hand_frame`` on purpose: this writer replaces only its own stale rows,
so removing the marker removes the state, which a ``hand_frame`` row (rank 4, never deleted here) could
not do; and rank 1 keeps it from overriding any stronger row (hand_* / verdict / offline_audited), e.g. a
Player Check ``partial``. Method precedence is ``schema.METHOD_RANK`` (hand_* > verdict > offline_audited >
sidecar_marker): a flush never overwrites a state set by a stronger method, and replaces only its own
stale ``sidecar_marker`` rows.

Legacy back-fill (opt-in, explicit): ``--legacy-complete-clips a,b,c`` / ``--legacy-complete-file`` (one clip
stem per line, ``#`` comments allowed) name clips labelled before the ``players_complete`` marker existed. For
each NAMED clip only, every frame holding >= 1 hand-label (``labeller``) player-class box gets player
``complete`` (method ``sidecar_marker``, verified_by ``legacy_backfill``, run_id ``gt_import_legacy_backfill``).
Frames with no such box get nothing (not ``absent``); unnamed clips are untouched; the list is never defaulted.
Being ``sidecar_marker`` rows they obey the same precedence (never override stronger rows) and are deleted and
rewritten on every replace ingest, so dropping a clip from the list removes its rows. An explicit
``players_complete`` marker on the frame wins over the back-fill row.

Inferred player-complete (interim, user decision 2026-11-23; ``infer_player_complete``, default ON in
``ingest_all``, ``--infer-player-complete`` here): a frame with >= 1 HUMAN (``labeller`` or human-checked) box of a
player-side class AND a ball decision (human ball box, or a ``no_ball`` mark) gets player ``complete`` with method
``inferred_gt`` (rank 0, below ``sidecar_marker``), verified_by ``inferred_gt``, run_id
``gt_import_inferred_player_complete``. Frames with only players or only a ball decision, ``not_broadcast`` frames,
and frames with a ball/no_ball conflict are NOT marked. Rows are deleted and rewritten on every replace ingest, so
re-ingest is idempotent and a frame whose player boxes vanish loses its row; any marker / verdict / hand row on the
same frame wins by precedence. Revert: ``DELETE FROM frame_label_state WHERE method='inferred_gt'``.

Lines whose tags carry no recognized provenance tag are dropped (no
detection emitted) — same fallback as before this change, now documented
here explicitly.

Historical note: the very first flush of this driver stamped every imported
label ``reviewed=True`` regardless of provenance (i.e. it treated yolo/sam3
rows as reviewed too). That behavior predates VitTrack support and is no
longer the default. Pass ``--legacy-all-reviewed`` to reproduce it for
callers that still depend on the old blanket-reviewed semantics.

A line may carry ``"track_id"`` (``labeller/track_gt.py``): it is kept on the detection row of a player / referee
box and is scoped to a track-labelling window, not to the game.

``dataset_tag='ball_gt_marks'`` is stamped on every imported row either way.

Frame width/height/fps come from the matching video in ``--video-dir`` (named
``<clip_stem>.mp4``) via OpenCV when available. If no matching video is found
locally, we degrade gracefully: fall back to ``DEFAULT_FPS``/
``DEFAULT_WIDTH``/``DEFAULT_HEIGHT`` and note the frame as best-effort (a
documented limitation — see the bead comment).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from footy_track.feature_store.ball_checks import import_ball_checks
from footy_track.feature_store.importers import import_roboflow
from footy_track.feature_store.schema import (
    ClsGroup,
    DetectionRow,
    FrameLabelStateRow,
    FrameRow,
    GameRow,
    LabelMethod,
    LabelState,
    RunRow,
    Stage,
)
from footy_track.feature_store.store import FeatureStore
from footy_track.labeller.track_gt import line_id
from footy_track.splits import split_counts

DATASET_TAG = "ball_gt_marks"

#: run_id prefix of every GT-sidecar import run; the only runs a replace touches.
GT_RUN_PREFIX = "gt_import_"

# Degrade-gracefully defaults when no local video is found for a clip.
DEFAULT_FPS = 25.0
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080

#: ``players_complete`` is a frame-level assertion line (bbox null), never an object class or a box.
PLAYERS_COMPLETE_TAG = "players_complete"
_SKIP_TAGS = {"no_ball", "not_broadcast", PLAYERS_COMPLETE_TAG}
_PROVENANCE_TAGS = {"labeller", "vittrack", "yolo", "sam3"}
#: Review marker written alongside a provenance tag: a human looked at this
#: machine box and kept it. It is NOT a provenance and NOT an object class —
#: 15,377 sidecar lines already carry it, and before this was recognised
#: ``_split_tags`` returned it *as the object class*, destroying the real one.
CHECKED_TAG = "human_checked"
#: Audit markers of a box accepted as-is from a detector suggestion (eval panel). Like ``human_checked`` they are
#: neither a provenance nor an object class. The box itself is an ordinary tier-1 ``labeller`` hand label: the
#: marker changes nothing about its source / reviewed flag.
SUGGEST_MARKER_TAG = "accepted_suggestion"
SUGGEST_DET_TAG_PREFIX = "suggest_det:"
_PROVENANCE_TO_SOURCE = {
    "labeller": "hand_label",
    "vittrack": "vittrack",
    "yolo": "yolo",
    "sam3": "sam3",
}
# Per-tag reviewed default: only human-labelled rows are "reviewed" by
# default. Model-tier tags (vittrack, yolo, sam3) are reviewed=False.
_PROVENANCE_TO_REVIEWED = {
    "labeller": True,
    "vittrack": False,
    "yolo": False,
    "sam3": False,
}
_BALL_LABELS = {"ball", "in_play_ball", "out_of_play_ball"}
#: Classes of the ``player`` group (docs/design/full_frame_labelling.md section 1).
_PLAYER_LABELS = {"player", "player_sub", "referee", "coach", "person"}
_LABELLER_USER = "labeller"
LEGACY_VERIFIED_BY = "legacy_backfill"
LEGACY_RUN_ID = f"{GT_RUN_PREFIX}legacy_backfill"
INFERRED_VERIFIED_BY = "inferred_gt"
INFERRED_RUN_ID = f"{GT_RUN_PREFIX}inferred_player_complete"
_VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv")


@dataclass
class GtImportReport:
    games: set[str] = field(default_factory=set)
    frames_written: int = 0
    detections_written: int = 0
    by_source: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    clips_missing_video: set[str] = field(default_factory=set)
    detections_deleted: int = 0
    ball_absent: int = 0
    ball_complete: int = 0
    ball_state_conflicts: int = (
        0  # frames with both a no_ball marker and a human ball box: left unreviewed
    )
    players_complete: int = 0  # players_complete marker with >= 1 player-class box
    players_absent: int = 0  # players_complete marker with zero player-class boxes
    players_legacy_complete: int = (
        0  # frames back-filled complete for --legacy-complete-clips
    )
    players_inferred_complete: int = 0  # frames marked by the inferred_gt rule
    inferred_frames: dict[str, list[int]] = field(default_factory=dict)  # clip -> marked frames (for audits)


def _find_video(video_dir: Path, stem: str) -> Path | None:
    for suffix in _VIDEO_SUFFIXES:
        candidate = video_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def _video_meta(video_path: Path) -> tuple[float, int, int]:
    """Return (fps, width, height) for a video via OpenCV."""
    import cv2  # noqa: PLC0415

    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or DEFAULT_WIDTH
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or DEFAULT_HEIGHT
    finally:
        cap.release()
    return float(fps), width, height


def video_meta_in(video_dirs: list[Path], stem: str) -> tuple[float, int, int] | None:
    """(fps, width, height) of ``<stem>``'s video in the first dir holding it; None when there
    is none or OpenCV cannot be imported."""
    for video_dir in video_dirs:
        path = _find_video(video_dir, stem)
        if path is not None:
            try:
                return _video_meta(path)
            except ImportError:
                return None
    return None


def _split_tags(tags: list[str]) -> tuple[str | None, str | None, bool]:
    """Return (object_class_tag, provenance_tag, human_checked) from a tags list.

    The object class is the *first* non-provenance, non-marker tag: a sidecar
    line is written ``[label, provenance, *markers]``, so scanning to the end
    would let a trailing marker masquerade as the class.
    """
    obj_tag = None
    prov_tag = None
    checked = False
    for t in tags:
        if t in _PROVENANCE_TAGS:
            prov_tag = t
        elif t == CHECKED_TAG:
            checked = True
        elif t == SUGGEST_MARKER_TAG or t.startswith((SUGGEST_DET_TAG_PREFIX, "suggest_rank:")):
            continue  # audit-only marker: never the object class
        elif t not in _SKIP_TAGS and obj_tag is None:
            obj_tag = t
    return obj_tag, prov_tag, checked


def _ball_state_rows(
    stem: str,
    no_ball_frames: set[int],
    human_ball_frames: set[int],
    report: GtImportReport,
) -> list[FrameLabelStateRow]:
    """Ball ``frame_label_state`` rows derived from a sidecar (docs/design/full_frame_labelling.md section 1).

    Only the ball group is derived; player state is never inferred from existing GT (no
    back-fill). A frame carrying both a ``no_ball`` marker and a human ball box is
    contradictory: neither state is written.
    """
    conflicts = no_ball_frames & human_ball_frames
    absent = sorted(no_ball_frames - conflicts)
    complete = sorted(human_ball_frames - conflicts)
    report.ball_absent = len(absent)
    report.ball_complete = len(complete)
    report.ball_state_conflicts = len(conflicts)
    return [
        FrameLabelStateRow(
            game_id=stem,
            frame_index=fi,
            cls_group=ClsGroup.BALL,
            state=state,
            method=LabelMethod.SIDECAR_MARKER,
            run_id=f"{GT_RUN_PREFIX}{_LABELLER_USER}",
            verified_by=_LABELLER_USER,
        )
        for frames, state in (
            (absent, LabelState.ABSENT),
            (complete, LabelState.COMPLETE),
        )
        for fi in frames
    ]


def _player_state_rows(
    stem: str,
    marker_frames: set[int],
    player_box_frames: set[int],
    report: GtImportReport,
    legacy_frames: set[int] | None = None,
) -> list[FrameLabelStateRow]:
    """Player ``frame_label_state`` rows: frames carrying the ``players_complete`` marker, plus (for a clip named
    in --legacy-complete-clips) ``legacy_frames`` = frames with a hand-label player box and no marker."""
    complete = sorted(marker_frames & player_box_frames)
    absent = sorted(marker_frames - player_box_frames)
    report.players_complete = len(complete)
    report.players_absent = len(absent)
    rows = [
        FrameLabelStateRow(
            game_id=stem,
            frame_index=fi,
            cls_group=ClsGroup.PLAYER,
            state=state,
            method=LabelMethod.SIDECAR_MARKER,
            run_id=f"{GT_RUN_PREFIX}{_LABELLER_USER}",
            verified_by=_LABELLER_USER,
        )
        for frames, state in (
            (complete, LabelState.COMPLETE),
            (absent, LabelState.ABSENT),
        )
        for fi in frames
    ]
    legacy = sorted((legacy_frames or set()) - marker_frames)
    report.players_legacy_complete = len(legacy)
    rows += [
        FrameLabelStateRow(
            game_id=stem,
            frame_index=fi,
            cls_group=ClsGroup.PLAYER,
            state=LabelState.COMPLETE,
            method=LabelMethod.SIDECAR_MARKER,
            run_id=LEGACY_RUN_ID,
            verified_by=LEGACY_VERIFIED_BY,
        )
        for fi in legacy
    ]
    return rows


def infer_player_complete_frames(
    human_player_frames: set[int],
    human_ball_frames: set[int],
    no_ball_frames: set[int],
    not_broadcast_frames: set[int],
) -> list[int]:
    """Frames satisfying the interim ``inferred_gt`` rule: human player-side box + ball decision, broadcast, and
    no ball/no_ball contradiction (a conflicting frame has no ball decision)."""
    ball_decision = human_ball_frames ^ no_ball_frames  # symmetric difference drops conflicts
    return sorted((human_player_frames & ball_decision) - not_broadcast_frames)


def ingest_gt_jsonl(  # noqa: PLR0912, PLR0915 - one parse-then-write pass; state derivation lives in _ball_state_rows
    store: FeatureStore,
    jsonl_path: Path,
    *,
    video_dir: Path,
    dry_run: bool = False,
    legacy_all_reviewed: bool = False,
    replace: bool = True,
    legacy_complete: bool = False,
    infer_player_complete: bool = False,
    no_infer_frames: frozenset[int] | set[int] = frozenset(),
) -> GtImportReport:
    """Import one ``<clip_stem>.jsonl`` GT-marks file into the store.

    With ``replace`` (default) the sidecar is the source of truth for the clip:
    in one transaction every existing ``gt_import_*`` detection/track_meta row
    for the game is deleted, then the freshly parsed rows are inserted, so
    corrections and deletions in the sidecar leave no ghost rows. Other runs
    (roboflow, sam3, ...) are untouched. ``replace=False`` keeps the old
    merge-only upsert behaviour. ``legacy_complete`` back-fills player ``complete`` on frames with a
    hand-label player box (see module docstring); the caller passes it only for explicitly named clips.
    ``no_infer_frames`` never get an ``inferred_gt`` row (evaluation-panel frames: only the explicit marker counts).
    """
    stem = jsonl_path.stem
    report = GtImportReport()

    video_path = _find_video(video_dir, stem)
    if video_path is not None:
        fps, width, height = _video_meta(video_path)
    else:
        fps, width, height = DEFAULT_FPS, DEFAULT_WIDTH, DEFAULT_HEIGHT
        report.clips_missing_video.add(stem)

    # Group raw records by frame_index, and per (frame_index, source) assign
    # sequential detection_id.
    frame_indices: set[int] = set()
    dets_by_frame_source: dict[tuple[int, str], list[DetectionRow]] = defaultdict(list)
    no_ball_frames: set[int] = set()
    human_ball_frames: set[int] = set()
    players_marker_frames: set[int] = set()
    player_box_frames: set[int] = set()
    human_player_frames: set[int] = set()  # labeller-provenance player boxes (legacy back-fill)
    human_any_player_frames: set[int] = set()  # labeller OR human-checked player boxes (inferred_gt)
    not_broadcast_frames: set[int] = set()

    for raw_line in jsonl_path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        frame_index = int(rec["frame_index"])
        frame_indices.add(frame_index)

        tags = rec.get("tags", [])
        if "no_ball" in tags:
            no_ball_frames.add(frame_index)
        if "not_broadcast" in tags:
            not_broadcast_frames.add(frame_index)
        if PLAYERS_COMPLETE_TAG in tags:
            players_marker_frames.add(frame_index)
        if any(t in _SKIP_TAGS for t in tags):
            continue  # frame recorded on the spine, no detection

        obj_tag, prov_tag, checked = _split_tags(tags)
        bbox = rec.get("bbox")
        if obj_tag is None or prov_tag is None or bbox is None:
            continue

        if obj_tag in _PLAYER_LABELS:
            player_box_frames.add(frame_index)
            if prov_tag == "labeller":
                human_player_frames.add(frame_index)
            if prov_tag == "labeller" or checked:
                human_any_player_frames.add(frame_index)
        if prov_tag == "labeller" and obj_tag in _BALL_LABELS:
            human_ball_frames.add(frame_index)
        source = _PROVENANCE_TO_SOURCE[prov_tag]
        # A human-checked machine box is TIER 2: the machine drew the geometry
        # (source stays vittrack/yolo) but a human confirmed it, so it counts
        # as reviewed. Promoting it to hand_label would claim a human drew it.
        reviewed = (
            True
            if (legacy_all_reviewed or checked)
            else _PROVENANCE_TO_REVIEWED[prov_tag]
        )
        ct = frame_index / fps
        run_id = f"{GT_RUN_PREFIX}{prov_tag}"
        key = (frame_index, source)
        det_id = len(dets_by_frame_source[key])
        dets_by_frame_source[key].append(
            DetectionRow(
                game_id=stem,
                frame_index=frame_index,
                continuous_time_s=ct,
                detection_id=det_id,
                source=source,
                run_id=run_id,
                label=obj_tag,
                confidence=None,
                bbox_x=float(bbox["x"]),
                bbox_y=float(bbox["y"]),
                bbox_w=float(bbox["w"]),
                bbox_h=float(bbox["h"]),
                reviewed=reviewed,
                dataset_tag=DATASET_TAG,
                track_id=line_id(rec, obj_tag),
            )
        )

    state_rows = _ball_state_rows(stem, no_ball_frames, human_ball_frames, report)
    state_rows += _player_state_rows(
        stem,
        players_marker_frames,
        player_box_frames,
        report,
        human_player_frames if legacy_complete else None,
    )

    if infer_player_complete:
        inferred = infer_player_complete_frames(
            human_any_player_frames - set(no_infer_frames), human_ball_frames, no_ball_frames, not_broadcast_frames
        )
        report.players_inferred_complete = len(inferred)
        report.inferred_frames[stem] = inferred
        state_rows += [
            FrameLabelStateRow(
                game_id=stem,
                frame_index=fi,
                cls_group=ClsGroup.PLAYER,
                state=LabelState.COMPLETE,
                method=LabelMethod.INFERRED_GT,
                run_id=INFERRED_RUN_ID,
                verified_by=INFERRED_VERIFIED_BY,
            )
            for fi in inferred
        ]

    if dry_run:
        report.games.add(stem)
        report.frames_written = len(frame_indices)
        for (_, source), rows in dets_by_frame_source.items():
            report.detections_written += len(rows)
            report.by_source[source] += len(rows)
        return report

    with store.transaction():
        if replace:
            report.detections_deleted = store.delete_run_rows(stem, GT_RUN_PREFIX)[
                "detection"
            ]
        store.upsert_games([GameRow(game_id=stem, fps=fps, width=width, height=height)])
        report.games.add(stem)

        store.upsert_frames(
            [
                FrameRow(
                    game_id=stem,
                    frame_index=fi,
                    frame_uri=f"{stem}_frame_{fi:06d}",
                    width=width,
                    height=height,
                    continuous_time_s=fi / fps,
                )
                for fi in sorted(frame_indices)
            ]
        )
        report.frames_written = len(frame_indices)

        # One run row per provenance actually seen in this file.
        seen_sources = {source for (_, source) in dets_by_frame_source}
        for prov_tag, source in _PROVENANCE_TO_SOURCE.items():
            if source not in seen_sources:
                continue
            store.upsert_runs(
                [
                    RunRow(
                        run_id=f"{GT_RUN_PREFIX}{prov_tag}",
                        stage=Stage.DETECTION,
                        source=source,
                        model_name=prov_tag,
                    )
                ]
            )

        for (_, source), rows in dets_by_frame_source.items():
            store.upsert_detections(rows)
            report.detections_written += len(rows)
            report.by_source[source] += len(rows)

        # The sidecar is the source of truth for its own markers: drop this writer's stale
        # rows (a no_ball the user since removed), then upsert. Rows set by stronger methods
        # (hand_series, verdict, ...) are never deleted and never overwritten (METHOD_RANK).
        if replace:
            for group in (ClsGroup.BALL, ClsGroup.PLAYER):
                store.delete_frame_label_states(
                    stem, group.value, LabelMethod.SIDECAR_MARKER.value
                )
            # Inferred rows are re-derived every ingest (also when the flag is off: switching it off purges).
            store.delete_frame_label_states(
                stem, ClsGroup.PLAYER.value, LabelMethod.INFERRED_GT.value
            )
        store.upsert_frame_label_states(state_rows)

    return report


def ingest_gt_dir(
    store: FeatureStore,
    gt_dir: Path,
    *,
    video_dir: Path,
    clip: str | None = None,
    dry_run: bool = False,
    legacy_all_reviewed: bool = False,
    replace: bool = True,
    legacy_complete_clips: set[str] | frozenset[str] = frozenset(),
    infer_player_complete: bool = False,
) -> GtImportReport:
    total = GtImportReport()
    paths = sorted(gt_dir.glob("*.jsonl"))
    if clip:
        paths = [p for p in paths if p.stem == clip]
    for path in paths:
        r = ingest_gt_jsonl(
            store,
            path,
            video_dir=video_dir,
            dry_run=dry_run,
            legacy_all_reviewed=legacy_all_reviewed,
            replace=replace,
            legacy_complete=path.stem in legacy_complete_clips,
            infer_player_complete=infer_player_complete,
        )
        total.players_inferred_complete += r.players_inferred_complete
        total.inferred_frames.update(r.inferred_frames)
        total.players_legacy_complete += r.players_legacy_complete
        total.detections_deleted += r.detections_deleted
        total.ball_absent += r.ball_absent
        total.ball_complete += r.ball_complete
        total.ball_state_conflicts += r.ball_state_conflicts
        total.players_complete += r.players_complete
        total.players_absent += r.players_absent
        total.games |= r.games
        total.frames_written += r.frames_written
        total.detections_written += r.detections_written
        for k, v in r.by_source.items():
            total.by_source[k] += v
        total.clips_missing_video |= r.clips_missing_video
    return total


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--clip", type=str, default=None, help="only ingest this clip stem"
    )
    parser.add_argument(
        "--roboflow-dir",
        type=Path,
        default=None,
        help="Roboflow YOLO dataset dir to import as source=hand_label (skipped if omitted)",
    )
    parser.add_argument(
        "--ball-checks-dir",
        type=Path,
        default=None,
        help=(
            "Ball Check verdict logs (<clip>.jsonl). Default: <gt-dir>/ball_checks "
            "if it exists. Applied after the sidecars: ball/corrected -> reviewed, "
            "not_ball -> rejected negative (excluded from exported positives)."
        ),
    )
    parser.add_argument(
        "--legacy-all-reviewed",
        action="store_true",
        help=(
            "Reproduce the original flush behavior: stamp reviewed=True on every "
            "imported row regardless of provenance tier. Default is per-tag tiering "
            "(labeller=reviewed, vittrack/yolo/sam3=unreviewed)."
        ),
    )
    parser.add_argument(
        "--replace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Default: a clip's sidecar replaces all its existing gt_import_* rows "
            "(no ghost rows after corrections/deletions). --no-replace merges only."
        ),
    )
    parser.add_argument(
        "--legacy-complete-clips",
        type=str,
        default="",
        help=(
            "Comma-separated clip stems labelled before the players_complete marker: every frame with a "
            "hand-label player box becomes player 'complete' (verified_by legacy_backfill). Never defaulted."
        ),
    )
    parser.add_argument(
        "--legacy-complete-file",
        type=Path,
        default=None,
        help="File with one legacy-complete clip stem per line (blank lines and # comments ignored).",
    )
    parser.add_argument(
        "--infer-player-complete",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Interim rule (user decision 2026-11-23): frames with a human player-side box and a ball decision "
            "get player 'complete' (method inferred_gt, lowest precedence). Off by default here; ON in ingest_all."
        ),
    )
    args = parser.parse_args(argv)
    legacy_clips = {
        c.strip() for c in args.legacy_complete_clips.split(",") if c.strip()
    }
    if args.legacy_complete_file is not None:
        for raw_ln in args.legacy_complete_file.read_text().splitlines():
            stem = raw_ln.split("#", 1)[0].strip()
            if stem:
                legacy_clips.add(stem)

    store = FeatureStore.open(":memory:" if args.dry_run else args.db)

    roboflow_report = None
    if args.roboflow_dir is not None:
        roboflow_report = import_roboflow(store, args.roboflow_dir)

    gt_report = ingest_gt_dir(
        store,
        args.gt_dir,
        video_dir=args.video_dir,
        clip=args.clip,
        dry_run=args.dry_run,
        legacy_all_reviewed=args.legacy_all_reviewed,
        replace=args.replace,
        legacy_complete_clips=legacy_clips,
        infer_player_complete=args.infer_player_complete,
    )

    bc_dir = args.ball_checks_dir or (args.gt_dir / "ball_checks")
    bc_report = import_ball_checks(
        store,
        bc_dir,
        clip=args.clip,
        dry_run=args.dry_run,
        video_meta=lambda stem: video_meta_in([args.video_dir], stem),
    )

    print("=== ingest_gt import report ===")
    if roboflow_report is not None:
        print(
            f"roboflow: games={len(roboflow_report.games)} "
            f"frames={roboflow_report.frames_written} "
            f"detections={roboflow_report.detections_written}"
        )
    print(f"gt-marks games={len(gt_report.games)} frames={gt_report.frames_written}")
    print(f"gt-marks games by split={split_counts(gt_report.games)}")
    print(
        f"gt-marks detections={gt_report.detections_written} by_source={dict(gt_report.by_source)}"
    )
    print(
        f"ball state: absent={gt_report.ball_absent} complete={gt_report.ball_complete} "
        f"conflicts(left unreviewed)={gt_report.ball_state_conflicts}; "
        f"player state: complete={gt_report.players_complete} absent={gt_report.players_absent} "
        f"legacy_backfill_complete={gt_report.players_legacy_complete} (clips named: {len(legacy_clips)}) "
        f"inferred_gt_complete={gt_report.players_inferred_complete}"
    )
    if gt_report.detections_deleted:
        print(
            f"replaced: deleted {gt_report.detections_deleted} existing gt_import_* detections"
        )
    if bc_report.clips:
        print(
            f"ball-checks clips={bc_report.clips} verdicts={bc_report.verdicts} "
            f"by_verdict={dict(bc_report.by_verdict)} matched={bc_report.matched} "
            f"unmatched={bc_report.unmatched} reviewed_marked={bc_report.reviewed_marked} "
            f"rejected={bc_report.rejected} "
            f"hand_label_conflicts={bc_report.hand_label_conflicts} "
            f"recovered_frames={bc_report.recovered_frames} "
            f"recovered_boxes={bc_report.recovered_boxes} "
            f"recovered_by_split={dict(bc_report.recovered_by_split)} "
            f"not_recovered={dict(bc_report.not_recovered)} "
            f"by_split={dict(bc_report.by_split)}"
        )
    if gt_report.clips_missing_video:
        print(
            f"WARNING: {len(gt_report.clips_missing_video)} clip(s) had no local video "
            f"(used default fps={DEFAULT_FPS}, {DEFAULT_WIDTH}x{DEFAULT_HEIGHT}): "
            f"{sorted(gt_report.clips_missing_video)}"
        )

    if not args.dry_run:
        print(
            f"store totals: games={store.count('game')} frames={store.count('frame')} "
            f"detections={store.count('detection')} runs={store.count('run')}"
        )


if __name__ == "__main__":
    main()
