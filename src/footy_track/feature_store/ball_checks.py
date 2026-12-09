"""Import Ball Check verdicts into the feature store (T-02).

The Ball Check UI (``labeller/ball_check.py``) appends one JSON line per card
decision to ``<gt-dir>/ball_checks/<clip>.jsonl``::

    {clip, frame_index, box_index, source, confidence, verdict, bbox, label,
     provenance, corrected_bbox, ts}

``source`` is ``"sidecar"`` (a box already in the clip's GT sidecar; records
written before candidates existed have no ``source`` and mean ``sidecar``) or
``"cand"`` (a raw detector candidate that is usually NOT in any sidecar).
An undo appends a tombstone (``verdict: null``); the latest line per
``(source, frame_index, box_index)`` wins and a tombstone retracts it.

What this module does with the latest live verdict per box:

* every one is recorded in ``detection_review`` (so hard negatives on
  candidate boxes that were never ingested are not lost);
* it is *matched* to a stored ``detection`` on the same ``(game, frame)`` by
  IoU of its bbox (``corrected_bbox`` is tried too). ``detection_id`` is
  positional per (frame, source) and ``box_index`` counts every box on the
  frame incl. other sources/classes, so index equality is not reliable; boxes
  are. Only ball-class detections are candidates;
* ``ball`` / ``corrected`` set ``detection.reviewed = TRUE`` on the match;
* ``not_ball`` is stored as a rejected negative (exporters drop it from
  positives); a ``cand`` not_ball never rejects a ``hand_label`` row (a human
  drew that box, the verdict was about a different detector box) -- counted
  as a conflict instead;
* ``unsure`` / ``box_off`` change nothing in ``detection``.
* ``ball`` / ``corrected`` verdicts matched to a stored box also write ball ``complete``
  (``frame_label_state``, method ``verdict``, run_id ``ball_check``). ``not_ball``, ``unsure``
  and ``box_off`` write no state (a rejected box does not prove the ball is absent), so those
  frames stay unreviewed. A clip's ``verdict`` rows are replaced on each run.

**Unmatched confirmations.** Most Ball Check cards (``list`` / ``cand``) come from a detector run
that was never ingested, so a ``ball`` / ``corrected`` verdict often matches no stored box. Its box
is then taken from the log (``corrected_bbox`` for ``corrected``, else ``bbox``), stored as a
``reviewed`` detection with source ``ball_check`` and the frame is ball ``complete`` (a missing
``frame`` row is created). Not recovered:

* held-out matches (evaluation GT must not be built from detector-proposed boxes) or a split
  that cannot be resolved;
* a ``sidecar`` card's ``ball``: the box left the sidecar after it was judged;
* a box re-judged later (``not_ball`` / ``unsure`` / ``box_off``, or replaced by ``corrected``) by
  another card on an overlapping box;
* frames the sidecar marks ``no_ball`` / ``not_broadcast``, or with a non-``complete`` ball state;
* frames already labelled under another name of the same clip (``clip_id``);
* a box overlapping one already added or a reviewed / hand-labelled one; a ``ball`` (detector
  geometry) is also never added next to a hand-drawn ball box.

The latest-per-card rule and tombstones apply first, so undo removes the recovered box on the next
run. These rows are not part of the ``gt_import_*`` runs, so versioned tracking items are unchanged.

Idempotent: a clip's ``detection_review`` rows and recovered detections are replaced on each run.
Note ``ingest_gt`` re-upserts ``reviewed`` from the sidecar, so run this
*after* ingesting the sidecars.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from footy_track.clip_id import canonical_clip_id
from footy_track.feature_store.schema import (
    BALL_CHECK_RUN_ID,
    BALL_CHECK_SOURCE,
    ClsGroup,
    DetectionRow,
    FrameLabelStateRow,
    FrameRow,
    LabelMethod,
    LabelState,
    RunRow,
    Stage,
)
from footy_track.feature_store.store import FeatureStore
from footy_track.match_splits import RegisterError
from footy_track.splits import EVAL_HELDOUT, split_label, split_of_name

LOGGER = logging.getLogger(__name__)

BALL_LABELS = ("ball", "in_play_ball", "out_of_play_ball")
#: Minimum IoU for a verdict box to count as "the same box" as a detection.
MATCH_IOU = 0.5
REVIEWED_VERDICTS = ("ball", "corrected")
#: Used for a ``frame`` row created here when the clip's video cannot be read.
DEFAULT_VIDEO_META = (25.0, 1920, 1080)

#: ``clip -> (fps, width, height)``, or None when unknown.
VideoMeta = Callable[[str], "tuple[float, int, int] | None"]


@dataclass
class BallCheckReport:
    clips: int = 0
    verdicts: int = 0  # live (non-tombstoned) verdicts
    by_verdict: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    matched: int = 0
    unmatched: int = 0
    reviewed_marked: int = 0
    rejected: int = 0  # not_ball matched to a detection
    hand_label_conflicts: int = 0
    unmatched_keys: list[tuple] = field(default_factory=list)
    #: clips imported per partition (footy_track.splits); not stored: derived at read time
    by_split: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    #: frames made ball ``complete`` from a verdict that matched no stored box, and their new boxes
    recovered_frames: int = 0
    recovered_boxes: int = 0
    recovered_by_split: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    #: reason -> frames with an unmatched confirmation that was deliberately not recovered
    not_recovered: dict[str, int] = field(default_factory=lambda: defaultdict(int))


def _iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _xywh(b: object) -> tuple[float, float, float, float] | None:
    if isinstance(b, dict):
        try:
            return (float(b["x"]), float(b["y"]), float(b["w"]), float(b["h"]))
        except (KeyError, TypeError, ValueError):
            return None
    if isinstance(b, (list, tuple)) and len(b) == 4:
        try:
            return tuple(float(v) for v in b)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    return None


def read_latest_verdicts(path: Path) -> dict[tuple[str, int, int], dict]:
    """Latest live verdict per ``(source, frame_index, box_index)``; tombstones
    retract. Same resolution rule as ``ball_check._read_verdicts``."""
    out: dict[tuple[str, int, int], dict] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            key = (
                rec.get("source") or "sidecar",
                int(rec["frame_index"]),
                int(rec["box_index"]),
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        if rec.get("verdict") is None:
            out.pop(key, None)
        else:
            out[key] = rec
    return out


def _load_ball_detections(store: FeatureStore, clip: str) -> dict[int, list[tuple]]:
    """Ball-class detections of *clip* by frame: (source, run_id, det_id, x, y, w, h)."""
    in_clause = ", ".join("?" for _ in BALL_LABELS)
    by_frame: dict[int, list[tuple]] = defaultdict(list)
    rows = store._conn.execute(  # noqa: SLF001 - same package
        f"SELECT frame_index, source, run_id, detection_id, bbox_x, bbox_y, bbox_w, bbox_h "
        f"FROM detection WHERE game_id = ? AND lower(label) IN ({in_clause}) AND source <> ?",
        [clip, *BALL_LABELS, BALL_CHECK_SOURCE],
    ).fetchall()
    for row in rows:
        by_frame[row[0]].append(row[1:])
    return by_frame


def _best_match(rec: dict, dets: list[tuple]) -> tuple[float, tuple] | None:
    """Highest-IoU detection (>= MATCH_IOU) for a verdict record, or None."""
    probes = [
        b for b in (_xywh(rec.get("corrected_bbox")), _xywh(rec.get("bbox"))) if b
    ]
    best: tuple[float, tuple] | None = None
    for det in dets:
        iou = max((_iou(p, det[3:7]) for p in probes), default=0.0)
        if iou >= MATCH_IOU and (best is None or iou > best[0]):
            best = (iou, det)
    return best


def _resolve_verdict(
    key: tuple[str, int, int],
    rec: dict,
    dets: list[tuple],
    report: BallCheckReport,
    clip: str,
) -> tuple[tuple | None, float | None]:
    """Match one verdict, update the report; return (matched det, iou)."""
    vsource, frame_index, box_index = key
    verdict = rec["verdict"]
    best = _best_match(rec, dets)
    if best is None:
        report.unmatched += 1
        report.unmatched_keys.append((clip, vsource, frame_index, box_index, verdict))
        LOGGER.info(
            "ball_check verdict %s has no matching detection: %s f%s %s#%s",
            verdict,
            clip,
            frame_index,
            vsource,
            box_index,
        )
        return None, None
    iou, det = best
    if verdict == "not_ball" and vsource == "cand" and det[0] == "hand_label":
        # Verdict was on a detector candidate; the matching box is human-drawn
        # GT. Don't let one demote the other.
        report.hand_label_conflicts += 1
        report.unmatched += 1
        return None, None
    report.matched += 1
    if verdict == "not_ball":
        report.rejected += 1
    return det, iou


def _write_clip(
    store: FeatureStore, clip: str, review_rows: list[list], reviewed: set[tuple]
) -> None:
    conn = store._conn  # noqa: SLF001 - same package; needs UPDATE/DELETE
    conn.execute("BEGIN")
    try:
        conn.execute("DELETE FROM detection_review WHERE game_id = ?", [clip])
        conn.execute(
            "DELETE FROM detection WHERE game_id = ? AND source = ?",
            [clip, BALL_CHECK_SOURCE],
        )
        if review_rows:
            conn.executemany(
                "INSERT INTO detection_review VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                review_rows,
            )
        for src, run, did, fi in reviewed:
            conn.execute(
                "UPDATE detection SET reviewed = TRUE WHERE game_id = ? "
                "AND frame_index = ? AND source = ? AND run_id = ? AND detection_id = ?",
                [clip, fi, src, run, did],
            )
        conn.execute(
            "DELETE FROM frame_label_state WHERE game_id = ? AND cls_group = 'ball' "
            "AND method = 'verdict'",
            [clip],
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    store.upsert_frame_label_states(
        [
            FrameLabelStateRow(
                game_id=clip,
                frame_index=fi,
                cls_group=ClsGroup.BALL,
                state=LabelState.COMPLETE,
                method=LabelMethod.VERDICT,
                run_id="ball_check",
                verified_by="ball_check",
            )
            for fi in sorted({fi for *_, fi in reviewed})
        ]
    )


def _import_clip(
    store: FeatureStore,
    clip: str,
    verdicts: dict,
    report: BallCheckReport,
    dry_run: bool,
) -> None:
    dets_by_frame = _load_ball_detections(store, clip)
    review_rows: list[list] = []
    reviewed: set[tuple] = set()
    for key, rec in sorted(verdicts.items()):
        vsource, frame_index, box_index = key
        verdict = rec["verdict"]
        report.verdicts += 1
        report.by_verdict[verdict] += 1
        det, iou = _resolve_verdict(
            key, rec, dets_by_frame.get(frame_index, []), report, clip
        )
        if det is not None and verdict in REVIEWED_VERDICTS:
            reviewed.add((det[0], det[1], det[2], frame_index))
        bx = _xywh(rec.get("bbox")) or (None, None, None, None)
        m = det[:3] if det is not None else (None, None, None)
        review_rows.append(
            [
                clip,
                vsource,
                frame_index,
                box_index,
                verdict,
                rec.get("ts"),
                rec.get("label"),
                *bx,
                *m,
                iou,
            ]
        )
    report.reviewed_marked += len(reviewed)
    if not dry_run:
        _write_clip(store, clip, review_rows, reviewed)


@dataclass
class _Confirm:
    """A live ``ball`` / ``corrected`` verdict with the box it confirms."""

    clip: str
    key: tuple[str, int, int]
    rec: dict
    box: tuple[float, float, float, float]

    @property
    def order(self) -> tuple:
        """Priority among overlapping boxes: hand-drawn first, then newest."""
        return (self.rec["verdict"] != "corrected", -_ts(self.rec), self.clip, self.key)


def _ts(rec: dict) -> float:
    try:
        return float(rec.get("ts") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _confirmed_box(rec: dict) -> tuple[float, float, float, float] | None:
    """The box a confirming verdict vouches for, clamped to the frame. A ``corrected`` record
    without ``corrected_bbox`` has none: its ``bbox`` is the box the human rejected."""
    raw = _xywh(rec.get("corrected_bbox" if rec["verdict"] == "corrected" else "bbox"))
    if raw is None:
        return None
    x, y = (min(max(v, 0.0), 1.0) for v in raw[:2])
    w, h = min(raw[2], 1.0 - x), min(raw[3], 1.0 - y)
    return (x, y, w, h) if w > 0 and h > 0 else None


def _superseded(c: _Confirm, others: list[tuple[str, tuple, dict]]) -> bool:
    """A later verdict on another card took this box back (same box = IoU >= MATCH_IOU)."""
    for clip, key, rec in others:
        if (clip, key) == (c.clip, c.key) or _ts(rec) <= _ts(c.rec):
            continue
        if rec["verdict"] == "ball":
            continue
        judged = _xywh(rec.get("bbox"))
        if judged and _iou(c.box, judged) >= MATCH_IOU:
            return True
    return False


def _split_of_clips(names: set[str]) -> str:
    """Partition of one physical clip; held out if any of its names is. ``unknown`` fails closed."""
    try:
        found = {split_of_name(n) for n in sorted(names)}
        found.add(split_of_name(canonical_clip_id(min(names))))
    except RegisterError:
        return "unknown"
    if EVAL_HELDOUT in found:
        return EVAL_HELDOUT
    return split_of_name(canonical_clip_id(min(names)))


@dataclass
class _Existing:
    """What the store already says about ball labels, per ``(game_id, frame_index)``."""

    names: dict[str, set[str]]  # canonical clip id -> game ids in the store
    blocked: set[tuple[str, int]]  # no_ball / not_broadcast / absent / partial
    stated: set[tuple[str, int]]  # any ball state
    #: reviewed or hand-drawn, not rejected, canonical ball boxes: (source, x, y, w, h)
    boxes: dict[tuple[str, int], list[tuple]]


def _load_existing(store: FeatureStore) -> _Existing:
    conn = store._conn  # noqa: SLF001 - same package
    names: dict[str, set[str]] = defaultdict(set)
    for (game,) in conn.execute(
        "SELECT game_id FROM detection UNION SELECT game_id FROM frame_label_state "
        "UNION SELECT game_id FROM gt_frame"
    ).fetchall():
        names[canonical_clip_id(game)].add(game)
    blocked = set(
        conn.execute(
            "SELECT game_id, frame_index FROM gt_frame WHERE marker IN ('no_ball', 'not_broadcast')"
        ).fetchall()
    )
    stated: set[tuple[str, int]] = set()
    for game, fi, state in conn.execute(
        "SELECT game_id, frame_index, state FROM frame_label_state WHERE cls_group = 'ball'"
    ).fetchall():
        stated.add((game, fi))
        if state != LabelState.COMPLETE.value:
            blocked.add((game, fi))
    boxes: dict[tuple[str, int], list[tuple]] = defaultdict(list)
    in_clause = ", ".join("?" for _ in BALL_LABELS)
    for game, fi, *box in conn.execute(
        f"""
        SELECT d.game_id, d.frame_index, d.source, d.bbox_x, d.bbox_y, d.bbox_w, d.bbox_h
        FROM detections_enriched d
        WHERE d.canonical AND d.source <> ? AND (d.reviewed OR d.source = 'hand_label')
          AND lower(d.label) IN ({in_clause})
          AND NOT EXISTS (
              SELECT 1 FROM detection_review r
              WHERE r.verdict = 'not_ball' AND r.game_id = d.game_id
                AND r.frame_index = d.frame_index AND r.matched_source = d.source
                AND r.matched_run_id = d.run_id AND r.matched_detection_id = d.detection_id)
        """,
        [BALL_CHECK_SOURCE, *BALL_LABELS],
    ).fetchall():
        boxes[(game, fi)].append(tuple(box))
    return _Existing(names, blocked, stated, boxes)


def _plan_frame(
    frame_index: int,
    confirms: list[_Confirm],
    others: list[tuple[str, tuple, dict]],
    names: set[str],
    existing: _Existing,
    dets: dict[str, dict[int, list[tuple]]],
) -> tuple[str | None, list[_Confirm], str | None]:
    """Decide one physical frame: ``(game_id to mark complete, boxes to add, skip reason)``.
    ``(None, [], None)`` means every confirmation matched a stored box (nothing to recover)."""
    unmatched = [
        c
        for c in confirms
        if _best_match(c.rec, dets[c.clip].get(frame_index, [])) is None
    ]
    if not unmatched:
        return None, [], None
    live = [
        c
        for c in unmatched
        if not (c.key[0] == "sidecar" and c.rec["verdict"] == "ball")
    ]
    if not live:
        return None, [], "sidecar_box_gone"
    live = sorted(
        (c for c in live if not _superseded(c, others)), key=lambda c: c.order
    )
    if not live:
        return None, [], "rejudged_later"
    # One owner per physical frame, so aliases never export the same image twice.
    owner = live[0].clip
    all_names = names | {c.clip for c in confirms}
    if any((n, frame_index) in existing.blocked for n in all_names):
        return None, [], "sidecar_marker_or_state"
    for n in all_names - {owner}:
        if (n, frame_index) in existing.stated or existing.boxes.get((n, frame_index)):
            return None, [], "labelled_under_alias"
    have = existing.boxes.get((owner, frame_index), [])
    hand = any(src == "hand_label" for src, *_ in have)
    add: list[_Confirm] = []
    for c in live:
        if hand and c.rec["verdict"] == "ball":
            continue
        if any(_iou(c.box, tuple(h[1:])) > 0 for h in have):
            continue
        if any(_iou(c.box, a.box) > 0 for a in add):
            continue
        add.append(c)
    return owner, add, None


def _ensure_frames(
    store: FeatureStore, clip: str, frames: list[int], video_meta: VideoMeta | None
) -> float:
    """Create the clip's ``frame`` rows where missing (never overwrite): exports join detections
    to ``frame``. Returns the clip's fps.

    No ``game`` row is created on purpose: ``ingest_calibration`` copies a clip's calibration to
    every ``game`` of that clip, so a new one would change the calibration data."""
    conn = store._conn  # noqa: SLF001 - same package
    game = conn.execute(
        "SELECT fps, width, height FROM game WHERE game_id = ?", [clip]
    ).fetchone()
    if game and all(game):
        fps, width, height = game
    else:
        fps, width, height = (video_meta and video_meta(clip)) or DEFAULT_VIDEO_META
    have = {
        r[0]
        for r in conn.execute(
            "SELECT frame_index FROM frame WHERE game_id = ?", [clip]
        ).fetchall()
    }
    store.upsert_frames(
        [
            FrameRow(
                game_id=clip,
                frame_index=fi,
                frame_uri=f"{clip}_frame_{fi:06d}",
                width=width,
                height=height,
                continuous_time_s=fi / fps,
            )
            for fi in frames
            if fi not in have
        ]
    )
    return fps


def _write_recovered(
    store: FeatureStore,
    clip: str,
    frames: dict[int, list[_Confirm]],
    video_meta: VideoMeta | None,
) -> None:
    with store.transaction():
        fps = _ensure_frames(store, clip, sorted(frames), video_meta)
        rows = [
            DetectionRow(
                game_id=clip,
                frame_index=fi,
                continuous_time_s=fi / fps,
                detection_id=i,
                source=BALL_CHECK_SOURCE,
                run_id=BALL_CHECK_RUN_ID,
                label=c.rec.get("label")
                if c.rec.get("label") in BALL_LABELS
                else "ball",
                bbox_x=c.box[0],
                bbox_y=c.box[1],
                bbox_w=c.box[2],
                bbox_h=c.box[3],
                reviewed=True,
                dataset_tag=BALL_CHECK_SOURCE,
            )
            for fi, add in sorted(frames.items())
            for i, c in enumerate(add)
        ]
        if rows:
            store.upsert_runs(
                [
                    RunRow(
                        run_id=BALL_CHECK_RUN_ID,
                        stage=Stage.DETECTION,
                        source=BALL_CHECK_SOURCE,
                        model_name=BALL_CHECK_SOURCE,
                    )
                ]
            )
            store.upsert_detections(rows)
        store.upsert_frame_label_states(
            [
                FrameLabelStateRow(
                    game_id=clip,
                    frame_index=fi,
                    cls_group=ClsGroup.BALL,
                    state=LabelState.COMPLETE,
                    method=LabelMethod.VERDICT,
                    run_id="ball_check",
                    verified_by="ball_check",
                )
                for fi in sorted(frames)
            ]
        )


def _recover_unmatched(
    store: FeatureStore,
    logs: dict[str, dict],
    imported: set[str],
    report: BallCheckReport,
    video_meta: VideoMeta | None,
    dry_run: bool,
) -> None:
    """Second pass (after every clip's matched verdicts are written): keep the box of each
    confirmation that matched nothing. Planned from all logs, written for *imported* clips."""
    by_frame: dict[tuple[str, int], list[tuple[str, tuple, dict]]] = defaultdict(list)
    for clip, verdicts in logs.items():
        for key, rec in verdicts.items():
            by_frame[(canonical_clip_id(clip), key[1])].append((clip, key, rec))
    existing = _load_existing(store)
    dets = {clip: _load_ball_detections(store, clip) for clip in logs}
    plan: dict[str, dict[int, list[_Confirm]]] = defaultdict(dict)
    splits: dict[str, str] = {}
    for (cid, frame_index), entries in sorted(by_frame.items()):
        confirms = [
            _Confirm(clip, key, rec, box)
            for clip, key, rec in entries
            if rec["verdict"] in REVIEWED_VERDICTS and (box := _confirmed_box(rec))
        ]
        if not confirms or not imported & {c.clip for c in confirms}:
            continue
        names = existing.names.get(cid, set()) | {clip for clip, _, _ in entries}
        owner, add, reason = _plan_frame(
            frame_index, confirms, entries, names, existing, dets
        )
        if owner is None and reason is None:
            continue
        if cid not in splits:
            splits[cid] = _split_of_clips(names)
        if splits[cid] in (EVAL_HELDOUT, "unknown"):
            owner, reason = None, f"split_{splits[cid]}"
        if owner is None:
            report.not_recovered[reason] += 1
            continue
        if owner not in imported:
            continue
        # A frame already complete via a matched verdict only gains a box.
        if (owner, frame_index) not in existing.stated:
            report.recovered_frames += 1
            report.recovered_by_split[splits[cid]] += 1
        report.recovered_boxes += len(add)
        plan[owner][frame_index] = add
    if not dry_run:
        for clip, frames in sorted(plan.items()):
            _write_recovered(store, clip, frames, video_meta)


def import_ball_checks(
    store: FeatureStore,
    ball_checks_dir: Path,
    *,
    clip: str | None = None,
    dry_run: bool = False,
    video_meta: VideoMeta | None = None,
) -> BallCheckReport:
    """Apply the latest Ball Check verdict per box to *store*. See module doc."""
    report = BallCheckReport()
    if not ball_checks_dir.is_dir():
        return report
    logs: dict[str, dict] = {}
    imported: set[str] = set()
    for path in sorted(ball_checks_dir.glob("*.jsonl")):
        verdicts = logs[path.stem] = read_latest_verdicts(path)
        if clip and path.stem != clip:
            continue
        if not verdicts and dry_run:
            continue
        report.clips += 1
        report.by_split[split_label(path.stem)] += 1
        _import_clip(store, path.stem, verdicts, report, dry_run)
        imported.add(path.stem)
    _recover_unmatched(store, logs, imported, report, video_meta, dry_run)
    return report
