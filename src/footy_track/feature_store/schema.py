"""Row models and DuckDB DDL for the footy-track feature store.

The feature store is a single DuckDB database (over partitioned Parquet) that
consolidates every per-frame fact and every object detection for a match. See
``docs/design/feature_store.md`` for the full design.

Grains:
  - ``game``       — one row per match (metadata + GameTime->ContinuousTime map)
  - ``frame``      — one row per (game, frame): path, resolution, clock,
                     broadcast flag, pitch segmentation, calibration
  - ``detection``  — one row per (game, frame, source, run, object)
  - ``track_meta`` — one row per track (post-hoc identity / span)
  - ``calibration``    — one row per (game, source, run, frame): camera->pitch H
  - ``pitch_keypoint`` — one row per calibration correspondence
  - ``run``        — provenance for every produced artifact

All timestamps are ContinuousTime (seconds from kickoff); all boxes are
normalised top-left xywh in ``[0, 1]`` — matching ``footy_track.schema`` and
the cross-stage invariants in ``docs/system_design.md`` §4.

Canonical-detection semantics (``detections_enriched.canonical``)
-------------------------------------------------------------------
``canonical`` picks, for every ``(game_id, frame_index)``, which *batch* of
detection rows an export/training query should use. The unit of arbitration
is the **batch** (a run or run-family from one coherent import/flush), not
the individual row and not the row's source tier.

Why: the labeller (``ingest_gt.py``) enforces label precedence *per box*
before it ever flushes a sidecar — a hand-corrected object's machine box is
dropped or superseded, but machine boxes for *other* objects on that same
frame are deliberately left in place and are just as valid. A flushed frame
therefore already is one coherent, internally-resolved snapshot (e.g. 2
``hand_label`` player rows + 13 ``vittrack`` rows). Re-adjudicating rows
individually by source tier — the old behaviour — silently discards the
coexisting machine rows on every hand-corrected frame, because "any hand row
present on this frame" used to demote every machine row on that frame to
non-canonical regardless of which import produced them.

The rule:

1. Every detection row belongs to a **run_group**:
   - Rows from a GT-marks sidecar flush (``ingest_gt.py``) all share the
     ``run_id`` family ``gt_import_<provenance_tag>`` (one run per
     provenance tag actually present in that flush, e.g.
     ``gt_import_labeller``, ``gt_import_vittrack``). All ``gt_import_*``
     runs for the same ``game_id`` are treated as **one run_group**
     (``gt_import:<game_id>``), because they came from one sidecar file /
     one labeller pass and the labeller already resolved per-box
     precedence across them.
   - Every other ``run_id`` (e.g. a Roboflow dataset import
     ``roboflow_v<N>``, or a future non-sidecar import) is its own,
     independent run_group.
2. Per ``(game_id, frame_index)``, run_groups are ranked:
   a. a group containing at least one ``hand_label`` row outranks one that
      doesn't (human ground truth wins);
   b. among groups that tie on (a), the GT-marks sidecar's run_group
      (``gt_import:<game_id>``) outranks a Roboflow/other import — the
      sidecar is the labeller's live, per-box-resolved snapshot and is
      treated as the more current source of truth than a static dataset
      export;
   c. remaining ties broken by ``max(run_id)`` descending — a deliberately
      simple, deterministic tiebreaker given ``run.created_at`` is not
      populated by either importer today.
3. **Every row in the winning run_group is canonical** — not just the
   hand-labelled ones. Rows in losing run_groups are all non-canonical.
4. Exception: rows recovered from Ball Check verdicts (``BALL_CHECK_RUN_ID``)
   are additive. They are always canonical and take no part in the ranking, so
   they never demote another batch on the same frame (they exist only where no
   stored ball box matched the verdict).

This means: a frame touched only by one import (Roboflow-only, or
sidecar-only with no hand labels) stays fully canonical, unchanged. A frame
covered by *both* a Roboflow import and a sidecar flush containing a hand
label picks the sidecar's entire run_group. A hand-corrected sidecar frame
(hand_label + coexisting machine-source rows from the same flush) keeps
*all* of those rows canonical, matching what the labeller already decided.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from footy_track.constants import BALL_TAG, IN_PLAY_BALL_TAG, OUT_OF_PLAY_BALL_TAG
from footy_track.projection.projector import H_QUALITY_THRESHOLD

SCHEMA_VERSION = "1.0.0"

#: Boxes recovered from Ball Check verdicts that match no stored detection (see feature_store/ball_checks.py).
BALL_CHECK_SOURCE = "ball_check"
BALL_CHECK_RUN_ID = "ball_check_verdict"


class _Row(BaseModel):
    """Base for feature-store row models (frozen, extra forbidden)."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Stage(StrEnum):
    """The pipeline stage a run belongs to."""

    BROADCAST = "broadcast"
    DETECTION = "detection"
    PITCH_SEG = "pitch_seg"
    CALIBRATION = "calibration"
    TRACKING = "tracking"


class Source(StrEnum):
    """Known detection/track sources. Free strings are accepted at the DB layer;
    this enum documents the canonical values."""

    HAND_LABEL = "hand_label"
    YOLO = "yolo"
    SAM3 = "sam3"
    VITTRACK = "vittrack"
    DETECTOR_TRACK = "detector_track"  # detection-based fwd+bwd ball track (no ViTTrack ran)
    BYTETRACK = "bytetrack"
    BOTSORT = "botsort"
    # calibration sources (``calibration.source``)
    CALIB_CLAUDE = "claude"
    CALIB_CLASSICAL = "classical"
    CALIB_MODEL = "model"


class ClsGroup(StrEnum):
    """Class group a ``frame_label_state`` row speaks for."""

    BALL = "ball"
    PLAYER = "player"  # player, player_sub, referee, coach, person


class LabelState(StrEnum):
    """Completeness of one class group on one frame. No row == ``unreviewed``."""

    COMPLETE = "complete"  # every visible object of the group is labelled (ball: a verified box exists)
    ABSENT = (
        "absent"  # explicitly none visible (ball: no_ball; player: zero-person frame)
    )
    PARTIAL = "partial"  # a human demoted the frame: some labels exist but not all
    UNREVIEWED = "unreviewed"


class LabelMethod(StrEnum):
    """How a ``frame_label_state`` row was established (see ``METHOD_RANK``)."""

    HAND_SERIES = "hand_series"  # accept-all in a window/series review
    HAND_FRAME = "hand_frame"  # per-frame human decision
    VERDICT = "verdict"  # Ball Check verdict
    SIDECAR_MARKER = "sidecar_marker"  # derived from the labeller sidecar (no_ball tag / human ball box)
    OFFLINE_AUDITED = "offline_audited"  # teacher output that passed auto_ok rules + blind audit (silver)
    #: Interim pragmatic rule (user decision 2026-11-23): player ``complete`` inferred from existing human GT
    #: (human player box + ball decision on the frame). Lowest rank so any real label overrides it; filter or
    #: ``DELETE ... WHERE method='inferred_gt'`` to revert. See docs/design/full_frame_labelling.md.
    INFERRED_GT = "inferred_gt"


class FrameReason(StrEnum):
    """Why a ball ``frame_label_state`` row is ``unusable`` / ``deferred`` (ball_anchor_iteration.md 3.1).

    NULL reason on ``absent`` means a human full-frame ``no_ball``; on ``complete`` a labelled ball.
    """

    NOT_BROADCAST = "not_broadcast"  # unusable: not a broadcast frame (ball ``absent``)
    UNSURE_X2 = "unsure_x2"  # deferred: ``unsure`` answered twice (ball ``partial``)
    WINDOW_REJECTED = "window_rejected"  # deferred: the window was rejected (ball ``partial``)
    VIDEO_UNREADABLE = "video_unreadable"  # deferred: the frame could not be decoded (ball ``partial``)


class TerminalState(StrEnum):
    """Terminal per-frame state of a selected frame (ball_anchor_iteration.md 3.1)."""

    BALL = "ball"
    NO_BALL = "no_ball"
    UNUSABLE = "unusable"
    DEFERRED = "deferred"


#: ``(state, reason)`` pairs a ``reason`` may legally sit on.
REASON_STATE: dict[str, str] = {
    FrameReason.NOT_BROADCAST: LabelState.ABSENT,
    FrameReason.UNSURE_X2: LabelState.PARTIAL,
    FrameReason.WINDOW_REJECTED: LabelState.PARTIAL,
    FrameReason.VIDEO_UNREADABLE: LabelState.PARTIAL,
}


class PlayerCheckVerdict(StrEnum):
    """Outcome of one Player Check card (docs/design/full_frame_labelling.md section 4c)."""

    OK = "ok"  # every person has exactly one box
    COUNT_N = "count_n"  # reviewer asserted the person count (``count``) for a run of frames
    FIXED = "fixed"  # reviewer corrected the boxes (hand_label boxes written to the sidecar)
    UNSURE = "unsure"  # never completes a frame


#: ``player_check.cluster_id`` of the whole-frame "anyone unboxed?" sweep row.
SWEEP_CLUSTER_ID = "__sweep__"


#: Precedence of the writer of a ``frame_label_state`` row; higher wins. A write
#: replaces an existing row only when its rank is >= the existing row's rank
#: (equal rank: last write wins), so re-ingesting a sidecar can never downgrade
#: a state set by a stronger method. Explicit human decisions (``hand_*``) are
#: top; Ball Check verdicts next; the audited machine tier next; the sidecar
#: markers are lowest because they are re-derived (and replaced) on every flush.
METHOD_RANK: dict[str, int] = {
    LabelMethod.HAND_SERIES: 4,
    LabelMethod.HAND_FRAME: 4,
    LabelMethod.VERDICT: 3,
    LabelMethod.OFFLINE_AUDITED: 2,
    LabelMethod.SIDECAR_MARKER: 1,
    LabelMethod.INFERRED_GT: 0,
}


class Point(BaseModel):
    """A normalised 2D point (pitch polygon vertex)."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)


class GameRow(_Row):
    """One match. Subsumes the old ``GameMetadata`` sidecar block."""

    game_id: str
    home_team: str | None = None
    away_team: str | None = None
    match_date: date | None = None
    venue: str | None = None
    source_video_uri: str | None = None
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    half1_start_continuous_s: float = 0.0
    half2_start_continuous_s: float | None = None
    game_start_wallclock: datetime | None = None
    schema_version: str = SCHEMA_VERSION


class FrameLabelStateRow(_Row):
    """Per (game, frame, class group) completeness state (docs/design/full_frame_labelling.md §1)."""

    game_id: str
    frame_index: int = Field(..., ge=0)
    cls_group: ClsGroup
    state: LabelState
    method: LabelMethod
    run_id: str | None = None  # the proposing / writing run
    teacher_version: str | None = None  # offline_vN, for offline_audited rows
    verified_by: str | None = None
    verified_at: datetime | None = None
    reason: FrameReason | None = None  # unusable / deferred reason (ball group only), else NULL
    generator_version: str | None = None  # candidate generator that produced the card, if any

    @model_validator(mode="after")
    def _reason_matches_state(self) -> FrameLabelStateRow:
        if self.reason is None:
            return self
        if self.cls_group != ClsGroup.BALL:
            raise ValueError("reason is only valid on ball rows")
        want = REASON_STATE[self.reason]
        if self.state != want:
            raise ValueError(f"reason {self.reason.value!r} requires state {want.value!r}, got {self.state.value!r}")
        return self


class SelectedFrameRow(_Row):
    """One frame of the expected set F of a job/window (ball_anchor_iteration.md sections 6, 7.7).

    Written by the creator of the job BEFORE any candidate card exists; the reconciler diffs it
    against job items and ``frame_label_state``.
    """

    job_key: str
    game_id: str
    frame_index: int = Field(..., ge=0)
    window_id: str | None = None
    split: str  # splits.Split: train / eval_heldout_match / eval_in_match
    selected_at: datetime | None = None  # defaults to now() on first write; kept on re-write

    @field_validator("split")
    @classmethod
    def _known_split(cls, v: str) -> str:
        if v not in ("train", "eval_heldout_match", "eval_in_match"):
            raise ValueError(f"unknown split {v!r}")
        return v


class PlayerCheckRow(_Row):
    """One Player Check decision on one cluster (or the frame sweep) of one frame."""

    game_id: str
    frame_index: int = Field(..., ge=0)
    cluster_id: str  # window-local track id (``c0``...) or SWEEP_CLUSTER_ID
    verdict: PlayerCheckVerdict
    count: int | None = Field(None, ge=0)  # asserted person count (count_n), else NULL
    run_id: str | None = None  # the count run ``<cluster>:<a>-<b>`` a count_n verdict resolved
    verified_by: str | None = None
    verified_at: datetime | None = None


class SeriesRow(_Row):
    """A fully-complete window of contiguous frames (docs/design/full_frame_labelling.md section 4).

    ``end_frame`` is exclusive (same as ``autolabel.windows``). Registered by the series review
    only when every frame of ``[start_frame, end_frame)`` is ``frame_complete``.
    """

    game_id: str
    start_frame: int = Field(..., ge=0)
    end_frame: int = Field(..., ge=1)
    run_id: str | None = None  # the proposing run
    verified_at: datetime | None = None


class FrameRow(_Row):
    """The per-frame spine: one row per (game, frame), broadcast or not."""

    game_id: str
    frame_index: int = Field(..., ge=0)
    frame_uri: str
    width: int
    height: int
    continuous_time_s: float
    half: int | None = Field(None, ge=1, le=2)
    game_time_s: float | None = None
    # broadcast classification
    is_broadcast: bool | None = None
    broadcast_confidence: float | None = Field(None, ge=0.0, le=1.0)
    broadcast_model_version: str | None = None
    # pitch segmentation (final polygon + allowance threshold)
    pitch_polygon: list[Point] | None = None
    pitch_seg_threshold: float | None = None
    pitch_seg_confidence: float | None = Field(None, ge=0.0, le=1.0)
    pitch_seg_model_version: str | None = None
    # DEPRECATED: inline calibration. Superseded by the ``calibration`` table
    # and the ``frame_calibration_best`` view; nothing writes these any more.
    homography: list[float] | None = None
    calibration_quality: float | None = None
    calibration_model_version: str | None = None


class DetectionRow(_Row):
    """One detected object from one source/run. The high-volume table."""

    game_id: str
    frame_index: int = Field(..., ge=0)
    continuous_time_s: float
    detection_id: int = Field(..., ge=0, description="Per-frame object index (0..N-1)")
    source: str
    run_id: str
    label: str
    confidence: float | None = Field(None, ge=0.0, le=1.0)
    bbox_x: float = Field(..., ge=0.0, le=1.0)
    bbox_y: float = Field(..., ge=0.0, le=1.0)
    bbox_w: float = Field(..., ge=0.0, le=1.0)
    bbox_h: float = Field(..., ge=0.0, le=1.0)
    mask_ref: str | None = None
    track_id: int | None = None
    is_interpolated: bool = False
    needs_review: bool = False
    reviewed: bool = False
    dataset_tag: str | None = None


class TrackMetaRow(_Row):
    """Per-track summary + identity. Updated post-hoc without touching rows."""

    game_id: str
    source: str
    run_id: str
    track_id: int
    label: str
    start_frame: int
    end_frame: int
    start_continuous_time_s: float
    end_continuous_time_s: float
    team_id: str | None = None
    jersey_number: int | None = None
    player_id: str | None = None
    reid_parent_track_id: int | None = None


#: ``calibration.source`` values. ``hand_label`` is human ground truth
#: (including accepted/edited proposals copied into GT); the rest are machine.
CALIBRATION_SOURCES = ("hand_label", "claude", "classical", "model")
#: ``calibration.review_status`` values.
#: ``not_broadcast``: the frame is not a main-camera pitch view (replay, close-up...);
#: one such row for a (game, frame) removes the frame from ``frame_calibration_best``.
#: ``too_few_points``: too few identifiable pitch features for >= 4 point pairs (PTZ-solver
#: candidate); the row has no usable H and never wins ``frame_calibration_best``.
CALIBRATION_STATUSES = (
    "hand",
    "proposed",
    "accepted",
    "rejected",
    "failed",
    "not_broadcast",
    "too_few_points",
)
#: The only H convention the SQL views understand.
H_CONVENTION = "normalised_image_to_pitch_m"


class CalibrationRow(_Row):
    """Camera->pitch homography for one frame from one (source, run).

    ``H`` is row-major, normalised image coords -> pitch metres (origin centre
    spot), exactly what ``PitchProjector`` applies. ``H`` is NULL only for
    ``failed`` rows. ``quality`` in [0, 1] is the projector's gate: machine rows
    carry the proposal score, human rows 1.0.
    """

    game_id: str
    source: str
    run_id: str
    frame_index: int = Field(..., ge=0)
    H: list[float] | None = None
    h_convention: str = H_CONVENTION
    quality: float | None = Field(None, ge=0.0, le=1.0)
    mean_err_px: float | None = None
    mean_err_m: float | None = None
    #: Division-model lens distortion k1 (centre (0.5, 0.5), see
    #: ``footy_track.calibration.geometry``): ``H`` applies to the *undistorted* image point
    #: ``c + (p - c) / (1 + k1 r^2)``. NULL or 0 = plain homography.
    distortion_k1: float | None = None
    n_points: int | None = None
    n_inliers: int | None = None
    pitch_length: float | None = None
    pitch_width: float | None = None
    image_width: int | None = None
    image_height: int | None = None
    method: str | None = None
    review_status: str = "proposed"
    reviewed: bool = False
    origin_source: str | None = None
    origin_run_id: str | None = None
    origin_status: str | None = None
    failure: str | None = None
    view_end: str | None = None
    camera_side: str | None = None
    created_at: datetime | None = None
    dataset_tag: str | None = None

    @field_validator("H")
    @classmethod
    def _h_is_3x3(cls, v: list[float] | None) -> list[float] | None:
        if v is not None and len(v) != 9:
            raise ValueError("H must be a flat row-major 3x3 (9 values)")
        return v

    @field_validator("review_status")
    @classmethod
    def _known_status(cls, v: str) -> str:
        if v not in CALIBRATION_STATUSES:
            raise ValueError(f"review_status must be one of {CALIBRATION_STATUSES}")
        return v


class PitchKeypointRow(_Row):
    """One image<->pitch correspondence behind a ``calibration`` row.

    ``u``/``v`` are normalised image coords, ``pitch_x``/``pitch_y`` metres.
    """

    game_id: str
    source: str
    run_id: str
    frame_index: int = Field(..., ge=0)
    point_idx: int = Field(..., ge=0)
    keypoint_id: str | None = None
    u: float
    v: float
    pitch_x: float
    pitch_y: float
    is_inlier: bool | None = None
    err_px: float | None = None
    dataset_tag: str | None = None


class RunRow(_Row):
    """Provenance for every produced artifact. Referenced by *_model_version /
    run_id columns elsewhere."""

    run_id: str
    stage: str
    source: str
    model_name: str
    model_version: str | None = None
    params_json: str | None = None
    created_at: datetime | None = None
    code_version: str | None = None
    schema_version: str = SCHEMA_VERSION


# --------------------------------------------------------------------------- #
# DuckDB DDL                                                                   #
# --------------------------------------------------------------------------- #

# Note: DuckDB enforces PRIMARY KEY uniqueness, which we rely on for the
# ON CONFLICT upsert path (see store.py). Polygon stored as a native
# LIST<STRUCT(x,y)>; homography as a flat DOUBLE[9].

#: Labels anchored at their centroid in ``detections_on_pitch``. PitchProjector
#: itself only special-cases ``BALL_TAG``; the GT sidecars label the ball
#: ``in_play_ball`` / ``out_of_play_ball``, which must not fall through to the
#: player bottom-centre anchor.
_BALL_LABELS = (BALL_TAG, IN_PLAY_BALL_TAG, OUT_OF_PLAY_BALL_TAG)
_BALL_LABELS_SQL = "(" + ", ".join(f"'{t}'" for t in _BALL_LABELS) + ")"

DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS game (
        game_id                   VARCHAR PRIMARY KEY,
        home_team                 VARCHAR,
        away_team                 VARCHAR,
        match_date                DATE,
        venue                     VARCHAR,
        source_video_uri          VARCHAR,
        fps                       DOUBLE,
        width                     INTEGER,
        height                    INTEGER,
        half1_start_continuous_s  DOUBLE,
        half2_start_continuous_s  DOUBLE,
        game_start_wallclock      TIMESTAMP,
        schema_version            VARCHAR
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS run (
        run_id          VARCHAR PRIMARY KEY,
        stage           VARCHAR,
        source          VARCHAR,
        model_name      VARCHAR,
        model_version   VARCHAR,
        params_json     VARCHAR,
        created_at      TIMESTAMP,
        code_version    VARCHAR,
        schema_version  VARCHAR
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS frame (
        game_id                     VARCHAR,
        frame_index                 INTEGER,
        frame_uri                   VARCHAR,
        width                       INTEGER,
        height                      INTEGER,
        continuous_time_s           DOUBLE,
        half                        TINYINT,
        game_time_s                 DOUBLE,
        is_broadcast                BOOLEAN,
        broadcast_confidence        FLOAT,
        broadcast_model_version     VARCHAR,
        pitch_polygon               STRUCT(x DOUBLE, y DOUBLE)[],
        pitch_seg_threshold         FLOAT,
        pitch_seg_confidence        FLOAT,
        pitch_seg_model_version     VARCHAR,
        homography                  DOUBLE[],
        calibration_quality         FLOAT,
        calibration_model_version   VARCHAR,
        PRIMARY KEY (game_id, frame_index)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS detection (
        game_id            VARCHAR,
        frame_index        INTEGER,
        continuous_time_s  DOUBLE,
        detection_id       BIGINT,
        source             VARCHAR,
        run_id             VARCHAR,
        label              VARCHAR,
        confidence         FLOAT,
        bbox_x             FLOAT,
        bbox_y             FLOAT,
        bbox_w             FLOAT,
        bbox_h             FLOAT,
        mask_ref           VARCHAR,
        track_id           INTEGER,
        is_interpolated    BOOLEAN,
        needs_review       BOOLEAN DEFAULT FALSE,
        reviewed           BOOLEAN DEFAULT FALSE,
        dataset_tag        VARCHAR,
        PRIMARY KEY (game_id, source, run_id, frame_index, detection_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS track_meta (
        game_id                   VARCHAR,
        source                    VARCHAR,
        run_id                    VARCHAR,
        track_id                  INTEGER,
        label                     VARCHAR,
        start_frame               INTEGER,
        end_frame                 INTEGER,
        start_continuous_time_s   DOUBLE,
        end_continuous_time_s     DOUBLE,
        team_id                   VARCHAR,
        jersey_number             INTEGER,
        player_id                 VARCHAR,
        reid_parent_track_id      INTEGER,
        PRIMARY KEY (game_id, source, run_id, track_id)
    );
    """,
    # Camera calibration (docs/design/feature_store.md §3.5). One row per
    # (game, source, run, frame); H is a row-major DOUBLE[9] mapping normalised
    # image -> pitch metres. ``frame.homography`` & co. are deprecated in favour
    # of the ``frame_calibration_best`` view over this table.
    """
    CREATE TABLE IF NOT EXISTS calibration (
        game_id        VARCHAR,
        source         VARCHAR,
        run_id         VARCHAR,
        frame_index    INTEGER,
        H              DOUBLE[9],
        h_convention   VARCHAR,
        quality        DOUBLE,
        mean_err_px    DOUBLE,
        mean_err_m     DOUBLE,
        distortion_k1  DOUBLE,
        n_points       INTEGER,
        n_inliers      INTEGER,
        pitch_length   DOUBLE,
        pitch_width    DOUBLE,
        image_width    INTEGER,
        image_height   INTEGER,
        method         VARCHAR,
        review_status  VARCHAR,
        reviewed       BOOLEAN DEFAULT FALSE,
        origin_source  VARCHAR,
        origin_run_id  VARCHAR,
        origin_status  VARCHAR,
        failure        VARCHAR,
        view_end       VARCHAR,
        camera_side    VARCHAR,
        created_at     TIMESTAMP,
        dataset_tag    VARCHAR,
        PRIMARY KEY (game_id, source, run_id, frame_index)
    );
    """,
    # Stores created before lens distortion existed: add the column (no-op on new ones).
    "ALTER TABLE calibration ADD COLUMN IF NOT EXISTS distortion_k1 DOUBLE;",
    """
    CREATE TABLE IF NOT EXISTS pitch_keypoint (
        game_id      VARCHAR,
        source       VARCHAR,
        run_id       VARCHAR,
        frame_index  INTEGER,
        point_idx    INTEGER,
        keypoint_id  VARCHAR,
        u            DOUBLE,
        v            DOUBLE,
        pitch_x      DOUBLE,
        pitch_y      DOUBLE,
        is_inlier    BOOLEAN,
        err_px       DOUBLE,
        dataset_tag  VARCHAR,
        PRIMARY KEY (game_id, source, run_id, frame_index, point_idx)
    );
    """,
    # Frame completeness per class group (docs/design/full_frame_labelling.md). No row ==
    # unreviewed. Written with method precedence (store.upsert_frame_label_states).
    """
    CREATE TABLE IF NOT EXISTS frame_label_state (
        game_id          VARCHAR,
        frame_index      INTEGER,
        cls_group        VARCHAR,
        state            VARCHAR,
        method           VARCHAR,
        run_id           VARCHAR,
        teacher_version  VARCHAR,
        verified_by      VARCHAR,
        verified_at      TIMESTAMP,
        reason           VARCHAR,
        generator_version VARCHAR,
        PRIMARY KEY (game_id, frame_index, cls_group),
        CHECK (cls_group IN ('ball', 'player')),
        CHECK (state IN ('complete', 'absent', 'partial', 'unreviewed')),
        CHECK (method IN ('hand_series', 'hand_frame', 'verdict',
                          'sidecar_marker', 'offline_audited', 'inferred_gt')),
        CHECK (reason IS NULL OR reason IN ('not_broadcast', 'unsure_x2',
                                            'window_rejected', 'video_unreadable'))
    );
    """,
    # Stores created before per-frame reasons existed: add the columns (no-op on new ones).
    "ALTER TABLE frame_label_state ADD COLUMN IF NOT EXISTS reason VARCHAR;",
    "ALTER TABLE frame_label_state ADD COLUMN IF NOT EXISTS generator_version VARCHAR;",
    # Expected set F per job/window (ball_anchor_iteration.md section 6): what the reconciler diffs.
    """
    CREATE TABLE IF NOT EXISTS selected_frame (
        job_key      VARCHAR,
        game_id      VARCHAR,
        frame_index  INTEGER,
        window_id    VARCHAR,
        split        VARCHAR,
        selected_at  TIMESTAMP,
        PRIMARY KEY (job_key, game_id, frame_index)
    );
    """,
    # Player Check decisions per (frame, cluster); the frame sweep uses cluster_id '__sweep__'.
    # LEGACY (Player Check was removed): kept so existing stores load; nothing writes it any more.
    """
    CREATE TABLE IF NOT EXISTS player_check (
        game_id      VARCHAR,
        frame_index  INTEGER,
        cluster_id   VARCHAR,
        verdict      VARCHAR,
        count        INTEGER,
        run_id       VARCHAR,
        verified_by  VARCHAR,
        verified_at  TIMESTAMP,
        PRIMARY KEY (game_id, frame_index, cluster_id),
        CHECK (verdict IN ('ok', 'count_n', 'fixed', 'unsure'))
    );
    """,
    # Fully-complete windows (series review). end_frame is exclusive.
    """
    CREATE TABLE IF NOT EXISTS series (
        game_id       VARCHAR,
        start_frame   INTEGER,
        end_frame     INTEGER,
        run_id        VARCHAR,
        verified_at   TIMESTAMP,
        PRIMARY KEY (game_id, start_frame, end_frame),
        CHECK (end_frame > start_frame)
    );
    """,
    # Human Ball Check verdicts (see feature_store/ball_checks.py). Additive:
    # nothing in the detection table changes, and re-running the importer
    # rewrites a clip's rows wholesale. ``vsource`` is the Ball Check card
    # source ('sidecar' | 'cand'); ``box_index`` is the card's index within
    # that source, so (vsource, frame_index, box_index) is the verdict's
    # identity. The matched_* columns point at the detection the verdict was
    # resolved to by IoU (NULL when no stored box overlaps).
    """
    CREATE TABLE IF NOT EXISTS detection_review (
        game_id            VARCHAR,
        vsource            VARCHAR,
        frame_index        INTEGER,
        box_index          INTEGER,
        verdict            VARCHAR,
        ts                 DOUBLE,
        label              VARCHAR,
        bbox_x             DOUBLE,
        bbox_y             DOUBLE,
        bbox_w             DOUBLE,
        bbox_h             DOUBLE,
        matched_source     VARCHAR,
        matched_run_id     VARCHAR,
        matched_detection_id BIGINT,
        match_iou          DOUBLE,
        PRIMARY KEY (game_id, vsource, frame_index, box_index)
    );
    """,
)

# Convenience views — the "one wide table" ergonomics the design promises.
VIEWS: tuple[str, ...] = (
    """
    CREATE OR REPLACE VIEW frame_features AS
        SELECT f.*,
               g.home_team, g.away_team, g.match_date, g.venue,
               g.fps AS game_fps,
               g.half2_start_continuous_s
        FROM frame f
        JOIN game g USING (game_id);
    """,
    f"""
    CREATE OR REPLACE VIEW detections_enriched AS
        WITH scored AS (
            SELECT d.*,
                   -- Rows imported together from one GT-marks sidecar flush
                   -- (ingest_gt.py) share the run-id family "gt_import_*" --
                   -- one run per provenance tag seen in that flush -- but
                   -- are one coherent per-frame snapshot: the labeller has
                   -- already resolved hand-vs-machine precedence per box
                   -- before writing the sidecar, so hand_label rows and the
                   -- machine rows they coexist with on the same frame must
                   -- win or lose canonical status *together*. Any other
                   -- run_id (e.g. a Roboflow dataset import "roboflow_v*")
                   -- is its own independent, competing batch.
                   CASE
                       WHEN d.run_id LIKE 'gt_import_%' THEN 'gt_import:' || d.game_id
                       ELSE d.run_id
                   END AS run_group,
                   (d.run_id LIKE 'gt_import_%') AS is_gt_import
            FROM detection d
        ),
        group_rank AS (
            SELECT game_id, frame_index, run_group,
                   RANK() OVER (
                       PARTITION BY game_id, frame_index
                       ORDER BY
                           -- A batch that contains any hand-labelled row
                           -- (human ground truth) always outranks a batch
                           -- that does not -- this is what makes a sidecar
                           -- flush win over a plain Roboflow import when
                           -- both cover the same frame.
                           bool_or(source = 'hand_label') DESC,
                           -- Among hand-label-containing batches, the GT-marks
                           -- sidecar flush (the labeller's live, per-box-
                           -- resolved snapshot) outranks a static Roboflow
                           -- dataset import -- the sidecar is the more
                           -- current, more granular source of truth.
                           bool_or(is_gt_import) DESC,
                           max(run_id) DESC
                   ) AS rnk
            FROM scored
            WHERE run_id <> '{BALL_CHECK_RUN_ID}'
            GROUP BY game_id, frame_index, run_group
        )
        SELECT s.game_id, s.frame_index, s.continuous_time_s, s.detection_id,
               s.source, s.run_id, s.label, s.confidence,
               s.bbox_x, s.bbox_y, s.bbox_w, s.bbox_h, s.mask_ref, s.track_id,
               s.is_interpolated, s.needs_review, s.reviewed, s.dataset_tag,
               f.frame_uri, f.is_broadcast, f.half, f.game_time_s,
               r.stage, r.model_name, r.model_version,
               (s.run_id = '{BALL_CHECK_RUN_ID}' OR coalesce(gr.rnk = 1, FALSE)) AS canonical
        FROM scored s
        JOIN frame f USING (game_id, frame_index)
        LEFT JOIN run r USING (run_id)
        LEFT JOIN group_rank gr USING (game_id, frame_index, run_group);
    """,
    """
    CREATE OR REPLACE VIEW frame_complete AS
        SELECT game_id, frame_index
        FROM frame_label_state
        WHERE state IN ('complete', 'absent') AND reason IS NULL
        GROUP BY game_id, frame_index
        HAVING count(DISTINCT cls_group) = 2;
    """,
    """
    CREATE OR REPLACE VIEW tracks_enriched AS
        SELECT d.*,
               t.label AS track_label,
               t.team_id, t.jersey_number, t.player_id,
               t.start_frame, t.end_frame,
               t.start_continuous_time_s, t.end_continuous_time_s,
               t.reid_parent_track_id
        FROM detection d
        JOIN track_meta t USING (game_id, source, run_id, track_id)
        WHERE d.track_id IS NOT NULL;
    """,
    """
    CREATE OR REPLACE VIEW frame_calibration_best AS
        WITH usable AS (
            SELECT c.*,
                   CASE
                       WHEN c.source = 'hand_label' THEN 1
                       WHEN c.review_status = 'accepted' THEN 2
                       ELSE 3
                   END AS tier_rank
            FROM calibration c
            -- failed/rejected rows (and anything without an H) never win; a frame
            -- flagged not_broadcast (by any row) has no calibration at all.
            WHERE c.H IS NOT NULL
              AND c.review_status NOT IN ('failed', 'rejected', 'not_broadcast', 'too_few_points')
              AND NOT EXISTS (
                  SELECT 1 FROM calibration nb
                  WHERE nb.game_id = c.game_id AND nb.frame_index = c.frame_index
                    AND nb.review_status = 'not_broadcast')
        ),
        ranked AS (
            SELECT u.*,
                   row_number() OVER (
                       PARTITION BY game_id, frame_index
                       ORDER BY tier_rank,
                                -- only unreviewed proposals compete on score
                                CASE WHEN tier_rank = 3 THEN quality END
                                    DESC NULLS LAST,
                                created_at DESC NULLS LAST,
                                run_id DESC, source
                   ) AS rn
            FROM usable u
        )
        SELECT game_id, frame_index, source, run_id,
               CASE tier_rank WHEN 1 THEN 'hand'
                              WHEN 2 THEN 'accepted'
                              ELSE 'proposed' END AS tier,
               H, h_convention, quality, mean_err_px, mean_err_m, distortion_k1,
               n_points, n_inliers, pitch_length, pitch_width,
               image_width, image_height, method, review_status, reviewed,
               origin_source, origin_run_id, origin_status,
               view_end, camera_side, created_at
        FROM ranked
        WHERE rn = 1;
    """,
    f"""
    CREATE OR REPLACE VIEW detections_on_pitch AS
        WITH anchored AS (
            SELECT d.game_id, d.frame_index, d.continuous_time_s, d.detection_id,
                   d.source, d.run_id, d.label, d.confidence, d.track_id,
                   CAST(d.bbox_x AS DOUBLE) + CAST(d.bbox_w AS DOUBLE) / 2.0
                       AS anchor_x,
                   -- PitchProjector anchors: ball centroid, everything else
                   -- bottom-centre of the box.
                   CASE WHEN d.label IN {_BALL_LABELS_SQL}
                        THEN CAST(d.bbox_y AS DOUBLE) + CAST(d.bbox_h AS DOUBLE) / 2.0
                        ELSE CAST(d.bbox_y AS DOUBLE) + CAST(d.bbox_h AS DOUBLE)
                   END AS anchor_y,
                   c.source AS cal_source, c.run_id AS cal_run_id,
                   c.tier AS cal_tier, c.H, c.quality,
                   COALESCE(c.distortion_k1, 0.0) AS k1,
                   CASE WHEN c.image_width > 0 AND c.image_height > 0
                        THEN CAST(c.image_width AS DOUBLE) / c.image_height
                        ELSE 16.0 / 9.0 END AS aspect,
                   COALESCE(c.pitch_length, 105.0) AS pitch_length,
                   COALESCE(c.pitch_width, 68.0) AS pitch_width
            FROM detection d
            LEFT JOIN frame_calibration_best c
                   ON c.game_id = d.game_id AND c.frame_index = d.frame_index
        ),
        -- Lens distortion (division model about the image centre, see
        -- footy_track.calibration.geometry): the stored H takes the *undistorted* point
        -- c + (p - c) / (1 + k1 r^2), r^2 = (2(x-.5))^2 + (2(y-.5)/aspect)^2. That direction is
        -- closed-form, so SQL can do it; k1 = 0 (or no calibration) leaves the anchor as is.
        undist AS (
            SELECT *,
                   CASE WHEN k1 = 0 THEN anchor_x ELSE 0.5 + (anchor_x - 0.5) / (1.0 + k1 * (
                       power(2.0 * (anchor_x - 0.5), 2) + power(2.0 * (anchor_y - 0.5) / aspect, 2))) END AS ux,
                   CASE WHEN k1 = 0 THEN anchor_y ELSE 0.5 + (anchor_y - 0.5) / (1.0 + k1 * (
                       power(2.0 * (anchor_x - 0.5), 2) + power(2.0 * (anchor_y - 0.5) / aspect, 2))) END AS uy
            FROM anchored
        ),
        proj AS (
            SELECT *,
                   H[1] * ux + H[2] * uy + H[3] AS px,
                   H[4] * ux + H[5] * uy + H[6] AS py,
                   H[7] * ux + H[8] * uy + H[9] AS pw
            FROM undist
        ),
        status AS (
            SELECT *,
                   CASE
                       WHEN H IS NULL THEN 'no_calibration'
                       WHEN quality IS NULL OR quality < {H_QUALITY_THRESHOLD!r}
                           THEN 'low_quality'
                       WHEN abs(pw) < 1e-12 THEN 'degenerate'
                       ELSE 'ok'
                   END AS projection_status
            FROM proj
        )
        -- NULL = no calibration at all; NaN = calibrated but unusable (same
        -- as PitchProjector.project_frame).
        SELECT game_id, frame_index, continuous_time_s, detection_id,
               source, run_id, label, confidence, track_id,
               anchor_x, anchor_y,
               CASE projection_status WHEN 'ok' THEN px / pw
                    WHEN 'no_calibration' THEN NULL
                    ELSE CAST('NaN' AS DOUBLE) END AS x_pitch,
               CASE projection_status WHEN 'ok' THEN py / pw
                    WHEN 'no_calibration' THEN NULL
                    ELSE CAST('NaN' AS DOUBLE) END AS y_pitch,
               CASE projection_status WHEN 'ok' THEN (px / pw + pitch_length / 2.0) / pitch_length
                    WHEN 'no_calibration' THEN NULL
                    ELSE CAST('NaN' AS DOUBLE) END AS x_pitch_norm,
               CASE projection_status WHEN 'ok' THEN (py / pw + pitch_width / 2.0) / pitch_width
                    WHEN 'no_calibration' THEN NULL
                    ELSE CAST('NaN' AS DOUBLE) END AS y_pitch_norm,
               projection_status,
               quality AS calibration_quality,
               cal_source AS calibration_source,
               cal_run_id AS calibration_run_id,
               cal_tier AS calibration_tier
        FROM status;
    """,
)

# Logical order in which tables are exported/imported as Parquet partitions.
TABLES: tuple[str, ...] = (
    "game",
    "run",
    "frame",
    "detection",
    "track_meta",
    "detection_review",
    "frame_label_state",
    "selected_frame",
    "player_check",
    "series",
    "calibration",
    "pitch_keypoint",
)
