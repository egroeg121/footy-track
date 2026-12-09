"""Session state + JSONL-sidecar persistence for the labeller server.

``Session`` holds the single authoritative per-frame timeline; the JSONL
sidecar flush/restore format is specified in ``src/footy_track/labeller/README.md``
§§2–3 (LAB-1xx/2xx). ``server.py`` is the composition root and config surface: the GT-marks
directory comes from the session's dataset (``datasets.get(self.dataset)``),
resolved at call time, never captured at import time.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path

import cv2

from footy_track.labeller import datasets
from footy_track.labeller.constants import (
    BALL_LABELS,
    KNOWN_BOX_LABELS,
    NO_BALL_TAG,
    NOT_BROADCAST_TAG,
    PLAYERS_COMPLETE_TAG,
    PROV_LABELLER,
    PROVENANCE_TAGS,
    is_suggest_marker,
)
from footy_track.labeller.track_gt import ID_LABELS, id_of, line_id, with_id
from footy_track.labeller.video_utils import BackgroundLabeller, LabelledObject
from footy_track.schema import ObjectDetection


class Session:
    """Single-session server state with one authoritative per-frame timeline.

    ``timeline[i]`` is the list of boxes (ObjectDetection, normalized) for frame
    i, or None if that frame has never been populated. Every actor — YOLO,
    VitTrack, the user — writes here. Box provenance lives in
    ObjectDetection.model (PROV_*). Labeller boxes are ground truth and survive
    auto re-propagation.
    """

    def __init__(self, dataset: str | None = None) -> None:
        # Bound explicitly: the debounced flush runs on a plain timer thread
        # that does not inherit the request's dataset context. ``None`` follows
        # the registry default at call time.
        self.dataset = dataset
        self.bg = BackgroundLabeller()
        self.video_path: Path | None = None
        self.fps: float = 25.0
        self.total_frames: int = 0
        self.width: int = 0
        self.height: int = 0
        self.timeline: list[list[ObjectDetection] | None] = []
        self._tl_lock = threading.Lock()
        # no-ball frame set: frames explicitly marked as no-ball-visible
        self.no_ball_frames: set[int] = set()
        self.not_broadcast_frames: set[int] = set()
        self.players_complete_frames: set[int] = set()
        self._box_markers: dict[tuple, tuple[str, ...]] = {}
        # debounced JSONL flush
        self._flush_timer: threading.Timer | None = None
        self._flush_lock = threading.Lock()

    def flush_pending(self) -> None:
        """Run a debounced flush now, if one is waiting."""
        with self._flush_lock:
            timer = self._flush_timer
            if timer is None or not timer.is_alive():
                return
            timer.cancel()
        self._do_flush()

    def reload_marks(self) -> None:
        """Re-read the sidecar of the loaded clip after another writer changed it (``track_label``)."""
        if self.video_path is None:
            return
        with self._tl_lock:
            self.timeline = [None] * self.total_frames
        self.no_ball_frames = set()
        self.not_broadcast_frames = set()
        self.players_complete_frames = set()
        self._box_markers = {}
        self._load_existing_marks()

    def _marks_dir(self) -> Path:
        return datasets.get(self.dataset).marks_dir

    def load(self, video_path: str) -> dict:
        new_path = Path(video_path).expanduser()
        if not new_path.is_file():
            # check BEFORE touching state: a bad path must leave the current clip loaded, not point later
            # flushes at a sidecar named after the bad path (a mistyped / tooltip path once did exactly that)
            raise FileNotFoundError(new_path)
        self.bg.pause()
        self.bg = BackgroundLabeller()
        # Flush any pending edits for the previous clip before wiping state.
        self._do_flush()
        with self._flush_lock:
            if self._flush_timer:
                self._flush_timer.cancel()
                self._flush_timer = None
        self.video_path = new_path
        cap = cv2.VideoCapture(str(self.video_path))
        try:
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
        with self._tl_lock:
            self.timeline = [None] * self.total_frames
        self.no_ball_frames = set()
        self.not_broadcast_frames = set()
        self.players_complete_frames = set()
        self._box_markers = {}
        self._load_existing_marks()
        return {
            "fps": self.fps,
            "total_frames": self.total_frames,
            "width": self.width,
            "height": self.height,
        }

    def _load_existing_marks(self) -> None:
        """Populate timeline and no_ball/not_broadcast sets from existing JSONL sidecar."""
        if self.video_path is None:
            return
        jsonl_path = self._marks_dir() / f"{self.video_path.stem}.jsonl"
        if not jsonl_path.exists():
            return
        # Count marks we could not load. _do_flush rewrites the WHOLE file from
        # the timeline, so anything dropped here would be erased from disk on the
        # next flush. A wrong total_frames (unreadable video, dangling symlink)
        # drops EVERY mark and silently destroys the file — this is not
        # hypothetical: it truncated arsenal_example.jsonl from 3348 rows to 0.
        dropped = 0
        with jsonl_path.open() as f:
            for raw_line in f:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    d = json.loads(stripped)
                except json.JSONDecodeError:
                    dropped += 1
                    continue
                idx = int(d.get("frame_index", -1))
                if idx < 0 or idx >= self.total_frames:
                    dropped += 1
                    continue
                tags = d.get("tags") or []
                if PLAYERS_COMPLETE_TAG in tags:
                    # Its own bbox-less line; a frame may also carry box lines, so no early exit on the frame.
                    self.players_complete_frames.add(idx)
                    continue
                if NOT_BROADCAST_TAG in tags:
                    self.not_broadcast_frames.add(idx)
                    continue
                if NO_BALL_TAG in tags:
                    self.no_ball_frames.add(idx)
                    continue
                bbox = d.get("bbox")
                if bbox is None:
                    continue
                self._restore_box_line(idx, bbox, tags, d.get("track_id"))
        self._load_dropped = dropped
        if dropped:
            print(
                f"[load] {jsonl_path.name}: {dropped} mark(s) could not be loaded "
                f"(total_frames={self.total_frames}) — flushing is DISABLED for this "
                f"session so the sidecar is not overwritten with partial data.",
                flush=True,
            )

    def _restore_box_line(self, idx: int, bbox: dict | list, tags: list[str], track_id: object = None) -> None:
        """Rebuild one sidecar box line into the timeline, provenance intact."""
        if isinstance(bbox, dict):
            x, y, w, h = (
                float(bbox["x"]),
                float(bbox["y"]),
                float(bbox["w"]),
                float(bbox["h"]),
            )
        else:
            x, y, w, h = (float(v) for v in bbox)
        # Label is the first tag that is a known class (flush writes [label, model]).
        label = next((t for t in tags if t in KNOWN_BOX_LABELS), "in_play_ball")
        # Restore the saved provenance rather than promoting every box to
        # labeller GT — otherwise machine boxes (vittrack/yolo/sam3) become
        # "hand marks" after a reload and block re-propagation via the
        # GT-authoritative merge rule.
        provenance = next((t for t in tags if t in PROVENANCE_TAGS), PROV_LABELLER)
        box = ObjectDetection(
            label=label,
            confidence=1.0 if provenance == PROV_LABELLER else 0.5,
            x=x,
            y=y,
            w=w,
            h=h,
            model=provenance,
        )
        if (tid := line_id({"track_id": track_id}, label)) is not None:
            box = with_id(box, tid)
        # Marker tags (e.g. ``human_checked``) are everything after the label
        # and provenance. ObjectDetection is a shared frozen schema with no
        # slot for them, so keep them beside the timeline keyed by the box's
        # identity+geometry; a user edit that moves/relabels a box misses the
        # key and so (correctly) drops the marker.
        markers = tuple(t for t in tags if t not in (label, provenance))
        if markers:
            self._box_markers[_marker_key(idx, box)] = markers
        with self._tl_lock:
            if self.timeline[idx] is None:
                self.timeline[idx] = []
            self.timeline[idx].append(box)

    # --- timeline access -------------------------------------------------

    def get_frame(self, idx: int) -> list[ObjectDetection]:
        with self._tl_lock:
            if 0 <= idx < len(self.timeline) and self.timeline[idx] is not None:
                return list(self.timeline[idx])
            return []

    def set_frame(
        self,
        idx: int,
        boxes: list[ObjectDetection],
        markers: list[tuple[str, ...]] | None = None,
    ) -> None:
        """Overwrite a frame entirely (used by user edits / autodetect).

        ``markers`` (parallel to ``boxes``) registers marker tags for the new boxes, keyed like the ones restored
        from the sidecar, so they survive flush and reload (T-01).

        A box with unchanged geometry keeps the track id it had on this frame (callers that rebuild boxes do not
        have to know about ids)."""
        with self._tl_lock:
            if 0 <= idx < len(self.timeline):
                self.timeline[idx] = _carry_ids(self.timeline[idx] or [], boxes)
                for b, m in zip(boxes, markers or [], strict=False):
                    if m:
                        self._box_markers[_marker_key(idx, b)] = m

    def merge_propagated(self, idx: int, boxes: list[ObjectDetection]) -> bool:
        """Write propagated (vittrack/yolo) boxes, KEEPING any labeller ground truth.

        If the frame already has GT (labeller) boxes, propagated output is
        ignored entirely — GT is authoritative and should never be replaced or
        augmented. If the frame has no GT, write the propagated boxes.

        Returns True when GT was kept (i.e. the propagated boxes were discarded),
        so callers can surface which frames a run did not touch.
        """
        with self._tl_lock:
            if not (0 <= idx < len(self.timeline)):
                return False
            existing = self.timeline[idx] or []
            kept = [b for b in existing if b.model == PROV_LABELLER or id_of(b) is not None]
            if kept:
                # GT boxes (or track ids) exist — do not touch this frame at all.
                return True
            self.timeline[idx] = list(boxes)
            return False

    def seed_objects(self, idx: int) -> list[LabelledObject]:
        """Frame idx's boxes as LabelledObjects (abs xyxy) to seed propagation."""
        objs: list[LabelledObject] = []
        for b in self.get_frame(idx):
            objs.append(
                LabelledObject(
                    label=b.label,
                    bbox_xyxy_abs=(
                        b.x * self.width,
                        b.y * self.height,
                        (b.x + b.w) * self.width,
                        (b.y + b.h) * self.height,
                    ),
                )
            )
        return objs

    def frame_jpeg(self, idx: int) -> bytes | None:
        if self.video_path is None:
            return None
        cap = cv2.VideoCapture(str(self.video_path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok:
            return None
        ok, buf = cv2.imencode(".jpg", frame)
        return buf.tobytes() if ok else None

    # --- JSONL sidecar flush (debounced, 2 s) ----------------------------

    def schedule_flush(self) -> None:
        with self._flush_lock:
            if self._flush_timer:
                self._flush_timer.cancel()
            self._flush_timer = threading.Timer(2.0, self._do_flush)
            self._flush_timer.daemon = True
            self._flush_timer.start()

    def _do_flush(self) -> None:
        if self.video_path is None:
            return
        out_path = self._marks_dir() / f"{self.video_path.stem}.jsonl"
        # Refuse to rewrite a sidecar we could not fully load — a partial flush
        # would silently delete the marks that were dropped at load time.
        if getattr(self, "_load_dropped", 0):
            print(
                f"[flush] REFUSING to write {out_path.name}: "
                f"{self._load_dropped} mark(s) failed to load; writing would "
                f"destroy them. Fix the clip/total_frames, then reload.",
                flush=True,
            )
            return
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with self._tl_lock:
                timeline_snapshot = list(self.timeline)
            no_ball_snapshot = set(self.no_ball_frames)
            not_broadcast_snapshot = set(self.not_broadcast_frames)
            players_complete_snapshot = set(self.players_complete_frames)
            lines: list[str] = []
            for idx, boxes in enumerate(timeline_snapshot):
                if idx in players_complete_snapshot:
                    lines.append(_skip_marker_line(idx, PLAYERS_COMPLETE_TAG))
                if idx in not_broadcast_snapshot:
                    lines.append(_skip_marker_line(idx, NOT_BROADCAST_TAG))
                    continue
                if idx in no_ball_snapshot:  # a statement about the ball only: player boxes are kept
                    lines.append(_skip_marker_line(idx, NO_BALL_TAG))
                    boxes = [b for b in boxes or () if b.label not in BALL_LABELS]
                if boxes is None:
                    continue
                lines.extend(
                    _box_line(idx, b, self._box_markers.get(_marker_key(idx, b), ()))
                    for b in boxes
                )
            # Never silently replace real marks with nothing. A legitimate
            # "clear all" is still allowed, but the previous content is kept.
            if not lines and out_path.exists() and out_path.stat().st_size > 0:
                backup = out_path.with_suffix(f".jsonl.bak-{int(time.time())}")
                shutil.copy2(out_path, backup)
                print(
                    f"[flush] {out_path.name} is being emptied; previous "
                    f"content saved to {backup.name}",
                    flush=True,
                )
            # Atomic: a crash mid-write must not leave a truncated sidecar.
            payload = "\n".join(lines) + ("\n" if lines else "")
            tmp = out_path.with_suffix(".jsonl.tmp")
            with tmp.open("w") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, out_path)
        except Exception as exc:  # noqa: BLE001 — flush must never kill the server
            print(f"[flush] failed to write {out_path}: {exc}", flush=True)


def _skip_marker_line(idx: int, tag: str) -> str:
    return json.dumps({"frame_index": idx, "bbox": None, "center": None, "tags": [tag]})


def _marker_key(idx: int, b: ObjectDetection) -> tuple:
    return (idx, b.label, b.model, *(round(v, 5) for v in (b.x, b.y, b.w, b.h)))


def _box_line(idx: int, b: ObjectDetection, markers: tuple[str, ...] = ()) -> str:
    line = {
        "frame_index": idx,
        "bbox": {"x": b.x, "y": b.y, "w": b.w, "h": b.h},
        "center": {"x": b.x + b.w / 2, "y": b.y + b.h / 2},
        "tags": [b.label, b.model, *markers],
    }
    if (tid := id_of(b)) is not None and b.label in ID_LABELS:
        line["track_id"] = tid
    return json.dumps(line)


def _geometry(b: ObjectDetection) -> tuple:
    return tuple(round(v, 5) for v in (b.x, b.y, b.w, b.h))


def _carry_ids(previous: list[ObjectDetection], boxes: list[ObjectDetection]) -> list[ObjectDetection]:
    """``boxes``, each id-less player / referee box taking the id of the ``previous`` box with the same geometry."""
    ids = {_geometry(b): id_of(b) for b in previous if id_of(b) is not None}
    taken = {id_of(b) for b in boxes if id_of(b) is not None}
    out = []
    for b in boxes:
        tid = ids.get(_geometry(b)) if id_of(b) is None and b.label in ID_LABELS else None
        if tid is not None and tid not in taken:
            taken.add(tid)
            out.append(with_id(b, tid))
        else:
            out.append(b)
    return out


# ---------------------------------------------------------------------------
# Serialization helpers (normalized boxes over the wire; pixels server-side)
# ---------------------------------------------------------------------------


def markers_from_payload(items: list[dict]) -> list[tuple[str, ...]]:
    """Per payload item, the whitelisted marker tags (suggestion audit markers only) the client attached."""
    return [tuple(t for t in (it.get("markers") or []) if is_suggest_marker(t)) for it in items]


def boxes_from_payload(items: list[dict], provenance: str) -> list[ObjectDetection]:
    """Client boxes (normalized xywh + label) -> ObjectDetection with provenance.

    ``provenance`` is the fallback for items without a ``model`` field. Items
    that carry one keep it — so saving a frame promotes only the boxes the user
    actually touched (client stamps those "labeller"); untouched machine boxes
    keep their vittrack/yolo/sam3 tag.
    """
    return [
        with_id(
            ObjectDetection(
                label=it["label"],
                confidence=float(it.get("conf", 1.0)),
                x=max(0.0, min(1.0, it["x"])),
                y=max(0.0, min(1.0, it["y"])),
                w=max(0.0, min(1.0, it["w"])),
                h=max(0.0, min(1.0, it["h"])),
                model=it.get("model") or provenance,
            ),
            it.get("track_id"),
        )
        for it in items
    ]


def boxes_payload(boxes: list[ObjectDetection]) -> list[dict]:
    """ObjectDetection list -> normalized box dicts for the client (with source)."""
    return [
        {
            "label": b.label,
            "x": b.x,
            "y": b.y,
            "w": b.w,
            "h": b.h,
            "conf": b.confidence,
            "source": b.model,
            **({} if id_of(b) is None else {"track_id": id_of(b)}),
        }
        for b in boxes
    ]
