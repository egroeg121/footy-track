"""HTTP API of the ``/track_label`` page: boxes and window-scoped track ids of one window of a ``track_label`` job.

The page holds a whole window and posts the frames it changed; only the player side of those frames is rewritten in
the clip's GT sidecar (``track_gt.rewrite_frames``). The job decides the dataset and the frames: nothing outside the
window can be read or written. See README section 19s.
"""

from __future__ import annotations

import asyncio
import collections
import math
import re
import threading
from pathlib import Path

import cv2
from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response

from footy_track.labeller import datasets, hooks, jobs, review, track_gt
from footy_track.labeller.constants import PLAYER_LABELS, PROVENANCE_TAGS

router = APIRouter(prefix="/api/track_label")

_WRITE_LOCK = threading.Lock()
_MARKER_RE = re.compile(
    r"^(accepted_suggestion|human_checked|interpolated|copied|prefill:[a-z]{1,12})$"
)
_VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv")

#: windows whose decoded frames are kept in memory (a window of 200 1080p JPEGs is about 50 MB)
_CACHE_WINDOWS = 2
_JPEGS: collections.OrderedDict[tuple, dict[int, bytes]] = collections.OrderedDict()
_DECODE_LOCK = threading.Lock()


def _err(e: jobs.JobError) -> JSONResponse:
    return JSONResponse({"detail": e.detail, **e.extra}, status_code=e.status)


def _job(job_id: str) -> tuple[dict, datasets.Dataset]:
    job = jobs.resolve(job_id)
    if job["kind"] != "track_label":
        raise jobs.JobError(
            422, f"job {job_id} is a {job['kind']} job, not track_label"
        )
    try:
        return job, datasets.get(job["dataset"])
    except datasets.UnknownDatasetError:
        raise jobs.JobError(
            422, f"dataset {job['dataset']!r} is not in the registry"
        ) from None


def _window(job: dict, item: int) -> tuple[dict, list[int]]:
    if not 0 <= item < len(job["items"]):
        raise jobs.JobError(404, f"no window {item}")
    it = job["items"][item]
    return it, jobs._item_units("track_label", it)  # noqa: SLF001 - same package


def _video(ds: datasets.Dataset, clip: str) -> Path:
    for suffix in _VIDEO_SUFFIXES:
        if (path := ds.clips_dir / f"{clip}{suffix}").is_file():
            return path
    raise jobs.JobError(404, f"no video for clip {clip!r} in dataset {ds.name!r}")


def _sidecar(ds: datasets.Dataset, clip: str) -> Path:
    return ds.marks_dir / f"{jobs._gt_stem(ds.marks_dir, clip)}.jsonl"  # noqa: SLF001


def _lines(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


def _sessions(ds: datasets.Dataset, stem: str) -> list:
    from footy_track.labeller import server  # noqa: PLC0415, I001  (server imports this module)

    return [
        s
        for s in server.sessions_of(ds.name)
        if s.video_path is not None and s.video_path.stem == stem
    ]


def _view(item: int, it: dict, frames: list[int], lines: list[str]) -> dict:
    states = track_gt.parse_frames(lines, set(frames))
    data = {str(f): states.get(f) or track_gt.empty_frame() for f in frames}
    return {
        "item": item,
        "clip": it["clip"],
        "window_id": it["sampling"]["window_id"],
        "prefill": it["sampling"].get("player_prefill") or "shown",
        "frames": frames,
        "rev": track_gt.revision(lines, set(frames)),
        "data": data,
        "done": {f: track_gt.frame_done(s) for f, s in data.items()},
    }


@router.get("/{job_id}")
async def overview(job_id: str):
    """The job's windows with their progress."""

    def work():
        job, ds = _job(job_id)
        windows = []
        for i, it in enumerate(job["items"]):
            frames = jobs._item_units("track_label", it)  # noqa: SLF001
            states, _ = jobs.track_label_state(ds, it["clip"])
            windows.append(
                {
                    "item": i,
                    "window_id": it["sampling"]["window_id"],
                    "clip": it["clip"],
                    "n_frames": len(frames),
                    "done": sum(track_gt.frame_done(states.get(f)) for f in frames),
                }
            )
        return {
            "id": job["id"],
            "title": job["title"],
            "dataset": job["dataset"],
            "windows": windows,
        }

    try:
        return await asyncio.to_thread(work)
    except jobs.JobError as e:
        return _err(e)


@router.get("/{job_id}/window/{item}")
async def get_window(job_id: str, item: int):
    def work():
        job, ds = _job(job_id)
        it, frames = _window(job, item)
        _video(ds, it["clip"])
        path = _sidecar(ds, it["clip"])
        with _WRITE_LOCK:
            for session in _sessions(ds, path.stem):
                session.flush_pending()
            return _view(item, it, frames, _lines(path))

    try:
        return await asyncio.to_thread(work)
    except jobs.JobError as e:
        return _err(e)


def _clean_box(raw: object, what: str) -> dict:
    if not isinstance(raw, dict):
        raise jobs.JobError(422, f"{what} must be an object")
    label, prov = raw.get("label"), raw.get("provenance")
    if label not in PLAYER_LABELS:
        raise jobs.JobError(422, f"{what}.label must be one of {sorted(PLAYER_LABELS)}")
    if prov not in PROVENANCE_TAGS:
        raise jobs.JobError(
            422, f"{what}.provenance must be one of {sorted(PROVENANCE_TAGS)}"
        )
    try:
        xywh = {k: float(raw[k]) for k in "xywh"}
    except (KeyError, TypeError, ValueError):
        raise jobs.JobError(422, f"{what} needs numeric x, y, w, h") from None
    if (
        not all(math.isfinite(v) and 0 <= v <= 1 for v in xywh.values())
        or min(xywh["w"], xywh["h"]) <= 0
    ):
        raise jobs.JobError(
            422, f"{what} must be normalised (0..1) with positive w and h"
        )
    tid = raw.get("track_id")
    if tid is not None and track_gt.valid_id(tid) is None:
        raise jobs.JobError(422, f"{what}.track_id must be an integer >= 1 or null")
    markers = raw.get("markers") or []
    if not isinstance(markers, list) or not all(
        isinstance(m, str) and _MARKER_RE.match(m) for m in markers
    ):
        raise jobs.JobError(422, f"{what}.markers holds an unknown tag")
    return {"label": label, "provenance": prov, **xywh, "markers": markers,
            "track_id": tid if label in track_gt.ID_LABELS else None}  # fmt: skip


def _clean_updates(raw: object, frames: list[int]) -> dict[int, dict]:
    if not isinstance(raw, dict):
        raise jobs.JobError(422, "frames must be an object {frame: state}")
    out = {}
    for key, state in raw.items():
        if not str(key).isdigit() or int(key) not in frames:
            raise jobs.JobError(422, f"frame {key!r} is not part of this window")
        if not isinstance(state, dict) or not isinstance(state.get("boxes"), list):
            raise jobs.JobError(
                422, f"frames[{key}] must be {{boxes, complete, not_broadcast}}"
            )
        out[int(key)] = {
            "boxes": [
                _clean_box(b, f"frames[{key}].boxes[{i}]")
                for i, b in enumerate(state["boxes"])
            ],
            "complete": bool(state.get("complete")),
            "not_broadcast": bool(state.get("not_broadcast")),
        }
    return out


@router.post("/{job_id}/window/{item}")
async def save_window(job_id: str, item: int, body: dict):
    """Replace the posted frames. ``rev`` must be the one the page last read: 409 when the window changed since."""

    def work():
        job, ds = _job(job_id)
        it, frames = _window(job, item)
        updates = _clean_updates(body.get("frames"), frames)
        path = _sidecar(ds, it["clip"])
        with _WRITE_LOCK:
            sessions = _sessions(ds, path.stem)
            for session in sessions:
                session.flush_pending()
            lines = _lines(path)
            if body.get("rev") != track_gt.revision(lines, set(frames)):
                raise jobs.JobError(
                    409, "this window changed since the page read it: reload it"
                )
            new = track_gt.rewrite_frames(lines, updates)
            path.parent.mkdir(parents=True, exist_ok=True)
            review._write_text_atomic(path, "".join(f"{ln}\n" for ln in new))  # noqa: SLF001
            for session in sessions:
                session.reload_marks()
        jobs.invalidate_board_cache()
        for f, state in updates.items():
            if track_gt.frame_done(state):
                hooks.emit(
                    "track_label",
                    clip=it["clip"],
                    unit=f,
                    verdict="done",
                    dataset=ds.name,
                )
        view = _view(item, it, frames, new)
        return {"rev": view["rev"], "done": view["done"]}

    try:
        return await asyncio.to_thread(work)
    except jobs.JobError as e:
        return _err(e)


def _decode(path: Path, frames: list[int]) -> dict[int, bytes]:
    """The window's frames as JPEGs: one seek, then a sequential read (frames between strides are only grabbed)."""
    st = path.stat()
    key = (str(path), st.st_mtime_ns, tuple(frames))
    with _DECODE_LOCK:
        if (hit := _JPEGS.get(key)) is not None:
            _JPEGS.move_to_end(key)
            return hit
        out: dict[int, bytes] = {}
        want = set(frames)
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
            for f in range(frames[0], frames[-1] + 1):
                ok, image = cap.read()
                if not ok:
                    break
                if f in want:
                    ok, buf = cv2.imencode(
                        ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85]
                    )
                    if ok:
                        out[f] = buf.tobytes()
        finally:
            cap.release()
        _JPEGS[key] = out
        while len(_JPEGS) > _CACHE_WINDOWS:
            _JPEGS.popitem(last=False)
        return out


@router.get("/{job_id}/frame/{item}/{frame}.jpg")
async def frame_jpg(job_id: str, item: int, frame: int):
    def work():
        job, ds = _job(job_id)
        it, frames = _window(job, item)
        if frame not in frames:
            raise jobs.JobError(404, "not a frame of this window")
        return _decode(_video(ds, it["clip"]), frames).get(frame)

    try:
        data = await asyncio.to_thread(work)
    except jobs.JobError as e:
        return _err(e)
    if data is None:
        return Response(status_code=404)
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )
