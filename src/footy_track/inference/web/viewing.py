"""Routes and helpers for viewing results: content-versioned page assets, per-clip boxes, original videos."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response

from footy_track import match_video
from footy_track.inference.jobs import JobError, JobRunner

WEB_DIR = Path(__file__).parent
_ASSET_RE = re.compile(r'((?:src|href)=")/infer/static/([^"?]+)(?:\?[^"]*)?(")')
_hashes: dict[Path, tuple[tuple[int, int], str]] = {}
#: containers a browser can play as they are
PLAYABLE = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm"}


def _asset_hash(path: Path) -> str:
    st = path.stat()
    key = (st.st_mtime_ns, st.st_size)
    hit = _hashes.get(path)
    if hit is None or hit[0] != key:
        hit = _hashes[path] = (key, hashlib.sha1(path.read_bytes()).hexdigest()[:10])  # noqa: S324 - not security
    return hit[1]


def versioned_page(name: str, web_dir: Path = WEB_DIR) -> str:
    """The HTML page with ``?v=<content hash>`` on every static script / stylesheet URL.

    A changed file gets a new URL, so a browser that ignores revalidation (iPhone Safari) cannot keep a stale copy.
    """

    def add(m: re.Match) -> str:
        path = web_dir / m[2]
        version = f"?v={_asset_hash(path)}" if path.is_file() else ""
        return f"{m[1]}/infer/static/{m[2]}{version}{m[3]}"

    return _ASSET_RE.sub(add, (web_dir / name).read_text())


def _rows(path: Path):
    if not path.is_file():
        return
    with path.open() as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                continue  # a file still being written


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def clip_boxes(out_dir: Path) -> dict:
    """What the long view draws on the original video, compact: per clip frame the boxes, ball and camera."""
    frames: dict[int, list] = {}
    for r in _rows(out_dir / "tracklets.jsonl"):
        b = r["bbox"]
        frames.setdefault(r["frame_index"], []).append(
            [r["track_id"], 1 if r["tags"][0] == "referee" else 0, *(round(b[k], 4) for k in "xywh")]
        )
    ball = {
        r["frame_index"]: [round(r["bbox"][k], 4) for k in "xywh"]
        for r in _rows(out_dir / "ball_track.jsonl")
        if r.get("bbox")
    }
    cameras = {
        r["frame_index"]: r["H"] for r in _rows(out_dir / "calibration_frames.jsonl") if "H" in r
    }
    cal = _read_json(out_dir / "calibration.json") or {}
    teams = _read_json(out_dir / "teams.json")
    return {
        "frames": frames,
        "ball": ball,
        "cameras": cameras,
        "k1": (cal.get("rig") or {}).get("k1") or 0.0,
        "teams": None
        if not teams or "tracks" not in teams
        else {
            "colours": {k: v["colour"] for k, v in teams["teams"].items()},
            "tracks": teams["tracks"],
        },
    }


def create_router(runner: JobRunner, auth: list[Depends]) -> APIRouter:
    router = APIRouter(prefix="/infer")

    def _job(job_id: str) -> dict:
        try:
            return runner.get(job_id)
        except JobError as exc:
            raise HTTPException(404, "Not found.") from exc

    @router.get("/jobs/{job_id}/long")
    async def long_page(job_id: str) -> Response:
        return Response(versioned_page("long.html"), media_type="text/html")

    @router.get("/api/jobs/{job_id}/clips/{clip_id}/boxes.json", dependencies=auth)
    def boxes(job_id: str, clip_id: str, request: Request) -> Response:
        if clip_id not in {c["id"] for c in _job(job_id)["clips"]}:
            raise HTTPException(404, "Not found.")
        body = json.dumps(clip_boxes(runner.job_dir(job_id) / "out" / clip_id), separators=(",", ":")).encode()
        headers = {"Vary": "Accept-Encoding", "Cache-Control": "no-cache"}
        if "gzip" in request.headers.get("accept-encoding", ""):
            body = gzip.compress(body, 5)
            headers["Content-Encoding"] = "gzip"
        return Response(body, media_type="application/json", headers=headers)

    @router.api_route("/api/jobs/{job_id}/source.mp4", methods=["GET", "HEAD"], dependencies=auth)
    def source_video(job_id: str) -> FileResponse:
        """The job's own input video (uploads and whole-video jobs; pre-cut jobs have none)."""
        _job(job_id)
        path = runner.input_file(job_id)
        if path is None or not path.is_file() or path.suffix.lower() not in PLAYABLE:
            raise HTTPException(404, "This job has no video a browser can play.")
        return FileResponse(path, media_type=PLAYABLE[path.suffix.lower()])

    @router.get("/api/match-info/{key}", dependencies=auth)
    def match_info(key: str) -> Response:
        return match_video.info_response(key)

    @router.api_route("/api/match-video/{key}", methods=["GET", "HEAD"], dependencies=auth)
    def match_file(key: str) -> Response:
        return match_video.video_response(key)

    return router
