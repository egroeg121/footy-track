"""Original match videos, served for the inference app's long view.

A pre-cut held-out job only has its clips; the full matches live on whichever machine holds the recordings (merlin).
``FOOTY_MATCH_VIDEOS`` (default ``<data root>/match_videos.json``) maps a match key to its file::

    {"<key>": {"path": "/abs/match.mp4", "frame_offset": 1}}

``frame_offset``: clip frame ``k`` shows original frame ``start_frame + k + frame_offset`` (see
``scripts/build_match_video_map.py``, which verifies it). Only listed keys are ever served; no path reaches the browser.

Used by the inference app (``inference/web``) and, so the desktop needs no copy of the matches, answered by the
labeller's ``/infer`` proxy on the machine that has them. Keep the imports light.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi.responses import FileResponse, JSONResponse, Response

from footy_track.splits import data_root

ENV = "FOOTY_MATCH_VIDEOS"
PATH_PREFIXES = ("/infer/api/match-info/", "/infer/api/match-video/")


def map_path() -> Path:
    return Path(os.environ.get(ENV, "").strip() or data_root() / "match_videos.json")


def lookup(key: str) -> dict | None:
    """``{"path": Path, "frame_offset": int}`` of a listed match whose file is here, else ``None``."""
    try:
        entry = json.loads(map_path().read_text())[key]
        path = Path(entry["path"])
        if not path.is_file():
            return None
        return {"path": path, "frame_offset": int(entry.get("frame_offset", 0))}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def info_response(key: str) -> Response:
    hit = lookup(key)
    return JSONResponse(
        {"available": False} if hit is None else {"available": True, "frame_offset": hit["frame_offset"]},
        headers={"Cache-Control": "no-store"},
    )


def video_response(key: str) -> Response:
    hit = lookup(key)
    if hit is None:
        return JSONResponse({"detail": "No original video for this match on this server."}, 404)
    return FileResponse(hit["path"], media_type="video/mp4")  # FileResponse answers Range requests


def local_response(path: str) -> Response | None:
    """The answer for a ``match-info`` / ``match-video`` URL path when this machine has the match, else ``None``."""
    for prefix, respond in zip(PATH_PREFIXES, (info_response, video_response), strict=True):
        if path.startswith(prefix):
            key = path[len(prefix) :]
            return respond(key) if lookup(key) else None
    return None
