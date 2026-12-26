"""``/matches`` page and ``/api/matches``: per-match pipeline status (matches_status.py) and Run."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse

from footy_track.inference.heldout import match_source
from footy_track.inference.run_match import RunError, run_match
from footy_track.labeller import matches_status

router = APIRouter()
log = logging.getLogger(__name__)
_PAGE = Path(__file__).parent / "web" / "matches.html"
#: match key -> ``{"state": "starting"|"failed", "error": str}`` while/after a Run is being set up.
_starting: dict[str, dict] = {}
_starting_lock = threading.Lock()


@router.get("/matches", response_class=HTMLResponse)
async def matches_page() -> HTMLResponse:
    return HTMLResponse(
        _PAGE.read_text(), headers={"Cache-Control": "no-store, max-age=0"}
    )


@router.get("/api/matches")
def matches_api(refresh: bool = False) -> dict:
    # plain def: the scan does blocking file / HTTP IO, so FastAPI runs it in a worker thread.
    data = matches_status.get_status(force=refresh)
    rows = [{**r, "start": _starting.get(r["key"])} for r in data["matches"]]
    return {**data, "matches": rows}


def _start(key: str, root: Path, fresh: bool) -> None:
    try:
        run_match(key, fresh=fresh, root=root)
    except Exception as exc:  # noqa: BLE001 - shown on the page
        if not isinstance(exc, RunError):
            log.exception("could not start %s", key)
        _starting[key] = {"state": "failed", "error": str(exc)}
    else:
        _starting.pop(key, None)
    matches_status.invalidate()


@router.post("/api/matches/{key}/run", status_code=202)
def run_api(key: str, fresh: bool = False) -> dict:
    """Start in the background: copying a match to the inference box takes minutes."""
    root = matches_status.data_root()
    if match_source(key, root) is None:
        raise HTTPException(409, "This match has no cut segments to run.")
    with _starting_lock:
        if _starting.get(key, {}).get("state") == "starting":
            raise HTTPException(409, "This match is already being started.")
        _starting[key] = {"state": "starting", "error": None}
    threading.Thread(
        target=_start, args=(key, root, fresh), name=f"run-{key}", daemon=True
    ).start()
    return {"key": key}
