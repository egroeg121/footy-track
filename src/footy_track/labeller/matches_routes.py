"""``/matches`` page and ``/api/matches``: per-match pipeline status (matches_status.py) and Run."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse

from footy_track.inference.run_match import RunError, run_match
from footy_track.labeller import matches_status

router = APIRouter()
_PAGE = Path(__file__).parent / "web" / "matches.html"


@router.get("/matches", response_class=HTMLResponse)
async def matches_page() -> HTMLResponse:
    return HTMLResponse(
        _PAGE.read_text(), headers={"Cache-Control": "no-store, max-age=0"}
    )


@router.get("/api/matches")
def matches_api(refresh: bool = False) -> dict:
    # plain def: the scan does blocking file / HTTP IO, so FastAPI runs it in a worker thread.
    return matches_status.get_status(force=refresh)


@router.post("/api/matches/{key}/run")
def run_api(key: str, fresh: bool = False) -> dict:
    # plain def: copying a match to the inference box takes a while.
    try:
        job = run_match(key, fresh=fresh, root=matches_status.data_root())
    except RunError as exc:
        raise HTTPException(409, str(exc)) from exc
    matches_status.invalidate()
    return {"job_id": job["id"], "reused": bool(job.get("reused"))}
