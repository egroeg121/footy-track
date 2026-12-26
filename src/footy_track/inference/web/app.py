"""FastAPI app for the inference web UI (see docs/inference-web.md).

A separate small app rather than a router on the labeller: it is meant to run
alone on the GPU machine, and importing the labeller pulls in its whole stack
(SAM/VitTrack labelling, the feature store, ...) that inference does not need.
``create_router`` is still a plain router, so it can be mounted into another
FastAPI app later.

Configuration is environment variables with CLI flags that override them:

``FOOTY_INFERENCE_JOBS_DIR``        job storage, default ``runs/web``
``FOOTY_INFERENCE_WEIGHTS``         detector checkpoint (default: the repo's current best)
``FOOTY_INFERENCE_DEVICE``          cuda / mps / cpu (default: auto)
``FOOTY_INFERENCE_MAX_UPLOAD_MB``   upload size limit, default 8192
``FOOTY_INFERENCE_TOKEN``           optional shared token for the API and downloads
``FOOTY_INFERENCE_DEMO_CLIP``       optional sample video behind the "Try a demo clip" button
``FOOTY_INFERENCE_PREVIEW``         ``0`` = do not make the small preview copies (default: on)
``FOOTY_INFERENCE_FAKE``            ``1`` = DEV ONLY fake detector and fixed-length cutter
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from footy_track.inference.calibration import known_grounds
from footy_track.inference.heldout import clip_times, cut_id, list_heldout, match_source
from footy_track.inference.jobs import (
    ALLOWED_EXTENSIONS,
    BadVideo,
    JobBusy,
    JobError,
    JobNotFound,
    JobRunner,
    NoProvenance,
    fake_detector_factory,
    make_chunk_segmenter,
    make_real_detector_factory,
    normalize_params,
    probe_video,
    weights_identifier,
)
from footy_track.inference.web import viewing
from footy_track.match_splits import RegisterError

WEB_DIR = Path(__file__).parent
DEFAULT_MAX_UPLOAD_MB = 8192
TOKEN_COOKIE = "footy_token"
_CHUNK = 1024 * 1024


def _token_ok(request: Request, token: str | None) -> bool:
    if not token:
        return True
    auth = request.headers.get("authorization", "")
    given = (
        auth[7:]
        if auth.lower().startswith("bearer ")
        else request.headers.get("x-footy-token")
        or request.query_params.get("token")
        or request.cookies.get(TOKEN_COOKIE)
        or ""
    )
    return hmac.compare_digest(given.encode(), token.encode())


def _safe_ext(name: str) -> str:
    ext = Path(name).suffix.lower()
    return ext if ext in ALLOWED_EXTENSIONS else ".mp4"


def _calibration_options(
    calibrate: bool, ground: str | None, source_key: str | None = None
) -> dict:
    """Job options for the optional calibration stage; empty (so old behaviour and old job files are unchanged) when off."""
    if not calibrate:
        return {}
    g = (ground or "").strip().lower()
    if g in ("", "unknown"):
        g = ""
    elif g != "auto" and g not in known_grounds():
        raise HTTPException(
            400,
            f"Unknown ground {ground!r}; use one of {known_grounds()}, 'auto' or 'unknown'.",
        )
    return {
        "calibrate": True,
        "ground": g or None,
        **({"source_key": source_key} if source_key else {}),
    }


def _link_input(src: Path, dest: Path) -> None:
    """Give a re-run its own path to the same input without re-uploading.

    A symlinked input (held-out video) is re-linked to the same target; a stored upload is
    hard-linked (survives deleting the old job) or, across filesystems, copied.
    """
    if src.is_symlink():
        dest.symlink_to(src.resolve())
        return
    try:
        os.link(src, dest)
    except OSError:
        shutil.copyfile(src, dest)


_INT_OVERRIDES = {
    "max_frames": (1, 10_000_000),
    "stride": (1, 1000),
    "max_clips": (1, 100_000),
}
_BOOL_OVERRIDES = ("calibrate", "estimate_rig", "person_only")


def _coerce_overrides(raw: dict) -> dict:
    """Validate re-run overrides (from query string and/or JSON body); only given keys appear."""
    out: dict = {}
    for k, v in raw.items():
        if k in _INT_OVERRIDES:
            if v in (None, "", "null"):
                if k == "stride":
                    raise HTTPException(422, "stride cannot be empty.")
                out[k] = None
                continue
            lo, hi = _INT_OVERRIDES[k]
            try:
                n = int(v)
            except (TypeError, ValueError):
                raise HTTPException(422, f"{k} must be an integer.") from None
            if not lo <= n <= hi:
                raise HTTPException(422, f"{k} must be between {lo} and {hi}.")
            out[k] = n
        elif k in _BOOL_OVERRIDES:
            if isinstance(v, bool):
                out[k] = v
            elif str(v).strip().lower() in ("1", "true", "yes", "on"):
                out[k] = True
            elif str(v).strip().lower() in ("0", "false", "no", "off"):
                out[k] = False
            else:
                raise HTTPException(422, f"{k} must be true or false.")
        elif k == "ground":
            out[k] = None if v is None else str(v)
    return out


def _clean_name(name: str) -> str:
    """Display name only: strip any directory part and control characters."""
    base = re.split(r"[\\/]", name)[-1]
    return re.sub(r"[\x00-\x1f\x7f]", "", base).strip()[:120] or "video"


class _Demo:
    """The optional demo clip. Only its display name and duration leave the server."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._info: dict | None = None

    def available(self) -> bool:
        return self.path is not None and self.path.is_file()

    def config(self) -> dict:
        if not self.available():
            return {"demo": False}
        if self._info is None:  # probe once
            try:
                duration = probe_video(self.path)["duration_s"]
            except BadVideo:
                duration = None
            self._info = {
                "demo_name": _clean_name(self.path.name),
                "demo_duration_s": duration,
            }
        return {"demo": True, **self._info}

    def start(self, runner: JobRunner, options: dict) -> dict:
        """Copy the clip into a new job and queue it, like an upload would."""
        job_id, dest = runner.allocate(
            _clean_name(self.path.name),
            _safe_ext(self.path.name),
            options,
            source={"kind": "demo"},
        )
        try:
            shutil.copyfile(self.path, dest)
            return runner.submit(job_id)
        except BadVideo as exc:
            runner.abort_upload(job_id)
            raise HTTPException(400, str(exc)) from exc
        except BaseException:
            runner.abort_upload(job_id)
            raise


def create_router(  # noqa: PLR0915 - one flat list of routes
    runner: JobRunner,
    *,
    max_upload_bytes: int,
    token: str | None = None,
    fake: bool = False,
    demo_clip: Path | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/infer")

    def require_token(request: Request) -> None:
        if not _token_ok(request, token):
            raise HTTPException(401, "A valid token is required.")

    auth = [Depends(require_token)]
    demo = _Demo(demo_clip)

    def _page(name: str) -> HTMLResponse:
        return HTMLResponse(viewing.versioned_page(name))

    @router.get("", response_class=HTMLResponse)
    async def upload_page() -> HTMLResponse:
        return _page("upload.html")

    @router.get("/jobs", response_class=HTMLResponse)
    async def jobs_page() -> HTMLResponse:
        return _page("jobs.html")

    @router.get("/jobs/{job_id}", response_class=HTMLResponse)
    async def job_page(job_id: str) -> HTMLResponse:
        return _page("job.html")

    @router.get("/api/config", dependencies=auth)
    async def config() -> dict:
        return {
            "max_upload_mb": max_upload_bytes // (1024 * 1024),
            "extensions": list(ALLOWED_EXTENSIONS),
            "fake": fake,
            "preview": runner.preview,
            "grounds": known_grounds(),
            **demo.config(),
        }

    @router.post("/api/jobs", dependencies=auth, status_code=201)
    async def create_job(
        request: Request,
        name: str = "video.mp4",
        max_frames: int | None = Query(None, ge=1, le=10_000_000),
        stride: int = Query(1, ge=1, le=1000),
        calibrate: bool = Query(
            False, description="calibrate the camera and project onto the pitch"
        ),
        ground: str | None = Query(
            None, description="ground with a camera rig, or 'auto' / 'unknown'"
        ),
    ) -> dict:
        """Upload a video as the raw request body (``curl --data-binary @file.mp4 URL``)."""
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_upload_bytes:
            raise HTTPException(
                413, f"File too large (limit {max_upload_bytes >> 20} MB)."
            )
        options = {
            "max_frames": max_frames,
            "stride": stride,
            **_calibration_options(calibrate, ground),
        }
        job_id, dest = runner.allocate(
            _clean_name(name), _safe_ext(name), options, source={"kind": "upload"}
        )
        size = 0
        try:
            with dest.open("wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > max_upload_bytes:
                        raise HTTPException(
                            413, f"File too large (limit {max_upload_bytes >> 20} MB)."
                        )
                    f.write(chunk)
            if size == 0:
                raise BadVideo("The upload was empty.")
            return runner.submit(job_id)
        except BadVideo as exc:
            runner.abort_upload(job_id)
            raise HTTPException(400, str(exc)) from exc
        except BaseException:
            runner.abort_upload(job_id)
            raise

    @router.post("/api/demo", dependencies=auth, status_code=201)
    async def create_demo_job(
        max_frames: int | None = Query(None, ge=1, le=10_000_000),
        stride: int = Query(1, ge=1, le=1000),
        calibrate: bool = Query(False),
        ground: str | None = Query(None),
    ) -> dict:
        """Start a normal job from the configured demo clip (no upload)."""
        if not demo.available():
            raise HTTPException(404, "No demo clip is available on this server.")
        return demo.start(
            runner,
            {
                "max_frames": max_frames,
                "stride": stride,
                **_calibration_options(calibrate, ground),
            },
        )

    @router.get("/api/heldout", dependencies=auth)
    async def list_heldout_matches() -> dict:
        """Held-out matches from the split register and what video each can run on."""
        try:
            return {"matches": [m.brief() for m in list_heldout()], "error": None}
        except RegisterError as exc:
            return {"matches": [], "error": str(exc)}

    def _heldout_source(key: str):
        try:
            source = next((m for m in list_heldout() if m.key == key), None)
        except RegisterError as exc:
            raise HTTPException(503, str(exc)) from exc
        if source is None:
            raise HTTPException(404, "Not a held-out match.")
        if source.kind is None:
            raise HTTPException(409, "No video is available for this match.")
        return source

    def _heldout_options(source, p: dict) -> dict:
        """Job options for a held-out run from user-facing params (see ``normalize_params``)."""
        options = {
            "max_frames": p["max_frames"],
            "stride": p["stride"],
            **_calibration_options(p["calibrate"], p["ground"] or "auto", source.key),
        }
        if p["calibrate"] and not p["estimate_rig"]:
            options["estimate_rig"] = False
        if p.get("person_only"):
            options["person_only"] = True
        if source.kind == "clips":
            options["max_clips"] = p["max_clips"]
        return options

    def _start_heldout(
        source, options: dict, rerun_of: str | None = None, kind: str = "heldout"
    ) -> dict:
        src = {"kind": kind, "key": source.key, "input_kind": source.kind}
        if source.kind == "clips":
            src["cut"] = cut_id(source)
        if source.kind == "clips":
            job_id = runner.allocate_clips(
                _clean_name(source.key),
                options,
                source.clips,
                clip_times(source),
                src,
                rerun_of,
            )
        else:
            job_id, dest = runner.allocate(
                _clean_name(source.key),
                _safe_ext(source.video.name),
                options,
                src,
                rerun_of,
            )
            dest.symlink_to(source.video.resolve())
        try:
            return runner.submit(job_id)
        except BadVideo as exc:
            raise HTTPException(400, str(exc)) from exc
        except BaseException:
            runner.abort_upload(job_id)
            raise

    @router.post("/api/heldout/{key}", dependencies=auth)
    async def create_heldout_job(
        key: str,
        response: Response,
        max_frames: int | None = Query(None, ge=1, le=10_000_000),
        stride: int = Query(1, ge=1, le=1000),
        max_clips: int | None = Query(None, ge=1, le=100_000),
        calibrate: bool = Query(
            False, description="calibrate the camera and project onto the pitch"
        ),
        ground: str | None = Query(
            None, description="override the ground (default: from the match name)"
        ),
        estimate_rig: bool = Query(
            True, description="unknown ground: estimate the rig from this match's clips"
        ),
        fresh: bool = Query(
            False,
            description="recompute even if a finished result with the same options exists",
        ),
    ) -> dict:
        """Start a job on a held-out match from the server's own video (no upload).

        Unless ``fresh``, an existing finished job with the same match, options, code version
        and weights is returned instead (200, ``reused: true``); a new job is 201.
        """
        source = _heldout_source(key)
        options = _heldout_options(
            source,
            {
                "max_frames": max_frames,
                "stride": stride,
                "max_clips": max_clips,
                "calibrate": calibrate,
                "ground": ground,
                "estimate_rig": estimate_rig,
            },
        )
        if not fresh:
            hit = runner.find_reusable(key, normalize_params(options), cut_id(source))
            if hit is not None:
                response.status_code = 200
                return {**hit, "reused": True}
        response.status_code = 201
        return {**_start_heldout(source, options), "reused": False}

    @router.get("/api/heldout/{key}/latest", dependencies=auth)
    async def latest_heldout_result(
        key: str,
        max_frames: int | None = Query(None, ge=1, le=10_000_000),
        stride: int = Query(1, ge=1, le=1000),
        max_clips: int | None = Query(None, ge=1, le=100_000),
        calibrate: bool = Query(False),
        ground: str | None = Query(None),
        estimate_rig: bool = Query(True),
    ) -> dict:
        """The finished job a Run with these options would reuse, if any."""
        source = _heldout_source(key)
        options = _heldout_options(
            source,
            {
                "max_frames": max_frames,
                "stride": stride,
                "max_clips": max_clips,
                "calibrate": calibrate,
                "ground": ground,
                "estimate_rig": estimate_rig,
            },
        )
        hit = runner.find_reusable(key, normalize_params(options), cut_id(source))
        job = None
        if hit is not None:
            job = {
                "id": hit["id"],
                "name": hit["name"],
                "created": hit["created"],
                "finished": hit["finished"],
                "params": hit["provenance"]["params"],
            }
        return {"job": job, "reuse_enabled": runner.reuse_enabled()}

    def _match(key: str):
        source = match_source(key)
        if source is None:
            raise HTTPException(404, "This server has no cut segments for that match.")
        return source

    @router.post("/api/matches/{key}", dependencies=auth)
    async def create_match_job(
        key: str,
        response: Response,
        max_clips: int | None = Query(None, ge=1, le=100_000),
        calibrate: bool = Query(True),
        fresh: bool = Query(False),
    ) -> dict:
        """Start a job on any match whose segments this server holds (``inference/run_match.py``)."""
        source = _match(key)
        busy = next(
            (
                j
                for j in runner.list()
                if j.get("source_kind") in ("heldout", "match")
                and j["name"] == _clean_name(key)
                and j["status"] in ("queued", "running")
            ),
            None,
        )
        if busy:
            raise HTTPException(409, f"Job {busy['id']} is already running this match.")
        options = _heldout_options(
            source,
            {
                "max_frames": None,
                "stride": 1,
                "max_clips": max_clips,
                "calibrate": calibrate,
                "ground": None,
                "estimate_rig": True,
            },
        )
        if not fresh:
            hit = runner.find_reusable(key, normalize_params(options), cut_id(source))
            if hit is not None:
                return {**hit, "reused": True}
        response.status_code = 201
        return {**_start_heldout(source, options, kind="match"), "reused": False}

    @router.get("/api/jobs", dependencies=auth)
    async def list_jobs() -> list[dict]:
        return runner.list()

    def _call(fn, *args):
        try:
            return fn(*args)
        except JobNotFound as exc:
            raise HTTPException(404, "Not found.") from exc
        except JobBusy as exc:
            raise HTTPException(409, str(exc)) from exc
        except JobError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/api/jobs/{job_id}", dependencies=auth)
    async def get_job(job_id: str) -> dict:
        return _call(runner.get, job_id)

    @router.post("/api/jobs/{job_id}/cancel", dependencies=auth)
    async def cancel_job(job_id: str) -> dict:
        return _call(runner.cancel, job_id)

    @router.post("/api/jobs/{job_id}/rerun", dependencies=auth, status_code=201)
    async def rerun_job(job_id: str, request: Request) -> dict:
        """Start a NEW job from the same source and options (optionally overridden).

        Overrides (query string and/or JSON body; body wins): calibrate, ground, max_frames,
        stride, max_clips, estimate_rig, person_only. The old job and its results are left untouched.
        """
        try:
            prov = runner.provenance(job_id)
        except NoProvenance as exc:
            raise HTTPException(409, str(exc)) from exc
        except JobNotFound as exc:
            raise HTTPException(404, "Not found.") from exc
        raw: dict = dict(request.query_params)
        if request.headers.get("content-length", "0") not in ("", "0"):
            try:
                body = json.loads(await request.body())
            except ValueError:
                raise HTTPException(400, "The body must be JSON.") from None
            if not isinstance(body, dict):
                raise HTTPException(400, "The body must be a JSON object.")
            raw.update(body)
        p = {**prov["params"], **_coerce_overrides(raw)}
        kind, key = prov["source"]["kind"], prov["source"].get("key")
        if kind in ("heldout", "match"):
            source = _heldout_source(key) if kind == "heldout" else _match(key)
            options = _heldout_options(
                source,
                {
                    **p,
                    "ground": p["ground"]
                    or ("unknown" if prov["params"]["calibrate"] else "auto"),
                },
            )
            return {**_start_heldout(source, options, job_id, kind), "reused": False}
        old = runner.input_file(job_id)
        if old is None:
            raise HTTPException(
                409, "The input video of this job is no longer on disk."
            )
        options = {
            "max_frames": p["max_frames"],
            "stride": p["stride"],
            **_calibration_options(p["calibrate"], p["ground"]),
        }
        if p["calibrate"] and not p["estimate_rig"]:
            options["estimate_rig"] = False
        if p.get("person_only"):
            options["person_only"] = True
        new_id, dest = runner.allocate(
            prov["name"], old.suffix, options, prov["source"], job_id
        )
        try:
            _link_input(old, dest)
            return runner.submit(new_id)
        except BadVideo as exc:
            raise HTTPException(400, str(exc)) from exc
        except BaseException:
            runner.abort_upload(new_id)
            raise

    @router.delete("/api/jobs/{job_id}", dependencies=auth, status_code=204)
    async def delete_job(job_id: str) -> None:
        _call(runner.delete, job_id)

    @router.get("/api/jobs/{job_id}/full.mp4", dependencies=auth)
    async def full_video(job_id: str) -> FileResponse:
        """The stitched whole video (overlay on tracked clips, plain elsewhere)."""
        return FileResponse(
            _call(runner.full_video_file, job_id), media_type="video/mp4"
        )

    @router.get("/api/jobs/{job_id}/full_preview.mp4", dependencies=auth)
    async def full_preview(job_id: str) -> FileResponse:
        """A small, quick-to-load copy of ``full.mp4`` for slow networks."""
        return FileResponse(
            _call(runner.full_preview_file, job_id), media_type="video/mp4"
        )

    @router.get("/api/jobs/{job_id}/clips/{clip_id}/{name}", dependencies=auth)
    async def clip_file(job_id: str, clip_id: str, name: str) -> FileResponse:
        path = _call(runner.clip_file, job_id, clip_id, name)
        media = {".mp4": "video/mp4", ".jsonl": "application/x-ndjson"}.get(
            path.suffix, "application/json"
        )
        return FileResponse(
            path,
            media_type=media,
            filename=f"{clip_id}_{name}"
            if name.endswith((".jsonl", ".json"))
            else None,
        )

    router_all = APIRouter()
    # first: its ``clips/<id>/boxes.json`` would otherwise be taken by the clip-file route
    router_all.include_router(viewing.create_router(runner, auth))
    router_all.include_router(router)
    return router_all


def create_app(
    runner: JobRunner,
    *,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_MB * 1024 * 1024,
    token: str | None = None,
    fake: bool = False,
    demo_clip: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Footy Track Inference")
    app.include_router(
        create_router(
            runner,
            max_upload_bytes=max_upload_bytes,
            token=token,
            fake=fake,
            demo_clip=demo_clip,
        )
    )
    app.mount("/infer/static", StaticFiles(directory=str(WEB_DIR)), name="infer-static")

    @app.middleware("http")
    async def revalidate_ui(request, call_next):
        """Make browsers check for a newer page / script, so an update never leaves a stale script running."""
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/infer") and not path.startswith("/infer/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.state.runner = runner

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/infer")

    return app


def build_from_args(
    argv: list[str] | None = None,
) -> tuple[FastAPI, argparse.Namespace]:
    env = os.environ.get
    ap = argparse.ArgumentParser(description="Footy Track inference web app")
    ap.add_argument(
        "--host", default="127.0.0.1", help="use 0.0.0.0 to serve a private network"
    )
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument(
        "--jobs-dir",
        type=Path,
        default=Path(env("FOOTY_INFERENCE_JOBS_DIR", "runs/web")),
    )
    ap.add_argument("--weights", type=Path, default=env("FOOTY_INFERENCE_WEIGHTS"))
    ap.add_argument("--device", default=env("FOOTY_INFERENCE_DEVICE"))
    ap.add_argument(
        "--max-upload-mb",
        type=int,
        default=int(env("FOOTY_INFERENCE_MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB)),
    )
    ap.add_argument(
        "--demo-clip",
        type=Path,
        default=Path(env("FOOTY_INFERENCE_DEMO_CLIP"))
        if env("FOOTY_INFERENCE_DEMO_CLIP")
        else None,
        help="sample video offered as a one-click demo on the upload page",
    )
    ap.add_argument(
        "--preview",
        action=argparse.BooleanOptionalAction,
        default=env("FOOTY_INFERENCE_PREVIEW", "1").strip().lower()
        not in ("0", "false", "no", "off", ""),
        help="also make small preview videos for slow networks (default: on)",
    )
    ap.add_argument(
        "--fake",
        action="store_true",
        default=env("FOOTY_INFERENCE_FAKE") == "1",
        help="DEV ONLY: fake detector and fixed-length cutter; no weights or GPU needed",
    )
    ap.add_argument(
        "--keep-jobs",
        type=int,
        default=int(env("FOOTY_INFERENCE_KEEP_JOBS") or 0) or None,
        help="retention: keep only the newest N finished jobs (default: off, never delete)",
    )
    ap.add_argument(
        "--keep-days",
        type=float,
        default=float(env("FOOTY_INFERENCE_KEEP_DAYS") or 0) or None,
        help="retention: delete finished jobs older than N days (default: off)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=int(env("FOOTY_INFERENCE_WORKERS") or 1),
        help="clips calibrated and rendered at once, each in its own process (default: 1, "
        "one clip at a time in the server process)",
    )
    args = ap.parse_args(argv)
    retention = {"keep_jobs": args.keep_jobs, "keep_days": args.keep_days}
    token = env("FOOTY_INFERENCE_TOKEN") or None

    if args.fake:
        runner = JobRunner(
            args.jobs_dir,
            detector_factory=fake_detector_factory,
            segmenter=make_chunk_segmenter(gap_frames=25),
            preview=args.preview,
            weights_id="fake-detector",
            workers=args.workers,
            **retention,
        )
    else:
        from footy_track.detectors.ultralytics import (  # noqa: PLC0415
            CURRENT_BEST_DETECTOR_CHECKPOINT,
        )
        from footy_track.utils import get_project_root  # noqa: PLC0415

        weights = args.weights or get_project_root() / CURRENT_BEST_DETECTOR_CHECKPOINT
        if not Path(weights).exists():
            ap.error(
                f"detector weights not found: {weights} "
                "(set FOOTY_INFERENCE_WEIGHTS or pass --weights; or --fake for a dev run)"
            )
        runner = JobRunner(
            args.jobs_dir,
            detector_factory=make_real_detector_factory(Path(weights), args.device),
            preview=args.preview,
            weights_id=weights_identifier(weights),
            workers=args.workers,
            **retention,
        )
    app = create_app(
        runner,
        max_upload_bytes=args.max_upload_mb * 1024 * 1024,
        token=token,
        fake=args.fake,
        demo_clip=args.demo_clip,
    )
    return app, args


def main(argv: list[str] | None = None) -> int:
    import uvicorn  # noqa: PLC0415

    app, args = build_from_args(argv)
    if args.demo_clip and not args.demo_clip.is_file():
        print("WARNING: demo clip not found; the demo button will be hidden.")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            "WARNING: listening beyond localhost. Uploads run on this machine's GPU; "
            "expose this only on a private network."
        )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0
