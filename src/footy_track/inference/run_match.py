"""Run one whole match on the inference service: the single way match runs are started.

    python -m footy_track.inference.run_match MATCH_KEY [--max-clips N] [--no-calibrate] [--fresh]

The Matches page's Run button and this command both call :func:`run_match`. The run is an
ordinary inference job (same pipeline, same job page, published to shared storage like any
other), so nothing here runs a model.

The GPU box only holds the matches it has been given, so the match's cut segments and the
match split register are copied to it first (rsync; a no-op for files already there).
Environment: ``FOOTY_INFER_UPSTREAM`` (service, default the desktop), ``FOOTY_INFER_BOX``
(ssh target, default ``george@<service host>``), ``FOOTY_INFER_BOX_DATA`` (its ``FOOTY_DATA``,
default ``heldout_data``), ``FOOTY_INFERENCE_TOKEN``. A service on this machine needs no copy.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from footy_track import match_splits
from footy_track.inference.heldout import CLIPS_DIR, match_source
from footy_track.splits import data_root

DEFAULT_UPSTREAM = "http://100.74.96.107:8080"
DEFAULT_BOX_DATA = "heldout_data"
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_SSH = "ssh -o BatchMode=yes -o ConnectTimeout=10"
_ATTEMPTS, _RETRY_S = 5, 20  # the desktop Wi-Fi drops; rsync resumes where it stopped


class RunError(RuntimeError):
    """The run could not be started; the message is meant for the person asking."""


def default_upstream() -> str:
    return (os.environ.get("FOOTY_INFER_UPSTREAM", "").strip() or DEFAULT_UPSTREAM).rstrip("/")


def _rsync(args: list[str]) -> None:
    cmd = ["rsync", "--timeout=60", "-e", _SSH, *args]
    for attempt in range(1, _ATTEMPTS + 1):
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if not done.returncode:
            return
        if attempt < _ATTEMPTS:
            time.sleep(_RETRY_S)
    raise RunError(f"copying to the inference box failed: {done.stderr.strip()[-500:]}")


def copy_to_box(key: str, root: Path, upstream: str) -> None:
    """Give the inference box the segments of ``key`` and the split register."""
    host = urlsplit(upstream).hostname or ""
    if host in _LOCAL_HOSTS:
        return
    box = os.environ.get("FOOTY_INFER_BOX", "").strip() or f"george@{host}"
    data = os.environ.get("FOOTY_INFER_BOX_DATA", "").strip() or DEFAULT_BOX_DATA
    dest = f"{data.rstrip('/')}/{key}/{CLIPS_DIR}"
    # -L: follow symlinked segments; --rsync-path creates the folder in the same connection
    # --delete: a re-cut must not leave old segments on the box
    _rsync(["-aL", "--partial", "--delete", f"--rsync-path=mkdir -p {shlex.quote(dest)} && rsync",
            f"{root / key / CLIPS_DIR}/", f"{box}:{dest}/"])
    register = match_splits.register_path()
    _rsync(["-a", str(register), f"{box}:{data.rstrip('/')}/{register.name}"])


def run_match(
    key: str,
    *,
    upstream: str | None = None,
    calibrate: bool = True,
    max_clips: int | None = None,
    fresh: bool = False,
    root: Path | None = None,
) -> dict:
    """Start (or reuse) the inference job of match ``key``; returns the job."""
    upstream = (upstream or default_upstream()).rstrip("/")
    root = root or data_root()
    if match_source(key, root) is None:
        raise RunError(
            f"{key!r} has no cut segments (with segments.json) under {root}; cut the match first"
        )
    token = os.environ.get("FOOTY_INFERENCE_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    params: dict = {"calibrate": calibrate, "fresh": fresh}
    if max_clips:
        params["max_clips"] = max_clips
    try:
        with httpx.Client(base_url=upstream, headers=headers, timeout=60) as client:
            listed = client.get("/infer/api/jobs")  # up and idle for this match, before copying
            listed.raise_for_status()
            for j in listed.json():
                if j.get("name") == key and j.get("status") in ("queued", "running"):
                    raise RunError(f"job {j['id']} is already running this match")
            copy_to_box(key, root, upstream)
            done = client.post(f"/infer/api/matches/{key}", params=params)
    except httpx.HTTPError as exc:
        raise RunError(f"the inference service at {upstream} is not answering: {exc}") from exc
    if done.status_code >= 400:
        try:
            detail = done.json().get("detail")
        except ValueError:
            detail = done.text[:300]
        raise RunError(f"the inference service refused the run: {detail}")
    return done.json()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("match")
    ap.add_argument("--upstream", default=None, help="inference service URL")
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="run again even if a result exists")
    args = ap.parse_args(argv)
    try:
        job = run_match(args.match, upstream=args.upstream, calibrate=not args.no_calibrate,
                        max_clips=args.max_clips, fresh=args.fresh)
    except RunError as exc:
        print(f"error: {exc}")
        return 1
    reused = " (existing result)" if job.get("reused") else ""
    print(f"job {job['id']} {job['status']}{reused}: {args.upstream or default_upstream()}/infer/jobs/{job['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
