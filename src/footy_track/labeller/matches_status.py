"""Per-match pipeline status for the ``/matches`` dashboard.

One row per match, one cell per stage (download, segments, detection, tracking, calibration,
projection). Everything is derived from cheap signals - small manifests, directory listings, the
inference service's job list - and the whole scan is cached for ``CACHE_TTL_S`` seconds. Prefect flow-run links
are best effort (read-only API, short timeout) and silently omitted when the API is unreachable.

Signals per stage (see ``scan`` below):

* download    ``full_matches/manifest.jsonl`` (latest record per post_url), ``work/locks/*.lock``
              (live lock => running, carries the Prefect run id), ``work/<host>/*.part`` (bytes),
              ``links/*.jsonl`` (queued, not started); pre-existing ``<match>/original_video/``.
              A done record whose mp4 is gone counts as done when it has an ``archived`` block (moved to S3).
* segments    ``clips/<prefix>_*.mp4``, ``<match>/broadcast_segments|split_video_broadcast_frames*/*.mp4``;
              total from ``clips/segments.json`` when present.
* detection, tracking, calibration, projection
              finished runs: the shared store, ``feature_store/inference/<run>/manifest.json``
              (``feature_store/inference_store.py``); queued/running: the inference service's jobs.
              Hand-accepted calibrations (``ball_gt_marks/calibration_gt``) are noted beside them.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
import urllib.request
from base64 import b64encode
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from footy_track.inference.heldout import match_source
from footy_track.labeller import infer_proxy

CACHE_TTL_S = 30
LOCK_STALE_S = 600  # matches footy_matches.LOCK_STALE_S (holder refreshes every 60 s)

#: Clip-name prefixes that differ from the match directory name.
PREFIX_ALIASES: dict[str, list[str]] = {
    "arsenal_mancity": ["mancity"],
    "arsenal_bournmouth_1st_half": ["arsenal_bournemouth_1st", "bournemouth_1st"],
    "arsenal_bournmouth_2nd_half": ["arsenal_bournemouth_2nd", "bournemouth_2nd"],
}

STAGES = ["download", "segments", "detection", "tracking", "calibration", "projection"]
#: Pipeline stage -> the store tables that show it was done.
STORE_STAGES = {
    "detection": {"detections"},
    "tracking": {"tracklets"},
    "calibration": {"calibration_frames", "match_calibration"},
    "projection": {"pitch_positions"},
}


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default))


def data_root() -> Path:
    return _env_path("FOOTY_DATA_DIR", "/mnt/storage/footy_data")


def prefect_api() -> str:
    return os.environ.get(
        "MATCHES_PREFECT_API", "http://100.99.17.97:4200/api"
    ).rstrip("/")


def _stage(
    state: str = "none",
    text: str = "",
    pct: float | None = None,
    run_id: str | None = None,
    **extra,
) -> dict:
    return {"state": state, "text": text, "pct": pct, "run_id": run_id, **extra}


def _hsize(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.0f} {u}" if u in ("B", "KB") else f"{n:.1f} {u}"
        n /= 1024
    return f"{n} B"


def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _iso_mtime(p: Path) -> str | None:
    try:
        return datetime.fromtimestamp(p.stat().st_mtime, UTC).isoformat(
            timespec="seconds"
        )
    except OSError:
        return None


def _names(d: Path) -> list[str]:
    """File names in ``d`` (empty when missing). One scandir, no per-file stat."""
    try:
        with os.scandir(d) as it:
            return [e.name for e in it]
    except OSError:
        return []


def _count(names: list[str], prefixes: list[str], suffix: str) -> int:
    pre = tuple(p + "_" for p in prefixes)
    return sum(1 for n in names if n.startswith(pre) and n.endswith(suffix))


# ------------------------------------------------------------------ Prefect (best effort)
SEGMENT_FLOW = "match-segment"
_STARTED_STATES = ["RUNNING", "COMPLETED", "FAILED", "CRASHED", "CANCELLED"]
_QUEUED_STATES = ("SCHEDULED", "PENDING")  # SCHEDULED includes the Late state
_api_cache: dict = {"t": 0.0, "runs": []}


def _auth_header() -> dict[str, str]:
    s = os.environ.get("PREFECT_API_AUTH_STRING", "")
    if not s:
        try:
            for line in (
                (Path.home() / "deploy" / "prefect.env").read_text().splitlines()
            ):
                if line.startswith("PREFECT_API_AUTH_STRING="):
                    s = line.split("=", 1)[1].strip().strip("\"'")
        except OSError:
            pass
    return {"Authorization": "Basic " + b64encode(s.encode()).decode()} if s else {}


def _fetch_runs(
    flow_names: list[str], states: list[str], sort: str, limit: int
) -> list[dict]:
    body = json.dumps(
        {
            "flows": {"name": {"any_": flow_names}},
            "flow_runs": {"state": {"type": {"any_": states}}},
            "sort": sort,
            "limit": limit,
        }
    ).encode()
    req = urllib.request.Request(
        prefect_api() + "/flow_runs/filter",
        data=body,
        headers={"content-type": "application/json", **_auth_header()},
    )
    with urllib.request.urlopen(req, timeout=3) as r:
        return [
            {
                "id": x["id"],
                "state": (x.get("state") or {}).get("type", ""),
                "state_name": (x.get("state") or {}).get("name", ""),
                "params": x.get("parameters") or {},
            }
            for x in json.load(r)
        ]


def _flow_runs() -> list[dict]:
    """Recent runs; cached, [] on any failure.

    ``match-download`` runs (started states only) come first, then
    ``match-segment`` runs in every state incl. queued ones (SCHEDULED/PENDING/LATE), newest
    expected-start first, tagged ``flow="match-segment"``. Queued runs have no start time, so
    the segment query sorts by expected start and is separate from the 200-run download query.
    """
    if time.time() - _api_cache["t"] < CACHE_TTL_S:
        return _api_cache["runs"]
    runs: list[dict] = []
    try:
        runs = _fetch_runs(
            ["match-download"],
            ["RUNNING", "COMPLETED", "FAILED", "CRASHED", "CANCELLED"],
            "START_TIME_DESC",
            200,
        )
    except Exception:  # noqa: BLE001 - links are optional
        runs = []
    with contextlib.suppress(Exception):  # links are optional
        runs += [
            {**r, "flow": SEGMENT_FLOW}
            for r in _fetch_runs(
                [SEGMENT_FLOW],
                ["SCHEDULED", "PENDING", *_STARTED_STATES],
                "EXPECTED_START_TIME_DESC",
                200,  # Prefect server max
            )
        ]
    _api_cache.update(t=time.time(), runs=runs)
    return runs


def _run_link(run_id: str | None) -> str | None:
    if not run_id:
        return None
    return prefect_api().removesuffix("/api") + "/runs/flow-run/" + run_id


def _find_run(runs: list[dict], **want) -> str | None:
    """Latest run (list is newest first) whose parameters equal all non-empty ``want`` values;
    a COMPLETED/RUNNING run beats a failed one."""
    hits = [
        r
        for r in runs
        if r.get("flow") != SEGMENT_FLOW  # segment runs have their own lookup
        and any(v and r["params"].get(k) == v for k, v in want.items())
    ]
    good = [r for r in hits if r["state"] in ("COMPLETED", "RUNNING")]
    return (good or hits or [{}])[0].get("id")


def _segment_run(runs: list[dict], key: str, have_segments: bool) -> dict | None:
    """Newest match-segment run for ``key`` (list is newest first). Once segments exist the run
    that completed them is the interesting one, so a COMPLETED run beats newer ones."""
    mine = [
        r
        for r in runs
        if r.get("flow") == SEGMENT_FLOW and r["params"].get("match") == key
    ]
    if have_segments:
        mine = [r for r in mine if r["state"] == "COMPLETED"] or mine
    return mine[0] if mine else None


# ------------------------------------------------------------------ downloads
_speed: dict[str, tuple[float, int, float | None]] = {}  # key -> (t, bytes, bytes/s)


def _slug(post_url: str) -> str:
    s = post_url.rstrip("/").rsplit("/", 1)[-1]
    return re.sub(r"-full-match", "", s)


def _abbr_match(slug: str, part_name: str) -> bool:
    """``arsenal-vs-chelsea-2026-27`` vs ``ars.v.che.full...rar.part``."""
    m = re.match(r"([a-z]{3})\.v\.([a-z]{3})\.", part_name.lower())
    sides = re.split(r"-vs-", slug)
    if not m or len(sides) != 2:
        return False
    a = re.sub(r"[^a-z]", "", sides[0])[:3]
    b = re.sub(r"[^a-z]", "", sides[1])[:3]
    return (a, b) == m.groups()


def _manifest(root: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    try:
        with open(root / "manifest.jsonl") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("post_url"):
                    out[r["post_url"]] = r
    except OSError:
        pass
    return out


def _locks(root: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    d = root / "work" / "locks"
    now = time.time()
    for n in _names(d):
        p = d / n
        j = _read_json(p)
        try:
            age = now - p.stat().st_mtime
        except OSError:
            continue
        if isinstance(j, dict) and j.get("post_url") and age < LOCK_STALE_S:
            out[j["post_url"]] = j
    return out


def _parts(root: Path) -> list[tuple[str, str, int, float]]:
    """(host, name, bytes, mtime) of every .part file."""
    out = []
    w = root / "work"
    for host in _names(w):
        if host == "locks":
            continue
        for n in _names(w / host):
            if n.endswith(".part"):
                try:
                    st = (w / host / n).stat()
                except OSError:
                    continue
                out.append((host, n, st.st_size, st.st_mtime))
    return out


def _download_rows(root: Path, runs: list[dict]) -> list[dict]:  # noqa: PLR0915
    man, locks, parts = _manifest(root), _locks(root), _parts(root)
    sizes = [
        r["size"] for r in man.values() if r.get("status") == "done" and r.get("size")
    ]
    typical = median(sizes) if sizes else None
    now = time.time()
    rows: list[dict] = []
    seen = set()

    def row(post_url: str, rec: dict | None, link: dict | None) -> dict:
        key = _slug(post_url)
        title = (rec or {}).get("title") or (link or {}).get("title") or key
        mp4 = (rec or {}).get("mp4")
        st = (rec or {}).get("status")
        lock = locks.get(post_url)
        dl: dict
        if st == "done":
            local = bool(mp4) and os.path.exists(mp4)
            archived = not local and bool((rec.get("archived") or {}).get("uri"))
            ok = local or archived
            dl = _stage(
                "done" if ok else "failed",
                f"{_hsize(rec.get('size') or 0)} - {rec.get('host') or rec.get('source', '')}".strip(
                    " -"
                )
                + (" (archived to S3)" if archived else "" if ok else " (mp4 missing)"),
                1.0 if ok else None,
                when=rec.get("finished"),
            )
            dl["run_id"] = _find_run(
                runs, url=rec.get("url") or rec.get("mega_url"), post_url=post_url
            )
        elif lock or st == "downloading":
            host = (lock or {}).get("host") or (rec or {}).get("host") or ""
            cand = [p for p in parts if p[0] == host and _abbr_match(key, p[1])]
            if not cand:  # fallback: the freshest part file on that host, only if not claimed by another lock
                cand = [
                    p
                    for p in parts
                    if p[0] == host
                    and now - p[3] < LOCK_STALE_S
                    and not any(_abbr_match(_slug(u), p[1]) for u in locks)
                ]
                cand = cand[:1]
            got = cand[0][2] if cand else 0
            speed = None
            if lock:
                t0, b0, s0 = _speed.get(key, (0.0, 0, None))
                if t0 and now - t0 >= 5 and got >= b0:
                    speed = (got - b0) / (now - t0)
                    _speed[key] = (now, got, speed)
                elif t0:
                    speed = s0
                else:
                    _speed[key] = (now, got, None)
            pct = min(got / typical, 0.99) if (typical and got) else None
            txt = f"{host} {_hsize(got)}" + (
                f" (~{pct:.0%} of typical {_hsize(typical)})" if pct is not None else ""
            )
            if speed:
                txt += f" at {speed / 1e6:.1f} MB/s"
            if lock:
                dl = _stage(
                    "running",
                    txt,
                    pct,
                    (lock or {}).get("run_id"),
                    when=(lock or {}).get("claimed"),
                )
            else:
                dl = _stage(
                    "partial",
                    "no live lock (stalled?) " + txt,
                    pct,
                    when=(rec or {}).get("started"),
                )
        elif st in ("partial", "failed"):
            dl = _stage(
                "failed",
                f"{st}: {((rec or {}).get('error') or '')[:100]}",
                when=(rec or {}).get("finished"),
            )
        else:
            dl = _stage("queued", "queued, not started")
        return {
            "key": key,
            "title": title,
            "source": Path(mp4).name
            if mp4
            else post_url.rstrip("/").rsplit("/", 1)[-1],
            "origin": "download",
            "mp4": mp4,
            "post_url": post_url,
            "stages": {"download": dl},
            "prefixes": [key] + ([Path(mp4).stem] if mp4 else []),
        }

    for url, rec in man.items():
        seen.add(url)
        rows.append(row(url, rec, None))
    links: dict[str, dict] = {}
    try:
        for lp in sorted((root / "links").glob("*.jsonl")):
            with open(lp) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("post_url") and r["post_url"] not in seen:
                        links.setdefault(r["post_url"], r)
    except OSError:
        pass
    for url, r in links.items():
        rows.append(row(url, None, r))
    return rows


# ------------------------------------------------------------------ existing matches + downstream stages
def _existing_rows(root: Path) -> list[dict]:
    rows = []
    for n in sorted(_names(root)):
        ov = root / n / "original_video"
        vids = [v for v in _names(ov) if not v.startswith(".")]
        if not vids:
            continue
        p = ov / vids[0]
        try:
            size = p.stat().st_size
        except OSError:
            size = 0
        rows.append(
            {
                "key": n,
                "title": n,
                "source": vids[0],
                "origin": "existing",
                "mp4": str(p),
                "post_url": None,
                "stages": {
                    "download": _stage(
                        "done",
                        f"original_video, {_hsize(size)}",
                        1.0,
                        when=_iso_mtime(p),
                    )
                },
                "prefixes": [n] + PREFIX_ALIASES.get(n, []),
            }
        )
    return rows


def _progress(state_done: int, total: int | None, noun: str) -> dict:
    if not state_done:
        return _stage("none", "")
    if total and state_done >= total:
        return _stage("done", f"{state_done}/{total} {noun}", 1.0)
    return _stage(
        "partial",
        f"{state_done}/{total} {noun}" if total else f"{state_done} {noun}",
        state_done / total if total else None,
    )


def _store_runs(root: Path) -> dict[str, list[dict]]:
    """``{match key: [run manifest]}`` of the shared store."""
    out: dict[str, list[dict]] = {}
    store = root / "feature_store" / "inference"
    for n in _names(store):
        if n.startswith("."):  # a publish still being copied in
            continue
        m = _read_json(store / n / "manifest.json")
        if isinstance(m, dict) and m.get("match_key") and m.get("tables"):
            out.setdefault(m["match_key"], []).append(m)
    return out


def _live_jobs() -> tuple[dict[str, dict], bool]:
    """``({match key: queued/running job}, whether any inference service answered)``."""
    jobs: dict[str, dict] = {}
    answered = False
    token = os.environ.get("FOOTY_INFERENCE_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for base in infer_proxy.upstreams().values():
        try:
            req = urllib.request.Request(base + "/infer/api/jobs", headers=headers)
            with urllib.request.urlopen(req, timeout=2) as r:  # noqa: S310
                listed = json.load(r)
        except Exception:  # noqa: BLE001 - the page must work with the GPU box off
            continue
        answered = True
        for j in listed:
            if j.get("source_kind") in ("heldout", "match") and j.get("status") in (
                "queued",
                "running",
            ):
                jobs.setdefault(j["name"], j)
    return jobs, answered


def _job_stage(job: dict, stage: str) -> dict | None:
    """The cell of a queued/running job, or None when the job will not produce this stage."""
    stages = job.get("stages") or {}
    part = stages.get("track" if stage in ("detection", "tracking") else "calibrate")
    if not part:
        return None
    href = f"/infer/jobs/{job['id']}"
    done, total = part.get("clips_done") or 0, part.get("clips_total") or 0
    if job["status"] == "queued" or not done:
        return _stage("queued", "queued on the inference service", job=href)
    return _stage(
        "running", f"{done}/{total} clips", done / total if total else None, job=href
    )


def _is_sample(run: dict) -> bool:
    opts = (run.get("config") or {}).get("options") or {}
    return bool(opts.get("max_frames")) or (opts.get("stride") or 1) > 1


def _run_stage(runs: list[dict], tables: set[str], total: int) -> dict:
    """The cell for the stored run that covers the most clips (newest among equals)."""
    have = [r for r in runs if tables & set(r["tables"])]
    if not have:
        return _stage("none", "")
    best = max(
        have,
        key=lambda r: (
            not _is_sample(r),
            len(r.get("clips") or []),
            r.get("created_at") or "",
        ),
    )
    cell = _progress(len(best.get("clips") or []), total or None, "clips")
    if _is_sample(best):  # every clip, but not every frame
        cell.update(state="partial", text=cell["text"] + " (sample of frames)")
    cell["text"] += f" - {best.get('model_id') or best.get('source')}"
    if len(have) > 1:
        cell["text"] += f" ({len(have)} runs)"
    cell["when"] = best.get("created_at")
    if best.get("source") == "web_job":
        cell["job"] = f"/infer/jobs/{best['run_id'].removeprefix('web_')}"
    return cell


def _fill_downstream(  # noqa: PLR0912
    rows: list[dict],
    root: Path,
    store: dict[str, list[dict]],
    jobs: dict[str, dict],
    runs: list[dict],
) -> None:
    clips = _names(root / "clips")
    seg_json = _read_json(root / "clips" / "segments.json") or {}
    seg_stems = Path(str(seg_json.get("source", ""))).stem
    accepted = _names(root / "ball_gt_marks" / "calibration_gt")

    for r in rows:
        pf = r["prefixes"]
        st = r["stages"]
        mdir = root / r["key"]
        # segments: best of every location; total only when clips/segments.json describes this match
        n_seg = max(
            [_count(clips, pf, ".mp4")]
            + [
                sum(1 for n in _names(mdir / sub) if n.endswith(".mp4"))
                for sub in ["broadcast_segments"]
                + [
                    d
                    for d in _names(mdir)
                    if d.startswith("split_video_broadcast_frames")
                ]
            ]
        )
        total = (
            seg_json.get("segments") and len(seg_json["segments"])
            if seg_stems and seg_stems.startswith(r["key"])
            else None
        )
        # Segments are "done" once their count is stable; we cannot know the true total for
        # most matches, so only mark done with a known total (segments.json) else show the count.
        if n_seg:
            seg = _progress(n_seg, total, "segments")
            if not total:
                seg = _stage("done", f"{n_seg} segments", 1.0)
        else:
            seg = _stage("none", "")
        srun = _segment_run(runs, r["key"], bool(n_seg))
        if srun and (n_seg or seg["state"] == "none"):
            seg["run_id"] = srun["id"]
            if not n_seg:
                if srun["state"] in _QUEUED_STATES:
                    late = srun.get("state_name") == "Late"
                    seg = _stage(
                        "queued",
                        "queued (waiting for GPU)" if late else "queued",
                        run_id=srun["id"],
                    )
                elif srun["state"] == "RUNNING":
                    seg = _stage("running", "segmenting", run_id=srun["id"])
                elif srun["state"] in ("FAILED", "CRASHED"):
                    seg = _stage(
                        "failed",
                        f"segment run {srun['state'].lower()}",
                        run_id=srun["id"],
                    )
                else:  # cancelled / completed without output: keep "none" but still link it
                    seg["run_id"] = srun["id"]
        st["segments"] = seg

        source = match_source(r["key"], root)  # what a Run would process
        r["runnable"] = len(source.clips) if source else 0
        job = jobs.get(r["key"])
        r["busy"] = bool(job)
        n_total = r["runnable"] or total or n_seg or 0
        for stage, tables in STORE_STAGES.items():
            cell = _job_stage(job, stage) if job and stage != "projection" else None
            st[stage] = cell or _run_stage(store.get(r["key"], []), tables, n_total)
        if n_acc := _count(accepted, pf, ".json"):
            cal = st["calibration"]
            cal["text"] = "; ".join(x for x in (cal["text"], f"{n_acc} hand-accepted") if x)


# ------------------------------------------------------------------ public API
_cache: dict = {"t": 0.0, "data": None}
_lock = threading.Lock()


def scan() -> dict:
    root = data_root()
    runs = _flow_runs()
    rows = _download_rows(root / "full_matches", runs) + _existing_rows(root)
    store, (jobs, service_up) = _store_runs(root), _live_jobs()
    known = {r["key"] for r in rows}
    # a match with results or a job but no video on this machine still gets its row
    rows += [
        {
            "key": k,
            "title": k,
            "source": "",
            "origin": "existing",
            "mp4": None,
            "post_url": None,
            "stages": {"download": _stage("none", "")},
            "prefixes": [k] + PREFIX_ALIASES.get(k, []),
        }
        for k in sorted((set(store) | set(jobs)) - known)
        if (root / k).is_dir()
    ]
    _fill_downstream(rows, root, store, jobs, runs)
    from footy_track import match_splits

    for r in rows:
        try:
            r["split"] = match_splits.split_for_match(r["key"], r.get("prefixes"))
        except match_splits.RegisterError:
            r["split"] = "unknown"
        for k in STAGES:
            r["stages"].setdefault(k, _stage("none", ""))
            r["stages"][k]["link"] = _run_link(r["stages"][k].get("run_id"))
        r.pop("prefixes", None)

    def rank(r: dict) -> tuple:
        s = [r["stages"][k]["state"] for k in STAGES]
        return (
            0
            if "running" in s
            else 1
            if r["origin"] == "download" and s[0] != "queued"
            else 2
            if r["origin"] == "existing"
            else 3,
            r["key"],
        )

    rows.sort(key=rank)
    return {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "stages": STAGES,
        "links_available": bool(runs),
        "inference_up": service_up,
        "matches": rows,
    }


def invalidate() -> None:
    """Forget the cached scan (a run was just started)."""
    _cache.update(t=0.0, data=None)


def get_status(force: bool = False) -> dict:
    with _lock:
        if force or _cache["data"] is None or time.time() - _cache["t"] >= CACHE_TTL_S:
            _cache.update(data=scan(), t=time.time())
        return _cache["data"]
