"""Whole-match inference results in shared storage, beside the feature store.

One *inference run* (a finished job of the inference web app, or a batch match run) is one directory::

    <feature_store dir>/inference/<run_id>/
        detections.parquet tracklets.parquet ball_track.parquet
        calibration_frames.parquet pitch_positions.parquet match_calibration.parquet   (those the run has)
        manifest.json          match, split, model, code version, config, clips, row counts

Model output is deliberately kept out of the ``detection`` table, where it would compete with labels in the
``canonical`` ranking. Rows share the labels' identity: ``game_id`` is the canonical clip id of the match
segment and ``frame_index`` the frame inside that clip.

    python -m footy_track.feature_store.inference_store publish JOB_DIR... --dest DEST
    python -m footy_track.feature_store.inference_store publish --jobs-dir runs/web --dest DEST   # catch-up
    python -m footy_track.feature_store.inference_store publish-batch --match KEY --labels DIR --dest DEST
    python -m footy_track.feature_store.inference_store register [--db PATH]

``DEST`` (or env ``FOOTY_INFERENCE_PUBLISH_DEST``) is the ``inference/`` directory, local or ``host:path``.
``register`` makes the published runs queryable (tables ``inference_run`` / ``inference_clip`` and the
``inference_*`` views); ``ingest_all`` runs it nightly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from footy_track import match_splits as ms
from footy_track import splits
from footy_track.clip_id import canonical_clip_id
from footy_track.feature_store.lock import default_db_path, store_lock
from footy_track.feature_store.store import FeatureStore

log = logging.getLogger(__name__)

ENV_DEST = "FOOTY_INFERENCE_PUBLISH_DEST"
MANIFEST = "manifest.json"
STAGING = ".staging"
WEB_JOB, BATCH = "web_job", "batch"
WORK_PREFIX = "inference-export-"
STALE_S = (
    24 * 3600
)  # no publish lives this long (the hook's is killed after PUBLISH_TIMEOUT_S)
PUBLISH_TIMEOUT_S = 6 * 3600
UNKNOWN = "unknown"

_BOX = "STRUCT(x DOUBLE, y DOUBLE, w DOUBLE, h DOUBLE)"
_POINT = "STRUCT(x DOUBLE, y DOUBLE)"
_BOX_COLS = "bbox.x AS bbox_x, bbox.y AS bbox_y, bbox.w AS bbox_w, bbox.h AS bbox_h"
_CENTRE_COLS = "center.x AS center_x, center.y AS center_y"

#: table -> (JSON keys and types of one source line, the parquet columns selected from them)
JSONL_TABLES: dict[str, tuple[dict[str, str], str]] = {
    "detections": (
        {
            "frame_index": "INTEGER",
            "bbox": _BOX,
            "center": _POINT,
            "tags": "VARCHAR[]",
            "confidence": "DOUBLE",
            "model_id": "VARCHAR",
            "run_id": "VARCHAR",
            "reviewed": "BOOLEAN",
        },
        f"frame_index, tags[1] AS label, {_BOX_COLS}, {_CENTRE_COLS}, confidence, tags, model_id, "
        "j.run_id AS model_run_id, reviewed",
    ),
    "tracklets": (
        {
            "frame_index": "INTEGER",
            "track_id": "INTEGER",
            "tags": "VARCHAR[]",
            "bbox": _BOX,
            "confidence": "DOUBLE",
            "is_interpolated": "BOOLEAN",
        },
        f"frame_index, track_id, tags[1] AS label, {_BOX_COLS}, confidence, tags, is_interpolated",
    ),
    "ball_track": (
        {
            "frame_index": "INTEGER",
            "track_id": "INTEGER",
            "source": "VARCHAR",
            "bbox": _BOX,
            "center": _POINT,
            "confidence": "DOUBLE",
        },
        f"frame_index, track_id, source AS ball_source, {_BOX_COLS}, {_CENTRE_COLS}, confidence",
    ),
    "calibration_frames": (
        {
            "frame_index": "INTEGER",
            "state": "VARCHAR",
            "q": "DOUBLE",
            "pan_deg": "DOUBLE",
            "tilt_deg": "DOUBLE",
            "f_px": "DOUBLE",
            "H": "DOUBLE[]",
        },
        "frame_index, state, q, pan_deg, tilt_deg, f_px, H",
    ),
    "pitch_positions": (
        {
            "frame_index": "INTEGER",
            "t_s": "DOUBLE",
            "cal": "VARCHAR",
            "q": "DOUBLE",
            "objects": "STRUCT(id INTEGER, kind VARCHAR, x DOUBLE, y DOUBLE, sigma_m DOUBLE, "
            "in_pitch BOOLEAN, flag VARCHAR, team VARCHAR)[]",
            "ball": "STRUCT(x DOUBLE, y DOUBLE, conf DOUBLE, source VARCHAR, sigma_m DOUBLE, "
            "shift_per_m DOUBLE, height STRUCT(state VARCHAR, reason VARCHAR, x DOUBLE, y DOUBLE, "
            "z DOUBLE, z_sigma_m DOUBLE))",
        },
        "frame_index, t_s, cal, q, objects, ball",
    ),
}
#: parquet table -> view name in the store (``match_calibration`` comes from the batch calibration parquet)
VIEWS = {
    "detections": "inference_detection",
    "tracklets": "inference_tracklet",
    "ball_track": "inference_ball_track",
    "calibration_frames": "inference_calibration_frame",
    "pitch_positions": "inference_pitch_position",
    "match_calibration": "inference_match_calibration",
}

DDL = (
    """CREATE TABLE IF NOT EXISTS inference_run (
        run_id VARCHAR PRIMARY KEY, match_key VARCHAR, split VARCHAR NOT NULL, source VARCHAR NOT NULL,
        model_id VARCHAR NOT NULL, weights VARCHAR NOT NULL, code_version VARCHAR NOT NULL,
        config VARCHAR NOT NULL, created_at TIMESTAMP NOT NULL, path VARCHAR NOT NULL,
        n_clips INTEGER NOT NULL, row_counts VARCHAR NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS inference_clip (
        run_id VARCHAR NOT NULL, game_id VARCHAR NOT NULL, clip_id VARCHAR NOT NULL, split VARCHAR NOT NULL,
        start_s DOUBLE, end_s DOUBLE, frame_count INTEGER, PRIMARY KEY (run_id, game_id))""",
)


class ExportError(RuntimeError):
    """A run cannot be stored faithfully (unmapped clip, unknown fields, lost rows)."""


def _q(value: object) -> str:
    """``value`` as a DuckDB string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def _iso(epoch: float | None) -> str:
    when = datetime.fromtimestamp(epoch, UTC) if epoch else datetime.now(UTC)
    return when.isoformat(timespec="seconds")


def match_split(match_key: str | None, game_id: str | None = None) -> str:
    """The split authority's answer, ``unknown`` when the match is unknown (never silently ``train``)."""
    if not match_key or ms.split_for_match(match_key) == "unassigned":
        return UNKNOWN
    return splits.split_of(match_key, game_id)


# --------------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------------
def _scan_jsonl(path: Path, keys: Iterable[str]) -> int:
    """Non-blank lines of ``path``; raises if its first row has a field the parquet schema would drop."""
    n = 0
    with path.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            if not n and (unknown := set(json.loads(line)) - set(keys)):
                raise ExportError(
                    f"{path}: unknown fields {sorted(unknown)}; add them to JSONL_TABLES"
                )
            n += 1
    return n


def _connect(work: Path) -> duckdb.DuckDBPyConnection:
    # small on purpose: this runs beside live inference on the GPU box
    con = duckdb.connect(
        config={
            "threads": 2,
            "memory_limit": "2GB",
            "temp_directory": str(work / ".duckdb"),
        }
    )
    con.execute("SET enable_progress_bar = false")  # would flood the service log
    return con


def _write_jsonl_table(
    con: duckdb.DuckDBPyConnection,
    table: str,
    files: list[tuple[Path, str, str]],
    run_id: str,
    out: Path,
) -> int:
    """``files`` = ``[(jsonl, game_id, clip_id)]`` -> ``out/<table>.parquet``; returns the rows written."""
    keys, select = JSONL_TABLES[table]
    if len({g for _, g, _ in files}) != len(files):
        raise ExportError(
            f"{table}: two clip files share a game_id: {[str(f[0]) for f in files]}"
        )
    expected = sum(_scan_jsonl(p, keys) for p, _, _ in files)
    con.execute(
        "CREATE OR REPLACE TEMP TABLE clip_file (filename VARCHAR, game_id VARCHAR, clip_id VARCHAR)"
    )
    con.executemany(
        "INSERT INTO clip_file VALUES (?,?,?)", [(str(p), g, c) for p, g, c in files]
    )
    columns = ", ".join(f"{_q(k)}: {_q(v)}" for k, v in keys.items())
    listing = ", ".join(_q(p) for p, _, _ in files)
    target = out / f"{table}.parquet"
    con.execute(
        f"COPY (SELECT {_q(run_id)} AS run_id, game_id, clip_id, {select} "
        f"FROM read_json([{listing}], format='newline_delimited', columns={{{columns}}}, filename=true) AS j "
        f"JOIN clip_file USING (filename)) TO {_q(target)} (FORMAT parquet, COMPRESSION zstd)"
    )
    rows = con.execute(f"SELECT count(*) FROM read_parquet({_q(target)})").fetchone()[0]
    if rows != expected:
        raise ExportError(f"{table}: {rows} rows written, {expected} source lines")
    return rows


def _write_manifest(out: Path, manifest: dict) -> None:
    tmp = out / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1) + "\n")
    os.replace(tmp, out / MANIFEST)


def _job_match(job: dict) -> tuple[str | None, bool]:
    """``(match key or None, whether the clips are pre-cut match segments)``."""
    source = (job.get("provenance") or {}).get("source") or {}
    precut = bool(job.get("precut")) or source.get("input_kind") == "clips"
    key = source.get("key") or job["options"].get("source_key")
    if not key and precut:  # jobs from before provenance are named after the match
        key = job.get("name")
    return key, precut


def _segment_ids(
    match_key: str, data_root: Path
) -> dict[tuple[float, float], tuple[str, int]]:
    """``{(start_s, end_s): (canonical clip id, frame count)}`` from the match's ``segments.json``."""
    path = data_root / match_key / "split_video_broadcast_frames" / "segments.json"
    if not path.is_file():
        raise ExportError(
            f"no {path}: cannot give the clips of {match_key!r} their match identity"
        )
    out = {}
    for s in json.loads(path.read_text())["segments"]:
        times = (round(float(s["start_s"]), 2), round(float(s["end_s"]), 2))
        if times in out:
            raise ExportError(f"{path}: two segments at {times}")
        out[times] = (canonical_clip_id(s["file"]), int(s["frame_count"]))
    return out


def web_run_id(job_dir: Path) -> str:
    return f"web_{Path(job_dir).name}"


def _one_or_all(values: Iterable[object]) -> str:
    """The distinct non-empty values, joined (normally one)."""
    return ",".join(sorted({str(v) for v in values if v})) or UNKNOWN


def export_job(job_dir: Path, out_root: Path, *, data_root: Path | None = None) -> Path:
    """A finished web job -> ``out_root/web_<job id>/``. Only reads ``job_dir``."""
    job_dir = Path(job_dir).resolve()
    job = json.loads((job_dir / "job.json").read_text())
    if job["status"] != "done":
        raise ExportError(f"job {job['id']} is {job['status']}, not done")
    run_id = web_run_id(job_dir)
    match_key, precut = _job_match(job)
    # jobs over match segments record each clip's file name; older ones are placed by their times
    unnamed = any(
        not c.get("source_file") for c in job["clips"] if c["status"] == "done"
    )
    segments = (
        _segment_ids(match_key, data_root or splits.data_root())
        if precut and match_key and unnamed
        else None
    )
    clips, summaries = [], []
    for clip in job["clips"]:
        if clip["status"] != "done":
            continue
        cid = clip["id"]
        if precut and match_key and clip.get("source_file"):
            game_id = canonical_clip_id(clip["source_file"])
        elif (
            segments is None
        ):  # cut from a whole video: these clips exist in this job only
            game_id = f"{job['id']}_{cid}"
        else:
            found = segments.get((round(clip["start_s"], 2), round(clip["end_s"], 2)))
            if found is None or abs(found[1] - clip["frame_count"]) > 1:
                raise ExportError(
                    f"job {job['id']} clip {cid} ({clip['start_s']}-{clip['end_s']}s, {clip['frame_count']} "
                    f"frames) matches no segment of {match_key}"
                )
            game_id = found[0]
        clips.append(
            {
                "game_id": game_id,
                "clip_id": cid,
                "start_s": clip["start_s"],
                "end_s": clip["end_s"],
                "frame_count": clip["frame_count"],
            }
        )
        summary = job_dir / "out" / cid / "summary.json"
        summaries.append(
            json.loads(summary.read_text())
            if summary.is_file()
            else clip.get("summary") or {}
        )
    if not clips:
        raise ExportError(f"job {job['id']} has no finished clips")
    prov = job.get("provenance") or {}
    out = Path(out_root) / run_id
    out.mkdir(parents=True)
    tables = {}
    with _connect(out_root) as con:
        for table in JSONL_TABLES:
            files = [
                (
                    job_dir / "out" / c["clip_id"] / f"{table}.jsonl",
                    c["game_id"],
                    c["clip_id"],
                )
                for c in clips
            ]
            files = [f for f in files if f[0].is_file()]
            if files:
                tables[table] = _write_jsonl_table(con, table, files, run_id, out)
    _write_manifest(
        out,
        {
            "schema": 1,
            "run_id": run_id,
            "source": WEB_JOB,
            "match_key": match_key,
            "split": match_split(match_key),
            "model_id": _one_or_all(s.get("model_id") for s in summaries),
            "weights": prov.get("weights_id")
            or _one_or_all(s.get("checkpoint") for s in summaries),
            "code_version": prov.get("code_version")
            or _one_or_all(s.get("git_sha") for s in summaries),
            "config": {
                "options": job["options"],
                "pipeline": summaries[0].get("config"),
                "rig": job.get("rig"),
            },
            "created_at": _iso(job.get("created")),
            "exported_at": _iso(None),
            "job": {
                "id": job["id"],
                "name": job.get("name"),
                "provenance": prov or None,
            },
            "clips": clips,
            "tables": tables,
        },
    )
    return out


def _batch_files(
    match_key: str, labels: Path | None, tracklets: Path | None
) -> dict[str, list[tuple[Path, str, str]]]:
    """``{table: [(jsonl, game_id, clip stem)]}``: this match's files in the batch output directories."""
    files: dict[str, list[tuple[Path, str, str]]] = {}
    for table, folder in (("detections", labels), ("tracklets", tracklets)):
        for path in sorted(Path(folder).resolve().glob("*.jsonl")) if folder else []:
            if splits.match_key_of(path.stem) == match_key:
                files.setdefault(table, []).append(
                    (path, canonical_clip_id(path.stem), path.stem)
                )
    return files


def batch_run_id(
    match_key: str,
    *,
    labels: Path | None = None,
    tracklets: Path | None = None,
    calibration: Path | None = None,
) -> str:
    """Names the model run and a hash of every input's content, so a re-solve or re-track is a new run."""
    if not labels and not calibration:
        raise ExportError("a batch run needs machine labels or a calibration parquet")
    if labels:
        model_run = json.loads((Path(labels) / "_manifest.json").read_text())["run_id"]
    else:
        model_run = (
            "calibration-"
            + json.loads(_calibration_manifest(calibration).read_text())["version_id"]
        )
    inputs = [
        (t, f[0])
        for t, listed in _batch_files(match_key, labels, tracklets).items()
        for f in listed
    ]
    inputs += [("calibration", Path(calibration))] if calibration else []
    digest = hashlib.sha256()
    for table, path in inputs:
        with path.open("rb") as f:
            content = hashlib.file_digest(f, "sha256").hexdigest()
        digest.update(f"{table}/{path.name}/{content}\n".encode())
    name = f"batch_{match_key}__{model_run}__{digest.hexdigest()[:8]}"
    return re.sub(r"[^A-Za-z0-9._+-]", "_", name)


def _calibration_manifest(parquet: Path) -> Path:
    return Path(parquet).with_suffix(".manifest.json")


def export_batch(
    out_root: Path,
    *,
    match_key: str,
    labels: Path | None = None,
    tracklets: Path | None = None,
    calibration: Path | None = None,
) -> Path:
    """A batch match run -> ``out_root/batch_<match>__<model run>__<input hash>/``.

    ``labels`` is a ``machine_labels*`` directory (with its ``_manifest.json``), ``tracklets`` the directory of
    per-clip tracklet JSONL and ``calibration`` the match's calibration parquet (with its manifest beside it).
    Clips of other matches in those directories are left alone.
    """
    run_id = batch_run_id(
        match_key, labels=labels, tracklets=tracklets, calibration=calibration
    )
    model = json.loads((Path(labels) / "_manifest.json").read_text()) if labels else {}
    cal = (
        json.loads(_calibration_manifest(calibration).read_text())
        if calibration
        else {}
    )
    clips: dict[str, dict] = {}
    files = _batch_files(match_key, labels, tracklets)
    for listed_files in files.values():
        for _, game_id, stem in listed_files:
            clips.setdefault(game_id, {"game_id": game_id, "clip_id": stem})
    if labels:
        listed = {
            canonical_clip_id(c)
            for c in model.get("clips", {})
            if splits.match_key_of(c) == match_key
        }
        found = {g for _, g, _ in files.get("detections", [])}
        if not found or listed - found:
            raise ExportError(
                f"{labels}: no detections of {match_key} for {sorted(listed - found) or 'any clip'}"
            )
    segments = {int(s["segment"]): s for s in cal.get("segments", [])}
    for seg in segments.values():
        game_id = canonical_clip_id(seg["file"])
        clips.setdefault(
            game_id, {"game_id": game_id, "clip_id": Path(seg["file"]).stem}
        )
        clips[game_id]["frame_count"] = seg["frame_count"]

    out = Path(out_root) / run_id
    out.mkdir(parents=True)
    tables = {}
    with _connect(out_root) as con:
        for table, listed_files in files.items():
            tables[table] = _write_jsonl_table(con, table, listed_files, run_id, out)
        if calibration:
            con.execute(
                "CREATE TEMP TABLE seg (segment INTEGER, game_id VARCHAR, clip_id VARCHAR)"
            )
            con.executemany(
                "INSERT INTO seg VALUES (?,?,?)",
                [
                    (n, canonical_clip_id(s["file"]), Path(s["file"]).stem)
                    for n, s in segments.items()
                ],
            )
            target = out / "match_calibration.parquet"
            con.execute(
                f"COPY (SELECT {_q(run_id)} AS run_id, game_id, clip_id, c.local_frame AS frame_index, "
                "c.frame AS match_frame, c.source AS solver_pass, "
                "c.* EXCLUDE (frame, local_frame, source, segment) "
                f"FROM read_parquet({_q(calibration)}) c JOIN seg USING (segment)) "
                f"TO {_q(target)} (FORMAT parquet, COMPRESSION zstd)"
            )
            rows, expected = (
                con.execute(f"SELECT count(*) FROM read_parquet({_q(p)})").fetchone()[0]
                for p in (target, calibration)
            )
            if rows != expected:
                raise ExportError(
                    f"match_calibration: {rows} rows written, {expected} in {calibration}"
                )
            tables["match_calibration"] = rows

    calibration_code = sorted(
        {sha for shas in cal.get("code_shas", {}).values() for sha in shas}
    )
    # the batch detector wrote no code version; say so rather than guess one
    code = "unrecorded" + (
        f"; calibration {','.join(calibration_code)}" if calibration_code else ""
    )
    created = model.get("started") or cal.get("created_at")
    _write_manifest(
        out,
        {
            "schema": 1,
            "run_id": run_id,
            "source": BATCH,
            "match_key": match_key,
            "split": match_split(match_key),
            "model_id": model.get("model_id") or f"calibration {cal.get('version')}",
            "weights": (
                f"sha256:{model['model_sha256_16']} {model.get('checkpoint')}"
                if model
                else f"rig {cal.get('rig')}"
            ),
            "code_version": code,
            "config": {
                "detector": {
                    k: model[k]
                    for k in ("imgsz", "conf_threshold", "half", "class_names")
                    if k in model
                },
                "calibration": {
                    k: cal[k]
                    for k in ("version_id", "rig", "h_convention", "lens", "inputs")
                    if k in cal
                },
                "inputs": {
                    "labels": str(labels),
                    "tracklets": str(tracklets),
                    "calibration": str(calibration),
                },
            },
            "created_at": created or _iso(None),
            "exported_at": _iso(None),
            "clips": [clips[g] for g in sorted(clips)],
            "tables": tables,
        },
    )
    return out


# --------------------------------------------------------------------------------------------
# Publish
# --------------------------------------------------------------------------------------------
def _remove_stale(folder: Path, pattern: str) -> None:
    for path in folder.glob(pattern):
        try:
            if time.time() - path.stat().st_mtime > STALE_S:
                shutil.rmtree(path)
        except OSError as e:
            log.warning("could not remove stale %s: %s", path, e)


class Destination:
    """The ``inference/`` directory runs are published to: a local path or ``host:path`` (ssh + rsync)."""

    def __init__(self, dest: str) -> None:
        m = re.match(r"^([^/:]+):(.+)$", dest)
        self.host, self.root = (
            (m[1], m[2].rstrip("/")) if m else (None, str(Path(dest).expanduser()))
        )

    def _ssh(self, command: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=20",
                self.host,
                command,
            ],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )

    def has(self, run_id: str) -> bool:
        path = f"{self.root}/{run_id}/{MANIFEST}"
        if not self.host:
            return Path(path).is_file()
        done = self._ssh(f"test -f {shlex.quote(path)}")
        if done.returncode not in (0, 1):
            raise ExportError(f"cannot reach {self.host}: {done.stderr.strip()[-300:]}")
        return done.returncode == 0

    def published(self) -> set[str]:
        """The run ids already there (one round trip, for a catch-up)."""
        if not self.host:
            return {p.parent.name for p in Path(self.root).glob(f"*/{MANIFEST}")}
        done = self._ssh(
            f"ls -d {shlex.quote(self.root)}/*/{MANIFEST} 2>/dev/null; true"
        )
        self._check(done, "list")
        return {line.split("/")[-2] for line in done.stdout.split()}

    def clean_staging(self) -> None:
        """Remove what interrupted publishes left in ``.staging``; recent entries may still be in use."""
        staging = f"{self.root}/{STAGING}"
        if not self.host:
            _remove_stale(Path(staging), "*")
            return
        q = shlex.quote(staging)
        command = f"test ! -d {q} || find {q} -mindepth 1 -maxdepth 1 -mmin +{STALE_S // 60} -exec rm -rf {{}} +"
        self._check(self._ssh(command), "cleanup")

    def put(self, run_dir: Path) -> None:
        """Copy to a staging directory, then rename into place, so a run is visible whole or not at all."""
        run_id, token = run_dir.name, uuid.uuid4().hex[:8]
        staging = f"{self.root}/{STAGING}/{run_id}.{token}"
        final, old = (
            f"{self.root}/{run_id}",
            f"{self.root}/{STAGING}/{run_id}.{token}.old",
        )
        if not self.host:
            shutil.copytree(run_dir, staging)
            try:
                if os.path.exists(final):
                    os.rename(final, old)
                os.rename(staging, final)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
                shutil.rmtree(old, ignore_errors=True)
            return
        s, f, o = shlex.quote(staging), shlex.quote(final), shlex.quote(old)
        self._check(self._ssh(f"mkdir -p {s}"), "mkdir")
        try:
            self._check(
                subprocess.run(
                    [
                        "rsync",
                        "-a",
                        "-e",
                        "ssh -o BatchMode=yes",
                        f"{run_dir}/",
                        f"{self.host}:{staging}/",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3600,
                    check=False,
                ),
                "rsync",
            )
            self._check(
                self._ssh(f"if [ -e {f} ]; then mv -T {f} {o}; fi && mv -T {s} {f}"),
                "rename",
            )
        finally:
            self._ssh(f"rm -rf {s} {o}")

    def _check(self, done: subprocess.CompletedProcess, what: str) -> None:
        if done.returncode:
            raise ExportError(
                f"{what} to {self.host} failed: {done.stderr.strip()[-300:]}"
            )


def publish_job(
    job_dir: Path,
    dest: str,
    *,
    force: bool = False,
    work_dir: Path | None = None,
    data_root: Path | None = None,
) -> bool:
    """Export a finished web job and publish it; ``False`` if it is already there (and not ``force``)."""
    target, run_id = Destination(dest), web_run_id(job_dir)
    if not force and target.has(run_id):
        return False
    with tempfile.TemporaryDirectory(prefix=WORK_PREFIX, dir=work_dir) as tmp:
        target.put(export_job(job_dir, Path(tmp), data_root=data_root))
    return True


def publish_batch(
    dest: str, *, force: bool = False, work_dir: Path | None = None, **sources
) -> bool:
    """:func:`export_batch` then publish; ``False`` if already there (and not ``force``)."""
    target = Destination(dest)
    run_id = batch_run_id(**sources)
    if not force and target.has(run_id):
        return False
    with tempfile.TemporaryDirectory(prefix=WORK_PREFIX, dir=work_dir) as tmp:
        target.put(export_batch(Path(tmp), **sources))
    return True


_publisher_lock = threading.Lock()
_publisher: threading.Thread | None = None
_requested: tuple[Path, str] | None = None


def publish_in_background(jobs_dir: Path) -> threading.Thread | None:
    """The inference web app's hook: publish every finished job ``FOOTY_INFERENCE_PUBLISH_DEST`` lacks.

    Called at service start and after each job, so a failed or interrupted publish is retried. Returns at once;
    one publisher runs at a time, and a call made while it runs makes it look again afterwards. The export runs
    in its own process so it cannot slow or crash the job queue; a failure is only logged.
    """
    global _publisher, _requested  # noqa: PLW0603
    dest = os.environ.get(ENV_DEST, "").strip()
    if not dest:
        return None
    with _publisher_lock:
        _requested = (Path(jobs_dir).resolve(), dest)
        if _publisher is None:
            _publisher = threading.Thread(
                target=_publish_requested, name="inference-publish", daemon=True
            )
            _publisher.start()
        return _publisher


def _publish_requested() -> None:
    global _publisher, _requested  # noqa: PLW0603
    while True:
        with _publisher_lock:
            if _requested is None:
                _publisher = None
                return
            (jobs_dir, dest), _requested = _requested, None
        cmd = [
            sys.executable,
            "-m",
            "footy_track.feature_store.inference_store",
            "publish",
        ]
        cmd += ["--jobs-dir", str(jobs_dir), "--dest", dest]
        try:
            done = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=PUBLISH_TIMEOUT_S,
                check=False,
            )
            if done.returncode:
                log.error(
                    "publishing %s failed: %s",
                    jobs_dir,
                    (done.stderr or done.stdout).strip()[-1500:],
                )
            else:
                log.info("published %s to %s", jobs_dir, dest)
        except Exception:  # noqa: BLE001 - never affects the jobs
            log.exception("publishing %s failed", jobs_dir)


# --------------------------------------------------------------------------------------------
# Register
# --------------------------------------------------------------------------------------------
def default_root(db: Path | None = None) -> Path:
    return Path(db or default_db_path()).parent / "inference"


def _split_now(manifest: dict, game_id: str | None = None) -> str:
    """The split under this machine's registers; a run exported as held-out stays held-out."""
    if manifest["split"] == splits.EVAL_HELDOUT:
        return splits.EVAL_HELDOUT
    return match_split(manifest.get("match_key"), game_id)


def _register_one(store: FeatureStore, path: Path) -> dict[str, str]:
    """Check one run's manifest and files and add it to the ``*_check`` tables; ``{table: parquet}``."""
    con, folder = store._conn, path.parent  # noqa: SLF001
    m = json.loads(path.read_text())
    if m["run_id"] != folder.name:
        raise ExportError(
            f"its manifest is run {m['run_id']!r} (a copied or renamed directory)"
        )
    if unknown := set(m["tables"]) - set(VIEWS):
        raise ExportError(f"unknown tables {sorted(unknown)}")
    parquets = {table: str(folder / f"{table}.parquet") for table in m["tables"]}
    for (
        parquet
    ) in parquets.values():  # an unreadable file must not break the others' views
        columns = {
            r[0]
            for r in con.execute(
                f"DESCRIBE SELECT * FROM read_parquet({_q(parquet)})"
            ).fetchall()
        }
        if not {"run_id", "game_id"} <= columns:
            raise ExportError(f"{parquet} has no run_id / game_id")
    run = (
        m["run_id"],
        m.get("match_key"),
        _split_now(m),
        m["source"],
        m["model_id"],
        m["weights"],
        m["code_version"],
        json.dumps(m["config"], sort_keys=True),
        datetime.fromisoformat(m["created_at"]).replace(tzinfo=None),
        str(folder),
        len(m["clips"]),
        json.dumps(m["tables"], sort_keys=True),
    )
    clips = [
        (
            m["run_id"],
            c["game_id"],
            c["clip_id"],
            _split_now(m, c["game_id"]),
            c.get("start_s"),
            c.get("end_s"),
            c.get("frame_count"),
        )
        for c in m["clips"]
    ]
    with store.transaction():
        con.execute(
            f"INSERT INTO inference_run_check VALUES ({','.join('?' * len(run))})", run
        )
        if clips:
            con.executemany(
                "INSERT INTO inference_clip_check VALUES (?,?,?,?,?,?,?)", clips
            )
    return parquets


def register(store: FeatureStore, root: Path) -> tuple[int, list[str]]:
    """Rebuild ``inference_run`` / ``inference_clip`` and the views from the runs under ``root``.

    Returns ``(runs registered, warnings)``. Splits are recomputed each time, as the eval set grows. Caller holds
    the store's write lock. Nothing else in the store is touched.
    """
    root = Path(root).resolve()
    con = store._conn  # noqa: SLF001
    warnings: list[str] = []
    files: dict[str, list[str]] = {t: [] for t in VIEWS}
    for name, stmt in zip(("inference_run", "inference_clip"), DDL, strict=True):
        con.execute(stmt)
        # same constraints, so a bad run fails here on its own and not in the real tables
        con.execute(
            stmt.replace(
                f"CREATE TABLE IF NOT EXISTS {name}",
                f"CREATE OR REPLACE TEMP TABLE {name}_check",
            )
        )
    for path in sorted(root.glob(f"*/{MANIFEST}")):
        if path.parent.name.startswith("."):
            continue
        try:
            parquets = _register_one(store, path)
        except Exception as e:  # noqa: BLE001 - one bad directory must not stop the rest
            warnings.append(f"inference run {path.parent.name} not registered: {e}")
            continue
        for table, parquet in parquets.items():
            files[table].append(parquet)

    with store.transaction():
        con.execute("DELETE FROM inference_run")
        con.execute("DELETE FROM inference_clip")
        con.execute("INSERT INTO inference_run SELECT * FROM inference_run_check")
        con.execute("INSERT INTO inference_clip SELECT * FROM inference_clip_check")
        for table, view in VIEWS.items():
            con.execute(f"DROP VIEW IF EXISTS {view}")
            if files[table]:
                listing = ", ".join(_q(f) for f in files[table])
                con.execute(
                    f"CREATE VIEW {view} AS SELECT t.*, c.split, r.match_key "
                    f"FROM read_parquet([{listing}], union_by_name=true) t "
                    "LEFT JOIN inference_clip c ON c.run_id = t.run_id AND c.game_id = t.game_id "
                    "LEFT JOIN inference_run r ON r.run_id = t.run_id"
                )
    return con.execute("SELECT count(*) FROM inference_run").fetchone()[0], warnings


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
def _publish_jobs(args: argparse.Namespace) -> int:
    """The ``publish`` command: tidy old leftovers, then every named job and every one the destination lacks."""
    target = Destination(args.dest)
    try:  # tidying must never stop a publish
        target.clean_staging()
        _remove_stale(Path(args.work_dir or tempfile.gettempdir()), WORK_PREFIX + "*")
    except Exception:  # noqa: BLE001
        log.warning("could not clean up stale publish leftovers", exc_info=True)
    jobs = list(args.jobs)
    if args.jobs_dir:
        for path in sorted(args.jobs_dir.glob("*/job.json")):
            try:
                status = json.loads(path.read_text())["status"]
            except (OSError, ValueError, KeyError) as e:
                log.error("%s: unreadable: %s", path, e)
                continue
            if status == "done":
                jobs.append(path.parent)
    failed = 0
    if args.jobs_dir and not args.force:  # ask once, not once per job
        have = target.published()
        jobs = [j for j in jobs if web_run_id(j) not in have]
        print(f"{len(jobs)} job(s) to publish", flush=True)
    for job_dir in jobs:
        try:
            done = publish_job(
                job_dir, args.dest, force=args.force, work_dir=args.work_dir
            )
            print(
                f"{job_dir.name}: {'published' if done else 'already published'}",
                flush=True,
            )
        except Exception:  # noqa: BLE001 - one bad job must not stop the catch-up
            log.exception("%s: not published", job_dir.name)
            failed += 1
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--dest",
        default=os.environ.get(ENV_DEST),
        help=f"inference/ dir, local or host:path (${ENV_DEST})",
    )
    common.add_argument(
        "--force", action="store_true", help="replace a run that is already published"
    )
    common.add_argument(
        "--work-dir", type=Path, help="scratch directory for the export"
    )
    p = sub.add_parser("publish", parents=[common], help="publish finished web jobs")
    p.add_argument("jobs", nargs="*", type=Path, help="job directories")
    p.add_argument(
        "--jobs-dir", type=Path, help="publish every finished job under this directory"
    )
    b = sub.add_parser(
        "publish-batch", parents=[common], help="publish a batch match run"
    )
    b.add_argument("--match", required=True, help="match key")
    b.add_argument("--labels", type=Path, help="machine_labels* directory")
    b.add_argument("--tracklets", type=Path, help="tracklets directory")
    b.add_argument("--calibration", type=Path, help="calibration parquet of the match")
    r = sub.add_parser("register", help="make published runs queryable in the store")
    r.add_argument("--db", type=Path, help="store path (default: $FOOTY_FEATURE_STORE)")
    r.add_argument(
        "--root", type=Path, help="inference/ dir (default: beside the store)"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.command == "register":
        db = args.db or default_db_path()
        with store_lock(db), FeatureStore.open(db) as store:
            n, warnings = register(store, args.root or default_root(db))
        print(
            f"registered {n} inference run(s)",
            *(f"WARNING: {w}" for w in warnings),
            sep="\n",
        )
        return 1 if warnings else 0

    if not args.dest:
        ap.error(f"--dest or {ENV_DEST} is required")
    if args.command == "publish-batch":
        done = publish_batch(
            args.dest,
            force=args.force,
            work_dir=args.work_dir,
            match_key=args.match,
            labels=args.labels,
            tracklets=args.tracklets,
            calibration=args.calibration,
        )
        print(f"{args.match}: {'published' if done else 'already published'}")
        return 0

    return _publish_jobs(args)


if __name__ == "__main__":
    raise SystemExit(main())
