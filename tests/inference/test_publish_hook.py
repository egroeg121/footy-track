"""A finished web job publishes itself when FOOTY_INFERENCE_PUBLISH_DEST is set, and never suffers for it."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

from footy_track.feature_store import inference_store
from footy_track.inference.jobs import (
    JobRunner,
    fake_detector_factory,
    make_chunk_segmenter,
)


def _runner(jobs_dir: Path) -> JobRunner:
    return JobRunner(
        jobs_dir,
        detector_factory=fake_detector_factory,
        segmenter=make_chunk_segmenter(chunk_frames=15),
    )


def _join_publisher() -> None:
    for t in threading.enumerate():
        if t.name == "inference-publish":
            t.join(timeout=120)


def _run_job(runner, video_path) -> dict:
    job_id, dest = runner.allocate(
        "match.mp4", ".mp4", {"max_frames": None, "stride": 1}, {"kind": "upload"}
    )
    shutil.copy(video_path, dest)
    runner.submit(job_id)
    assert runner.wait_idle()
    _join_publisher()
    return runner.get(job_id)


def test_finished_job_is_published(runner, video_path, tmp_path, monkeypatch):
    dest = tmp_path / "inference"
    monkeypatch.setenv(inference_store.ENV_DEST, str(dest))
    job = _run_job(runner, video_path)
    manifest = json.loads((dest / f"web_{job['id']}" / "manifest.json").read_text())
    assert [c["game_id"] for c in manifest["clips"]] == [
        f"{job['id']}_c000",
        f"{job['id']}_c001",
    ]
    assert manifest["tables"]["detections"] > 0


def test_nothing_is_published_without_a_destination(tmp_path, monkeypatch):
    monkeypatch.delenv(inference_store.ENV_DEST, raising=False)
    assert inference_store.publish_in_background(tmp_path) is None


def test_publish_failure_is_logged_and_leaves_the_job_done(
    runner, video_path, tmp_path, monkeypatch, caplog
):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    monkeypatch.setenv(inference_store.ENV_DEST, str(blocker / "inference"))
    assert _run_job(runner, video_path)["status"] == "done"
    assert "publishing" in caplog.text and "failed" in caplog.text


def test_a_failed_publish_is_retried_at_service_start(
    video_path, tmp_path, monkeypatch
):
    jobs, dest, work = tmp_path / "jobs", tmp_path / "inference", tmp_path / "tmp"
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    monkeypatch.setenv("TMPDIR", str(work))  # the publisher's scratch directory
    work.mkdir()
    stale = [
        work / "inference-export-old",
        dest / ".staging" / "web_x.1",
        dest / ".staging" / "web_y.2.old",
    ]
    fresh = dest / ".staging" / "web_z.3"
    for folder in [*stale, fresh]:
        folder.mkdir(parents=True)
    for folder in stale:
        os.utime(folder, (1, 1))

    monkeypatch.setenv(inference_store.ENV_DEST, str(blocker / "inference"))
    first = _runner(jobs)
    ids = [_run_job(first, video_path)["id"] for _ in range(2)]
    first.shutdown()

    monkeypatch.setenv(inference_store.ENV_DEST, str(dest))
    second = _runner(jobs)  # no new job: starting is enough
    _join_publisher()
    second.shutdown()
    assert inference_store.Destination(str(dest)).published() == {
        f"web_{i}" for i in ids
    }
    assert not any(folder.exists() for folder in stale)
    assert fresh.exists()  # may belong to a publish that is running


def test_one_publisher_at_a_time(tmp_path, monkeypatch):
    release, calls = threading.Event(), []

    def slow(cmd, **_kwargs):
        calls.append(cmd)
        assert release.wait(10)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setenv(inference_store.ENV_DEST, str(tmp_path / "inference"))
    monkeypatch.setattr(inference_store.subprocess, "run", slow)
    threads = {
        inference_store.publish_in_background(tmp_path) for _ in range(5)
    }  # returns while one runs
    release.set()
    _join_publisher()
    assert len(threads) == 1
    assert (
        1 <= len(calls) <= 2
    )  # the running one, plus at most one more look for the later requests


def test_hook_that_cannot_start_does_not_fail_the_job(runner, video_path, monkeypatch):
    def boom(_jobs_dir):
        raise OSError("no")

    monkeypatch.setattr(inference_store, "publish_in_background", boom)
    assert _run_job(runner, video_path)["status"] == "done"
