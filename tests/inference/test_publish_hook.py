"""A finished web job publishes itself when FOOTY_INFERENCE_PUBLISH_DEST is set, and never suffers for it."""

from __future__ import annotations

import json
import shutil
import threading

from footy_track.feature_store import inference_store


def _run_job(runner, video_path) -> dict:
    job_id, dest = runner.allocate(
        "match.mp4", ".mp4", {"max_frames": None, "stride": 1}, {"kind": "upload"}
    )
    shutil.copy(video_path, dest)
    runner.submit(job_id)
    assert runner.wait_idle()
    for t in threading.enumerate():
        if t.name == "inference-publish":
            t.join(timeout=60)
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


def test_hook_that_cannot_start_does_not_fail_the_job(runner, video_path, monkeypatch):
    def boom(_job_dir):
        raise OSError("no")

    monkeypatch.setattr(inference_store, "publish_in_background", boom)
    assert _run_job(runner, video_path)["status"] == "done"
