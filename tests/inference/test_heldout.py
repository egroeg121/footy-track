"""Held-out matches as runnable sources: register -> listing -> job, fake detector/cutter."""

from __future__ import annotations

import json
import shutil
import time

import pytest
from fastapi.testclient import TestClient

from footy_track import match_splits
from footy_track.inference.web.app import create_app


def _entry(split: str) -> dict:
    return {"split": split, "aliases": [], "assigned": "2026-01-01T00:00:00+00:00"}


@pytest.fixture
def data(tmp_path, monkeypatch, video_path):
    root = tmp_path / "data"
    reg = {
        "m_clips": _entry("heldout"),
        "m_video": _entry("heldout"),
        "m_none": _entry("heldout"),
        "m_train": _entry("train"),
    }
    clips = root / "m_clips" / "split_video_broadcast_frames"
    clips.mkdir(parents=True)
    for i in (0, 1, 10):  # numeric (not lexical) order matters: seg10 after seg1
        shutil.copy(video_path, clips / f"m_clips_seg{i:03d}.mp4")
    (clips / "segments.json").write_text("{}")
    (root / "m_video" / "proxy_1080p25").mkdir(parents=True)
    shutil.copy(video_path, root / "m_video" / "proxy_1080p25" / "m_video.mp4")
    (root / "m_none").mkdir()
    (root / "m_train" / "split_video_broadcast_frames").mkdir(parents=True)
    path = tmp_path / "match_splits.json"
    path.write_text(json.dumps(reg))
    monkeypatch.setenv("FOOTY_MATCH_SPLITS", str(path))
    monkeypatch.setenv("FOOTY_DATA", str(root))
    match_splits.clear_cache()
    yield root
    match_splits.clear_cache()


@pytest.fixture
def client(runner, data):
    return TestClient(create_app(runner))


def wait_done(client, job_id, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/infer/api/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_listing_only_heldout_with_sources(client, data):
    body = client.get("/infer/api/heldout").json()
    by_key = {m["key"]: m for m in body["matches"]}
    assert set(by_key) == {"m_clips", "m_video", "m_none"}  # train match excluded
    assert by_key["m_clips"]["source"] == "clips" and by_key["m_clips"]["clips"] == 3
    assert by_key["m_video"]["source"] == "video" and by_key["m_video"]["usable"]
    assert by_key["m_none"]["source"] is None and not by_key["m_none"]["usable"]
    assert str(data) not in json.dumps(body)  # no server paths


def test_precut_job_skips_cutting_and_keeps_sources(client, data):
    res = client.post("/infer/api/heldout/m_clips?max_frames=3&max_clips=2")
    assert res.status_code == 201, res.text
    job = wait_done(client, res.json()["id"])
    assert job["status"] == "done", job["error"]
    assert [c["id"] for c in job["clips"]] == ["c000", "c001"]  # max_clips
    assert job["clips"][0]["summary"]["frames_processed"] == 3
    assert job["stages"]["segment"]["status"] == "done"
    assert job["stages"]["stitch"]["status"] == "skipped"
    assert job["full_video"] is None
    base = f"/infer/api/jobs/{job['id']}/clips/c000"
    assert client.get(f"{base}/overlay.mp4").status_code == 200
    assert client.get(f"{base}/clip.mp4").status_code == 200
    # deleting the job must not touch the source clips
    assert client.delete(f"/infer/api/jobs/{job['id']}").status_code == 204
    clips = data / "m_clips" / "split_video_broadcast_frames"
    assert len(list(clips.glob("*.mp4"))) == 3


def test_whole_video_match_is_cut_like_an_upload(client, data):
    res = client.post("/infer/api/heldout/m_video?max_frames=3")
    assert res.status_code == 201, res.text
    job = wait_done(client, res.json()["id"])
    assert job["status"] == "done", job["error"]
    assert len(job["clips"]) == 2  # chunk segmenter, 15 frames each
    assert (data / "m_video" / "proxy_1080p25" / "m_video.mp4").is_file()


def test_bad_keys(client):
    assert client.post("/infer/api/heldout/m_train").status_code == 404
    assert client.post("/infer/api/heldout/nope").status_code == 404
    assert client.post("/infer/api/heldout/..%2F..%2Fetc").status_code == 404
    assert client.post("/infer/api/heldout/m_none").status_code == 409
    assert client.post("/infer/api/heldout/m_clips?stride=0").status_code == 422
    assert client.get("/infer/api/jobs").json() == []


def test_missing_register_is_reported_not_crashed(client, monkeypatch, tmp_path):
    monkeypatch.setenv("FOOTY_MATCH_SPLITS", str(tmp_path / "absent.json"))
    monkeypatch.delenv("FOOTY_MATCH_SPLITS_ALLOW_SEED", raising=False)
    match_splits.clear_cache()
    body = client.get("/infer/api/heldout").json()
    assert body["matches"] == [] and "not found" in body["error"]
    assert client.post("/infer/api/heldout/m_clips").status_code == 503


def test_token_applies(runner, data):
    c = TestClient(create_app(runner, token="s3"))
    assert c.get("/infer/api/heldout").status_code == 401
    assert c.get("/infer/api/heldout?token=s3").status_code == 200
