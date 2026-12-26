"""One way of running a match (inference/run_match.py and ``POST /infer/api/matches/<key>``)."""

from __future__ import annotations

import json
import shutil
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from footy_track import match_splits
from footy_track.inference import run_match as rm
from footy_track.inference.web.app import create_app


@pytest.fixture
def data(tmp_path, monkeypatch, video_path):
    root = tmp_path / "data"
    entry = {"split": "train", "aliases": [], "assigned": "2026-01-01T00:00:00+00:00"}
    reg = tmp_path / "match_splits.json"
    reg.write_text(json.dumps({"m_train": entry}))
    clips = root / "m_train" / "split_video_broadcast_frames"
    clips.mkdir(parents=True)
    segments = []
    for i in (0, 1):
        name = f"m_train_seg{i:03d}.mp4"
        shutil.copy(video_path, clips / name)
        segments.append({"file": name, "start_s": i * 10.0, "end_s": i * 10.0 + 1})
    (clips / "segments.json").write_text(json.dumps({"segments": segments}))
    uncut = root / "m_uncut" / "original_video"
    uncut.mkdir(parents=True)
    shutil.copy(video_path, uncut / "v.mp4")
    monkeypatch.setenv("FOOTY_MATCH_SPLITS", str(reg))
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


def test_a_train_match_runs_by_key_and_keeps_its_identity(client):
    res = client.post("/infer/api/matches/m_train?calibrate=false")
    assert res.status_code == 201, res.text
    job = wait_done(client, res.json()["id"])
    assert job["status"] == "done", job["error"]
    assert job["provenance"]["source"] == {"kind": "match", "key": "m_train", "input_kind": "clips"}
    # the segment times are what the shared store uses to name each clip
    assert [c["start_s"] for c in job["clips"]] == [0.0, 10.0]
    again = client.post(f"/infer/api/jobs/{job['id']}/rerun")
    assert again.status_code == 201, again.text
    wait_done(client, again.json()["id"])


@pytest.mark.parametrize("key", ["m_uncut", "nope", "..", ".hidden"])
def test_only_matches_with_cut_segments_run(client, key):
    assert client.post(f"/infer/api/matches/{key}").status_code in (404, 405)


def _fake_service(monkeypatch, calls, status=201):
    def handle(request):
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/infer/api/config":
            return httpx.Response(200, json={})
        return httpx.Response(status, json={"id": "j1", "status": "queued", "detail": "busy"})

    real = httpx.Client
    monkeypatch.setattr(
        rm.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handle), **kw)
    )
    monkeypatch.setattr(rm, "_rsync", lambda args: calls.append(args))


def test_remote_box_gets_the_segments_and_register_before_the_run(data, monkeypatch):
    calls = []
    _fake_service(monkeypatch, calls)
    job = rm.run_match("m_train", upstream="http://gpu.example:8080", root=data)
    assert job["id"] == "j1"
    assert calls[0] == "GET /infer/api/config"
    clips, register = calls[1], calls[2]
    assert clips[-1] == "george@gpu.example:heldout_data/m_train/split_video_broadcast_frames/"
    assert register[-1] == "george@gpu.example:heldout_data/match_splits.json"
    assert calls[3] == "POST /infer/api/matches/m_train"


def test_local_service_needs_no_copy_and_refusals_are_reported(data, monkeypatch):
    calls = []
    _fake_service(monkeypatch, calls, status=409)
    with pytest.raises(rm.RunError, match="busy"):
        rm.run_match("m_train", upstream="http://127.0.0.1:8090", root=data)
    assert calls == ["GET /infer/api/config", "POST /infer/api/matches/m_train"]
    with pytest.raises(rm.RunError, match="cut the match first"):
        rm.run_match("m_uncut", upstream="http://127.0.0.1:8090", root=data)
