"""Saved results: provenance, re-run, held-out reuse and (opt-in) retention."""

from __future__ import annotations

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from footy_track.inference.jobs import (
    JobRunner,
    fake_detector_factory,
    make_chunk_segmenter,
    normalize_params,
)
from footy_track.inference.web.app import create_app

from .test_heldout import data, wait_done  # noqa: F401  (data is a fixture)

SHA = "a" * 40


def make_runner(tmp_path, **kw):
    kw.setdefault("version", SHA)
    kw.setdefault("weights_id", "w1:1:1")
    return JobRunner(
        tmp_path / "jobs",
        detector_factory=fake_detector_factory,
        segmenter=make_chunk_segmenter(chunk_frames=15),
        **kw,
    )


@pytest.fixture
def run(tmp_path):
    made = []

    def factory(**kw):
        r = make_runner(tmp_path, **kw)
        made.append(r)
        return r

    yield factory
    for r in made:
        r.shutdown()


def upload(client, video_path, **q):
    r = client.post(
        "/infer/api/jobs",
        params={"name": "match.mp4", **q},
        content=video_path.read_bytes(),
    )
    assert r.status_code == 201, r.text
    return r.json()


# ---------------------------------------------------------------- provenance


def test_provenance_is_persisted_and_reloaded_after_restart(run, video_path, tmp_path):
    r1 = run()
    client = TestClient(create_app(r1))
    job = upload(client, video_path, max_frames=5, stride=2, calibrate="true", ground="auto")
    assert wait_done(client, job["id"])["status"] == "done"
    r1.shutdown()

    r2 = run()  # a restart: same jobs dir, fresh process state
    prov = r2.get(job["id"])["provenance"]
    assert prov["source"] == {"kind": "upload"}
    assert prov["params"] == {
        "max_frames": 5,
        "stride": 2,
        "max_clips": None,
        "calibrate": True,
        "ground": "auto",
        "estimate_rig": True,
        "person_only": False,
    }
    assert prov["code_version"] == SHA and prov["weights_id"] == "w1:1:1"
    assert prov["rerun_of"] is None
    assert "package_version" in prov
    on_disk = json.loads((tmp_path / "jobs" / job["id"] / "job.json").read_text())
    assert on_disk["provenance"] == prov


# -------------------------------------------------------------------- rerun


def test_rerun_makes_a_new_job_with_same_options_and_leaves_the_old_one(
    run, video_path
):
    r = run()
    client = TestClient(create_app(r))
    old = upload(client, video_path, max_frames=5, stride=2)
    wait_done(client, old["id"])

    resp = client.post(f"/infer/api/jobs/{old['id']}/rerun")
    assert resp.status_code == 201
    new = resp.json()
    assert new["id"] != old["id"]
    assert new["options"] == {"max_frames": 5, "stride": 2}
    assert new["provenance"]["rerun_of"] == old["id"]
    done = wait_done(client, new["id"])
    assert done["status"] == "done" and len(done["clips"]) == 2
    assert [c["summary"]["frames_processed"] for c in done["clips"]] == [5, 5]
    # the old job is untouched and still listed with the rerun marker on the new one
    assert client.get(f"/infer/api/jobs/{old['id']}").json()["status"] == "done"
    briefs = {j["id"]: j for j in client.get("/infer/api/jobs").json()}
    assert briefs[new["id"]]["rerun_of"] == old["id"] and briefs[old["id"]]["rerun_of"] is None

    # deleting the old job must not break the re-run's input (hardlink / copy, not a dangling link)
    client.delete(f"/infer/api/jobs/{old['id']}")
    again = client.post(f"/infer/api/jobs/{new['id']}/rerun").json()
    assert wait_done(client, again["id"])["status"] == "done"


def test_rerun_honours_overrides_from_query_and_body(run, video_path):
    r = run()
    client = TestClient(create_app(r))
    old = upload(client, video_path, max_frames=5)
    wait_done(client, old["id"])

    q = client.post(f"/infer/api/jobs/{old['id']}/rerun?max_frames=3&stride=2&calibrate=true&ground=unknown")
    assert q.status_code == 201
    assert q.json()["options"]["max_frames"] == 3 and q.json()["options"]["stride"] == 2
    assert q.json()["options"]["calibrate"] is True and q.json()["options"]["ground"] is None
    wait_done(client, q.json()["id"])

    b = client.post(
        f"/infer/api/jobs/{old['id']}/rerun", json={"max_frames": None, "stride": 3}
    )  # null clears the cap
    assert b.json()["options"] == {"max_frames": None, "stride": 3}
    wait_done(client, b.json()["id"])

    assert client.post(f"/infer/api/jobs/{old['id']}/rerun?stride=0").status_code == 422
    assert client.post(f"/infer/api/jobs/{old['id']}/rerun?calibrate=maybe").status_code == 422
    assert client.post(f"/infer/api/jobs/{old['id']}/rerun?ground=nowhere&calibrate=1").status_code == 400
    assert client.post("/infer/api/jobs/0123456789ab/rerun").status_code == 404


def test_rerun_of_a_legacy_job_is_a_clear_409(run, video_path, tmp_path):
    r = run()
    client = TestClient(create_app(r))
    old = upload(client, video_path)
    wait_done(client, old["id"])
    r.shutdown()
    path = tmp_path / "jobs" / old["id"] / "job.json"
    j = json.loads(path.read_text())
    del j["provenance"]  # what a job from before this feature looks like
    path.write_text(json.dumps(j))

    client = TestClient(create_app(run()))
    assert client.get(f"/infer/api/jobs/{old['id']}").json()["status"] == "done"
    resp = client.post(f"/infer/api/jobs/{old['id']}/rerun")
    assert resp.status_code == 409 and "cannot be re-run" in resp.json()["detail"]
    assert len(client.get("/infer/api/jobs").json()) == 1  # nothing was created


def test_rerun_of_a_heldout_job_resolves_the_match_again(run, data):
    r = run()
    client = TestClient(create_app(r))
    old = client.post("/infer/api/heldout/m_clips?max_frames=4").json()
    wait_done(client, old["id"])
    new = client.post(f"/infer/api/jobs/{old['id']}/rerun?max_frames=6").json()
    assert new["provenance"]["source"]["key"] == "m_clips" and new["reused"] is False
    assert new["options"]["max_frames"] == 6 and new["provenance"]["rerun_of"] == old["id"]
    assert wait_done(client, new["id"])["status"] == "done"


# ------------------------------------------------------------ held-out reuse


def test_heldout_run_reuses_a_finished_job_unless_fresh(run, data):
    r = run()
    client = TestClient(create_app(r))
    first = client.post("/infer/api/heldout/m_clips?max_frames=4")
    assert first.status_code == 201 and first.json()["reused"] is False
    jid = first.json()["id"]
    wait_done(client, jid)

    hit = client.post("/infer/api/heldout/m_clips?max_frames=4")
    assert hit.status_code == 200
    assert hit.json()["reused"] is True and hit.json()["id"] == jid
    assert hit.json()["status"] == "done"
    assert len(client.get("/infer/api/jobs").json()) == 1

    latest = client.get("/infer/api/heldout/m_clips/latest?max_frames=4").json()
    assert latest["job"]["id"] == jid and latest["reuse_enabled"] is True
    assert client.get("/infer/api/heldout/m_clips/latest?max_frames=5").json()["job"] is None

    fresh = client.post("/infer/api/heldout/m_clips?max_frames=4&fresh=1")
    assert fresh.status_code == 201 and fresh.json()["id"] != jid
    assert fresh.json()["reused"] is False
    wait_done(client, fresh.json()["id"])
    # the newest finished result is now the one reused
    assert client.post("/infer/api/heldout/m_clips?max_frames=4").json()["id"] == fresh.json()["id"]


@pytest.mark.parametrize(
    "query",
    ["max_frames=5", "max_frames=4&stride=2", "max_frames=4&max_clips=1",
     "max_frames=4&calibrate=true&ground=unknown",
     "max_frames=4&calibrate=true&ground=unknown&estimate_rig=false"],
)
def test_heldout_different_options_do_not_reuse(run, data, query):
    r = run()
    client = TestClient(create_app(r))
    jid = client.post("/infer/api/heldout/m_clips?max_frames=4").json()["id"]
    wait_done(client, jid)
    other = client.post(f"/infer/api/heldout/m_clips?{query}")
    assert other.status_code == 201 and other.json()["id"] != jid
    wait_done(client, other.json()["id"])


def test_heldout_other_match_and_unfinished_job_are_not_reused(run, data):
    gate = threading.Event()
    real = make_chunk_segmenter(chunk_frames=15)

    def slow(video, outdir, cancel):
        gate.wait(30)
        return real(video, outdir, cancel)

    r = run()
    r.segmenter = slow
    client = TestClient(create_app(r))
    a = client.post("/infer/api/heldout/m_clips?max_frames=4").json()["id"]
    try:  # still running: not a finished result, so a second Run starts its own job
        second = client.post("/infer/api/heldout/m_clips?max_frames=4").json()
        assert second["reused"] is False and second["id"] != a
    finally:
        gate.set()
    r.wait_idle()
    b = client.post("/infer/api/heldout/m_video?max_frames=4").json()  # same options, other match
    assert b["reused"] is False and b["id"] not in (a, second["id"])
    wait_done(client, b["id"])


def test_heldout_not_reused_when_code_or_weights_differ(run, data, tmp_path):
    r1 = run()
    client = TestClient(create_app(r1))
    jid = client.post("/infer/api/heldout/m_clips?max_frames=4").json()["id"]
    wait_done(client, jid)
    r1.shutdown()

    for kw in ({"version": "b" * 40}, {"weights_id": "w2:2:2"}):
        r = run(**kw)  # a different checkout / different weights on the same jobs dir
        c = TestClient(create_app(r))
        resp = c.post("/infer/api/heldout/m_clips?max_frames=4")
        assert resp.status_code == 201 and resp.json()["id"] != jid, kw
        wait_done(c, resp.json()["id"])
        r.shutdown()


@pytest.mark.parametrize(
    "kw", [{"version": None}, {"version": SHA + "-dirty"}, {"weights_id": None}]
)
def test_heldout_never_reuses_when_version_is_unknown(run, data, kw):
    r = run(**kw)
    client = TestClient(create_app(r))
    assert r.reuse_enabled() is False
    jid = client.post("/infer/api/heldout/m_clips?max_frames=4").json()["id"]
    wait_done(client, jid)
    again = client.post("/infer/api/heldout/m_clips?max_frames=4")
    assert again.status_code == 201 and again.json()["id"] != jid
    assert client.get("/infer/api/heldout/m_clips/latest?max_frames=4").json() == {
        "job": None,
        "reuse_enabled": False,
    }
    wait_done(client, again.json()["id"])


def test_normalize_params_canonicalises_stored_options():
    assert normalize_params({"stride": 1}) == normalize_params(
        {"max_frames": None, "stride": 1, "estimate_rig": False}  # rig flag is moot w/o calibrate
    )
    assert normalize_params({"calibrate": True, "ground": "x"})["estimate_rig"] is True


# ----------------------------------------------------------------- retention


def _finish_jobs(client, video_path, n):
    ids = []
    for _ in range(n):
        ids.append(upload(client, video_path, max_frames=3)["id"])
        wait_done(client, ids[-1])
    return ids


def test_retention_is_off_by_default(run, video_path, tmp_path):
    r = run()
    assert r.keep_jobs is None and r.keep_days is None
    client = TestClient(create_app(r))
    ids = _finish_jobs(client, video_path, 3)
    assert r.prune() == []
    r.shutdown()
    assert len(run().list()) == 3 and all((tmp_path / "jobs" / i).is_dir() for i in ids)


def test_retention_keeps_newest_finished_after_each_job_and_at_startup(
    run, video_path, tmp_path
):
    r = run(keep_jobs=2)
    client = TestClient(create_app(r))
    ids = _finish_jobs(client, video_path, 4)
    r.wait_idle()
    left = {j["id"] for j in r.list()}
    assert left == set(ids[-2:])  # pruned automatically after each completion
    assert not (tmp_path / "jobs" / ids[0]).exists()
    r.shutdown()

    r3 = run(keep_jobs=1)  # lowering the limit prunes at startup
    assert {j["id"] for j in r3.list()} == {ids[-1]}


def test_retention_by_age(run, video_path):
    r = run()
    client = TestClient(create_app(r))
    ids = _finish_jobs(client, video_path, 2)
    with r._lock:
        r._jobs[ids[0]]["finished"] -= 10 * 86400
    r.keep_days = 5
    assert r.prune() == [ids[0]]
    assert {j["id"] for j in r.list()} == {ids[1]}


def test_retention_never_prunes_running_queued_or_latest_heldout_result(
    run, data, video_path
):
    gate = threading.Event()
    real = make_chunk_segmenter(chunk_frames=15)

    def slow(video, outdir, cancel):
        gate.wait(30)
        return real(video, outdir, cancel)

    r = run(keep_jobs=1)
    r.segmenter = slow
    client = TestClient(create_app(r))
    gate.set()
    held = client.post("/infer/api/heldout/m_clips?max_frames=3").json()["id"]
    wait_done(client, held)
    others = _finish_jobs(client, video_path, 3)  # newer uploads push the held-out one out of the window
    gate.clear()
    running = upload(client, video_path)["id"]
    queued = upload(client, video_path)["id"]
    try:
        assert r.prune() == []  # keep=1 but: newest finished = others[-1], held-out is protected
        ids = {j["id"] for j in r.list()}
        assert {held, running, queued, others[-1]} <= ids
    finally:
        gate.set()
    r.wait_idle()
    for _ in range(100):  # the worker prunes just after it goes idle
        if len(r.list()) == 2:
            break
        time.sleep(0.05)
    # keep=1 once everything has finished: the newest job plus the protected held-out result
    assert {j["id"] for j in r.list()} == {held, queued}


def test_pruning_and_deleting_leave_the_sources_intact(run, data, tmp_path):
    clips_dir = data / "m_clips" / "split_video_broadcast_frames"
    video = data / "m_video" / "proxy_1080p25" / "m_video.mp4"
    before = {p: p.stat().st_size for p in [*clips_dir.glob("*.mp4"), video]}

    r = run(keep_jobs=1)
    client = TestClient(create_app(r))
    j1 = client.post("/infer/api/heldout/m_clips?max_frames=3").json()["id"]
    wait_done(client, j1)
    j2 = client.post("/infer/api/heldout/m_video?max_frames=3").json()["id"]
    wait_done(client, j2)
    j3 = client.post("/infer/api/heldout/m_clips?max_frames=2").json()["id"]
    wait_done(client, j3)
    j4 = client.post("/infer/api/heldout/m_video?max_frames=2").json()["id"]
    wait_done(client, j4)
    r.wait_idle()
    # keep=1 would drop j1 and j2, but j3 / j4 are the newest result of their match and stay
    assert {j["id"] for j in r.list()} == {j3, j4}
    assert client.delete(f"/infer/api/jobs/{j4}").status_code == 204
    assert {p: p.stat().st_size for p in before} == before


def test_person_only_is_a_run_parameter(run, video_path):
    r = run()
    client = TestClient(create_app(r))
    old = upload(client, video_path, max_frames=5)
    wait_done(client, old["id"])
    new = client.post(f"/infer/api/jobs/{old['id']}/rerun?person_only=true").json()
    assert new["options"]["person_only"] is True and new["provenance"]["params"]["person_only"] is True
    assert normalize_params(new["options"]) != normalize_params(old["options"])
    wait_done(client, new["id"])
    again = client.post(f"/infer/api/jobs/{new['id']}/rerun").json()
    assert again["options"]["person_only"] is True
    assert client.post(f"/infer/api/jobs/{old['id']}/rerun?person_only=maybe").status_code == 422
