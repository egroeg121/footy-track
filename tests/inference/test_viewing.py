"""Long view and asset versioning: page URLs, per-clip boxes, original videos, and the JS stage / mapping logic."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from footy_track import match_video
from footy_track.calibration import geometry as geo
from footy_track.inference.web import viewing
from footy_track.inference.web.app import create_app
from footy_track.labeller import infer_proxy
from footy_track.scripts import build_match_video_map as bm

WEB = Path(viewing.__file__).parent


@pytest.fixture
def client(runner):
    return TestClient(create_app(runner, max_upload_bytes=5 * 1024 * 1024))


@pytest.fixture
def job(client, runner, video_path):
    job_id = client.post(
        "/infer/api/jobs?name=m.mp4", content=video_path.read_bytes()
    ).json()["id"]
    assert runner.wait_idle()
    return job_id


@pytest.fixture
def match_map(tmp_path, video_path, monkeypatch):
    path = tmp_path / "match_videos.json"
    path.write_text(json.dumps({"some-match": {"path": str(video_path), "frame_offset": 1},
                                "gone": {"path": str(tmp_path / "nope.mp4")}}))  # fmt: skip
    monkeypatch.setenv(match_video.ENV, str(path))
    return video_path


@pytest.mark.parametrize(
    "page", ["", "/jobs", "/jobs/0123456789ab", "/jobs/0123456789ab/long"]
)
def test_every_page_versions_its_assets(client, page):
    html = client.get(f"/infer{page}").text
    urls = re.findall(r'(?:src|href)="(/infer/static/[^"]+)"', html)
    assert urls
    for url in urls:
        assert re.search(r"\?v=[0-9a-f]{10}$", url), url
        assert client.get(url).status_code == 200


def test_version_changes_with_the_file(tmp_path):
    (tmp_path / "a.js").write_text("one")
    (tmp_path / "p.html").write_text('<script src="/infer/static/a.js?v=2"></script>')
    first = viewing.versioned_page("p.html", tmp_path)
    (tmp_path / "a.js").write_text("three")
    assert viewing.versioned_page("p.html", tmp_path) != first
    assert "?v=2" not in first


def test_clip_boxes(client, job):
    res = client.get(f"/infer/api/jobs/{job}/clips/c000/boxes.json")
    assert res.status_code == 200 and res.headers["content-encoding"] == "gzip"
    body = res.json()
    rows = body["frames"]["0"]
    assert rows and len(rows[0]) == 6 and all(0 <= v <= 1 for v in rows[0][2:])
    assert body["cameras"] == {} and body["teams"] is None
    assert client.get(f"/infer/api/jobs/{job}/clips/c999/boxes.json").status_code == 404


def test_source_video_is_the_upload_with_ranges(client, job, video_path):
    url = f"/infer/api/jobs/{job}/source.mp4"
    assert client.head(url).status_code == 200
    part = client.get(url, headers={"Range": "bytes=0-9"})
    assert part.status_code == 206 and part.content == video_path.read_bytes()[:10]


def test_match_video_only_serves_listed_keys(client, match_map):
    assert client.get("/infer/api/match-info/some-match").json() == {
        "available": True,
        "frame_offset": 1,
    }
    part = client.get(
        "/infer/api/match-video/some-match", headers={"Range": "bytes=2-5"}
    )
    assert part.status_code == 206 and part.content == match_map.read_bytes()[2:6]
    for key in ("gone", "unknown", "..%2F..%2Fetc%2Fpasswd"):
        assert client.get(f"/infer/api/match-video/{key}").status_code == 404
    assert client.get("/infer/api/match-info/unknown").json() == {"available": False}


def test_labeller_proxy_answers_for_matches_it_has(match_map, monkeypatch):
    monkeypatch.setenv("FOOTY_INFER_UPSTREAM", "http://127.0.0.1:9")  # nothing there
    monkeypatch.setenv("FOOTY_INFER_FALLBACK", "off")
    app = FastAPI()
    app.include_router(infer_proxy.router)
    proxy = TestClient(app)
    res = proxy.get("/infer/api/match-video/some-match", headers={"Range": "bytes=0-3"})
    assert res.status_code == 206 and res.content == match_map.read_bytes()[:4]
    assert proxy.get("/infer/api/match-info/some-match").json()["available"] is True
    assert (
        proxy.get("/infer/api/match-video/unknown").status_code == 503
    )  # forwarded, and the box is off
    monkeypatch.setenv("FOOTY_INFERENCE_TOKEN", "s3cret")
    assert proxy.get("/infer/api/match-video/some-match").status_code == 401
    assert (
        proxy.get(
            "/infer/api/match-video/some-match",
            headers={"Authorization": "Bearer s3cret"},
        ).status_code
        == 200
    )


# --------------------------------------------------------------------- the page logic, run in node

node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def run_js(script: str):
    preamble = (
        f"const S = require({json.dumps(str(WEB / 'stages.js'))});\n"
        "Object.assign(globalThis, {ASPECT: 16 / 9, PITCH_L: 105, PITCH_W: 68});\n"
        f"const L = require({json.dumps(str(WEB / 'long.js'))});\n"
    )
    out = subprocess.run(
        ["node", "-e", preamble + script], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


def clip(status, cal=None, summary_cal=None, phase=None, calibration=...):
    c = {"id": "c000", "status": status, "phase": phase,
         "summary": {"calibration": {"status": summary_cal}} if summary_cal else None}  # fmt: skip
    if calibration is not ...:
        c["calibration"] = {"status": calibration}
    return c


@node
def test_clip_states_old_and_new_job_files():
    cases = [
        (clip("queued"), "waiting"),
        (clip("running"), "tracking"),
        (clip("running", phase="calibrating"), "calibrating"),
        (clip("done"), "tracked"),
        (clip("done", summary_cal="low_confidence"), "calibrated"),
        (clip("done", summary_cal="not_calibrated"), "calfail"),
        (clip("failed"), "failed"),
        (clip("running", calibration="queued"), "tracking"),
        (clip("done", calibration="queued"), "tracked"),
        (clip("done", calibration="running"), "calibrating"),
        (clip("done", calibration="failed"), "calfail"),
        (clip("done", summary_cal="ok", calibration="done"), "calibrated"),
        (clip("done", summary_cal="not_calibrated", calibration="done"), "calfail"),
    ]
    got = run_js(
        f"console.log(JSON.stringify({json.dumps([c for c, _ in cases])}.map(S.clipState)))"
    )
    assert got == [want for _, want in cases]


@node
def test_stages_have_their_own_counts():
    old = {"status": "running", "stages": {"rig": {}, "track": {"status": "running", "clips_done": 2, "clips_total": 4}},
           "clips": [clip("done", summary_cal="ok"), clip("done", summary_cal="failed"),
                     clip("running", phase="calibrating"), clip("queued")]}  # fmt: skip
    new = {"status": "running",
           "stages": {"track": {"status": "running", "clips_done": 3, "clips_total": 4},
                      "calibrate": {"status": "running", "clips_done": 1, "clips_total": 4}},
           "clips": [clip("done", calibration="done", summary_cal="ok")]}  # fmt: skip
    listed = {
        **old,
        "clips": 4,
    }  # the jobs list has no per-clip data: one honest combined count
    got = run_js(
        f"console.log(JSON.stringify({json.dumps([old, new, listed])}.map(j => S.workStages(j).map(S.stageText))))"
    )
    assert got == [
        ["Tracking 3/4", "Calibration 2/4 (1 failed)"],
        ["Tracking 3/4", "Calibration 1/4"],
        ["Tracked + calibrated 2/4"],
    ]


@node
def test_original_time_to_clip_frame_and_back():
    job = {
        "video": {"fps": 60},
        "clips": [
            {"id": "c000", "start_s": 95.98, "end_s": 125.58, "frame_count": 1776}
        ],
    }
    got = run_js(f"""
      const spans = L.clipSpans({json.dumps(job)});
      const at = (n) => {{ const r = L.locate(spans, n / 60, 1); return r && r.frame; }};
      console.log(JSON.stringify([spans[0].startFrame, at(5759), at(5760), at(5759 + 1776), at(5760 + 1776)]));""")
    assert got == [5759, None, 0, 1775, None]


@node
def test_pitch_projection_matches_the_server():
    H = [
        0.87485103,
        0.00016433,
        -0.42641467,
        0.00981266,
        -1.74786157,
        0.70224533,
        -0.00029654,
        0.02491683,
        0.00514566,
    ]
    k1 = 0.0201
    xy = np.array([[0.0, 0.0], [20.0, -10.0], [-30.0, 25.0]])
    matrix = np.array(H).reshape(3, 3)
    want, w = geo.pitch_to_image(matrix, xy, geo.make_distortion(k1))
    got = run_js(f"""const Hi = L.invert3({H});
      console.log(JSON.stringify({xy.tolist()}.map(([x, y]) => L.pitchToImage(Hi, {k1}, x, y))));""")
    for g, expected, depth in zip(got, want, w, strict=True):
        if depth > 0 and np.all(np.abs(expected - 0.5) < 1.5):
            assert g == pytest.approx(expected.tolist(), abs=1e-6)
        else:
            assert g is None


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg is not installed",
)
def test_match_video_map_finds_the_frame_offset(tmp_path):
    def ffmpeg(*args):
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)

    original = tmp_path / "match.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x180:rate=25",
        "-frames:v",
        "100",
        "-c:v",
        "libx264",
        str(original),
    )
    clips = tmp_path / "clips"
    clips.mkdir()
    ffmpeg(
        "-ss",
        f"{(31 - 0.5) / 25}",
        "-i",
        str(original),
        "-frames:v",
        "40",
        "-c:v",
        "libx264",
        str(clips / "a.mp4"),
    )
    manifest = {"fps": 25.0, "total_frames": 100,
                "segments": [{"file": "a.mp4", "start_frame": 30, "frame_count": 40}]}  # fmt: skip
    (clips / "segments.json").write_text(json.dumps(manifest))
    assert bm.find_offset(original, clips) == 1
    (clips / "segments.json").write_text(json.dumps({**manifest, "total_frames": 99}))
    with pytest.raises(ValueError, match="frames"):
        bm.find_offset(original, clips)


@node
def test_a_person_only_job_shows_detection_and_the_kit_fit_instead_of_looking_stalled():
    waiting = {**clip("queued"), "detected": True, "phase": "waiting for kits"}
    job = {"status": "running",
           "stages": {"segment": {"status": "done"},
                      "track": {"status": "running", "clips_done": 0, "clips_total": 3, "clips_detected": 2}},
           "clips": [waiting, waiting, clip("running")]}  # fmt: skip
    fitting = json.loads(json.dumps(job))
    fitting["stages"]["track"].update(clips_detected=3, phase="fitting kits")
    fitting["clips"] = [waiting] * 3
    fitted = {**fitting, "kit_model": {"status": "done"}}
    fitted["stages"] = json.loads(json.dumps(job["stages"]))
    del fitted["stages"]["track"]["clips_detected"]
    listed = {**job, "clips": 3}  # the jobs list has no per-clip data
    got = run_js(
        f"const jobs = {json.dumps([job, fitting, listed, fitted])};"
        "console.log(JSON.stringify([S.clipState(jobs[0].clips[0]), S.stageLine(jobs[0]), S.stageLine(jobs[1]),"
        " S.workStages(jobs[2]).map(S.stageText), S.stageLine(jobs[3])]))"
    )
    state, detecting, fit, chips, after = got
    assert state == "detected"
    assert "Tracking clip c000" in detecting and "2 of 3 clips detected" in detecting
    assert "kit colours" in fit and "3 of 3 clips detected" in fit
    assert chips == ["Detection 2/3", "Tracking 0/3"]
    assert "waiting for the match" not in after
