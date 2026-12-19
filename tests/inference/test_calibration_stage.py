"""Calibration + projection stage of inference: rig policy, quality states, synthetic known-camera projection checks,
and the opt-in wiring in ``run_inference`` / the job runner. The PTZ solver itself is replaced by a synthetic
per-frame camera (``tests/calibration/test_ptz_temporal.py`` covers the solver)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from footy_track.ball_trackers.detection_tracker import (
    DETECTED,
    INTERPOLATED,
    NONE,
    BallPoint,
)
from footy_track.calibration import ptz, rig_search
from footy_track.inference import calibration as cb
from footy_track.inference import jobs as jobs_mod
from footy_track.inference import pitch_track as pt
from footy_track.inference.fake_detector import FakeDetector
from footy_track.inference.jobs import JobNotFound
from footy_track.inference.pipeline import InferenceConfig, run_inference
from footy_track.inference.web.app import create_app
from footy_track.projection import ball_height as bh

from .test_pipeline import N, _make_video  # noqa: F401 (the tiny synthetic video)
from .test_web import wait_done

C = np.array([0.1, -66.5, 15.7])
K1 = 0.0147
RIG_VEC = np.array([*C, 0.0, K1])
FPS = 25.0


def _camera(pan_deg=90.0, tilt_deg=14.0, f=3200.0) -> ptz.Camera:
    return ptz.Camera(np.radians(pan_deg), np.radians(tilt_deg), np.log(f), 0.0, C, K1)


def _rig(source=cb.KNOWN) -> cb.RigChoice:
    note = "a guess for a ground without a rig" if source == cb.GENERIC else "test rig"
    return cb.RigChoice(
        cb.RIG_DIR / "emirates.json",
        source,
        "emirates" if source == cb.KNOWN else None,
        source == cb.KNOWN,
        note,
    )


def _calibration(
    n=30, cams=None, state=cb.ACCEPTED, q=0.8, rig=None, offset=0
) -> cb.ClipCalibration:
    cams = cams or [_camera() for _ in range(n)]
    states = np.array([[c.pan, c.tilt, c.logf] for c in cams])
    H = np.stack([c.homography() for c in cams])
    cal = cb.ClipCalibration(
        offset, n, [state] * n, np.full(n, q), states, H, RIG_VEC, rig or _rig()
    )
    cal.summary = cb.summarise(cal, cal.rig)
    return cal


def _foot_box(cam: ptz.Camera, xy, h_norm=0.12, w_norm=0.02):
    """A normalised box (x, y, w, h) whose bottom-centre is the image of pitch point ``xy``."""
    uv, ok = cam.pitch_to_image(np.array([xy], float))
    assert ok[0]
    return {
        "x": uv[0, 0] - w_norm / 2,
        "y": uv[0, 1] - h_norm,
        "w": w_norm,
        "h": h_norm,
    }


def _tracklet(frame, tid, bbox, label="player"):
    return {
        "frame_index": frame,
        "track_id": tid,
        "tags": [label, "lap"],
        "bbox": bbox,
        "confidence": 0.9,
        "is_interpolated": False,
    }


# ------------------------------------------------------------------ rig policy


def test_known_ground_gets_its_rig_and_normal_confidence():
    r = cb.resolve_rig("emirates")
    assert (r.source, r.ground, r.confidence, r.label_derived) == (
        cb.KNOWN,
        "emirates",
        "normal",
        True,
    )
    assert cb.resolve_rig("Vitality").ground == "vitality"


def test_ground_is_taken_from_the_name_only_for_known_prefixes():
    assert (
        cb.resolve_rig("auto", clip_hint="arsenal_nottinghamforest").ground
        == "emirates"
    )  # an Arsenal home match
    assert (
        cb.resolve_rig("auto", clip_hint="arsenal_bournemouth_1st_seg060").ground
        == "vitality"
    )
    # the home team decides the ground of "<home>-vs-<away>-<season>" names, for grounds that have a rig
    home = cb.resolve_rig("auto", clip_hint="arsenal-vs-chelsea-2026-27")
    assert home.ground == "emirates"
    assert (
        cb.resolve_rig("auto", clip_hint="bournemouth-vs-liverpool-2026-27").ground
        == "vitality"
    )
    assert (
        cb.resolve_rig("auto", clip_hint="chelsea-vs-arsenal-2026-27").source
        == cb.GENERIC
    )  # away
    unk = cb.resolve_rig("auto", clip_hint="nottingham-forest-vs-coventry-city-2026-27")
    assert (
        unk.source == cb.GENERIC and unk.confidence == "low"
    )  # never guessed for an unknown ground


def test_unknown_ground_is_the_generic_prior_flagged_low_confidence():
    r = cb.resolve_rig(None)
    assert r.source == cb.GENERIC and r.confidence == "low" and not r.label_derived
    assert "guess" in r.note
    assert r.brief()["confidence"] == "low"


def test_explicit_rig_file_wins(tmp_path):
    f = tmp_path / "mine.json"
    shutil.copy(cb.RIG_DIR / "vitality.json", f)
    r = cb.resolve_rig("emirates", rig_json=f)
    assert r.source == cb.GIVEN and r.path == f


# ------------------------------------------------------------------ quality states and summary


def test_frame_quality_is_the_smaller_neighbouring_f1():
    f1 = {0: 0.9, 5: 0.7, 10: 0.2}
    q = cb._frame_quality(f1, 12, np.ones(12, bool))
    assert q[0] == 0.9 and q[5] == 0.7
    assert (
        q[3] == 0.7 and q[7] == 0.2 and q[11] == 0.2
    )  # min of the two sides; one side at the end
    q2 = cb._frame_quality(f1, 12, np.arange(12) != 3)
    assert np.isnan(q2[3])


def test_states_separate_confirmed_unconfirmed_and_not_main_camera():
    q = np.array([0.9, 0.4, 0.1, np.nan, np.nan])
    solved = np.array([True, True, True, False, False])
    st = cb._states_from(q, solved, [[0, 3]])  # frames 0-3 are main camera, 4 is not
    assert st == [
        cb.ACCEPTED,
        cb.UNCONFIRMED,
        cb.LOW_QUALITY,
        cb.NO_CALIBRATION,
        cb.NOT_MAIN,
    ]


def test_summary_status_known_rig_confirmed_is_ok():
    assert _calibration().summary["status"] == cb.OK


def test_summary_status_generic_rig_is_low_confidence_even_when_lines_agree():
    s = _calibration(rig=_rig(cb.GENERIC)).summary
    assert s["status"] == cb.LOW_CONFIDENCE and s["confidence"] == "low"
    assert any("guess" in r for r in s["reasons"])


def test_summary_status_unconfirmed_and_uncalibrated():
    assert (
        _calibration(state=cb.UNCONFIRMED, q=0.4).summary["status"] == cb.LOW_CONFIDENCE
    )
    s = _calibration(state=cb.NOT_MAIN, q=np.nan).summary
    assert s["status"] == cb.NOT_CALIBRATED and s["confidence"] == "none"
    assert s["frames"]["projectable"] == 0 and s["frames"][cb.NOT_MAIN] == 30


# ------------------------------------------------------------------ projection with a known camera


def test_players_roundtrip_image_to_pitch_to_image():
    cam = _camera()
    cal = _calibration(cams=[cam] * 3)
    truth = [(-20.0, -3.0), (5.0, 12.5), (30.0, 25.0)]
    rows = [_tracklet(1, i, _foot_box(cam, xy)) for i, xy in enumerate(truth)]
    pos, camrows = pt.build_positions(rows, [], cal, [0, 1, 2], FPS)
    objs = pos[1]["objects"]
    assert len(objs) == 3 and pos[0]["objects"] == []
    for o, xy in zip(objs, truth, strict=True):
        assert (o["x"], o["y"]) == pytest.approx(
            xy, abs=0.02
        )  # exact up to the 2 dp rounding
        assert (
            o["in_pitch"] and o["flag"] is None and o["sigma_m"] > 0.4
        )  # the calibration floor is in sigma
        back, _ = cam.pitch_to_image(
            np.array([[o["x"], o["y"]]])
        )  # ... and back to the foot pixel
        foot = rows[objs.index(o)]["bbox"]
        assert back[0] == pytest.approx(
            [foot["x"] + foot["w"] / 2, foot["y"] + foot["h"]], abs=2e-4
        )
    assert camrows[1]["state"] == cb.ACCEPTED and len(camrows[1]["H"]) == 9
    assert camrows[1]["f_px"] == pytest.approx(3200.0, abs=0.1)


def test_referee_kind_and_out_of_bounds_flag():
    cam = _camera()
    cal = _calibration(cams=[cam])
    rows = [
        _tracklet(0, 1, _foot_box(cam, (10.0, 0.0)), "referee"),
        _tracklet(0, 2, _foot_box(cam, (60.0, 0.0))),
    ]
    objs = pt.build_positions(rows, [], cal, [0], FPS)[0][0]["objects"]
    assert objs[0]["kind"] == "referee" and objs[0]["in_pitch"]
    assert (
        objs[1]["flag"] == "out_of_bounds" and not objs[1]["in_pitch"]
    )  # kept, flagged, not dropped


def test_sigma_is_larger_when_unconfirmed_and_when_the_rig_is_a_guess():
    cam = _camera()
    rows = [_tracklet(0, 1, _foot_box(cam, (10.0, 5.0)))]

    def sigma(**kw):
        return pt.build_positions(rows, [], _calibration(cams=[cam], **kw), [0], FPS)[
            0
        ][0]["objects"][0]["sigma_m"]

    base = sigma()
    assert sigma(state=cb.UNCONFIRMED, q=0.4) > 2 * base
    assert sigma(rig=_rig(cb.GENERIC)) > 1.5 * base


@pytest.mark.parametrize("state", [cb.LOW_QUALITY, cb.NOT_MAIN, cb.NO_CALIBRATION])
def test_frames_without_a_usable_camera_project_nothing_but_are_recorded(state):
    cam = _camera()
    cal = _calibration(cams=[cam], state=state, q=0.1)
    rows = [_tracklet(0, 1, _foot_box(cam, (10.0, 5.0)))]
    ball = [BallPoint(0, DETECTED, 1, 0.5, 0.5, 0.01, 0.02, 0.9)]
    pos, camrows = pt.build_positions(rows, ball, cal, [0], FPS)
    assert pos[0]["cal"] == state and pos[0]["objects"] == []
    assert pos[0]["ball"]["x"] is None and "H" not in camrows[0]


def test_frames_outside_the_calibrated_range_are_no_calibration():
    cal = _calibration(n=5, offset=10)  # calibrated frames 10..14
    assert cal.frame_state(3) == cb.NO_CALIBRATION and cal.camera(3) is None
    assert cal.camera(12) is not None


# ------------------------------------------------------------------ ball


def _ball_points(P, cams, source=DETECTED):
    pts = []
    for k, (p, c) in enumerate(zip(P, cams, strict=True)):
        uv, _ = bh.project_points(c, p[None])
        pts.append(
            BallPoint(
                k, source, 1, uv[0, 0] - 0.003, uv[0, 1] - 0.004, 0.006, 0.008, 0.9
            )
        )
    return pts


def test_ball_ground_position_and_height_from_a_synthetic_flight():
    t = np.arange(0, 2.6, 1 / FPS)
    v0, p0 = (12.0, 5.0, 13.0), (-20.0, 0.0, 0.11)
    P = np.column_stack(
        [p0[0] + v0[0] * t, p0[1] + v0[1] * t, p0[2] + v0[2] * t - 0.5 * bh.G * t**2]
    )
    cams = []
    for p in P:
        d = p[:2] - C[:2]
        cams.append(
            ptz.Camera(
                np.arctan2(d[1], d[0]),
                np.arctan2(C[2], np.hypot(*d)),
                np.log(3500.0),
                0.0,
                C,
                K1,
            )
        )
    cal = _calibration(n=len(t), cams=cams)
    ball = _ball_points(P, cams)
    pos, _ = pt.build_positions([], ball, cal, list(range(len(t))), FPS)
    k = len(t) // 2
    b = pos[k]["ball"]
    assert b["height"]["state"] == "airborne"
    assert b["height"]["z"] == pytest.approx(P[k, 2], abs=0.3)
    assert (b["height"]["x"], b["height"]["y"]) == pytest.approx(
        tuple(P[k, :2]), abs=1.0
    )  # the shadow point
    assert b["height"]["z_sigma_m"] < 1.5
    # the homography answer is the apparent ground position: wrong for an airborne ball, farther from the camera
    d_app = np.hypot(b["x"] - C[0], b["y"] - C[1])
    d_true = np.hypot(P[k, 0] - C[0], P[k, 1] - C[1])
    assert d_app > d_true + 1.0
    assert b["shift_per_m"] > 0
    summ = pt.projection_summary(pos, FPS, 1)
    assert summ["ball"]["height_states"]["airborne"] > 20


def test_ball_height_is_not_invented_when_the_track_is_short_or_interpolated():
    cam = _camera()
    cal = _calibration(n=6, cams=[cam] * 6)
    ball = [
        BallPoint(k, DETECTED, 1, 0.5 + 0.01 * k, 0.4, 0.006, 0.008, 0.9)
        for k in range(4)
    ]
    ball += [
        BallPoint(4, INTERPOLATED, 1, 0.6, 0.4, 0.006, 0.008, None),
        BallPoint(5, NONE),
    ]
    pos, _ = pt.build_positions([], ball, cal, list(range(6)), FPS)
    for r in pos[:5]:
        h = r["ball"]["height"]
        assert h["state"] == bh.UNRESOLVED and "z" not in h  # no number at all
        assert r["ball"]["x"] is not None  # the apparent ground position is still given
    assert pos[5]["ball"] is None


def test_projection_summary_flags_implausible_speeds():
    cam = _camera()
    cal = _calibration(n=3, cams=[cam] * 3)
    xs = [0.0, 0.2, 40.0]  # 5 m/s, then 40 m in 0.04 s
    rows = [_tracklet(f, 7, _foot_box(cam, (x, 0.0))) for f, x in enumerate(xs)]
    pos, _ = pt.build_positions(rows, [], cal, [0, 1, 2], FPS)
    s = pt.projection_summary(pos, FPS, 1)
    assert (
        s["player_speed_ms"]["max"] > 100
        and s["player_speed_ms"]["frac_over_plausible"] == 0.5
    )
    assert s["in_pitch_frac"] == 1.0


# ------------------------------------------------------------------ run_inference wiring


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    return path


def _patch_solver(monkeypatch, state=cb.ACCEPTED, q=0.8):
    calls = []

    def fake(video, work_dir, rig, **kw):
        calls.append({"rig": rig, **kw})
        return _calibration(n=N, rig=rig, state=state, q=q, offset=kw.get("start", 0))

    monkeypatch.setattr(cb, "calibrate_clip", fake)
    return calls


def test_calibration_is_off_by_default_and_outputs_are_unchanged(
    video, tmp_path, monkeypatch
):
    calls = _patch_solver(monkeypatch)
    out = tmp_path / "out"
    s = run_inference(video, out, FakeDetector(), InferenceConfig(batch_size=4))
    assert calls == []
    assert not any(
        (out / n).exists()
        for n in (
            "calibration.json",
            "pitch_positions.jsonl",
            "calibration_frames.jsonl",
        )
    )
    assert "calibration" not in s and "pitch" not in s and "calibrate_seconds" not in s
    assert s["config"]["calibrate"] is False


def test_calibrate_writes_artifacts_and_summary_blocks(video, tmp_path, monkeypatch):
    calls = _patch_solver(monkeypatch)
    out = tmp_path / "out"
    phases = []
    s = run_inference(
        video,
        out,
        FakeDetector(),
        InferenceConfig(batch_size=4, calibrate=True, ground="emirates"),
        on_phase=phases.append,
    )
    assert phases == ["calibrating"]
    assert calls[0]["rig"].ground == "emirates" and calls[0]["start"] == 0
    assert s["calibration"]["status"] == cb.OK and s["pitch"]["frames"] == N
    assert s["pitch"]["objects_projected"] > 0 and s["calibrate_seconds"] is not None
    rows = [
        json.loads(line)
        for line in (out / "pitch_positions.jsonl").read_text().splitlines()
    ]
    assert len(rows) == N and {
        "frame_index",
        "t_s",
        "cal",
        "q",
        "objects",
        "ball",
    } <= set(rows[0])
    assert (
        json.loads((out / "calibration.json").read_text())["rig"]["source"] == cb.KNOWN
    )
    assert len((out / "calibration_frames.jsonl").read_text().splitlines()) == N
    # the existing outputs are all still there, untouched
    for name in (
        "detections.jsonl",
        "tracklets.jsonl",
        "ball_track.jsonl",
        "summary.json",
    ):
        assert (out / name).exists()


def test_calibrate_with_unknown_ground_uses_the_generic_prior_and_says_so(
    video, tmp_path, monkeypatch
):
    calls = _patch_solver(monkeypatch)
    s = run_inference(
        video,
        tmp_path / "out",
        FakeDetector(),
        InferenceConfig(batch_size=4, calibrate=True),
    )
    assert calls[0]["rig"].source == cb.GENERIC
    assert (
        s["calibration"]["status"] == cb.LOW_CONFIDENCE
        and s["calibration"]["rig"]["confidence"] == "low"
    )


def test_start_and_max_frames_calibrate_the_same_range(video, tmp_path, monkeypatch):
    calls = _patch_solver(monkeypatch)
    cfg = InferenceConfig(
        batch_size=4,
        calibrate=True,
        ground="emirates",
        start=5,
        max_frames=10,
        stride=2,
    )
    out = tmp_path / "out"
    run_inference(video, out, FakeDetector(), cfg)
    assert (calls[0]["start"], calls[0]["max_frames"], calls[0]["stride"]) == (5, 10, 2)
    first = json.loads((out / "pitch_positions.jsonl").read_text().splitlines()[0])
    assert first["frame_index"] == 5


def test_a_calibration_crash_does_not_sink_the_tracking(video, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("solver exploded")

    monkeypatch.setattr(cb, "calibrate_clip", boom)
    out = tmp_path / "out"
    s = run_inference(
        video,
        out,
        FakeDetector(),
        InferenceConfig(batch_size=4, calibrate=True, ground="emirates"),
    )
    assert (
        s["calibration"]["status"] == cb.FAILED
        and "solver exploded" in s["calibration"]["reasons"][0]
    )
    assert s["pitch"] is None and not (out / "pitch_positions.jsonl").exists()
    assert (out / "tracklets.jsonl").exists() and s["frames_processed"] == N


def test_uncalibratable_clip_is_reported_not_projected(video, tmp_path, monkeypatch):
    _patch_solver(monkeypatch, state=cb.NOT_MAIN, q=np.nan)
    s = run_inference(
        video,
        tmp_path / "out",
        FakeDetector(),
        InferenceConfig(batch_size=4, calibrate=True, ground="emirates"),
    )
    assert s["calibration"]["status"] == cb.NOT_CALIBRATED
    assert s["pitch"]["objects_projected"] == 0 and s["pitch"]["frames_projected"] == 0


# ------------------------------------------------------------------ job runner and API


def _submit(runner, video_path, **options):
    job_id, dest = runner.allocate(
        "match.mp4", ".mp4", {"max_frames": None, "stride": 1, **options}
    )
    shutil.copy(video_path, dest)
    runner.submit(job_id)
    return job_id


def test_job_with_calibration_serves_the_artifacts_and_records_the_rig(
    runner, video_path, monkeypatch
):
    _patch_solver(monkeypatch)
    job_id = _submit(runner, video_path, calibrate=True, ground="emirates")
    assert runner.wait_idle()
    job = runner.get(job_id)
    assert job["status"] == "done", job["error"]
    assert job["stages"]["rig"]["status"] == "done" and job["rig"]["source"] == cb.KNOWN
    for clip in job["clips"]:
        assert (
            clip["summary"]["calibration"]["status"] == cb.OK and clip["phase"] is None
        )
        for name in (
            "calibration.json",
            "calibration_frames.jsonl",
            "pitch_positions.jsonl",
        ):
            assert runner.clip_file(job_id, clip["id"], name).is_file()


def test_job_without_calibration_has_no_rig_stage_or_files(runner, video_path):
    job_id = _submit(runner, video_path)
    assert runner.wait_idle()
    job = runner.get(job_id)
    assert "rig" not in job["stages"] and job["rig"] is None
    with pytest.raises(JobNotFound):
        runner.clip_file(job_id, "c000", "pitch_positions.jsonl")


def _estimated_rig():
    return cb.RigChoice(
        cb.RIG_DIR / "vitality.json", cb.ESTIMATED, None, False, "estimated in test"
    )


def _patch_video_search(monkeypatch, result):
    seen = []

    def fake(video, work_dir, **kw):
        seen.append(video)
        return result

    monkeypatch.setattr(cb, "estimate_rig_from_video", fake)
    return seen


def test_unknown_ground_with_few_clips_estimates_the_rig_from_the_whole_upload(
    runner, video_path, monkeypatch
):
    _patch_solver(monkeypatch)
    seen = _patch_video_search(
        monkeypatch, (_estimated_rig(), {"status": "ok", "n_units": 9})
    )
    job_id = _submit(runner, video_path, calibrate=True)  # no ground
    assert runner.wait_idle()
    job = runner.get(job_id)
    assert [v.name for v in seen] == ["input.mp4"]  # the source video, not a clip
    assert job["rig"]["source"] == cb.ESTIMATED
    assert job["rig"]["search"] == {"status": "ok", "n_units": 9, "method": "video"}
    assert job["clips"][0]["summary"]["calibration"]["rig"]["source"] == cb.ESTIMATED


def test_unknown_ground_falls_back_to_generic_when_the_video_search_aborts(
    runner, video_path, monkeypatch
):
    _patch_solver(monkeypatch)
    _patch_video_search(
        monkeypatch, (None, {"status": "aborted", "reasons": ["too few anchors"]})
    )
    job_id = _submit(runner, video_path, calibrate=True)
    assert runner.wait_idle()
    job = runner.get(job_id)
    assert job["rig"]["source"] == cb.GENERIC and job["rig"]["confidence"] == "low"
    assert job["rig"]["search"]["reasons"] == ["too few anchors"]
    assert all(
        c["summary"]["calibration"]["status"] == cb.LOW_CONFIDENCE for c in job["clips"]
    )


def test_estimate_rig_off_runs_no_search(runner, video_path, monkeypatch):
    _patch_solver(monkeypatch)
    seen = _patch_video_search(monkeypatch, (_estimated_rig(), {"status": "ok"}))
    job_id = _submit(runner, video_path, calibrate=True, estimate_rig=False)
    assert runner.wait_idle()
    job = runner.get(job_id)
    assert not seen and job["rig"]["source"] == cb.GENERIC
    assert job["rig"]["search"] is None


def test_cancel_during_the_video_rig_search_cancels_the_job(
    runner, video_path, monkeypatch
):
    _patch_solver(monkeypatch)

    def cancelled_search(video, work_dir, *, cancel, **kw):
        cancel.set()
        raise RuntimeError("cancelled")

    monkeypatch.setattr(cb, "estimate_rig_from_video", cancelled_search)
    job_id = _submit(runner, video_path, calibrate=True)
    assert runner.wait_idle()
    assert runner.get(job_id)["status"] == "cancelled"


def test_unknown_ground_estimates_the_rig_from_enough_clips(
    runner, video_path, monkeypatch
):
    _patch_solver(monkeypatch)
    monkeypatch.setattr(rig_search, "MIN_UNITS", 2)
    monkeypatch.setattr(jobs_mod, "MIN_CLIPS_FOR_RIG_SEARCH", 2)
    seen = {}

    def fake_estimate(clips, work_dir, **kw):
        seen["n"] = len(clips)
        return cb.RigChoice(
            cb.RIG_DIR / "vitality.json", cb.ESTIMATED, None, False, "estimated in test"
        ), {"status": "ok", "n_units": 2}

    monkeypatch.setattr(cb, "estimate_rig", fake_estimate)
    job_id = _submit(runner, video_path, calibrate=True)
    assert runner.wait_idle()
    job = runner.get(job_id)
    assert (
        seen["n"] == 2
        and job["rig"]["source"] == cb.ESTIMATED
        and job["rig"]["search"]["status"] == "ok"
    )
    assert job["clips"][0]["summary"]["calibration"]["rig"]["source"] == cb.ESTIMATED


def test_an_aborted_clip_search_falls_back_to_the_whole_video(
    runner, video_path, monkeypatch
):
    _patch_solver(monkeypatch)
    monkeypatch.setattr(rig_search, "MIN_UNITS", 2)
    monkeypatch.setattr(jobs_mod, "MIN_CLIPS_FOR_RIG_SEARCH", 2)
    monkeypatch.setattr(
        cb,
        "estimate_rig",
        lambda *a, **k: (None, {"status": "aborted", "reasons": ["too few anchors"]}),
    )
    _patch_video_search(monkeypatch, (_estimated_rig(), {"status": "ok"}))
    job_id = _submit(runner, video_path, calibrate=True)
    assert runner.wait_idle()
    job = runner.get(job_id)
    search = job["rig"]["search"]
    assert job["rig"]["source"] == cb.ESTIMATED and search["method"] == "video"
    assert search["clips_search"]["reasons"] == ["too few anchors"]


def test_api_options_and_validation(runner, video_path, monkeypatch):
    _patch_solver(monkeypatch)
    client = TestClient(create_app(runner, max_upload_bytes=5 * 1024 * 1024))
    assert client.get("/infer/api/config").json()["grounds"] == ["emirates", "vitality"]
    bad = client.post(
        "/infer/api/jobs?name=m.mp4&calibrate=true&ground=narnia",
        content=video_path.read_bytes(),
    )
    assert bad.status_code == 400
    res = client.post(
        "/infer/api/jobs?name=m.mp4&calibrate=true&ground=emirates",
        content=video_path.read_bytes(),
    )
    assert res.status_code == 201
    job = wait_done(client, res.json()["id"])
    assert (
        job["options"]["calibrate"] is True and job["options"]["ground"] == "emirates"
    )
    r = client.get(f"/infer/api/jobs/{job['id']}/clips/c000/pitch_positions.jsonl")
    assert r.status_code == 200 and r.headers["content-type"].startswith(
        "application/x-ndjson"
    )
    assert (
        client.get(f"/infer/api/jobs/{job['id']}/clips/c000/calibration.json").json()[
            "status"
        ]
        == cb.OK
    )
    # without the flag the options are exactly what they were before this feature
    plain = client.post("/infer/api/jobs?name=m.mp4", content=video_path.read_bytes())
    assert wait_done(client, plain.json()["id"])["options"] == {
        "max_frames": None,
        "stride": 1,
    }
