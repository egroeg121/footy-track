"""The two job stages (track, calibrate), worker processes and resuming after a restart."""

from __future__ import annotations

import json
import shutil
import signal

from footy_track.inference import parallel
from footy_track.inference.jobs import (
    JobRunner,
    fake_detector_factory,
    make_chunk_segmenter,
)


def make_runner(path, **kwargs) -> JobRunner:
    return JobRunner(
        path,
        detector_factory=fake_detector_factory,
        segmenter=make_chunk_segmenter(chunk_frames=10),
        **kwargs,
    )


def run(runner, video, **options) -> dict:
    job_id, dest = runner.allocate(
        "match.mp4", ".mp4", {"max_frames": None, "stride": 1, **options}
    )
    shutil.copy(video, dest)
    runner.submit(job_id)
    assert runner.wait_idle(240)
    return runner.get(job_id)


def outputs(runner, job) -> list:
    root = runner.job_dir(job["id"]) / "out"
    return [
        (root / c["id"] / name).read_text()
        for c in job["clips"]
        for name in ("tracklets.jsonl", "ball_track.jsonl")
    ]


def test_worker_processes_give_the_serial_results(tmp_path, video_path):
    results = []
    for workers in (1, 2):
        runner = make_runner(tmp_path / str(workers), workers=workers)
        job = run(runner, video_path)
        runner.shutdown()
        assert job["status"] == "done", job["error"]
        assert [c["status"] for c in job["clips"]] == ["done"] * 3
        assert job["stages"]["track"]["clips_done"] == 3
        assert "calibrate" not in job["stages"]
        results.append(outputs(runner, job))
    assert results[0] == results[1]


def test_calibration_is_its_own_stage(tmp_path, video_path):
    """With the real solver, which cannot calibrate these blank frames: the clips stay viewable."""
    for workers in (1, 2):
        runner = make_runner(tmp_path / str(workers), workers=workers)
        job = run(runner, video_path, calibrate=True, ground="emirates")
        runner.shutdown()
        assert job["status"] == "done", job["error"]
        stage = job["stages"]["calibrate"]
        assert (stage["clips_done"], stage["clips_total"]) == (3, 3)
        for clip in job["clips"]:
            assert clip["status"] == "done"
            assert clip["calibration"]["status"] in ("done", "failed")
            assert runner.clip_file(job["id"], clip["id"], "overlay.mp4").is_file()
            assert clip["summary"]["calibration"]["status"]


def test_restart_resumes_calibration_without_tracking_again(tmp_path, video_path):
    runner = make_runner(tmp_path / "jobs")
    job = run(runner, video_path, calibrate=True, ground="emirates")
    runner.shutdown()
    before = outputs(runner, job)
    # as if the server stopped while calibrating the last clip
    job["status"] = "running"
    job["stages"]["calibrate"]["status"] = "running"
    job["clips"][2]["calibration"] = {"status": "running", "error": None}
    path = runner.job_dir(job["id"]) / "job.json"
    path.write_text(json.dumps(job))

    def no_detector():
        raise AssertionError("tracking must not run again")

    again = JobRunner(tmp_path / "jobs", detector_factory=no_detector)
    assert again.wait_idle(240)
    resumed = again.get(job["id"])
    again.shutdown()
    assert resumed["status"] == "done", resumed["error"]
    assert resumed["resumes"] == 1
    assert resumed["clips"][2]["calibration"]["status"] in ("done", "failed")
    assert outputs(again, resumed) == before


def test_restart_takes_over_an_older_job_and_keeps_its_finished_clips(
    tmp_path, video_path
):
    runner = make_runner(tmp_path / "jobs")
    job = run(runner, video_path, calibrate=True, ground="emirates")
    runner.shutdown()
    # an interrupted job as the previous version wrote it: one stage per clip, the last clip unfinished
    job["status"] = "running"
    del job["stages"]["calibrate"], job["rig_choice"]
    job["stages"]["track"].update(status="running", clips_done=2)
    for clip in job["clips"]:
        del clip["calibration"]
    job["clips"][2].update(status="running", summary=None, overlay=None, seconds=None)
    path = runner.job_dir(job["id"]) / "job.json"
    path.write_text(json.dumps(job))

    again = make_runner(tmp_path / "jobs", workers=2)
    assert again.wait_idle(240)
    resumed = again.get(job["id"])
    again.shutdown()
    assert resumed["status"] == "done", resumed["error"]
    assert resumed["clips"][:2] == [
        {**c, "calibration": resumed["clips"][i]["calibration"]}
        for i, c in enumerate(job["clips"][:2])
    ]  # untouched
    assert [c["calibration"]["status"] for c in resumed["clips"][:2]] == ["done"] * 2
    assert resumed["clips"][2]["status"] == "done"
    assert resumed["clips"][2]["calibration"]["status"] in ("done", "failed")
    assert resumed["stages"]["calibrate"]["clips_done"] == 3


class DyingProcesses(parallel.InlineTasks):
    """The first ``deaths`` tasks report a dead worker process."""

    def __init__(self, deaths: int, exit_code: int) -> None:
        self.left, self.exit_code = deaths, exit_code

    def start(self, target, args, **local):
        if self.left:
            self.left -= 1
            return parallel._DoneTask((parallel.DIED, self.exit_code))
        return super().start(target, args, **local)


def test_a_dead_worker_is_retried_and_only_fails_its_own_clip(tmp_path, video_path):
    for deaths, code, statuses in (
        (1, -signal.SIGKILL, ["done", "done", "done"]),
        (2, -signal.SIGKILL, ["failed", "done", "done"]),
        (4, -signal.SIGTERM, ["done", "done", "done"]),  # the server being stopped
    ):
        runner = make_runner(tmp_path / f"{deaths}{code}")
        runner.tasks = DyingProcesses(deaths, code)
        job = run(runner, video_path)
        runner.shutdown()
        assert [c["status"] for c in job["clips"]] == statuses


def test_restart_keeps_submission_order(tmp_path, monkeypatch):
    """Job ids are random: the queue after a restart follows ``created``, not the directory name."""
    for job_id, created in (("bbbbbbbbbbbb", 1.0), ("aaaaaaaaaaaa", 2.0)):
        d = tmp_path / job_id
        d.mkdir()
        job = {"id": job_id, "status": "queued", "created": created, "clips": []}
        job["stages"] = {"segment": {"status": "queued"}}
        (d / "job.json").write_text(json.dumps(job))
    monkeypatch.setattr(JobRunner, "_worker", lambda self: None)  # only load
    runner = JobRunner(tmp_path, detector_factory=None, segmenter=None)
    assert runner._queue == ["bbbbbbbbbbbb", "aaaaaaaaaaaa"]
