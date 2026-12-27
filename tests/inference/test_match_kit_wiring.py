"""Person-only roles come from one kit model per match, through the job runner and the CLI.

The synthetic match has three clips. The last shows only one team, the referees and a goalkeeper: kits learnt from
that clip alone take the referees for the second team, so these tests fail if roles go back to being learnt per clip.
The detector here calls everybody ``player``, so the referee can only come from the kits.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from footy_track.identity import match_kits as MK
from footy_track.inference import jobs as jobs_mod
from footy_track.inference.jobs import DetectorHandle, JobRunner, make_chunk_segmenter
from footy_track.schema import FrameDetections, ObjectDetection
from footy_track.scripts import run_inference as cli

W, H, FRAMES = 640, 360, 10
JITTER = 4  # how much one shirt of a kit differs from the next
BGR = {
    "red": (40, 40, 200),
    "blue": (200, 150, 60),
    "black": (25, 25, 25),  # referee
    "yellow": (40, 230, 230),  # goalkeeper
}
ROLE = {
    "red": "player",
    "blue": "player",
    "black": "referee",
    "yellow": "goalkeeper",
}
# the referees stand in the middle of the grid: at its edge they would look like goalkeepers
CLIPS = [
    ["red"] * 8 + ["black"] * 3 + ["red"] * 12 + ["blue"] * 20 + ["yellow"],
    ["red"] * 8 + ["black"] + ["red"] * 7 + ["blue"] * 15,
    ["red"] * 8 + ["black"] * 2 + ["red"] * 4 + ["yellow"],
]


def _boxes(kinds: list[str]) -> list[tuple[str, dict]]:
    out, n = [], 0
    for kind in kinds:
        if kind == "yellow":  # the goalkeeper stands at the edge of play
            x, row = 0.01, 0
        else:
            x, row = 0.08 + 0.84 * (n % 20) / 20, n // 20
            n += 1
        out.append((kind, {"x": x, "y": 0.03 + 0.19 * row, "w": 0.03, "h": 0.17}))
    return out


def _paint(kinds: list[str]) -> np.ndarray:
    frame = np.full((H, W, 3), (40, 140, 40), np.uint8)  # grass
    rng = np.random.default_rng(0)
    for kind, b in _boxes(kinds):
        x, y = int(b["x"] * W), int(b["y"] * H)
        # no two shirts read the same: flat colours would leave the colour clusters no spread
        shade = np.clip(np.add(BGR[kind], rng.integers(-JITTER, JITTER + 1, 3)), 0, 255)
        frame[y : y + int(b["h"] * H), x : x + int(b["w"] * W)] = shade
    return frame


def _write(path: Path, clips: list[list[str]]) -> Path:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for kinds in clips:
        for _ in range(FRAMES):
            out.write(_paint(kinds))
    out.release()
    return path


class BlockDetector:
    """A person for every block that is not grass, read from the pixels; ``referees``: call the black ones referee."""

    def __init__(self, referees: bool = False) -> None:
        self.referees = referees

    def predict_frames(self, frames):
        out = []
        for i, frame in enumerate(frames):
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            grass = cv2.inRange(hsv, (30, 50, 30), (90, 255, 255))
            n, _, stats, _ = cv2.connectedComponentsWithStats(255 - grass)
            dets = []
            for x, y, w, h, area in stats[1:n]:
                if area < 300:
                    continue
                black = frame[y : y + h, x : x + w].mean() < 60
                dets.append(
                    ObjectDetection(
                        label="referee" if self.referees and black else "player",
                        confidence=0.9,
                        x=x / W,
                        y=y / H,
                        w=w / W,
                        h=h / H,
                    )
                )
            out.append(
                FrameDetections(uri=Path(f"f{i}"), width=W, height=H, detections=dets)
            )
        return out


def _runner(jobs: Path, detector=None, **kw) -> JobRunner:
    detector = detector or BlockDetector()
    return JobRunner(
        jobs,
        detector_factory=lambda: DetectorHandle(detector, "block", "none", "fake"),
        segmenter=make_chunk_segmenter(FRAMES),
        preview=False,
        **kw,
    )


def _run(runner: JobRunner, video: Path, **options) -> dict:
    job_id, dest = runner.allocate(
        "match.mp4",
        ".mp4",
        {"max_frames": None, "stride": 1, "person_only": True, **options},
    )
    shutil.copy(video, dest)
    runner.submit(job_id)
    assert runner.wait_idle(300)
    job = runner.get(job_id)
    assert job["status"] == "done", job["error"]
    assert [c["status"] for c in job["clips"]] == ["done"] * len(job["clips"])
    return job


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def _check_roles(out_dir: Path, kinds: list[str]) -> None:
    """Every tracked person has the role of the block painted where its box is."""
    rows = _rows(out_dir / "tracklets.jsonl")
    assert len(rows) >= (len(kinds) - 1) * FRAMES
    wrong = []
    for r in rows:
        kind, _ = min(
            _boxes(kinds),
            key=lambda k: (
                abs(k[1]["x"] - r["bbox"]["x"]) + abs(k[1]["y"] - r["bbox"]["y"])
            ),
        )
        if r["tags"][0] != ROLE[kind]:
            wrong.append((kind, r["tags"][0]))
    assert len(wrong) <= 0.02 * len(rows), sorted(set(wrong))


def _check_job(runner: JobRunner, job: dict) -> None:
    job_dir = runner.job_dir(job["id"])
    assert (job_dir / jobs_mod.KIT_MODEL_FILE).is_file()
    assert job["kit_model"]["status"] == "done" and job["kit_model"]["clips"] == 3
    fits = []
    for clip, kinds in zip(job["clips"], CLIPS, strict=True):
        _check_roles(job_dir / "out" / clip["id"], kinds)
        roles = clip["summary"]["kit_roles"]
        assert roles["kits"] == "match" and roles["referee_from"] == "kit"
        fits.append(roles["fit"])
    assert fits[0] == fits[1] == fits[2]  # one model for the whole match


@pytest.fixture
def match(tmp_path: Path) -> Path:
    return _write(tmp_path / "match.mp4", CLIPS)


@pytest.mark.parametrize("workers", [1, 2])
def test_job_labels_every_clip_with_one_match_model(tmp_path, match, workers):
    runner = _runner(tmp_path / "jobs", workers=workers)
    try:
        _check_job(runner, _run(runner, match))
    finally:
        runner.shutdown()


def test_job_restarted_after_the_fit_reuses_detections_and_model(tmp_path, match):
    jobs = tmp_path / "jobs"
    first = _runner(jobs)
    try:
        job = _run(first, match)
    finally:
        first.shutdown()
    job_dir = jobs / job["id"]
    model = (job_dir / jobs_mod.KIT_MODEL_FILE).read_bytes()
    # as if the server died while finishing the last clip
    job["status"] = "running"
    job["stages"]["track"]["status"] = "running"
    job["clips"][2].update(status="running", summary=None, overlay=None)
    (job_dir / "job.json").write_text(json.dumps(job))

    class NoDetector:
        def predict_frames(self, frames):
            raise AssertionError("detected again after a restart")

    second = _runner(jobs, NoDetector())
    try:
        assert second.wait_idle(300)
        again = second.get(job["id"])
        assert again["status"] == "done", again["error"]
        assert (job_dir / jobs_mod.KIT_MODEL_FILE).read_bytes() == model
        _check_job(second, again)
    finally:
        second.shutdown()


def test_job_with_an_unreliable_model_takes_the_detector_referee(tmp_path, match):
    class Contrary(BlockDetector):
        """Calls some of the red team referee: the kits cannot agree with that."""

        def predict_frames(self, frames):
            out = super().predict_frames(frames)
            for f in out:
                reds = [d for d in f.detections if d.x > 0.05 and d.y < 0.1]
                for d in reds[:4]:
                    f.detections[f.detections.index(d)] = d.model_copy(
                        update={"label": "referee"}
                    )
            return out

    runner = _runner(tmp_path / "jobs", Contrary())
    try:
        job = _run(runner, match)
        assert job["kit_model"]["reliable"] is False
        for clip in job["clips"]:
            roles = clip["summary"]["kit_roles"]
            assert roles["reliable"] is False and roles["referee_from"] == "detector"
            out = runner.job_dir(job["id"]) / "out" / clip["id"]
            referees = {
                r["track_id"]
                for r in _rows(out / "tracklets.jsonl")
                if r["tags"][0] == "referee"
            }
            assert len(referees) == 4
    finally:
        runner.shutdown()


def test_job_with_too_few_people_says_so_and_takes_the_detector_referee(
    tmp_path, match
):
    runner = _runner(tmp_path / "jobs", BlockDetector(referees=True))
    try:
        job = _run(runner, match, max_frames=1, max_clips=None, stride=10)
        assert job["kit_model"]["status"] == "done"  # 90 people: enough
        short = _write(tmp_path / "short.mp4", [["red", "blue", "black"]])
        job = _run(runner, short)
        assert job["kit_model"]["status"] == "failed"
        assert "Too few people" in job["kit_model"]["reason"]
        assert not (runner.job_dir(job["id"]) / jobs_mod.KIT_MODEL_FILE).exists()
        roles = job["clips"][0]["summary"]["kit_roles"]
        assert roles["status"] == "skipped" and roles["referee_from"] == "detector"
        assert "Too few people" in roles["reason"]
        assert roles["tracks"]["referee"] == 1 and roles["tracks"]["player"] == 2
    finally:
        runner.shutdown()


def test_cli_builds_a_match_model_and_applies_it_to_one_clip(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "UltralyticsObjectDetector", lambda **_kw: BlockDetector())
    weights = tmp_path / "weights.pt"
    weights.touch()
    videos = [_write(tmp_path / f"c{i}.mp4", [k]) for i, k in enumerate(CLIPS)]
    base = ["--weights", str(weights), "--device", "cpu", "--person-only"]
    out = tmp_path / "out"
    cli.main([*base, "--video", *map(str, videos), "--out", str(out)])
    for video, kinds in zip(videos, CLIPS, strict=True):
        _check_roles(out / video.stem, kinds)

    one = tmp_path / "one"
    model = out / "kit_model.json"
    cli.main(
        [*base, "--video", str(videos[2]), "--out", str(one), "--kit-model", str(model)]
    )
    _check_roles(one, CLIPS[2])

    # on its own, without the match model, that clip cannot be learnt
    alone = tmp_path / "alone"
    cli.main([*base, "--video", str(videos[2]), "--out", str(alone)])
    with pytest.raises(AssertionError):
        _check_roles(alone, CLIPS[2])


def test_cli_skips_a_failed_clip_keeps_the_rest_and_exits_non_zero(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "UltralyticsObjectDetector", lambda **_kw: BlockDetector())
    weights = tmp_path / "weights.pt"
    weights.touch()
    videos = [_write(tmp_path / f"c{i}.mp4", [k]) for i, k in enumerate(CLIPS)]
    broken = tmp_path / "broken.mp4"
    broken.write_text("not a video")
    base = ["--weights", str(weights), "--device", "cpu"]
    clips = [str(videos[0]), str(broken), *map(str, videos[1:])]
    for person_only in (False, True):
        out = tmp_path / f"out{int(person_only)}"
        flags = ["--person-only"] if person_only else []
        code = cli.main([*base, *flags, "--video", *clips, "--out", str(out)])
        assert code == 1
        assert f"FAILED {broken}" in capsys.readouterr().err
        for video, kinds in zip(videos, CLIPS, strict=True):
            summary = json.loads((out / video.stem / "summary.json").read_text())
            assert summary["frames_processed"] == FRAMES
            if person_only:
                _check_roles(out / video.stem, kinds)


def test_cli_keeps_earlier_results_when_a_later_clip_fails_to_finish(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(cli, "UltralyticsObjectDetector", lambda **_kw: BlockDetector())
    real = cli.finish_video

    def finish(detected, **kw):
        if detected.video.stem == "c1":
            raise RuntimeError("disk full")
        return real(detected, **kw)

    monkeypatch.setattr(cli, "finish_video", finish)
    weights = tmp_path / "weights.pt"
    weights.touch()
    videos = [_write(tmp_path / f"c{i}.mp4", [k]) for i, k in enumerate(CLIPS)]
    out = tmp_path / "out"
    args = ["--weights", str(weights), "--device", "cpu", "--person-only"]
    assert cli.main([*args, "--video", *map(str, videos), "--out", str(out)]) == 1
    for i in (0, 2):
        _check_roles(out / f"c{i}", CLIPS[i])


@pytest.mark.parametrize("cancel", [False, True])
def test_job_shows_the_kit_fit_and_cancels_while_it_reads_frames(
    tmp_path, match, monkeypatch, cancel
):
    runner = _runner(tmp_path / "jobs")
    real = MK.read_people
    seen: list[dict] = []

    def read_people(*args, **kw):
        (job_id,) = [j["id"] for j in runner.list()]
        seen.append(runner.get(job_id))
        if cancel:
            runner.cancel(job_id)
        return real(*args, **kw)

    monkeypatch.setattr(MK, "read_people", read_people)
    try:
        job_id, dest = runner.allocate(
            "match.mp4", ".mp4", {"stride": 1, "person_only": True}
        )
        shutil.copy(match, dest)
        runner.submit(job_id)
        assert runner.wait_idle(300)
        job = runner.get(job_id)
    finally:
        runner.shutdown()
    track = seen[0]["stages"]["track"]
    assert track["phase"] == "fitting kits" and track["clips_detected"] == 3
    assert [c["phase"] for c in seen[0]["clips"]] == ["waiting for kits"] * 3
    if cancel:
        assert job["status"] == "cancelled" and len(seen) == 1
        assert not (runner.job_dir(job_id) / jobs_mod.KIT_MODEL_FILE).exists()
    else:
        assert job["status"] == "done"
        assert not {"phase", "clips_detected"} & set(job["stages"]["track"])
