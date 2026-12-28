"""The "not ball" follow-up, end to end: verdict -> ball_place job -> the labeller's own save -> store -> export."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from footy_track import splits
from footy_track.ball_mining import similar as sim
from footy_track.feature_store.ingest_all import ingest_all
from footy_track.feature_store.store import FeatureStore
from footy_track.labeller import datasets
from footy_track.labeller import server as labeller_server
from footy_track.scripts import ball_not_ball_followup as followup
from footy_track.scripts.export_training_dataset import export
from tests.ball_mining.test_similar import HELDOUT, TRAIN, registers  # noqa: F401

BOX = {"x": 0.1, "y": 0.1, "w": 0.01, "h": 0.02}


class Jobs:
    """The parts of ``jobs_client`` the follow-up uses, in memory."""

    def __init__(self):
        self.jobs: dict[str, dict] = {}

    def list_jobs(self, *, url=None, **filters):
        return [j for j in self.jobs.values() if all(j[k] == v for k, v in filters.items())]

    def get(self, ref, *, url=None):
        return self.jobs[ref]

    def submit(self, title, *, kind, dataset, items, **_):
        job = {"id": f"j{len(self.jobs)}", "title": title, "kind": kind, "dataset": dataset, "items": items, "status": "open"}
        self.jobs[job["id"]] = job
        return job

    def append(self, ref, items, **_):
        self.jobs[ref]["items"] = [*self.jobs[ref]["items"], *items]


def verdicts(marks, clip, *rows):
    path = marks / "ball_checks" / f"{clip}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for frame, box, verdict in rows:
            f.write(json.dumps({"clip": clip, "frame_index": frame, "box_index": box, "source": "list",
                                "verdict": verdict, "bbox": BOX, "corrected_bbox": None, "ts": frame}) + "\n")  # fmt: skip


@pytest.fixture
def dataset(registers, tmp_path, monkeypatch):  # noqa: F811
    root = tmp_path / "data"
    clips, marks = root / "clips", root / "ball_gt_marks_t"
    clips.mkdir(parents=True)
    for clip in (TRAIN, HELDOUT):
        video = cv2.VideoWriter(str(clips / f"{clip}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
        for _ in range(12):
            video.write(np.zeros((180, 320, 3), np.uint8))
        video.release()
    (root / "labeller_datasets.json").write_text(
        json.dumps({"datasets": {"t": {"label": "t", "clips_dir": str(clips), "marks_dir": str(marks)}}})
    )
    monkeypatch.setenv("FOOTY_DATA", str(root))
    monkeypatch.setenv("FOOTY_LABELLER_DATASETS", str(root / "labeller_datasets.json"))
    return root, clips, marks


def test_marked_ball_and_no_ball_both_reach_the_training_export(registers, dataset, tmp_path):  # noqa: F811
    root, clips, marks = dataset
    clip = TRAIN
    verdicts(marks, clip, (2, 1, "not_ball"), (4, 2, "not_ball"), (6, 3, "not_ball"), (6, 4, "ball"))
    verdicts(marks, HELDOUT, (2, 9, "not_ball"))
    jobs = Jobs()

    first = followup.follow_up("t", marks, client=jobs)
    # frame 6 already has its ball from another card; the held-out clip is never asked about
    assert jobs.jobs[first["job"]]["items"] == [{"clip": clip, "frame": 2}, {"clip": clip, "frame": 4}]
    assert followup.follow_up("t", marks, client=jobs)["new_frames"] == 0
    verdicts(marks, clip, (8, 5, "not_ball"))
    assert followup.follow_up("t", marks, client=jobs) == {"new_frames": 1, "job": first["job"]}
    assert len(jobs.jobs) == 1 and len(jobs.jobs[first["job"]]["items"]) == 3

    web = TestClient(labeller_server.app)
    q = {"dataset": "t"}
    assert web.post("/session/load", params=q, json={"video_path": str(clips / f"{clip}.mp4")}).status_code == 200
    ball = {"label": "in_play_ball", "x": 0.5, "y": 0.5, "w": 0.02, "h": 0.03}
    assert web.post("/edit", params=q, json={"idx": 2, "objects": [ball]}).status_code == 200
    assert web.post("/no-ball", params=q, json={"idx": 4}).status_code == 200
    with datasets.using("t"):
        labeller_server._session().flush_pending()

    store = FeatureStore.open(tmp_path / "throwaway.duckdb")
    ingest_all(store, data_root=root)
    (tmp_path / "eval").mkdir()
    export(store, out_dir=tmp_path / "out", video_dir=clips, eval_dir=tmp_path / "eval", extra_exclude=set(), tag="t",
           data_root=root)  # fmt: skip
    labels = {p.stem.rsplit("_", 1)[-1].lstrip("0f"): p.read_text().split() for p in (tmp_path / "out").rglob("*.txt")
              if p.parent.parent.name == "labels" or p.parent.name == "labels"}  # fmt: skip
    assert labels["2"] and labels["2"][0] == "0"  # the marked ball: one box of class 0
    assert labels["4"] == []  # "no ball": the frame is exported as background
    assert set(labels) == {"2", "4", "6"}  # the unanswered "not ball" (8) is not exported
    assert splits.split_of_name(clip) == splits.TRAIN


def test_training_queries_are_train_only(registers):  # noqa: F811
    row = {"clip": TRAIN, "frame_index": 2, "verdict": "not_ball", "bbox": BOX, "corrected_bbox": None}
    assert [q["qtype"] for q in sim.train_queries([row])] == ["false_fire"]
    with pytest.raises(ValueError, match="not a train clip"):
        sim.train_queries([{**row, "clip": HELDOUT}])
