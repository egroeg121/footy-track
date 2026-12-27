"""Similar-scene mining (todo T-70): held-out and in-match eval clips never come back, and vectors are stored once."""

import json
import random

import duckdb
import numpy as np
import pytest

from footy_track import match_splits, splits
from footy_track.ball_mining import similar as sim
from footy_track.feature_store.embeddings import EmbeddingStore

TRAIN = "chelsea-vs-hull-city-2026-27_seg000"
IN_MATCH_EVAL = "chelsea-vs-hull-city-2026-27_seg001"
HELDOUT = "brentford-vs-chelsea-2026-27_seg000"


@pytest.fixture
def registers(tmp_path, monkeypatch):
    """A real split authority: Brentford held out, one clip of a train match kept for evaluation."""
    match = tmp_path / "match_splits.json"
    match.write_text(json.dumps({"brentford-vs-chelsea-2026-27": {"split": "heldout"}}))
    clips = tmp_path / "clip_splits.json"
    clips.write_text(json.dumps({
        "rule": {"modulus": 5, "eval_remainder": 0},
        "clips": {TRAIN: {"split": "train"}, IN_MATCH_EVAL: {"split": "eval"}},
    }))  # fmt: skip
    monkeypatch.setenv("FOOTY_MATCH_SPLITS", str(match))
    monkeypatch.setenv("FOOTY_CLIP_SPLITS", str(clips))
    match_splits._cache["data"] = None
    splits.clear_cache()
    yield
    match_splits._cache["data"] = None
    splits.clear_cache()


def _row(clip, frame, vector, kind="ball"):
    return {"clip": clip, "frame_index": frame, "kind": kind, "box": (0.5, 0.5, 0.01, 0.02), "model": "m",
            "version": "v", "vector": vector}  # fmt: skip


def test_retrieval_never_returns_eval_clips(registers):
    # the eval clips are the nearest by far: only the split rule keeps them out
    candidates = [{"clip": c, "frame_index": 1000 * n, "fps": 25} for n, c in enumerate([HELDOUT, IN_MATCH_EVAL, TRAIN])]
    vectors = np.array([[1, 0], [1, 0], [0, 1]], np.float32)
    found = sim.retrieve(np.array([[1, 0]], np.float32), candidates, vectors, 3, sim.Dedupe())
    assert [candidates[i]["clip"] for i, _, _ in found] == [TRAIN]


def test_store_keeps_each_vector_once_and_filters_by_the_authority(registers, tmp_path):
    store = EmbeddingStore(tmp_path / "embeddings")
    rows = [_row(c, 1, [3.0, 4.0]) for c in (TRAIN, IN_MATCH_EVAL, HELDOUT)]
    assert store.add(rows) == 3
    assert store.add(rows) == 0
    assert store.missing([*rows, _row(TRAIN, 2, None), _row(TRAIN, 2, None)]) == [_row(TRAIN, 2, None)]
    stored, matrix = store.load("m", "v", splits_wanted=[splits.TRAIN])
    assert [r["clip"] for r in stored] == [TRAIN]
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1)
    assert {r["split"] for r in store.load("m", "v")[0]} == {"train", "eval_in_match", "eval_heldout_match"}


def test_register_adds_a_view_and_backs_the_database_up(registers, tmp_path):
    db = tmp_path / "store.duckdb"
    duckdb.connect(str(db)).close()
    store = EmbeddingStore(tmp_path / "embeddings")
    store.add([_row(TRAIN, 1, [1.0, 0.0])])
    assert store.register(db).is_file()
    assert store.register(db) is None  # only the first time changes the schema
    assert duckdb.connect(str(db), read_only=True).execute("SELECT count(*) FROM embedding").fetchone() == (1,)


def test_dedupe_drops_near_frames_same_spots_and_labelled_ones():
    accept = sim.Dedupe(per_clip=2, gap_s=1, taken=[{"clip": "a", "frame_index": 500}])
    box = (0.5, 0.5, 0.01, 0.02)
    assert not accept({"clip": "a", "frame_index": 510, "fps": 25, "ball": box})  # already labelled
    assert accept({"clip": "a", "frame_index": 0, "fps": 25, "ball": box})
    assert not accept({"clip": "a", "frame_index": 10, "fps": 25, "ball": (0.1, 0.1, 0.01, 0.02)})  # too close in time
    assert not accept({"clip": "a", "frame_index": 100, "fps": 25, "ball": box})  # the same static thing
    assert accept({"clip": "a", "frame_index": 100, "fps": 25, "ball": (0.1, 0.1, 0.01, 0.02)})
    assert not accept({"clip": "a", "frame_index": 900, "fps": 25, "ball": (0.9, 0.1, 0.01, 0.02)})  # clip cap


def _label(clip, verdict, box, corrected=None):
    xywh = dict(zip("xywh", box, strict=True))
    return {"clip": clip, "frame_index": 5, "verdict": verdict, "bbox": xywh,
            "corrected_bbox": dict(zip("xywh", corrected, strict=True)) if corrected else None}  # fmt: skip


def test_queries_come_from_the_three_query_matches_only():
    box, other = (0.5, 0.5, 0.01, 0.02), (0.2, 0.2, 0.01, 0.02)
    results = {"labels": [
        _label(HELDOUT, "not_ball", box),
        _label(HELDOUT, "corrected", box, other),
        _label("marseille-vs-psg-2026-27_seg000", "not_ball", box),
        _label("manchester-united-vs-manchester-city-2026-27_seg000", "not_ball", box),
    ]}  # fmt: skip
    queries = sim.job_queries(results)
    assert {q["clip"] for q in queries} == {HELDOUT}
    assert [q["qtype"] for q in queries] == ["false_fire", "false_fire", "miss"]
    assert sim.mark_queries("marseille-vs-psg-2026-27_seg000", [{"frame_index": 0, "tags": ["no_ball"]}], {}, {0: box}) == []


def test_mark_queries_miss_and_false_fire():
    truth, elsewhere = (0.5, 0.5, 0.01, 0.02), (0.2, 0.2, 0.01, 0.02)
    mark = {"frame_index": 3, "tags": ["in_play_ball", "labeller"], "bbox": dict(zip("xywh", truth, strict=True))}
    found = sim.mark_queries(HELDOUT, [mark], {3: [elsewhere]}, {3: elsewhere})
    assert [(q["qtype"], tuple(q["ball"])) for q in found] == [("miss", truth), ("false_fire", elsewhere)]
    assert sim.mark_queries(HELDOUT, [mark], {3: [truth]}, {3: truth}) == []
    machine = {**mark, "tags": ["in_play_ball", "vittrack"]}
    assert sim.mark_queries(HELDOUT, [machine], {}, {}) == []


def test_clip_candidates_name_what_the_run_had(tmp_path):
    def box(x):
        return {"x": x, "y": 0.5, "w": 0.01, "h": 0.02}

    (tmp_path / "summary.json").write_text(json.dumps({"video_fps": 2.0, "frames_processed": 4}))
    track = [{"frame_index": 0, "source": "detected", "bbox": box(0.5)},
             {"frame_index": 1, "source": "interpolated", "bbox": box(0.5)},
             {"frame_index": 2, "source": "none", "bbox": None}]  # fmt: skip
    dets = [{"frame_index": 0, "tags": ["in_play_ball"], "confidence": 0.4, "bbox": box(0.1)}]
    for name, rows in (("ball_track", track), ("detections", dets), ("tracklets", [])):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = sim.clip_candidates(tmp_path, TRAIN, "m", "v.mp4", every_s=0.5)
    assert [(c["frame_index"], c["source"]) for c in out] == [(0, "track"), (0, "reject"), (1, "interp"), (2, "gap"), (3, "gap")]


def test_retrieval_ranks_away_from_real_balls(registers):
    candidates = [{"clip": TRAIN, "frame_index": 1000 * n, "fps": 25} for n in range(2)]
    vectors = np.array([[0.9, 0.436], [0.8, -0.6]], np.float32)  # the first is closer to the query, but looks like a ball
    query = np.array([[1, 0]], np.float32)
    assert sim.retrieve(query, candidates, vectors, 1, sim.Dedupe())[0][0] == 0
    assert sim.retrieve(query, candidates, vectors, 1, sim.Dedupe(), np.array([[0, 1]], np.float32))[0][0] == 1


def test_controls_are_train_only_and_match_the_source_mix(registers):
    candidates = [{"clip": c, "frame_index": 1000 * n, "fps": 25, "source": s}
                  for c in (TRAIN, HELDOUT, IN_MATCH_EVAL) for n, s in enumerate(["track", "reject"] * 4)]  # fmt: skip
    out = sim.controls(candidates, ["track"] * 3 + ["reject"], 4, sim.Dedupe(per_clip=10), random.Random(0))
    assert {c["clip"] for c in out} == {TRAIN}
    assert sorted(c["source"] for c in out) == ["reject", "track", "track", "track"]
    assert sim.quotas({"a": 100, "b": 1}, 11) == {"a": 10, "b": 1}
