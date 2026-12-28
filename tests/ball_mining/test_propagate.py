"""Ball propagation (T-75): what may become an automatic label, and that it can never pass for a human one."""

from __future__ import annotations

import gzip
import json

import pytest

from footy_track.ball_mining import propagate as P
from footy_track.scripts import ball_propagate as cli


def _box(cx, cy, s=20.0):
    return [cx - s / 2, cy - s / 2, s, s]


def _walk(n=10, speed=10.0):
    """A ball moving right from x=100: frames 1..n, detector and SAM2 both on it."""
    frames = list(range(1, n + 1))
    cands = {f: [[*_box(100 + speed * f, 500), 0.9]] for f in frames}
    sam = {f: [100 + speed * f, 500, 300] for f in frames}
    return frames, cands, sam


def _labels(**kw):
    return P.ClipLabels("m_seg001", "m_seg001", balls={0: _box(100, 500)}, **kw)


def _accept(frames, cands, sam, labels=None):
    linked = P.link(_box(100, 500), frames, cands, {}, set(), anchor=0, fps=25.0)
    return [h["frame"] for h in P.accept(_box(100, 500), linked, sam, labels or _labels(), anchor=0, fps=25.0)]


def test_accepts_where_both_methods_agree():
    assert _accept(*_walk()) == list(range(1, 11))


def test_stops_at_the_first_disagreement_and_does_not_resume():
    frames, cands, sam = _walk()
    sam[5] = [900, 100, 300]
    assert _accept(frames, cands, sam) == [1, 2, 3, 4]


def test_one_silent_method_leaves_a_gap_but_a_long_silence_ends_the_direction():
    frames, cands, sam = _walk(20)
    sam[3] = None
    assert _accept(frames, cands, sam) == [f for f in frames if f != 3]
    for f in range(8, 15):
        sam[f] = None
    assert _accept(frames, cands, sam) == [1, 2, 4, 5, 6, 7]


def test_a_detector_that_jumps_to_another_object_is_not_followed():
    frames, cands, sam = _walk()
    for f in range(4, 11):
        cands[f] = [[*_box(100, 900), 0.99]]
    assert _accept(frames, cands, sam) == [1, 2, 3]


def test_two_equally_plausible_candidates_are_not_chosen_between():
    frames, cands, sam = _walk(3)
    cands[2] = [[*_box(118, 500), 0.9], [*_box(122, 500), 0.9]]
    assert 2 not in _accept(frames, cands, sam)


def test_rejected_position_stops_the_track():
    frames, cands, sam = _walk()
    labels = _labels(forbidden={6: [_box(160, 500)]})
    assert _accept(frames, cands, sam, labels) == [1, 2, 3, 4, 5]


def test_walk_stops_before_a_human_label_or_no_ball_frame():
    labels = P.ClipLabels("m", "m", balls={0: _box(1, 1), 8: _box(2, 2)}, no_ball={30})
    assert P.direction_frames(labels, 8, 1, 100, 1, 1000)[-1] == 29
    assert P.direction_frames(labels, 8, -1, 100, 1, 1000) == list(range(7, 0, -1))
    assert P.direction_frames(labels, 0, 1, 100, 2, 1000) == [2, 4, 6]


def test_merge_drops_frames_where_two_anchors_disagree_and_human_frames():
    hit = lambda f, x, a: {"frame": f, "box": _box(x, 500), "anchor": a, "det_conf": 0.9, "agree_px": 1.0}  # noqa: E731
    out = P.merge([hit(0, 100, 5), hit(2, 100, 0), hit(2, 300, 5), hit(3, 100, 0), hit(3, 102, 5)], _labels())
    assert [(h["frame"], h["anchor"]) for h in out] == [(3, 5)]


def test_distinct_frames_do_not_count_near_duplicates():
    moving = {f: _box(100 + 10 * f, 500) for f in range(1, 21)}
    assert P.distinct_frames(moving, {0: _box(100, 500)}, 25.0) == {5, 10, 15, 20}
    resting = {f: _box(100, 500) for f in range(1, 61)}
    assert P.distinct_frames(resting, {0: _box(100, 500)}, 25.0) == {25, 50}


def test_labels_end_to_end_are_tagged_auto_and_only_from_trainable_clips(tmp_path, monkeypatch):
    """Sidecar + raw tracks in, label files out: never the human tags, never an evaluation clip's frames."""
    marks = tmp_path / "ball_gt_marks"
    marks.mkdir()
    for clip in ("m_seg001", "m_seg002"):
        row = {"frame_index": 0, "bbox": {"x": 90 / 1920, "y": 490 / 1080, "w": 20 / 1920, "h": 20 / 1080},
               "tags": ["in_play_ball", "labeller"]}  # fmt: skip
        (marks / f"{clip}.jsonl").write_text(json.dumps(row) + "\n")
    human = P.human_labels
    monkeypatch.setattr(P, "human_labels", lambda root: human(root, trainable=lambda c: c != "m_seg002"))
    frames, cands, sam = _walk()
    linked = P.link(_box(100, 500), frames, cands, {}, set(), anchor=0, fps=25.0)
    raw = tmp_path / "raw"
    raw.mkdir()
    for clip in ("m_seg001", "m_seg002"):
        track = {"anchor": 0, "dir": "fwd", "box": _box(100, 500), "linked": linked, "sam": sam}
        with gzip.open(raw / f"{clip}.json.gz", "wt") as fh:
            json.dump({"clip": clip, "stem": clip, "fps": 25.0, "match": "m", "tracks": [track]}, fh)
    cli.main(["labels", "--data-root", str(tmp_path), "--raw", str(raw), "--out", str(tmp_path / "out")])
    assert sorted(p.name for p in (tmp_path / "out").glob("*.jsonl")) == ["m_seg001.jsonl"]
    rows = cli.read_labels(tmp_path / "out")
    assert len(rows) == 10
    assert all(set(r["tags"]) == {"in_play_ball", P.PROVENANCE} for r in rows)
    assert not any(set(r["tags"]) & P.HUMAN_TAGS for r in rows)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert (summary["auto_frames"], summary["distinct_frames"], summary["human_labels_train"]) == (10, 2, 1)
    # the labels are not read back as human labels, so a rerun cannot feed on itself
    assert set(human(tmp_path, trainable=lambda c: True)["m_seg001"].balls) == {0}


def test_stored_labels_are_invisible_to_the_default_training_export(tmp_path, monkeypatch):
    from footy_track.feature_store.store import FeatureStore  # noqa: PLC0415
    from footy_track.scripts import export_training_dataset as export  # noqa: PLC0415

    out = tmp_path / "labels"
    out.mkdir()
    row = {"frame_index": 3, "clip": "m_seg001", "bbox": {"x": 0.1, "y": 0.1, "w": 0.01, "h": 0.01}}
    (out / "m_seg001.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(P, "human_labels", lambda root: {"m_seg001": P.ClipLabels("m_seg001", "m_seg001")})
    monkeypatch.setattr(cli, "find_video", lambda res, lab: tmp_path / "none.mp4")
    db = tmp_path / "fs.duckdb"
    for _ in range(2):  # rerunnable
        cli.main(["store", "--data-root", str(tmp_path), "--labels", str(out), "--db", str(db)])
    with FeatureStore.open(db) as store:
        assert store.query("SELECT source, reviewed FROM detection").values.tolist() == [[P.PROVENANCE, False]]
        assert store.query("SELECT count(*) AS n FROM frame_label_state")["n"][0] == 0
        assert len(export._query_detections(store, ["in_play_ball"])) == 0


if __name__ == "__main__":
    pytest.main([__file__])


def test_verify_matches_a_card_corner_box_to_the_pool_centre_box(tmp_path):
    """The pool stores box centres, mining cards top-left corners."""
    import pandas as pd  # noqa: PLC0415

    from footy_track.scripts import ball_auto_verify as verify  # noqa: PLC0415

    node = {"clip": "c", "frame": 5, "x": 0.51, "y": 0.52, "w": 0.02, "h": 0.04, "track_id": 1, "plausible": True}
    cache = {"m": pd.DataFrame([node])}
    card = {"match": "m", "clip": "c", "frame_index": 5, "bbox": {"x": 0.50, "y": 0.50, "w": 0.02, "h": 0.04}}
    assert verify.on_track(tmp_path, card, cache)
    assert not verify.on_track(tmp_path, {**card, "frame_index": 6}, cache)
