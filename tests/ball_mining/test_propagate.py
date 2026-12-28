"""Ball propagation (T-75): what may become an automatic label, and that it can never pass for a human one."""

from __future__ import annotations

import gzip
import json

import cv2
import numpy as np
import pytest

from footy_track import splits
from footy_track.ball_mining import propagate as P
from footy_track.ball_mining import propagate_audit as A
from footy_track.labeller import datasets, jobs, jobs_client
from footy_track.scripts import ball_propagate as cli

TRAIN_CLIP, IN_MATCH_EVAL_CLIP = "alpha_seg001", "alpha_seg002"
HELDOUT_CLIP, UNREGISTERED_CLIP = "beta_seg001", "gamma_seg001"
ALL_CLIPS = (TRAIN_CLIP, IN_MATCH_EVAL_CLIP, HELDOUT_CLIP, UNREGISTERED_CLIP)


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


# ---- on disk: the real split registers, sidecars, verdicts, videos and CLI -----------------------------


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A data root whose registers hold one train match (with one in-match eval clip) and one held-out match."""
    (tmp_path / "match_splits.json").write_text(json.dumps({"alpha": {"split": "train"}, "beta": {"split": "heldout"}}))
    clips = {TRAIN_CLIP: {"split": "train"}, IN_MATCH_EVAL_CLIP: {"split": "eval"}, HELDOUT_CLIP: {"split": "train"},
             UNREGISTERED_CLIP: {"split": "train"}}  # fmt: skip
    rule = {"hash": "sha1(canonical_clip_id)", "modulus": 5, "eval_remainder": 0}
    (tmp_path / "clip_splits.json").write_text(json.dumps({"version": 1, "rule": rule, "clips": clips}))
    monkeypatch.setenv("FOOTY_MATCH_SPLITS", str(tmp_path / "match_splits.json"))
    monkeypatch.setenv("FOOTY_CLIP_SPLITS", str(tmp_path / "clip_splits.json"))
    monkeypatch.setenv("FOOTY_FULL_MATCHES_MANIFEST", str(tmp_path / "no-manifest.jsonl"))
    splits.clear_cache()
    yield tmp_path
    splits.clear_cache()


def _norm(box):
    return {"x": box[0] / P.WIDTH, "y": box[1] / P.HEIGHT, "w": box[2] / P.WIDTH, "h": box[3] / P.HEIGHT}


def _sidecar(root, clip, rows):
    """``rows``: ``(frame, box or None for "no ball")``."""
    d = root / "ball_gt_marks"
    d.mkdir(exist_ok=True)
    lines = [{"frame_index": f, "bbox": _norm(b) if b else None,
              "tags": ["in_play_ball" if b else "no_ball", "labeller"]} for f, b in rows]  # fmt: skip
    (d / f"{clip}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def _verdict(marks, clip, frame, box_index, verdict, box, **extra):
    d = marks / "ball_checks"
    d.mkdir(parents=True, exist_ok=True)
    rec = {"clip": clip, "frame_index": frame, "box_index": box_index, "source": "list", "verdict": verdict,
           "bbox": _norm(box), **extra}  # fmt: skip
    with (d / f"{clip}.jsonl").open("a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _video(root, clip, n=40):
    (root / "clips").mkdir(exist_ok=True)
    out = cv2.VideoWriter(str(root / "clips" / f"{clip}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 36))
    for _ in range(n):
        out.write(np.zeros((36, 64, 3), np.uint8))
    out.release()


def _raw(out, clip, anchors=(0,), n=10):
    """A raw result file in which both methods follow the ball forwards from each anchor."""
    out.mkdir(exist_ok=True)
    tracks = []
    for a in anchors:
        frames, cands, sam = _walk(n)
        linked = P.link(_box(100, 500), frames, cands, {}, set(), anchor=0, fps=25.0)
        tracks.append({"anchor": a, "dir": "fwd", "box": _box(100, 500), "linked": [(a + f, c) for f, c in linked],
                       "sam": {a + f: v for f, v in sam.items()}})  # fmt: skip
    with gzip.open(out / f"{clip}.json.gz", "wt") as fh:
        json.dump({"clip": clip, "stem": clip, "fps": 25.0, "match": "alpha", "tracks": tracks}, fh)


def _labels_cmd(root, *extra):
    cli.main(["labels", "--data-root", str(root), "--raw", str(root / "raw"), "--out", str(root / "out"), *extra])
    return json.loads((root / "out" / "summary.json").read_text())


def test_only_registered_train_clips_are_trainable(root):
    assert [c for c in ALL_CLIPS if P.is_trainable(c)] == [TRAIN_CLIP]


def test_heldout_in_match_eval_and_unregistered_clips_give_no_anchors_and_no_labels(root):
    for clip in ALL_CLIPS:
        _sidecar(root, clip, [(0, _box(100, 500))])
        _video(root, clip)
        _raw(root / "raw", clip)
    assert list(P.human_labels(root)) == [TRAIN_CLIP]
    assert [c["clip"] for c in cli.build_plan(root)] == [TRAIN_CLIP]
    _labels_cmd(root)
    assert [p.name for p in (root / "out").glob("*.jsonl")] == [f"{TRAIN_CLIP}.jsonl"]


def test_labels_end_to_end_are_tagged_auto_and_cannot_feed_on_themselves(root):
    _sidecar(root, TRAIN_CLIP, [(0, _box(100, 500))])
    _video(root, TRAIN_CLIP)
    _raw(root / "raw", TRAIN_CLIP)
    summary = _labels_cmd(root)
    rows = cli.read_labels(root / "out")
    assert len(rows) == 10
    assert all(set(r["tags"]) == {"in_play_ball", P.PROVENANCE} for r in rows)
    assert not any(set(r["tags"]) & P.HUMAN_TAGS for r in rows)
    assert (summary["auto_frames"], summary["distinct_frames"], summary["human_labels_train"]) == (10, 2, 1)
    assert set(P.human_labels(root)[TRAIN_CLIP].balls) == {0}


def test_a_human_ball_later_marked_not_ball_is_not_an_anchor_and_stays_forbidden(root):
    _sidecar(root, TRAIN_CLIP, [(0, _box(100, 500)), (30, _box(100, 500))])
    _video(root, TRAIN_CLIP, n=60)
    _raw(root / "raw", TRAIN_CLIP, anchors=(30,))
    # frame 0 is rejected; so is where the frame-30 track puts the ball at 35
    _verdict(root / "ball_gt_marks", TRAIN_CLIP, 0, 7, "not_ball", _box(100, 500))
    _verdict(root / "ball_gt_marks", TRAIN_CLIP, 35, 8, "not_ball", _box(150, 500))
    lab = P.human_labels(root)[TRAIN_CLIP]
    assert set(lab.balls) == {30}
    assert set(lab.forbidden) == {0, 35}
    assert [a["frame"] for c in cli.build_plan(root) for a in c["anchors"]] == [30]
    _raw(root / "raw", TRAIN_CLIP, anchors=(0, 30))  # tracked before frame 0 was rejected
    _labels_cmd(root)
    rows = cli.read_labels(root / "out")
    assert [(r["anchor_frame"], r["frame_index"]) for r in rows] == [(30, f) for f in (31, 32, 33, 34)]


@pytest.mark.parametrize("later", [None, _box(900, 100)], ids=["no_ball", "ball_elsewhere"])
def test_a_human_frame_added_after_tracking_ends_the_direction(root, later):
    _sidecar(root, TRAIN_CLIP, [(0, _box(100, 500))])
    _video(root, TRAIN_CLIP)
    _raw(root / "raw", TRAIN_CLIP)
    _sidecar(root, TRAIN_CLIP, [(0, _box(100, 500)), (5, later)])
    _labels_cmd(root, "--allow-partial")  # a ball added at 5 is itself not tracked yet
    assert [r["frame_index"] for r in cli.read_labels(root / "out")] == [1, 2, 3, 4]


def test_tracks_from_a_box_the_person_has_since_moved_are_ignored(root):
    _sidecar(root, TRAIN_CLIP, [(0, _box(100, 500))])
    _video(root, TRAIN_CLIP)
    _raw(root / "raw", TRAIN_CLIP)
    _sidecar(root, TRAIN_CLIP, [(0, _box(900, 100))])
    summary = _labels_cmd(root, "--allow-partial")
    assert (cli.read_labels(root / "out"), summary["missing_anchors"]) == ([], 1)


def test_missing_raw_results_are_reported_and_nothing_is_written_until_allowed(root, capsys):
    other = "alpha_seg003"
    reg = json.loads((root / "clip_splits.json").read_text())
    reg["clips"][other] = {"split": "train"}
    (root / "clip_splits.json").write_text(json.dumps(reg))
    splits.clear_cache()
    _sidecar(root, TRAIN_CLIP, [(0, _box(100, 500)), (30, _box(100, 500))])
    _sidecar(root, other, [(0, _box(100, 500))])
    for clip in (TRAIN_CLIP, other):
        _video(root, clip, n=60)
    _raw(root / "raw", TRAIN_CLIP)  # anchor 30 and the whole other clip are absent
    with pytest.raises(SystemExit, match="nothing written"):
        _labels_cmd(root)
    assert not (root / "out").exists()
    said = capsys.readouterr().out
    assert "2 anchors in 2 clips" in said and f"{other}: 1 anchors (no raw file)" in said
    left = cli.untracked(cli.build_plan(root), cli.read_raw([root / "raw"]))
    assert [(c["clip"], [a["frame"] for a in c["anchors"]]) for c in left] == [(TRAIN_CLIP, [30]), (other, [0])]
    summary = _labels_cmd(root, "--allow-partial")
    assert (summary["missing_anchors"], summary["missing_clips"]) == (2, [TRAIN_CLIP, other])


# ---- audit ----------------------------------------------------------------------------------------


def _rows(n, distinct_every=4):
    return [{"clip": TRAIN_CLIP, "frame_index": f, "bbox": _norm(_box(100 + f, 500)), "distinct": f % distinct_every == 0}
            for f in range(1, n + 1)]  # fmt: skip


def _audit_labels():
    return {TRAIN_CLIP: P.ClipLabels(TRAIN_CLIP, TRAIN_CLIP, balls={1000 + i: _box(100, 500) for i in range(30)},
                                     forbidden={2000 + i: [_box(700, 700)] for i in range(30)})}  # fmt: skip


def test_audit_samples_only_distinct_rows_at_random_among_controls(root):
    rows, labels = _rows(2000), _audit_labels()
    cards = A.build_cards(rows, labels, n=100, controls=10, seed=1)
    kinds = [c["audit_kind"] for c in cards]
    assert [kinds.count(k) for k in (A.SAMPLE, A.CONTROL_BALL, A.CONTROL_NOT_BALL)] == [80, 10, 10]
    frames = [c["frame_index"] for c in cards if c["audit_kind"] == A.SAMPLE]
    assert all(f % 4 == 0 for f in frames) and len(set(frames)) == 80
    assert min(frames) < 500 and max(frames) > 1500  # from all over, not the first ones
    assert sum(a != b for a, b in zip(kinds, kinds[1:], strict=False)) > 10  # controls are scattered, not in blocks
    assert cards == A.build_cards(rows, labels, n=100, controls=10, seed=1)
    assert cards != A.build_cards(rows, labels, n=100, controls=10, seed=2)


def test_submitted_audit_job_shows_nothing_that_tells_the_cards_apart(root, monkeypatch):
    _sidecar(root, TRAIN_CLIP, [(0, _box(100, 500)), (30, _box(100, 500))])
    _verdict(root / "ball_gt_marks", TRAIN_CLIP, 35, 8, "not_ball", _box(150, 500))
    _video(root, TRAIN_CLIP, n=60)
    _raw(root / "raw", TRAIN_CLIP, anchors=(0, 30))
    _labels_cmd(root)
    calib = {"label": "calib", "clips_dir": str(root / "clips"), "marks_dir": str(root / "ball_gt_marks")}
    (root / "datasets.json").write_text(json.dumps({"default": "calib", "datasets": {"calib": calib}}))
    monkeypatch.setenv("FOOTY_LABELLER_DATASETS", str(root / "datasets.json"))
    sent = {}

    def server(method, path, *, body=None, **_):
        sent.update(body)
        return {"id": jobs.submit(body, "calib")[0]["id"]}

    monkeypatch.setattr(jobs_client, "_request", server)
    cli.main(["audit", "--data-root", str(root), "--labels", str(root / "out"), "--n", "4", "--controls", "1"])
    job = jobs.read_job(jobs._sha_id("t75/spot-check-2"))  # noqa: SLF001
    assert sorted(c["audit_kind"] for c in job["items"]) == [A.CONTROL_BALL, A.CONTROL_NOT_BALL, A.SAMPLE, A.SAMPLE]
    pages = [jobs.page_card(c) for c in job["items"]]
    assert {frozenset(p) for p in pages} == {frozenset({"clip", "frame_index", "box_index", "source", "bbox"})}
    seen = json.dumps([sent["title"], sent["why"], sent["dataset"], sent["requester"], pages,
                       datasets.get(sent["dataset"]).label]).lower()  # fmt: skip
    assert not [w for w in ("auto", "propag", "control", "audit", "sam2", "detector") if w in seen]
    assert json.loads((root / "datasets.json").read_text())["datasets"][sent["dataset"]]["ingest"] is False


def test_score_follows_the_counting_rules():
    box = _norm(_box(100, 500))
    near, far = _norm(_box(110, 500)), _norm(_box(400, 500))
    said = ["ball", "box_off", "corrected", "corrected", "not_ball", "unsure", None]
    corrected = {2: near, 3: far}
    items = [{"clip": "c", "frame_index": i, "box_index": i, "bbox": box, "audit_kind": A.SAMPLE} for i in range(7)]
    items += [{"clip": "c", "frame_index": 7, "box_index": 7, "bbox": box, "audit_kind": A.CONTROL_NOT_BALL}]
    records = [{"clip": "c", "frame_index": i, "box_index": i, "verdict": v, "corrected_bbox": corrected.get(i)}
               for i, v in enumerate(said) if v]  # fmt: skip
    records.append({"clip": "c", "frame_index": 7, "box_index": 7, "verdict": "not_ball"})
    out = A.score(items, records)
    assert out[A.SAMPLE] == {"cards": 7, "on_ball": 3, "not_on_ball": 2, "unsure": 1, "unanswered": 1}
    assert out[A.CONTROL_NOT_BALL]["not_on_ball"] == 1
    assert (out["precision"], out["passed"]) == (0.6, False)


@pytest.mark.parametrize(("wrong", "unanswered", "passed"), [(1, 0, True), (2, 0, False), (0, 1, False)])
def test_audit_passes_only_fully_answered_at_the_bar(wrong, unanswered, passed):
    items = [{"clip": "c", "frame_index": i, "box_index": i, "bbox": {}, "audit_kind": A.SAMPLE} for i in range(20)]
    records = [{"clip": "c", "frame_index": i, "box_index": i, "verdict": "not_ball" if i < wrong else "ball"}
               for i in range(20 - unanswered)]  # fmt: skip
    assert A.score(items, records)["passed"] is passed


def test_audit_cannot_pass_on_mostly_unsure():
    items = [{"clip": "c", "frame_index": i, "box_index": i, "bbox": {}, "audit_kind": A.SAMPLE} for i in range(20)]
    records = [{"clip": "c", "frame_index": i, "box_index": i, "verdict": "unsure" if i < 3 else "ball"}
               for i in range(20)]  # fmt: skip
    assert A.score(items, records)["passed"] is False


if __name__ == "__main__":
    pytest.main([__file__])
