"""``datasets.track_eval``: track metrics on dense GT windows, with answers known by hand."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from footy_track import splits
from footy_track.datasets import panel_eval as pe
from footy_track.datasets import pipeline_run as pr
from footy_track.datasets import track_eval as te
from footy_track.datasets.items import Item, canonical_json
from footy_track.datasets.pipeline_eval import PipelineRun
from tests.datasets.test_panel_eval import items_of, write_version

HELD = splits.EVAL_HELDOUT
SHA = "e" * 64
A = (0.1, 0.1, 0.05, 0.2)
B = (0.5, 0.1, 0.05, 0.2)
C = (0.8, 0.5, 0.05, 0.2)
needs_trackeval = pytest.mark.skipif(not te.available(), reason="optional trackeval not installed")


def box(track_id, xywh, label="player", tier=1):
    out = {"label": label, "tier": tier, "rejected": False, "source": "hand_label",
           **dict(zip("xywh", xywh, strict=True))}  # fmt: skip
    return out if track_id is None else {**out, "track_id": track_id}


def window(wid, *, match="m", boxes=None, n=10, pi=0.5, n_windows=1, drop=0, **track):
    """Items of one window: ``boxes(i)`` per frame (default one person, id 1, at ``A``)."""
    clip = f"{match}_{wid}"
    out = []
    for i in range(n - drop):
        payload = {
            "boxes": [box(1, A)] if boxes is None else boxes(i),
            "marker": None,
            "checks": [],
            "track": {"set": te.TRACK_SET, "match": match, "window_id": f"{match}:{wid}", "pi_window": pi,
                      "n_windows": n_windows, "n_frames": n, "width": 1000, "height": 500, "complete": True, **track},
        }  # fmt: skip
        out.append(Item(f"{clip}:{i}", HELD, match, clip, clip, i, "other_boxes", 1, canonical_json(payload)))
    return out


def stored_run(tmp_path, items, tracks_of) -> PipelineRun:
    """Pipeline outputs for the items' clips: ``tracks_of(clip, frame) -> [(track_id, label, box)]``."""
    run = PipelineRun.of(tmp_path / "runs", SHA)
    for clip in {i.clip for i in items}:
        d = run.root / clip
        d.mkdir(parents=True, exist_ok=True)
        frames = sorted(i.frame_index for i in items if i.clip == clip)
        (d / "tracklets.jsonl").write_text("".join(
            json.dumps({"frame_index": f, "track_id": t, "tags": [label, "lap"], "confidence": 0.9,
                        "bbox": dict(zip("xywh", xywh, strict=True))}) + "\n"
            for f in frames
            for t, label, xywh in tracks_of(clip, f)
        ))  # fmt: skip
        (d / "ball_track.jsonl").write_text("".join(
            json.dumps({"frame_index": f, "source": "none", "bbox": None, "confidence": None}) + "\n" for f in frames
        ))  # fmt: skip
        (d / pr.RUN_FILE).write_text(json.dumps({"config_hash": run.config_hash, "frame_size": [1000, 500]}))
    return run


def perfect(_clip, _f):
    return [(7, "player", A)]


def switch(_clip, f):  # the id changes half way
    return [(1 if f < 5 else 2, "player", A)]


def half(_clip, f):  # the second half is missed
    return [(1, "player", A)] if f < 5 else []


def scores(tmp_path, items, tracks_of, version=1, **kw):
    dv = write_version(tmp_path, version, items)
    return te.TrackAdapter(draws=kw.get("draws", 50)).evaluate(stored_run(tmp_path, items, tracks_of), dv, HELD).metrics


@needs_trackeval
@pytest.mark.parametrize(
    ("tracks_of", "deta", "assa", "idf1"),
    [(perfect, 1.0, 1.0, 1.0), (switch, 1.0, 0.5, 0.5), (half, 0.5, 0.5, 2 / 3), (lambda c, f: [], 0.0, 0.0, 0.0)],
)
def test_known_answers(tmp_path, tracks_of, deta, assa, idf1):
    m = scores(tmp_path, window("w1"), tracks_of)
    assert (m["track_deta"], m["track_assa"]) == pytest.approx((deta, assa), abs=1e-4)
    assert m["track_hota"] == pytest.approx(math.sqrt(deta * assa), abs=1e-4)
    assert m["track_idf1"] == pytest.approx(idf1, abs=1e-4)
    assert (m["track_n_windows"], m["track_n_frames"], m["track_n_gt_tracks"]) == (1, 10, 1)


@needs_trackeval
def test_windows_are_combined_from_weighted_counts_not_averaged_scores(tmp_path):
    from trackeval.metrics import HOTA, Identity  # noqa: PLC0415 - optional dependency

    # weights 1/pi = 1 and 3: the same as TrackEval combining the second window three times
    items = window("w1", pi=1.0, n_windows=2) + window("w2", pi=1 / 3, n_windows=2)

    def tracks_of(clip, f):
        return switch(clip, f) if clip.endswith("w2") else perfect(clip, f)

    m = scores(tmp_path, items, tracks_of)
    data = te.track_data(write_version(tmp_path, 2, items))
    run = stored_run(tmp_path, items, tracks_of)
    seqs = [te.sequence_data([f.gt for f in w.frames], te.predictions(w, run)) for w in data.matches["m"]]
    hota, ident = HOTA(), Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False})
    replicated = {str(i): seqs[min(i, 1)] for i in range(4)}
    h = hota.combine_sequences({k: hota.eval_sequence(v) for k, v in replicated.items()})
    i = ident.combine_sequences({k: ident.eval_sequence(v) for k, v in replicated.items()})
    assert m["track_hota"] == pytest.approx(float(np.mean(h["HOTA"])), abs=1e-4)
    assert m["track_assa"] == pytest.approx(float(np.mean(h["AssA"])), abs=1e-4)
    assert m["track_idf1"] == pytest.approx(float(i["IDF1"]), abs=1e-4)
    assert m["track_assa"] == pytest.approx((1 + 3 * 0.5) / 4, abs=1e-4)
    assert m["track_idf1"] == pytest.approx(25 / 40, abs=1e-4)  # not the mean of 1.0 and 0.5
    assert m["track_hota_lo"] <= m["track_hota"] <= m["track_hota_hi"]
    assert m["track_hota_lo"] < m["track_hota_hi"]  # the bootstrap resamples windows


@needs_trackeval
def test_matches_are_averaged_and_the_frame_weighted_pool_uses_pi(tmp_path):
    items = window("w1", match="a", pi=1.0) + window("w1", match="b", pi=0.1)
    m = scores(tmp_path, items, lambda clip, f: perfect(clip, f) if clip.startswith("a") else [])
    assert m["track_deta"] == 0.5 and m["track_n_matches"] == 2
    assert m["track_fw_deta"] == pytest.approx(10 / 110, abs=1e-4)


@needs_trackeval
def test_ignore_boxes_remove_only_unmatched_predictions_and_ball_labels_are_not_people(tmp_path):
    def truth(_i):
        return [box(1, A), box(None, B, "coach"), box(None, A, "person"), box(None, C, "in_play_ball")]

    def tracks_of(_c, _f):
        return [
            (1, "referee", A),  # matches the player (class-agnostic) although a "person" box is there too
            (2, "player", B),  # on the coach: removed
            (3, "player", C),  # on a ball box, which is not an ignore region: false positive
        ]

    m = scores(tmp_path, window("w1", boxes=truth), tracks_of)
    assert m["track_deta"] == pytest.approx(0.5, abs=1e-4) and m["track_idp"] == 0.5 and m["track_idr"] == 1.0
    assert te.remove_ignored([(1, A), (2, A)], [(1, A)], [A]) == [(1, A)]  # one-to-one: the spare goes


def test_only_complete_windows_count_and_not_broadcast_frames_are_dropped(tmp_path):
    def items(wid, **kw):
        return window(wid, n_windows=5, **kw)

    nb = items("w2")
    payload = json.loads(nb[0].payload) | {"marker": "not_broadcast", "boxes": []}
    nb[0] = Item(*[*list(nb[0].__dict__.values())[:-1], canonical_json(payload)])
    dv = write_version(
        tmp_path, 1,
        items("w1") + nb + items("w3", drop=1) + items("w4", complete=False)
        + items("w5", boxes=lambda i: [box(1, A), box(2, B, tier=3)]),
    )  # fmt: skip
    data = te.track_data(dv)
    assert not data.matches and data.incomplete == {"m": (2, 5)}
    data = te.track_data(dv, windows={"m:w1", "m:w2"})
    assert [len(w.frames) for w in data.matches["m"]] == [10, 9]
    assert not te.track_data(dv, "another-set").incomplete


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"boxes": lambda i: [box(None, A)]}, "no track_id"),
        ({"boxes": lambda i: [box(1, A), box(1, B, "referee")]}, "duplicate"),
        ({"pi": 0.0}, "pi_window"),
    ],
)
def test_ground_truth_that_breaks_the_contract_is_refused(tmp_path, kw, message):
    with pytest.raises(te.TrackGTError, match=message):
        te.track_data(write_version(tmp_path, 1, window("w1", **kw)))


def test_without_track_ground_truth_nothing_is_scored_and_nothing_fails(tmp_path, capsys):
    write_version(tmp_path, 1, items_of("a", 1, 10, ["ball"]))
    dv = te.snap.load_version("tracking", 1, tmp_path)
    assert te.track_data(dv).matches == {} and te.cohorts(dv) == () and pr.pipeline_clips(dv)
    with pytest.raises(te.NoTrackGT):
        te.TrackAdapter().evaluate(PipelineRun.of(tmp_path, SHA), dv, HELD)
    assert te.main(["--root", str(tmp_path), "--version", "1", "--run", str(tmp_path / "x" / "y")]) == 0
    assert "skipped" in capsys.readouterr().out


def test_missing_trackeval_and_unprocessed_frames_are_reported_not_scored(tmp_path, monkeypatch):
    items = window("w1")
    dv = write_version(tmp_path, 1, items)
    with pytest.raises(pe.PanelCoverageError):
        te.score(te.track_data(dv), PipelineRun.of(tmp_path / "none", SHA), draws=5)
    monkeypatch.setattr(te, "available", lambda: False)
    with pytest.raises(te.TrackEvalUnavailable, match="track-metrics"):
        te.score(te.track_data(dv), stored_run(tmp_path, items, perfect), draws=5)


def test_mot_export(tmp_path):
    def truth(_i):
        return [box(4, A), box(None, B, "coach")]

    items = window("w1", boxes=truth, n=2)
    data = te.track_data(write_version(tmp_path, 1, items))
    run = stored_run(tmp_path, items, lambda c, f: [(9, "player", A), (8, "player", B)])
    assert te.export_mot(data, run, tmp_path / "mot") == 1
    seq = tmp_path / "mot" / "gt" / "m_w1"
    assert (seq / "gt" / "gt.txt").read_text().splitlines() == [
        "1,4,100.00,50.00,50.00,100.00,1,1,1",
        "2,4,100.00,50.00,50.00,100.00,1,1,1",
    ]
    assert "seqLength=2" in (seq / "seqinfo.ini").read_text()
    pred = (tmp_path / "mot" / "trackers" / "pipeline" / "m_w1.txt").read_text().splitlines()
    assert pred == ["1,9,100.00,50.00,50.00,100.00,1,-1,-1,-1", "2,9,100.00,50.00,50.00,100.00,1,-1,-1,-1"]
    assert json.loads((tmp_path / "mot" / "windows.json").read_text())["m_w1"]["pi_window"] == 0.5


@needs_trackeval
def test_cohort_keeps_the_same_windows(tmp_path):
    v1 = window("w1", match="a")
    v2 = v1 + window("w1", match="b")
    write_version(tmp_path, 1, v1)
    dv = write_version(tmp_path, 2, v2)
    run = stored_run(tmp_path, v2, lambda c, f: perfect(c, f) if c.startswith("a") else [])
    adapter = te.TrackAdapter(draws=10)
    assert te.cohorts(dv) == (1,)
    assert adapter.evaluate(run, dv, HELD).metrics["track_deta"] == 0.5
    assert adapter.evaluate(run, dv, HELD, cohort=1).metrics["track_deta"] == 1.0
