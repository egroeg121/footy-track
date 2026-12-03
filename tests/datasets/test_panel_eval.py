"""``datasets.panel_eval``: the evaluation panel scored from the items of a ``tracking`` version."""

from __future__ import annotations

import json

import pytest

from footy_track import splits
from footy_track.ball_eval import panel as P
from footy_track.ball_eval import panel_score as PS
from footy_track.ball_eval.detection_replay import CandidateCache, write_cache
from footy_track.ball_trackers.detection_tracker import BallCandidate
from footy_track.datasets import eval_adapters as ea
from footy_track.datasets import panel_eval as pe
from footy_track.datasets import results as res
from footy_track.datasets import snapshot as snap
from footy_track.datasets.items import Item, canonical_json
from footy_track.feature_store import ingest_all as ia
from footy_track.feature_store.store import FeatureStore
from tests.datasets.fixtures import box, skip

HELD = splits.EVAL_HELDOUT


# ------------------------------------------------------------------ synthetic dataset versions
def items_of(match: str, n_windows: int, total: int, states: list[str | None], *, first=0) -> list[Item]:
    """Panel items of ``n_windows`` 5-frame windows. ``states[i]`` of window ``i``: ``ball`` (centre of the frame),
    ``no_ball``, ``not_broadcast``, ``None`` (unlabelled) or ``partial`` (last frame unlabelled)."""
    out = []
    clip = f"{match}_seg001"
    for w in range(first, first + len(states)):
        state = states[w - first]
        for i in range(P.WINDOW_FRAMES):
            f = w * 100 + i * 5
            s = None if state == "partial" and i == 4 else "ball" if state == "partial" else state
            boxes = (
                [{"label": "in_play_ball", "source": "hand_label", "tier": 1, "rejected": False,
                  "x": 0.495, "y": 0.495, "w": 0.01, "h": 0.01}]
                if s == "ball"
                else []
            )  # fmt: skip
            payload = {
                "boxes": boxes,
                "checks": [],
                "marker": s if s in ("no_ball", "not_broadcast") else None,
                "panel": {
                    "panel": "ball-eval-v1", "match": match, "window_id": f"{match}:w{w:05d}", "pi_window": 0.0,
                    "pi_frame": 0.0, "n_windows": n_windows, "n_windows_total": total, "width": 1000, "height": 1000,
                    "suggest": "blind" if w % 2 == 0 else "shown", "labelled": s is not None,
                    "players_complete": False, "accepted_suggestion": False,
                },
            }  # fmt: skip
            out.append(Item(f"{clip}:{f}", HELD, match, clip, clip, f, s or "unlabelled", 1, canonical_json(payload)))
    return out


def write_version(root, version: int, items: list[Item]) -> snap.DatasetVersion:
    built = snap.Built("tracking", items, snap.content_hash("tracking", items))
    snap.write_snapshot("tracking", version, built.rows({}, version), {"content_hash": built.content_hash}, root)
    return snap.load_version("tracking", version, root)


def hits(items: list[Item], matches: dict[str, bool]) -> pe.StoredPredictions:
    """A prediction on every frame of ``items``: on the ball when ``matches[match]``, else 500 px off."""
    preds = {
        (i.game_id, i.frame_index): (500.0, 500.0, 0.9) if matches[i.match_key] else (0.0, 0.0, 0.9)
        for i in items
    }
    return pe.StoredPredictions(preds, "m", "1")


def test_pooling_is_match_averaged_and_horvitz_thompson_weighted(tmp_path):
    items = items_of("a", 2, 20, ["ball", "ball"]) + items_of("b", 2, 200, ["ball", "ball"])
    dv = write_version(tmp_path, 1, items)
    out = pe.PanelBallAdapter(draws=50).evaluate(hits(items, {"a": True, "b": False}), dv, HELD)
    assert out.metrics["panel_recall_r10"] == 0.5  # match-averaged
    assert out.metrics["panel_fw_recall_r10"] == pytest.approx(10 / 110, abs=1e-4)  # pi = 2/20 vs 2/200
    assert {"panel_recall_r10_lo", "panel_blind_recall_r10", "panel_blind_fw_precision_r25_hi"} <= set(out.metrics)
    assert out.n_items == 20 and out.metrics["panel_blind_n_frames"] == 10
    with pytest.raises(ValueError, match="only"):
        pe.PanelBallAdapter().evaluate(hits(items, {"a": True, "b": True}), dv, "eval_all")


def test_only_complete_windows_of_complete_matches_count(tmp_path):
    items = (
        items_of("a", 10, 40, ["ball"] * 8 + ["partial", "not_broadcast"])  # 9/10 complete: counts
        + items_of("b", 10, 40, ["ball"] * 8 + ["partial", None])  # 8/10: not yet
    )
    dv = write_version(tmp_path, 1, items)
    data = pe.panel_data(dv)
    assert [p["match"] for p in data.panels] == ["a"] and data.incomplete == {"b": (8, 10)}
    assert len(data.panels[0]["windows"]) == 9 and "a:w00008" not in data.window_ids
    out = pe.PanelBallAdapter(draws=50).evaluate(hits(items, {"a": True, "b": False}), dv, HELD)
    # the not_broadcast window is labelled, but its frames are out of the estimate
    assert out.n_items == 40 and out.metrics["panel_recall_r10"] == 1.0
    assert out.metrics["panel_n_matches_incomplete"] == 1


def test_cohort_keeps_the_same_windows_while_the_panel_grows(tmp_path):
    v1 = items_of("a", 2, 20, ["ball", "ball"]) + items_of("b", 2, 20, ["ball", None])
    v2 = items_of("a", 2, 20, ["ball", "ball"]) + items_of("b", 2, 20, ["ball", "ball"])
    write_version(tmp_path, 1, v1)
    dv = write_version(tmp_path, 2, v2)
    assert pe.base_cohort(dv) == 1 and pe.cohorts(dv) == (1,)
    model = hits(v2, {"a": True, "b": False})
    adapter = pe.PanelBallAdapter(draws=50)
    assert adapter.evaluate(model, dv, HELD).metrics["panel_recall_r10"] == 0.5
    fixed = adapter.evaluate(model, dv, HELD, cohort=1)
    assert fixed.metrics["panel_recall_r10"] == 1.0 and fixed.n_items == 10

    db = tmp_path / "fs.duckdb"
    FeatureStore.open(db).close()
    ea.evaluate_and_record(adapter, model, dv, db, result_splits=(HELD,), cohorts=pe.cohorts(dv))
    rows = res.list_results(db, model="m")
    got = {r["cohort_version"]: r["value"] for r in rows if r["metric"] == "panel_recall_r10"}
    assert got == {None: 0.5, 1: 1.0} and {r["split"] for r in rows} == {HELD}


def test_cache_models_replay_the_whole_clip_and_refuse_unprocessed_frames(tmp_path):
    items = items_of("a", 1, 20, ["ball"], first=1)  # ball at (500, 500) px on frames 100..120
    dv = write_version(tmp_path / "root", 1, items)
    ball = BallCandidate(0.495, 0.495, 0.01, 0.01, 0.3)
    other = BallCandidate(0.1, 0.1, 0.01, 0.01, 0.5)  # a stronger false positive, away from the track
    frames = [(f, [BallCandidate(0.495, 0.495, 0.01, 0.01, 0.9)]) for f in range(90, 100)]
    frames += [(f, [ball, other]) for f in range(100, 121)]
    cache = tmp_path / "cache"
    write_cache(cache / "a_seg001.jsonl", CandidateCache("a_seg001", (1000, 1000), frames))
    adapter = pe.PanelBallAdapter(draws=50)
    got = {
        m.name: adapter.evaluate(m, dv, HELD).metrics["panel_recall_r10"]
        for m in pe.cache_models(cache, "sha")
    }
    assert got["detector"] == 0.0  # top-1 on the frame alone
    assert got["ball_tracker_online"] == 1.0  # the track started on frames that are not in the panel

    write_cache(cache / "a_seg001.jsonl", CandidateCache("a_seg001", (1000, 1000), frames[:15]))
    for model in pe.cache_models(cache, "sha"):
        with pytest.raises(pe.PanelCoverageError, match="a_seg001"):
            adapter.evaluate(model, dv, HELD)
    with pytest.raises(pe.PanelCoverageError):
        adapter.evaluate(pe.CachedDetector(tmp_path / "nowhere"), dv, HELD)


# ------------------------------------------------------------------ same numbers as the file-based scorer
def test_scores_from_items_equal_scores_from_the_panel_files(world, monkeypatch):
    marks = P.marks_dir("ball-eval-v1", world.root)
    marks.mkdir(parents=True)
    windows = [(f"hmatch_seg{2 + i:03d}", [10 * i + 5 * k for k in range(5)]) for i in range(6)]
    doc = {
        "schema": P.SCHEMA, "panel_version": "ball-eval-v1", "match": "hmatch", "n_windows": 6, "N_windows": 70,
        "width": 1920, "height": 1080, "qa": [], "seed": 1,
        "windows": [
            {"window_id": f"hmatch:w{i:05d}", "clip": c, "frames": fr, "pi_window": 6 / 70, "pi_frame": 6 / 70}
            for i, (c, fr) in enumerate(windows)
        ],
    }  # fmt: skip
    path = P.panel_path("hmatch", "ball-eval-v1", world.root)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(doc))
    # a suggest file with nothing pre-labelled: non-blind windows are "shown"
    suggest = P.suggest_path("hmatch", "abcdef12", "ball-eval-v1", world.root)
    suggest.write_text("{}")
    P.suggest_meta_path(suggest).write_text(json.dumps({"pre_labelled": []}))
    preds = {}
    for i, (clip, frames) in enumerate(windows):
        rows = []
        for k, f in enumerate(frames):
            kind = (i + k) % 5
            if kind == 3:
                rows.append(skip(f, "no_ball"))
            elif kind == 4 and i % 2:
                rows.append(skip(f, "not_broadcast"))
            else:
                rows.append(box(f, "in_play_ball", x=0.1 * (k + 1), y=0.3))
            if (i * 7 + k) % 3:  # hit, miss and off-by-a-lot in a fixed pattern
                off = 0.0 if (i + 2 * k) % 4 else 0.05
                preds[(clip, f)] = ((0.1 * (k + 1) + 0.01 + off) * 1920, (0.3 + 0.015) * 1080, 0.5)
        (marks / f"{clip}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    reg = world.root / "labeller_datasets.json"
    reg.write_text(json.dumps({"default": "calib", "datasets": {
        "calib": {"clips_dir": str(world.root / "clips"), "marks_dir": str(world.marks)},
        "ball_eval_v1": {"clips_dir": str(P.clips_dir("ball-eval-v1", world.root)), "marks_dir": str(marks),
                         "ingest": "eval_panel"},
    }}))  # fmt: skip
    monkeypatch.setenv("FOOTY_LABELLER_DATASETS", str(reg))
    ia.run(world.db, data_root=world.root)
    snap.bump("tracking", world.db, world.ds_root)
    dv = snap.load_version("tracking", root=world.ds_root)

    human = PS.load_human_sidecars(marks, [c for c, _ in windows])
    from_files = [
        PS.score([doc], human, preds, root=world.root, blind_only=b, draws=200) for b in (False, True)
    ]
    from_items = pe.score_data(pe.panel_data(dv), pe.StoredPredictions(preds), draws=200)
    for a, b in zip(from_files, from_items, strict=True):
        assert a["pooled"] == b["pooled"]
        assert a["matches"]["hmatch"]["counts"] == b["matches"]["hmatch"]["counts"]
    assert from_files[0]["pooled"] != from_files[1]["pooled"]  # blind-only really is a subset
