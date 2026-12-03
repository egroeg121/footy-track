"""``datasets.panel_players_eval``: weighted player detection scores on the eval panel items of a version."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from footy_track import splits
from footy_track.ball_eval import panel as P
from footy_track.datasets import panel_eval as pe
from footy_track.datasets import panel_players_eval as pl
from footy_track.datasets import results as res
from footy_track.datasets.detector_eval import ClipDetections, DetectionStore, Tally
from footy_track.datasets.items import Item, canonical_json
from footy_track.feature_store.store import FeatureStore
from tests.datasets.test_panel_eval import write_version

HELD = splits.EVAL_HELDOUT
GT = (0.1, 0.1, 0.05, 0.2)
FAR = (0.7, 0.7, 0.05, 0.2)


def gt_box(label="player", box=GT, tier=1) -> dict:
    return {"label": label, "source": "hand_label", "tier": tier, "rejected": False,
            **dict(zip("xywh", box, strict=True))}  # fmt: skip


def items_of(match: str, states: list[str], *, regimes=None, n_windows=None, total=40, boxes=None) -> list[Item]:
    """5-frame windows. state: ``done`` | ``open`` (boxes, no marker) | ``part`` (last frame open) | ``nb``."""
    out, clip = [], f"{match}_seg001"
    for w, state in enumerate(states):
        for i in range(P.WINDOW_FRAMES):
            f = w * 100 + i * 5
            done = state == "done" or (state == "part" and i < 4)
            payload = {
                "boxes": [gt_box()] if boxes is None else boxes,
                "checks": [],
                "marker": "not_broadcast" if state == "nb" else None,
                "panel": {
                    "panel": "ball-eval-v1", "match": match, "window_id": f"{match}:w{w:05d}",
                    "n_windows": n_windows or len(states), "n_windows_total": total, "width": 1000, "height": 1000,
                    "suggest": "shown", "labelled": True, "players_complete": done, "accepted_suggestion": False,
                    "player_prefill": (regimes or ["shown"] * len(states))[w],
                },
            }  # fmt: skip
            out.append(Item(f"{clip}:{f}", HELD, match, clip, clip, f, "other_boxes", 1, canonical_json(payload)))
    return out


def dets(tmp_path, items: list[Item], det_of) -> DetectionStore:
    """``det_of(item) -> [(label, box, conf)]``, stored as the per-clip npz files of ``detector_run``."""
    root = tmp_path / "dets"
    for clip in {i.clip for i in items}:
        mine = [i for i in items if i.clip == clip]
        rows = [(i.frame_index, *d) for i in mine for d in det_of(i)]
        ClipDetections.from_rows(clip, (1000, 1000), [], rows, [i.frame_index for i in mine]).save(root / f"{clip}.npz")
    return DetectionStore(root, "detector", "abc")


def hit(_item):
    return [("player", GT, 0.9)]


def test_only_explicitly_completed_frames_count(tmp_path):
    items = (
        items_of("a", ["done"] * 8 + ["open", "nb"])  # 9/10: counts
        + items_of("b", ["done"] * 8 + ["part", "open"])  # 8/10: not yet
    )
    data = pl.player_data(write_version(tmp_path, 1, items))
    assert [m.match for m in data.matches] == ["a"] and data.incomplete == {"b": (8, 10)}
    assert len(data.window_ids) == 9
    assert data.progress["b"] == {"windows": 10, "windows_complete": 8, "windows_blind": 0, "frames": 50,
                                  "frames_labelled": 44}  # fmt: skip
    m = pl.score(data, dets(tmp_path, items, hit), draws=20)
    assert m["panel_players_n_windows"] == 9 and m["panel_players_n_frames"] == 40  # not_broadcast dropped


def test_a_complete_marker_with_an_unconfirmed_machine_box_does_not_count(tmp_path):
    items = items_of("a", ["done"], boxes=[gt_box(), gt_box(box=FAR, tier=3)])
    data = pl.player_data(write_version(tmp_path, 1, items))
    assert not data.matches and data.progress["a"]["frames_labelled"] == 0


def test_classes_ignore_regions_and_confidence_threshold(tmp_path):
    truth = [gt_box(), gt_box("referee", (0.3, 0.1, 0.05, 0.2)), gt_box("person", FAR)]
    items = items_of("a", ["done"], boxes=truth)

    def det(_i):
        return [
            ("player", GT, 0.9),
            ("player", FAR, 0.8),  # on a "person" box: ignored
            ("player", (0.3, 0.1, 0.05, 0.2), 0.2),  # on the referee, below 0.3: only AP sees it
            ("coach", (0.5, 0.5, 0.05, 0.2), 0.9),  # no coach labelled: false positive, recall undefined
        ]

    m = pl.score(pl.player_data(write_version(tmp_path, 1, items)), dets(tmp_path, items, det), draws=20)
    assert m["panel_players_player_precision"] == 1.0 and m["panel_players_player_recall"] == 1.0
    assert m["panel_players_player_ap50"] == pytest.approx(1.0, abs=0.01)
    assert m["panel_players_referee_recall"] == 0.0 and m["panel_players_referee_ap50"] == 0.0
    assert m["panel_players_coach_precision"] == 0.0 and m["panel_players_coach_recall"] is None
    assert m["panel_players_referee_n_gt"] == 5


def test_match_averaged_and_horvitz_thompson_weighted_with_cis(tmp_path):
    items = items_of("a", ["done"] * 2, total=20) + items_of("b", ["done"] * 2, total=200)

    def det(i):
        return [("player", GT if i.match_key == "a" else FAR, 0.9)]

    data = pl.player_data(write_version(tmp_path, 1, items))
    m = pl.score(data, dets(tmp_path, items, det), draws=50)
    assert m["panel_players_player_recall"] == 0.5
    assert m["panel_players_fw_player_recall"] == pytest.approx(10 / 110, abs=1e-4)  # pi = 2/20 vs 2/200
    assert m["panel_players_fw_player_precision"] == pytest.approx(10 / 110, abs=1e-4)
    assert m["panel_players_player_recall_lo"] <= 0.5 <= m["panel_players_player_recall_hi"]


def test_weighted_ap_equals_the_pooled_detector_ap_with_unit_weights():
    rng = np.random.default_rng(1)
    scores, hits = rng.random(200), rng.random(200) < 0.6
    t = Tally(list(scores), list(hits), 150)
    pool = pl.Pool.of([pl.Cell(scores, hits, 150)], [3.0])
    p, r, ap = pool.metrics(np.ones(1))
    assert ap == pytest.approx(t.ap()) and (p, r) == pytest.approx(t.prf(0.3)[:2])


def test_blind_only_and_anchoring_gap(tmp_path):
    items = items_of("a", ["done"] * 4, regimes=["blind", "shown", "shown", "shown"]) + items_of("b", ["done"] * 2)
    blind_frames = {i.item_id for i in items if json.loads(i.payload)["panel"]["player_prefill"] == "blind"}

    def det(i):  # the detector only "finds" what it pre-filled
        return [("player", FAR if i.item_id in blind_frames else GT, 0.9)]

    m = pl.score(pl.player_data(write_version(tmp_path, 1, items)), dets(tmp_path, items, det), draws=50)
    assert m["panel_players_blind_player_recall"] == 0.0 and m["panel_players_blind_n_matches"] == 1
    assert m["panel_players_blind_n_windows"] == 1 and m["panel_players_n_windows"] == 6
    assert m["panel_players_anchor_gap_player_recall"] == 1.0 and m["panel_players_anchor_gap_n_matches"] == 1


def test_no_blind_window_gives_undefined_blind_metrics(tmp_path):
    items = items_of("a", ["done"] * 2)
    m = pl.score(pl.player_data(write_version(tmp_path, 1, items)), dets(tmp_path, items, hit), draws=10)
    assert m["panel_players_blind_player_recall"] is None and m["panel_players_anchor_gap_player_recall"] is None
    assert m["panel_players_blind_n_matches"] == 0 and m["panel_players_player_recall"] == 1.0
    assert not any(isinstance(v, float) and math.isnan(v) for v in m.values())


def test_unprocessed_frames_are_never_scored_as_misses(tmp_path):
    items = items_of("a", ["done"])
    data = pl.player_data(write_version(tmp_path, 1, items))
    with pytest.raises(pe.PanelCoverageError):
        pl.score(data, DetectionStore(tmp_path / "none"), draws=10)
    with pytest.raises(pe.PanelCoverageError):
        pl.score(data, dets(tmp_path, items[:3], hit), draws=10)
    with pytest.raises(pe.PanelEvalError, match="players_complete"):
        pl.score(pl.player_data(write_version(tmp_path, 2, items_of("a", ["open"]))), DetectionStore(tmp_path), draws=10)


def test_adapter_rows_sit_beside_the_ball_rows_and_cohorts_stay_fixed(tmp_path):
    first = items_of("a", ["done"])
    dv1 = write_version(tmp_path, 1, first)
    grown = first + items_of("b", ["done"])
    dv2 = write_version(tmp_path, 2, grown)
    store = dets(tmp_path, grown, hit)
    adapter = pl.PanelPlayerAdapter(draws=10)
    assert pl.cohorts(dv2) == (1,) and pl.cohorts(dv1) == (1,)
    assert adapter.evaluate(store, dv2, HELD).metrics["panel_players_n_matches"] == 2
    assert adapter.evaluate(store, dv2, HELD, cohort=1).metrics["panel_players_n_matches"] == 1
    out = adapter.evaluate(store, dv2, HELD)
    assert out.n_items == 10 and all(k.startswith("panel_players_") for k in out.metrics)
    db = FeatureStore.open(tmp_path / "s.duckdb")
    res.record_results(db, [res.ResultRow("tracking", "tracking", 2, HELD, "detector", "abc", k, v, out.n_items)
                            for k, v in out.metrics.items()])  # fmt: skip
    assert len(res.list_results(db, dataset="tracking", model="detector")) == len(out.metrics)
    db.close()
    with pytest.raises(ValueError, match="only"):
        adapter.evaluate(store, dv2, "eval_all")
