"""``"ingest": "eval_panel"``: the ball evaluation panel joins the tracking data, kept apart from hand-picked labels."""

from __future__ import annotations

import json

import duckdb
import pytest
from PIL import Image

from footy_track import splits
from footy_track.ball_eval import panel as P
from footy_track.ball_eval import player_regime as R  # noqa: N812
from footy_track.datasets import eval_adapters as ea
from footy_track.datasets import snapshot as snap
from footy_track.datasets.detector_run import eval_clip_games, plan
from footy_track.datasets.items import build_items, is_panel_item
from footy_track.feature_store import ingest_all as ia
from footy_track.feature_store import ingest_panel
from footy_track.feature_store.store import FeatureStore
from footy_track.scripts.export_training_dataset import export
from tests.datasets.fixtures import box, skip

CLIP = "hmatch_seg001"  # also a hand-picked clip of the world: frames 0, 1, 2
PANEL_CLIP = "hmatch_seg002"  # only the panel labels it
PI = 2 / 40


def marker(frame: int, tag: str) -> dict:
    return {"frame_index": frame, "bbox": None, "center": None, "tags": [tag]}


def panel_doc(match: str, windows: list[tuple[str, list[int]]]) -> dict:
    return {
        "schema": P.SCHEMA,
        "panel_version": "ball-eval-v1",
        "match": match,
        "n_windows": len(windows),
        "N_windows": 40,
        "width": 1920,
        "height": 1080,
        "windows": [
            {
                "window_id": f"{match}:w{i:05d}",
                "clip": clip,
                "frames": frames,
                "pi_window": PI,
                "pi_frame": PI,
            }
            for i, (clip, frames) in enumerate(windows)
        ],
    }


def write_panel(w, doc: dict) -> None:
    path = P.panel_path(doc["match"], doc["panel_version"], w.root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def write_sidecar(marks, clip: str, lines: list[dict]) -> None:
    (marks / f"{clip}.jsonl").write_text("".join(json.dumps(ln) + "\n" for ln in lines))


def register(w, monkeypatch, ingest="eval_panel"):
    reg = w.root / "labeller_datasets.json"
    reg.write_text(
        json.dumps(
            {
                "default": "calib",
                "datasets": {
                    "calib": {
                        "clips_dir": str(w.root / "clips"),
                        "marks_dir": str(w.marks),
                    },
                    "ball_eval_v1": {
                        "clips_dir": str(P.clips_dir("ball-eval-v1", w.root)),
                        "marks_dir": str(P.marks_dir("ball-eval-v1", w.root)),
                        "ingest": ingest,
                    },
                },
            }
        )
    )
    monkeypatch.setenv("FOOTY_LABELLER_DATASETS", str(reg))


@pytest.fixture
def panel_world(world, monkeypatch):
    marks = P.marks_dir("ball-eval-v1", world.root)
    marks.mkdir(parents=True)
    write_panel(world, panel_doc("hmatch", [(CLIP, [1, 10]), (PANEL_CLIP, [20, 25])]))
    # same stem as the hand-picked sidecar: first-wins by stem would drop this file
    write_sidecar(
        marks, CLIP,
        [
            box(10, "in_play_ball", x=0.3, extra=["accepted_suggestion"]),
            box(10, "player", x=0.1),
            marker(10, "players_complete"),
            skip(1, "no_ball"),  # overrides the hand-picked ball on the sampled frame 1
            box(99, "in_play_ball"),  # not sampled
        ],
    )  # fmt: skip
    # frame 20: only a machine prefill box (no ball decision); frame 25: nothing at all
    write_sidecar(
        marks, PANEL_CLIP, [box(20, "player", prov="yolo", extra=["prefill:rtdetr"])]
    )
    write_sidecar(
        marks, CLIP + P.QA_SUFFIX, [box(10, "in_play_ball")]
    )  # repeat / gold card
    register(world, monkeypatch)
    return world


def run(w):
    return ia.run(w.db, data_root=w.root)


def items(w) -> dict:
    conn = duckdb.connect(str(w.db), read_only=True)
    try:
        return {i.item_id: i for i in build_items("tracking", conn)}
    finally:
        conn.close()


def payload(item) -> dict:
    return json.loads(item.payload)


def test_panel_rows_merge_by_frame_and_win_on_sampled_frames(panel_world):
    rep = run(panel_world)
    it = items(panel_world)
    # hand-picked frames outside the sample are untouched
    assert payload(it[f"{CLIP}:0"])["boxes"] and "panel" not in payload(it[f"{CLIP}:0"])
    assert it[f"{CLIP}:2"].label_kind == "no_ball" and "panel" not in payload(
        it[f"{CLIP}:2"]
    )
    # sampled frame labelled by both: the panel's no_ball replaces the hand-picked ball
    assert (
        it[f"{CLIP}:1"].label_kind == "no_ball"
        and payload(it[f"{CLIP}:1"])["boxes"] == []
    )
    assert (
        it[f"{CLIP}:10"].label_kind == "ball"
        and it[f"{CLIP}:10"].split == splits.EVAL_HELDOUT
    )
    assert {b["label"] for b in payload(it[f"{CLIP}:10"])["boxes"]} == {
        "in_play_ball",
        "player",
    }
    # stray frames and QA alias clips never arrive
    assert f"{CLIP}:99" not in it
    assert not any(P.QA_SUFFIX in k for k in it)
    assert (
        rep.panel_frames,
        rep.panel_labelled,
        rep.panel_replaced_frames,
        rep.panel_unsampled_frames,
    ) == (4, 2, 1, 1)


def test_panel_items_carry_sampling_metadata_and_unlabelled_frames_are_distinct(
    panel_world,
):
    run(panel_world)
    it = items(panel_world)
    s = payload(it[f"{CLIP}:10"])["panel"]
    assert (
        s["panel"] == "ball-eval-v1"
        and s["match"] == "hmatch"
        and s["window_id"] == "hmatch:w00000"
    )
    assert s["pi_window"] == s["pi_frame"] == PI and (
        s["n_windows"],
        s["n_windows_total"],
    ) == (2, 40)
    assert (
        s["suggest"] in ("blind", "blind_equiv") and s["accepted_suggestion"] is True
    )  # no suggest file yet
    assert s["labelled"] is True and s["players_complete"] is True
    assert payload(it[f"{CLIP}:1"])["panel"]["players_complete"] is False
    for key in (f"{PANEL_CLIP}:20", f"{PANEL_CLIP}:25"):  # sampled, no ball decision
        assert (
            it[key].label_kind == "unlabelled"
            and payload(it[key])["panel"]["labelled"] is False
        )
    # players_complete comes from the explicit marker only: no inferred_gt row on a panel frame
    with FeatureStore.open(panel_world.db) as s_:
        n = s_.query("SELECT count(*) n FROM frame_label_state WHERE method = 'inferred_gt' AND game_id = ? "
                     "AND frame_index IN (1, 10)", [CLIP])["n"][0]  # fmt: skip
    assert n == 0


def test_hashes_of_other_items_do_not_change_and_rerun_is_idempotent(
    panel_world, monkeypatch
):
    register(panel_world, monkeypatch, ingest=False)
    run(panel_world)
    before = {k: snap.item_hash(v) for k, v in items(panel_world).items()}
    register(panel_world, monkeypatch)
    run(panel_world)
    after = {k: snap.item_hash(v) for k, v in items(panel_world).items()}
    sampled = {f"{CLIP}:1", f"{CLIP}:10", f"{PANEL_CLIP}:20", f"{PANEL_CLIP}:25"}
    assert {k for k in before if after.get(k) != before[k]} <= sampled
    assert set(after) - set(before) == sampled - set(before)
    assert run(panel_world).unchanged


def world_videos(w, monkeypatch, clips):
    d = w.root / "clips"
    d.mkdir(exist_ok=True)
    for clip in clips:
        (d / f"{clip}.mp4").write_bytes(b"v")
    monkeypatch.setenv("FOOTY_DATA", str(w.root))
    return d


def test_pooled_adapters_leave_panel_items_out_but_detector_run_covers_them(panel_world, monkeypatch):
    run(panel_world)
    res = snap.bump("tracking", panel_world.db, panel_world.ds_root)
    assert res.manifest["counts"]["panel_by_split"] == {splits.EVAL_HELDOUT: 4}
    dv = snap.load_version("tracking", root=panel_world.ds_root)
    pooled = dv.select("eval_all")
    only = dv.select(splits.EVAL_HELDOUT, panel="only")
    assert not any(is_panel_item(r) for r in pooled)
    assert {r["item_id"] for r in only} == {
        f"{CLIP}:1",
        f"{CLIP}:10",
        f"{PANEL_CLIP}:20",
        f"{PANEL_CLIP}:25",
    }
    assert len(dv.select(panel="include")) == len(dv.rows())
    with pytest.raises(ValueError, match="panel="):
        dv.select(panel="yes")
    gts = ea.BallTrackerAdapter()._gts(ea._items(dv, splits.EVAL_HELDOUT, None))  # noqa: SLF001
    assert PANEL_CLIP not in gts and set(gts[CLIP].marks["human"]) == {0}
    # the detector pass does cover panel clips: panel_eval needs predictions on their frames
    assert PANEL_CLIP in eval_clip_games(dv) and PANEL_CLIP in plan(dv)["missing"]
    videos = world_videos(panel_world, monkeypatch, [CLIP, PANEL_CLIP])
    clips = plan(dv)["clips"]
    assert videos and clips[PANEL_CLIP]["panel_only"] and not clips[CLIP]["panel_only"]


def test_non_heldout_panel_is_refused_before_anything_is_written(panel_world):
    write_panel(panel_world, panel_doc("tmatch", [("tmatch_seg002", [0, 5])]))
    with pytest.raises(P.PanelError, match="heldout"):
        run(panel_world)
    with FeatureStore.open(panel_world.db) as s:
        assert s.count("detection") == 0 and s.count("panel_frame") == 0


def test_heldout_match_with_a_train_clip_name_is_refused(panel_world):
    write_panel(panel_world, panel_doc("hmatch", [("tmatch_seg002", [0, 5])]))
    with pytest.raises(P.PanelError, match="not heldout"):
        run(panel_world)


def test_two_panels_cannot_claim_one_frame(panel_world):
    spec = {
        "clips_dir": str(P.clips_dir("ball-eval-v1", panel_world.root)),
        "marks_dir": str(P.marks_dir("ball-eval-v1", panel_world.root)),
        "ingest": "eval_panel",
    }
    with pytest.raises(P.PanelError, match="more than one panel"):
        ingest_panel.load_plan({"a": spec, "b": spec})


def test_missing_marks_dir_warns_and_keeps_the_stored_panel_rows(panel_world):
    run(panel_world)
    marks = P.marks_dir("ball-eval-v1", panel_world.root)
    marks.rename(marks.with_name("moved"))
    rep = run(panel_world)
    assert any("panel not ingested" in w for w in rep.warnings)
    with FeatureStore.open(panel_world.db) as s:
        # the panel-only clip keeps its flag; the shared clip was re-ingested from hand-picked rows only
        assert s.query("SELECT DISTINCT game_id FROM panel_frame")[
            "game_id"
        ].tolist() == [PANEL_CLIP]


def test_training_export_never_contains_panel_frames(panel_world, tmp_path):
    run(panel_world)
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    with FeatureStore.open(panel_world.db) as s:
        for g, f in s._conn.execute(
            "SELECT game_id, frame_index FROM frame"
        ).fetchall():  # noqa: SLF001
            img = imgs / f"{g}_{f:06d}.jpg"
            Image.new("RGB", (64, 48)).save(img)
            s.query(
                "UPDATE frame SET frame_uri = ? WHERE game_id = ? AND frame_index = ?",
                [str(img), g, f],
            )
        # the panel frames are complete for the ball, so only the split keeps them out
        n = s.query("SELECT count(*) n FROM frame_label_state WHERE cls_group = 'ball' AND game_id = ? "
                    "AND frame_index IN (1, 10)", [CLIP])["n"][0]  # fmt: skip
        assert n == 2
        m = export(s, out_dir=tmp_path / "out", video_dir=tmp_path, eval_dir=tmp_path / "no-eval",
                   extra_exclude=set(), tag="t")  # fmt: skip
    exported = [p.name for p in (tmp_path / "out" / "images").rglob("*.jpg")]
    assert exported and not any(n.startswith("hmatch") for n in exported)
    assert not {CLIP, PANEL_CLIP} & (set(m["train_clips"]) | set(m["val_clips"]))


def test_player_prefill_regime_reaches_the_payload_and_a_dirty_blind_window_is_demoted(panel_world):
    root = panel_world.root
    doc = json.loads(P.panel_path("hmatch", "ball-eval-v1", root).read_text())
    w0, w1 = (w["window_id"] for w in doc["windows"])
    # window 0 has a hand-drawn player box only; window 1 holds a machine box (frame 20 of the panel-only clip)
    record = R.record_path("hmatch", "ball-eval-v1", root)
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"schema": R.SCHEMA, "windows": {w0: "blind", w1: "blind"}}))
    report = run(panel_world)
    payloads = {
        (i.game_id, i.frame_index): json.loads(i.payload)
        for i in items(panel_world).values()
        if is_panel_item({"payload": i.payload})
    }
    assert payloads[CLIP, 10]["panel"]["player_prefill"] == "blind"
    assert payloads[PANEL_CLIP, 20]["panel"]["player_prefill"] == "shown"
    assert any("recorded blind" in w for w in report.warnings)
