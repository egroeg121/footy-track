"""Track-labelling windows end to end: spec -> dataset + pre-fill -> sidecar -> ``ingest_all`` -> tracking items
with ``payload.track`` -> ``track_eval``; pooled metrics leave them out and no other item changes."""

from __future__ import annotations

import json

import duckdb
import numpy as np
import pytest

from footy_track import splits
from footy_track.ball_eval import panel as P
from footy_track.ball_eval import track_windows as W  # noqa: N812
from footy_track.datasets import snapshot as snap
from footy_track.datasets import track_eval as te
from footy_track.datasets.detector_eval import ClipDetections
from footy_track.datasets.items import build_items, is_track_item
from footy_track.feature_store import ingest_all as ia
from footy_track.labeller import datasets, jobs, track_gt
from tests.datasets.fixtures import box
from tests.datasets.test_track_eval import stored_run, window

CLIP = "hmatch_seg005"  # no other labels
SHARED = "hmatch_seg001"  # the world labels its frames 0, 1, 2
A, B = (0.1, 0.2, 0.05, 0.2), (0.6, 0.2, 0.05, 0.2)


def video(path, frames=40, size=(64, 36)):
    cv2 = pytest.importorskip("cv2")
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    for i in range(frames):
        out.write(np.full((size[1], size[0], 3), i * 5, np.uint8))
    out.release()
    return path


def spec(world, windows, match="hmatch", **kw):
    rows = []
    for wid, clip, start, end, step in windows:
        path = world.root / f"{clip}.mp4"
        if not path.exists():
            video(path)
        rows.append({"window_id": wid, "clip": clip, "video": str(path), "frame_start": start, "frame_end": end,
                     "step": step, "pi_window": 0.25})  # fmt: skip
    return {
        "schema": W.SPEC_SCHEMA,
        "set": W.TRACK_SET,
        "match": match,
        "windows": rows,
        **kw,
    }


@pytest.fixture
def track_world(world, monkeypatch):
    reg = world.root / "labeller_datasets.json"
    datasets.write_registry(reg, "calib", {"calib": {"clips_dir": str(world.root / "clips"),
                                                     "marks_dir": str(world.marks)}})  # fmt: skip
    monkeypatch.setenv("FOOTY_LABELLER_DATASETS", str(reg))
    datasets.invalidate()
    yield world
    datasets.invalidate()


def dets(world, clip=CLIP, frames=40):
    rows = [(f, "player", box_, 0.9) for f in range(frames) for box_ in (B, A)]
    rows += [
        (f, "player", (0.3, 0.3, 0.05, 0.1), 0.2) for f in range(frames)
    ]  # below the pre-fill threshold
    d = world.root / "dets"
    ClipDetections.from_rows(clip, (64, 36), [], rows, range(frames)).save(
        d / f"{clip}.npz"
    )
    return d


def states(clip=CLIP):
    return track_gt.parse_frames(
        (W.marks_dir() / f"{clip}.jsonl").read_text().splitlines()
    )


def accept_all(clip=CLIP, only=None):
    """What the page does on Space: confirm every box of the frame and mark it complete."""
    path = W.marks_dir() / f"{clip}.jsonl"
    lines = path.read_text().splitlines()
    updates = {}
    for f, s in track_gt.parse_frames(lines).items():
        if only is not None and f not in only:
            continue
        for b in s["boxes"]:
            b["provenance"] = "labeller"
        s["complete"] = True
        updates[f] = s
    path.write_text(
        "".join(f"{ln}\n" for ln in track_gt.rewrite_frames(lines, updates))
    )


def ingest_items(w) -> dict:
    rep = ia.run(w.db, data_root=w.root)
    conn = duckdb.connect(str(w.db), read_only=True)
    try:
        return rep, {i.item_id: i for i in build_items("tracking", conn)}
    finally:
        conn.close()


def test_track_set_name_matches_the_scorer():
    assert W.TRACK_SET == te.TRACK_SET


def test_create_draws_the_blind_control_once_and_registers_the_dataset(track_world):
    s = spec(track_world, [(f"w{i}", CLIP, i * 8, i * 8 + 7, 2) for i in range(4)])
    doc = W.create(s)
    assert [w["frame_end"] for w in doc["windows"]] == [
        6,
        14,
        22,
        30,
    ]  # snapped to the stride grid
    assert doc["windows"][0]["n_frames"] == 4 and doc["n_windows"] == 4
    assert sorted(w["prefill"] for w in doc["windows"]) == [
        "blind",
        "shown",
        "shown",
        "shown",
    ]
    assert (
        W.create(s, blind_frac=1.0)["windows"] == doc["windows"]
    )  # stored, never redrawn
    ds = datasets.get("track_eval_v1")
    assert (ds.clips_dir / f"{CLIP}.mp4").is_symlink() and ds.marks_dir == W.marks_dir()
    with pytest.raises(W.TrackWindowError, match="append-only"):
        W.create(spec(track_world, [("w0", CLIP, 0, 7, 1)]))
    body = W.job_body(doc)
    job, _ = jobs.submit(body, "calib")
    assert (
        job["kind"] == "track_label"
        and job["dataset"] == "track_eval_v1"
        and len(job["items"]) == 4
    )
    assert {i["sampling"]["player_prefill"] for i in job["items"]} == {"blind", "shown"}


def test_create_fails_closed(track_world):
    with pytest.raises(P.PanelError):
        W.create(spec(track_world, [("w", "tmatch_seg002", 0, 3, 1)], match="tmatch"))
    with pytest.raises(W.TrackWindowError, match="not a clip of"):
        W.create(spec(track_world, [("w", "tmatch_seg002", 0, 3, 1)]))
    with pytest.raises(W.TrackWindowError, match="already sampled"):
        W.create(spec(track_world, [("a", CLIP, 0, 5, 1), ("b", CLIP, 5, 9, 1)]))
    with pytest.raises(W.TrackWindowError, match="past the video"):
        W.create(spec(track_world, [("w", CLIP, 30, 50, 1)]))
    panel = P.panel_path("hmatch", "ball-eval-v1", track_world.root)
    panel.parent.mkdir(parents=True)
    panel.write_text(
        json.dumps({"schema": P.SCHEMA, "windows": [{"clip": CLIP, "frames": [2]}]})
    )
    with pytest.raises(W.TrackWindowError, match="ball evaluation panel"):
        W.create(spec(track_world, [("w", CLIP, 0, 3, 1)]))


def test_lap_prefill_numbers_ids_from_one_and_leaves_blind_and_worked_windows_alone(
    track_world,
):
    W.create(
        spec(track_world, [(f"w{i}", CLIP, i * 8, i * 8 + 3, 1) for i in range(4)])
    )
    doc = W.read_doc(W.doc_path("hmatch"))
    shown = [w for w in doc["windows"] if w["prefill"] == "shown"]
    rep = W.prefill("hmatch", dets=dets(track_world))
    assert (
        sorted(rep["filled"]) == sorted(w["window_id"] for w in shown)
        and len(rep["blind"]) == 1
    )
    frames = W.frames_of(shown[0])
    s = states()
    assert sorted(s) == sorted(f for w in shown for f in W.frames_of(w))
    for f in frames:  # left to right = 1, 2 and the same person keeps the id; the weak box is not proposed
        assert [
            (b["track_id"], b["x"]) for b in sorted(s[f]["boxes"], key=lambda b: b["x"])
        ] == [(1, 0.1), (2, 0.6)]
        assert all(
            b["provenance"] == "yolo" and b["markers"] == [W.PREFILL_LAP]
            for b in s[f]["boxes"]
        )
    assert (
        W.read_doc(W.doc_path("hmatch"))["windows"][doc["windows"].index(shown[0])][
            "prefill_source"
        ]["kind"]
        == "lap"
    )
    accept_all(only={frames[0]})
    before = states()
    again = W.prefill("hmatch", dets=dets(track_world))
    assert again["worked_on"] == [shown[0]["window_id"]]
    assert states()[frames[1]] == before[frames[1]]


def test_pipeline_prefill_reads_stored_tracks(track_world):
    W.create(spec(track_world, [("w", CLIP, 0, 3, 1)]), blind_frac=0)
    items = [type(i)(f"{CLIP}:{i.frame_index}", i.split, i.match_key, CLIP, CLIP, i.frame_index, i.label_kind,
                     i.tier, i.payload) for i in window("w", n=4)]  # fmt: skip
    run = stored_run(
        track_world.root, items, lambda c, f: [(451, "player", A), (17, "referee", B)]
    )
    rep = W.prefill("hmatch", runs=run.root)
    assert rep["boxes"] == 8
    got = {(b["label"], b["track_id"]) for s in states().values() for b in s["boxes"]}
    assert got == {("player", 1), ("referee", 2)}


def test_ingest_builds_contract_items_and_changes_no_other_item(track_world):
    _, before = ingest_items(track_world)
    hashes = {k: snap.item_hash(v) for k, v in before.items()}
    W.create(spec(track_world, [("w", CLIP, 0, 6, 2)]), blind_frac=0)
    W.prefill("hmatch", dets=dets(track_world))
    accept_all(only={0, 2, 4})  # frame 6 stays a proposal
    rep, items = ingest_items(track_world)
    assert rep.track_frames == 4
    assert {k: snap.item_hash(v) for k, v in items.items() if k in hashes} == hashes
    payloads = {f: json.loads(items[f"{CLIP}:{f}"].payload) for f in (0, 2, 4, 6)}
    assert payloads[0]["track"] == {
        "set": W.TRACK_SET, "match": "hmatch", "window_id": "w", "pi_window": 0.25, "n_windows": 1,
        "n_frames": 4, "width": 64, "height": 36, "complete": True, "prefill": "shown",
    }  # fmt: skip
    assert sorted(b["track_id"] for b in payloads[0]["boxes"]) == [1, 2]
    assert {b["tier"] for b in payloads[0]["boxes"]} == {1}
    assert (
        payloads[6]["track"]["complete"] is False
        and items[f"{CLIP}:6"].label_kind == "unlabelled"
    )
    assert items[f"{CLIP}:0"].split == splits.EVAL_HELDOUT
    assert ingest_items(track_world)[0].unchanged


def test_incomplete_ids_never_count_and_a_complete_window_is_scorable(track_world):
    W.create(spec(track_world, [("w", CLIP, 0, 3, 1)]), blind_frac=0)
    W.prefill("hmatch", dets=dets(track_world))
    accept_all()
    path = W.marks_dir() / f"{CLIP}.jsonl"
    good = path.read_text()
    path.write_text(good.replace(', "track_id": 2', "", 1))  # one box loses its id
    _, items = ingest_items(track_world)
    assert (
        sum(
            json.loads(items[f"{CLIP}:{f}"].payload)["track"]["complete"]
            for f in range(4)
        )
        == 3
    )
    path.write_text(good)
    ingest_items(track_world)
    snap.bump("tracking", track_world.db, track_world.ds_root)
    dv = snap.load_version("tracking", None, track_world.ds_root)
    data = te.track_data(dv)  # raises on any item that breaks the contract
    [w] = data.matches["hmatch"]
    assert (w.window_id, w.clip, [len(f.gt) for f in w.frames]) == (
        "w",
        CLIP,
        [2, 2, 2, 2],
    )
    assert not any(is_track_item(r) for r in dv.select()) and not any(
        is_track_item(r) for r in dv.select("eval_all")
    )
    assert not any(is_track_item(r) for r in dv.select(panel="only"))
    assert (
        sum(is_track_item(r) for r in dv.select(splits.EVAL_HELDOUT, panel="include"))
        == 4
    )
    assert dv.manifest["counts"]["track_by_split"] == {splits.EVAL_HELDOUT: 4}


def test_window_frames_are_owned_by_the_track_dataset(track_world):
    W.create(spec(track_world, [("w", SHARED, 0, 2, 1)]), blind_frac=0)
    sidecar = W.marks_dir() / f"{SHARED}.jsonl"
    rows = [box(0, "player", x=0.2), box(9, "player")]  # frame 9 is outside the window
    rows[0]["track_id"] = 1
    rows.append(
        {"frame_index": 0, "bbox": None, "center": None, "tags": ["players_complete"]}
    )
    sidecar.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rep, items = ingest_items(track_world)
    assert rep.track_replaced_frames == 3 and rep.track_unsampled_frames == 1
    assert f"{SHARED}:9" not in items
    p = json.loads(items[f"{SHARED}:0"].payload)
    assert [(b["label"], b.get("track_id")) for b in p["boxes"]] == [
        ("player", 1)
    ] and p["track"]["complete"]
    assert p["checks"] == []
