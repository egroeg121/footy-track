"""``track_label``: window-scoped track ids survive every sidecar writer (LAB-1521), the job (LAB-1523), the page's
API (LAB-1524..1525) and its window operations under node (LAB-1527..1529)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pytest

from footy_track.labeller import jobs, server, track_gt
from footy_track.labeller.session import boxes_from_payload, boxes_payload

OPS = Path(__file__).resolve().parents[2] / "src/footy_track/labeller/web/track_ops.js"
CLIP = "match_a_seg001"
DS = "nottinghamforest"


@pytest.fixture(autouse=True)
def _jobs_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("FOOTY_LABELLING_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("FOOTY_FEATURE_STORE", str(tmp_path / "absent.duckdb"))


def _line(frame, label, x=0.1, prov="yolo", tid=None, markers=()):
    rec = {"frame_index": frame, "bbox": {"x": x, "y": 0.2, "w": 0.1, "h": 0.2},
           "center": {"x": x + 0.05, "y": 0.3}, "tags": [label, prov, *markers]}  # fmt: skip
    if tid is not None:
        rec["track_id"] = tid
    return json.dumps(rec)


def _video(path: Path, frames=12):
    cv2 = pytest.importorskip("cv2")
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 36))
    for i in range(frames):
        out.write(np.full((36, 64, 3), i * 20, np.uint8))
    out.release()


@pytest.fixture
def clip(two):
    _video(two[DS] / "clips" / f"{CLIP}.mp4")
    sidecar = two[DS] / "marks" / f"{CLIP}.jsonl"
    rows = [_line(f, "player", 0.1, tid=1, markers=("prefill:lap",)) for f in (0, 2, 4)]
    rows += [
        _line(f, "referee", 0.6, tid=2, markers=("prefill:lap",)) for f in (0, 2, 4)
    ]
    rows.append(_line(0, "ball", 0.4, prov="labeller"))
    sidecar.write_text("".join(f"{r}\n" for r in rows))
    return sidecar


def _records(path):
    return [json.loads(ln) for ln in path.read_text().splitlines()]


def _ids(path, frame=None):
    return sorted(
        r["track_id"]
        for r in _records(path)
        if "track_id" in r and (frame is None or r["frame_index"] == frame)
    )


def _item(window="w1", start=0, end=4, step=2):
    return {"clip": CLIP, "frame_start": start, "frame_end": end, "step": step,
            "sampling": {"window_id": window, "player_prefill": "shown"}}  # fmt: skip


def _submit(web, items=None):
    body = {
        "title": "Track ids",
        "kind": "track_label",
        "dataset": DS,
        "items": items or [_item()],
    }
    return web.post("/api/jobs", json=body)


@pytest.fixture
def job(web, clip):
    r = _submit(web)
    assert r.status_code in (200, 201), r.text
    return r.json()["id"]


def _window(web, job, item=0):
    r = web.get(f"/api/track_label/{job}/window/{item}")
    assert r.status_code == 200, r.text
    return r.json()


def _accepted(state):
    for b in state["boxes"]:
        b["provenance"] = "labeller"
    state["complete"] = True
    return state


def _save(web, job, view, frames):
    return web.post(
        f"/api/track_label/{job}/window/0", json={"rev": view["rev"], "frames": frames}
    )


# ---- sidecar round trip -------------------------------------------------------------------------


def test_ids_survive_the_labellers_session_and_other_edits(two, clip, web):
    sess = server.Session(DS)
    sess.load(str(two[DS] / "clips" / f"{CLIP}.mp4"))
    assert sorted(b.track_id for b in sess.get_frame(2)) == [1, 2]
    # a rebuilt box with unchanged geometry keeps its id (the page echoes them, other callers need not)
    sess.set_frame(2, [b.model_copy() for b in sess.get_frame(2)])
    sess.set_frame(
        3,
        boxes_from_payload(
            [{"label": "ball", "x": 0.4, "y": 0.4, "w": 0.01, "h": 0.01}], "labeller"
        ),
    )
    sess._do_flush()
    assert _ids(clip) == [1, 1, 1, 2, 2, 2]
    assert not [r for r in _records(clip) if r["tags"][0] == "ball" and "track_id" in r]
    assert [p.get("track_id") for p in boxes_payload(sess.get_frame(4))] == [1, 2]


def test_a_plain_box_has_no_track_id_key(two, clip):
    [box] = boxes_from_payload(
        [{"label": "player", "x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1}], "labeller"
    )
    assert "track_id" not in boxes_payload([box])[0]
    [ball] = boxes_from_payload(
        [{"label": "ball", "x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1, "track_id": 3}],
        "labeller",
    )
    assert "track_id" not in boxes_payload([ball])[0]


def test_review_correct_keeps_the_id(two, clip, web):
    r = web.post(
        f"/review/correct?dataset={DS}",
        json={"clip": CLIP, "frame_index": 2, "box_index": 0, "label": "player",
              "bbox": {"x": 0.2, "y": 0.2, "w": 0.1, "h": 0.2}},
    )  # fmt: skip
    assert r.json()["ok"], r.text
    assert _ids(clip, 2) == [1, 2]


# ---- shared definition ---------------------------------------------------------------------------


def test_done_needs_confirmed_boxes_with_distinct_ids():
    box = {"label": "player", "x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1, "track_id": 1, "provenance": "labeller",
           "markers": []}  # fmt: skip
    state = {
        "boxes": [box, {**box, "x": 0.5, "track_id": 2}],
        "complete": True,
        "not_broadcast": False,
    }
    assert track_gt.frame_done(state)
    for bad in ({"track_id": 1}, {"track_id": None}, {"provenance": "yolo"}):
        assert not track_gt.frame_done(
            {**state, "boxes": [box, {**box, "x": 0.5, "track_id": 2, **bad}]}
        )
    ignore = {**box, "label": "coach", "track_id": None}
    assert track_gt.frame_done({**state, "boxes": [box, ignore]})
    assert track_gt.frame_done({"boxes": [], "complete": False, "not_broadcast": True})
    assert not track_gt.frame_done(None)


# ---- jobs ----------------------------------------------------------------------------------------


def test_job_validation(web, clip):
    no_id = {k: v for k, v in _item().items() if k != "sampling"}
    assert _submit(web, [no_id]).status_code == 422
    assert "used twice" in _submit(web, [_item("a", 0, 2), _item("a", 6, 8)]).text
    assert "shares frames" in _submit(web, [_item("a", 0, 4), _item("b", 4, 8)]).text
    assert (
        "at most" in _submit(web, [_item("a", 0, jobs.MAX_WINDOW_FRAMES + 1, 1)]).text
    )


def test_job_progress_results_and_link(web, clip, job):
    j = web.get(f"/api/jobs/{job}").json()
    assert (
        urlparse(j["url"]).path == "/track_label"
        and j["progress"]["done"] == 0
        and j["progress"]["total"] == 3
    )
    view = _window(web, job)
    assert _save(web, job, view, {"2": _accepted(view["data"]["2"])}).status_code == 200
    j = web.get(f"/api/jobs/{job}").json()
    assert j["progress"]["done"] == 1
    rows = web.get(f"/api/jobs/{job}/results").json()["labels"]
    assert [r["row_type"] for r in rows if r["frame_index"] == 2] == [
        "frame",
        "box",
        "box",
    ]
    assert {
        r["track_id"] for r in rows if r["frame_index"] == 2 and r["row_type"] == "box"
    } == {1, 2}
    frames = web.get(f"/api/jobs/{job}/frames").json()
    assert [(f["frame"], f["done"]) for f in frames["frames"]] == [
        (0, False),
        (2, True),
        (4, False),
    ]


# ---- page API ------------------------------------------------------------------------------------


def test_window_read_save_and_untouched_lines(web, clip, job):
    assert web.get("/track_label").status_code == 200
    assert web.get("/static/track_ops.js").status_code == 200
    over = web.get(f"/api/track_label/{job}").json()
    assert over["windows"] == [
        {"item": 0, "window_id": "w1", "clip": CLIP, "n_frames": 3, "done": 0}
    ]
    view = _window(web, job)
    assert view["frames"] == [0, 2, 4] and view["prefill"] == "shown"
    assert [b["track_id"] for b in view["data"]["0"]["boxes"]] == [1, 2]
    before = clip.read_text().splitlines()
    state = _accepted(view["data"]["0"])
    state["boxes"][0]["track_id"], state["boxes"][1]["track_id"] = 2, 1
    r = _save(web, job, view, {"0": state})
    assert r.status_code == 200 and r.json()["done"] == {
        "0": True,
        "2": False,
        "4": False,
    }
    after = clip.read_text().splitlines()
    ball = [ln for ln in before if '"ball"' in ln]
    assert [ln for ln in after if '"ball"' in ln] == ball
    assert [ln for ln in after if '"frame_index": 2' in ln] == [
        ln for ln in before if '"frame_index": 2' in ln
    ]
    assert [(b["label"], b["track_id"]) for b in _window(web, job)["data"]["0"]["boxes"]] == [
        ("player", 2), ("referee", 1)]  # fmt: skip
    img = web.get(f"/api/track_label/{job}/frame/0/2.jpg")
    assert img.status_code == 200 and img.content[:2] == b"\xff\xd8"
    assert (
        web.get(f"/api/track_label/{job}/frame/0/3.jpg").status_code == 404
    )  # between strides


def test_save_refuses_stale_rev_foreign_frames_and_bad_boxes(web, clip, job):
    view = _window(web, job)
    good = clip.read_text()
    state = _accepted(view["data"]["0"])
    assert _save(web, job, {"rev": "nope"}, {"0": state}).status_code == 409
    assert _save(web, job, view, {"1": state}).status_code == 422
    for bad in (
        {"label": "ball"},
        {"x": 1.5},
        {"w": 0},
        {"track_id": 0},
        {"provenance": "x"},
        {"markers": ["nope"]},
    ):
        broken = {**state, "boxes": [{**state["boxes"][0], **bad}]}
        assert _save(web, job, view, {"0": broken}).status_code == 422, bad
    assert clip.read_text() == good
    clip.write_text(
        good + _line(4, "player", 0.8, tid=7) + "\n"
    )  # somebody else wrote this window
    assert _save(web, job, view, {"0": state}).status_code == 409


def test_a_frame_with_duplicate_ids_is_saved_but_not_done(web, clip, job):
    view = _window(web, job)
    state = _accepted(view["data"]["0"])
    state["boxes"][1]["track_id"] = 1
    r = _save(web, job, view, {"0": state})
    assert r.status_code == 200 and r.json()["done"]["0"] is False


def test_an_open_labeller_session_is_flushed_and_reloaded(two, web, clip, job):
    sess = server._SESSIONS[DS] = server.Session(DS)
    sess.load(str(two[DS] / "clips" / f"{CLIP}.mp4"))
    sess.set_frame(
        6,
        boxes_from_payload(
            [{"label": "ball", "x": 0.4, "y": 0.4, "w": 0.01, "h": 0.01}], "labeller"
        ),
    )
    sess.schedule_flush()
    view = _window(web, job)  # the pending ball edit is on disk first
    assert [r for r in _records(clip) if r["frame_index"] == 6]
    state = _accepted(view["data"]["0"])
    state["boxes"][0]["track_id"] = 9
    assert _save(web, job, view, {"0": state}).status_code == 200
    assert sorted(
        b.track_id for b in sess.get_frame(0) if getattr(b, "track_id", None)
    ) == [2, 9]
    sess._do_flush()  # a later flush of the session does not undo the page's save
    assert _ids(clip, 0) == [2, 9] and [
        r for r in _records(clip) if r["frame_index"] == 6
    ]


def test_other_job_kinds_are_refused(web, clip):
    body = {
        "title": "t",
        "kind": "player_label",
        "dataset": DS,
        "items": [{"clip": CLIP, "frame": 0}],
    }
    other = web.post("/api/jobs", json=body).json()["id"]
    assert web.get(f"/api/track_label/{other}").status_code == 422


# ---- window operations (node) --------------------------------------------------------------------

CHECK = r"""
const assert = require("assert");
const T = require(process.argv[2]);
const box = (id, x, extra) => Object.assign({label: "player", x, y: 0.2, w: 0.1, h: 0.2, track_id: id,
  provenance: "yolo", markers: ["prefill:lap"]}, extra);
const make = (...rows) => ({frames: rows.map((_, i) => i * 2),
  data: Object.fromEntries(rows.map((r, i) => [i * 2, {boxes: r, complete: false, not_broadcast: false}]))});
const ids = (w) => w.frames.map((f) => w.data[f].boxes.map((b) => b.track_id));
const two = () => make([box(1, .1), box(2, .5)], [box(1, .12), box(2, .52)], [box(1, .14), box(2, .54)]);

let w = two();
T.assignId(w, 2, w.data[2].boxes[0], 2, true);                 // swap from here on
assert.deepEqual(ids(w), [[1, 2], [2, 1], [2, 1]]);
w = two();
T.assignId(w, 2, w.data[2].boxes[0], 2, false);                // this frame only
assert.deepEqual(ids(w), [[1, 2], [2, 1], [1, 2]]);
w = two();
T.assignId(w, 2, w.data[2].boxes[0], 7, true);                 // a free id: renamed onward
assert.deepEqual(ids(w), [[1, 2], [7, 2], [7, 2]]);

w = make([box(1, .1)], [box(3, .1)]);
assert.deepEqual(T.merge(w, 3, 1), {});
assert.deepEqual(ids(w), [[1], [1]]);
w = two();
assert.ok(T.merge(w, 2, 1).error);
assert.deepEqual(ids(w), ids(two()));
assert.equal(T.split(w, 1, 2), 3);
assert.deepEqual(ids(w), [[1, 2], [3, 2], [3, 2]]);
T.deleteTrack(w, 2, 4);
assert.deepEqual(ids(w), [[1, 2], [3, 2], [3]]);

// accept: proposals become human boxes that remember they were proposals; an edit forgets
const b = box(1, .1);
T.confirmBox(b);
assert.ok(T.confirmed(b) && b.markers.includes("accepted_suggestion") && b.markers.includes("prefill:lap"));
T.editBox(b);
assert.deepEqual(b.markers, []);

// problems / done mirror track_gt
const s = {boxes: [box(1, .1, {provenance: "labeller"}), box(1, .5, {provenance: "labeller"})], complete: true};
assert.deepEqual(T.problems(s), ["id 1 used twice"]);
assert.ok(!T.done(s));
assert.ok(T.done({boxes: [], complete: false, not_broadcast: true}));

// interpolation: linear by video frame number, unconfirmed, redone when a keyframe moves
const key = (x) => box(4, x, {provenance: "labeller", markers: []});
w = make([key(.1)], [], [], [key(.4)]);
assert.equal(T.interpolate(w, 4, 2).filled, 2);
assert.ok(Math.abs(w.data[2].boxes[0].x - .2) < 1e-9 && Math.abs(w.data[4].boxes[0].x - .3) < 1e-9);
assert.deepEqual(w.data[2].boxes[0].markers, ["interpolated"]);
assert.ok(!T.confirmed(w.data[2].boxes[0]));
w.data[6].boxes[0].x = .7;
assert.equal(T.interpolate(w, 4, 2).filled, 2);
assert.ok(Math.abs(w.data[2].boxes[0].x - .3) < 1e-9 && w.data[2].boxes.length === 1);
assert.ok(T.interpolate(make([key(.1)], []), 4, 2).error);

// new boxes take the id of the box they overlap on the nearest frame, if it is free here
w = make([box(1, .1), box(2, .5)], [box(2, .5)]);
assert.equal(T.carryId(w, 2, {x: .11, y: .2, w: .1, h: .2}), 1);
assert.equal(T.carryId(w, 2, {x: .8, y: .2, w: .1, h: .2}), 3);
assert.equal(T.carryId(w, 2, {x: .5, y: .2, w: .1, h: .2}), 3);   // id 2 already on the frame
assert.equal(T.copyPrevious(w, 2), 1);
assert.deepEqual(ids(w)[1], [2, 1]);
assert.deepEqual(w.data[2].boxes[1].markers, ["copied"]);

w = make([box(1, .1), box(2, .5)], [box(1, .1), box(5, .8)]);
assert.deepEqual(T.changes(w, 2), {missing: [2], fresh: [5]});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_window_operations_under_node(tmp_path):
    f = tmp_path / "check.js"
    f.write_text(CHECK)
    r = subprocess.run(
        ["node", str(f), str(OPS)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert r.returncode == 0, r.stderr
