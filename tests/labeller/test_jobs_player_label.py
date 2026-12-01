"""``player_label`` labelling jobs: frames open in the DEFAULT labeller (/labeller?job=), every proposed player box is
drawn dotted, done = the ``players_complete`` marker, results tell untouched proposals from accepted / edited boxes,
and the "needs marking" selection."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from footy_track.feature_store import FeatureStore
from footy_track.feature_store.schema import (
    ClsGroup,
    FrameLabelStateRow,
    LabelMethod,
    LabelState,
)
from footy_track.labeller import datasets, jobs, player_label_select

CLIP = "arsenal_nottinghamforest_seg003"
INDEX_HTML = (
    Path(__file__).resolve().parents[2] / "src/footy_track/labeller/web/index.html"
)


@pytest.fixture(autouse=True)
def _no_store(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "FOOTY_FEATURE_STORE", str(tmp_path / "absent.duckdb")
    )  # no feature store: sidecar only


def _box(frame, *tags, x=0.5):
    return json.dumps(
        {
            "frame_index": frame,
            "bbox": {"x": x, "y": 0.4, "w": 0.05, "h": 0.1},
            "center": {"x": x, "y": 0.45},
            "tags": list(tags),
        }
    )


def _marker(frame):
    return json.dumps(
        {
            "frame_index": frame,
            "bbox": None,
            "center": None,
            "tags": ["players_complete"],
        }
    )


def _sidecar(two, rows, clip=CLIP, video=True):
    (two["nottinghamforest"] / "marks" / f"{clip}.jsonl").write_text(
        "\n".join(rows) + "\n"
    )
    if video:  # the labeller can only open clips whose video is in clips_dir
        (two["nottinghamforest"] / "clips" / f"{clip}.mp4").touch()


def _submit(web, frames=(10, 20, 30, 40), **over):
    body = {
        "title": "Player boxes", "kind": "player_label", "dataset": "nottinghamforest",
        "items": [{"clip": CLIP, "frame": f} for f in frames], **over,
    }  # fmt: skip
    return web.post("/api/jobs", json=body)


def test_url_opens_the_default_labeller_in_job_mode_on_the_next_open_frame(web, two):
    _sidecar(two, [_box(10, "player", "yolo"), _marker(10), _box(20, "player", "yolo")])
    j = web.get(f"/api/jobs/{_submit(web).json()['id']}").json()
    u = urlparse(j["url"])
    q = parse_qs(u.query)
    assert u.path == "/labeller"
    assert (
        q["job"] == [j["id"]]
        and q["clip"] == [CLIP]
        and q["frame"] == ["20"]
        and q["dataset"] == ["nottinghamforest"]
    )


def test_done_is_the_players_complete_marker_and_frames_endpoint_agrees(web, two):
    _sidecar(
        two,
        [
            _box(10, "player", "yolo"),
            _marker(10),
            _box(20, "player", "yolo"),
            _box(30, "player", "labeller"),
        ],
    )
    j = _submit(web).json()
    doc = web.get(f"/api/jobs/{j['id']}/frames").json()
    assert doc["kind"] == "player_label"
    assert [(f["frame"], f["done"]) for f in doc["frames"]] == [
        (10, True),
        (20, False),
        (30, False),
        (40, False),
    ]
    assert [f["n_boxes"] for f in doc["frames"]] == [1, 1, 1, 0]
    prog = web.get(f"/api/jobs/{j['id']}").json()["progress"]
    assert (prog["done"], prog["total"]) == (1, 4) and prog["next"] == {
        "clip": CLIP,
        "frame": 20,
    }


def test_job_goes_done_when_every_frame_is_marked_complete(web, two):
    _sidecar(two, [_marker(10), _marker(20)])
    jid = _submit(web, frames=(10, 20)).json()["id"]
    assert web.get(f"/api/jobs/{jid}").json()["status"] == "done"


def test_results_separate_proposals_accepted_and_edited_boxes(web, two):
    _sidecar(
        two,
        [
            _box(10, "player", "yolo", x=0.1),  # untouched proposal
            _box(
                10, "player", "labeller", "accepted_suggestion", x=0.2
            ),  # accepted as-is
            _box(10, "referee", "labeller", x=0.3),  # moved / drawn by hand
            _box(
                10, "player", "vittrack", "human_checked", x=0.4
            ),  # machine box a human checked
            _box(
                10, "in_play_ball", "yolo", x=0.9
            ),  # not a player box: never in the results
            _marker(10),
            _box(
                20, "player", "yolo", x=0.1
            ),  # frame not done: its proposal is still reported
        ],
    )
    jid = _submit(web, frames=(10, 20)).json()["id"]
    res = web.get(f"/api/jobs/{jid}/results").json()
    boxes = [r for r in res["labels"] if r["row_type"] == "box"]
    assert [(r["frame_index"], r["label"], r["status"], r["frame_done"]) for r in boxes] == [
        (10, "player", "proposal", True), (10, "player", "accepted", True), (10, "referee", "edited", True),
        (10, "player", "accepted", True), (20, "player", "proposal", False),
    ]  # fmt: skip
    (fr,) = [r for r in res["labels"] if r["row_type"] == "frame"]
    assert fr["frame_index"] == 10 and fr["player_state"] == "complete"
    assert (fr["proposal"], fr["accepted"], fr["edited"], fr["n_boxes"]) == (1, 2, 1, 4)
    assert res["progress"]["done"] == 1 and res["stores"][0]["clip"] == CLIP


def test_window_items_are_accepted_too(web, two):
    jid = _submit(
        web, items=[{"clip": CLIP, "frame_start": 10, "frame_end": 30, "step": 10}]
    ).json()["id"]
    j = web.get(f"/api/jobs/{jid}").json()
    assert j["progress"]["total"] == 3


def test_existing_kinds_still_reject_player_label_only_things(web):
    cal = web.post(
        "/api/jobs",
        json={
            "title": "cal",
            "kind": "calibration",
            "dataset": "nottinghamforest",
            "items": [{"clip": CLIP, "frame": 1}],
        },
    ).json()
    assert "job=" not in cal["url"]
    assert web.get(f"/api/jobs/{cal['id']}/frames").status_code == 422


# ---- selection ----------------------------------------------------------------------------------------------


def test_spread_is_even_and_bounded():
    assert player_label_select.spread(list(range(100)), 4) == [12, 37, 62, 87]
    assert player_label_select.spread([1, 2, 3], 10) == [1, 2, 3]
    assert player_label_select.spread([1, 2, 3], 0) == []


def test_needs_marking_skips_complete_frames_and_boxless_frames(two):
    _sidecar(
        two,
        [
            _box(1, "player", "yolo"), _box(2, "player", "yolo"), _marker(2), _box(3, "in_play_ball", "yolo"),
            _box(4, "player", "yolo"), _box(4, "player", "yolo", x=0.6), _box(5, "player", "labeller"),
            _box(6, "player", "vittrack", "human_checked"),
        ],
    )  # fmt: skip
    ds = datasets.get("nottinghamforest")
    # 5 (human box only) and 6 (machine box already human_checked) have no untouched proposal: not picked
    assert player_label_select.needs_marking(ds, CLIP) == [1, 4]
    assert player_label_select.needs_marking(ds, CLIP, min_boxes=2) == [4]


def test_needs_marking_skips_frames_the_feature_store_holds_complete(
    two, tmp_path, monkeypatch
):
    db = tmp_path / "fs.duckdb"
    monkeypatch.setenv("FOOTY_FEATURE_STORE", str(db))
    with FeatureStore.open(db) as s:
        s.upsert_frame_label_states([FrameLabelStateRow(
            game_id=CLIP, frame_index=1, cls_group=ClsGroup.PLAYER, state=LabelState.COMPLETE,
            method=LabelMethod.HAND_FRAME, run_id="t", verified_by="t", verified_at=datetime(2026, 1, 1))])  # fmt: skip
    _sidecar(two, [_box(1, "player", "yolo"), _box(2, "player", "yolo")])
    assert player_label_select.needs_marking(
        datasets.get("nottinghamforest"), CLIP
    ) == [2]


def test_build_items_skips_clips_with_no_video(two):
    _sidecar(two, [_box(1, "player", "yolo")], clip="has_video")
    _sidecar(two, [_box(1, "player", "yolo")], clip="sidecar_only", video=False)
    assert player_label_select.build_items("nottinghamforest") == [{"clip": "has_video", "frame": 1}]
    assert player_label_select.build_items("nottinghamforest", clips=["sidecar_only"]) == []


def test_build_items_limit_spreads_over_clips_and_time(two):
    _sidecar(two, [_box(f, "player", "yolo") for f in range(0, 100)], clip="clip_a")
    _sidecar(two, [_box(f, "player", "yolo") for f in range(0, 6)], clip="clip_b")
    items = player_label_select.build_items("nottinghamforest", limit=10)
    assert len(items) == 10
    a = [i["frame"] for i in items if i["clip"] == "clip_a"]
    b = [i["frame"] for i in items if i["clip"] == "clip_b"]
    assert len(b) == 5 and len(a) == 5 and a == sorted(a) and a[-1] - a[0] > 50
    assert (
        player_label_select.build_items("nottinghamforest", clips=["nope"], limit=5)
        == []
    )


def test_cli_dry_run_prints_items(two, capsys):
    _sidecar(two, [_box(f, "player", "yolo") for f in range(5)])
    assert (
        player_label_select.main(
            ["--dataset", "nottinghamforest", "--limit", "2", "--dry-run"]
        )
        == 0
    )
    assert [i["clip"] for i in json.loads(capsys.readouterr().out)] == [CLIP, CLIP]


# ---- page contract (index.html) -------------------------------------------------------------------------------


def test_page_draws_all_proposals_dotted_and_promotes_on_touch():
    html = INDEX_HTML.read_text()
    assert 'job.kind === "player_label"' in html
    assert (
        "!JOB_ID || isPlayerJob() ||" in html
    )  # proposals are always shown in a player job (no hide toggle)
    assert "r.dash([0.1,6])" in html and 'r.lineCap("round")' in html  # dotted outline
    assert 'r.dash([]); r.lineCap("butt")' in html  # promoted box is solid again
    assert (
        'r.setAttr("markers", ["accepted_suggestion"])' in html
    )  # accepted-as-is audit marker
    assert (
        "playersCompleteFrames.has(viewFrame) || notBroadcastFrames.has(viewFrame)) jobDone.add" in html
    )  # done = players_complete


# ---- Player Check was removed: its old job files must still load ------------------------------------------------


def test_legacy_player_check_job_file_still_loads_lists_and_closes_but_cannot_be_submitted(
    web, two
):
    legacy = {
        "id": "j-legacy0000001", "title": "Player check (eval): old", "kind": "player_check", "dataset": "nottinghamforest",
        "status": "open", "priority": 2, "device": "laptop", "created": "2026-11-20T00:00:00Z", "rev": 0,
        "items": [{"clip": CLIP, "frame_start": 500, "frame_end": 540, "step": 10, "eval": True}],
    }  # fmt: skip
    jobs.jobs_dir().mkdir(parents=True, exist_ok=True)
    (jobs.jobs_dir() / "j-legacy0000001.json").write_text(json.dumps(legacy))
    got = web.get("/api/jobs/j-legacy0000001")
    assert (
        got.status_code == 200
        and got.json()["kind"] == "player_check"
        and got.json()["progress"]["supported"] is False
    )
    assert any(
        j["id"] == "j-legacy0000001" for j in web.get("/api/jobs").json()["jobs"]
    )
    assert web.get("/api/jobs/j-legacy0000001/results").status_code == 200
    assert web.get("/api/jobs/j-legacy0000001/frames").status_code == 422
    assert web.post("/api/jobs/j-legacy0000001/cancel").status_code == 200
    r = web.post(
        "/api/jobs",
        json={
            "title": "new",
            "kind": "player_check",
            "dataset": "nottinghamforest",
            "items": [{"clip": CLIP, "frame": 1}],
        },
    )
    assert r.status_code == 422


def test_player_check_routes_are_gone(web):
    assert web.get("/player-check").status_code == 404
    assert web.get("/player-check/queue", params={"clip": CLIP}).status_code == 404


def test_not_broadcast_frame_counts_as_done(web, two):
    nb = json.dumps({"frame_index": 20, "bbox": None, "center": None, "tags": ["not_broadcast"]})
    _sidecar(two, [_box(10, "player", "yolo"), _marker(10), nb, _box(30, "player", "yolo")])
    j = _submit(web).json()
    doc = web.get(f"/api/jobs/{j['id']}/frames").json()
    assert [(f["frame"], f["done"]) for f in doc["frames"]] == [(10, True), (20, True), (30, False), (40, False)]
    rows = web.get(f"/api/jobs/{j['id']}/results").json()["labels"]
    states = {r["frame_index"]: r["player_state"] for r in rows if r.get("row_type") == "frame"}
    assert states == {10: "complete", 20: "not_broadcast"}
    ds = datasets.get("nottinghamforest")
    assert 20 not in player_label_select.needs_marking(ds, CLIP)
