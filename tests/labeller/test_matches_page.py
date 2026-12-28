"""/matches dashboard: page serves, API renders rows from a fake data tree (no Prefect, no real mounts)."""

from __future__ import annotations

import json
import threading
import time

from footy_track.inference.run_match import RunError
from footy_track.labeller import matches_routes, matches_status


def _build(root):
    fm = root / "full_matches"
    (fm / "work" / "locks").mkdir(parents=True)
    (fm / "work" / "pixeldrain").mkdir()
    (fm / "links").mkdir()
    done_mp4 = fm / "che.v.mun.full.mp4"
    done_mp4.write_bytes(b"x" * 10)
    post = "https://example.test/chelsea-vs-manchester-united-full-match-2026-27/"
    live = "https://example.test/tottenham-hotspur-vs-coventry-city-full-match-2026-27/"
    queued = "https://example.test/arsenal-vs-chelsea-full-match-2026-27/"
    recs = [
        {
            "post_url": post,
            "title": "Chelsea v Man Utd",
            "status": "done",
            "mp4": str(done_mp4),
            "size": 10,
        },
        {
            "post_url": live,
            "title": "Spurs v Cov",
            "host": "pixeldrain",
            "status": "downloading",
        },
    ]
    (fm / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    (fm / "links" / "l.jsonl").write_text(
        json.dumps({"post_url": queued, "title": "Arsenal v Chelsea"}) + "\n"
    )
    (fm / "work" / "locks" / "a.lock").write_text(
        json.dumps({"post_url": live, "host": "pixeldrain", "run_id": "run-123"})
    )
    (fm / "work" / "pixeldrain" / "tot.v.cov.full.rar.part").write_bytes(b"y" * 4096)
    # an old-style match with segments + detections
    (root / "arsenal_x" / "original_video").mkdir(parents=True)
    (root / "arsenal_x" / "original_video" / "x.mp4").write_bytes(b"v")
    (root / "clips").mkdir()
    for i in range(3):
        (root / "clips" / f"arsenal_x_seg00{i}.mp4").write_bytes(b"c")
    (root / "machine_labels").mkdir()
    (root / "machine_labels" / "arsenal_x_seg000.jsonl").write_text("{}\n")


def test_matches_page_and_api(client, tmp_path, monkeypatch):
    _build(tmp_path)
    monkeypatch.setenv("FOOTY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FOOTY_INFER_UPSTREAM", "http://127.0.0.1:9")
    monkeypatch.setenv("FOOTY_INFER_FALLBACK", "off")
    monkeypatch.setenv(
        "MATCHES_PREFECT_API", "http://127.0.0.1:9/api"
    )  # unreachable -> no links
    monkeypatch.setattr(matches_status, "_api_cache", {"t": 0.0, "runs": []})
    reg = tmp_path / "splits.json"
    reg.write_text(
        '{"arsenal_x": {"split": "train"},'
        ' "chelsea-vs-manchester-united-2026-27": {"split": "heldout"}}'
    )
    monkeypatch.setenv("FOOTY_MATCH_SPLITS", str(reg))
    from footy_track import match_splits

    match_splits.clear_cache()

    page = client.get("/matches")
    assert page.status_code == 200 and "Matches" in page.text
    assert "/matches" in client.get("/").text  # linked from the hub

    r = client.get("/api/matches?refresh=true")
    assert r.status_code == 200
    d = r.json()
    by = {m["key"]: m for m in d["matches"]}
    assert (
        by["chelsea-vs-manchester-united-2026-27"]["stages"]["download"]["state"]
        == "done"
    )
    live = by["tottenham-hotspur-vs-coventry-city-2026-27"]["stages"]["download"]
    assert (
        live["state"] == "running"
        and "4 KB" in live["text"]
        and live["run_id"] == "run-123"
    )
    assert live["link"].endswith("/runs/flow-run/run-123")
    assert by["arsenal-vs-chelsea-2026-27"]["stages"]["download"]["state"] == "queued"
    x = by["arsenal_x"]["stages"]
    assert x["download"]["state"] == "done"
    assert x["segments"]["text"] == "3 segments"
    assert x["detection"]["state"] == "none"  # only the store counts, not loose files
    assert x["projection"]["state"] == "none"
    assert by["arsenal_x"]["split"] == "train"
    assert by["chelsea-vs-manchester-united-2026-27"]["split"] == "heldout"
    assert by["arsenal-vs-chelsea-2026-27"]["split"] == "unassigned"
    assert (
        d["matches"][0]["stages"]["download"]["state"] == "running"
    )  # active rows first


def test_matches_api_split_unknown_when_register_missing(client, tmp_path, monkeypatch):
    _build(tmp_path)
    monkeypatch.setenv("FOOTY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FOOTY_INFER_UPSTREAM", "http://127.0.0.1:9")
    monkeypatch.setenv("FOOTY_INFER_FALLBACK", "off")
    monkeypatch.setenv("MATCHES_PREFECT_API", "http://127.0.0.1:9/api")
    monkeypatch.setattr(matches_status, "_api_cache", {"t": 0.0, "runs": []})
    monkeypatch.setenv("FOOTY_MATCH_SPLITS", str(tmp_path / "absent.json"))
    monkeypatch.delenv("FOOTY_MATCH_SPLITS_ALLOW_SEED")
    from footy_track import match_splits

    match_splits.clear_cache()
    r = client.get("/api/matches?refresh=true")
    assert r.status_code == 200
    assert {m["split"] for m in r.json()["matches"]} == {"unknown"}


def _seg_run(rid, state, match, name=""):
    return {
        "id": rid,
        "state": state,
        "state_name": name or state.title(),
        "params": {"match": match, "source": "/x.mp4"},
        "flow": "match-segment",
    }


_n = iter(range(1000))


def _seg_cells(tmp_path, monkeypatch, runs):
    tmp_path = tmp_path / f"case{next(_n)}"
    tmp_path.mkdir()
    _build(tmp_path)
    monkeypatch.setenv("FOOTY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FOOTY_INFER_UPSTREAM", "http://127.0.0.1:9")
    monkeypatch.setenv("FOOTY_INFER_FALLBACK", "off")
    monkeypatch.setenv("MATCHES_PREFECT_API", "http://127.0.0.1:9/api")
    monkeypatch.setattr(
        matches_status, "_api_cache", {"t": 9e12, "runs": runs}
    )  # fresh cache -> no network
    monkeypatch.setattr(matches_status, "_cache", {"t": 0.0, "data": None})
    d = matches_status.get_status(force=True)
    return {m["key"]: m for m in d["matches"]}


def test_segments_cell_queued_running_failed(tmp_path, monkeypatch):
    k = "arsenal-vs-chelsea-2026-27"
    cases = [
        ([_seg_run("q1", "SCHEDULED", k, "Scheduled")], "queued", "q1"),
        ([_seg_run("q1", "SCHEDULED", k, "Late")], "queued", "q1"),
        ([_seg_run("p1", "PENDING", k)], "queued", "p1"),
        ([_seg_run("r1", "RUNNING", k)], "running", "r1"),
        ([_seg_run("f1", "FAILED", k)], "failed", "f1"),
        # newest first: the queued retry beats the older failure
        ([_seg_run("q2", "SCHEDULED", k), _seg_run("f1", "FAILED", k)], "queued", "q2"),
    ]
    for runs, state, rid in cases:
        by = _seg_cells(tmp_path, monkeypatch, runs)
        seg = by[k]["stages"]["segments"]
        assert (seg["state"], seg["run_id"]) == (state, rid), runs
        assert seg["link"].endswith("/runs/flow-run/" + rid)


def test_segments_cell_other_match_ignored_and_download_unaffected(
    tmp_path, monkeypatch
):
    k = "arsenal-vs-chelsea-2026-27"
    runs = [_seg_run("q1", "SCHEDULED", "someone-else-2026-27")]
    by = _seg_cells(tmp_path, monkeypatch, runs)
    assert by[k]["stages"]["segments"]["state"] == "none"
    # a segment run for the key must not become the download run link
    live = "tottenham-hotspur-vs-coventry-city-2026-27"
    runs = [_seg_run("q1", "SCHEDULED", live)]
    by = _seg_cells(tmp_path, monkeypatch, runs)
    assert by[live]["stages"]["download"]["run_id"] == "run-123"  # from the lock
    assert by[live]["stages"]["segments"]["state"] == "queued"
    done = "chelsea-vs-manchester-united-2026-27"
    by = _seg_cells(tmp_path, monkeypatch, [_seg_run("q1", "SCHEDULED", done)])
    assert by[done]["stages"]["download"]["run_id"] is None


def test_segments_exist_link_completing_run(tmp_path, monkeypatch):
    runs = [
        _seg_run("new", "SCHEDULED", "arsenal_x"),
        _seg_run("done", "COMPLETED", "arsenal_x"),
        _seg_run("old", "FAILED", "arsenal_x"),
    ]
    by = _seg_cells(tmp_path, monkeypatch, runs)
    seg = by["arsenal_x"]["stages"]["segments"]
    assert seg["state"] == "done" and seg["run_id"] == "done"


def test_find_run_ignores_segment_runs():
    runs = [
        _seg_run("s", "SCHEDULED", "k"),
        {"id": "d", "state": "COMPLETED", "params": {"match": "k"}},
    ]
    assert matches_status._find_run(runs, match="k") == "d"


def _store_run(root, run_id, key, tables, n_clips, **extra):
    d = root / "feature_store" / "inference" / run_id
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "match_key": key,
                "tables": dict.fromkeys(tables, 1),
                "clips": [{}] * n_clips,
                **extra,
            }
        )
    )


def _cells(tmp_path, monkeypatch, jobs=None):
    monkeypatch.setenv("FOOTY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MATCHES_PREFECT_API", "http://127.0.0.1:9/api")
    monkeypatch.setattr(matches_status, "_api_cache", {"t": 9e12, "runs": []})
    monkeypatch.setattr(matches_status, "_live_jobs", lambda: (jobs or {}, True))
    monkeypatch.setattr(matches_status, "_cache", {"t": 0.0, "data": None})
    return {m["key"]: m for m in matches_status.get_status(force=True)["matches"]}


def test_stages_come_from_the_store_and_live_jobs(tmp_path, monkeypatch):
    _build(tmp_path)  # arsenal_x: 3 segments, one loose machine_labels file
    _store_run(tmp_path, "web_abc", "arsenal_x", ["detections", "tracklets"], 3,
               source="web_job", model_id="m1")
    _store_run(tmp_path, "batch_old", "arsenal_x", ["match_calibration"], 2)
    (tmp_path / "only_store").mkdir()
    _store_run(tmp_path, "batch_s", "only_store", ["detections"], 1)

    by = _cells(tmp_path, monkeypatch)
    x = by["arsenal_x"]["stages"]
    assert x["detection"]["state"] == "done" and x["detection"]["text"] == "3/3 clips - m1"
    assert x["detection"]["job"] == "/infer/jobs/abc"
    assert x["tracking"]["state"] == "done"
    assert x["calibration"]["state"] == "partial"
    assert x["projection"]["state"] == "none"
    # no segments here, so the total is unknown: shown as a count
    assert by["only_store"]["stages"]["detection"]["text"].startswith("1 clips")

    job = {
        "id": "j1",
        "status": "running",
        "stages": {
            "track": {"clips_done": 1, "clips_total": 3},
            "calibrate": {"clips_done": 0, "clips_total": 3},
        },
    }
    m = _cells(tmp_path, monkeypatch, {"arsenal_x": job})["arsenal_x"]
    assert m["busy"]
    assert m["stages"]["detection"]["state"] == "running"
    assert m["stages"]["detection"]["text"] == "1/3 clips"
    assert m["stages"]["calibration"]["state"] == "queued"


def _wait(client, key, state):
    for _ in range(200):
        row = next(
            m for m in client.get("/api/matches").json()["matches"] if m["key"] == key
        )
        if (row["start"] or {}).get("state") == state:
            return row
        time.sleep(0.02)
    raise AssertionError(f"{key} never {state}: {row['start']}")


def test_run_button_starts_in_the_background_and_shows_failures(
    client, tmp_path, monkeypatch
):
    (tmp_path / "m1").mkdir()
    _store_run(tmp_path, "batch_a", "m1", ["detections"], 1)
    monkeypatch.setattr(matches_routes, "match_source", lambda key, root: object())
    monkeypatch.setattr(matches_status, "_live_jobs", lambda: ({}, True))
    monkeypatch.setattr(matches_status, "_api_cache", {"t": 9e12, "runs": []})
    monkeypatch.setattr(matches_status, "_cache", {"t": 0.0, "data": None})
    monkeypatch.setattr(matches_routes, "_starting", {})
    monkeypatch.setenv("FOOTY_DATA_DIR", str(tmp_path))
    release = threading.Event()

    def slow_refusal(key, **kw):
        release.wait(5)
        raise RunError("the desktop is off")

    monkeypatch.setattr(matches_routes, "run_match", slow_refusal)
    assert client.post("/api/matches/m1/run").status_code == 202
    _wait(client, "m1", "starting")
    assert client.post("/api/matches/m1/run").status_code == 409  # not twice
    release.set()
    assert _wait(client, "m1", "failed")["start"]["error"] == "the desktop is off"


def test_run_refuses_a_match_without_segments(client, tmp_path, monkeypatch):
    monkeypatch.setenv("FOOTY_DATA_DIR", str(tmp_path))
    assert client.post("/api/matches/nothing/run").status_code == 409


def test_a_frame_limited_run_is_not_done(tmp_path, monkeypatch):
    _build(tmp_path)
    _store_run(tmp_path, "web_s", "arsenal_x", ["detections"], 3,
               config={"options": {"max_frames": 100}})
    cell = _cells(tmp_path, monkeypatch)["arsenal_x"]["stages"]["detection"]
    assert cell["state"] == "partial" and "sample" in cell["text"]


def test_download_archived_to_s3_is_done_not_failed(tmp_path):
    fm = tmp_path / "full_matches"
    fm.mkdir()
    rec = {"status": "done", "size": 10}
    recs = [
        {**rec, "post_url": "https://x.test/a-vs-b-full-match-2026-27/", "mp4": str(fm / "a.mp4"),
         "archived": {"uri": "s3://b/a.mp4", "size": 10}},
        {**rec, "post_url": "https://x.test/c-vs-d-full-match-2026-27/", "mp4": str(fm / "c.mp4")},
    ]
    (fm / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    rows = {r["key"]: r["stages"]["download"] for r in matches_status._download_rows(fm, [])}
    archived, missing = rows["a-vs-b-2026-27"], rows["c-vs-d-2026-27"]
    assert archived["state"] == "done" and "archived to S3" in archived["text"]
    assert missing["state"] == "failed" and "mp4 missing" in missing["text"]
