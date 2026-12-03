"""The blind control of panel player labelling (``ball_eval.player_regime``)."""

from __future__ import annotations

import json

from footy_track.ball_eval import panel as P
from footy_track.ball_eval import panel_players as PP
from footy_track.ball_eval import player_regime as R

from .test_panel import HELD, build, fd  # noqa: F401  (fd is a fixture)
from .test_panel_players import BALL, _b, _l


def setup(fd, tmp_path):  # noqa: F811
    doc = build(fd)
    P.write_panel(doc, root=fd)
    marks, clips = tmp_path / "marks", tmp_path / "clips"
    marks.mkdir(), clips.mkdir()
    for c in {w["clip"] for w in doc["windows"]}:
        (marks / f"{c}.jsonl").write_text(BALL + "\n")
        (clips / f"{c}.mp4").write_bytes(b"x")
    return doc, marks, clips


def prefill(fd, marks, clips, **kw):  # noqa: F811
    seen: set = set()

    def detect(clip, video, frames):
        seen.update((clip, f) for f in frames)
        return {f: [_b()] for f in frames}

    rep = PP.prefill_match(HELD, marks_dir=marks, clips_dir=clips, detect=detect, root=fd, log=lambda *_: None, **kw)
    return rep, seen


def test_blind_windows_get_no_boxes_and_the_draw_is_stored_once(fd, tmp_path):  # noqa: F811
    doc, marks, clips = setup(fd, tmp_path)
    rep, seen = prefill(fd, marks, clips)
    regimes = R.window_regimes(HELD, root=fd)
    blind = {w for w, r in regimes.items() if r == "blind"}
    assert set(regimes) == {w["window_id"] for w in doc["windows"]}
    assert len(blind) == round(R.BLIND_FRAC * len(doc["windows"])) > 0
    assert blind == R.draw(doc) == set(rep["blind_windows"])  # seeded: reproducible
    blind_frames = {(w["clip"], f) for w in doc["windows"] if w["window_id"] in blind for f in w["frames"]}
    assert not seen & blind_frames and rep["frames"] == doc["n_frames"] - len(blind_frames)
    for clip, frame in blind_frames:
        rows = [json.loads(x) for x in (marks / f"{clip}.jsonl").read_text().splitlines()]
        assert not any(r["frame_index"] == frame and "prefill:rtdetr" in r["tags"] for r in rows)
    before = R.record_path(HELD, root=fd).read_bytes()
    prefill(fd, marks, clips, blind_frac=0.9)  # a rerun never redraws
    assert R.record_path(HELD, root=fd).read_bytes() == before
    assert list(P.list_panels(root=fd)) == [HELD]  # the record is not mistaken for a panel


def test_a_match_prefilled_before_the_control_is_all_shown(fd, tmp_path):  # noqa: F811
    doc, marks, clips = setup(fd, tmp_path)
    w = doc["windows"][0]
    path = marks / f"{w['clip']}.jsonl"
    path.write_text(path.read_text() + _l(w["frames"][0], ["player", "labeller", "accepted_suggestion"]) + "\n")
    rec = R.ensure(doc, marks, root=fd)
    assert rec["prefilled_before_control"] and set(rec["windows"].values()) == {"shown"}


def test_a_window_with_machine_boxes_is_never_recorded_blind(fd, tmp_path):  # noqa: F811
    doc, marks, _ = setup(fd, tmp_path)
    for w in doc["windows"]:
        path = marks / f"{w['clip']}.jsonl"
        path.write_text(path.read_text() + _l(w["frames"][0], ["player", "yolo"]) + "\n")
    rec = R.ensure(doc, marks, root=fd, blind_frac=1.0)
    assert not rec["prefilled_before_control"] and set(rec["windows"].values()) == {"shown"}


def test_job_items_carry_the_regime_separately_from_the_ball_flag(fd, tmp_path):  # noqa: F811
    doc, marks, _ = setup(fd, tmp_path)
    regimes = R.ensure(doc, marks, root=fd)["windows"]
    body = PP.job_body(doc, regimes=regimes)
    got = {i["sampling"]["window_id"]: i["sampling"]["player_prefill"] for i in body["items"]}
    assert got == regimes and all("suggest" not in i["sampling"] for i in body["items"])
    assert "blind control" in body["why"] and "blind control" not in PP.job_body(doc)["why"]


def test_job_command_refuses_a_match_without_a_stored_draw(fd, tmp_path, monkeypatch, capsys):  # noqa: F811
    doc, marks, clips = setup(fd, tmp_path)
    monkeypatch.setattr(PP, "_dataset_dirs", lambda name: (marks, clips))
    assert PP.main(["job", "--match", HELD, "--root", str(fd)]) == 1
    assert "prefill" in capsys.readouterr().err
