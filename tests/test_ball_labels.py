import json

from footy_track import ball_labels

CLIP = "everton-vs-chelsea-2026-27_seg001"
BOX = {"x": 0.25, "y": 0.5, "w": 0.01, "h": 0.01}
MOVED = {**BOX, "x": 0.4}


def _mark(root, frame=0, box=BOX):
    d = root / "ball_gt_marks"
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{CLIP}.jsonl").open("a") as fh:
        fh.write(json.dumps({"frame_index": frame, "bbox": box, "tags": ["in_play_ball", "labeller"]}) + "\n")


def _say(root, verdict, ts, *, card=1, source="list", box=BOX, **extra):
    d = root / "ball_gt_marks" / "ball_checks"
    d.mkdir(parents=True, exist_ok=True)
    rec = {"clip": CLIP, "frame_index": 0, "box_index": card, "source": source, "verdict": verdict, "bbox": box,
           "ts": ts, **extra}
    with (d / f"{CLIP}.jsonl").open("a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _frame(root):
    return ball_labels.read(root)[(CLIP, 0)]


def test_the_later_verdict_on_a_spot_wins_either_way(tmp_path):
    _say(tmp_path, "ball", 1, card=1)
    _say(tmp_path, "not_ball", 2, card=2)
    said = _frame(tmp_path)
    assert (said.balls, len(said.rejected)) == ([], 1)
    _say(tmp_path, "ball", 3, card=3)
    said = _frame(tmp_path)
    assert (len(said.balls), said.rejected) == (1, [])


def test_an_undone_card_says_nothing(tmp_path):
    _say(tmp_path, "ball", 1, card=1)
    _say(tmp_path, "not_ball", 2, card=2)
    _say(tmp_path, None, 3, card=2)
    assert len(_frame(tmp_path).balls) == 1


def test_a_candidate_rejection_never_removes_a_drawn_box(tmp_path):
    _mark(tmp_path)
    _say(tmp_path, "not_ball", 9, source="cand")
    assert (len(_frame(tmp_path).balls), _frame(tmp_path).rejected) == (1, [])
    _say(tmp_path, "not_ball", 10, card=2)
    assert _frame(tmp_path).balls == []


def test_a_correction_replaces_the_box_it_corrects(tmp_path):
    _mark(tmp_path)
    _say(tmp_path, "corrected", 5, corrected_bbox=MOVED)
    assert _frame(tmp_path).balls == [ball_labels.px(MOVED)]
