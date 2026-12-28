"""extract -> train -> tune -> score on four tiny synthetic shots, with a fake detector."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from footy_track.ball_eval.detection_replay import read_cache
from footy_track.ball_verifier import apply, extract, train, tune
from footy_track.ball_verifier.data import ranges
from footy_track.ball_verifier.model import Config, Net

N = 20
W, H = 1920, 1080


def _ball_x(t):
    return 600 + 25 * t


class FakeDetector:
    """Finds the white ball and always reports a confident 'boot' too."""

    names = {0: "in_play_ball"}

    def __init__(self, *_):
        pass

    def predict(self, frames, **_):
        out = []
        for im in frames:
            ys, xs = np.nonzero(im[400:600, :, 0] > 200)
            x, y = xs.mean(), ys.mean() + 400
            boxes = [[x - 8, y - 8, x + 8, y + 8], [292, 792, 308, 808]]
            xyxyn = torch.tensor(boxes) / torch.tensor([W, H, W, H])
            out.append(
                SimpleNamespace(
                    boxes=SimpleNamespace(xyxyn=xyxyn, conf=torch.tensor([0.4, 0.9]))
                )
            )
        return out


@pytest.fixture
def world(tmp_path, monkeypatch):
    import ultralytics

    monkeypatch.setattr(ultralytics, "RTDETR", FakeDetector)
    # no weight download in a test
    monkeypatch.setattr(train, "Net", lambda cfg, pretrained=False: Net(cfg))
    clips = tmp_path / "clips"
    clips.mkdir()
    gt = tmp_path / "root" / "gt"
    gt.mkdir(parents=True)
    manifest = {"clips": {}}
    for k in range(4):
        clip = f"match{k}_seg000"
        writer = cv2.VideoWriter(
            str(clips / f"{clip}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H)
        )
        frames, rows = {}, []
        for t in range(N):
            im = np.full((H, W, 3), 60, np.uint8)
            cv2.circle(im, (_ball_x(t), 500), 8, (255, 255, 255), -1)
            cv2.rectangle(im, (292, 792), (308, 808), (0, 200, 255), -1)
            writer.write(im)
            x, y = _ball_x(t) / W, 500 / H
            frames[str(t)] = {"ball": [[x, y]], "not_ball": [], "full": True}
            rows.append(
                {
                    "frame_index": t,
                    "center": {"x": x, "y": y},
                    "tags": ["in_play_ball", "labeller"],
                }
            )
        writer.release()
        (gt / f"{clip}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest["clips"][clip] = {
            "group": f"match{k}", "learn": True, "dense": k % 2 == 0, "frames": frames,
            "ranges": ranges(list(range(N)), 0),
        }  # fmt: skip
    return tmp_path, clips, manifest


@pytest.mark.slow
def test_pipeline_finds_the_moving_ball(world, monkeypatch):
    tmp, clips, manifest = world
    work, model = tmp / "work", tmp / "model"
    extract.extract(manifest, clips, work, tmp / "w.pt", 1280, "cpu")
    cfg = Config(
        crop=64, offsets=(-2, 0, 2), epochs=4, negatives=4, lr=3e-3, stem_stride=2
    )
    train.run(manifest, clips, work, model, cfg, "cpu")
    # the fusion needs more rows than this to split on; rank by the pixels
    monkeypatch.setattr(
        tune,
        "VARIANTS",
        {"cnn": ["cnn_logit"], "cnn+static": ["cnn_logit", *tune.STATIC]},
    )
    tune.run(
        manifest,
        work,
        tmp / "root",
        ["gt"],
        model,
        tmp / "tune.json",
        6,
        write_scored=True,
    )
    results = {r["label"]: r for r in json.loads((tmp / "tune.json").read_text())}
    assert results["viterbi cnn tuned"]["all"]["ball"] == 4 * N
    cache = read_cache(work / "cache" / "match0_seg000.jsonl")
    table = apply.Scorer(model, "cpu").table(cache, clips / "match0_seg000.mp4")
    scored = apply.with_probabilities(cache, table, None)
    best = [max(cs, key=lambda c: c.p_ball) for _, cs in scored.frames]
    assert np.mean([c.confidence < 0.5 for c in best]) > 0.9  # the ball, not the boot
