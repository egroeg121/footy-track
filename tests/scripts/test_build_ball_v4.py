import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("build_ball_v4", Path(__file__).parents[2] / "scripts" / "build_ball_v4.py")
b4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b4)


def _p(clip, frame, source):
    return dict(split="train", clip=clip, frame=frame, source=source, boxes=["0 .5 .5 .01 .01"], name=f"{clip}_{frame}.jpg", src=None)


def test_cap_keeps_ball_check_first_and_is_deterministic():
    ps = [_p("a", i, "v11/train") for i in range(100)] + [_p("a", 1000 + i, "ball_check/train") for i in range(20)]
    ps += [_p("a", 2000 + i, "ball_v2/train") for i in range(50)] + [_p("b", i, "v11/train") for i in range(10)]
    kept, dropped = b4.apply_cap(ps, 60)
    a = [p for p in kept if p["clip"] == "a"]
    assert len(a) == 60 and len([p for p in kept if p["clip"] == "b"]) == 10
    assert sum(b4.tier_of(p["source"]) == "ball_check" for p in a) == 20
    assert sum(b4.tier_of(p["source"]) == "ball_v2" for p in a) == 40
    assert dropped == {"a": 110}
    assert [p["name"] for p in b4.apply_cap(ps, 60)[0]] == [p["name"] for p in kept]


def test_cap_zero_is_identity():
    ps = [_p("a", i, "v11/train") for i in range(5)]
    assert b4.apply_cap(ps, 0)[0] == ps


def test_spread_even():
    items = [dict(frame=i) for i in range(10)]
    assert [p["frame"] for p in b4.spread(items, 5)] == [0, 2, 4, 6, 8]


def test_season():
    assert b4.season_of("brentford-vs-chelsea-2026-27_seg001") == "2026-27"
    assert b4.season_of("arsenal_mancity_seg010") == "older"
