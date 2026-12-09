"""Build ``ball_v4``: ``ball_v3`` + the Ball Check frames recovered by footy-track PR #157, with a per-clip train cap.

Read-only on every source (images are copied/hard-linked, labels rewritten); the feature store is opened read-only.

Inputs
------
* ``--v3``      the built ``ball_v3`` dataset (its ``provenance.jsonl`` + images/labels).
* ``--export``  a ball-only export of the store (``footy_track.scripts.export_training_dataset``, default sources, run on a
                COPY of the store: the exporter tags detections). Heldout matches are already absent from it.
* ``--db``      the store (read-only). Only used to list which (clip, frame) carry a ``source='ball_check'`` detection.

Rules
-----
* Start from every ball_v3 frame (train and val).
* Add export frames that carry a ``ball_check`` detection (the newly recovered human-confirmed boxes). When the (clip, frame)
  is already in ball_v3 the export label replaces it: it is the union of every human-confirmed/hand box in the store,
  so it is at least as complete as ball_v2/Roboflow (trust order: export/ball_check > ball_v2 > Roboflow v11).
* Split comes from ``footy_track.splits.split_of`` (re-checked here). Heldout-match frames are never emitted and the blind
  panel marks (``ball_gt_marks_ball_eval_v1``) are never read.
* Train is capped at ``--cap`` frames per clip (default 150, 0 = no cap). Keep order: ball_check frames first, then
  ball_v2, then Roboflow v11; inside a tier an evenly spaced deterministic pick by frame index. Val is never capped.
* Leakage check against the 7 ball-eval-v1 panel matches (clips AND matches in train, plus Roboflow v11 as in
  ``post_ball_eval.sh``) is written to the manifest.

    python scripts/build_ball_v4.py --export <export_dir> --db <store.duckdb> --out /mnt/storage/footy_data/training_datasets/ball_v4
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import shutil
from pathlib import Path

import yaml

from footy_track import splits as S
from footy_track.splits import EVAL_HELDOUT, EVAL_IN_MATCH

FD = Path(os.environ.get("FOOTY_DATA", "/mnt/storage/footy_data"))
V3 = FD / "training_datasets" / "ball_v3"
V11 = FD / "detection_dataset" / "roboflow_dataset_11"
PANEL = "ball-eval-v1"
PANEL_MATCHES = (
    "arsenal_nottinghamforest",
    "brentford-vs-chelsea-2026-27",
    "everton-vs-crystal-palace-2026-27",
    "ipswich-town-vs-liverpool-2026-27",
    "manchester-united-vs-manchester-city-2026-27",
    "nottingham-forest-vs-leeds-united-2026-27",
    "sunderland-vs-fulham-2026-27",
)
FULL_PREFIX = "rf11_arsenal_mancity_20250925_"
TIER = {"ball_check": 0, "ball_v2": 1, "v11": 2}


def tier_of(source: str) -> str:
    return "ball_check" if source.startswith("ball_check") else "v11" if source.startswith("v11") else "ball_v2"


def season_of(clip: str) -> str:
    return "2026-27" if "2026-27" in clip else "older"


def split_of_clip(clip: str) -> str:
    return S.split_of(S.match_key_of(clip), clip)


def spread(items: list[dict], k: int) -> list[dict]:
    """``k`` items evenly spaced over ``items`` sorted by frame (deterministic)."""
    items = sorted(items, key=lambda p: p["frame"])
    if k >= len(items):
        return items
    return [items[int(i * len(items) / k)] for i in range(k)]


def apply_cap(train: list[dict], cap: int) -> tuple[list[dict], collections.Counter]:
    if cap <= 0:
        return train, collections.Counter()
    by_clip: dict[str, list[dict]] = collections.defaultdict(list)
    for p in train:
        by_clip[p["clip"]].append(p)
    kept: list[dict] = []
    dropped: collections.Counter = collections.Counter()
    for clip, ps in by_clip.items():
        room = cap
        for t in ("ball_check", "ball_v2", "v11"):
            tier = [p for p in ps if tier_of(p["source"]) == t]
            pick = spread(tier, room)
            kept += pick
            room -= len(pick)
            dropped[clip] += len(tier) - len(pick)
    return kept, +dropped  # unary + drops zero counts


def _boxes(lab: Path) -> list[str]:
    return [ln for ln in lab.read_text().split("\n") if ln.strip()] if lab.exists() else []


def load_plan(v3: Path, export: Path, ball_check_keys: set[tuple[str, int]]) -> tuple[list[dict], collections.Counter]:
    info: collections.Counter = collections.Counter()
    # keyed by name (unique): v3 rows cut from the full Man City video carry the full-video frame number in ``frame``, so
    # (clip, frame) is NOT unique across v3 (27 train rows collide); those rows never take part in (clip, frame) matching.
    plan: dict[str, dict] = {}
    by_key: dict[tuple[str, int], str] = {}
    for line in (v3 / "provenance.jsonl").read_text().splitlines():
        r = json.loads(line)
        sp = r["split"]
        src = v3 / "images" / sp / r["name"]
        plan[r["name"]] = dict(
            split=sp, src=src, name=r["name"], boxes=_boxes(v3 / "labels" / sp / Path(r["name"]).with_suffix(".txt")),
            source=r["source"], clip=r["clip"], frame=r["frame"],
        )
        if not r["name"].startswith(FULL_PREFIX):
            by_key[(r["clip"], r["frame"])] = r["name"]
    for sp in ("train", "val"):
        for im in sorted(glob.glob(f"{export}/images/{sp}/*.jpg")):
            stem = Path(im).stem
            clip, fr = stem.rsplit("_", 1)
            cid = S.canonical_clip_id(clip)
            key = (cid, int(fr))
            if key not in ball_check_keys:
                continue
            new = dict(
                split=sp, src=Path(im), name=Path(im).name,
                boxes=_boxes(Path(im.replace("/images/", "/labels/")).with_suffix(".txt")),
                source=f"ball_check/{sp}", clip=cid, frame=int(fr),
            )
            if key in by_key:
                old = plan.pop(by_key[key])
                info["ball_check frames already in ball_v3 (export label replaces)"] += 1
                if old["split"] != sp:
                    raise SystemExit(f"split disagreement for {key}: v3 {old['split']} vs export {sp}")
            else:
                info[f"ball_check frames new ({sp})"] += 1
            by_key[key] = new["name"]
            plan[new["name"]] = new
    return list(plan.values()), info


def leakage(plan: list[dict], root: Path = FD) -> dict:
    panel = {
        m: {S.canonical_clip_id(w["clip"]) for w in json.load(open(root / "ball_eval_panel" / PANEL / f"{m}.json"))["windows"]}
        for m in PANEL_MATCHES
    }
    used = {p["clip"] for p in plan if p["split"] == "train"}
    used_m = {S.match_key_of(c) for c in used}
    rf = {}
    for p in glob.glob(f"{V11}/*/images/*"):
        ref = S.parse_image_name(os.path.basename(p))
        rf[ref.clip_id] = ref.match_key
    allused = used | set(rf)
    allm = used_m | set(rf.values())
    return {
        "panel_clip_overlap_with_train": {m: sorted(panel[m] & used) for m in PANEL_MATCHES if panel[m] & used},
        "panel_match_in_train": [m for m in PANEL_MATCHES if m in used_m],
        "panel_clean_matches_vs_train_and_v11": [m for m in PANEL_MATCHES if not (panel[m] & allused) and m not in allm],
        "panel_matches_in_val_or_train_any_split": [
            m for m in PANEL_MATCHES if m in {S.match_key_of(p["clip"]) for p in plan}
        ],
    }


def summarise(plan: list[dict]) -> dict:
    out: dict = {"counts": {}, "by_source": {}, "by_season": {}}
    for sp in ("train", "val"):
        ps = [p for p in plan if p["split"] == sp]
        out["counts"][sp] = {
            "images": len(ps), "boxes": sum(len(p["boxes"]) for p in ps), "empty_frames": sum(not p["boxes"] for p in ps),
        }
        for p in ps:
            d = out["by_source"].setdefault(f"{sp}|{tier_of(p['source'])}", {"images": 0, "boxes": 0})
            d["images"] += 1
            d["boxes"] += len(p["boxes"])
            d = out["by_season"].setdefault(f"{sp}|{season_of(p['clip'])}", {"images": 0, "boxes": 0, "clips": set()})
            d["images"] += 1
            d["boxes"] += len(p["boxes"])
            d["clips"].add(p["clip"])
    for d in out["by_season"].values():
        d["clips"] = len(d["clips"])
    return out


def main() -> None:
    import duckdb

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--v3", type=Path, default=V3)
    ap.add_argument("--tag", default="ball_v4")
    ap.add_argument("--cap", type=int, default=150, help="max train frames per clip (0 = no cap)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    con = duckdb.connect(str(a.db), read_only=True)
    keys = {
        (S.canonical_clip_id(g), int(i))
        for g, i in con.execute("select distinct game_id, frame_index from detection where source='ball_check'").fetchall()
    }
    plan, info = load_plan(a.v3, a.export, keys)

    bad = [p for p in plan if split_of_clip(p["clip"]) == EVAL_HELDOUT]
    assert not bad, f"heldout items in plan: {bad[:3]}"
    assert not [p for p in plan if p["split"] == "train" and split_of_clip(p["clip"]) == EVAL_IN_MATCH], "eval clip in train"
    assert not [p for p in plan if p["split"] == "val" and split_of_clip(p["clip"]) != EVAL_IN_MATCH], "non-eval clip in val"
    if any("ball_eval_v1" in str(p["src"]) for p in plan):
        raise SystemExit("ball_eval_v1 content leaked into plan")

    uncapped = summarise(plan)
    train = [p for p in plan if p["split"] == "train"]
    val = [p for p in plan if p["split"] == "val"]
    train_c, capped_drops = apply_cap(train, a.cap)
    plan = train_c + val
    summ = summarise(plan)
    leak = leakage(plan)
    top = collections.Counter(p["clip"] for p in train_c).most_common(5)
    report = {
        "uncapped": uncapped["counts"], "capped": summ["counts"], "by_source": summ["by_source"],
        "by_season": summ["by_season"], "ball_check_merge": dict(info), "cap": a.cap,
        "cap_dropped_frames": sum(capped_drops.values()), "cap_dropped_by_clip": dict(capped_drops.most_common(10)),
        "top_train_clips": top, "leakage": leak,
    }
    print(json.dumps(report, indent=1))
    if a.dry_run:
        return
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    prov = []
    for p in plan:
        dst = a.out / "images" / p["split"] / p["name"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(p["src"], dst)
        except OSError:
            shutil.copy2(p["src"], dst)
        (a.out / "labels" / p["split"]).mkdir(parents=True, exist_ok=True)
        (a.out / "labels" / p["split"] / Path(p["name"]).with_suffix(".txt").name).write_text(
            "\n".join(p["boxes"]) + ("\n" if p["boxes"] else "")
        )
        prov.append({k: str(v) if k == "src" else v for k, v in p.items() if k != "boxes"} | {"n_boxes": len(p["boxes"])})
    (a.out / "data.yaml").write_text(
        yaml.safe_dump(
            {"path": str(a.out), "train": "images/train", "val": "images/val", "nc": 1, "names": ["ball"]}, sort_keys=False
        )
    )
    (a.out / "provenance.jsonl").write_text("\n".join(json.dumps(r) for r in prov) + "\n")
    manifest = {
        "tag": a.tag,
        "built_from": {"ball_v3": str(a.v3), "export": str(a.export), "store": str(a.db)},
        "split_authority": "footy_track.splits.split_of",
        "rules": __doc__,
        **report,
        "excluded": {
            "ball_eval_v1": "never read",
            "heldout_matches": "never emitted",
            "not_ball_boxes": "not used",
        },
    }
    (a.out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, width=120))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
