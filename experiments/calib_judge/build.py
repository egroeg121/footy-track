"""Enumerate labelled proposals, assign splits (by match), render both views to scratch."""
import json, collections, sys, cv2
from experiments.calib_judge.common import *  # noqa
from experiments.calib_judge import render

OUT = SCRATCH / "data"; (OUT / "cam").mkdir(parents=True, exist_ok=True); (OUT / "combo").mkdir(exist_ok=True)
FEWSHOT_MATCHES = {"arsenal_astonvilla"}
TEST_MATCHES = {"arsenal_mancity"}
items = []
n_noH = 0
for r in iter_records():
    st = r["rec"]["status"]
    if r["run_id"].startswith("ptz_v3"):
        continue
    if st not in ("accepted", "edited", "rejected"):
        continue
    if r["rec"].get("H") is None:  # rejected with no H (a failed proposal George rejected): nothing is drawn to judge
        n_noH += 1
        continue
    m = match_of(r["clip"])
    split = "fewshot_pool" if m in FEWSHOT_MATCHES else "test" if m in TEST_MATCHES else "dev_pool"
    fr = r["rec"]
    items.append(dict(key=rid_key(r), file=fname(r), root=r["root"], dataset=r["dataset"], clip=r["clip"], match=m,
                      run_id=r["run_id"], idx=r["idx"], status=st, label=("reject" if st == "rejected" else "accept"),
                      score=fr.get("score"), split=split, has_dist=bool(fr.get("distortion")),
                      reject_reason=fr.get("reject_reason")))
json.dump(items, open(SCRATCH / "items_all.json", "w"), indent=1)
print('rejected-without-H excluded:', n_noH)
print(collections.Counter((i["split"], i["status"]) for i in items))

import random
rng = random.Random(0)
dev = [i for i in items if i["split"] == "dev_pool"]
pos = [i for i in dev if i["status"] != "rejected"]
neg = [i for i in dev if i["status"] == "rejected"]
bym = collections.defaultdict(list)
for i in neg: bym[(i["match"], i["run_id"])].append(i)
# stratified subsample of 66 rejects across (match, run) cells, proportional with at least 1 per cell
target = 66
chosen = []
for k, v in bym.items():
    rng.shuffle(v); n = max(1, round(len(v) * target / len(neg))); chosen += v[:n]
rng.shuffle(chosen); chosen = chosen[:target]
for i in items:
    if i["split"] == "dev_pool":
        i["split"] = "dev" if (i in pos or i in chosen) else "dev_unused"
json.dump(items, open(SCRATCH / "items_all.json", "w"), indent=1)
print(collections.Counter((i["split"], i["status"]) for i in items))
if "--render" in sys.argv:
    for n, i in enumerate(items):
        if i["split"] == "dev_unused": continue
        p = OUT / "combo" / f"{i['file']}.jpg"
        if p.exists(): continue
        rec = next(r["rec"] for r in [None] if False) if False else None
    # reload records for rendering
    recs = {rid_key(r): r for r in iter_records()}
    for i in items:
        if i["split"] == "dev_unused": continue
        p = OUT / "combo" / f"{i['file']}.jpg"
        if p.exists(): continue
        r = recs[i["key"]]; fr = render.load_frame(i["dataset"], i["clip"], i["idx"])
        if fr is None: print("NOFRAME", i["key"]); continue
        cv2.imwrite(str(OUT / "cam" / f"{i['file']}.jpg"), render.camera_overlay(fr, r["rec"]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(str(p), render.combo(fr, r["rec"]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("rendered")
