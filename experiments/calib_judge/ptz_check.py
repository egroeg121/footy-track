"""Judge the ptz_v3 frames George has reviewed so far (excluding the 3 used as few-shots): live sanity check, not in test."""
import json, cv2, collections
from experiments.calib_judge.common import *  # noqa
from experiments.calib_judge import render, judge, evaluate
fs = {("arsenal_mancity_seg082", 356), ("arsenal_mancity_seg143", 93), ("arsenal_mancity_seg155", 631)}
items = []
for r in iter_records():
    st = r["rec"]["status"]
    if r["run_id"].startswith("ptz_v3") and st in ("accepted", "rejected") and (r["clip"], r["idx"]) not in fs and r["rec"].get("H") is not None:
        n = fname(r)
        if not (SCRATCH / "data/zoom" / f"{n}.jpg").exists():
            fr = render.load_frame(r["dataset"], r["clip"], r["idx"])
            cv2.imwrite(str(SCRATCH / "data/zoom" / f"{n}.jpg"), render.zoom_combo(fr, r["rec"]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        items.append(dict(key=rid_key(r), file=n, clip=r["clip"], idx=r["idx"], status=st, score=r["rec"].get("score"), run_id=r["run_id"], split="ptz_live"))
json.dump(items, open(SCRATCH / "items_ptz_live.json", "w"), indent=1)
res, n, f = judge.run("v2", "zoom", items, tag="__ptzlive")
for i in items:
    o = res[i["key"]]["out"]; print(i["clip"], i["idx"], i["status"], round(i["score"], 2), o["verdict"], o["confidence"], o["failure_mode"], "|", o["reason"][:160])
print(n, f)
