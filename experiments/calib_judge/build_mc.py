"""Items for the unreviewed Man City run ptz_v3@8a99a53f (status proposed): pre-sort only, never scored."""
import json
from experiments.calib_judge.common import *  # noqa
items = []
for r in iter_records():
    if r["run_id"].startswith("ptz_v3") and r["rec"]["status"] == "proposed" and r["rec"].get("H") is not None:
        items.append(dict(key=rid_key(r), file=fname(r), root=r["root"], dataset=r["dataset"], clip=r["clip"], match=match_of(r["clip"]),
                          run_id=r["run_id"], idx=r["idx"], status="proposed", label=None, score=r["rec"].get("score"), split="mc_presort"))
json.dump(items, open(SCRATCH / "items_mc.json", "w"), indent=1)
print(len(items))
