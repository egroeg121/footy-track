import json, sys
from experiments.calib_judge import evaluate, judge
items = {i["key"]: i for i in evaluate.load_items("dev")}
for ln in open(judge.RES / "v2__zoom__opus.jsonl"):
    r = json.loads(ln); o = r["out"]
    if o["verdict"] == "accept":
        i = items[r["key"]]
        print(i["status"][:3], o["verdict"], o["confidence"], o["worst_offset_m"], len(o["markings_verified"]), i["run_id"][:12], i["clip"][:22])
