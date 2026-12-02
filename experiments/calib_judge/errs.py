import sys, json, collections
from experiments.calib_judge import evaluate, judge
v, view, split = sys.argv[1:4]
items = evaluate.load_items(split)
res = {}
for ln in open(judge.RES / f"{v}__{view}__opus{sys.argv[4] if len(sys.argv) > 4 and not sys.argv[4].startswith("-") else ""}.jsonl"):
    r = json.loads(ln)
    if r["ok"]: res[r["key"]] = r
m = evaluate.metrics(items, res)
print(collections.Counter((r["status"], r["verdict"]) for r in m["rows"]))
print(collections.Counter((r["status"], r["mode"]) for r in m["rows"] if r["status"] != "rejected"))
for r in m["rows"]:
    if (r["y"] and r["verdict"] != "accept") or (not r["y"] and r["verdict"] == "accept"):
        if "-q" not in sys.argv: print(r["status"], r["verdict"], r["conf"], round(r["score"], 2), r["key"][-40:], "|", r["reason"][:260])
for p in evaluate.pr_curve(m["rows"]): print({k: round(v, 2) for k, v in p.items()})
print(collections.Counter((r["status"], r["conf"]) for r in m["rows"] if r["verdict"]=="accept"))
