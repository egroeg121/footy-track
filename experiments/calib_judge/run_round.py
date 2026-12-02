import sys, json, time
from experiments.calib_judge import judge, evaluate
version, view, split = sys.argv[1], sys.argv[2], sys.argv[3]
model = sys.argv[4] if len(sys.argv) > 4 else "opus"
items = evaluate.load_items(split)
if "--limit" in sys.argv: items = items[:int(sys.argv[sys.argv.index("--limit") + 1])]
t = time.time()
effort = sys.argv[sys.argv.index("--effort") + 1] if "--effort" in sys.argv else "medium"
res, ncalls, nfail = judge.run(version, view, items, model=model, effort=effort, tag=("" if effort == "medium" else "__" + effort))
if split == 'mc_presort':
    print('mc done', len(res)); sys.exit(0)
m = evaluate.metrics(items, res)
cost = sum((r["usage"].get("cost_usd") or 0) for r in res.values())
print(f"{version} {view} {split} {model}: calls={ncalls} fail={nfail} {time.time()-t:.0f}s cost~${cost:.2f}")
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != "rows"})
print(evaluate.by_band(m["rows"]))
