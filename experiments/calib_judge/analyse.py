"""Full analysis of one (version, view, effort-tag) result file on a split -> dict printed as JSON + markdown bits."""
import sys, json, collections
from experiments.calib_judge import evaluate, judge
from experiments.calib_judge.common import SCRATCH

def load(version, view, tag="", model="opus"):
    res = {}
    for ln in open(judge.RES / f"{version}__{view}__{model}{tag}.jsonl"):
        r = json.loads(ln)
        if r["ok"]: res[r["key"]] = r
    return res

def analyse(version, view, split, tag=""):
    items = evaluate.load_items(split); by = {i["key"]: i for i in items}
    m = evaluate.metrics(items, load(version, view, tag))
    rows = m["rows"]
    for r in rows: r["run"] = by[r["key"]]["run_id"]; r["src"] = "calib-eval" if "calib-eval" in r["run"] else "other"
    out = {k: v for k, v in m.items() if k != "rows"}
    out["confusion"] = {f"{s}/{v}": c for (s, v), c in sorted(collections.Counter((r["status"], r["verdict"]) for r in rows).items())}
    out["bands"] = evaluate.by_band(rows)
    out["pr"] = evaluate.pr_curve(rows)
    out["by_source"] = {}
    for s in ("calib-eval", "other"):
        sub = [r for r in rows if r["src"] == s]
        if sub:
            acc = [r for r in sub if r["verdict"] == "accept"]
            out["by_source"][s] = dict(n=len(sub), pos=sum(r["y"] for r in sub), accepts=len(acc), tp=sum(r["y"] for r in acc), unsure=sum(r["verdict"] == "unsure" for r in sub))
    out["modes_wrong"] = dict(collections.Counter(r["mode"] for r in rows if (r["verdict"] == "accept") != bool(r["y"])))
    # edited handling
    ed = [r for r in rows if r["status"] == "edited"]
    out["edited"] = dict(n=len(ed), verdicts=dict(collections.Counter(r["verdict"] for r in ed)))
    # fix-vs-accept separation among edited+accepted
    # auto-accept threshold: lowest conf t with precision>=0.95 over accepts
    ok = [p for p in out["pr"] if p["precision"] >= 0.95 and p["n"] >= 5]
    out["threshold_95"] = ok[0] if ok else None
    return out, rows

if __name__ == "__main__":
    o, rows = analyse(*sys.argv[1:4], tag=(sys.argv[4] if len(sys.argv) > 4 else ""))
    print(json.dumps(o, indent=1, default=str))
