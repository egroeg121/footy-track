"""Score judge results against George's verdicts."""
import json, numpy as np
from experiments.calib_judge.common import SCRATCH

def load_items(split):
    if split == "mc_presort":
        return json.load(open(SCRATCH / "items_mc.json"))
    return [i for i in json.load(open(SCRATCH / "items_all.json")) if i["split"] == split]

def band(s):
    return "<0.5" if s < 0.5 else "0.5-0.8" if s < 0.8 else ">0.8"

def metrics(items, res, thr=None, edited_as="negative"):
    """accept-precision/recall etc. Positive = George 'accepted' (edited counted negative: not acceptable as-is)."""
    rows = []
    for i in items:
        r = res.get(i["key"])
        if not r: continue
        o = r["out"]
        rows.append(dict(key=i["key"], status=i["status"], y=int(i["status"] == "accepted"), verdict=o["verdict"],
                         conf=float(o["confidence"]), score=i["score"], mode=o["failure_mode"], reason=o["reason"]))
    y = np.array([r["y"] for r in rows]); p = np.array([r["verdict"] == "accept" for r in rows])
    tp, fp, fn, tn = int((p & (y == 1)).sum()), int((p & (y == 0)).sum()), int((~p & (y == 1)).sum()), int((~p & (y == 0)).sum())
    n = len(rows); po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    return dict(n=n, unsure_rate=sum(r['verdict']=='unsure' for r in rows)/n, tp=tp, fp=fp, fn=fn, tn=tn, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), agree=po,
                kappa=(po - pe) / (1 - pe) if pe < 1 else float("nan"), rows=rows)

def pr_curve(rows):
    """accept-precision/recall when auto-accepting verdict==accept with conf>=t."""
    out = []
    pos = sum(r["y"] for r in rows)
    for t in sorted({r["conf"] for r in rows if r["verdict"] == "accept"}):
        sel = [r for r in rows if r["verdict"] == "accept" and r["conf"] >= t]
        tp = sum(r["y"] for r in sel)
        out.append(dict(thr=t, n=len(sel), precision=tp / len(sel), recall=tp / max(pos, 1)))
    return out

def by_band(rows):
    out = {}
    for b in ("<0.5", "0.5-0.8", ">0.8"):
        sub = [r for r in rows if band(r["score"]) == b]
        if not sub: continue
        tp = sum(1 for r in sub if r["verdict"] == "accept" and r["y"]); fp = sum(1 for r in sub if r["verdict"] == "accept" and not r["y"])
        out[b] = dict(n=len(sub), pos=sum(r["y"] for r in sub), agree=sum((r["verdict"] == "accept") == bool(r["y"]) for r in sub) / len(sub),
                      tp=tp, fp=fp)
    return out
