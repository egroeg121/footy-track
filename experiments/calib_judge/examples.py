import json, cv2, shutil
from experiments.calib_judge import analyse, evaluate
from experiments.calib_judge.common import SCRATCH
from pathlib import Path
o, rows = analyse.analyse("v2", "zoom", "test")
items = {i["key"]: i for i in evaluate.load_items("test")}
res = analyse.load("v2", "zoom")
def pick(f, n):
    return [r for r in rows if f(r)][:n]
tp = sorted([r for r in rows if r["verdict"] == "accept" and r["y"]], key=lambda r: -r["conf"])
fp = [r for r in rows if r["verdict"] == "accept" and not r["y"]]
fn = [r for r in rows if r["verdict"] != "accept" and r["y"]]
tn_fix = [r for r in rows if r["verdict"] == "fix" and not r["y"]]
tn_rej = [r for r in rows if r["verdict"] == "reject" and not r["y"]]
sel = [("TP clean accept", tp[0]), ("TP accept (low score)", sorted(tp, key=lambda r: r["score"])[0]), ("FP false accept", fp[0]),
       ("FN accepted -> fix", fn[0]), ("FN accepted -> reject", [r for r in fn if r["verdict"] == "reject"][0]),
       ("TN near miss -> fix", tn_fix[0]), ("TN reject", tn_rej[0])]
out = Path("reports/calib_review_judge_assets"); out.mkdir(parents=True, exist_ok=True)
meta = []
for lab, r in sel:
    it = items[r["key"]]; o = res[r["key"]]["out"]
    im = cv2.imread(str(SCRATCH / "data/zoom" / f"{it['file']}.jpg")); s = 800 / im.shape[1]
    im = cv2.resize(im, (800, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    name = f"ex_{len(meta)+1}_{lab.split()[0].lower()}.jpg"
    cv2.imwrite(str(out / name), im, [cv2.IMWRITE_JPEG_QUALITY, 72])
    meta.append(dict(label=lab, file=name, clip=it["clip"], idx=it["idx"], george=it["status"], score=round(it["score"], 2), verdict=o["verdict"], conf=o["confidence"], mode=o["failure_mode"], reason=o["reason"]))
json.dump(meta, open(SCRATCH / "report/examples.json", "w"), indent=1)
for m in meta: print(m["label"], m["clip"], m["idx"], m["george"], m["score"], m["verdict"], m["conf"], "|", m["reason"][:400])
print("FNs:", [(r["key"][-30:], r["verdict"], r["mode"]) for r in fn])
