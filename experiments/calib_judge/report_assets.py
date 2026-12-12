"""Build report tables/assets from the result files (scratch + reports/)."""
import json, shutil, sys, cv2, numpy as np, textwrap
from pathlib import Path
from experiments.calib_judge import evaluate, judge, analyse
from experiments.calib_judge.common import SCRATCH

A = SCRATCH / "report"; A.mkdir(exist_ok=True)
REPO_ASSETS = Path("reports/calib_review_judge_assets"); REPO_ASSETS.mkdir(parents=True, exist_ok=True)
ZOOM = SCRATCH / "data/zoom"

def dev_table():
    rows = []
    for v, view, tag in [("v0", "combo", ""), ("v0", "cam", ""), ("v1", "combo", ""), ("v1", "zoom", ""), ("v2", "zoom", ""), ("v3", "zoom", ""), ("v2", "zoom", "__high")]:
        try:
            o, _ = analyse.analyse(v, view, "dev", tag)
        except FileNotFoundError:
            continue
        rows.append(dict(version=v, view=view, effort="high" if tag else "medium", n=o["n"], precision=o["precision"], recall=o["recall"],
                         agree=o["agree"], kappa=o["kappa"], unsure=o["unsure_rate"], tp=o["tp"], fp=o["fp"], fn=o["fn"], tn=o["tn"],
                         by_source=o["by_source"]))
    json.dump(rows, open(A / "dev_table.json", "w"), indent=1)
    return rows

def mc_assets():
    items = {i["key"]: i for i in evaluate.load_items("mc_presort")}
    res = analyse.load("v2", "zoom")
    out = []
    for k, i in items.items():
        r = res.get(k)
        if not r: continue
        o = r["out"]
        out.append(dict(clip=i["clip"], frame_index=i["idx"], run_id=i["run_id"], score=i["score"], verdict=o["verdict"], confidence=o["confidence"],
                        failure_mode=o["failure_mode"], reason=o["reason"], worst_offset_m=o.get("worst_offset_m"), markings_verified=o.get("markings_verified"), file=i["file"]))
    json.dump(out, open(SCRATCH / "mc_presort_verdicts.json", "w"), indent=1)
    def sheet(sel, name, ncol=4):
        tiles = []
        for e in sel:
            im = cv2.imread(str(ZOOM / f"{e['file']}.jpg"))
            cam = im[:540]; cam = cv2.resize(cam, (640, 360))
            cv2.rectangle(cam, (0, 0), (640, 34), (0, 0, 0), -1)
            cv2.putText(cam, f"{e['clip'][-6:]} f{e['frame_index']} {e['verdict']} {e['confidence']:.2f} s{(e['score'] or 0):.2f}", (6, 25), 0, 0.7, (0, 255, 0), 2)
            tiles.append(cam)
        while len(tiles) % ncol: tiles.append(np.zeros((360, 640, 3), np.uint8))
        rows = [np.hstack(tiles[i:i + ncol]) for i in range(0, len(tiles), ncol)]
        cv2.imwrite(str(SCRATCH / name), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    acc = sorted([e for e in out if e["verdict"] == "accept"], key=lambda e: -e["confidence"])[:20]
    rej = sorted([e for e in out if e["verdict"] == "reject"], key=lambda e: -e["confidence"])[:20]
    sheet(acc, "mc_presort_contact_accepts.jpg"); sheet(rej, "mc_presort_contact_rejects.jpg")
    import collections
    return dict(n=len(out), verdicts=dict(collections.Counter(e["verdict"] for e in out)),
                conf_accept=sorted(round(e["confidence"], 2) for e in out if e["verdict"] == "accept"))

if __name__ == "__main__":
    print(json.dumps(dev_table(), indent=1))
    if "--mc" in sys.argv: print(mc_assets())
