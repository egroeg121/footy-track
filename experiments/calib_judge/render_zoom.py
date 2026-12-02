import json, sys, cv2
from experiments.calib_judge.common import *  # noqa
from experiments.calib_judge import render, evaluate
splits = sys.argv[1].split(",")
files = {"arks__arsenal_astonvilla_seg020__batch1__78", "arks__arsenal_astonvilla_seg020__pinhole1__5", "arks__arsenal_astonvilla_seg140__batch1__123",
         "arks__arsenal_mancity_seg143__ptz_v3@8a99a53f__93", "arks__arsenal_mancity_seg082__ptz_v3@8a99a53f__356",
         "arks__arsenal_mancity_seg155__ptz_v3@8a99a53f__631", "arks__arsenal_astonvilla_seg140__pinhole1__535", "arks__arsenal_astonvilla_seg080__batch1__403"}
out = SCRATCH / "data/zoom"; out.mkdir(exist_ok=True)
recs = {fname(r): r for r in iter_records()}
want = set(files)
for sp in splits:
    if sp == "mc_presort":
        want |= {i["file"] for i in json.load(open(SCRATCH / "items_mc.json"))}; continue
    want |= {i["file"] for i in json.load(open(SCRATCH / "items_all.json")) if i["split"] == sp}
for n in sorted(want):
    p = out / f"{n}.jpg"
    if p.exists(): continue
    r = recs[n]; fr = render.load_frame(r["dataset"], r["clip"], r["idx"])
    cv2.imwrite(str(p), render.zoom_combo(fr, r["rec"]), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("done", len(want))
