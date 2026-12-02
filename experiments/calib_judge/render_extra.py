"""Render the named ptz_v3 proposals (few-shots) into scratch/data/{cam,combo} (read-only on the proposals)."""
import json, sys, cv2
from experiments.calib_judge.common import *  # noqa
from experiments.calib_judge import render
want = {("arsenal_mancity_seg082", 356), ("arsenal_mancity_seg143", 93), ("arsenal_mancity_seg155", 631)}
for r in iter_records():
    if r["run_id"].startswith("ptz_v3") and (r["clip"], r["idx"]) in want:
        fr = render.load_frame(r["dataset"], r["clip"], r["idx"])
        n = fname(r); print(n, r["rec"]["status"], r["rec"]["score"], fr.shape)
        cv2.imwrite(str(SCRATCH / "data/cam" / f"{n}.jpg"), render.camera_overlay(fr, r["rec"]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(str(SCRATCH / "data/combo" / f"{n}.jpg"), render.combo(fr, r["rec"]), [cv2.IMWRITE_JPEG_QUALITY, 88])
