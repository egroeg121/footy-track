"""GPU half of ball propagation: decode, RT-DETR candidates, camera motion, linking and SAM2.1 (T-75).

Reads a stage directory (``plan.json``, ``videos/``, ``weights.pt``, ``sam2/``, written by ``ball_propagate plan``)
and writes one ``<clip>.json.gz`` of raw tracks per clip; acceptance is applied later on the CPU. Finished clips are
skipped. The SAM2 method (a native 512 px crop that follows the ball) is the best variant of ``exp/sam2-bidir-ball``.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from footy_track.ball_mining.propagate import HEIGHT, WIDTH, centre, link

CROP = 512


class Frames:
    """The wanted frames of one clip at 1920x1080, held as JPEG (ffmpeg decode: cv2 gives black frames on some
    of these clips on the GPU box)."""

    def __init__(self, video: Path, wanted: set[int]):
        info = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of",
             "csv=p=0", str(video)], capture_output=True, text=True, check=True)  # fmt: skip
        w, h = (int(x) for x in info.stdout.strip().split(",")[:2])
        proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", str(video), "-fps_mode", "passthrough", "-frames:v",
             str(max(wanted) + 1), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=w * h * 6)  # fmt: skip
        self.jpg: dict[int, np.ndarray] = {}
        for i in range(max(wanted) + 1):
            buf = proc.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                break
            if i in wanted:
                img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                if (w, h) != (WIDTH, HEIGHT):
                    img = cv2.resize(img, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
                self.jpg[i] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        proc.stdout.close()
        proc.kill()
        proc.wait()
        self._cache: dict[int, np.ndarray] = {}

    def __contains__(self, f: int) -> bool:
        return f in self.jpg

    def __getitem__(self, f: int) -> np.ndarray:
        if f not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[f] = cv2.imdecode(self.jpg[f], cv2.IMREAD_COLOR)
        return self._cache[f]


def motion(a: np.ndarray, b: np.ndarray) -> tuple[tuple[float, float], bool]:
    """``(camera shift a -> b in 1920 px, cut?)``: median LK flow of corners on a quarter-size grey image; a cut is a
    colour histogram that stops correlating or corners that mostly cannot be followed."""
    sa, sb = (cv2.resize(x, (480, 270), interpolation=cv2.INTER_AREA) for x in (a, b))
    ha, hb = (cv2.calcHist([cv2.cvtColor(x, cv2.COLOR_BGR2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256])
              for x in (sa, sb))  # fmt: skip
    if cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL) < 0.7:
        return (0.0, 0.0), True
    ga, gb = cv2.cvtColor(sa, cv2.COLOR_BGR2GRAY), cv2.cvtColor(sb, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(ga, 200, 0.01, 8)
    if pts is None:
        return (0.0, 0.0), True
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(ga, gb, pts, None, winSize=(21, 21), maxLevel=3)
    good = ok.ravel() == 1
    if good.mean() < 0.4:
        return (0.0, 0.0), True
    d = np.median((nxt - pts)[good].reshape(-1, 2), axis=0)
    return (float(d[0]) * 4.0, float(d[1]) * 4.0), False


class Detector:
    def __init__(self, weights: Path, device: str = "cuda"):
        from ultralytics import RTDETR  # noqa: PLC0415

        self.model = RTDETR(str(weights))
        self.device = device
        self.ball = [i for i, n in self.model.names.items() if "ball" in n]

    def __call__(self, frames: Frames, wanted: list[int], batch: int = 8) -> dict[int, list]:
        out = {}
        for i in range(0, len(wanted), batch):
            fs = wanted[i : i + batch]
            res = self.model.predict([frames[f] for f in fs], imgsz=1280, conf=0.1, half=self.device == "cuda",
                                     device=self.device, classes=self.ball, verbose=False)  # fmt: skip
            for f, r in zip(fs, res, strict=True):
                out[f] = [[x1, y1, x2 - x1, y2 - y1, c] for x1, y1, x2, y2, c, _ in r.boxes.data.cpu().tolist()]
        return out


class Sam2:
    """SAM2.1 small through ``transformers``, streamed one crop at a time so the crop can follow the ball."""

    def __init__(self, model_dir: Path, device: str = "cuda"):
        import torch  # noqa: PLC0415
        from transformers import Sam2VideoModel, Sam2VideoProcessor  # noqa: PLC0415

        self.torch, self.device = torch, device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.processor = Sam2VideoProcessor.from_pretrained(model_dir)
        self.model = Sam2VideoModel.from_pretrained(model_dir).to(device).eval()

    def _crop(self, frame: np.ndarray, centre_xy) -> tuple[np.ndarray, int, int]:
        x0 = int(min(max(round(centre_xy[0] - CROP / 2), 0), WIDTH - CROP))
        y0 = int(min(max(round(centre_xy[1] - CROP / 2), 0), HEIGHT - CROP))
        return cv2.cvtColor(frame[y0 : y0 + CROP, x0 : x0 + CROP], cv2.COLOR_BGR2RGB), x0, y0

    def track(self, frames: Frames, anchor: int, box: list[float], walk: list[int]) -> dict[int, list | None]:
        """``{frame: [cx, cy, mask area] | None}`` along ``walk`` (ordered away from the anchor, either direction;
        the frames are handed to the model as a video in that order)."""
        torch = self.torch
        centre_xy = centre(box)
        out: dict[int, list | None] = {}
        with torch.inference_mode(), torch.autocast(self.device, dtype=self.dtype, enabled=self.device == "cuda"):
            session = self.processor.init_video_session(inference_device=self.device)
            for i, f in enumerate([anchor, *walk]):
                crop, x0, y0 = self._crop(frames[f], centre_xy)
                inputs = self.processor(images=crop, return_tensors="pt").to(self.device)
                if i == 0:
                    prompt = [box[0] - x0, box[1] - y0, box[0] + box[2] - x0, box[1] + box[3] - y0]
                    self.processor.add_inputs_to_inference_session(
                        inference_session=session, frame_idx=0, obj_ids=1, input_boxes=[[prompt]],
                        original_size=(CROP, CROP))  # fmt: skip
                res = self.model(inference_session=session, frame=inputs.pixel_values[0])
                if i == 0:
                    continue
                mask = self.processor.post_process_masks([res.pred_masks], original_sizes=[[CROP, CROP]],
                                                         binarize=True)[0]  # fmt: skip
                nz = mask.reshape(CROP, CROP).nonzero()
                if nz.shape[0]:
                    cy, cx = (float(v) + 0.5 for v in nz.float().median(0).values)
                    centre_xy = (cx + x0, cy + y0)
                    out[f] = [centre_xy[0], centre_xy[1], int(nz.shape[0])]
                else:
                    out[f] = None
        return out


def track_clip(clip: dict, video: Path, det: Detector, sam: Sam2) -> dict:
    wanted = {f for a in clip["anchors"] for f in [a["frame"], *a["fwd"], *a["bwd"]]}
    frames = Frames(video, wanted)
    cands = det(frames, sorted(frames.jpg))
    cache: dict[tuple[int, int], tuple] = {}
    tracks = []
    for a in clip["anchors"]:
        for key in ("fwd", "bwd"):
            walk, shifts, cuts, prev = [], {}, set(), a["frame"]
            for f in a[key]:
                if f not in frames or prev not in frames:
                    break
                if (prev, f) not in cache:
                    cache[prev, f] = motion(frames[prev], frames[f])
                shifts[f], cut = cache[prev, f]
                walk.append(f)
                prev = f
                if cut:
                    cuts.add(f)
                    break
            linked = link(a["box"], walk, cands, shifts, cuts, anchor=a["frame"], fps=clip["fps"])
            found = [i for i, (_, c) in enumerate(linked) if c is not None]
            seg = [f for f, _ in linked[: found[-1] + 1]] if found else []
            seen = sam.track(frames, a["frame"], a["box"], seg) if seg else {}
            tracks.append({"anchor": a["frame"], "dir": key, "box": a["box"], "linked": linked[: len(seg)],
                           "sam": seen})  # fmt: skip
    return {"clip": clip["clip"], "stem": clip["stem"], "fps": clip["fps"], "match": clip["match"], "tracks": tracks}


def run(stage: Path, out: Path, *, time_limit_s: float = 0, device: str = "cuda") -> None:
    plan = json.loads((stage / "plan.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    det, sam = Detector(stage / "weights.pt", device), Sam2(stage / "sam2", device)
    start = time.monotonic()
    for n, clip in enumerate(plan["clips"], 1):
        dst = out / f"{clip['clip']}.json.gz"
        if dst.exists():
            continue
        if time_limit_s and time.monotonic() - start > time_limit_s:
            print(f"time limit: stopped before clip {n}/{len(plan['clips'])}", flush=True)
            break
        t0 = time.monotonic()
        doc = track_clip(clip, stage / "videos" / clip["video"], det, sam)
        tmp = dst.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as fh:
            json.dump(doc, fh)
        tmp.replace(dst)
        print(f"{n}/{len(plan['clips'])} {clip['clip']} anchors {len(clip['anchors'])} "
              f"{time.monotonic() - t0:.1f}s", flush=True)  # fmt: skip
