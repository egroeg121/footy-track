"""PRTReID role scores, embedding and kit colour for every Nth detection of long tracklets (GPU).

Runs on the desktop in the PRTReID venv (cv2 borrowed through PYTHONPATH). One npz per clip in
``out/``; finished clips are skipped, so a crashed run resumes. Tracklet files are only read.

The checkpoint is read with ``weights_only=True`` and a short allow-list, nothing else.
"""

from __future__ import annotations

import collections
import importlib
import json
import os
import pickle
import sys
import tempfile
import types
from pathlib import Path

os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from yacs.config import CfgNode  # noqa: E402

XCLIP = Path("/home/george/scratch/xclip")
CKPT = XCLIP / "prtreid_ckpt" / "prtreid-soccernet-baseline.pth.tar"
REPO = XCLIP / "prt" / "prtreid" / "prtreid"
DATA = Path("/home/george/footy/footy_data")
OUT = Path(__file__).parent / "out"
STRIDE, MIN_DETS, BATCH = 5, 25, 64


class _Marker:  # pickles as a global that the weights-only unpickler must refuse
    pass


def confirm_weights_only() -> None:
    """Fail unless a plain ``torch.load`` in this process refuses arbitrary globals."""
    assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" not in os.environ
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        torch.save(_Marker(), f.name)
        try:
            torch.load(f.name)
        except pickle.UnpicklingError:
            print("confirmed: torch.load is weights-only in this process", flush=True)
            return
    raise RuntimeError(
        "torch.load accepted an arbitrary object; refusing to load the checkpoint"
    )


def load_checkpoint():
    safe = [
        CfgNode,
        (np.dtype, "numpy.dtype"),
        (np.core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        type(np.dtype("float64")),
        type(np.dtype("float32")),
        type(np.dtype("int64")),
    ]
    with torch.serialization.safe_globals(safe):
        return torch.load(CKPT, map_location="cpu", weights_only=True)


def build_model():
    """Import only bpbreid/hrnet from the third-party repo; package __init__ files are stubbed."""

    def stub(name, path):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m
        return m

    root = stub("prtreid", REPO)
    models = stub("prtreid.models", REPO / "models")
    root.models = models
    root.utils = stub("prtreid.utils", REPO / "utils")
    hrnet = importlib.import_module("prtreid.models.hrnet")
    models.build_model = (
        lambda name,
        num_classes,
        loss="part_based",
        pretrained=False,
        **kw: hrnet.hrnet32(num_classes, loss=loss, pretrained=False, **kw)
    )
    bpb = importlib.import_module("prtreid.models.bpbreid")
    ck = load_checkpoint()
    cfg = ck["config"]
    sd = {k.removeprefix("module."): v for k, v in ck["state_dict"].items()}
    n_ids = sd["global_identity_classifier.classifier.weight"].shape[0]
    net = bpb.BPBreID(
        n_ids, pretrained=False, loss="part_based", model_cfg=cfg.model.bpbreid
    )
    net.load_state_dict(sd, strict=True)
    print(
        "role head",
        tuple(sd["global_Role_classifier.classifier.weight"].shape),
        flush=True,
    )
    return net.eval().cuda(), cfg


def is_grass(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 30) & (h <= 90) & (s >= 50) & (v >= 30)


def colour_and_grass(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int):
    """Median Lab of the non-grass shirt area, and grass share in bands above / beside the box."""
    H, W = frame.shape[:2]
    w, h = x1 - x0, y1 - y0
    torso = frame[
        y0 + int(0.18 * h) : y0 + max(int(0.48 * h), int(0.18 * h) + 1),
        x0 + int(0.25 * w) : x0 + max(int(0.75 * w), int(0.25 * w) + 1),
    ]
    lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    keep = ~is_grass(cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)).reshape(-1)
    med = np.median(lab[keep] if keep.sum() >= 5 else lab, axis=0)

    def grass(a, b, c, d):
        reg = frame[max(b, 0) : min(d, H), max(a, 0) : min(c, W)]
        return (
            float(is_grass(cv2.cvtColor(reg, cv2.COLOR_BGR2HSV)).mean())
            if reg.size
            else -1.0
        )

    return med, (
        grass(x0 - w, y0 - h // 2, x1 + w, y0),  # above the head
        grass(x0 - 2 * w, y1 - h // 4, x1 + 2 * w, y1 + h // 4),  # around the feet
    )


def clip_job(path: Path, net, cfg) -> None:
    out = OUT / (path.stem + ".npz")
    if out.exists():
        return
    tracks = collections.defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        tracks[r["track_id"]].append(r)
    wanted = collections.defaultdict(list)
    for tid, rows in tracks.items():
        if len(rows) < MIN_DETS:
            continue
        rows.sort(key=lambda r: r["frame_index"])
        for i, r in enumerate(rows):
            if i % STRIDE == 0 or i == len(rows) - 1:
                wanted[r["frame_index"]].append((tid, r["bbox"]))
    size = (cfg.data.width, cfg.data.height)
    mean = torch.tensor(cfg.data.norm_mean, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(cfg.data.norm_std, device="cuda").view(1, 3, 1, 1)
    meta, logits, emb, buf = [], [], [], []

    @torch.no_grad()
    def flush():
        if not buf:
            return
        x = torch.from_numpy(np.stack(buf)).cuda().permute(0, 3, 1, 2).float() / 255.0
        res = net((x - mean) / std)
        logits.append(res[4]["globl"].float().cpu().numpy())
        g = res[0]["globl"].float()
        emb.append(
            torch.nn.functional.normalize(g, dim=1).cpu().numpy().astype(np.float16)
        )
        buf.clear()

    cap = cv2.VideoCapture(str(DATA / "clips" / (path.stem + ".mp4")))
    idx, last = 0, max(wanted, default=-1)
    while idx <= last:
        if not cap.grab():
            break
        if idx in wanted:
            frame = cap.retrieve()[1]
            H, W = frame.shape[:2]
            for tid, b in wanted[idx]:
                x0, y0 = max(int(b["x"] * W), 0), max(int(b["y"] * H), 0)
                x1, y1 = (
                    min(int(round((b["x"] + b["w"]) * W)), W),
                    min(int(round((b["y"] + b["h"]) * H)), H),
                )
                x1, y1 = max(x1, x0 + 2), max(y1, y0 + 4)
                crop = frame[y0:y1, x0:x1]
                buf.append(
                    cv2.cvtColor(
                        cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR),
                        cv2.COLOR_BGR2RGB,
                    )
                )
                lab, grass = colour_and_grass(frame, x0, y0, x1, y1)
                meta.append((tid, idx, *lab, *grass))
                if len(buf) == BATCH:
                    flush()
        idx += 1
    flush()
    cap.release()
    m = np.asarray(meta, np.float32)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        track_id=m[:, 0].astype(np.int32),
        frame=m[:, 1].astype(np.int32),
        lab=m[:, 2:5],
        grass=m[:, 5:7],
        logits=np.concatenate(logits),
        emb=np.concatenate(emb),
    )
    os.replace(tmp, out)
    print(path.stem, len(m), "crops", flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    confirm_weights_only()
    OUT.mkdir(exist_ok=True)
    net, cfg = build_model()
    for p in sorted((DATA / "tracklets").glob("*.jsonl")):
        clip_job(p, net, cfg)
    print(
        "peak MiB",
        torch.cuda.max_memory_allocated() // 2**20,
        "clips",
        len(list(OUT.glob("*.npz"))),
        flush=True,
    )
