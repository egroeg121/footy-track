"""Claude reviewer for calibration proposals. Reuses the prelabel pipeline's claude-cli backend
(ClaudeCLIIdentifier._run_once: `claude -p`, no tools, no session, claude.ai subscription login)."""
from __future__ import annotations

import base64
import importlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.calib_judge.common import SCRATCH, _stub_labeller  # noqa: F401
from footy_track.calibration.prelabel.identifier import ClaudeCLIIdentifier, _img_block

DATA = SCRATCH / "data"
RES = SCRATCH / "results"
RES.mkdir(exist_ok=True)

SCHEMA = {
    "type": "object",
    "properties": {
        "doubled_line_seen": {"type": "boolean"},
        "reason": {"type": "string"},
        "failure_mode": {"type": "string", "enum": [
            "none", "wrong_end_or_half", "mirrored_or_flipped", "offset_near_miss", "scale_or_far_side_diverges",
            "rotated_or_skewed", "lines_on_wrong_features", "too_little_pitch_visible", "other"]},
        "verdict": {"type": "string", "enum": ["accept", "fix", "reject", "unsure"]},
        "confidence": {"type": "number"},
    },
    "required": ["doubled_line_seen", "reason", "failure_mode", "verdict", "confidence"],
    "additionalProperties": False,
}


def _jpg(path: Path) -> dict:
    return _img_block(path.read_bytes())


def build_content(P, item: dict, view: str) -> list[dict]:
    c: list[dict] = [{"type": "text", "text": P.INTRO}]
    for n, (file, verdict, why) in enumerate(P.FEWSHOTS, 1):
        c.append({"type": "text", "text": f"Example {n}:"})
        c.append(_jpg(DATA / view / f"{file}.jpg"))
        c.append({"type": "text", "text": f"George's verdict: {verdict.upper()}. {why}"})
    c.append({"type": "text", "text": "Now judge this proposal. Respond with the JSON only."})
    c.append(_jpg(DATA / view / f"{item['file']}.jpg"))
    return c


def run(version: str, view: str, items: list[dict], model="opus", effort="medium", workers=3, tag=""):
    P = importlib.import_module(f"experiments.calib_judge.prompts.{version}")
    out = RES / f"{version}__{view}__{model}{tag}.jsonl"
    done = {}
    if out.exists():
        for ln in out.read_text().splitlines():
            r = json.loads(ln)
            if r.get("ok"):
                done[r["key"]] = r
    ident = ClaudeCLIIdentifier(model=model, effort=effort, timeout=400.0, retries=1)
    lock = threading.Lock()
    todo = [i for i in items if i["key"] not in done]

    def one(it):
        data, usage, err = None, {}, None
        for _ in range(2):
            data, usage, err = ident._run_once(getattr(P, 'SCHEMA', SCHEMA), build_content(P, it, view), getattr(P, 'SYSTEM_' + view.upper(), P.SYSTEM))
            if err is None:
                break
        r = {"key": it["key"], "ok": err is None, "err": err, "out": data, "usage": usage}
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(r) + "\n")
        return r

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, todo))
    allr = {**done, **{r["key"]: r for r in res if r["ok"]}}
    return allr, len(todo), sum(1 for r in res if not r["ok"])
