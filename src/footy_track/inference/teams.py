"""Split a clip's player tracklets into two teams by kit colour.

For each player tracklet a few torso crops are sampled, grass pixels are masked out and the rest becomes a small
colour histogram (12 hues + black / grey / white). Tracklets are clustered into two teams (trimmed 2-means, so
goalkeepers and other odd kits do not drag the centres); anything far from both centres or about as close to one as
to the other, or with too few usable crops, stays unknown rather than being forced into a team. Which cluster is
"A" is arbitrary for the first clip; later clips of a job pass that clip's result back as ``reference``.

A tracklet gets one team, so a tracker identity switch between opposing players mislabels part of it.

Backfill a finished job (writes ``teams.json`` and ``team`` on ``pitch_positions.jsonl`` objects)::

    python -m footy_track.inference.teams --job-dir runs/web/<job id>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from footy_track.constants import PLAYER_TAG

TEAM_NAMES = ("A", "B")
N_HUES = 12
BLACK, GREY, WHITE = N_HUES, N_HUES + 1, N_HUES + 2
N_BINS = N_HUES + 3

SAMPLES_PER_TRACK = 8
MIN_SAMPLES = 3
MIN_FRAMES = 10  # shorter tracklets stay unknown
FIT_MIN_FRAMES = 30  # only these (when there are enough) define the two kit colours
MIN_CROP_PX = 30  # torso pixels left after the grass mask
MAX_DISTANCE = 0.75  # from a team centre, in sqrt-histogram space
MAX_RATIO = 0.8  # nearest / other distance; above this it is a toss-up
MIN_SEPARATION = (
    0.4  # between the two centres; below this there are not two kits to tell apart
)
MIN_PER_TEAM = 3
TRIM = 0.2
GRASS_DELTA_E = 22.0


def grass_colour(frame: np.ndarray) -> np.ndarray | None:
    """Median Lab colour of the green pixels of a BGR frame (``None`` if there is hardly any grass)."""
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60)
    if green.mean() < 0.05:
        return None
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    return np.median(lab[green], axis=0)


def torso(frame: np.ndarray, box: dict) -> np.ndarray:
    """The shirt region of a normalised player box."""
    h, w = frame.shape[:2]
    x0 = int((box["x"] + 0.25 * box["w"]) * w)
    x1 = int(np.ceil((box["x"] + 0.75 * box["w"]) * w))
    y0 = int((box["y"] + 0.18 * box["h"]) * h)
    y1 = int(np.ceil((box["y"] + 0.48 * box["h"]) * h))
    return frame[max(y0, 0) : max(y1, 0), max(x0, 0) : max(x1, 0)]


def kit_pixels(crop: np.ndarray, grass: np.ndarray | None) -> np.ndarray:
    """``(N, 3)`` BGR pixels of a torso crop that are not grass."""
    if crop.size == 0:
        return np.empty((0, 3), np.uint8)
    pix = crop.reshape(-1, 3)
    if grass is None:
        return pix
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    # chroma counts fully, lightness less: mown stripes and shadow are the same grass
    diff = (lab - grass) * np.array([0.35, 1.0, 1.0], np.float32)
    return pix[np.linalg.norm(diff, axis=1) > GRASS_DELTA_E]


def pixel_bins(pix: np.ndarray) -> np.ndarray:
    """Colour bin of each BGR pixel."""
    hsv = cv2.cvtColor(pix.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = (hsv[:, i].astype(int) for i in range(3))
    # half a bin of shift keeps red (hue 0 and 179) in one bin
    bins = ((h + 90 // N_HUES) % 180) * N_HUES // 180
    bins = np.where(s < 80, np.where(v > 140, WHITE, GREY), bins)
    return np.where(v < 55, BLACK, bins)


def colour_feature(pix: np.ndarray) -> np.ndarray:
    hist = np.bincount(pixel_bins(pix), minlength=N_BINS).astype(float)
    return np.sqrt(hist / max(hist.sum(), 1.0))


def _overlap(box: dict, other: dict) -> float:
    """Fraction of ``box`` covered by ``other``."""
    w = min(box["x"] + box["w"], other["x"] + other["w"]) - max(box["x"], other["x"])
    h = min(box["y"] + box["h"], other["y"] + other["h"]) - max(box["y"], other["y"])
    return max(w, 0.0) * max(h, 0.0) / max(box["w"] * box["h"], 1e-9)


def sample_rows(tracklets: list[dict]) -> dict[int, list[dict]]:
    """``track id -> rows`` to crop: detected, preferably unobstructed player boxes spread over the tracklet."""
    by_frame: dict[int, list[dict]] = {}
    by_track: dict[int, list[dict]] = {}
    for r in tracklets:
        by_frame.setdefault(r["frame_index"], []).append(r)
        if r["tags"][0] == PLAYER_TAG and not r.get("is_interpolated"):
            by_track.setdefault(r["track_id"], []).append(r)
    out = {}
    for tid, rows in by_track.items():
        if len(rows) < MIN_FRAMES:
            continue
        clear = [
            r
            for r in rows
            if all(
                o is r or _overlap(r["bbox"], o["bbox"]) < 0.15
                for o in by_frame[r["frame_index"]]
            )
        ]
        if len(clear) < MIN_SAMPLES:
            clear = rows
        ordered = sorted(clear, key=lambda r: r["frame_index"])
        idx = np.unique(
            np.linspace(0, len(ordered) - 1, SAMPLES_PER_TRACK).round().astype(int)
        )
        out[tid] = [ordered[i] for i in idx]
    return out


def track_colours(video: Path, tracklets: list[dict]) -> dict[int, dict]:
    """``track id -> {feature, pixels, frames}`` for the player tracklets with enough usable crops."""
    samples = sample_rows(tracklets)
    lengths: dict[int, int] = {}
    for r in tracklets:
        lengths[r["track_id"]] = lengths.get(r["track_id"], 0) + 1
    wanted: dict[int, list[tuple[int, dict]]] = {}
    for tid, rows in samples.items():
        for r in rows:
            wanted.setdefault(r["frame_index"], []).append((tid, r["bbox"]))
    feats: dict[int, list] = {}
    pixels: dict[int, list] = {}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    last = max(wanted, default=-1)
    index = 0
    while index <= last:
        # grab() skips the colour conversion for frames nobody needs
        if not cap.grab():
            break
        if index in wanted:
            ok, frame = cap.retrieve()
            if ok:
                grass = grass_colour(frame)
                for tid, box in wanted[index]:
                    pix = kit_pixels(torso(frame, box), grass)
                    if len(pix) >= MIN_CROP_PX:
                        feats.setdefault(tid, []).append(colour_feature(pix))
                        pixels.setdefault(tid, []).append(pix)
        index += 1
    cap.release()
    return {
        tid: {
            "feature": np.median(f, axis=0),
            "pixels": np.concatenate(pixels[tid]),
            "frames": lengths[tid],
        }
        for tid, f in feats.items()
        if len(f) >= MIN_SAMPLES
    }


def fit_two(X: np.ndarray, w: np.ndarray, seeds: int = 10) -> np.ndarray | None:
    """Two centres of the rows of ``X`` (weights ``w``) by trimmed 2-means; ``None`` if there are not two groups."""
    if len(X) < 2 * MIN_PER_TEAM:
        return None
    rng = np.random.default_rng(0)
    best, best_cost = None, np.inf
    keep_n = max(2 * MIN_PER_TEAM, int(np.ceil(len(X) * (1 - TRIM))))
    for _ in range(seeds):
        first = X[rng.integers(len(X))]
        d2 = ((X - first) ** 2).sum(1)
        if d2.sum() == 0:
            continue
        C = np.stack([first, X[rng.choice(len(X), p=d2 / d2.sum())]])
        for _ in range(30):
            d = np.linalg.norm(X[:, None] - C[None], axis=2)
            lab, dmin = d.argmin(1), d.min(1)
            keep = np.argsort(dmin, kind="stable")[:keep_n]
            new = C.copy()
            for k in (0, 1):
                m = keep[lab[keep] == k]
                if len(m):
                    new[k] = np.average(X[m], axis=0, weights=w[m])
            if np.allclose(new, C):
                break
            C = new
        counts = np.bincount(lab[keep], minlength=2)
        cost = float((w[keep] * dmin[keep] ** 2).sum())
        if (
            counts.min() >= MIN_PER_TEAM
            and np.linalg.norm(C[0] - C[1]) >= MIN_SEPARATION
            and cost < best_cost
        ):
            best, best_cost = C, cost
    if best is None:
        return None
    lab = np.linalg.norm(X[:, None] - best[None], axis=2).argmin(1)
    weight = [w[lab == k].sum() for k in (0, 1)]
    return best if weight[0] >= weight[1] else best[::-1]


def classify(feature: np.ndarray, centres: np.ndarray) -> str | None:
    """Team of one tracklet's colour, or ``None`` when it matches neither kit clearly."""
    d = np.linalg.norm(centres - feature, axis=1)
    k = int(d.argmin())
    if d[k] > MAX_DISTANCE or d[k] > MAX_RATIO * d[1 - k]:
        return None
    return TEAM_NAMES[k]


def kit_colour(centre: np.ndarray, pix: np.ndarray) -> str:
    """``#rrggbb`` of a team: the median pixel of its main colour (a real hue beats white / black trim)."""
    share = centre**2 / max((centre**2).sum(), 1e-9)
    hue = int(share[:N_HUES].argmax())
    b = hue if share[hue] >= 0.25 else int(share.argmax())
    sel = pix[pixel_bins(pix) == b]
    blue, green, red = np.median(sel if len(sel) else pix, axis=0).astype(int)
    return f"#{red:02x}{green:02x}{blue:02x}"


def assign(colours: dict[int, dict], reference: dict | None = None) -> dict | None:
    """``{"teams": {name: {colour, tracks}}, "tracks": {id: name}, "centres": [...]}``, or ``None`` if no two kits.

    ``reference``: an earlier result (same match); its centres and colours are reused so A stays A.
    """
    if reference:
        centres = np.asarray(reference["centres"], float)
    else:
        long = [t for t, c in colours.items() if c["frames"] >= FIT_MIN_FRAMES]
        ids = long if len(long) >= 4 * MIN_PER_TEAM else list(colours)
        if not ids:
            return None
        X = np.stack([colours[t]["feature"] for t in ids])
        w = np.minimum([colours[t]["frames"] for t in ids], 300).astype(float)
        centres = fit_two(X, w)
        if centres is None:
            return None
    tracks = {t: classify(c["feature"], centres) for t, c in colours.items()}
    tracks = {t: name for t, name in tracks.items() if name}
    teams = {}
    for k, name in enumerate(TEAM_NAMES):
        members = [t for t, n in tracks.items() if n == name]
        if reference:
            colour = reference["teams"][name]["colour"]
        else:
            colour = kit_colour(
                centres[k], np.concatenate([colours[t]["pixels"] for t in members])
            )
        teams[name] = {"colour": colour, "tracks": len(members)}
    return {
        "teams": teams,
        "tracks": {str(t): n for t, n in sorted(tracks.items())},
        "centres": [[round(float(v), 4) for v in c] for c in centres],
    }


def label_positions(rows: list[dict], result: dict) -> None:
    """Set ``team`` on the player objects of ``pitch_positions`` rows that have one."""
    for row in rows:
        for o in row["objects"]:
            o.pop("team", None)
            team = result["tracks"].get(str(o["id"]))
            if team and o["kind"] == PLAYER_TAG:
                o["team"] = team


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def backfill_clip(
    video: Path, out_dir: Path, reference: dict | None = None
) -> dict | None:
    """Add teams to one finished clip's artifacts; the result, or ``None`` if the clip has no two kits."""
    result = assign(
        track_colours(video, _read_jsonl(out_dir / "tracklets.jsonl")), reference
    )
    if result is None:
        return None
    (out_dir / "teams.json").write_text(json.dumps(result) + "\n")
    positions = out_dir / "pitch_positions.jsonl"
    if positions.exists():
        rows = _read_jsonl(positions)
        label_positions(rows, result)
        positions.write_text(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
        )
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Backfill team colours on a finished job")
    ap.add_argument("--job-dir", type=Path, required=True)
    job_dir = ap.parse_args(argv).job_dir
    reference = None
    # longest first: it makes the best reference for the rest
    clips = sorted(
        job_dir.glob("out/c*/tracklets.jsonl"), key=lambda p: -p.stat().st_size
    )
    for path in clips:
        cid = path.parent.name
        result = backfill_clip(job_dir / "clips" / f"{cid}.mp4", path.parent, reference)
        reference = reference or result
        print(cid, result["teams"] if result else "no teams")


if __name__ == "__main__":
    main()
