"""The shipped ``person_only`` path, clip by clip, on the held-out odd clips. CPU only; inputs read-only.

    python score_per_clip.py --features <dir of extract_colour.py> --out ../results_per_clip.json

Each clip goes through ``kit_roles.assign_kit_roles`` (its own colour sampling, its own kit fit) and then
``inference/teams.py`` on the rows left ``player``, with the first clip's teams as the reference for the rest, as the
job runner does. Truth and metrics are those of ``score_v2.py``; ``--features`` only picks which clips are scored.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "src")]
import score_v2 as S  # noqa: E402

from footy_track.identity import kit_classes as C  # noqa: E402
from footy_track.identity import kit_roles as K  # noqa: E402
from footy_track.identity import match_kits as MK  # noqa: E402
from footy_track.inference import teams as T  # noqa: E402

VIDEOS = S.DATA / "arsenal_mancity" / "split_video_broadcast_frames"
CODE = {"referee": C.REF, "goalkeeper": C.GK0, "player": 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tracks = {k: t for k, t in S.load(a.features).items() if not S.is_even(k[0])}
    ai, gk, nongk, team, _extra = S.load_truth(tracks)
    labels, named, per_clip, reference = {}, {}, {}, None
    for clip in sorted({k[0] for k in tracks}):
        rows = [
            json.loads(x)
            for x in (S.DATA / "tracklets" / f"{clip}.jsonl").read_text().splitlines()
        ]
        # the per-clip fit this scores is no longer in the pipeline: fit it here
        _, feat, off = zip(
            *K.sample_track_features(VIDEOS / f"{clip}.mp4", rows).values(), strict=True
        )
        model = MK.MatchKitModel(
            (C.fit_auto(np.concatenate(feat), np.concatenate(off)),)
        )
        rows, summary = K.assign_kit_roles(
            VIDEOS / f"{clip}.mp4", copy.deepcopy(rows), model=model
        )
        result = T.assign(T.track_colours(VIDEOS / f"{clip}.mp4", rows), reference)
        reference = reference or result
        role = {(r["track_id"], r["frame_index"]): r["tags"][0] for r in rows}
        for k, t in tracks.items():
            if k[0] != clip:
                continue
            roles = [role[(k[1], int(f))] for f in t.frames]
            labels[k] = np.array([CODE[x] for x in roles])
            name = result["tracks"].get(str(k[1])) if result else None
            named[k] = np.array([name if x == "player" else None for x in roles])
        per_clip[clip] = {
            "status": summary["status"],
            "tracks": summary.get("tracks"),
            "teams": bool(result),
        }
        print(clip, per_clip[clip], flush=True)

    m = S.metrics(tracks, labels, ai, gk, nongk, team)
    for key in (
        "team_accuracy_where_team_assigned",
    ):  # kit classes do not name teams: measured below
        m.pop(key, None)
    conf = collections.Counter()
    for k, lst in team.items():
        for name, mask in lst:
            conf.update((name, x) for x in named[k][mask])
    names = sorted({n for n, _ in conf})
    assigned = sum(c for (_n, x), c in conf.items() if x)
    right = max(
        conf[(names[0], p)] + conf[(names[1], q)] for p, q in (("A", "B"), ("B", "A"))
    )
    m["teams_py"] = {
        "accuracy_where_team_assigned": round(right / max(assigned, 1), 4),
        "share_of_labelled_outfield_with_a_team": round(
            assigned / max(sum(conf.values()), 1), 4
        ),
        "confusion": {f"{n}->{x}": c for (n, x), c in sorted(conf.items(), key=str)},
    }
    out = {
        "n_clips": len(per_clip),
        "n_tracklets": len(tracks),
        "per_clip_fit": m,
        "clips": per_clip,
    }
    a.out.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(m, indent=1, default=float))


if __name__ == "__main__":
    main()
