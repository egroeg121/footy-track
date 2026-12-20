# Job stages: what the API gives the UI

Branch `feat/parallel-clips`. `GET /infer/api/jobs/{id}` returns `job.json`; `GET /infer/api/jobs` returns the brief
form (same `stages`, `clips` is a **count**, no per-clip state). No routes were added or removed.

## Which jobs have the two stages

Only calibrated jobs run by this code have `stages.calibrate` and `clips[].calibration`. Test for
`job.stages.calibrate`:

- present: two separate stages, as below.
- absent, `stages.rig` present: a calibrated job from before this change (each clip was tracked and calibrated in one
  go; `clips[].phase == "calibrating"` while running). Keep the old rendering.
- absent, no `stages.rig`: no calibration asked for.

A new calibrated job has `stages.calibrate` from creation (`clips_total: 0` until cutting is done). A job queued by
the old code gets it after cutting.

## Stages

```
stages.segment    {status, seconds}
stages.track      {status, seconds, clips_done, clips_total}
stages.rig        {status, seconds, source?}                  calibrated jobs only
stages.calibrate  {status, seconds, clips_done, clips_total}  calibrated jobs only
stages.stitch     {status, seconds, pieces_done?, pieces_total?}
```

`status`: `queued | running | done | failed` (`stitch` also `skipped`).

- `track.clips_done` counts clips finished **or failed** by tracking.
- `calibrate.clips_total` is the clip count while tracking runs, then only the clips that tracked successfully.
  `calibrate.clips_done` counts those whose calibration is finished or failed.
- `calibrate.status` is `failed` only when every clip's calibration failed. That does not fail the job.
- `track`, `rig` and `calibrate` can all be `running` at once (workers > 1). With workers = 1 they run one after
  another: track, rig, calibrate.
- `stitch` (the full video) runs after calibration.

## Per clip

```
clips[].status       queued | running | done | failed     TRACKING only
clips[].phase        "rendering" | null                   (while status is running)
clips[].seconds      tracking time
clips[].summary      set when status becomes done; rewritten after calibration
clips[].overlay      {codec, browser_playable}
clips[].preview      {status: done|off|failed, ...}
clips[].calibration  {status: queued|running|done|failed, error, seconds?}
```

- A clip is viewable as soon as `status == "done"`, whatever `calibration.status` says.
- `calibration.status == "done"` includes clips the solver ran on but could not calibrate:
  see `summary.calibration.status` (`ok | low_confidence | not_calibrated`).
- `calibration.status == "failed"`: the clip keeps its tracking results. `calibration.error` is the reason
  (`"interrupted"` after a cancel or a restart that could not resume).
- `summary.calibration`, `summary.pitch`, `summary.teams`, `summary.calibrate_seconds` are **absent** until the
  clip's calibration has finished.

## Files per clip (`/infer/api/jobs/{id}/clips/{clip}/{name}`)

| file | exists when |
|---|---|
| `clip.mp4` | after cutting |
| `detections.jsonl`, `tracklets.jsonl`, `ball_track.jsonl` | tracking done |
| `summary.json`, `overlay.mp4`, `overlay_preview.mp4` | clip `status == "done"` (boxes only) |
| `overlay.mp4`, `overlay_preview.mp4` | **replaced under the same name** (with pitch lines) when calibration finishes |
| `calibration.json`, `calibration_frames.jsonl`, `pitch_positions.jsonl`, `teams.json` | calibration done (404 before; `teams.json` only if two kits were found) |

Because the overlay keeps its URL, a player already showing it must change the URL to reload it, for example by
appending `?v=calibrated` once `calibration.status == "done"`.

`teams.json` can lag a clip's other calibration files by a moment; rely on `calibration.status` and
`summary.teams`, not on the files appearing.

## Job

- `job.status == "done"` only after calibration and stitching.
- `resumes` (int, optional): how many times a restart queued the job again (at most 3). Any job interrupted after
  cutting is queued again, including jobs started before this change: finished clips stay viewable, unfinished ones go
  back to `queued`, and `stages.track` / `stages.calibrate` go back to `queued` until the job starts. Jobs interrupted
  while cutting are marked `failed`.
- `rig_choice` (optional): internal, do not display.

## Server option

`--workers` / `FOOTY_INFERENCE_WORKERS` (default 1). Not exposed by the API.
