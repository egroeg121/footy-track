# Inference pipeline

One command takes a broadcast video (or clip) and produces detections, tracked
players and referees, and a tracked ball.

```bash
python -m footy_track.scripts.run_inference \
    --video data/arsenal_mancity_example_video.mp4 \
    --weights model_saves/detector/rtdetr_1920_v11/best.pt \
    --out runs/example --max-frames 300 --overlay
```

The checkpoint is not in git. `--weights` defaults to
`CURRENT_BEST_DETECTOR_CHECKPOINT`. Quick runs: `--start N`, `--max-frames N`,
`--stride N` (every Nth frame). The device is picked as cuda, then mps, then cpu;
override with `--device`. Expect CPU to be very slow: RT-DETR-L at 1920 px is a
GPU job.

```mermaid
flowchart LR
    V[video] --> D["RT-DETR @1920<br/>conf 0.1 or more"]
    D --> L[detections.jsonl]
    L --> P["LapTracker<br/>players, referees"]
    D --> B["consensus tracker<br/>ball"]
    P --> T[tracklets.jsonl]
    B --> BT[ball_track.jsonl]
```

To use the pipeline from a browser (upload a whole match, get it cut into shots
and tracked per clip, plus one stitched full video with boxes only on the
broadcast shots), see [Inference web app](inference-web.md).

## Outputs

All files are in `--out`. `frame_index` is the index in the source video.

| File | Format |
|---|---|
| `detections.jsonl` | Machine-label format (as `machine_labels/`): `{frame_index, bbox{x,y,w,h}, center{x,y}, tags:[label,"rtdetr"], confidence, model_id, run_id, reviewed}`. All detections at conf >= 0.1 are kept. |
| `tracklets.jsonl` | Same as `scripts/track_detections.py`: `{frame_index, track_id, tags:[label,"lap"], bbox, confidence, is_interpolated}`. Players and referees only. |
| `ball_track.jsonl` | New, one row per processed frame: `{frame_index, track_id, source, bbox, center, confidence}`. `source` is `detected`, `interpolated` (gap bridged between two detections, `confidence` null) or `none` (`bbox`, `center`, `track_id` null). |
| `summary.json` | Frames, fps, detection and track counts, ball coverage, timings, run config, checkpoint, git SHA. |
| `overlay.mp4` | With `--overlay`: boxes, track ids, ball with a short trail. |

Bounding boxes are normalised `x, y, w, h` with `(x, y)` the top-left corner.

## Person-only: roles from kit colour

`--person-only` (web job option `person_only`, off by default) tracks every person as one class and then decides
player, referee or goalkeeper from kit colour (`identity/kit_roles.py`). The kits are learnt **once per match**
(`identity/match_kits.py`), from frames spread over all its clips, because one clip holds too few officials.

- CLI: give all the clips of a match, in match order: `--person-only --video a.mp4 b.mp4 --out runs/match`. Each
  clip gets `runs/match/<name>/`, and the model is saved as `runs/match/kit_model.json`.
- One more clip of that match: `--person-only --kit-model runs/match/kit_model.json`. A lone clip without it is
  treated as its own match.
- Web jobs: every clip is detected first, then the model is fitted (`kit_model.json` in the job folder, outcome in
  `job["kit_model"]`), then each clip gets its roles and overlay. No clip is viewable before the fit.
- The referee is taken from the detector when the fit misses most of at least 3 people the detector calls referee,
  when it finds no goalkeeper kit (checked only with 10 or more detector referees), or when there are too few people
  to fit at all. `summary.json` `kit_roles` says so (`referee_from`, `reliable`, `reason`).
- Unchecked (`reliable: null`, the kits are used as they are): with fewer than 3 detector referees nothing is
  checked; with 3 to 9 that agree with the kits, a missing goalkeeper kit is not acted on. A mildly poor fit can
  pass the check at any count.
- With several `--video`, a clip that fails is reported and left out; the others are finished and the exit code is 1.

## Calibration and pitch positions

Opt-in (`--calibrate`, default off; with it off nothing above changes and no extra file is written).
It runs the PTZ temporal solver (`calibration/ptz_temporal.py`, "PTZ V3") per clip, then projects
players, referees and the ball onto the pitch (metres, origin at the centre spot, +x along the pitch,
+y towards the far touchline, z up).

| Flag | Meaning |
|---|---|
| `--calibrate` | Turn the stage on. |
| `--ground emirates\|vitality\|auto` | Ground whose camera rig to use. `auto` takes it from the video name when the name starts with a known prefix (`arsenal_<opponent>`, `arsenal-vs-...`, `bournemouth-vs-...`). Anything else is an unknown ground. |
| `--rig-json PATH` | Use this rig file instead. |
| `--calibration-recover` | Run the solver's slower recovery pass. |

### Which rig, and how sure we are

The camera sits at a fixed point and pans, tilts and zooms, so the solver needs that point (the rig).
Rigs exist for Emirates and Vitality only. The summary says which was used:

| `rig.source` | Meaning | Confidence |
|---|---|---|
| `known` | Rig of a known ground. It was fitted from hand-labelled frames (`label_derived: true`), which the label-free design of inference does not otherwise allow; kept because it is the only accurate option. | normal |
| `given` | `--rig-json`. | as the file |
| `estimated` | Fitted from the job's own footage by the label-free rig search (`ptz_rig_search`), no ground needed. The CLI samples up to 40 frames across the whole video (`--no-estimate-rig` to skip). Web jobs first use the job's clips (4 or more); with fewer, or if that search gives no rig, they sample the whole upload like the CLI (pre-cut jobs only when they have a single clip). Needs 20 anchored units for 20+ clips, scaled down to a quarter of the clips (min 3; 8 for a single video). About 3 min of CPU for 40 frames. | low |
| `generic` | Generic gantry prior (a guess). | low |

A ground without a rig is never guessed from the pictures. Low-confidence rigs give status
`low_confidence`, and the position sigma is multiplied by 2.5. Of the held-out matches only
`arsenal_nottinghamforest` has a rig (Emirates); the other eight (`-2026-27` matches at other grounds)
run as `estimated`, or `generic` when the search gives no rig.

### Per-frame quality

Quality `q` is the lower line-F1 (rendered pitch lines against detected lines) of the evidence frames on
either side of a frame. States: `accepted` (q >= 0.5), `unconfirmed` (0.3 <= q < 0.5, still projected
with a larger sigma), `low_quality` (q < 0.3, not projected), `not_main_camera` (replay, close-up; not
projected), `no_calibration` (the solver gave nothing). Clip `status`: `ok`, `low_confidence`,
`not_calibrated`, `failed` (the solver crashed; the tracking outputs are still written).

### Files (only with `--calibrate`)

`calibration.json`: `{status, confidence, reasons[], rig{source, ground, confidence, label_derived, note},
frames{accepted, unconfirmed, low_quality, not_main_camera, no_calibration, accepted_frac,
projectable_frac}, quality{median_q}, solver{...}, seconds, cpu_seconds}`.

`calibration_frames.jsonl`, one row per frame: `{frame_index, state, q, pan_deg, tilt_deg, f_px, H[9]}`
(`H` only for projectable frames; normalised undistorted image to pitch metres).

With calibration on, players are also split into two teams by kit colour (`inference/teams.py`):
`teams.json` is `{teams: {A, B: {colour, tracks}}, tracks: {track_id: A|B}, centres}`, player objects in
`pitch_positions.jsonl` gain `team`, and unclear ones (goalkeepers, short tracklets) have none. The overlay video
also shows the camera's pitch lines, behind the people (`inference/overlay_lines.py`). Finished jobs can get team
colours without a re-run: `python -m footy_track.inference.teams --job-dir <job>`.

`pitch_positions.jsonl`, one row per frame: `{frame_index, t_s, cal, q, objects[], ball}`.

- `objects[]`: `{id, kind: player|referee, x, y, sigma_m, in_pitch, flag}`. `(x, y)` is the foot point
  (bottom centre of the box) on the ground. `sigma_m` is a 1-sigma radius: box-edge jitter pushed through
  the homography plus a floor of 0.4 m (accepted) or 1.5 m (unconfirmed). `flag` is `out_of_bounds` when
  more than 5 m outside the pitch (kept, not dropped).
- `ball`: `{source, conf, x, y, sigma_m, shift_per_m, height}`, null when there is no ball. `(x, y)` is
  where the camera ray meets the grass, the *apparent* position: right for a ball on the ground, wrong for
  one in the air. `shift_per_m` is how far that point moves per metre of height. `height` is
  `{state: ground|airborne|unresolved, reason, z, z_sigma_m, x, y}`; `z`, `z_sigma_m` and the shadow point
  `(x, y)` are present only for `airborne`.

`summary.json` gains `calibration`, `pitch` (coverage, `in_pitch_frac`, player speed median / p95 / max
and `frac_over_plausible` above 12.5 m/s, ball height-state counts) and `calibrate_seconds`.

### Ball height: method and limits

One camera at a fixed point gives no parallax, so height cannot come from geometry alone. Over a window of
detected ball positions two models are fitted to the pixels: GROUND (z = 0.11 m, constant horizontal
acceleration) and FLIGHT (free 3D start and velocity plus gravity). `airborne` needs FLIGHT to beat GROUND
by delta-chi2 >= 25, a median z sigma <= 1.5 m and no part below the ground. Windows are grown greedily
(10 frames minimum, 2.8 s maximum) and closed when the fit breaks. Interpolated ball frames count only
when both neighbours are in the same window. Everything else is `unresolved`, with a reason and no number.
It was checked on synthetic cameras only (lob and low kick recovered to under 1 m, a rolling ball is
classed ground); there is no 3D ground truth for real clips, so treat real `airborne` heights as
unvalidated. It will fail on deflections, on balls undetected for several frames, and on a wrong
calibration (it is not independent of it).

## Web jobs: stages and workers

The web app tracks every clip first (a clip is viewable as soon as that is done), then calibrates and redraws the
overlay as a second stage; a calibration failure leaves the clip's tracking results. A job interrupted by a restart
after cutting is queued again (at most 3 times) and keeps its finished clips.

`--workers N` (`FOOTY_INFERENCE_WORKERS`, default 1) calibrates up to N clips at once, each in its own process, while
later clips are still being tracked; one more process draws overlays. Detection stays serial. With 1, everything runs
in the server process. Each worker gets `cpus / N` threads.

## Thresholds and why

Players and referees reuse the measured defaults in `scripts/track_detections.py`
(conf 0.5, iou 0.15, max age 90). Purity of those tracklets is not measured.

The ball detector's precision depends heavily on confidence (Ball Check verdicts):

| conf | 0.1-0.2 | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 |
|---|---|---|---|---|---|---|---|---|
| precision | 0.04 | 0.29 | 0.23 | 0.36 | 0.42 | 0.79 | 0.96 | 1.00 |

The sampler oversampled near the decision boundary, so read these as per-band, not
global, precision. The `online` ball tracker uses that as follows
(`ball_trackers/detection_tracker.py`):

- `--ball-start-conf 0.6`: a track starts only on a candidate that is usually
  right. 0.5 would start on a coin flip.
- `--ball-jump-conf 0.8`: a candidate this strong is believed even outside the
  gate, so a false start cannot hold the track hostage.
- Gate `--ball-base-radius-px 40 + --ball-growth-px 25 * frames_since_last`, around
  a constant-velocity prediction. Weaker candidates get a proportionally smaller
  gate (confidence / start conf), so a 0.15 candidate must be close.
- `--ball-max-missed 12`: the track ends after 12 consecutive missed frames.
  Gaps bridged before that are interpolated and marked as such.

These numbers are starting points chosen from the bands above, not tuned against
ground truth. [Ball tracking evaluation](ball-tracking-eval.md) now scores this
tracker against human ball marks.

### Which ball tracker runs

`--ball-tracker` defaults to `consensus`, for the CLI and for web and match jobs, with the detector at `--imgsz 1920`
(T-86). On the panel that pair scores F1@10 .809 dev / .891 confirm against .755 / .829 for the previous 1280 +
`online`, paired intervals excluding 0 ([Ball benchmark](ball-bench.md)).

- `consensus`: the vote of `online`, `bidirectional` and `viterbi`; a frame keeps a ball only when two of them agree.
- `bidirectional`: the online tracker run forwards and backwards in time, keeping the better supported answer per
  frame. It fixes tracks that start on a confident false positive.
- `viterbi`: the best single path through all of the clip's candidates. The most precise; gives up the most recall.
- `online`: the streaming tracker described above, and the only one fit for live output. `--ball-*` thresholds
  configure it alone; giving one with another tracker is an error.

The first three need the whole clip and use their own tuned defaults. All four write the same `ball_track.jsonl`.
Nothing in this repo produces live output today: the web app processes uploaded or pre-cut files.

### Speed and GPU memory

Measured on the RTX 2070 (8 GB) on 2026-12-28 while the web server held 2.5 GB: three broadcast segments (2003 to
4556 frames, 1080p and 720p), `run_inference` without calibration or overlay.

| `--imgsz` | tracker | `--batch-size` | frames/s | process GPU memory (peak) |
|---|---|---|---|---|
| 1280 | online | 8 | 20.6 to 22.1 | 1.9 GB |
| 1920 | consensus | 8 | 9.2 to 9.5 | 4.7 GB |
| 1920 | consensus | 4 (default) | same as 8 (320 frames) | 2.5 GB |

## Known limits

- Broadcast cuts break tracks: players get new ids and the ball track restarts.
  Run per shot clip (see `split_broadcast_segments.py`) for best results.
- Ball recall is about 0.6 on held-out clips; the tracker recovers some of the
  rest. See [Ball tracking evaluation](ball-tracking-eval.md) for scored numbers
  against human ball marks.
- A persistent false positive can capture the ball track. In the 60-frame demo the
  track sat on a player's head at confidence 0.7-0.8 for 50 frames while the
  camera panned; nothing here checks whether the "ball" moves with a player.
- No team assignment and no re-identification. Pitch projection exists but is opt-in (see
  [Calibration and pitch positions](#calibration-and-pitch-positions)).
- Without a GPU the detector runs at well under 1 frame per second.

### Open decisions / revisit later

Each open item below has a `NOTE(revisit)` comment in the code where the decision lives (the last item is already fixed, so it has none).

- **Ball start threshold (0.6).** A track only starts on a detection of 0.6 or
  more, because the 0.5-0.6 band is only about 42% precise. This and the other
  tracker numbers are starting points, not tuned. Re-tune once the ball
  evaluation (T-10) gives real scores.
- **No guard against a ball stuck on a player.** If the detector keeps finding a
  "ball" on a player's head, the tracker follows it. We chose not to add a guard
  before there is ground truth to test it against. Revisit as T-34 once T-10
  exists.
- **The ball tracker is outside the `BallTracker` protocol.** That protocol hands
  over pixels, this tracker consumes detections. Revisit if a second
  detections-based tracker appears.
- **`ball_track.jsonl` has no shared schema.** It stays a documented minimal
  format until the projection step needs to read it.
- **Labeller detector ignored `predict_kwargs` (fixed).** `predict_from_path`
  in the labeller's detector used to skip the configured confidence and image
  size. That was fixed in a separate change (PR #29, merged), so the labeller
  detector now honours them.
