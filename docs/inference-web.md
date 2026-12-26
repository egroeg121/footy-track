# Inference web app

Upload a match video in the browser. The app cuts it into broadcast shots, tracks
the players, referees and ball on every shot, and shows each result as an overlay
video with a short summary. It also stitches the whole upload back together into
one "Full video": boxes on the broadcast shots, plain footage for everything the
cutter dropped, in the original order. It is a front end for the existing pipeline: the
cutting is `scripts/split_broadcast_segments.py` and the tracking is
`run_inference` (see [Inference pipeline](inference.md)). Nothing about the
tracking itself is new.

!!! warning "Read the output with care"
    Ball recall is about 0.6, and the ball track can lock onto a false positive
    (for example a player's head) and follow it. Players and referees are tracked
    frame to frame only, with no team and no re-identification. Tracks restart at
    every broadcast cut. The results page repeats this in a banner.

## How a job flows

```mermaid
flowchart LR
    U[Browser upload] --> S[Save file<br/>check it opens]
    S --> Q[Queue]
    Q --> C["Cut into shots<br/>split_broadcast_segments"]
    C --> T["Per clip: run_inference<br/>with overlay"]
    T --> E["Re-encode overlay<br/>to H.264"]
    E --> L["Work out the timeline<br/>tracked clips + gaps"]
    L --> F["Stitch full.mp4<br/>overlay clips + plain gaps"]
    F --> R[Results page]
    F -. "stitch fails: job still done,<br/>per-clip results kept" .-> R
```

Jobs run one at a time on a single worker thread, because there is one GPU. A
second upload waits in the queue ("Waiting for the GPU"). The detector is loaded
once and reused for every clip. A clip that fails (for example out of GPU memory)
is marked failed and the other clips still finish.

## Stages and clip states

Tracking and calibration are shown as two stages, each with its own `k/N`, on the upload page, the jobs list and the job
page; each clip button is coloured by its state (waiting, tracking, tracked, calibrating, calibrated, calibration
failed, tracking failed) and a clip can be watched as soon as it is tracked. The logic is `web/stages.js`. It reads
`stages.calibrate` and `clip.calibration` where the server writes them. For older job files a clip only counts in
`stages.track.clips_done` once tracking and calibration are both over, so the jobs list (which has no per-clip data)
says "Tracked + calibrated k/N" for them.

## The long view (whole match)

`/infer/jobs/<id>/long` plays the original video and draws boxes, ball, pitch lines and the 2D pitch map in the browser
for the moments inside a processed clip. A timeline shows which parts of the match have clips, and it links to and from
the clip view. Clip frame `k` is original frame `round(start_s * fps) + k + frame_offset`.

- Uploads and whole-video jobs play their own input (`/api/jobs/<id>/source.mp4`; mp4, mov, m4v, webm only).
- Pre-cut held-out jobs need the original match. List it in `FOOTY_MATCH_VIDEOS` (default
  `<data root>/match_videos.json`): `{"<key>": {"path": "...", "frame_offset": 1}}`. Write entries with
  `python -m footy_track.scripts.build_match_video_map`, which checks fps, frame count and pictures at clip
  boundaries, and finds `frame_offset`.
- The labeller's `/infer` proxy answers `/infer/api/match-info|match-video/<key>` itself when its own machine lists the
  match, so the matches need not be copied to the GPU box. Opened directly on the GPU box (port 8080), the long view
  only has a video if that box lists the match too.

Page scripts and styles are served as `...?v=<content hash>`, so a changed file always has a new URL.

## The full video

The cutter keeps only broadcast shots of at least a couple of seconds. Replays,
crowd shots and short stretches are thrown away, so the clips alone do not add up
to the match. To watch the whole upload in order, the app builds one `full.mp4`
per job once tracking is finished:

- every tracked clip is shown as its overlay (boxes, ids, ball trail);
- every stretch the clips do not cover (before the first clip, between clips,
  after the last) is copied from the original upload as plain footage, with no
  boxes;
- a clip that failed to track, and the part of a clip that was not tracked
  because of the quick-run fields, also show as plain footage.

No detection or tracking runs on the plain stretches, so they cost only an
encode. The results page opens on the "Full video" view by default. Under the
player is a bar showing tracked (blue) and cutaway (dark) stretches; click it to
jump, and a small "cutaway - not tracked" label appears while a plain stretch is
playing. The per-clip views and downloads are unchanged, and `full.mp4` has its
own download button.

Details that matter:

- **Frame exact.** Cuts are made in frame numbers, not rounded seconds, so
  `full.mp4` has the same number of frames as the upload and every frame is in
  its original place. A clip starts at its start time times the frame rate, and
  the plain stretches are what is left between the clips.
- **No sound.** Audio is dropped. The overlay clips never had any, and keeping
  the original track in step with a re-cut video is not worth the risk of drift.
- **Re-encoded.** Every piece is encoded again with the same settings (H.264,
  yuv420p, no B-frames, even width and height, the upload's frame rate) so the
  pieces join cleanly. Tracked clips are therefore encoded twice (once for the
  overlay, once here) and are slightly softer than the per-clip overlay download.
  The size is similar to the upload for the plain parts. `ffmpeg` 5.1 or newer
  is needed.
- **Timeline.** `job.json` (and `GET /infer/api/jobs/<id>`) has a `timeline`: a
  list of spans in time order with `start_s`, `end_s`, `start_frame`,
  `end_frame`, `kind` (`tracked` or `skipped`) and `clip` (the clip id for a
  tracked span, otherwise null). The spans cover the whole video without gaps.
  Odd frame rates such as 29.97 are handled exactly.
- **Failure is not fatal.** If stitching fails (no `ffmpeg`, disk full, anything
  else) the job is still "done", the `stitch` stage is marked failed with a
  message, the timeline is kept and all per-clip results work. The results page
  then simply has no "Full video" button. Cancelling the job also stops a stitch
  in progress.
- `GET /infer/api/jobs/<id>/full.mp4` downloads it, with the same token rules as
  every other download; it answers 404 when there is none (older jobs, failed
  stitch).
- The cutter decides where shots start and end, so a boxed stretch can begin or
  end a few frames away from where a human would cut. The stitch only follows
  what the cutter recorded.

## Preview quality (for slow networks)

The full-quality videos are large: a 1080p overlay is about 5.7 Mbit/s, so a 20
second clip is roughly 15 MB. On a slow or flaky connection (weak Wi-Fi, a phone
on a bad link) the browser can receive that slower than it plays. Safari in
particular then shows the first frame and sits there with the duration shown as
"--:--".

So the app can also make a small **preview** copy of every overlay and of the
full video:

- about 720p (the same shape as the original, never enlarged), H.264, about
  1 to 1.5 Mbit/s, no sound, the same number of frames and the same frame rate;
- written with the index at the front of the file, so playback starts before the
  download has finished;
- made right after each clip's overlay and after the full video is stitched, as
  `overlay_preview.mp4` (per clip) and `full_preview.mp4` (whole job), next to the
  full-quality files, which are never replaced.

On the results page a **Quality: Preview (fast) / Full** switch sits under the
player. It defaults to Preview whenever one exists, remembers your choice in the
browser, and keeps your place in the video when you switch. It applies to both
the "Full video" view and each clip. The download buttons always include the
full-quality files; the preview files are offered as extra downloads.

It is a server option, on by default. Turn it off with
`FOOTY_INFERENCE_PREVIEW=0` or `--no-preview` if you only use fast networks and
want to save the (small) extra encode time and disk space. `GET
/infer/api/config` reports `preview: true` or `false`, and each job lists the
state of its previews (`preview` on a clip, `full_preview` on the job: `done`,
`failed` or `off`).

A preview is a convenience, so it can never break a job: if making one fails
(no `ffmpeg`, disk full) the clip and the job still finish, the failure is logged
and recorded in the job, and the page simply shows no quality switch for that
video. Cancelling a job also stops a preview in progress. Jobs made before this
option existed have no previews and work as before (the switch is hidden).

## Run it on the GPU machine

The app is meant to run on the machine that has the GPU and the detector
weights, and to be opened from other devices over a private network such as
Tailscale. There is no remote-job plumbing: the browser talks straight to the
app.

```bash
# on the GPU machine, in the repo, with the project environment
make infer-web HOST=0.0.0.0 PORT=8080
# or
python -m footy_track.inference.web --host 0.0.0.0 --port 8080
```

Then open `http://<the machine's private name or address>:8080/infer` from a
laptop or phone on the same private network. On WSL, run it inside the WSL
distro; reaching it through Tailscale needs Tailscale to be running where the
app is listening (inside WSL, or on the Windows host with the port forwarded).
Do not forward the port to the public internet.

Needs: the detector checkpoint (`CURRENT_BEST_DETECTOR_CHECKPOINT`, not in git),
the broadcast classifier weights, and `ffmpeg` on the PATH (to cut clips and to
make the overlay playable in browsers). Without the checkpoint the app refuses to
start and says where it looked.

Notes that matter on the WSL box:

- If the WSL virtual machine is down, nothing answers. That looks like a network
  problem but is not one; start WSL from the Windows side first.
- The app does not use dataloader workers, so the "workers must be 0" training
  rule does not apply to it. It runs detection in the app process.
- Run it in `tmux` so it survives an ssh disconnect.

### Try it without a GPU

`make infer-web-fake` (or `FOOTY_INFERENCE_FAKE=1`) swaps in a fake detector and a
cutter that just makes fixed 100-frame chunks, leaving a 25-frame gap after each
one (so there are cutaways to stitch), so the whole flow can be tried with no
weights. **Development only**: the boxes it draws are invented and the
chunks are not broadcast shots. The upload page shows a banner while it is on.

## Using it

- **Upload** (`/infer`): drop a file. The page shows uploading, cutting, then
  "tracking clip i of n". Optional quick-run fields cap the frames per clip or
  take every Nth frame.
- **Jobs** (`/infer/jobs`): all jobs, with status and delete.
- **Results** (`/infer/jobs/<id>`): watch the "Full video", or pick a clip and watch its overlay, read the
  summary (frames, fps, player and referee tracklets, ball detected, interpolated
  and none), and download the overlay, the cut clip, `detections.jsonl`,
  `tracklets.jsonl`, `ball_track.jsonl` and `summary.json`. Formats are in
  [Inference pipeline](inference.md#outputs).

The same API works from a script. Upload is the raw file as the request body:

```bash
curl --data-binary @match.mp4 "http://host:8080/infer/api/jobs?name=match.mp4&max_frames=200"
curl http://host:8080/infer/api/jobs/<id>
```

### Pitch positions (calibration)

Tick "Pitch positions" on the upload page (or pass `calibrate=true&ground=emirates|vitality|auto` to
`POST /infer/api/jobs` and `/api/demo`; `POST /infer/api/heldout/<key>` takes `calibrate`, `ground` (default
`auto`, taken from the match name) and `estimate_rig`). An unknown `ground` is a 400. The job gets a "Camera
rig" stage: a known ground, else a rig estimated label-free from the footage (the job's clips when there are 4 or
more, otherwise, or if that gives no rig, frames from across the whole upload; no ground needed, adds a few minutes),
else the generic prior. Each clip then shows a calibrating phase. The rig and its confidence are shown on
the results page and in `job.json` (`rig`).

The results page gets a "Pitch view" next to the video: a top-down 2D pitch and an orbitable 3D pitch
(Three.js r147, vendored in `inference/web/vendor/`, no CDN), both following the video time (in the full
video view, the time inside the chosen clip). Players are drawn in their team's kit colour (grey when
unsure; all blue on results without `teams.json`), referees orange, the ball yellow with a short trail.
The dashed outline is the part of the pitch the camera sees; the corner of the 2D view counts players
and referees. The overlay video shows the found pitch lines behind the people. The ring under a person is the position uncertainty. A dashed ball means its height is
unknown; an airborne ball has a shadow dot and a stick labelled `z +- sigma`. A banner states the
calibration state of the current frame and calls out a low-confidence rig. All asset and data URLs are
under `/infer/static/...` and `/infer/api/...`, so it works through the labeller `/infer` proxy. Data per
clip: `calibration.json`, `calibration_frames.jsonl`, `pitch_positions.jsonl` (formats in
[Inference pipeline](inference.md#calibration-and-pitch-positions)).

### Demo clip

To let a visitor see the pipeline in one click, point the app at a sample video
kept on the server (not in git):

```bash
FOOTY_INFERENCE_DEMO_CLIP=/path/to/sample.mp4 make infer-web
# or: python -m footy_track.inference.web --demo-clip /path/to/sample.mp4
```

The upload page then shows a "Try a demo clip" button. It starts a normal job
from a copy of that file (cut, track, overlay), with no upload, and honours the
quick-run fields. If the variable is unset or the file is missing, the button is
hidden. The server path is never sent to the browser; `GET /infer/api/config`
reports only `demo` (true or false) and, when true, `demo_name` and
`demo_duration_s`. From a script:

```bash
curl -X POST "http://host:8080/infer/api/demo?max_frames=200"
```

It needs the same token as the rest of the API, and answers 404 when no demo
clip is available.

## Running a whole match

A match run is an ordinary inference job, started one of two ways:

- the **Run inference** button on the labeller's `/matches` page;
- `python -m footy_track.inference.run_match <match key> [--max-clips N] [--no-calibrate] [--fresh]`.

Both work for any match, held-out or not, whose segments are cut (`<match>/split_video_broadcast_frames/`
with `segments.json`). The GPU machine only holds what it has been given, so the segments and the match
split register are first copied to it (`rsync` into its `FOOTY_DATA`; settings in `inference/run_match.py`),
then `POST /infer/api/matches/<key>` starts the job. It shows on the jobs page and is saved to shared
storage like any job. A match already queued or running is not started twice, and a finished result with the
same cut, code, weights and options is reused. Whole matches never go to the merlin CPU fallback. A
run limited to some frames or clips shows as partial on the Matches page.

## Held-out matches

The upload page also lists the **held-out matches** of the match split register
(`FOOTY_MATCH_SPLITS`, loaded with `footy_track.match_splits.load_register`; entries
with `"split": "heldout"`), so one can be run without uploading. For each match the
server looks under `<FOOTY_DATA, default /mnt/storage/footy_data>/<match key>/`:

1. `split_video_broadcast_frames/<key>_segNNN.mp4`: the pre-cut broadcast clips. The
   job **skips the cutting stage** and tracks these directly (symlinked into the job
   folder, never copied or moved). There is no whole video, so the "Full video" stage
   is skipped too. Clip times come from `segments.json` when it is there, otherwise they
   are running offsets in clip order (not match time).
2. else `proxy_1080p25/*`, then `original_video/*`: one whole video, cut like an upload.
3. else the match is listed greyed out ("no video found").

Currently every held-out match resolves to option 1 (including `arsenal_nottinghamforest`,
which has both; the pre-cut clips are preferred as they are the same shots the labels use).

- `GET /infer/api/heldout` -> `{"matches": [{key, name, source, clips, note, usable}], "error"}`.
  `error` is set (and `matches` empty) if the register is missing or invalid.
- `POST /infer/api/heldout/<key>?max_frames=&stride=&max_clips=` -> 201 and the job, like
  `/api/demo`. 404 if the key is not held-out, 409 if it has no video. `max_clips` (clip
  sources only) tracks just the first N clips; combine with `max_frames` for a quick run.

Same token rules as the rest of the API; server paths are never sent to the browser.

### Reuse of finished results

`POST /infer/api/heldout/<key>` does not recompute what it already has. If a **done** job on
this instance has the same match key, the same options (`max_frames`, `stride`, `max_clips`,
`calibrate`, `ground`, `estimate_rig`, normalised: calibration keys only count when
`calibrate` is on, `max_clips` only for pre-cut clip sources), the same **code version** and
the same **weights identifier**, it is returned with **200** and `"reused": true` (the body is
the job). Otherwise a new job starts (**201**, `"reused": false`). `?fresh=1` always starts a
new job.

- Code version: the git sha of the running checkout (`git rev-parse HEAD` next to the
  package), overridable with `FOOTY_INFERENCE_CODE_VERSION` for a non-git deployment. A
  checkout with modified tracked files is `<sha>-dirty`.
- Weights identifier: `<file name>:<size>:<mtime>` of the detector checkpoint (`fake-detector`
  in `--fake`).
- **Fail safe:** if the sha is unavailable or dirty, or the weights are unknown, nothing is
  ever reused. Changing the code or weights makes old results stale on purpose; they stay
  viewable, they are just not reused.
- `GET /infer/api/heldout/<key>/latest?<same options>` -> `{"job": {id, name, created,
  finished, params} | null, "reuse_enabled"}`; the upload page uses it for "Open latest
  result" and the "Run again (recompute everything)" button (`fresh=1`).

### Re-running a job

`POST /infer/api/jobs/<id>/rerun` starts a **new** job from the same source with the same
options; the old job and results are untouched. Optional overrides, as query parameters
and/or a JSON body (body wins; `null` clears a cap): `calibrate`, `ground`, `max_frames`,
`stride`, `max_clips`, `estimate_rig`. Uploads and demo jobs reuse the stored input (hard
link, or a copy across filesystems, so deleting the old job is safe); held-out jobs resolve
the match key again. The job page has a Re-run button with a small options form and shows
"re-run of <id>". Jobs created before this feature have no `provenance` and return
**409** ("cannot be re-run"); 404 for an unknown job.

`job.json` gains `provenance`: `source` (`kind` upload / demo / heldout, plus `key` and
`input_kind` for held-out), `params` (normalised options), `code_version`,
`package_version`, `weights_id`, `rerun_of`. Through the labeller proxy the rerun goes to the
backend that owns the source job (no fallback elsewhere, the input lives there) and the new
job's owner is registered from the response.

### Remembering your place

The upload page keeps the last job id in `localStorage` and, on load, shows it with an
"Open results" link and status (or says it no longer exists, or that its backend is
offline), plus a "Recent jobs" list of the last 8 from `/api/jobs`.

## Link from the labeller home page, and the `/infer` proxy

The labeller reverse-proxies `/infer/*` (`labeller/infer_proxy.py`), so
`http://merlin:8011/infer` works even though the app runs on the desktop GPU box. The home
page **Inference** card links to the relative `/infer`; set `FOOTY_INFER_URL` (a full URL) in
the labeller's environment only to override that (`GET /api/links` reports it).

| Variable (labeller) | Default | Meaning |
|---|---|---|
| `FOOTY_INFER_UPSTREAM` | `http://100.74.96.107:8080` | Primary: the desktop GPU app (backend `desktop-gpu`) |
| `FOOTY_INFER_FALLBACK` | `http://127.0.0.1:8090` | Fallback: a CPU instance on merlin (backend `merlin-cpu`); `off` disables |

- Uploads (up to 8 GB) and videos are streamed, never buffered; `Range` requests work (206).
  Tokens and cookies are forwarded; redirects are passed on with `Location` rewritten.
- **Backend choice.** A cached (8 s) `GET /infer/api/config` health check on the primary picks the
  backend for new work (pages, held-out list, new jobs). If the primary refuses the connection the
  request falls through to the fallback. Both down gives a 503 "Inference box (desktop) is offline".
- **Jobs live on the instance that ran them.** Requests for an existing job go to the instance that
  owns it (remembered per job id; unknown ids try the preferred backend, then the other on 404).
  `GET /infer/api/jobs` merges both lists, and every job gets `"backend": "desktop-gpu" | "merlin-cpu"`.
  The owner map is in memory: after a labeller restart it is relearnt from the list or by the 404 retry.
  If the owner is down its jobs answer 503 (they are not on the other machine).
- `GET /infer-proxy/status` reports the active backend. When the fallback is active the proxy injects a
  banner into the HTML pages: "Desktop is offline: running on merlin CPU, expect it to be very slow;
  use Max clips / Max frames".

### The merlin CPU fallback

`deploy/footy-infer-web-cpu.service` is a systemd user unit running the same app on
`127.0.0.1:8090` with `FOOTY_INFERENCE_DEVICE=cpu`, `nice -n 10` and 4 threads, jobs under
`~/footy-infer-cpu/runs/web`. merlin has the data root (`/mnt/storage/footy_data`) and the weights
(`/mnt/storage/models/rtdetr_1920_v11/best.pt`), so every held-out match is runnable there. Install
(once; nothing does this automatically):

```bash
mkdir -p ~/.config/systemd/user
cp deploy/footy-infer-web-cpu.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now footy-infer-web-cpu   # or just `start` to run it on demand
```

The proxy needs `httpx` in the labeller's venv (declared in `pyproject.toml`). CPU inference is
very slow: use Max clips / Max frames.

## Settings

Environment variables, with command-line flags that win over them.

| Variable | Flag | Default | Meaning |
|---|---|---|---|
| `FOOTY_INFERENCE_JOBS_DIR` | `--jobs-dir` | `runs/web` | Where jobs are stored |
| `FOOTY_INFERENCE_WEIGHTS` | `--weights` | `CURRENT_BEST_DETECTOR_CHECKPOINT` | Detector checkpoint |
| `FOOTY_INFERENCE_DEVICE` | `--device` | auto (cuda, mps, cpu) | Detector device |
| `FOOTY_INFERENCE_MAX_UPLOAD_MB` | `--max-upload-mb` | 8192 | Upload size limit |
| `FOOTY_INFERENCE_TOKEN` | none | unset | Optional shared token, see below |
| `FOOTY_INFERENCE_DEMO_CLIP` | `--demo-clip` | unset | Sample video for the demo button |
| `FOOTY_INFERENCE_PREVIEW` | `--preview` / `--no-preview` | on | Also make small preview videos for slow networks |
| `FOOTY_MATCH_SPLITS` / `FOOTY_DATA` | none | `/mnt/storage/footy_data/...` | Split register and data root for the held-out list |
| `FOOTY_INFERENCE_CODE_VERSION` | none | git sha | Code version recorded and matched for reuse (set it if the checkout is not git) |
| `FOOTY_INFERENCE_KEEP_JOBS` | `--keep-jobs` | unset (off) | Retention: keep only the newest N finished jobs |
| `FOOTY_INFERENCE_KEEP_DAYS` | `--keep-days` | unset (off) | Retention: delete finished jobs older than N days |
| `FOOTY_INFERENCE_FAKE` | `--fake` | off | Dev-only fake detector and cutter |
| `FOOTY_INFERENCE_PUBLISH_DEST` | none | unset (off) | Publish finished jobs (at start and after each job, whatever the destination lacks) to this shared `inference/` directory (local or `host:path`), see [Feature store, 7.2](design/feature_store.md#72-inference-runs-model-output-outside-detection) |

## What is stored

Each job is a folder under the jobs directory with a `job.json` (status of each
stage and clip, the timeline, counts, timings, errors), the upload, the cut clips,
one output folder per clip, `full.mp4` and the optional `full_preview.mp4` (each clip folder also has `overlay_preview.mp4`). Folder and file names are generated; the uploaded file
name is only shown on the page. The state file is rewritten safely, so finished
jobs are still there after a restart. A job that was running during a restart is
marked failed ("the server restarted"), and half-finished uploads are removed.
Deleting a job removes its folder. A running job must be cancelled first.

**Retention is off by default: nothing is ever deleted unless you set
`FOOTY_INFERENCE_KEEP_JOBS` and/or `FOOTY_INFERENCE_KEEP_DAYS`.** When set, finished jobs
(done, failed, cancelled) beyond the newest N, or older than the age, are deleted at startup
and after each job completes. Queued and running jobs are never pruned, nor is the newest
done job of each held-out match. Pruning removes the job folder only; held-out clips and
source videos are symlinked into it and are never touched.

## Limits and failure cases

- **No auth beyond an optional token.** Uploads run on a GPU machine, so only
  expose the app on a private network. If `FOOTY_INFERENCE_TOKEN` is set, the API
  and downloads need it (as `Authorization: Bearer`, `?token=`, or a cookie that
  the pages set after asking once). The HTML pages themselves hold no data. It is
  a single shared secret over plain HTTP, not a login system.
- **Upload size** is capped (default 8 GB) and checked while streaming, so an
  oversized upload is cut off and removed. Accepted extensions: mp4, mov, mkv, ts,
  avi, webm, m4v.
- **Bad file**: if OpenCV cannot open it or read a frame, the upload is rejected
  with a clear message and nothing is kept.
- **No broadcast shots found**: the job fails with an explanation (the cutter keeps
  only broadcast footage of at least two seconds).
- **Overlay playback**: OpenCV writes `mp4v`, which most browsers cannot play. The
  app re-encodes each overlay to H.264 with `ffmpeg`. If `ffmpeg` is missing or
  fails, the original is kept, the results page says so, and you can still
  download it and play it locally.
- **Speed**: RT-DETR at 1280 px needs a GPU. A full match has many clips and takes
  a while; use the quick-run fields for a preview. Cancelling stops at the next
  batch of frames.
- **Full video size and time**: encoding every plain stretch and every tracked
  clip again is CPU work: about 5 seconds for a 40 second 1080p video on the
  GPU machine, so expect on the order of ten minutes for a full match, and disk
  space about the size of the upload. It runs after tracking, so per-clip results appear first.
- One job at a time. Progress on a clip is shown per clip, not per frame.
- Not run end to end with real weights on a GPU as part of writing this; see the
  pull request for what was and was not tested.

## Why a separate app

It is its own small FastAPI app (`footy_track.inference.web`) rather than a
router on the labeller. It is meant to run alone on the GPU machine, and the
labeller imports a large stack that inference does not need. The routes are an
ordinary router (`create_router`), so they can be mounted into the labeller later
if wanted.

## Side fix

`split_broadcast_segments.py` classified frames on a hard-coded `mps` device,
which fails on any non-Apple machine, including the CUDA box this app runs on. It
now uses the same cuda, then mps, then cpu choice as inference.

## Not done yet

- Interactive in-browser overlay (draw the tracks on the original video, toggle
  players and ball) instead of a pre-rendered video.
- A queue across several GPUs or machines.
- Real authentication and per-user jobs.
- Per-frame progress and a live preview while a clip is being tracked.
- Choosing the cutter settings (sample rate, minimum shot length) on the upload
  page.
- Ball-on-player guard and team assignment, which depend on the work listed in
  [Inference pipeline](inference.md#open-decisions-revisit-later).
