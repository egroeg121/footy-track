// The long view: the original match video, with boxes, pitch lines and the pitch map drawn on top for the moments
// inside a processed clip, and a timeline of what is covered. Clip frame k of a clip is original frame
// round(start_s * fps) + k + frameOffset (scripts/build_match_video_map.py checks this against the pictures).
const ZOOM_S = 300;  // width of the "around here" strip
const PLAYER = "#3aa0ff", REFEREE = "#ffb020", UNKNOWN = "#b8b8b8", BALL = "#ffe600";

// ---------------------------------------------------------------- pure helpers (tested)
function clipSpans(job) {
  const fps = (c) => (c.summary && c.summary.video_fps) || (job.video && job.video.fps) || 25;
  return job.clips.map((c) => ({ clip: c, fps: fps(c), startFrame: Math.round(c.start_s * fps(c)),
    start: c.start_s, end: c.end_s })).sort((a, b) => a.start - b.start);
}

// {span, frame} of the clip on screen at original time t (seconds), or null
function locate(spans, t, offset) {
  let lo = 0, hi = spans.length - 1;
  while (lo <= hi) {
    const m = (lo + hi) >> 1, s = spans[m], k = Math.floor(t * s.fps + 1e-3) - s.startFrame - offset;
    if (k < 0) hi = m - 1;
    else if (k >= s.clip.frame_count) lo = m + 1;
    else return { span: s, frame: k };
  }
  return null;
}

// H maps the undistorted image to the pitch; its inverse, row-major
function invert3(h) {
  const [a, b, c, d, e, f, g, i, j] = h;
  const A = e * j - f * i, B = f * g - d * j, C = d * i - e * g, det = a * A + b * B + c * C;
  if (!det) return null;
  return [A, c * i - b * j, b * f - c * e, B, a * j - c * g, c * d - a * f, C, b * g - a * i, a * e - b * d].map((v) => v / det);
}

// pitch metres -> normalised observed image coords (lens model: division, footy_track.calibration.geometry), or null
function pitchToImage(Hinv, k1, x, y) {
  const w = Hinv[6] * x + Hinv[7] * y + Hinv[8];
  if (w <= 1e-9) return null;  // behind the camera
  const u = (Hinv[0] * x + Hinv[1] * y + Hinv[2]) / w, v = (Hinv[3] * x + Hinv[4] * y + Hinv[5]) / w;
  const dx = (u - 0.5) * 2, dy = (v - 0.5) * 2 / ASPECT, disc = 1 - 4 * k1 * (dx * dx + dy * dy);
  if (disc < 0) return null;
  const s = 2 / (1 + Math.sqrt(disc)), out = [0.5 + dx * s / 2, 0.5 + dy * s * ASPECT / 2];
  return Math.abs(out[0] - 0.5) < 1.5 && Math.abs(out[1] - 0.5) < 1.5 ? out : null;
}

// the pitch markings as polylines in metres, sampled about every metre
function pitchPolylines() {
  const L = PITCH_L / 2, W = PITCH_W / 2, out = [];
  const seg = (a, b) => {
    const n = Math.max(2, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1])));
    out.push(Array.from({ length: n + 1 }, (_, i) => [a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n]));
  };
  const arc = (cx, r, a0, a1) => out.push(Array.from({ length: 49 }, (_, i) => {
    const a = a0 + (a1 - a0) * i / 48; return [cx + r * Math.cos(a), r * Math.sin(a)]; }));
  seg([-L, -W], [L, -W]); seg([L, -W], [L, W]); seg([L, W], [-L, W]); seg([-L, W], [-L, -W]); seg([0, -W], [0, W]);
  for (const s of [-1, 1]) for (const [d, w] of [[16.5, 20.16], [5.5, 9.16]]) {
    seg([s * L, -w], [s * (L - d), -w]); seg([s * (L - d), -w], [s * (L - d), w]); seg([s * (L - d), w], [s * L, w]);
  }
  arc(0, 9.15, 0, Math.PI * 2);
  const a = Math.acos(5.5 / 9.15);
  for (const s of [-1, 1]) arc(s * (L - 11), 9.15, s > 0 ? Math.PI - a : -a, s > 0 ? Math.PI + a : a);
  return out;
}

function fmtClock(t) {
  t = Math.max(0, Math.floor(t));
  const h = Math.floor(t / 3600), m = Math.floor(t / 60) % 60, s = String(t % 60).padStart(2, "0");
  return h ? h + ":" + String(m).padStart(2, "0") + ":" + s : m + ":" + s;
}

// ---------------------------------------------------------------- page
function startLongView() {
  const $ = (id) => document.getElementById(id);
  const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d");
  const jobId = location.pathname.split("/").filter(Boolean).at(-2);
  const query = new URLSearchParams(location.search);
  const lines = pitchPolylines(), cache = new Map();
  let job = null, spans = [], offset = 0, duration = 0, stateKey = "", placed = false, map = null, hasVideo = false;
  let drawn = "", frameTime = null;
  renderHeader("Full match");
  $("back").href = "/infer/jobs/" + jobId;

  const now = () => (frameTime != null && !video.paused ? frameTime : video.currentTime || 0);
  function seek(t) {
    if (!hasVideo) return;
    frameTime = null;
    video.currentTime = Math.min(Math.max(t, 0), duration || t);
    refresh();
  }

  // boxes of a clip, fetched once per clip state (calibration adds cameras and teams later)
  function boxesOf(span) {
    const c = span.clip, key = c.id + clipState(c);
    let e = cache.get(key);
    if (!e) {
      e = { data: null };
      cache.set(key, e);
      while (cache.size > 4) cache.delete(cache.keys().next().value);
      api("/jobs/" + jobId + "/clips/" + c.id + "/boxes.json")
        .then((d) => { e.data = d; drawn = ""; refresh(); })
        .catch(() => { setTimeout(() => cache.delete(key), 3000); });
    }
    return e.data;
  }

  function draw(at) {
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!at || !clipViewable(at.span.clip)) return;
    const d = boxesOf(at.span);
    if (!d) return;
    const stride = (job.options && job.options.stride) || 1, k = at.frame - (at.frame % stride);
    const px = Math.max(1, w / 640);
    const H = d.cameras[k], Hinv = H && $("showLines").checked ? invert3(H) : null;
    if (Hinv) {
      ctx.strokeStyle = "rgba(80,230,255,.65)"; ctx.lineWidth = px; ctx.beginPath();
      for (const line of lines) {
        let on = false;
        for (const [x, y] of line) {
          const p = pitchToImage(Hinv, d.k1, x, y);
          if (p) { on ? ctx.lineTo(p[0] * w, p[1] * h) : ctx.moveTo(p[0] * w, p[1] * h); }
          on = !!p;
        }
      }
      ctx.stroke();
    }
    if (!$("showBoxes").checked) return;
    ctx.font = "bold " + Math.round(9 * px) + "px sans-serif"; ctx.textBaseline = "bottom";
    for (const [id, ref, x, y, bw, bh] of d.frames[k] || []) {
      const team = !ref && d.teams && d.teams.tracks[id];
      const colour = ref ? REFEREE : team ? d.teams.colours[team] : d.teams ? UNKNOWN : PLAYER;
      ctx.strokeStyle = "rgba(255,255,255,.85)"; ctx.lineWidth = px * 2.4; ctx.strokeRect(x * w, y * h, bw * w, bh * h);
      ctx.strokeStyle = colour; ctx.lineWidth = px * 1.4; ctx.strokeRect(x * w, y * h, bw * w, bh * h);
      ctx.fillStyle = "#fff"; ctx.fillText(String(id), x * w, y * h - px);
    }
    const b = d.ball[k];
    if (b) {
      ctx.strokeStyle = BALL; ctx.lineWidth = px * 1.6; ctx.beginPath();
      ctx.arc((b[0] + b[2] / 2) * w, (b[1] + b[3] / 2) * h, Math.max(b[2] * w, 6 * px), 0, 7); ctx.stroke();
    }
  }

  async function drawMap(at) {
    const s = at && at.span.clip.summary;
    const has = at && clipViewable(at.span.clip) && s && s.calibration && clipState(at.span.clip) === "calibrated";
    const wanted = $("showMap").checked && spans.some((x) => clipState(x.clip) === "calibrated");
    $("mapPanel").classList.toggle("hidden", !wanted);
    if (!wanted) return;
    if (!map) map = new PitchView($("pitch2d"), null, $("mapNote"));
    if (!has) {
      if (map.key !== null || map.rows.length) { map.key = map.cal = null; map.rows = []; map.setNote(); map.draw2d(); }
      $("mapNote").textContent = at ? "No pitch positions for this clip." : "Outside the clips: nothing to show.";
      return;
    }
    const c = at.span.clip;
    const ok = await map.load(jobId + "/" + c.id, API + "/jobs/" + jobId + "/clips/" + c.id, at.span.fps);
    if (ok !== false) map.update((at.frame + 0.5) / at.span.fps);
  }

  function describe(at, t) {
    if (!at) {
      const next = spans.find((s) => s.start > t);
      return "Not in a clip: no boxes" + (next ? " (next clip in " + fmtClock(next.start - t) + ")" : "");
    }
    const c = at.span.clip, s = clipState(c);
    if (!clipViewable(c)) return "Clip " + c.id + ": " + CLIP_STATES[s] + ", no boxes yet";
    const processed = c.summary && c.summary.frames_processed * ((job.options && job.options.stride) || 1);
    if (processed && at.frame >= processed) return "Clip " + c.id + ": not tracked this far (quick run)";
    return "Clip " + c.id + ": " + CLIP_STATES[s];
  }

  function refresh() {
    if (!job) return;
    const t = now(), at = locate(spans, t, offset);
    const key = (at ? at.span.clip.id + ":" + at.frame : "-" + Math.floor(t)) + stateKey +
      $("showBoxes").checked + $("showLines").checked + $("showMap").checked;
    $("clock").textContent = fmtClock(t) + " / " + fmtClock(duration);
    if (duration) {
      $("overview").querySelector(".lv-head").style.left = (t / duration * 100) + "%";
      $("zoom").querySelector(".lv-track").style.left = ((ZOOM_S / 2 - t) / ZOOM_S * 100) + "%";
      $("windowLabel").textContent = fmtClock(t - ZOOM_S / 2) + " to " + fmtClock(Math.min(t + ZOOM_S / 2, duration));
    }
    if (key === drawn) return;
    drawn = key;
    $("badge").textContent = describe(at, t);
    const link = $("openClip");
    link.classList.toggle("hidden", !at);
    if (at) {
      link.textContent = "Open clip " + at.span.clip.id + " on its own (overlay video, 3D pitch, downloads)";
      link.href = "/infer/jobs/" + jobId + "?clip=" + at.span.clip.id + "&t=" + (at.frame / at.span.fps).toFixed(2);
    }
    draw(at);
    drawMap(at);
  }

  function buildTimeline() {
    for (const id of ["overview", "zoom"]) {
      const track = $(id).querySelector(".lv-track");
      track.replaceChildren();
      if (id === "zoom") track.style.width = (duration / ZOOM_S * 100) + "%";
      for (const s of spans) {
        const seg = el("div", { class: "seg st-" + clipState(s.clip), title: s.clip.id + ": " + CLIP_STATES[clipState(s.clip)] });
        seg.style.left = (s.start / duration * 100) + "%";
        seg.style.width = ((s.end - s.start) / duration * 100) + "%";
        if (id === "zoom" && s.end - s.start > 8) seg.textContent = s.clip.id;
        track.append(seg);
      }
    }
    const n = clipCounts(job.clips);
    $("legend").replaceChildren(el("span", {}, el("span", { class: "key st-none" }), " not in a clip"),
      ...Object.keys(CLIP_STATES).filter((k) => n[k]).map((k) =>
        el("span", {}, el("span", { class: "key st-" + k }), " " + CLIP_STATES[k])));
  }

  // overview: the pointer is the position. zoom strip: drag it like a film strip, or tap a moment.
  function drag(bar, start, move, tap) {
    let from = null;
    bar.addEventListener("pointerdown", (e) => {
      from = { x: e.clientX, t: now(), moved: false };
      bar.setPointerCapture(e.pointerId);
      start(e, bar.getBoundingClientRect());
    });
    bar.addEventListener("pointermove", (e) => {
      if (!from) return;
      from.moved = from.moved || Math.abs(e.clientX - from.x) > 6;
      if (from.moved) move(e, bar.getBoundingClientRect(), from);
    });
    bar.addEventListener("pointerup", (e) => { if (from && !from.moved && tap) tap(e, bar.getBoundingClientRect(), from); from = null; });
    bar.addEventListener("pointercancel", () => { from = null; });
  }
  const goto = (e, r) => { const t = (e.clientX - r.left) / r.width * duration; hasVideo ? seek(t) : openAt(t); };
  const openAt = (t) => {
    const s = spans.find((x) => t >= x.start && t < x.end);
    if (s) location.href = "/infer/jobs/" + jobId + "?clip=" + s.clip.id;
  };
  drag($("overview"), goto, (e, r) => hasVideo && goto(e, r));
  drag($("zoom"), () => {}, (e, r, from) => seek(from.t - (e.clientX - from.x) / r.width * ZOOM_S),
    (e, r, from) => { const t = from.t + ((e.clientX - r.left) / r.width - 0.5) * ZOOM_S; hasVideo ? seek(t) : openAt(t); });

  const toggle = () => (video.paused ? video.play().catch(() => {}) : video.pause());
  $("play").addEventListener("click", toggle);
  video.addEventListener("click", toggle);
  video.addEventListener("play", () => { $("play").textContent = "Pause"; });
  video.addEventListener("pause", () => { $("play").textContent = "Play"; frameTime = null; refresh(); });
  $("back10").addEventListener("click", () => seek(video.currentTime - 10));
  $("fwd10").addEventListener("click", () => seek(video.currentTime + 10));
  const clipStart = (s) => (s.startFrame + offset + 0.5) / s.fps;
  $("nextClip").addEventListener("click", () => {
    const s = spans.find((x) => clipViewable(x.clip) && clipStart(x) > video.currentTime + 0.1);
    if (s) seek(clipStart(s));
  });
  $("prevClip").addEventListener("click", () => {
    const s = spans.findLast((x) => clipViewable(x.clip) && clipStart(x) < video.currentTime - 1.5);
    if (s) seek(clipStart(s));
  });
  $("rate").addEventListener("change", () => { video.playbackRate = +$("rate").value; });
  for (const id of ["showBoxes", "showLines", "showMap"]) $(id).addEventListener("change", refresh);
  for (const ev of ["seeked", "timeupdate", "loadeddata"]) video.addEventListener(ev, () => { if (video.paused) frameTime = null; refresh(); });
  video.addEventListener("loadedmetadata", () => {
    duration = video.duration;
    $("stage").style.aspectRatio = video.videoWidth + " / " + video.videoHeight;
    sizeCanvas();
    buildTimeline();
    place();
  });
  video.addEventListener("error", () => noVideo("The original video could not be loaded."));

  // the time of the frame actually on screen (iOS 15.4+); currentTime runs ahead of it by a frame or so
  if (video.requestVideoFrameCallback) {
    const onFrame = (_n, meta) => { frameTime = meta.mediaTime; refresh(); video.requestVideoFrameCallback(onFrame); };
    video.requestVideoFrameCallback(onFrame);
  } else {
    const loop = () => { if (!video.paused) refresh(); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }
  function sizeCanvas() {
    const w = Math.min(Math.round(canvas.clientWidth * (window.devicePixelRatio || 1)), 1920);
    if (!w || !video.videoWidth) return;
    canvas.width = w; canvas.height = Math.round(w * video.videoHeight / video.videoWidth);
    drawn = ""; refresh();
  }
  window.addEventListener("resize", sizeCanvas);

  function place() {  // the moment the link asked for, once
    if (placed || !spans.length || !hasVideo || video.readyState < 1) return;
    placed = true;
    const s = spans.find((x) => x.clip.id === query.get("clip"));
    if (s) seek(clipStart(s) + (+query.get("t") || 0));
    else if (query.get("at")) seek(+query.get("at"));
    else { const first = spans.find((x) => clipViewable(x.clip)); if (first) seek(clipStart(first)); }
  }

  function noVideo(why) {
    hasVideo = false;
    $("playerBox").classList.add("hidden");
    $("noVideo").textContent = why + " The timeline below still shows which parts of the match have clips: tap one to open it.";
    $("noVideo").classList.remove("hidden");
  }

  async function findVideo() {
    const source = job.provenance && job.provenance.source;
    if (job.precut) {
      const key = (source && source.key) || (job.options && job.options.source_key);
      if ((job.precut.times || []).some((t) => t.length !== 2) || !key)
        return noVideo("This job's clips have no recorded times in the original match, so they cannot be placed on it.");
      const info = await api("/match-info/" + encodeURIComponent(key));
      if (!info.available) return noVideo("The original video of this match is not available on this server.");
      offset = info.frame_offset || 0;
      video.src = API + "/match-video/" + encodeURIComponent(key);
    } else {
      const url = API + "/jobs/" + jobId + "/source.mp4";
      if (!(await fetch(url, { method: "HEAD" })).ok) return noVideo("This job has no original video a browser can play.");
      video.src = url;
    }
    hasVideo = true;
    $("playerBox").classList.remove("hidden");
  }

  async function poll() {
    try {
      const first = !job;
      job = await api("/jobs/" + jobId);
      spans = clipSpans(job);
      $("title").textContent = job.name;
      $("summary").textContent = spans.length
        ? spans.length + " clips, " + Math.round(spans.reduce((s, x) => s + x.end - x.start, 0) / 60) + " min of the match. " + clipSummary(job.clips)
        : "No clips yet.";
      if (!duration && spans.length) duration = spans.at(-1).end;
      const key = spans.map((s) => s.clip.id + clipState(s.clip)).join();
      if (key !== stateKey && duration) { stateKey = key; drawn = ""; buildTimeline(); }
      if (first) await findVideo();
      place();
      refresh();
      $("error").textContent = "";
      if (!["queued", "running"].includes(job.status)) return;
    } catch (e) {
      $("error").textContent = e.status === 404 ? "This job does not exist (deleted?)." : e.message;
      if (e.status === 404) return;
    }
    setTimeout(poll, 4000);
  }
  poll();
}

if (typeof module !== "undefined") {
  module.exports = { clipSpans, locate, invert3, pitchToImage, pitchPolylines, fmtClock };
} else {
  startLongView();
}
