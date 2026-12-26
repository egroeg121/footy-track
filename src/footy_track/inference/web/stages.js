// Where a job and each of its clips are: tracking and calibration as separate stages. Used by every page.
// Works with job.json from both kinds of server: with ``stages.calibrate`` and ``clip.calibration`` (tracking first,
// calibration afterwards) and without (each clip is tracked then calibrated before it counts as finished, and
// ``stages.track.clips_done`` counts finished clips).

// key -> label; the order is the legend's
const CLIP_STATES = {
  calibrated: "calibrated",
  calibrating: "calibrating",
  tracked: "tracked",
  calfail: "calibration failed",
  tracking: "tracking",
  detected: "detected, roles to come",
  waiting: "waiting",
  failed: "tracking failed",
};
const CAL_BAD = ["failed", "not_calibrated"];

function clipState(c) {
  if (c.status === "failed") return "failed";
  if (c.status === "queued") return c.detected ? "detected" : "waiting";
  if (c.status === "running") return !c.calibration && c.phase === "calibrating" ? "calibrating" : "tracking";
  if (c.calibration) {  // separate calibration stage
    if (c.calibration.status === "running") return "calibrating";
    if (c.calibration.status === "failed") return "calfail";
    if (c.calibration.status === "queued") return "tracked";
  }
  const cal = c.summary && c.summary.calibration;
  if (!cal || cal.status === "off") return "tracked";
  return CAL_BAD.includes(cal.status) ? "calfail" : "calibrated";
}

// the clip has an overlay video to watch
function clipViewable(c) { return c.status === "done"; }

function clipCounts(clips) {
  const n = {};
  for (const c of clips) { const s = clipState(c); n[s] = (n[s] || 0) + 1; }
  return n;
}

function wantsCalibration(job) {
  return !!(job.stages.calibrate || job.stages.rig || (job.options && job.options.calibrate));
}

// [{label, done, total, failed, state: ""|"active"|"done"|"failed", note}] for tracking and calibration
function workStages(job) {
  const trk = job.stages.track, cal = job.stages.calibrate;
  const clips = Array.isArray(job.clips) ? job.clips : null;  // the job list sends `clips` as a count
  const over = ["done", "failed", "cancelled"].includes(job.status);
  const n = clips ? clipCounts(clips) : {};
  const stage = (label, done, total, failed, running, note) => ({
    label, done, total, failed: failed || 0, note: note || "",
    state: total && done >= total ? (failed >= total ? "failed" : "done")
      : running ? "active" : over && total ? "failed" : "",
  });
  // person-only: every clip is detected before any is tracked to the end, so show that pass while it lasts
  const detection = trk.status === "running" && trk.clips_detected != null
    ? [stage("Detection", trk.clips_detected, trk.clips_total, 0, true)] : [];
  if (cal) {
    const out = [...detection, stage("Tracking", trk.clips_done, trk.clips_total, n.failed, trk.status === "running")];
    out.push(stage("Calibration", cal.clips_done, cal.clips_total || trk.clips_total, n.calfail, cal.status === "running" || !!n.calibrating));
    return out;
  }
  if (!wantsCalibration(job)) return [...detection, stage("Tracking", trk.clips_done, trk.clips_total, n.failed, trk.status === "running")];
  // old job.json: a clip counts in clips_done only once tracking AND calibration are over
  if (!clips) return [stage("Tracked + calibrated", trk.clips_done, trk.clips_total, 0, trk.status === "running")];
  const tracked = (n.tracked || 0) + (n.calibrated || 0) + (n.calfail || 0) + (n.calibrating || 0);
  return [
    stage("Tracking", tracked, trk.clips_total, n.failed, trk.status === "running"),
    stage("Calibration", (n.calibrated || 0) + (n.calfail || 0), trk.clips_total, n.calfail, !!n.calibrating),
  ];
}

function stageText(s) {
  return s.label + (s.total ? " " + s.done + "/" + s.total : "") + (s.failed ? " (" + s.failed + " failed)" : "");
}

function stageChips(job) {
  return workStages(job).map((s) => el("span", { class: "stage " + s.state }, stageText(s)));
}

function renderStages(box, job, uploadPct) {
  box.replaceChildren();
  const cls = (s) => (s === "done" ? "done" : s === "running" ? "active" : s === "failed" ? "failed" : "");
  box.append(
    el("span", { class: "stage " + (uploadPct == null || uploadPct >= 100 ? "done" : "active") }, "Uploading"),
    el("span", { class: "stage " + cls(job.stages.segment.status) }, "Cutting"),
  );
  if (job.stages.rig) box.append(el("span", { class: "stage " + cls(job.stages.rig.status) }, "Camera rig"));
  box.append(...stageChips(job));
  if (job.stages.stitch && job.stages.stitch.status !== "skipped")
    box.append(el("span", { class: "stage " + cls(job.stages.stitch.status) }, "Full video"));
}

// Short plain-language line for where a job is now.
function stageLine(job) {
  const seg = job.stages.segment, trk = job.stages.track;
  if (job.status === "queued") return "Waiting for the GPU (another job may be running)";
  if (job.status === "cancelled") return "Cancelled";
  if (job.status === "failed") return "Failed";
  if (seg.status === "running") return "Cutting the video into shots";
  if (job.stages.stitch && job.stages.stitch.status === "running") return "Building the full video";
  if (job.status === "done") {
    const st = job.stages.stitch;
    return "Done: " + trk.clips_total + " clips" +
      (st && st.status === "failed" ? " (the full video could not be built; clips are fine)" : "");
  }
  const clips = Array.isArray(job.clips) ? job.clips : [];
  const bits = [];
  const ids = (state) => clips.filter((c) => clipState(c) === state).map((c) => c.id);
  const tracking = ids("tracking"), calibrating = ids("calibrating");
  if (tracking.length) bits.push("Tracking clip " + tracking[0]);
  if (trk.phase === "fitting kits") bits.push("Learning the match's kit colours from all the clips");
  const detected = ids("detected").length;
  if (detected && !job.kit_model) bits.push(detected + " of " + trk.clips_total + " clips detected, waiting for the match's kits");
  if (calibrating.length === 1) bits.push("Calibrating the camera for clip " + calibrating[0]);
  if (calibrating.length > 1) bits.push("Calibrating " + calibrating.length + " clips at once");
  if (job.stages.rig && job.stages.rig.status === "running") bits.push("Estimating the camera rig for this ground");
  const viewable = clips.filter(clipViewable).length;
  if (viewable) bits.push(viewable + " clip" + (viewable === 1 ? "" : "s") + " ready to watch");
  return bits.join(". ") || "Running";
}

// "12 calibrated, 3 calibrating, ..." of the clips in a full job
function clipSummary(clips) {
  const n = clipCounts(clips || []);
  return Object.keys(CLIP_STATES).filter((k) => n[k]).map((k) => n[k] + " " + CLIP_STATES[k]).join(", ");
}

if (typeof module !== "undefined") {
  module.exports = { CLIP_STATES, clipState, clipViewable, clipCounts, workStages, stageText, stageLine, clipSummary };
}
