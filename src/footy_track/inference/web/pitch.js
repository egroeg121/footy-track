// Pitch view of the inference results page: a top-down 2D pitch and an orbitable 3D pitch, both driven by
// pitch_positions.jsonl and synced to the video clock. Plain scripts, no CDN: three.js is vendored in vendor/.
// Pitch frame (metres): origin at the centre spot, +x along the long axis, +y toward the far touchline, z up.
// All user-controlled text goes through textContent. See docs/inference-web.md.
const PITCH_L = 105, PITCH_W = 68;
const TRAIL = 16;
const STATE_TEXT = {
  accepted: "calibration confirmed by the pitch lines",
  unconfirmed: "calibration NOT confirmed by the pitch lines here: positions are rough",
  low_quality: "calibration too poor here: nothing projected",
  not_main_camera: "not the main camera: nothing projected",
  no_calibration: "no calibration for this frame: nothing projected",
};
const STATUS_TEXT = {
  ok: "Calibrated", low_confidence: "Calibrated, LOW confidence", not_calibrated: "Not calibrated",
  failed: "Calibration failed", off: "Calibration off",
};

class PitchView {
  constructor(box2d, box3d, note) {
    this.c2 = box2d; this.c3 = box3d; this.note = note;
    this.rows = []; this.cal = null; this.cur = -1; this.fps = 25; this.t0 = 0;
    this.cache = new Map(); this.key = null; this.gl = null; this.pool = new Map();
    this.canvas = el("canvas", { width: 840, height: 560 });
    this.c2.replaceChildren(this.canvas);
    this.ctx = this.canvas.getContext("2d");
    this.draw2d();
  }

  // Load a clip's artifacts (cached). Resolves to false when the job has none (calibration was off).
  async load(key, baseUrl, fps) {
    if (this.key === key && this.rows.length) return true;
    this.key = key;
    let entry = this.cache.get(key);
    if (!entry) {
      entry = (async () => {
        const [cr, pr] = await Promise.all([fetch(baseUrl + "/calibration.json"), fetch(baseUrl + "/pitch_positions.jsonl")]);
        const cal = cr.ok ? await cr.json() : null;
        const rows = pr.ok ? (await pr.text()).split("\n").filter(Boolean).map((l) => JSON.parse(l)) : [];
        return { cal, rows };
      })();
      this.cache.set(key, entry);
    }
    const { cal, rows } = await entry;
    if (this.key !== key) return false;
    this.cal = cal; this.rows = rows; this.fps = fps || 25; this.cur = -1;
    this.t0 = rows.length ? rows[0].frame_index : 0;
    this.buildGL();
    this.setNote();
    this.update(0);
    return !!cal;
  }

  setNote() {
    const c = this.cal;
    if (!c) { this.note.textContent = ""; return; }
    const parts = [STATUS_TEXT[c.status] || c.status];
    if (c.rig) parts.push("rig: " + c.rig.source + (c.rig.ground ? " (" + c.rig.ground + ")" : "") + ", confidence " + c.rig.confidence);
    if (c.frames) parts.push(Math.round(c.frames.accepted_frac * 100) + "% of frames confirmed, " +
      Math.round(c.frames.projectable_frac * 100) + "% projected");
    this.note.textContent = parts.join(" | ") + (c.reasons && c.reasons.length ? " | " + c.reasons.join("; ") : "");
    this.note.className = "muted" + (c.status === "ok" ? "" : " warn");
  }

  // video time in seconds of the source clip -> the latest row at or before that frame
  update(secs) {
    if (!this.rows.length) { this.draw2d(); return; }
    const target = this.t0 + secs * this.fps;
    let lo = 0, hi = this.rows.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (this.rows[m].frame_index <= target) lo = m; else hi = m - 1; }
    if (lo === this.cur) return;
    this.cur = lo;
    this.draw2d();
    this.draw3d();
  }

  row(back = 0) { return this.rows[Math.max(this.cur - back, 0)]; }

  // ---------------------------------------------------------------- 2D
  px(x, y) { const m = 30, w = this.canvas.width - 2 * m, h = this.canvas.height - 2 * m;
    return [m + (x + PITCH_L / 2) / PITCH_L * w, m + (1 - (y + PITCH_W / 2) / PITCH_W) * h, w / PITCH_L]; }

  drawLines(ctx, f) {
    const seg = (a, b) => { const [x1, y1] = f(a[0], a[1]), [x2, y2] = f(b[0], b[1]); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); };
    const L = PITCH_L / 2, W = PITCH_W / 2;
    ctx.beginPath();
    for (const [a, b] of [[[-L, -W], [L, -W]], [[L, -W], [L, W]], [[L, W], [-L, W]], [[-L, W], [-L, -W]], [[0, -W], [0, W]]]) seg(a, b);
    for (const s of [-1, 1]) {
      const pa = 16.5, pw = 20.16, ga = 5.5, gw = 9.16;
      for (const [d, w] of [[pa, pw], [ga, gw]]) {
        const x0 = s * L, x1 = s * (L - d);
        seg([x0, -w], [x1, -w]); seg([x1, -w], [x1, w]); seg([x1, w], [x0, w]);
      }
    }
    ctx.stroke();
    const circle = (cx, cy, r, a0 = 0, a1 = Math.PI * 2) => {
      ctx.beginPath();
      for (let i = 0; i <= 48; i++) { const a = a0 + (a1 - a0) * i / 48, [x, y] = f(cx + r * Math.cos(a), cy + r * Math.sin(a));
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke();
    };
    circle(0, 0, 9.15);
    for (const s of [-1, 1]) {
      const sx = s * (L - 11), a = Math.acos(5.5 / 9.15);
      circle(sx, 0, 9.15, s > 0 ? Math.PI - a : -a, s > 0 ? Math.PI + a : a); // penalty arc outside the box
    }
  }

  draw2d() {
    const ctx = this.ctx, cv = this.canvas;
    ctx.fillStyle = "#1c5a2b"; ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.strokeStyle = "rgba(255,255,255,.85)"; ctx.lineWidth = 3;
    this.drawLines(ctx, (x, y) => this.px(x, y));
    const r = this.rows.length ? this.row() : null;
    ctx.font = "bold 22px sans-serif"; ctx.textBaseline = "top";
    if (!r) { ctx.fillStyle = "#fff"; ctx.fillText("No pitch data for this clip.", 12, 6); return; }
    const state = r.cal;
    const proj = state === "accepted" || state === "unconfirmed";
    if (!proj) {
      ctx.fillStyle = "rgba(0,0,0,.55)"; ctx.fillRect(0, 0, cv.width, cv.height);
      ctx.fillStyle = "#ffd27a"; ctx.fillText(STATE_TEXT[state] || state, 12, 6);
      return;
    }
    const scale = this.px(0, 0)[2];
    for (const o of r.objects) {
      if (o.x == null) continue;
      const [x, y] = this.px(o.x, o.y);
      const ref = o.kind === "referee", out = o.flag === "out_of_bounds";
      ctx.globalAlpha = out ? 0.35 : 1;
      if (o.sigma_m) { ctx.strokeStyle = "rgba(255,255,255,.4)"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, o.sigma_m * scale, 0, 7); ctx.stroke(); }
      ctx.fillStyle = ref ? "#ffb020" : "#3aa0ff"; ctx.beginPath(); ctx.arc(x, y, 9, 0, 7); ctx.fill();
      ctx.fillStyle = "#fff"; ctx.font = "bold 18px sans-serif"; ctx.fillText((ref ? "ref " : "") + o.id, x + 11, y - 9);
      ctx.font = "bold 22px sans-serif";
      ctx.globalAlpha = 1;
    }
    this.drawBall2d(ctx, scale);
    ctx.fillStyle = state === "accepted" ? "#9be39b" : "#ffd27a"; ctx.fillText(STATE_TEXT[state], 12, 6);
  }

  ballShown(r) {  // where to draw the ball and how
    const b = r && r.ball;
    if (!b || b.x == null) return null;
    const h = b.height || {};
    const known = (h.state === "airborne" || h.state === "ground") && h.x != null;
    return { x: known ? h.x : b.x, y: known ? h.y : b.y, z: h.state === "airborne" ? h.z : (h.state === "ground" ? 0.11 : null),
      state: h.state || "none", zs: h.z_sigma_m, shift: b.shift_per_m, ax: b.x, ay: b.y, source: b.source };
  }

  drawBall2d(ctx, scale) {
    const trail = [];
    for (let i = TRAIL; i >= 0; i--) { const s = this.ballShown(this.row(i)); if (s && this.cur - i >= 0) trail.push(s); }
    ctx.strokeStyle = "rgba(255,230,0,.6)"; ctx.lineWidth = 2; ctx.beginPath();
    trail.forEach((s, i) => { const [x, y] = this.px(s.x, s.y); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
    const s = this.ballShown(this.row());
    if (!s) return;
    const [x, y] = this.px(s.x, s.y);
    ctx.fillStyle = "rgba(0,0,0,.45)"; ctx.beginPath(); ctx.ellipse(x, y, 11, 6, 0, 0, 7); ctx.fill(); // shadow
    if (s.state === "airborne") {
      const lift = Math.min(s.z, 20) * scale * 0.6;
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y - lift); ctx.stroke();
      ctx.fillStyle = "#ffe600"; ctx.beginPath(); ctx.arc(x, y - lift, 9, 0, 7); ctx.fill();
      ctx.fillStyle = "#fff"; ctx.fillText("z " + s.z.toFixed(1) + (s.zs != null ? " ±" + s.zs.toFixed(1) : "") + " m", x + 14, y - lift - 10);
    } else if (s.state === "ground") {
      ctx.fillStyle = "#ffe600"; ctx.beginPath(); ctx.arc(x, y, 8, 0, 7); ctx.fill();
    } else {  // height unknown: hollow marker at the apparent ground position, never a made-up height
      ctx.strokeStyle = "#ffe600"; ctx.setLineDash([4, 4]); ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(x, y, 11, 0, 7); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#ffd27a"; ctx.fillText("ball: height unknown", x + 15, y - 10);
    }
  }

  // ---------------------------------------------------------------- 3D
  buildGL() {
    if (this.gl || !window.THREE) { if (!window.THREE) this.c3.textContent = "3D view needs three.js (vendor/three.min.js)."; return; }
    const T = THREE;
    let renderer;
    try { renderer = new T.WebGLRenderer({ antialias: true }); } catch (e) { this.c3.textContent = "3D view needs WebGL, which this browser does not offer."; return; }
    const w = this.c3.clientWidth || 600, h = Math.round(w * 0.66);
    renderer.setSize(w, h); renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.c3.replaceChildren(renderer.domElement);
    const scene = new T.Scene(); scene.background = new T.Color(0x0f1419);
    const cam = new T.PerspectiveCamera(42, w / h, 0.5, 600); cam.position.set(0, 62, 98);
    const controls = new T.OrbitControls(cam, renderer.domElement);
    controls.target.set(0, 0, 0); controls.maxPolarAngle = Math.PI * 0.49; controls.update();
    scene.add(new T.AmbientLight(0xffffff, 0.75)); const sun = new T.DirectionalLight(0xffffff, 0.6); sun.position.set(30, 80, 20); scene.add(sun);
    const grass = new T.Mesh(new T.PlaneGeometry(PITCH_L + 12, PITCH_W + 12), new T.MeshLambertMaterial({ color: 0x1c5a2b }));
    grass.rotation.x = -Math.PI / 2; scene.add(grass);
    // pitch markings: reuse the 2D line drawer through a recording context
    const pts = []; const rec = { beginPath() { this.cur = null; }, moveTo(x, y) { this.cur = [x, y]; }, lineTo(x, y) { if (this.cur) pts.push(this.cur, [x, y]); this.cur = [x, y]; }, stroke() {} };
    this.drawLines(rec, (x, y) => [x, y]);
    const verts = []; for (const [x, y] of pts) verts.push(x, 0.03, -y);
    const lg = new T.BufferGeometry(); lg.setAttribute("position", new T.Float32BufferAttribute(verts, 3));
    scene.add(new T.LineSegments(lg, new T.LineBasicMaterial({ color: 0xffffff })));
    for (const s of [-1, 1]) {  // goals
      const g = new T.Mesh(new T.BoxGeometry(0.3, 2.44, 7.32), new T.MeshBasicMaterial({ color: 0xdddddd, wireframe: true }));
      g.position.set(s * (PITCH_L / 2 + 0.15), 1.22, 0); scene.add(g);
    }
    const rig = this.cal && this.cal.rig && this.cal.rig.C;
    if (rig) {  // the broadcast camera: the ball is somewhere on the line from here through its apparent ground point
      const m = new T.Mesh(new T.OctahedronGeometry(1.2), new T.MeshBasicMaterial({ color: 0xff5577 }));
      m.position.set(rig[0], rig[2], -rig[1]); scene.add(m);
    }
    const ball = new T.Mesh(new T.SphereGeometry(0.5, 16, 12), new T.MeshLambertMaterial({ color: 0xffe600 }));  // drawn 2x life size
    const shadow = new T.Mesh(new T.CircleGeometry(0.5, 16), new T.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.45 }));
    shadow.rotation.x = -Math.PI / 2;
    const stick = new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3(0, 1, 0)]), new T.LineBasicMaterial({ color: 0xffffff }));
    const ray = new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3(0, 1, 0)]), new T.LineBasicMaterial({ color: 0xff5577, transparent: true, opacity: 0.45 }));
    const trail = new T.Line(new T.BufferGeometry(), new T.LineBasicMaterial({ color: 0xffe600 }));
    const unk = new T.Mesh(new T.RingGeometry(0.9, 1.1, 24), new T.MeshBasicMaterial({ color: 0xffd27a, side: T.DoubleSide })); unk.rotation.x = -Math.PI / 2;
    scene.add(ball, shadow, stick, ray, trail, unk);
    const banner = el("div", { class: "pitch-banner hidden" }); this.c3.style.position = "relative"; this.c3.append(banner);
    this.gl = { T, renderer, scene, cam, controls, ball, shadow, stick, ray, trail, unk, banner, rig };
    this.pool = new Map();
    const loop = () => { if (!this.c3.isConnected) return; this.gl.controls.update(); this.gl.renderer.render(scene, cam); requestAnimationFrame(loop); };
    loop();
  }

  sprite(text, color) {
    const T = THREE, c = document.createElement("canvas"); c.width = 128; c.height = 48;
    const g = c.getContext("2d"); g.font = "bold 30px sans-serif"; g.fillStyle = color; g.textAlign = "center"; g.fillText(text, 64, 34);
    const s = new T.Sprite(new T.SpriteMaterial({ map: new T.CanvasTexture(c), transparent: true, depthTest: false }));
    s.scale.set(4, 1.5, 1); return s;
  }

  person(o) {
    const T = THREE, ref = o.kind === "referee", g = new T.Group();
    const body = new T.Mesh(new T.CylinderGeometry(0.35, 0.35, 1.7, 12), new T.MeshLambertMaterial({ color: ref ? 0xffb020 : 0x3aa0ff }));
    body.position.y = 0.85; g.add(body);
    const head = new T.Mesh(new T.SphereGeometry(0.22, 10, 8), new T.MeshLambertMaterial({ color: 0xe8c9a8 })); head.position.y = 1.85; g.add(head);
    const ring = new T.Mesh(new T.RingGeometry(0.98, 1, 32), new T.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.5, side: T.DoubleSide }));
    ring.rotation.x = -Math.PI / 2; ring.position.y = 0.04; g.add(ring); g.userData.ring = ring;
    const label = this.sprite((ref ? "ref " : "") + o.id, ref ? "#ffd27a" : "#cfe8ff"); label.position.y = 2.9; g.add(label);
    this.gl.scene.add(g); return g;
  }

  draw3d() {
    const gl = this.gl; if (!gl) return;
    const r = this.row(), T = gl.T;
    const proj = r.cal === "accepted" || r.cal === "unconfirmed";
    gl.banner.textContent = STATE_TEXT[r.cal] || r.cal;
    gl.banner.className = "pitch-banner" + (r.cal === "accepted" ? " ok" : "");
    const seen = new Set();
    if (proj) {
      for (const o of r.objects) {
        if (o.x == null) continue;
        const k = o.kind + o.id; seen.add(k);
        let g = this.pool.get(k); if (!g) { g = this.person(o); this.pool.set(k, g); }
        g.visible = true; g.position.set(o.x, 0, -o.y);
        const s = Math.max(o.sigma_m || 0.3, 0.3); g.userData.ring.scale.set(s, s, 1);
        g.children.forEach((c) => { if (c.material && c.material.color && c !== g.userData.ring) c.material.opacity = 1; });
        g.userData.out = o.flag === "out_of_bounds"; g.scale.setScalar(g.userData.out ? 0.6 : 1);
      }
    }
    for (const [k, g] of this.pool) if (!seen.has(k)) g.visible = false;
    const s = proj ? this.ballShown(r) : null;
    for (const m of [gl.ball, gl.shadow, gl.stick, gl.unk, gl.ray, gl.trail]) m.visible = false;
    if (!s) return;
    if (s.state === "airborne") {
      gl.ball.visible = gl.shadow.visible = gl.stick.visible = true;
      gl.ball.position.set(s.x, s.z, -s.y); gl.shadow.position.set(s.x, 0.05, -s.y);
      gl.stick.position.set(s.x, 0, -s.y); gl.stick.scale.set(1, s.z, 1);
    } else if (s.state === "ground") {
      gl.ball.visible = gl.shadow.visible = true; gl.ball.position.set(s.x, 0.5, -s.y); gl.shadow.position.set(s.x, 0.05, -s.y);
    } else {  // height unknown: a ring on the apparent ground point and the camera ray it lies on
      gl.unk.visible = true; gl.unk.position.set(s.ax, 0.06, -s.ay);
      if (gl.rig) { gl.ray.visible = true;
        gl.ray.geometry.setFromPoints([new T.Vector3(gl.rig[0], gl.rig[2], -gl.rig[1]), new T.Vector3(s.ax, 0, -s.ay)]); }
    }
    const tp = []; for (let i = TRAIL; i >= 0; i--) { const t = this.ballShown(this.row(i)); if (t && this.cur - i >= 0) tp.push(new T.Vector3(t.x, (t.z == null ? 0.2 : t.z), -t.y)); }
    if (tp.length > 1) { gl.trail.visible = true; gl.trail.geometry.setFromPoints(tp); }
  }
}
