// Range: the whole library as a mountain range (peaks.web.floor feeds it).
// Left to right is release date; a mountain's height is how many keepers came out
// around then; every light is a scene. Only real things move: a download streaks in
// as far as it has really got, a graded scene climbs or sinks to its new place, a
// deleted one goes out. Never a title, a file name or a picture — it's made to be
// left on a screen. Read-only.
//
// Stacked layers, so a 4K screen stays easy: the sky and the aurora are tiny and
// stretched, the sun and moon are drawn once and slid along, the far hills only
// change colour, the mountains with every light at rest are redrawn when the
// library changes, and on top is what's moving right now.
"use strict";

const RG = {
  on: false, W: 0, H: 0, u: 1, dpr: 1, scenes: null, v: null, pts: [], at: new Map(), ridge: null, base: 0,
  live: null, day: null, timers: [], raf: 0, last: 0, moves: [], lanes: new Map(), replay: null, busy: 0, gen: 0,
};
const RG_TIER = ["legendaire", "exceptionnelle", "merveilleuse", "anomaly", "unreviewed", "rejected"];
const RG_COL = { legendaire: "#e6c15a", exceptionnelle: "#b889ff", merveilleuse: "#6ea8fe", anomaly: "#e8a14d", unreviewed: "#dfe3ee", rejected: "#e0604d" };
const RG_ROSE = "#ff6f96";
const RG_KEEP = new Set([0, 1, 2]);
const rgEl = (id) => document.getElementById(id);
const rgStill = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const rgA = (h, a) => { const n = parseInt(h.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; };
const rgMix = (a, b, k) => { const p = parseInt(a.slice(1), 16), q = parseInt(b.slice(1), 16);
  return "#" + [16, 8, 0].map((s) => Math.round(((p >> s) & 255) * (1 - k) + ((q >> s) & 255) * k).toString(16).padStart(2, "0")).join(""); };
// a steady random number for a scene (or anything): the same light in the same place every time
function rgHash(s, salt = 0) {
  let h = 2166136261 ^ salt;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  h ^= h >>> 15; h = Math.imul(h, 2246822507); h ^= h >>> 13; h = Math.imul(h, 3266489909);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
const rgNoise = (() => {
  const v = Array.from({ length: 2048 }, (_, i) => rgHash("n" + i));
  const n = (t) => { const i = Math.floor(t), f = t - i, k = f * f * (3 - 2 * f); return v[i & 2047] * (1 - k) + v[(i + 1) & 2047] * k; };
  return { n, fb: (t) => n(t) * 0.55 + n(t * 2.1 + 50) * 0.26 + n(t * 4.6 + 90) * 0.13 + n(t * 11 + 7) * 0.06 };
})();

// --- when: the timeline ------------------------------------------------------------------
function rgYear(d) {                                    // "2024-05-17" → 2024.37; "" → null
  const m = /^(\d{4})(?:-(\d\d))?(?:-(\d\d))?/.exec(d || "");
  if (!m || +m[1] < 1900) return null;
  return +m[1] + (Math.min(12, Math.max(1, +(m[2] || 1))) - 1) / 12 + (Math.min(31, Math.max(1, +(m[3] || 1))) - 1) / 372;
}
function rgTimeline(scenes) {
  const d = new Date(), now = d.getFullYear() + (d.getMonth() + 1) / 12;
  const rows = scenes.map(([sid, date, tier]) => {
    let y = rgYear(date);
    // January 1 is usually "only the year is known": spread over that year, no false peak
    if (y != null && (/-01-01$/.test(date) || /^\d{4}$/.test(date))) y = Math.floor(y) + rgHash(sid, 5);
    return { sid, date, tier, y: y == null ? null : Math.min(y, now) };
  });
  const ys = rows.filter((r) => r.y != null).map((r) => r.y).sort((a, b) => a - b);
  let from = now - 1;
  if (ys.length) {
    from = Math.floor(ys[Math.floor(ys.length * 0.03)]);        // where the library really gets going
    if (from - ys[0] < 2) from = Math.floor(ys[0]);             // only a year or two more: no "before" group
    from = Math.min(from, Math.floor(now - 1));
  }
  const none = rows.filter((r) => r.y == null).length, old = ys.filter((y) => y < from).length, n = rows.length || 1;
  const wide = (k) => (k ? Math.max(0.055, Math.min(0.85, k / n)) : 0);
  const a = ys.length ? wide(none) : none ? 1 : 0, b = a < 1 ? wide(old) * (1 - a) : 0;
  return { rows, from, to: now, a, b, years: ys.length > 0 };
}
// 0…1 across the picture
function rgX(r, tl) {
  const j = rgHash(r.sid, 1);
  if (r.y == null) return tl.a * (0.1 + 0.8 * j);
  if (r.y < tl.from) return tl.a + tl.b * (0.1 + 0.8 * j);
  const z = tl.a + tl.b;
  return Math.min(0.995, Math.max(0.005, z + (1 - z) * ((r.y + (j - 0.5) / 14 - tl.from) / (tl.to - tl.from || 1))));
}

// --- the shape ----------------------------------------------------------------------------
function rgLayout() {
  const { W, H, u } = RG, tl = rgTimeline(RG.scenes || []);
  RG.tl = tl;
  const base = RG.base = H - (W < 700 ? 176 : 212 * u);
  const top = Math.max(H * 0.24, W < 700 ? 230 : 190 * u), room = Math.max(60, base - top);
  // one mountain per stretch of time: its summit where the keepers are thickest
  const segs = Math.round(Math.max(5, Math.min(15, W / u / 128))), bins = segs * 8, h = new Array(bins).fill(0);
  for (const r of tl.rows) { r.x = rgX(r, tl); if (RG_KEEP.has(r.tier)) h[Math.min(bins - 1, Math.floor(r.x * bins))]++; }
  const peaks = [];
  for (let s = 0; s < segs; s++) {
    let n = 0, sum = 0;
    for (let k = 0; k < 8; k++) { const c = h[s * 8 + k] ** 1.5; n += h[s * 8 + k]; sum += c * (s * 8 + k + 0.5); }
    const w = h.slice(s * 8, s * 8 + 8).reduce((a, c) => a + c ** 1.5, 0);
    if (n) peaks.push({ x: (sum / w / bins) * W, n });
  }
  const most = Math.max(1, ...peaks.map((p) => p.n)), foot = 0.07 * room, step = W / segs;
  for (const p of peaks) p.h = foot + (room - foot) * 0.96 * (p.n / most) ** 0.8;
  const ridge = RG.ridge = new Float32Array(Math.ceil(W) + 1);
  for (let i = 0; i < ridge.length; i++) {
    let a = 0;
    for (const p of peaks) { const d = Math.abs(i - p.x) / (step * 0.62 + p.h * 0.34); a = Math.max(a, p.h * Math.max(0, 1 - d * 0.72) ** 1.22); }
    a = Math.max(a, foot * 0.75);
    ridge[i] = base - a - (rgNoise.fb(i / (46 * u)) - 0.5) * Math.min(44 * u, a * 0.34) - (rgNoise.n(i / (7 * u)) - 0.5) * Math.min(6 * u, a * 0.08);
  }
  RG.peaks = peaks;
  const size = Math.min(2.6, Math.max(1, Math.sqrt(2600 / (tl.rows.length || 1)))) * u * (W < 700 ? 0.62 : 1);      // a phone's mountains are narrow: finer lights
  RG.pts = tl.rows.map((r) => rgPlace(r, size));
  RG.at = new Map(RG.pts.map((p) => [p.sid, p]));
}
function rgPlace(r, size) {
  const { W, u, base } = RG, x = Math.max(4, Math.min(W - 4, r.x * W)), top = RG.ridge[Math.round(x)], f = rgHash(r.sid, 2), k = rgHash(r.sid, 3);
  const deep = base - top, t = RG_TIER[r.tier] || "unreviewed";
  let y, rad, glow = 0, a = 0.5 + 0.5 * k;
  if (t === "merveilleuse") { y = top + 3 * u + f * Math.min(deep * 0.06, 20 * u); rad = 2.3; glow = 8; a = 1; }
  else if (t === "legendaire") { y = top + 5 * u + f * Math.min(deep * 0.17, 60 * u); rad = 1.9; glow = 5; a = 1; }
  else if (t === "exceptionnelle") { y = top + deep * (0.13 + 0.84 * f); rad = k > 0.93 ? 1.9 : 1.35; glow = k > 0.93 ? 5 : 0; }
  else if (t === "anomaly") { y = top + deep * (0.78 + 0.18 * f); rad = 1.6; glow = 3; }
  else if (t === "rejected") { y = base + (9 + 15 * f) * u; rad = 1.5; glow = 3; a = 0.5 + 0.4 * k; }
  else { y = base - 5 * u + 11 * f * u; rad = 1.35; a = 0.75; }
  return { sid: r.sid, tier: r.tier, date: r.date, y0: r.y, x, y, r: rad * size * (0.75 + 0.5 * k), glow, a, t };
}

// --- drawing ---------------------------------------------------------------------------------
const rgSprites = {};
function rgSprite(col) {                                 // one soft glow per colour, stretched to size
  if (rgSprites[col]) return rgSprites[col];
  const c = document.createElement("canvas"); c.width = c.height = 64;
  const x = c.getContext("2d"), g = x.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, rgA(col, 1)); g.addColorStop(0.35, rgA(col, 0.3)); g.addColorStop(1, rgA(col, 0));
  x.fillStyle = g; x.fillRect(0, 0, 64, 64);
  return (rgSprites[col] = c);
}
function rgGlow(x, px, py, r, col, a) { if (a <= 0) return; x.globalAlpha = Math.min(1, a); x.drawImage(rgSprite(col), px - r, py - r, r * 2, r * 2); x.globalAlpha = 1; }
function rgDot(x, px, py, r, col, a = 1, glow = 0) {
  if (glow) rgGlow(x, px, py, r * glow, col, a * 0.6);
  x.fillStyle = col; x.globalAlpha = Math.max(0, Math.min(1, a));
  x.beginPath(); x.arc(px, py, r, 0, 7); x.fill(); x.globalAlpha = 1;
}
function rgCtx(id, dpr = RG.dpr) {
  const c = rgEl(id), w = Math.round(RG.W * dpr), h = Math.round(RG.H * dpr);
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const x = c.getContext("2d"); x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, RG.W, RG.H);
  return x;
}
// hour → the sky's four colours top to horizon, the far mountains', the haze, stars
const RG_SKY = [
  [0, "#060a18", "#101c36", "#2b3a5c", "#5d5470", "#33415f", "#212c49", "#8290b4", 1],
  [5, "#070c1c", "#142040", "#374061", "#6d5a72", "#374463", "#232e4c", "#8a90b4", 0.9],
  [6.7, "#141d40", "#40386a", "#8a5674", "#d08a78", "#5b4a72", "#372f55", "#c08a9a", 0.25],
  [9, "#102c4c", "#23507a", "#4f7f9e", "#8fb0b8", "#44688a", "#2c4a6b", "#8fb4c4", 0],
  [16, "#112a4a", "#264d76", "#5a7c98", "#a9a79f", "#486586", "#2e4868", "#9ab0bc", 0],
  [18.3, "#1a1640", "#532d60", "#a8505f", "#e0906a", "#62385c", "#3b2145", "#d08078", 0.2],
  [20.2, "#090717", "#1c0f33", "#47183f", "#7a2a4b", "#4a1f48", "#2f1538", "#963c64", 0.9],
  [22.5, "#070818", "#141733", "#33264e", "#5e3f5e", "#3a2f55", "#251f40", "#7c6490", 1],
  [24, "#060a18", "#101c36", "#2b3a5c", "#5d5470", "#33415f", "#212c49", "#8290b4", 1],
];
function rgSky(t = RG.replay ? RG.replay.t * 1000 : Date.now()) {
  const d = new Date(t), h = d.getHours() + d.getMinutes() / 60 + d.getSeconds() / 3600 + d.getMilliseconds() / 3.6e6;
  let i = 0; while (i < RG_SKY.length - 2 && RG_SKY[i + 1][0] <= h) i++;
  const a = RG_SKY[i], b = RG_SKY[i + 1], k = (h - a[0]) / (b[0] - a[0]), c = (n) => rgMix(a[n], b[n], k);
  return { h, s: [c(1), c(2), c(3), c(4)], far: c(5), mid: c(6), haze: c(7), stars: a[8] + (b[8] - a[8]) * k };
}
const rgFade = (k, edge) => { const e = Math.min(1, Math.max(0, Math.min(k, 1 - k) / edge)); return e * e * (3 - 2 * e); };
// the clock's colours: a sliver of canvas the browser stretches, so it can change as often as it likes
function rgDrawSky(p = rgSky()) {
  RG.skyAt = p.h;
  if (!RG.replay) {                                      // live: sky and stars in one picture, one layer less to put together
    const x = rgCtx("rg-stars", 1), g = x.createLinearGradient(0, 0, 0, RG.base);
    [0, 0.45, 0.8, 1].forEach((at, i) => g.addColorStop(at, p.s[i])); x.fillStyle = g; x.fillRect(0, 0, RG.W, RG.H);
    rgStars(x, p.stars); rgEl("rg-stars").style.opacity = 1;
    return;
  }
  const c = rgEl("rg-sky"), x = c.getContext("2d"), g = x.createLinearGradient(0, 0, 0, (RG.base / RG.H) * c.height);
  [0, 0.45, 0.8, 1].forEach((at, i) => g.addColorStop(at, p.s[i])); x.fillStyle = g; x.fillRect(0, 0, c.width, c.height);
  rgEl("rg-stars").style.opacity = p.stars;
}
function rgStars(x, k) {
  const { W, u } = RG; if (k < 0.02) return;
  for (let i = 0; i < 520; i++) {
    const y = rgHash("y" + i) ** 1.6 * RG.base * 0.75;
    rgDot(x, rgHash("x" + i) * W, y, (rgHash("r" + i) * 0.9 + 0.25) * u, "#ffffff", (0.15 + rgHash("a" + i) * 0.6) * (1 - y / RG.base) * k);
  }
}
function rgDrawDiscs() {                                // drawn once per size: the sun and the moon
  const { W, u } = RG;
  const disc = (id, half, dpr, draw) => {
    const c = rgEl(id), n = Math.ceil(half * 2 * dpr); c.width = c.height = n; c.style.width = c.style.height = half * 2 + "px";
    const q = c.getContext("2d"); q.scale(dpr, dpr); q.translate(half, half); draw(q); RG[id] = half;
  };
  disc("rg-sun", 330 * u, 0.5, (q) => rgGlow(q, 0, 0, 330 * u, "#ffe2b8", 0.42));
  const r = (W < 700 ? 15 : 27) * u;
  disc("rg-moon", r * 7, Math.max(1, RG.dpr), (q) => {
    rgGlow(q, 0, 0, r * 7, "#e8ecff", 0.3); q.scale(r, r); q.fillStyle = "#eef0fa";
    q.beginPath(); q.arc(0, 0, 1, -1.9, 2.2); q.quadraticCurveTo(0.48, -0.13, -0.32, -0.946); q.fill();
  });
}
// where they are: slid by the browser, nothing is redrawn. They come and go at the horizon
function rgOrbs(h = rgSky().h) {
  const { W, H, base } = RG, put = (id, on, x, y, a) => { const s = rgEl(id).style, r = RG[id]; s.display = on ? "" : "none"; s.opacity = on ? a : 0; if (on) s.transform = `translate3d(${(x - r).toFixed(2)}px,${(y - r).toFixed(2)}px,0)`; };
  const d = (h - 6.2) / 12.8, n = ((h + 24 - 18.8) % 24) / 11.6, up = Math.sin(Math.max(0, Math.min(1, n)) * Math.PI) ** 0.6;
  put("rg-sun", d > 0 && d < 1, W * (0.1 + 0.8 * d), base * (0.74 - 0.52 * Math.sin(d * Math.PI)), rgFade(d, 0.09));
  put("rg-moon", n < 1, W * (W < 700 ? 0.12 + 0.76 * n : 0.38 + 0.46 * n), W < 700 ? H * (0.48 - 0.12 * up) : H * (0.42 - 0.32 * up), rgFade(n, 0.09));
}
// the far hills: part of the mountains' picture, except in a replay, where only they change colour
function rgDrawHills(p = rgSky(), x = rgCtx("rg-hills", 1)) {
  const { W, H, u, base } = RG, top = base - H * 0.24, hi = base - top * 0.2;
  const layer = (i, y0, a, w, col) => {
    const key = `${W}x${H}`;                             // the outline is worked out once; only its colour changes
    if (!RG.hill || RG.hill.key !== key) RG.hill = { key };
    if (!RG.hill[i]) {
      const s = RG.hill[i] = new Path2D(); s.moveTo(0, H);
      for (let q = 0; q <= W + 2; q += 2) s.lineTo(q, y0 - rgNoise.fb(q / (w * u) + i * 300) * a);
      s.lineTo(W, H);
    }
    x.fillStyle = col; x.fill(RG.hill[i]);
    const m = x.createLinearGradient(0, y0 - a * 0.8, 0, base); m.addColorStop(0, rgA(p.haze, 0)); m.addColorStop(1, rgA(p.haze, 0.3));
    x.fillStyle = m; x.fill(RG.hill[i]);
  };
  layer(0, hi, top * 0.52, 190, rgMix(p.far, p.s[1], 0.35 * p.stars));
  layer(1, hi + (base - hi) * 0.35, top * 0.46, 115, rgMix(p.mid, "#0a0711", 0.5 * p.stars));   // at night a dark outline, or it melts into the sky
}
function rgDrawLand(p = rgSky()) {
  const { W, H, u, base, ridge } = RG, x = rgCtx("rg-land");
  RG.landAt = Math.floor(p.h * 6); rgEl("rg-hills").style.display = RG.replay ? "" : "none";
  if (!RG.replay) rgDrawHills(p, x);
  if (!RG.scenes) return;
  const body = new Path2D(); body.moveTo(0, H); ridge.forEach((y, i) => body.lineTo(i, y)); body.lineTo(W, H);
  const mg = x.createLinearGradient(0, H * 0.24, 0, base); mg.addColorStop(0, rgMix("#1c1228", p.s[1], 0.35)); mg.addColorStop(0.6, "#120a18"); mg.addColorStop(1, "#08070b");
  x.fillStyle = mg; x.fill(body);
  x.save(); x.clip(body);                                // a lit face on each mountain
  for (const k of RG.peaks) {
    const px = Math.round(k.x), top = ridge[Math.min(ridge.length - 1, px)]; let q = px;
    x.fillStyle = rgA(rgMix(p.haze, "#ffffff", 0.25), 0.055); x.beginPath(); x.moveTo(px, top);
    for (let y = top; y < base; y += 14 * u) { q += (rgHash("f" + Math.round(y) + px) * 2 - 0.8) * 9 * u; x.lineTo(q, y); }
    x.lineTo(px - k.h * 0.9, base); x.fill();
  }
  x.restore();
  const line = new Path2D(); ridge.forEach((y, i) => (i ? line.lineTo(i, y) : line.moveTo(i, y)));
  x.save(); x.shadowColor = RG_ROSE; x.shadowBlur = 22 * u * RG.dpr; x.strokeStyle = rgA(RG_ROSE, 0.85); x.lineWidth = 1.8 * u; x.lineJoin = "round"; x.stroke(line); x.restore();
  const flying = new Set(RG.moves.filter((m) => m.sid).map((m) => m.sid));
  for (const q of RG.pts) if (!flying.has(q.sid)) rgDot(x, q.x, q.y, q.r, RG_COL[q.t], q.a, q.glow);
  const vg = x.createLinearGradient(0, base + 8 * u, 0, H); vg.addColorStop(0, "rgba(7,7,9,0)"); vg.addColorStop(0.4, "rgba(7,7,9,.94)"); vg.addColorStop(1, "#070709");
  x.fillStyle = vg; x.fillRect(0, base + 30 * u, W, H);
  rgLabels(x);
}
function rgLabels(x) {
  const { W, u, base, tl } = RG, y = base + 48 * u;
  x.font = `500 ${Math.round(13 * u)}px Inter, system-ui, sans-serif`; x.fillStyle = "rgba(200,198,210,.8)"; x.textAlign = "center";
  let end = -1;
  const put = (t, px) => { const w = x.measureText(t).width; px = Math.max(w / 2 + 8, Math.min(W - w / 2 - 8, px)); if (px - w / 2 < end + 16 * u) return; x.fillText(t, px, y); end = px + w / 2; };
  if (tl.a) put(tl.a === 1 ? "No release dates" : "No date", (tl.a / 2) * W);
  if (tl.b) put(`Before ${tl.from}`, (tl.a + tl.b / 2) * W);
  if (!tl.years) return;
  const z = tl.a + tl.b, span = tl.to - tl.from, each = Math.max(1, Math.ceil((span * 74 * u) / (W * (1 - z))));
  for (let yr = tl.from; yr < tl.to; yr += each) put(String(yr), (z + (1 - z) * ((yr + Math.min(0.5, (tl.to - yr) / 2) - tl.from) / span)) * W);
}
function rgAurora(ts) {
  const c = rgEl("rg-aurora"), x = c.getContext("2d"), W = c.width, H = c.height, t = ts / 9000;
  x.clearRect(0, 0, W, H); x.globalCompositeOperation = "lighter";
  for (const [col, y0, am, ph, al] of [[RG_ROSE, 62, 13, 0, 0.17], ["#b889ff", 50, 16, 1.7, 0.18], ["#5fd0c5", 72, 10, 3, 0.07]]) for (let i = 0; i < W; i += 2) {
    const s = i * 4, y = y0 + Math.sin(s / 260 + ph + t) * am + Math.sin(s / 91 + ph * 2 - t * 1.6) * 4, h = 36 + Math.sin(s / 47 + ph + t * 2) * 9 + Math.sin(s / 13 + t) * 3;
    const q = x.createLinearGradient(0, y - h, 0, y + 6); q.addColorStop(0, rgA(col, 0)); q.addColorStop(0.85, rgA(col, al * Math.sin((i / W) * Math.PI))); q.addColorStop(1, rgA(col, 0));
    x.fillStyle = q; x.fillRect(i, y - h, 2, h + 6);
  }
  x.globalCompositeOperation = "source-over";
}

// --- what moves ----------------------------------------------------------------------------------
const rgCurve = (p, t) => { const q = 1 - t, f = (a, b, c, d) => q ** 3 * a + 3 * q * q * t * b + 3 * q * t * t * c + t ** 3 * d; return [f(p[0], p[2], p[4], p[6]), f(p[1], p[3], p[5], p[7])]; };
function rgTrail(x, path, t, col, r) {
  for (let i = 0; i < 26; i++) { const k = t - (i / 26) * 0.32; if (k < 0) break; const [px, py] = rgCurve(path, k); rgDot(x, px, py, Math.max(0.4, r * (1 - i / 26) * 0.7), col, (1 - i / 26) ** 2 * 0.8); }
  const [px, py] = rgCurve(path, t); rgGlow(x, px, py, r * 10, col, 0.85); rgDot(x, px, py, r, "#ffffff");
}
const rgLane = (id) => {                                 // a download's way in, from the right edge to the foothills
  const { W, u, base } = RG, k = rgHash("l" + id), x = W * (0.8 + 0.12 * k), y = base - (10 + 60 * k) * u;
  return [W + 4, base - (60 + 170 * k) * u, W * 0.97, base - (190 + 90 * k) * u, x + W * 0.05, y - 20 * u, x, y];
};
// the moving lights' canvas covers only where they are: on a 4K screen, a light in one
// corner mustn't make the browser put the whole picture together again
function rgFx() {
  const c = rgEl("rg-fx"), d = Math.min(RG.dpr, 1920 / RG.W), pad = 60 * RG.u, xs = [], ys = [];   // soft glows: half size looks the same at 4K
  for (const p of [...[...RG.lanes.keys()].map(rgLane), ...RG.moves.map((m) => m.path || [m.x, m.y])]) p.forEach((v, i) => (i % 2 ? ys : xs).push(v));
  const snap = (v, f) => f(v / 128) * 128;
  const b = xs.length ? [snap(Math.max(0, Math.min(...xs) - pad), Math.floor), snap(Math.max(0, Math.min(...ys) - pad), Math.floor),
    Math.min(RG.W, snap(Math.max(...xs) + pad, Math.ceil)), Math.min(RG.H, snap(Math.max(...ys) + pad, Math.ceil))] : RG.fxBox || [0, 0, 1, 1];
  if (String(b) !== String(RG.fxBox)) {
    RG.fxBox = b; c.width = Math.max(1, Math.round((b[2] - b[0]) * d)); c.height = Math.max(1, Math.round((b[3] - b[1]) * d));
    Object.assign(c.style, { left: b[0] + "px", top: b[1] + "px", width: b[2] - b[0] + "px", height: b[3] - b[1] + "px" });
  }
  const x = c.getContext("2d"); x.setTransform(d, 0, 0, d, -b[0] * d, -b[1] * d); x.clearRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
  return x;
}
function rgFrame(ts) {
  RG.raf = 0;
  if (!RG.on) return;
  if (!rgStill()) RG.raf = requestAnimationFrame(rgFrame);
  const gap = Math.min(200, ts - (RG.seen || ts)); RG.seen = ts; RG.pace = (RG.pace || 16) * 0.95 + gap * 0.05;
  if (RG.replay) rgOrbs(rgSky((RG.replay.t + Math.min(0.1, (ts - RG.last) / 1000) * RG_FAST) * 1000).h);
  // lights on the move get every frame, unless this machine is struggling; the rest is happy with 30 a second
  if (ts - RG.last < (RG.moves.length && RG.pace < 24 ? 12 : 31)) return;
  const dt = Math.min(0.1, (ts - RG.last) / 1000) || 0.03; RG.last = ts;
  RG.frames = (RG.frames || 0) + 1;
  if (RG.replay) rgReplayStep(dt);
  if (RG.busy && ts - (RG.auAt || 0) > 90) { RG.auAt = ts; rgAurora(ts); }
  const drift = [...RG.lanes.values()].some((l) => l.gone || Math.abs(l.pct - l.at) > 0.0015);
  if (!RG.moves.length && !drift && !RG.dirty) return;   // nothing moving: nothing redrawn
  const x = rgFx(), u = RG.u; RG.dirty = false;
  for (const [id, l] of RG.lanes) {
    l.at += (l.pct - l.at) * Math.min(1, dt * 1.5);
    if (l.gone) { l.at += dt * 0.6; if (l.at >= 1) { RG.lanes.delete(id); RG.dirty = true; continue; } }
    rgTrail(x, rgLane(id), Math.max(0.02, Math.min(1, l.at)), RG_ROSE, 2.8 * u);
  }
  let landed = false;
  for (const m of RG.moves) {
    m.t += dt / m.dur;
    const k = Math.min(1, Math.max(0, m.t)), e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2;
    if (m.t < 0) continue;
    if (m.out) rgDot(x, m.x, m.y, m.r * (1 + 2 * k), m.col, 1 - k, 6);
    else rgTrail(x, m.path, e, m.col, 3.2 * u);
    if (m.t >= 1) landed = RG.dirty = true;
  }
  if (landed) { const n = RG.moves.length; RG.moves = RG.moves.filter((m) => m.t < 1); if (n !== RG.moves.length && !RG.replay) rgDrawLand(); }
}

// --- the library changed ----------------------------------------------------------------------------
function rgScenes(next) {
  const old = RG.scenes ? RG.at : null;
  RG.scenes = next;
  rgLayout();
  if (old && !rgStill() && !RG.replay) {
    const u = RG.u, moves = [];
    for (const p of RG.pts) {
      const q = old.get(p.sid);
      if (q && q.tier === p.tier) continue;
      const a = q || { x: RG.W + 4, y: RG.base - 120 * u }, up = Math.min(a.y, p.y) - 70 * u;
      moves.push({ sid: p.sid, col: RG_COL[p.t], path: [a.x, a.y, a.x + (p.x - a.x) * 0.2, up, a.x + (p.x - a.x) * 0.8, up, p.x, p.y], t: 0, dur: 2.8, grade: q && p.t });
    }
    for (const [sid, q] of old) if (!RG.at.has(sid)) moves.push({ out: true, x: q.x, y: q.y, r: q.r, col: RG_COL[q.t], t: 0, dur: 1.6 });
    if (moves.length <= 40) RG.moves.push(...moves.map((m, i) => ({ ...m, t: -i * 0.12 })));     // a bulk change just redraws
  }
  rgDrawLand();
}

// --- words and the strip --------------------------------------------------------------------------------
const RG_DO = { ingest: "Ingest", embed: "Embed", picture: "Picture", pull: "Seedbox", purge: "Purge", dupes: "Duplicates", upgrades: "Upgrades", backup: "Backup", taste: "Taste", report: "Seedbox report" };
const RG_OTHER = { hear: "Hearing", motion: "Motion", zoom: "Moment zoom", faces: "Faces", lab: "Model trial", discover: "Discover", cxgroups: "Finding patterns", "perf-grab": "Scene search", "perf-photos": "Performer photos", score: "Writing markers", pickmarkers: "Pick markers", reel: "Exporting video", playlist: "Building board", fix: "Retrying" };
const RG_GO = { seedbox: "seedbox", ingest: "activity", embed: "activity", picture: "activity", library: "catalogue", purge: "seedbox", report: "seedbox", dupes: "dupes", upgrades: "upgrades", backup: "activity", taste: "taste", other: "activity" };
const rgAgo = (s) => (s < 90 ? "just now" : s < 5400 ? plural(Math.round(s / 60), "minute") + " ago" : s < 129600 ? plural(Math.round(s / 3600), "hour") + " ago" : plural(Math.round(s / 86400), "day") + " ago");
const rgLeft = (s) => (s == null ? "" : s < 60 ? "under a minute left" : s < 5400 ? `${Math.round(s / 60)} min left` : `${Math.round(s / 3600)} h left`);
const rgList = (a) => (a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]);
function rgWords() {
  const d = RG.live; if (!d) return;
  const s = d.stations || {}, day = RG.day || {}, on = Object.keys(RG_DO).filter((k) => (s[k] || {}).state === "running");
  const names = [...on.map((k) => RG_DO[k]), ...(d.other || []).map((k) => RG_OTHER[k] || "Background work")];
  const n = (d.lanes || []).length, bad = Object.keys(RG_DO).filter((k) => (s[k] || {}).state === "error");
  let head, sub = "";
  const eta = Math.max(-1, ...on.map((k) => s[k].eta ?? -1));
  const left = eta >= 60 ? ` About ${eta < 5400 ? plural(Math.round(eta / 60), "minute") : plural(Math.round(eta / 3600), "hour")} left.` : "";
  if (RG.replay) {
    head = "The last 24 hours"; sub = RG.replay.say || "";
  } else if (bad.length && !names.length) { head = `${RG_DO[bad[0]]} failed`; sub = "Activity has the details."; }
  else if (n) { head = `${n === 1 ? "One file" : (["Two", "Three", "Four", "Five", "Six", "Seven", "Eight"][n - 2] || n) + " files"} arriving`; const o = names.filter((x) => x !== "Seedbox"); sub = (o.length ? `${rgList(o)} ${o.length > 1 ? "are" : "is"} working.` : "") + left; }
  else if ((s.embed || {}).kind === "warmup" && names.length === 1) { head = "Starting up"; sub = "Loading your library."; }
  else if (names.length) { head = names.length === 1 ? `${names[0]} is working` : `${names.length} jobs running`; sub = (names.length > 1 ? rgList(names) + "." : "") + left; }
  else {
    head = "All quiet";
    const b = (day.buckets || {}).pull || [], i = b.reduce((m, v, k) => (v ? k : m), -1), bk = (s.backup || {}).last;
    sub = [i >= 0 ? `Last download ${rgAgo((143 - i) * 600 + 300)}.` : "", bk ? `Last backup ${rgAgo(d.now - bk)}.` : ""].filter(Boolean).join(" ");
  }
  rgEl("rg-head").textContent = head; rgEl("rg-sub").textContent = sub.trim();
  const t = day.today;
  const gb = (v) => (v >= 1000 ? (v / 1000).toFixed(1) + " TB" : Math.round(v) + " GB");
  rgEl("rg-nums").innerHTML = t ? [[t.graded, "graded today"], [t.pulled, "new files"], [gb(t.freed_gb || 0), "freed"]].map(([b, l]) => `<div><b>${esc(String(b))}</b><span>${l}</span></div>`).join("") : "";
  const rv = (RG.scenes || []).reduce((a, r) => a + (r[2] === 4), 0), need = rgEl("rg-need");
  need.className = rv ? "btn pri" : "btn ghost none"; need.disabled = !rv;
  need.textContent = rv ? `${plural(rv, "scene")} to review` : "Nothing to review";
  // the strip
  const node = (k, name, st, line) => {
    const run = st.state === "running", err = st.state === "error", pc = run && st.pct != null ? Math.round(st.pct * 100) : null;
    return `<button class="rg-st ${run ? "on" : ""} ${err ? "bad" : ""} ${k === "library" ? "lib" : ""}" data-rg="${k}">
      <span class="rg-ring" style="--p:${pc ?? 0}">${pc != null ? pc + "%" : ""}</span><b>${esc(name)}</b><small>${esc(err ? "failed" : line)}</small></button>`;
  };
  const cnt = (st, idle = "idle") => (st.state !== "running" ? idle : [st.total ? `${(st.done || 0).toLocaleString()} of ${st.total.toLocaleString()}` : "working", rgLeft(st.eta)].filter(Boolean).join(" · "));
  const pull = { ...(s.pull || {}) }, listing = (s.seedbox || {}).state === "running";
  if (listing) pull.state = "running";
  const pl = n ? `${plural(n, "file")} · ${Math.round(pull.mbps || 0)} MB/s${pull.queued ? ` · ${pull.queued} waiting` : ""}` : listing ? "checking for new files" : pull.state === "running" ? "working" : "nothing waiting";
  let h = [node("seedbox", "Seedbox", pull, pl), node("ingest", "Ingest", s.ingest || {}, cnt(s.ingest || {})), node("embed", "Embed", s.embed || {}, cnt(s.embed || {})),
    node("picture", "Picture", s.picture || {}, cnt(s.picture || {})), node("library", "Library", {}, plural((RG.scenes || []).length, "scene"))].join('<i class="rg-link"></i>');
  const extra = ["purge", "report", "dupes", "upgrades", "backup", "taste"].filter((k) => ["running", "error"].includes((s[k] || {}).state)).map((k) => node(k, RG_DO[k], s[k], cnt(s[k])))
    .concat((d.other || []).map((k) => node("other", RG_OTHER[k] || "Background work", { state: "running" }, "working")));
  if (extra.length) h += `<span class="rg-extra">${extra.join("")}</span>`;
  const box = rgEl("rg-strip"); if (box.dataset.h !== h) { box.dataset.h = h; box.innerHTML = h; }
  RG.busy = names.length;
  rgEl("rg-aurora").style.opacity = names.length ? Math.min(1, 0.45 + 0.2 * names.length) : 0;
}
function rgClock() {
  const d = new Date(RG.replay ? RG.replay.t * 1000 : Date.now());
  rgEl("rg-clock").textContent = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}

// --- asking ------------------------------------------------------------------------------------------------
async function rgLive() {
  if (RG.replay) return;
  const g = RG.gen;
  try {
    const d = await api("/api/floor"); if (!RG.on || g !== RG.gen || RG.replay) return;
    RG.live = d;
    const ids = new Set((d.lanes || []).map((l) => l.id));
    for (const l of d.lanes || []) { const h = RG.lanes.get(l.id); if (h && !h.gone) h.pct = l.pct; else RG.lanes.set(l.id, { pct: l.pct, at: 0 }); }
    if (RG.lanes.size) RG.dirty = true;
    for (const [id, l] of RG.lanes) if (!ids.has(id)) l.gone = true;
    if (rgStill()) { for (const [id, l] of RG.lanes) if (l.gone) RG.lanes.delete(id); else l.at = l.pct; RG.dirty = true; RG.last = 0; rgFrame(performance.now()); }
    rgWords();
  } catch { /* keep the last picture */ }
}
async function rgLib() {
  const g = RG.gen;
  try {
    const d = await api("/api/range" + (RG.v ? `?v=${RG.v}` : "")); if (!RG.on || g !== RG.gen || d.same) return;
    RG.v = d.v; rgEl("rg-wait").hidden = true; rgScenes(d.scenes);
    rgEl("rg-none").hidden = d.scenes.length > 0;
    rgWords();
  } catch (e) { if (!RG.scenes) rgEl("rg-wait").textContent = e.message; }
}
async function rgDay() { try { const d = await api("/api/floor/day"); if (RG.on) { RG.day = d; rgWords(); } } catch { /* next time */ } }
function rgMinute() {
  rgClock();
  if (RG.replay || !RG.W) return;
  const p = rgSky(); rgOrbs(p.h);
  if (Math.abs(p.h - RG.skyAt) > 0.015) rgDrawSky(p);          // about once a minute: too little to see
  if (Math.floor(p.h * 6) !== RG.landAt) rgDrawLand(p);
}

// --- the last 24 hours in 45 seconds ------------------------------------------------------------------------
const RG_FAST = 86400 / 45;
async function rgReplay() {
  if (RG.replay) return rgReplayEnd();
  if (rgStill()) { toast("Replay is all movement, and your device asks for less of it"); return; }
  let ev;
  try { ev = (await api("/api/floor/replay?hours=24")).events; } catch (e) { toast(e.message, true); return; }
  if (!ev.length) { toast("Nothing happened in the last 24 hours"); return; }
  if (!RG.on) return;
  const now = Date.now() / 1000;
  RG.saved = RG.live; RG.lanes.clear(); RG.moves = [];
  RG.replay = { ev, i: 0, t: now - 86400, end: now, hot: {}, say: "", id: 0 };
  rgStars(rgCtx("rg-stars", 1), 1);                      // the layers come apart: each can now change by itself
  rgDrawSky(); rgDrawHills(); rgDrawLand();
}
const RG_SAY = { pull: "Files arriving", purge: "Seedbox purge", ingest: "Ingest", library: "Grading", dupes: "Clearing copies", upgrades: "Upgrades", backup: "Backup", report: "Seedbox report" };
function rgReplayStep(dt) {
  const r = RG.replay, u = RG.u; r.t += RG_FAST * dt;
  while (r.i < r.ev.length && r.ev[r.i].at <= r.t) {
    const e = r.ev[r.i++]; r.hot[e.station] = r.t + 2600; r.say = (RG_SAY[e.station] || "Working") + (e.ok ? "" : " failed");
    if (e.station === "pull") for (let k = 0; k < Math.min(4, e.n || 1); k++) RG.moves.push({ path: rgLane("r" + r.id++), col: RG_ROSE, t: -k * 0.12, dur: 1.5 });
  }
  const st = {}; for (const k of Object.keys(RG_DO)) st[k] = { state: (r.hot[k] || 0) > r.t ? "running" : "idle" };
  if (!Object.values(st).some((x) => x.state === "running")) r.say = "";
  RG.live = { now: r.t, stations: st, lanes: [], other: [] };
  const step = Math.floor(r.t / 900);
  if (step !== r.step) { r.step = step; rgClock(); rgWords(); }
  const p = rgSky(), off = Math.abs(p.h - (RG.skyAt ?? 99)); if (off > 0.05) { rgDrawSky(p); if (Math.floor(p.h * 8) !== r.hills) { r.hills = Math.floor(p.h * 8); rgDrawHills(p); } }
  if (r.t >= r.end) rgReplayEnd();
}
function rgReplayEnd() {
  RG.replay = null; RG.live = RG.saved; RG.moves = []; RG.dirty = true;
  rgClock(); rgDrawSky(); rgOrbs(); if (RG.scenes) rgLayout(); rgDrawLand(); rgWords(); rgLive();
}

// --- open and close --------------------------------------------------------------------------------------------
function rgSize() {
  const b = rgEl("range").getBoundingClientRect(); if (b.width < 50) return;
  RG.W = Math.round(b.width); RG.H = Math.round(b.height); RG.u = Math.max(0.9, Math.min(2, RG.W / 1800));
  RG.dpr = Math.min(window.devicePixelRatio || 1, 2, 3840 / RG.W);
  rgEl("range").style.setProperty("--u", RG.u);
  RG.base = RG.H - (RG.W < 700 ? 176 : 212 * RG.u);
  RG.moves = []; RG.dirty = true; RG.fxBox = null;
  if (RG.scenes) rgLayout();
  rgDrawDiscs(); if (RG.replay) { rgStars(rgCtx("rg-stars", 1), 1); rgDrawHills(); }
  rgDrawSky(); rgOrbs(); rgDrawLand();
}
function openRange() {
  stopRange(true);
  document.body.classList.toggle("kiosk", /kiosk=1/.test(location.hash));
  RG.on = true; RG.gen++;
  rgSize(); rgClock();
  const ask = (fn, ms) => { fn(); RG.timers.push(setInterval(() => { if (!document.hidden) fn(); }, ms)); };
  ask(rgLib, 8000); ask(rgLive, 2000); ask(rgDay, 60000); ask(rgMinute, 10000);
  RG.last = 0;
  if (!rgStill()) RG.raf = requestAnimationFrame(rgFrame);
}
function stopRange(keep) {
  cancelAnimationFrame(RG.raf); RG.timers.forEach(clearInterval); RG.timers = []; RG.raf = 0; RG.on = false;
  if (RG.replay) { RG.live = RG.saved; RG.replay = null; }
  RG.moves = []; RG.lanes.clear();
  if (!keep) document.body.classList.remove("kiosk");
}
function rgFull(on) {
  document.body.classList.toggle("kiosk", on);
  history.replaceState(null, "", on ? "#/range?kiosk=1" : "#/range");
  if (on) document.documentElement.requestFullscreen?.().catch(() => {});
  else if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
}
(() => {
  const sec = rgEl("range"); if (!sec) return;
  let rs = 0, hide = 0;
  new ResizeObserver(() => { clearTimeout(rs); rs = setTimeout(() => { if (RG.on) rgSize(); }, 120); }).observe(sec);
  const near = (e) => {                                  // the light under the pointer
    if (e.target.closest("button")) return null;
    const b = sec.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top, reach = (e.pointerType === "touch" ? 16 : 8) * RG.u;
    let best = null, d = reach * reach;
    for (const p of RG.pts) { const q = (p.x - x) ** 2 + (p.y - y) ** 2; if (q < d) { d = q; best = p; } }
    return best;
  };
  const tip = rgEl("rg-tip");
  sec.addEventListener("pointermove", (e) => {
    sec.classList.add("near"); clearTimeout(hide); hide = setTimeout(() => sec.classList.remove("near"), 3000);
    const p = RG.on && !RG.replay ? near(e) : null;
    sec.style.cursor = p ? "pointer" : ""; tip.hidden = !p; if (!p) return;
    const when = p.y0 == null ? "no date" : /-01-01$/.test(p.date) || p.date.length < 7 ? p.date.slice(0, 4) : new Date(p.date.slice(0, 7) + "-15T12:00").toLocaleDateString([], { month: "long", year: "numeric" });
    tip.textContent = `${TIER_NAMES[p.t]} · ${when}`;
    tip.style.left = Math.min(RG.W - 110, Math.max(110, p.x)) + "px"; tip.style.top = p.y - 14 * RG.u + "px";
  });
  sec.addEventListener("pointerleave", () => { tip.hidden = true; });
  sec.addEventListener("click", async (e) => {
    const b = e.target.closest("[data-rg]");
    if (b) {
      const a = b.dataset.rg;
      if (a === "full") return rgFull(!document.body.classList.contains("kiosk"));
      if (a === "replay") return rgReplay();
      rgFull(false);
      return go(a === "review" ? "review" : RG_GO[a] || "activity");
    }
    const p = RG.on && !RG.replay ? near(e) : null; if (!p) return;
    try {
      const d = await api(`/api/highlights/items?ids=${encodeURIComponent(p.sid)}`), x = d.items ? d.items[0] : d[p.sid];
      if (x && x.stream) { tip.hidden = true; openViewer({ scene_id: p.sid, stream: x.stream, time: 0, key: "", score: 0, vr: x.vr }); }
      else toast("That scene isn't in your library any more", true);
    } catch (err) { toast(err.message, true); }
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden && RG.on) { rgMinute(); rgLib(); rgLive(); rgDay(); } });
  document.addEventListener("keydown", (e) => {
    if (!RG.on || !$("#viewer").hidden || !$("#cmdk").hidden || e.metaKey || e.ctrlKey || e.altKey || e.target.closest("input, textarea, select")) return;
    const k = e.key.toLowerCase();
    if (k === "f") { e.preventDefault(); rgFull(!document.body.classList.contains("kiosk")); }
    else if (k === "r") { e.preventDefault(); rgReplay(); }
    else if (k === "escape" && document.body.classList.contains("kiosk")) rgFull(false);
  });
  document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement && RG.on && document.body.classList.contains("kiosk")) rgFull(false); });
})();
// opened straight on #/range: app.js routed before this file loaded
if (rgEl("range")?.classList.contains("active")) openRange();
