/* Peaks megaboard — a grid of looping moment tiles that continuously cycles.
 *
 * Click a tile to ENLARGE it in place: the video swaps to the whole scene so
 * you can scrub freely (this scene's other apexes show as chapter ticks), and a
 * panel shows the Stash stats — rating, O-count and organized are editable and
 * write straight back to Stash. Click the video again (or Esc) to collapse.
 *
 * Playlist data (with baked stream URLs) comes from playlist.json. Live
 * metadata comes from the same-origin /api (present when served by `peaks web`);
 * if that API isn't there the board still plays, it just hides the stats panel.
 */

// the phone app: same service worker as the rest of Peaks (served by `peaks web` only)
if ("serviceWorker" in navigator && location.pathname.startsWith("/megaboard"))
  navigator.serviceWorker.register("/sw.js").catch(() => {});
// phones: the toolbar shows the essentials; ⋯ opens the rest
document.getElementById("bar-more")?.addEventListener("click", () => document.getElementById("bar").classList.toggle("open"));

const State = {
  apexes: [],
  tiles: [],
  playing: true,
  big: null, // the tile currently enlarged
  hover: null, // last-hovered tile (keyboard actions target this / big)
  overTile: null, // tile the cursor is over RIGHT NOW (drives hover-to-hear)
  menuTile: null, // tile whose right-click menu is open (keeps its audio playing while it's up)
  n: 3,
  shuffle: false, // whole-library random mode
  pool: null, // scene pool for shuffle
  searchMode: false,
  source: null, // current source id (for Refresh)
  sourceSpec: null, // {kind,…} descriptor of what's driving the board (for a live playlist)
  entryFloor: null, // taste floor when the source was entered (Refresh restores it, leaving a pivot)
  pivotApplyFloor: null, // how the current pivot re-runs on a floor change (null = floor N/A here)
  muted: false, // master mute; when off, hover-to-hear plays the tile under the cursor
  volume: 1, // volume for whichever single tile is audible
  profile: "", // active taste profile (from ?profile=…) — scopes the For You board + saves
  base: [], // the channel's full moment list; the taste floor filters it into `apexes`
  floorNote: "", // "212 of 540 moments" — what the floor kept on a filtered channel
  history: [], // boards you pivoted away from (← Back steps through them)
  tierOf: {}, // scene_id -> tier key, for tile badges and the grade chips
  lastGrade: null, // {sid, previous, grade} — U undoes it
};
try { State.profile = new URLSearchParams(location.search).get("profile") || ""; } catch { /* ignore */ }
// query fragment for the active profile (empty = server default)
function profileParam() { return State.profile ? "&profile=" + encodeURIComponent(State.profile) : ""; }
// same, as the apex-marker `tag` (saved moments are filed under the profile's tag)
function tagParam() { return State.profile ? "&tag=" + encodeURIComponent(State.profile) : ""; }
try {
  const mv = JSON.parse(localStorage.getItem("mb_audio") || "null");
  if (mv) { State.muted = mv.muted === true; State.volume = isFinite(mv.volume) ? mv.volume : 1; }
} catch { /* ignore */ }
function persistAudio() {
  try { localStorage.setItem("mb_audio", JSON.stringify({ muted: State.muted, volume: State.volume })); }
  catch { /* ignore */ }
}
// the tile keyboard actions target: the enlarged tile, else whatever's hovered
function focusedTile() {
  const t = State.big || State.hover;
  return t && t.apex && t.apex.scene_id ? t : null;
}
// Grid audio is single-source: the ONE tile that's audible is the one under the
// cursor (unless something is enlarged, which owns audio itself, or master mute).
// Moving off all tiles (overTile null) silences everything — instantly.
function applyGridAudio() {
  // the menu's tile keeps audio while its right-click menu is open (the cursor is
  // over the menu, not the tile, so overTile goes null) — fall back to it.
  const audible = State.overTile || State.menuTile;
  for (const t of State.tiles) {
    if (t === State.big || !t.video) continue;   // enlarged tile manages its own audio
    const on = !State.muted && !State.big && t === audible;
    t.video.muted = !on;
    if (on) t.video.volume = State.volume;
  }
}
// apply master mute/volume to the enlarged tile + toolbar UI, then refresh the grid
function applyAudio() {
  const t = State.big;
  if (t && t.video) { t.video.muted = State.muted; t.video.volume = State.volume; }
  const btn = document.getElementById("mute");
  if (btn) btn.textContent = State.muted ? "🔇 Muted" : "🔊 Sound";
  const vol = document.getElementById("volume");
  if (vol && +vol.value !== State.volume) vol.value = State.volume;
  applyGridAudio();
}

// --- weighted, no-immediate-repeat picker ---------------------------------

function makePicker(apexes) {
  const weights = apexes.map((a) => Math.max(0.0001, a.score ?? 1));
  const total = weights.reduce((s, w) => s + w, 0);
  let lastIdx = -1;
  return function pick() {
    if (apexes.length === 1) return apexes[0];
    for (let attempt = 0; attempt < 8; attempt++) {
      let r = Math.random() * total;
      let idx = 0;
      while (r > weights[idx] && idx < weights.length - 1) {
        r -= weights[idx];
        idx++;
      }
      if (idx !== lastIdx) {
        lastIdx = idx;
        return apexes[idx];
      }
    }
    return apexes[Math.floor(Math.random() * apexes.length)];
  };
}

let pickApex = () => null;

// --- navigation: the newest pivot / channel wins ----------------------------------
// Pivots and channel loads are async, and a big one can take seconds. Without a
// guard, a slow earlier request that finished AFTER a newer one swapped the board
// back to the old pivot. Each navigation takes a ticket; starting a new one aborts
// the previous request and anything that lands late is dropped.
const Nav = { seq: 0, ctl: null };
function beginNav() {
  if (Nav.ctl) Nav.ctl.abort();
  Nav.ctl = new AbortController();
  return { seq: ++Nav.seq, signal: Nav.ctl.signal };
}
function isStale(tok) { return !!tok && tok.seq !== Nav.seq; }
function navApi(tok, path, opts = {}) { return api(path, { ...opts, signal: tok.signal }); }

// --- same-origin API (best-effort; the board works without it) -------------

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}

// --- exposure: what the board shows you, and whether you respond -------------
// A showing = a clip that played ~5 s with the board running and the tab visible,
// weighted by grid size (you can't answer 16 tiles at once; an enlarged tile
// counts in full). A response = save, 👍, a "more…" pivot, pin, enlarge or a
// keeper grade; 👎 / Reject are negative. Batched to the server every 30 s and
// on leaving, so Peaks can tell "shown a lot, never wanted" (→ a trim hint).
const Expo = { shows: {}, pos: {}, neg: {} };
const EXPO_MIN_MS = 5000;
function expoStart(tile) {
  tile.expo = tile.apex ? { sid: String(tile.apex.scene_id), ms: 0 } : null;
}
function expoEnd(tile) {
  const e = tile.expo; tile.expo = null;
  if (!e || e.ms < EXPO_MIN_MS) return;
  const w = State.big === tile ? 1 : Math.min(1, 4 / Math.max(1, State.tiles.length));
  Expo.shows[e.sid] = +((Expo.shows[e.sid] || 0) + w).toFixed(3);
}
function expoRespond(sid, positive = true) {
  if (sid == null) return;
  const m = positive ? Expo.pos : Expo.neg;
  m[String(sid)] = (m[String(sid)] || 0) + 1;
}
setInterval(() => {          // count play time only while it's really being shown
  if (!State.playing || document.hidden) return;
  for (const t of State.tiles) if (t.expo && t.video && !t.video.paused) t.expo.ms += 1000;
}, 1000);
function expoFlush(beacon = false) {
  if (!Object.keys(Expo.shows).length && !Object.keys(Expo.pos).length && !Object.keys(Expo.neg).length) return;
  const body = JSON.stringify(Expo);
  Expo.shows = {}; Expo.pos = {}; Expo.neg = {};
  if (beacon && navigator.sendBeacon) {
    navigator.sendBeacon("/api/board/exposure", new Blob([body], { type: "application/json" }));
    return;
  }
  fetch("/api/board/exposure", { method: "POST", headers: { "content-type": "application/json" }, body, keepalive: true })
    .catch(() => {});
}
setInterval(() => expoFlush(false), 30000);
function expoCloseAll() {                  // leaving / hiding: bank what's been shown so far
  for (const t of State.tiles) { expoEnd(t); expoStart(t); }
}
document.addEventListener("visibilitychange", () => { if (document.hidden) { expoCloseAll(); expoFlush(true); } });
window.addEventListener("pagehide", () => { expoCloseAll(); expoFlush(true); });

// --- tiles ----------------------------------------------------------------

function loadApex(tile) {
  const apex = pickApex();
  if (!apex) return;
  const v = tile.video;
  tile.extended = false;          // a fresh cycling clip is never pinned
  v.loop = false;
  tile.el.classList.remove("extended");
  expoEnd(tile);                  // the clip it replaces was a showing (if it played)
  tile.apex = apex;
  expoStart(tile);
  tile.mode = "offset"; // re-detected per stream on loadedmetadata
  tile.reqStart = apex.start;     // a transcoded clip's timeline begins AT the moment
  tile.label.innerHTML = esc(`#${apex.scene_id} · ${fmt(apex.start)} (${apex.duration.toFixed(0)}s)`)
    + (apex.taste != null ? ` · ${tasteHTML(apex.taste)}` : "");
  paintBadge(tile); wantTier(apex.scene_id);
  v.loop = false;
  const vrBox = v.parentElement; if (vrBox) vrBox.dataset.vr = apex && apex.vr ? "1" : apex && apex.vr === false ? "0" : "";   // one eye (vreye.js)
  v.src = apex.url;
  v.muted = true;
  v.load();
  if (State.playing) v.play().catch(() => {});
  if (!State.big) applyGridAudio();   // keep the hovered tile audible across clip changes
}

function advance(tile) {
  if (!State.playing || State.big === tile) return; // enlarged tile plays free
  const now = performance.now();
  if (tile.lastAdvance && now - tile.lastAdvance < 500) return;
  tile.lastAdvance = now;
  loadApex(tile);
}

// pin a good clip: stop cycling and let the scene play out (looping indefinitely)
function extendTile(tile) {
  if (!tile.apex) return;
  expoRespond(tile.apex.scene_id);
  const v = tile.video;
  tile.extended = true;
  tile.el.classList.add("extended");
  v.loop = true; // play to the end of the scene, then repeat — never auto-advance
  if (tile.mode !== "absolute") {
    // offset = short-clip stream with nothing past the moment; reload the full scene
    // so it can play forward. The loadedmetadata handler seeks back to apex.start.
    const vrBox = v.parentElement; if (vrBox) vrBox.dataset.vr = tile.apex && tile.apex.vr ? "1" : tile.apex && tile.apex.vr === false ? "0" : "";   // one eye (vreye.js)
    v.src = sceneStreamUrl(tile.apex.url);
    tile.reqStart = 0;
    v.load();
  }
  if (State.playing) v.play().catch(() => {});
}

// release the pin and resume normal cycling with a fresh apex
function unextendTile(tile) {
  tile.extended = false;
  tile.el.classList.remove("extended");
  tile.video.loop = false;
  loadApex(tile);
}

function makeTile(index) {
  const el = document.createElement("div");
  el.className = "tile";

  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";

  const label = document.createElement("span");
  label.className = "label";
  const badge = document.createElement("span");
  badge.className = "tile-tier";

  el.append(video, label, badge);
  const tile = { el, video, label, badge, index, apex: null, mode: "offset", lastAdvance: 0, extended: false };

  video.addEventListener("loadedmetadata", () => {
    if (!tile.apex || State.big === tile) return; // big mode drives seeking itself
    if (Number.isFinite(video.duration) && video.duration > tile.apex.duration + 5) {
      tile.mode = "absolute";
      video.currentTime = tile.apex.start;
    } else {
      tile.mode = "offset";
    }
  });

  video.addEventListener("timeupdate", () => {
    if (!tile.apex || State.big === tile || tile.extended) return; // extended: play on, never cycle
    const end = tile.mode === "absolute" ? tile.apex.end : tile.apex.duration;
    if (video.currentTime >= end - 0.25) advance(tile);
  });
  video.addEventListener("ended", () => { if (!tile.extended) advance(tile); });
  video.addEventListener("error", () => {
    if (State.big !== tile) setTimeout(() => advance(tile), 500);
  });

  el.addEventListener("click", (e) => {
    if (e.target.closest(".mb-controls, .mb-meta, .mb-menu")) return; // interacting, not toggling
    if (State.big === tile) return collapse(tile);
    if (State.big) collapse(State.big);
    expand(tile);
  });
  el.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    if (tile.apex && tile.apex.scene_id) openTileMenu(tile, e.clientX, e.clientY);
  });
  // touch: a long press opens the same menu (Chrome usually sends it as a
  // contextmenu; this covers a video that swallows it), and the tap that ends
  // it doesn't also enlarge the tile
  let lp = null, lpFired = false;
  el.addEventListener("touchstart", (e) => {
    lpFired = false;
    const t = e.touches[0];
    clearTimeout(lp);
    lp = setTimeout(() => {
      if (!tile.apex || !tile.apex.scene_id || document.querySelector(".mb-menu")) return;
      lpFired = true; openTileMenu(tile, t.clientX, t.clientY);
    }, 550);
  }, { passive: true });
  for (const ev of ["touchmove", "touchend", "touchcancel"]) el.addEventListener(ev, () => clearTimeout(lp), { passive: true });
  el.addEventListener("click", (e) => { if (lpFired) { lpFired = false; e.stopImmediatePropagation(); } }, true);
  el.addEventListener("mouseenter", () => { State.hover = tile; State.overTile = tile; applyGridAudio(); });
  el.addEventListener("mouseleave", () => { if (State.overTile === tile) State.overTile = null; applyGridAudio(); });
  return tile;
}

// --- enlarge in place ------------------------------------------------------

// a phone held upright: the same tiles in fewer columns (2 × 2 → four 16:9 tiles
// stacked), and an enlarged tile fills the board
function portraitBoard() { return innerWidth < innerHeight && innerWidth <= 700; }
function boardCols() { return portraitBoard() ? Math.ceil(State.n / 2) : State.n; }
function layoutBoard() {
  const board = document.getElementById("board"), n = State.n;
  if (!board || !n) return;
  const cols = boardCols();
  board.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
  board.style.gridTemplateRows = `repeat(${Math.ceil((n * n) / cols)}, 1fr)`;
  if (State.big) layoutBig(State.big, true);
}
let _relayout = null;
addEventListener("resize", () => { clearTimeout(_relayout); _relayout = setTimeout(layoutBoard, 150); });

function bigSpan(n) {
  return Math.min(n, Math.max(2, Math.ceil(n * 0.6)));
}

function layoutBig(tile, on) {
  const board = document.getElementById("board");
  const n = State.n;
  if (on && portraitBoard()) {                       // upright phone: the whole board
    tile.el.style.gridArea = "1 / 1 / -1 / -1";
    for (const t of State.tiles) if (t !== tile) t.el.style.display = "none";
    return;
  }
  if (on) {
    for (const t of State.tiles) t.el.style.display = "";
    const s = bigSpan(n);
    const r = Math.floor(tile.index / n);
    const c = tile.index % n;
    const r0 = Math.min(r, n - s);
    const c0 = Math.min(c, n - s);
    tile.el.style.gridArea = `${r0 + 1} / ${c0 + 1} / span ${s} / span ${s}`;
    board.style.gridAutoFlow = "dense";
    // keep exactly the cells that remain filled; hide the overflow tiles
    let room = n * n - s * s;
    for (const t of State.tiles) {
      if (t === tile) continue;
      t.el.style.display = room-- > 0 ? "" : "none";
    }
  } else {
    tile.el.style.gridArea = "";
    board.style.gridAutoFlow = "";
    for (const t of State.tiles) t.el.style.display = "";
  }
}

function sceneStreamUrl(apexUrl) {
  // rewrite start=<apex> to start=0 so the whole scene is seekable (apikey kept)
  try {
    const u = new URL(apexUrl, location.href);
    u.searchParams.set("start", "0");
    return u.toString();
  } catch {
    return apexUrl;
  }
}

function expand(tile) {
  if (tile.apex) expoRespond(tile.apex.scene_id);
  State.big = tile;
  document.body.classList.add("has-big");
  tile.el.classList.add("big");
  layoutBig(tile, true);
  applyGridAudio();   // enlarged tile owns audio now — silence the rest of the grid
  buildBigUI(tile);

  const v = tile.video;
  const apex = tile.apex;
  v.loop = false;
  v.muted = State.muted; v.volume = State.volume;   // enlarged tile carries the global audio
  const vrBox = v.parentElement; if (vrBox) vrBox.dataset.vr = apex && apex.vr ? "1" : apex && apex.vr === false ? "0" : "";   // one eye (vreye.js)
  v.src = sceneStreamUrl(apex.url);
  tile.reqStart = 0;
  v.load();
  const onMeta = () => {
    v.removeEventListener("loadedmetadata", onMeta);
    if (Number.isFinite(v.duration) && v.duration > 0) {
      tile.sceneDuration = v.duration;
      try {
        v.currentTime = Math.min(apex.start, v.duration - 0.1);
      } catch {}
      setupScrubber(tile);
    }
  };
  v.addEventListener("loadedmetadata", onMeta);
  if (State.playing) v.play().catch(() => {});
  loadMeta(tile);
}

function collapse(tile) {
  tile.el.classList.remove("big");
  layoutBig(tile, false);
  teardownBigUI(tile);
  State.big = null;
  document.body.classList.remove("has-big");
  tile.video.muted = true;
  loadApex(tile); // resume cycling with a fresh apex
  applyGridAudio(); // hover-to-hear resumes on the grid
}

// --- the enlarged tile's overlay UI (controls + editable stats) ------------

function buildBigUI(tile) {
  const meta = document.createElement("div");
  meta.className = "mb-meta";
  meta.innerHTML = `<div class="mb-title">#${tile.apex.scene_id}</div>
    <div class="mb-sub dim">loading…</div>
    <div class="mb-edit"></div>`;

  const controls = document.createElement("div");
  controls.className = "mb-controls";
  controls.innerHTML = `
    <button class="mb-play" title="play / pause">⏸</button>
    <div class="mb-seekwrap"><input class="mb-seek" type="range" min="0" max="1000" value="0" />
      <div class="mb-ticks"></div></div>
    <span class="mb-time dim">0:00 / 0:00</span>
    <button class="mb-mute" title="mute">🔊</button>`;

  tile.el.append(meta, controls);
  tile.ui = { meta, controls };

  const v = tile.video;
  v.muted = State.muted; v.volume = State.volume;   // enlarged tile carries the global audio
  controls.querySelector(".mb-play").addEventListener("click", () => {
    if (v.paused) v.play().catch(() => {}); else v.pause();
  });
  v.addEventListener("play", () => (controls.querySelector(".mb-play").textContent = "⏸"));
  v.addEventListener("pause", () => (controls.querySelector(".mb-play").textContent = "▶"));
  const mute = controls.querySelector(".mb-mute");
  mute.addEventListener("click", () => { State.muted = !State.muted; persistAudio(); applyAudio(); mute.textContent = State.muted ? "🔇" : "🔊"; });
  mute.textContent = State.muted ? "🔇" : "🔊";
  applyAudio();
}

function teardownBigUI(tile) {
  tile.ui?.meta.remove();
  tile.ui?.controls.remove();
  tile.ui = null;
}

function setupScrubber(tile) {
  const v = tile.video;
  const dur = tile.sceneDuration || v.duration || 0;
  if (!tile.ui || !dur) return;
  const seek = tile.ui.controls.querySelector(".mb-seek");
  const time = tile.ui.controls.querySelector(".mb-time");
  const ticks = tile.ui.controls.querySelector(".mb-ticks");
  seek.max = 1000;

  // chapter ticks: every apex belonging to this scene
  ticks.innerHTML = "";
  for (const a of State.apexes) {
    if (String(a.scene_id) !== String(tile.apex.scene_id)) continue;
    const tick = document.createElement("span");
    tick.className = "mb-tick";
    tick.style.left = `${(a.start / dur) * 100}%`;
    tick.title = `moment @ ${fmt(a.start)}`;
    tick.addEventListener("click", (e) => {
      e.stopPropagation();
      try { v.currentTime = a.start; } catch {}
    });
    ticks.appendChild(tick);
  }

  let dragging = false;
  const fmtTime = () => (time.textContent = `${fmt(v.currentTime)} / ${fmt(dur)}`);
  seek.addEventListener("input", () => {
    dragging = true;
    time.textContent = `${fmt((seek.value / 1000) * dur)} / ${fmt(dur)}`;
  });
  seek.addEventListener("change", () => {
    try { v.currentTime = (seek.value / 1000) * dur; } catch {}
    dragging = false;
  });
  v.addEventListener("timeupdate", () => {
    if (dragging || State.big !== tile) return;
    seek.value = Math.round((v.currentTime / dur) * 1000);
    fmtTime();
  });
  fmtTime();
}

// --- the enlarged tile's stats: grade chips + organized ------------------------

async function loadMeta(tile) {
  const sid = tile.apex.scene_id;
  const meta = tile.ui?.meta;
  if (!meta) return;
  let m;
  try {
    m = await api("/api/scene/" + sid);
  } catch {
    meta.querySelector(".mb-sub").textContent = "stats unavailable (open via the web app)";
    meta.querySelector(".mb-edit").innerHTML = "";
    return;
  }
  const perf = (m.performers || []).slice(0, 4).join(", ");
  const sub = [m.studio, perf].filter(Boolean).join(" · ");
  meta.querySelector(".mb-title").textContent = m.title || `scene ${sid}`;
  meta.querySelector(".mb-sub").textContent =
    [sub, m.date, (m.tags || []).slice(0, 4).join(", ")].filter(Boolean).join("  ·  ");
  const edit = meta.querySelector(".mb-edit");
  State.tierOf[String(sid)] = tierKey(m.rating100, m.o_counter);
  edit.innerHTML = `<div class="mb-grades"></div>
    <button class="mb-org ${m.organized ? "on" : ""}" title="organized">✓ organized</button>`;
  renderGradeChips(tile);
  wireStatEdits(tile, edit);
}

async function patchScene(sid, body) {
  return api("/api/scene/" + sid, {
    method: "PATCH",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
}

// grades go through the grade chips (your tier scheme); organized stays a toggle
function wireStatEdits(tile, edit) {
  const sid = tile.apex.scene_id;
  const org = edit.querySelector(".mb-org");
  org.addEventListener("click", async (e) => {
    e.stopPropagation();
    try {
      const m = await patchScene(sid, { organized: !org.classList.contains("on") });
      org.classList.toggle("on", !!m.organized);
    } catch {}
  });
}

// --- board layout ---------------------------------------------------------

const STAGGER_MS = 250;

function buildBoard(n) {
  if (State.big) collapse(State.big);
  for (const t of State.tiles) expoEnd(t);   // bank the old board's showings
  const board = document.getElementById("board");
  board.innerHTML = "";
  State.tiles = [];
  State.n = n;
  layoutBoard();
  board.style.gridAutoFlow = "";
  const generation = (State.boardGen = (State.boardGen || 0) + 1);
  for (let i = 0; i < n * n; i++) {
    const tile = makeTile(i);
    State.tiles.push(tile);
    board.appendChild(tile.el);
    setTimeout(() => {
      if (State.boardGen === generation) loadApex(tile);
    }, i * STAGGER_MS);
  }
  updateStatus();
}

// --- controls -------------------------------------------------------------

function setPlaying(on) {
  State.playing = on;
  document.getElementById("toggle").textContent = on ? "Pause" : "Play";
  for (const t of State.tiles) {
    if (on) t.video.play().catch(() => {});
    else t.video.pause();
  }
}

function reshuffle() {
  if (State.big) collapse(State.big);
  if (State.source === "foryou") fyRefetch(false);   // pull a genuinely fresh batch
  State.tiles.forEach((t, i) => setTimeout(() => loadApex(t), i * STAGGER_MS));
}

const steer = () => matchMedia("(pointer: coarse)").matches
  ? "tap a tile to enlarge · long-press to grade, save or explore"
  : "right-click, or hover + 1–" + MB_GRADES.length + " grade · ↑/↓ taste · S save · ⌫ back · U undo";
function updateStatus() {
  const pivot = State.pivot ? `${State.pivot} · ` : "";
  if (State.pivot) {   // a "more like this"/performer pivot — show ITS count, not For You coverage
    // the label already carries any ≥NN% floor; only add the "widens/tightens" hint
    // where the floor actually applies (moment pivot or a floor-aware pivot).
    const hint = (State.pivotSeed || State.pivotApplyFloor) ? " · floor widens/tightens" : "";
    setStatus(`${pivot}${State.apexes.length} moments · ${State.tiles.length} tiles${hint} · ${steer()}`);
    return;
  }
  if ((State.source === "foryou" || (State.source === "shuffle" && fyMinScore > 0)) && fyTotals) {
    // separate "matches your taste" (the whole board) from "loaded so far".
    const by = fyTotals.scored_by === "classifier" ? "your trained model"
      : fyTotals.scored_by === "modes" ? "your taste modes (nearest of your interests)"
      : fyTotals.scored_by === "centroid" ? "taste centroid (no trained model yet)" : "your taste";
    const floor = fyMinScore > 0 ? ` · ${floorLabel()}` : "";
    setStatus(`${pivot}Scored by ${by}${floor} · ≈${fmtN(fyTotals.scenes)} scenes / ${fmtN(fyTotals.moments)} moments match`
      + ` · ${State.apexes.length} loaded · ${State.tiles.length} tiles · ${steer()}`);
    return;
  }
  const label = State.shuffle
    ? `shuffle · ${(State.pool || []).length} scenes`
    : /^(concept|recipe|mix):/.test(State.source || "") ? conceptCount({ moments: State.apexes.length, scenes: new Set(State.apexes.map((a) => a.scene_id)).size }) + (State.eased === State.source ? " · its strictness setting left nothing, so eased a little" : "")
    : `${State.apexes.length} ${State.searchMode ? "moments" : "saved moments"}`;
  setStatus(`${pivot}${label} · ${State.tiles.length} tiles · ${steer()}`);
}
function fmtN(n) { return (n ?? 0).toLocaleString(); }

function fmt(sec) {
  sec = Math.max(0, sec || 0);
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function wireControls() {
  document.getElementById("grid").addEventListener("change", (e) => {
    buildBoard(parseInt(e.target.value, 10));
  });
  document.getElementById("toggle").addEventListener("click", () => setPlaying(!State.playing));
  document.getElementById("reshuffle").addEventListener("click", reshuffle);
  const floor = document.getElementById("floor");
  if (floor) {
    floor.addEventListener("input", () => {
      fyMinScore = parseFloat(floor.value) || 0;
      const v = document.getElementById("floor-val");
      if (v) v.innerHTML = floorHTML();
    });
    floor.addEventListener("change", () => {   // commit → re-apply the floor to what's driving the board
      persistFloor(fyMinScore);
      applyFloor();
    });
  }
  document.getElementById("refresh-lib").addEventListener("click", refreshChannel);
  document.getElementById("back")?.addEventListener("click", goBack);
  document.getElementById("crumbs")?.addEventListener("click", (e) => {
    const c = e.target.closest("[data-crumb]");
    if (c) jumpBack(+c.dataset.crumb);
  });
  document.getElementById("save-board")?.addEventListener("click", saveCurrentBoard);
  document.getElementById("mute").addEventListener("click", toggleMute);
  const vol = document.getElementById("volume");
  if (vol) {
    vol.value = State.volume;
    vol.addEventListener("input", () => {
      State.volume = parseFloat(vol.value);
      if (State.volume > 0 && State.muted) State.muted = false;   // nudging volume un-mutes
      persistAudio(); applyAudio();
      const mb = State.big?.ui?.controls.querySelector(".mb-mute");
      if (mb) mb.textContent = State.muted ? "🔇" : "🔊";
    });
  }
  applyAudio();
  document.addEventListener("keydown", onKey);
}

function toggleMute() {
  State.muted = !State.muted; persistAudio(); applyAudio();
  const mb = State.big?.ui?.controls.querySelector(".mb-mute");
  if (mb) mb.textContent = State.muted ? "🔇" : "🔊";
}
function nudgeFloor(delta) {
  const s = document.getElementById("floor");
  const max = s ? parseFloat(s.max) : 0.95;
  fyMinScore = Math.min(max, Math.max(0, +(fyMinScore + delta).toFixed(2)));
  syncFloorUI(); persistFloor(fyMinScore); applyFloor();
}
// board keyboard: drive and train without leaving the grid
function onKey(e) {
  if (e.key === "Escape") { closeTileMenu(); if (State.big) collapse(State.big); return; }
  const tag = (e.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select" || tag === "button") return;  // let fields/buttons handle their own keys
  const ft = focusedTile();
  switch (e.key) {
    case " ": e.preventDefault(); setPlaying(!State.playing); break;
    case "m": toggleMute(); break;
    case "r": reshuffle(); break;
    case "s": if (ft) saveApex(ft.apex.scene_id, tileTime(ft)); break;
    case "ArrowUp": if (ft) { e.preventDefault(); rateMoment(ft.apex.scene_id, tileTime(ft), 1); } break;
    case "ArrowDown": if (ft) { e.preventDefault(); rateMoment(ft.apex.scene_id, tileTime(ft), 0); } break;
    case "[": nudgeFloor(-0.05); break;
    case "]": nudgeFloor(0.05); break;
    case "Backspace": case "b": e.preventDefault(); goBack(); break;
    case "u": undoGrade(); break;
    case "1": case "2": case "3": case "4":
      if (ft && MB_GRADES[+e.key - 1]) gradeScene(ft.apex.scene_id, MB_GRADES[+e.key - 1]); break;
    default: break;
  }
}
// The moment on the SCENE's timeline. Stash direct-streams a file the browser can
// play (start= is ignored → the video clock IS the scene clock, "absolute"), but
// transcodes the rest — and a transcoded clip starts AT the moment, so its clock
// reads 0 there ("offset"). Saving/rating the raw clock in that case filed the
// moment near the start of the scene instead.
function tileTime(t) {
  const v = t.video;
  if (!v || !isFinite(v.currentTime)) return t.apex?.start || 0;
  const origin = t.mode === "absolute" ? 0 : (t.reqStart || 0);
  return origin + v.currentTime;
}

// --- sources: shuffle-all / apex tag / saved collection / search handoff ----

const SHUFFLE_MIN = 7, SHUFFLE_MAX = 22; // random clip length (s) => random intervals
// Tier badge — the O-count is the user's grade above 5★ (see peaks/tiers.py), so
// it's shown read-only here; grading happens in the app's Catalogue / viewer.
let MB_TIER_NAMES = { rejected: "Rejected", anomaly: "Anomaly",
  merveilleuse: "Merveilleuse", exceptionnelle: "Exceptionnelle", legendaire: "Légendaire" };
fetch("/api/catalogue/names").then((r) => (r.ok ? r.json() : null))
  .then((n) => { if (n) MB_TIER_NAMES = { ...MB_TIER_NAMES, ...n }; }).catch(() => {});
// a scene's tier from its Stash rating (0–100) + O-count — mirrors peaks/tiers.py
function tierKey(rating100, o) {
  const r = +rating100 || 0;
  if (r <= 0 || (r > 20 && r < 100)) return "unreviewed";
  if (r <= 20) return "rejected";
  const t = ({ 17: "exceptionnelle", 18: "legendaire", 19: "merveilleuse" })[+o || 0] || "anomaly";
  return MB_RETIRED.has(t) ? "anomaly" : t;
}
function tierBadge(t) {
  return t && t !== "unreviewed" ? `<span class="mb-tier tier-${t}">${esc(MB_TIER_NAMES[t] || t)}</span>` : "";
}

// --- grade from the board: your tiers, same keys as the Review queue ------------
const MB_GRADES = ["reject", "exceptionnelle", "legendaire", "merveilleuse"];   // keys 1–n
// a retired tier (Peaks → tiers) leaves the grade row; its O-count reads as an anomaly
let MB_RETIRED = new Set();
fetch("/api/tiers/state").then((r) => (r.ok ? r.json() : null)).then((st) => {
  MB_RETIRED = new Set((st && st.retired) || []);
  for (let i = MB_GRADES.length - 1; i >= 0; i--) if (MB_RETIRED.has(MB_GRADES[i])) MB_GRADES.splice(i, 1);
}).catch(() => {});
function gradeLabel(g) { return g === "reject" ? "Reject" : (MB_TIER_NAMES[g] || g); }
// a name that fits a phone's four-across row (your own tier names are trimmed)
const MB_SHORT = { merveilleuse: "Merv.", exceptionnelle: "Except.", legendaire: "Légend." };
function gradeShort(g) {
  const n = gradeLabel(g), s = MB_SHORT[g] || "";
  if (n.length <= 10) return n;
  return s && n.startsWith(s.replace(/\.$/, "")) ? s : n.slice(0, 7) + ".";
}
async function gradeScene(sid, grade) {
  sid = String(sid);
  expoRespond(sid, grade !== "reject");
  try {
    const r = await api("/api/catalogue/grade", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ scene_id: sid, grade }),
    });
    State.lastGrade = { sid, previous: r.previous || {}, grade };
    setTier(sid, (r.scene && r.scene.tier) || (grade === "reject" ? "rejected" : grade));
    flashStatus(`Graded ${gradeLabel(grade)} · #${sid} · U to undo`);
  } catch (e) { flashStatus("grade failed — " + e.message); }
}
async function undoGrade() {
  const g = State.lastGrade;
  if (!g) return flashStatus("nothing to undo");
  const p = g.previous;
  try {
    const r = await api("/api/catalogue/restore", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ scene_id: g.sid, rating100: p.rating100 ?? null, o_counter: p.o_counter || 0,
        tag_ids: p.tag_ids ?? null, organized: p.organized ?? null }),
    });
    setTier(g.sid, (r.scene && r.scene.tier) || tierKey(p.rating100, p.o_counter));
    State.lastGrade = null;
    flashStatus(`Undid the ${gradeLabel(g.grade)} grade on #${g.sid}`);
  } catch (e) { flashStatus("undo failed — " + e.message); }
}
// remember a scene's tier and repaint its tile badges + the enlarged panel
function setTier(sid, tier) {
  State.tierOf[String(sid)] = tier;
  for (const t of State.tiles) if (t.apex && String(t.apex.scene_id) === String(sid)) paintBadge(t);
  if (State.big && String(State.big.apex?.scene_id) === String(sid)) renderGradeChips(State.big);
  keepTierChannelPure(String(sid), tier);
}
// a tier channel plays only its own tier: grade a scene out of it and its moments
// leave the rotation (the tile on screen stays until it rotates); grade it back
// in — or undo — and they return. Pivots are "more like this" and aren't touched.
// The "no saved moments" channel goes by saves, not grade: a scene leaves when
// you save a moment in it (or reject it), and grading it otherwise keeps it.
const tierPruned = new Map();   // scene_id -> {apexes, base} taken out of the channel
const savedHere = new Set();    // scenes you saved a moment in from the board
function keepTierChannelPure(sid, tier) {
  if (!(State.source || "").startsWith("tier:") || State.pivot) return;
  const keys = State.source.slice(5).split(",");
  const inChannel = keys.includes("unsaved") ? tier !== "rejected" && !savedHere.has(sid) : keys.includes(tier);
  const mine = (a) => String(a.scene_id) === sid;
  if (!inChannel) {
    if (tierPruned.has(sid)) return;
    const out = { apexes: State.apexes.filter(mine), base: (State.base || []).filter(mine) };
    if (!out.apexes.length && !out.base.length) return;
    if (out.apexes.length === State.apexes.length) return;   // never empty the board
    tierPruned.set(sid, out);
    State.apexes = State.apexes.filter((a) => !mine(a));
    if (State.base) State.base = State.base.filter((a) => !mine(a));
  } else {
    const back = tierPruned.get(sid);
    if (!back) return;
    tierPruned.delete(sid);
    State.apexes = State.apexes.concat(back.apexes);
    if (State.base) State.base = State.base.concat(back.base);
  }
  pickApex = makeQueuePicker(State.apexes);
}
function renderGradeChips(tile) {
  const box = tile.ui?.meta.querySelector(".mb-grades");
  if (!box) return;
  const tier = State.tierOf[String(tile.apex.scene_id)];
  const cur = tier === "rejected" ? "reject" : tier;
  box.innerHTML = MB_GRADES.map((g, i) =>
    `<button class="mb-g g-${g} ${g === cur ? "cur" : ""}" data-g="${g}" title="Grade ${esc(gradeLabel(g))} (${i + 1})"><span class="k">${i + 1}</span>${esc(gradeLabel(g))}</button>`).join("");
  box.querySelectorAll("[data-g]").forEach((b) => b.addEventListener("click", (e) => {
    e.stopPropagation(); gradeScene(tile.apex.scene_id, b.dataset.g);
  }));
}
// tile badges: tiers for the scenes on screen, fetched in small batches
const tierQueue = new Set();
let tierTimer = null;
function paintBadge(tile) {
  const el = tile.badge;
  if (!el || !tile.apex) return;
  el.innerHTML = tierBadge(State.tierOf[String(tile.apex.scene_id)]);
}
function wantTier(sid) {
  sid = String(sid);
  if (sid in State.tierOf) return;
  tierQueue.add(sid);
  clearTimeout(tierTimer);
  tierTimer = setTimeout(async () => {
    const ids = [...tierQueue]; tierQueue.clear();
    try {
      const d = await api("/api/board/tiers?ids=" + encodeURIComponent(ids.join(",")));
      for (const id of ids) State.tierOf[id] = (d.tiers || {})[id] || "unreviewed";
      for (const t of State.tiles) paintBadge(t);
    } catch { /* badges are a nicety */ }
  }, 250);
}
// --- plain words for taste (the app's static/words.js; numbers if it's absent) -----
const MW = window.Words || null;
let SCALE = null;          // your library's taste cutoffs (trained-model scores)
if (MW) MW.tasteScale().then((x) => { SCALE = x; syncFloorUI(); updateStatus(); });
const pctN = (v) => Math.round(v * 100) + "%";
// "Strong and up" (+ "≥ 60%" when exact numbers are on) — for plain-text labels
function floorLabel(v = fyMinScore) {
  if (!(v > 0)) return "off";
  if (!MW || !SCALE) return `≥ ${pctN(v)}`;
  const w = MW.floorWord(v, SCALE.moment);
  return MW.numbersShown() ? `${w} (≥ ${pctN(v)})` : w;
}
function floorHTML(v = fyMinScore) {
  if (!(v > 0)) return "off";
  if (!MW || !SCALE) return pctN(v);
  return esc(MW.floorWord(v, SCALE.moment)) + MW.num(pctN(v));
}
function tasteHTML(score) {
  if (score == null) return "";
  return MW && SCALE ? MW.tasteHTML(score, SCALE.moment) : pctN(score);
}
function esc(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
function withStart(url, start) {
  try { const u = new URL(url, location.href); u.searchParams.set("start", Math.round(start)); return u.toString(); }
  catch { return url; }
}
// shuffle: a fresh random moment (random scene, random start, random length)
function randomMoment() {
  const pool = State.pool;
  if (!pool || !pool.length) return null;
  const s = pool[Math.floor(Math.random() * pool.length)];
  const dur = s.duration || 60;
  const clip = SHUFFLE_MIN + Math.random() * (SHUFFLE_MAX - SHUFFLE_MIN);
  const start = Math.max(0, Math.random() * Math.max(1, dur - clip));
  return {
    scene_id: s.scene_id, start: Math.round(start), end: Math.round(start + clip),
    duration: Math.round(clip), url: withStart(s.url, start),
  };
}

// --- For You: an endless, non-repeating taste channel -----------------------
// Instead of the old ~80-item feed + memoryless weighted picker (which starved
// the tail and looped in ~1-2 min), pull a big varied pool from the API, play
// each moment once (weighted shuffle) before repeating, and refetch a fresh
// batch — excluding scenes already shown — when the queue runs low. Endless.
const FY_CLIP = 20;                      // fallback clip seconds when the server sends no span
// A moment's clip length. Prefer the server's smart, content-aware span
// (start/end/duration from clip_span — holds the moment until the frame drifts),
// falling back to a fixed FY_CLIP window for older payloads / un-embedded scenes.
function hitClip(h) {
  const start = +h.time || 0;
  const d = +h.duration;
  if (Number.isFinite(d) && d > 0) return { start, dur: d };
  const s = +h.start, e = +h.end;
  if (Number.isFinite(s) && Number.isFinite(e) && e > s) return { start, dur: e - s };
  return { start, dur: FY_CLIP };
}
const PIVOT_PER_SCENE = 100;             // performer board: moments sampled per scene, well-spaced
const PIVOT_COUNT = 2000;                // performer board: max moments pulled (tab "Board" + pivot) — 16 play at once
const PIVOT_SEND = 2000;                 // "more like this": best this many sent (the status still counts all)
const fyState = { exclude: new Set(), queue: [], recent: [], refetching: false };
let fyMinScore = 0;                        // the "taste floor" tightener (0 = off → every scene's peak)
let fyTotals = null;                       // {scenes, moments, scored_by} for the current floor
let boardSearch = null;                   // {q,min,per,neg,taste} when replaying a search
let boardPerformer = null;                // {id,name,query} when playing a performer's best
let boardStat = null;                     // {metric,id,label} when playing a Statistics-tab stat
let boardStudio = null;                   // {name} when playing a studio's best moments
let boardConceptNames = {};               // concept key → its name (for the status line)
function fyReset() { fyState.exclude.clear(); fyState.queue = []; fyState.recent = []; fyState.refetching = false; }
function fyBoardUrl(withExclude) {
  const ex = withExclude ? [...fyState.exclude].join(",") : "";
  return "/api/foryou/board?count=400"
    + (ex ? "&exclude=" + encodeURIComponent(ex) : "")
    + "&min_score=" + fyMinScore    // always sent, so 0 truly means "off"
    + profileParam();
}
function syncFloorUI() {
  const s = document.getElementById("floor"), v = document.getElementById("floor-val");
  if (s) s.value = fyMinScore;
  if (v) v.innerHTML = floorHTML();
}
// the taste floor is shared with the app (Taste Metrics slider) via localStorage,
// so it stays in sync across the tab and the board.
const FLOOR_KEY = "peaks_taste_floor";
function persistFloor(v) { try { localStorage.setItem(FLOOR_KEY, String(v)); } catch { /* ignore */ } }
function readPersistedFloor() {
  try { const v = parseFloat(localStorage.getItem(FLOOR_KEY)); return isFinite(v) ? v : null; } catch { return null; }
}
// --- the taste floor, on every channel -------------------------------------------
// "server": the channel's own API filters by taste (For You, Performer, the moment
// and actress pivots). "shuffle": the whole-library shuffle — with a floor it becomes
// a uniform random draw above it. "filter": every other channel keeps its full list
// (State.base) and plays only the moments whose taste score clears the floor —
// scores fetched once, on the same scale For You uses.
function floorMode() {
  if (State.pivot) return (State.pivotSeed || State.pivotApplyFloor) ? "server" : "filter";
  if (State.source === "foryou" || State.source === "performer") return "server";
  if (State.source === "shuffle") return "shuffle";
  return "filter";
}
// → false while the server is still preparing taste scores (fresh model, first
// run after a restart with nothing saved): the channel then plays unfiltered
async function ensureScores(list) {
  const need = list.filter((a) => a.taste === undefined);
  for (let i = 0; i < need.length; i += 5000) {
    const part = need.slice(i, i + 5000);
    let d = null;
    try {
      d = await api("/api/taste/scores", {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ items: part.map((a) => [String(a.scene_id), +a.start || 0]) }),
      });
    } catch { d = null; }
    if (d && d.scored_by === "pending") return false;   // leave them unscored — ask again soon
    part.forEach((a, k) => { a.taste = d && d.scores ? d.scores[k] : null; });
  }
  return true;
}
async function filterToFloor() {
  const base = State.base || [];
  if (fyMinScore > 0 && base.length && !(await ensureScores(base))) {
    State.apexes = base.slice();
    State.floorNote = "taste scores are being prepared — playing all for now";
    pickApex = makeQueuePicker(State.apexes);
    syncFloorVisibility();
    setTimeout(() => {   // try again once they're ready
      if (State.base === base && fyMinScore > 0 && floorMode() === "filter")
        filterToFloor().then(() => { reshuffle(); updateStatus(); });
    }, 15000);
    return;
  }
  if (fyMinScore > 0 && base.length) {
    const kept = base.filter((a) => a.taste != null && a.taste >= fyMinScore);
    if (kept.length) {
      State.apexes = kept;
      State.floorNote = `${kept.length.toLocaleString()} of ${base.length.toLocaleString()} moments`;
    } else {   // nothing clears it: say so, keep playing the channel
      State.apexes = base.slice();
      State.floorNote = `nothing ${floorLabel().toLowerCase()} here — playing all`;
    }
  } else {
    State.apexes = base.slice();
    State.floorNote = "";
  }
  pickApex = makeQueuePicker(State.apexes);
  syncFloorVisibility();
}
// re-apply the current floor to whatever is driving the board
function applyFloor() {
  const mode = floorMode();
  if (mode === "filter") { filterToFloor().then(() => { reshuffle(); updateStatus(); }); return; }
  if (mode === "shuffle") { loadSource("shuffle"); return; }
  // a seeded moment pivot re-filters THAT moment (in place — not a new pivot)
  if (State.pivotSeed) { moreLikeThis(State.pivotSeed.scene_id, State.pivotSeed.t, true); return; }
  // any other pivot re-runs only how it registered — NEVER fall through to a source
  // rebuild, which would swap the board out from under the pivot (the taste-floor bug).
  if (State.pivot) { if (State.pivotApplyFloor) State.pivotApplyFloor(); return; }
  if (State.source === "performer") { loadSource("performer"); return; }
  if (State.source === "foryou") {
    fyReset();
    fyRefetch(true).then(() => { updateStatus(); reshuffle(); });
  }
}

function fyHitToApex(h) {
  const { start, dur } = hitClip(h);
  return {
    scene_id: h.scene_id, start: Math.round(start), end: Math.round(start + dur),
    duration: Math.round(dur), url: h.stream, score: h.score ?? 1, title: h.title || "", vr: h.vr,
  };
}
// order key = random^(1/score): higher-taste moments tend to come earlier, but
// every item still appears exactly once before the queue is exhausted.
// play-each-once picker over a STATIC pool (collections, search results): every
// clip plays before any repeats, so a big saved set actually shows all of it.
function makeQueuePicker(apexes) {
  let queue = fyWeightedShuffle(apexes);
  const recent = [];
  return function () {
    if (!queue.length) queue = fyWeightedShuffle(apexes);   // exhausted → reshuffle
    for (let i = 0; i < queue.length && i < 6; i++) {
      if (!recent.includes(String(queue[i].scene_id))) {
        const c = queue.splice(i, 1)[0];
        recent.push(String(c.scene_id)); if (recent.length > 8) recent.shift();
        return c;
      }
    }
    return queue.shift();
  };
}
function fyWeightedShuffle(items) {
  return items
    .map((a) => [a, Math.pow(Math.random(), 1 / Math.max(a.score ?? 1, 0.05))])
    .sort((x, y) => y[1] - x[1])
    .map((o) => o[0]);
}
// For You ordering: with a taste floor set, the floor is the quality gate → order
// uniformly at random (no score bias) so the feed is truly random within it. With
// the floor off, keep the score-weighted shuffle that surfaces your strongest first.
function fyShuffle(items) {
  if (fyMinScore > 0) {
    const a = items.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }
  return fyWeightedShuffle(items);
}
async function fyRefetch(reset) {
  if (fyState.refetching) return;
  fyState.refetching = true;
  try {
    let d;
    try { d = await api(fyBoardUrl(true)); }
    catch { d = { items: [] }; }
    let items = (d.items || []).filter((h) => h.scene_id && h.stream).map(fyHitToApex);
    if (!items.length && fyState.exclude.size) {   // whole library cycled — start fresh
      fyState.exclude.clear();
      try { d = await api(fyBoardUrl(false)); } catch { d = { items: [] }; }
      items = (d.items || []).filter((h) => h.scene_id && h.stream).map(fyHitToApex);
      reset = true;
    }
    if (d.scenes != null) fyTotals = { scenes: d.scenes, moments: d.moments, scored_by: d.scored_by };
    if (reset) { State.apexes = items; fyState.queue = []; }
    else State.apexes = State.apexes.concat(items);
    for (const a of items) fyState.exclude.add(String(a.scene_id));
    fyState.queue = fyState.queue.concat(fyShuffle(items));
    updateStatus();
  } finally { fyState.refetching = false; }
}
function fyPick() {
  if (fyState.queue.length < 6 && !fyState.refetching) fyRefetch(false);   // prefetch ahead
  if (!fyState.queue.length) {
    if (!State.apexes.length) return null;
    fyState.queue = fyShuffle(State.apexes);   // nothing fresh yet: recycle the pool
  }
  // don't show the same scene as the last few picks (across tiles)
  for (let i = 0; i < fyState.queue.length && i < 6; i++) {
    if (!fyState.recent.includes(String(fyState.queue[i].scene_id))) {
      const cand = fyState.queue.splice(i, 1)[0];
      fyState.recent.push(String(cand.scene_id));
      if (fyState.recent.length > 8) fyState.recent.shift();
      return cand;
    }
  }
  return fyState.queue.shift();   // all recent: take the head anyway
}

// --- in-the-moment right-click menu: drive the board without leaving ---------
function closeTileMenu() {
  document.querySelectorAll(".mb-menu").forEach((m) => m.remove());
  document.removeEventListener("click", closeTileMenu, true);
  if (State.menuTile) { State.menuTile = null; applyGridAudio(); }   // resume normal hover-to-hear
}
function openTileMenu(tile, x, y) {
  closeTileMenu();
  State.menuTile = tile;   // keep this tile audible while its menu is up
  const apex = tile.apex;
  const t = tileTime(tile);   // scene time, whichever way this tile is streamed
  // deep-link out to the real Stash scene page, seeked to this moment (?t=seconds)
  let stashHref = null;
  try { stashHref = new URL(apex.url, location.href).origin + "/scenes/" + apex.scene_id + "?t=" + Math.round(t); }
  catch { stashHref = null; }
  // "Save moment" flips to "Unsave moment" once we confirm this moment is already
  // saved (checked async below, anchored on the moment's canonical start).
  const apexState = { is: false };
  const items = [
    // taste actions
    ["👍 More of this (my taste)", () => rateMoment(apex.scene_id, t, 1)],
    ["👎 Less of this", () => rateMoment(apex.scene_id, t, 0)],
    ["★ Save moment", () => apexState.is ? removeApex(apex.scene_id, apexState.marker) : saveApex(apex.scene_id, t), "apex"],
    // explore more — narrowest to broadest scope
    ["🎞 More moments in this scene", () => moreInThisScene(apex.scene_id)],
    ["🔎 More like this moment", () => moreLikeThis(apex.scene_id, t)],
    ["🎬 More of this moment (same actress)", () => moreMomentSameActress(apex.scene_id, t)],
    ["🎬 More from this actress", () => moreFromActress(apex.scene_id)],
  ];
  if (tile.extended) items.push(["⏹ Stop extending (resume cycling)", () => unextendTile(tile)]);
  else items.push(["⏱ Extend (keep this scene playing)", () => extendTile(tile)]);
  if (stashHref) items.push(["📺 Open in Stash (this moment)", () => window.open(stashHref, "_blank", "noopener")]);
  items.push(
    ["⭐ Save her best as a playlist", () => saveHerBest(apex.scene_id)],
    ["💾 Save this board as a playlist", () => saveCurrentBoard()],
  );
  if (State.sourceSpec) items.push(["🔴 Save as LIVE playlist (re-derives each open)", () => saveLivePlaylist()]);
  if (State.history.length) items.push(["← Back (previous board)", () => goBack()]);
  if (State.pivot) items.push([`↩ Back to ${channelName()}`, () => refreshChannel()]);

  const menu = document.createElement("div");
  menu.className = "mb-menu";
  // grade the scene with your tiers — same keys as the Review queue (1 Reject … 5 Légendaire)
  const grades = document.createElement("div");
  grades.className = "mb-menu-grades";
  const curTier = State.tierOf[String(apex.scene_id)];
  MB_GRADES.forEach((g, i) => {
    const b = document.createElement("button");
    b.className = `g-${g}` + ((curTier === g || (g === "reject" && curTier === "rejected")) ? " cur" : "");
    b.innerHTML = `<span class="k">${i + 1}</span><span class="nl">${esc(gradeLabel(g))}</span><span class="ns">${esc(gradeShort(g))}</span>`;
    b.title = `Grade this scene ${gradeLabel(g)} (${i + 1})`;
    b.addEventListener("click", (e) => { e.stopPropagation(); closeTileMenu(); gradeScene(apex.scene_id, g); });
    grades.appendChild(b);
  });
  menu.appendChild(grades);
  items.forEach(([label, fn, role]) => {
    const b = document.createElement("button");
    b.textContent = label;
    if (role) b.dataset.role = role;
    b.addEventListener("click", (e) => { e.stopPropagation(); closeTileMenu(); fn(); });
    menu.appendChild(b);
  });
  document.body.appendChild(menu);
  const mw = menu.offsetWidth, mh = menu.offsetHeight;
  menu.style.left = Math.min(x, innerWidth - mw - 8) + "px";
  menu.style.top = Math.min(y, innerHeight - mh - 8) + "px";
  applyGridAudio();   // keep this tile audible now, before mouseleave nulls overTile
  setTimeout(() => document.addEventListener("click", closeTileMenu, true), 0);
  // confirm apex status out-of-band; flip the toggle to "Remove" only if it is one
  checkApex(apex, t).then((m) => {
    if (!m || !menu.isConnected) return;
    apexState.is = true; apexState.marker = m;
    const b = menu.querySelector('[data-role="apex"]');
    if (b) b.textContent = "✖ Unsave moment";
  });
}

function apexFromHit(h) {
  const { start, dur } = hitClip(h);
  return {
    scene_id: h.scene_id, start: Math.round(start), end: Math.round(start + dur),
    duration: Math.round(dur), url: h.stream, score: h.score ?? 1, title: h.title || "", vr: h.vr,
  };
}
// --- pivots, with history: every pivot remembers the board it came from ----------
function snapshotBoard() {
  return { apexes: State.apexes, base: State.base, pivot: State.pivot, pivotSeed: State.pivotSeed,
    pivotApplyFloor: State.pivotApplyFloor, sourceSpec: State.sourceSpec, pick: pickApex,
    searchMode: State.searchMode, shuffle: State.shuffle, floorNote: State.floorNote };
}
function pushHistory() {
  State.history.push(snapshotBoard());
  if (State.history.length > 30) State.history.shift();
}
// ← Back: the previous board exactly as it was (re-filtered if the floor moved)
function goBack() {
  if (!State.history.length) { if (State.pivot) refreshChannel(); return; }
  beginNav();   // drop any pivot still loading — Back wins
  if (State.big) collapse(State.big);
  const b = State.history.pop();
  Object.assign(State, { apexes: b.apexes, base: b.base, pivot: b.pivot, pivotSeed: b.pivotSeed,
    pivotApplyFloor: b.pivotApplyFloor, sourceSpec: b.sourceSpec, searchMode: b.searchMode,
    shuffle: b.shuffle, floorNote: b.floorNote });
  pickApex = b.pick;
  const done = () => { syncFloorVisibility(); syncNav(); reshuffle(); updateStatus(); };
  if (floorMode() === "filter" && State.base && State.base.length) filterToFloor().then(done);
  else done();
}
// breadcrumb click: back to that board, dropping everything after it
function jumpBack(i) {
  if (i < 0 || i >= State.history.length) return;
  State.history.length = i + 1;
  goBack();
}
// ↻ Refresh (or ↩ Back to <channel> mid-pivot): rebuild the channel you entered
// with, restoring the floor you entered with
function refreshChannel() {
  const src = State.source || document.getElementById("source").value;
  if ((State.pivot || State.pivotSeed) && State.entryFloor != null && State.entryFloor !== fyMinScore) {
    fyMinScore = State.entryFloor;
    syncFloorUI(); persistFloor(fyMinScore);
  }
  loadSource(src, { refresh: true });
}
function channelName() {
  const sel = document.getElementById("source");
  const o = sel && sel.options[sel.selectedIndex];
  return o ? o.textContent.replace(/^(Tiers?|Playlist|Stat|Performer|Studio):\s*/, "").replace(/\s*\(\d+\)$/, "") : "channel";
}
function short(t, n = 24) { return t.length > n ? t.slice(0, n - 1) + "…" : t; }
function syncNav() {
  const back = document.getElementById("back");
  if (back) back.hidden = !State.history.length;
  const rf = document.getElementById("refresh-lib");
  if (rf) {
    const name = channelName();
    rf.textContent = State.pivot ? `↩ Back to ${short(name)}` : "↻ Refresh";
    rf.title = State.pivot ? `Leave the pivot and return to ${name} as you entered it`
      : "Rebuild this channel from Stash — picks up new scenes and saved moments";
    rf.classList.toggle("on", !!State.pivot);
  }
  const el = document.getElementById("crumbs");
  if (el) {
    if (!State.pivot && !State.history.length) el.innerHTML = "";
    else {
      const names = State.history.map((h) => h.pivot || channelName());
      el.innerHTML = names.map((n, i) => `<a data-crumb="${i}" title="Back to this board">${esc(short(n, 32))}</a>`).join(" › ")
        + ` › <b>${esc(short(State.pivot || channelName(), 40))}</b>`;
    }
  }
}
// swap the whole board to a new pool live — no reload. `rerun` re-applies the
// current pivot (floor change) instead of stacking a new one.
function pivotBoard(apexes, label, meta = {}, rerun = false, tok = null) {
  if (isStale(tok)) return false;
  if (!apexes.length) { flashStatus("nothing to show"); return false; }
  if (!rerun) pushHistory();
  if (State.big) collapse(State.big);
  State.pivot = label;
  State.pivotSeed = meta.seed || null;
  State.pivotApplyFloor = meta.applyFloor || null;
  State.sourceSpec = meta.spec || null;
  State.searchMode = true; State.shuffle = false;
  State.base = apexes.slice(); State.apexes = apexes; State.floorNote = "";
  pickApex = makePicker(State.apexes);
  const done = () => { if (isStale(tok)) return; syncFloorVisibility(); syncNav(); reshuffle(); updateStatus(); };
  if (floorMode() === "filter") filterToFloor().then(done);
  else done();
  return true;
}
async function moreLikeThis(scene_id, t, rerun = false) {
  if (!rerun) expoRespond(scene_id);
  // with a floor set, every match above it (the count follows the slider);
  // with it off, a generous default
  const tok = beginNav();
  flashStatus("finding similar…");
  try {
    const qs = new URLSearchParams({ scene_id, t });
    if (fyMinScore > 0) { qs.set("min_score", fyMinScore); qs.set("limit", PIVOT_SEND); }
    else qs.set("top_k", 300);
    const d = await navApi(tok, "/api/search/similar?" + qs.toString());
    if (isStale(tok)) return;
    const items = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
    const flr = fyMinScore > 0 ? ` · ${floorLabel()}` : "";
    const of = d.total > items.length ? ` (best of ${d.total.toLocaleString()})` : "";
    if (pivotBoard(items, `🔎 more like that moment${flr}`,
      { seed: { scene_id, t }, spec: { kind: "similar", scene_id, t } }, rerun, tok))
      flashStatus(`🔎 ${items.length.toLocaleString()} moments like that${of}${flr}`);
  } catch (e) { if (!isStale(tok)) flashStatus(e.message); }
}
async function saveHerBest(scene_id) {
  expoRespond(scene_id);
  flashStatus("finding her best…");
  let d;
  try { d = await api(`/api/performer/best?scene_id=${encodeURIComponent(scene_id)}&count=500`); }
  catch (e) { return flashStatus(e.message); }
  const apexes = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
  if (!apexes.length) return flashStatus(d.performer ? `no embedded moments for ${d.performer}` : "no performer here");
  const name = prompt(`Save ${d.performer || "her"}'s best as a playlist:`, (d.performer || "performer") + " — best of");
  if (!name) return;
  try {
    await api("/api/collection", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ name, apexes }) });
    flashStatus(`saved "${name}" (${apexes.length})`);
  } catch (e) { flashStatus(e.message); }
}
// Train from the board: shape your taste (👍/👎) or bank a moment (★ apex) right
// where you're watching, using the same endpoints Explore/the viewer use.
async function rateMoment(scene_id, t, label) {
  expoRespond(scene_id, !!label);
  try {
    await api(`/api/label?scene_id=${encodeURIComponent(scene_id)}&t=${(+t || 0).toFixed(2)}&label=${label}` + profileParam(),
      { method: "POST" });
    flashStatus(label ? "👍 added to your taste" : "👎 noted — less like that");
  } catch (e) { flashStatus(e.message); }
}
async function saveApex(scene_id, t) {
  expoRespond(scene_id);
  try {
    const r = await api(`/api/scene/${encodeURIComponent(scene_id)}/apex?t=${(+t || 0).toFixed(2)}` + tagParam(), { method: "POST" });
    savedHere.add(String(scene_id));
    if (r && r.promoted_from) setTier(scene_id, "legendaire");   // saving promotes the scene
    else keepTierChannelPure(String(scene_id), State.tierOf[String(scene_id)] || "unreviewed");
    flashStatus("★ saved moment @ " + fmt(t) + (r && r.promoted_from ? ` · scene now ${gradeLabel("legendaire")}` : ""));
  } catch (e) { flashStatus(e.message); }
}
// is a saved moment on this clip? Looks across the clip's whole span (you may
// have saved it a few seconds in) and around where it's playing now; returns
// {marker_id, seconds} of the one nearest the playhead, or null.
async function checkApex(apex, now) {
  const lo = Math.min(apex.start, now) - 2, hi = Math.max(apex.end || apex.start, now) + 2;
  const mid = (lo + hi) / 2;
  try {
    const d = await api(`/api/scene/${encodeURIComponent(apex.scene_id)}/apex?t=${mid.toFixed(2)}&tol=${((hi - lo) / 2).toFixed(2)}` + tagParam());
    return d && d.is_apex ? { marker_id: d.marker_id, seconds: d.seconds } : null;
  } catch { return null; }
}
async function removeApex(scene_id, marker) {
  if (!marker) return;
  try {
    await api(`/api/scene/${encodeURIComponent(scene_id)}/apex?t=${(+marker.seconds || 0).toFixed(2)}&marker_id=${encodeURIComponent(marker.marker_id)}` + tagParam(), { method: "DELETE" });
    flashStatus("✖ unsaved moment @ " + fmt(+marker.seconds || 0));
  } catch (e) { flashStatus(e.message); }
}
// Save whatever is currently driving the board — a "more like this" rabbit hole,
// a performer pivot, a search, For You, anything — as a collection you can replay.
async function saveCurrentBoard() {
  const apexes = (State.apexes || []).filter((a) => a.scene_id && (a.url || a.stream));
  if (!apexes.length) return flashStatus("nothing on the board to save yet");
  const base = State.pivot ? State.pivot.replace(/^[^A-Za-z0-9]+/, "").trim() : "megaboard";
  const name = prompt(`Save these ${apexes.length} moments as a playlist:`, base + " — playlist");
  if (!name) return;
  try {
    await api("/api/collection", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ name, apexes }),
    });
    flashStatus(`saved "${name}" (${apexes.length} moments)`);
  } catch (e) { flashStatus(e.message); }
}
// Save the board's SOURCE (not a frozen snapshot): a live playlist re-derives its
// moments from your current taste + library every time you open it.
async function saveLivePlaylist() {
  if (!State.sourceSpec) return flashStatus("this board can't be saved live");
  const apexes = (State.apexes || []).filter((a) => a.scene_id && (a.url || a.stream));
  const base = State.pivot ? State.pivot.replace(/^[^A-Za-z0-9]+/, "").trim() : "live";
  const name = prompt("Save as a LIVE playlist (re-derives each open):", base + " — live");
  if (!name) return;
  try {
    await api("/api/collection", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ name, apexes, live: true, source: State.sourceSpec }),
    });
    flashStatus(`🔴 saved live playlist "${name}"`);
  } catch (e) { flashStatus(e.message); }
}
// Broad by default: her FULL spread across every embedded scene, floor OFF —
// pivoting shouldn't confine you to the curated taste feed. Moving the floor
// re-runs it tightened (in place, via pivotApplyFloor).
async function moreFromActress(scene_id, tighten = false) {
  if (!tighten) expoRespond(scene_id);
  const tok = beginNav();
  flashStatus("finding her scenes…");
  try {
    const useFloor = tighten && fyMinScore > 0;
    const qs = new URLSearchParams({ scene_id, count: PIVOT_COUNT, per_scene: PIVOT_PER_SCENE, enrich: 300 });
    if (useFloor) qs.set("min_score", fyMinScore);
    else qs.set("spread", "true");   // broad, unfiltered span of her scenes
    const d = await navApi(tok, "/api/performer/best?" + qs.toString());
    if (isStale(tok)) return;
    const apexes = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
    if (!apexes.length) return flashStatus(d.performer ? `no embedded moments for ${d.performer}` : "no performer info for this scene");
    const tag = useFloor ? ` · ${floorLabel()}` : " · full spread";
    if (pivotBoard(apexes, "🎬 " + (d.performer || "this actress") + tag,
      { applyFloor: () => moreFromActress(scene_id, true), spec: { kind: "performer", scene_id } }, tighten, tok))
      flashStatus(`🎬 ${apexes.length} moments from ${d.performer || "her"}${tag}`);
  } catch (e) { if (!isStale(tok)) flashStatus(e.message); }
}
// similar moments to THIS one, but only across this scene's performer
async function moreMomentSameActress(scene_id, t) {
  expoRespond(scene_id);
  const tok = beginNav();
  flashStatus("finding her moments like this…");
  try {
    const d = await navApi(tok, "/api/board/performer_moment?" + new URLSearchParams({ scene_id, t }).toString());
    if (isStale(tok)) return;
    const apexes = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
    if (!apexes.length) return flashStatus(d.performer ? `no similar moments for ${d.performer}` : "no performer info for this scene");
    pivotBoard(apexes, "🎬 more like this · " + (d.performer || "same actress"),
      { spec: { kind: "performer_moment", scene_id, t } }, false, tok);
  } catch (e) { if (!isStale(tok)) flashStatus(e.message); }
}
// stay in this scene: a diverse spread of its moments
async function moreInThisScene(scene_id) {
  expoRespond(scene_id);
  const tok = beginNav();
  flashStatus("gathering this scene…");
  try {
    const d = await navApi(tok, `/api/scene/${encodeURIComponent(scene_id)}/moments`);
    if (isStale(tok)) return;
    const apexes = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
    if (!apexes.length) return flashStatus("no other embedded moments in this scene");
    pivotBoard(apexes, "🎞 more in scene #" + scene_id, { spec: { kind: "scene", scene_id } }, false, tok);
  } catch (e) { if (!isStale(tok)) flashStatus(e.message); }
}
function setStatus(msg) {
  const el = document.getElementById("status-line");
  if (el) el.textContent = msg;
}
const conceptCount = (f, n) => { const m = f?.moments ?? n, s = f?.scenes; return `${m.toLocaleString()} moment${m === 1 ? "" : "s"}${s ? ` from ${s.toLocaleString()} scene${s === 1 ? "" : "s"}` : ""}`; };
function flashStatus(msg) { setStatus(msg); }

// the floor works on every channel now — always shown; the hint says what it kept
function syncFloorVisibility() {
  const fw = document.getElementById("floor-wrap");
  if (fw) fw.hidden = false;
  const h = document.getElementById("floor-hint");
  if (h) h.textContent = floorMode() === "filter" ? (State.floorNote || "") : "";
}
// the re-derivable descriptor for a live playlist (null = this board can't go live)
function specForSource(src) {
  if (src === "performer") return { kind: "performer", id: boardPerformer?.id || null, name: boardPerformer?.name || null, query: boardPerformer?.query || null };
  if (src === "search" && boardSearch) return { kind: "search", q: boardSearch.q, min: boardSearch.min, per: boardSearch.per, neg: boardSearch.neg, taste: boardSearch.taste };
  if (src === "foryou") return { kind: "foryou" };
  if (src === "stat") return { kind: "stat", metric: boardStat?.metric || "fresh", id: boardStat?.id || null };
  return null;  // shuffle / tag / collection — not live-derivable
}
async function loadSource(src, opts = {}) {
  const tok = beginNav();
  const t0 = Date.now();
  const tick = setInterval(() => {      // a long load shows it's still working
    if (isStale(tok) || State.loadingTok !== tok) return clearInterval(tick);
    const s = Math.round((Date.now() - t0) / 1000);
    if (s >= 2 && !State.waiting) setStatus(`loading ${channelName()}… ${s}s`);
  }, 1000);
  State.loadingTok = tok; State.waiting = "";
  State.source = src;
  tierPruned.clear();                      // a fresh load reads the tiers anew
  State.sourceSpec = specForSource(src);   // pivots override this below
  State.entryFloor = fyMinScore;   // remember the floor at entry; pivots never re-run this, so Refresh can restore it
  State.shuffle = false; State.searchMode = false; State.pool = null; State.apexes = [];
  State.pivot = null; State.pivotSeed = null; State.pivotApplyFloor = null;
  State.history = []; State.base = []; State.floorNote = "";
  syncNav();
  document.getElementById("error").hidden = true;
  syncFloorVisibility();
  setStatus("loading…");
  try {
    if (!NO_LIBRARY(src)) await libraryReady(tok);
    if (isStale(tok)) return;
    State.waiting = "";
    if (src === "shuffle" && fyMinScore > 0) {
      // shuffle within the taste floor: a uniform random draw of moments above it
      State.searchMode = true;
      fyReset();
      await fyRefetch(true);
      if (!State.apexes.length)
        return isStale(tok) ? undefined : showError(`Nothing is ${floorLabel().toLowerCase()} yet — lower the taste floor.`);
      pickApex = fyPick;
    } else if (src === "shuffle") {
      const d = await api("/api/board/scenes" + (opts.refresh ? "?refresh=true" : ""));
      State.pool = d.scenes || [];
      if (!State.pool.length) return isStale(tok) ? undefined : showError("No scenes found in your library scope.");
      State.shuffle = true;
      pickApex = randomMoment;
    } else if (src.startsWith("collection:")) {
      const safe = src.slice(11);
      const pl = await api("/api/collection?name=" + encodeURIComponent(safe));
      let apexes = pl.apexes || [];
      if (pl.live) {   // re-derive from the saved source spec, not the frozen snapshot
        try {
          const d = await navApi(tok, "/api/collection/derive?name=" + encodeURIComponent(safe));
          const fresh = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
          if (fresh.length) apexes = fresh;
        } catch (e) { /* fall back to the stored snapshot */ }
      }
      State.apexes = apexes; State.searchMode = true;
      if (!State.apexes.length) return isStale(tok) ? undefined : showError("This playlist has no moments.");
      pickApex = makeQueuePicker(State.apexes);   // play every clip before repeating
    } else if (src === "search") {
      State.searchMode = true;
      if (boardSearch) {
        // re-fetch the FULL filtered set from the API — no localStorage size cap
        const qs = new URLSearchParams({
          q: boardSearch.q, per_scene: boardSearch.per ?? 3,
          neg_weight: boardSearch.neg ?? 0.5, enrich: 0, top_k: boardSearch.top || 1000,
        });
        if (boardSearch.min > 0) qs.set("min_score", boardSearch.min);
        if (boardSearch.taste) qs.set("taste", "true");
        let d;
        try { d = await navApi(tok, "/api/search/text?" + qs.toString()); }
        catch (e) { return isStale(tok) ? undefined : showError("Search failed.\n\n(" + e.message + ")"); }
        State.apexes = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
        if (!State.apexes.length) return isStale(tok) ? undefined : showError("No matches at this match strength.");
      } else {
        let pl = null; try { pl = JSON.parse(localStorage.getItem("mb_search") || "null"); } catch {}
        State.apexes = (pl && pl.apexes) || [];
        if (!State.apexes.length) return isStale(tok) ? undefined : showError("No search results to play. Run a search and hit 'Play on megaboard'.");
      }
      pickApex = makeQueuePicker(State.apexes);
    } else if (src === "performer") {
      State.searchMode = true;
      const qs = new URLSearchParams({ count: PIVOT_COUNT, per_scene: PIVOT_PER_SCENE, enrich: 300 });
      if (boardPerformer?.id) qs.set("id", boardPerformer.id);
      else if (boardPerformer?.name) qs.set("name", boardPerformer.name);
      if (boardPerformer?.query) qs.set("query", boardPerformer.query);
      // floor at 0% → a diverse span of her scenes; above 0 → her taste-matching moments
      if (fyMinScore > 0) qs.set("min_score", fyMinScore);
      else qs.set("spread", "true");
      let d;
      try { d = await navApi(tok, "/api/performer/best?" + qs.toString()); }
      catch (e) { return isStale(tok) ? undefined : showError("Couldn't load this performer.\n\n(" + e.message + ")"); }
      State.apexes = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
      if (!State.apexes.length) return isStale(tok) ? undefined : showError("No embedded moments for this performer.");
      pickApex = makeQueuePicker(State.apexes);
      setStatus("🎬 " + (d.performer || "performer") + " · best of");
    } else if (src.startsWith("concept:")) {
      // one of your concepts (visual, or a named sound / motion one): the moments that show it, from every scene that does
      State.searchMode = true;
      const key = src.slice(8);
      const qs = new URLSearchParams({ key, per_scene: 3 });   // (the taste floor isn't a concept's strength: it filters these afterwards)
      let d;
      try { d = await navApi(tok, "/api/board/concept?" + qs.toString()); }
      catch (e) { return isStale(tok) ? undefined : showError("Couldn't load this concept.\n\n(" + e.message + ")"); }
      if (!isStale(tok)) State.eased = d.found?.eased ? src : "";
      State.apexes = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
      if (!State.apexes.length) return isStale(tok) ? undefined : showError(`Nothing to show for “${d.concept || key}”. ${d.found?.moments ? "Its moments couldn't be opened from Stash." : d.found?.why || "Teach it some more and try again."}`);
      pickApex = makeQueuePicker(State.apexes);
      const icon = { sound: "🔊", motion: "〰" }[d.kind] || "✦";
      setStatus(`${icon} ${d.concept} · ${conceptCount(d.found, State.apexes.length)}`);
    } else if (src.startsWith("recipe:") || src.startsWith("mix:")) {
      // one of your recipes, or a mix of concepts that isn't saved: the moments that have all of it
      State.searchMode = true;
      const val = src.slice(src.indexOf(":") + 1), qs = new URLSearchParams(src.startsWith("recipe:") ? { id: val } : { with: val });
      let d;
      for (;;) {                                         // a concept is being scored: ask again until it's done
        try { d = await navApi(tok, "/api/board/recipe?" + qs.toString()); }
        catch (e) { return isStale(tok) ? undefined : showError("Couldn't load this recipe.\n\n(" + e.message + ")"); }
        if (isStale(tok)) return;
        if (!d.pending) break;
        setStatus(d.loading ? "Peaks is still loading your library's frames…" : `${d.name} · working it out…`);
        await new Promise((ok) => setTimeout(ok, 1500));
        if (isStale(tok)) return;
      }
      State.apexes = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
      if (!State.apexes.length) return showError(`Nothing matches “${d.name}” yet.`);
      pickApex = makeQueuePicker(State.apexes);
      setStatus(`${d.name} · ${conceptCount(d.found, State.apexes.length)}`);
    } else if (src === "studio") {
      // the best moments of every scene from one studio (like a tier channel)
      State.searchMode = true;
      let d;
      try { d = await navApi(tok, "/api/board/studio?name=" + encodeURIComponent(boardStudio?.name || "")); }
      catch (e) { return isStale(tok) ? undefined : showError("Couldn't load this studio.\n\n(" + e.message + ")"); }
      State.apexes = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
      if (!State.apexes.length) return isStale(tok) ? undefined : showError(`No embedded moments from ${d.label || "this studio"} yet.`);
      pickApex = makeQueuePicker(State.apexes);
      setStatus(`🎬 ${d.label} · ${d.scenes} scenes`);
    } else if (src === "stat") {
      State.searchMode = true;
      const qs = new URLSearchParams({ metric: boardStat?.metric || "fresh" });
      if (boardStat?.id) qs.set("id", boardStat.id);
      let d;
      try { d = await navApi(tok, "/api/stats/board?" + qs.toString()); }
      catch (e) { return isStale(tok) ? undefined : showError("Couldn't load this statistic.\n\n(" + e.message + ")"); }
      State.apexes = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
      if (!State.apexes.length) return isStale(tok) ? undefined : showError("No moments for this statistic yet.");
      pickApex = makeQueuePicker(State.apexes);
      setStatus("📈 " + (boardStat?.label || boardStat?.metric || "stat"));
    } else if (src.startsWith("tier:")) {
      // the best moments of every scene in the chosen tiers (5★ + O-count grades)
      State.searchMode = true;
      const tiers = src.slice(5);
      let d;
      try { d = await navApi(tok, "/api/board/tier?tiers=" + encodeURIComponent(tiers)); }
      catch (e) { return isStale(tok) ? undefined : showError("Couldn't load this tier.\n\n(" + e.message + ")"); }
      State.apexes = (d.items || []).filter((h) => h.scene_id && h.stream).map(apexFromHit);
      if (!State.apexes.length)
        return isStale(tok) ? undefined : showError(tiers === "unsaved"
          ? "Every embedded scene has a saved moment — nothing left here."
          : `No embedded moments in ${d.label || "this tier"} yet.\n\nGrade some scenes in the Catalogue first.`);
      pickApex = makeQueuePicker(State.apexes);   // every clip before repeating
      setStatus(`🏆 ${d.label} · ${d.scenes} scenes`);
    } else if (src === "foryou") {
      State.searchMode = true;
      fyReset();
      // seed instantly from the on-screen feed if it's there, then pull the big
      // varied pool from the API for an endless, non-repeating channel.
      let seed = null; try { seed = JSON.parse(localStorage.getItem("mb_foryou") || "null"); } catch {}
      if (seed && seed.apexes && seed.apexes.length) {
        State.apexes = seed.apexes.slice();
        for (const a of State.apexes) fyState.exclude.add(String(a.scene_id));
        fyState.queue = fyShuffle(State.apexes);
      }
      // always pull a fresh batch (reset) so each open is a new random draw rather
      // than replaying the stale on-screen seed's top moments first.
      fyState.exclude.clear();
      await fyRefetch(true);
      if (!State.apexes.length) return isStale(tok) ? undefined : showError("No For You taste yet. Thumb up moments or save apexes (⚑), then try again.");
      pickApex = fyPick;
    } else {
      const tag = src.startsWith("tag:") ? src.slice(4) : src;
      const pl = await api("/api/board/apexes?tag=" + encodeURIComponent(tag));
      State.apexes = pl.apexes || [];
      if (!State.apexes.length)
        return isStale(tok) ? undefined : showError(`No saved moments for tag "${tag}".\n\nSave some with ★ in Explore — or pick "Shuffle" above to play everything.`);
      pickApex = makePicker(State.apexes);
    }
  } catch (err) {
    if (isStale(tok)) return;
    return isStale(tok) ? undefined : showError("Couldn't load this source.\n\n(" + err.message + ")");
  }
  if (isStale(tok)) return;          // you switched channel/pivoted while it loaded
  if (floorMode() === "filter") {   // this channel filters client-side by taste
    State.base = State.apexes.slice();
    await filterToFloor();
    if (isStale(tok)) return;
  }
  syncFloorVisibility(); syncNav();
  State.loadingTok = null;
  buildBoard(parseInt(document.getElementById("grid").value, 10));
}

// Most channels are picked from the whole library, which Peaks keeps in memory. Not
// loaded yet (just started, say): ask for it, show how far it is, and go on by itself.
const NO_LIBRARY = (src) => (src === "shuffle" || src.startsWith("tag:") || src.startsWith("collection:")) && !(fyMinScore > 0);
async function libraryReady(tok) {
  for (let idle = 0; !isStale(tok);) {
    if (document.hidden) { await new Promise((ok) => document.addEventListener("visibilitychange", ok, { once: true })); continue; }
    let w;
    try { w = await navApi(tok, "/api/warm?start=true"); } catch { return; }
    if (w.loaded) return;
    if (w.building) idle = 0; else if (++idle > 4) return;     // nothing is loading it (switched off, or no memory): the channel asks for itself
    State.waiting = "Loading your library" + (w.total ? ` · ${(w.done || 0).toLocaleString()} of ${w.total.toLocaleString()} scenes` : "") + "…";
    setStatus(State.waiting);
    await new Promise((ok) => setTimeout(ok, 1500));
  }
}

async function initSources(initial) {
  const sel = document.getElementById("source");
  const opts = [`<option value="shuffle">Shuffle — whole library</option>`];
  try {
    const s = await api("/api/board/sources");
    opts.push(`<option value="tag:${esc(s.tag)}">Saved moments</option>`);
    for (const c of s.collections || [])
      opts.push(`<option value="collection:${esc(c.safe)}">Playlist: ${esc(c.name)} (${c.count})</option>`);
    for (const t of s.tiers || [])
      opts.push(`<option value="tier:${esc(t.key)}">${t.key === "unreviewed" || t.key === "unsaved" ? "" : "Tier: "}${esc(t.label)}</option>`);
    const icon = { sound: "🔊 ", motion: "〰 " };
    for (const c of s.concepts || []) {
      boardConceptNames[c.key] = c.label;
      opts.push(`<option value="concept:${esc(c.key)}">Concept: ${icon[c.kind] || ""}${esc(c.label)}</option>`);
    }
    for (const r of s.recipes || []) opts.push(`<option value="recipe:${esc(r.key)}">Recipe: ${esc(r.label)}</option>`);
    if (initial && initial.startsWith("mix:")) opts.push(`<option value="${esc(initial)}">Mix: ${initial.slice(4).split(",").map((k) => esc(boardConceptNames[k] || k)).join(" + ")}</option>`);
    if (initial && initial.startsWith("tier:") && !(s.tiers || []).some((t) => "tier:" + t.key === initial)) {
      const label = initial.slice(5).split(",").map((k) => MB_TIER_NAMES[k] || k).join(" + ");
      opts.push(`<option value="${esc(initial)}">Tiers: ${esc(label)}</option>`);
    }
  } catch {}
  if (initial === "search") opts.push(`<option value="search">Search results</option>`);
  if (initial === "performer") opts.push(`<option value="performer">Performer: ${esc(boardPerformer?.name || "best of")}</option>`);
  if (initial === "studio") opts.push(`<option value="studio">Studio: ${esc(boardStudio?.name || "")}</option>`);
  if (initial === "stat") opts.push(`<option value="stat">Stat: ${esc(boardStat?.label || "statistic")}</option>`);
  // For You is always available — you can pivot to your taste from any source.
  opts.push(`<option value="foryou">For You — your taste</option>`);
  sel.innerHTML = opts.join("");
  sel.addEventListener("change", () => loadSource(sel.value));
  return sel;
}

// --- boot -----------------------------------------------------------------

async function main() {
  wireControls();
  const params = new URLSearchParams(location.search);
  const ms = params.get("src") === "search" ? NaN : parseFloat(params.get("min_score"));   // (a search's is its match strength, not a taste floor)
  const shared = readPersistedFloor();
  // priority: explicit URL floor (from "Play on megaboard") > last shared value > off
  if (ms > 0) fyMinScore = ms;
  else if (shared != null) fyMinScore = shared;
  syncFloorUI();
  // live-sync with the app's taste slider in other tabs
  window.addEventListener("storage", (e) => {
    if (e.key !== FLOOR_KEY || e.newValue == null) return;
    const v = parseFloat(e.newValue);
    if (!isFinite(v) || v === fyMinScore) return;
    fyMinScore = v; syncFloorUI(); applyFloor();
  });
  let initial = null;
  if (params.get("src") === "search") {
    initial = "search";
    if (params.get("q")) boardSearch = {   // re-run the Explore search on the board
      q: params.get("q"),
      min: parseFloat(params.get("min_score")) || 0,
      per: parseInt(params.get("per_scene"), 10),
      neg: parseFloat(params.get("neg")),
      taste: params.get("taste") === "true",
      top: parseInt(params.get("top_k"), 10),
    };
  }
  else if (params.get("src") === "performer") {
    initial = "performer";
    boardPerformer = { id: params.get("id"), name: params.get("name"), query: params.get("pq") };
  }
  else if (params.get("src") === "studio" && params.get("name")) {
    initial = "studio";
    boardStudio = { name: params.get("name") };
  }
  else if (params.get("src") === "stat") {
    initial = "stat";
    const metric = params.get("metric") || "fresh";
    const LABELS = { fresh: "fresh peaks", actress: "top actress", most_peaks_actress: "most peaks",
      most_ontaste_actress: "most on-taste actress", most_ontaste_scene: "most on-taste scene" };
    boardStat = { metric, id: params.get("id"), label: LABELS[metric] || metric };
  }
  else if (params.get("src") === "foryou") initial = "foryou";
  else if (params.get("src") === "concept" && params.get("key")) initial = "concept:" + params.get("key");
  else if (params.get("src") === "recipe" && params.get("key")) initial = "recipe:" + params.get("key");
  else if (params.get("src") === "mix" && params.get("with")) initial = "mix:" + params.get("with");
  else if ((params.get("src") || "").startsWith("tier:")) initial = params.get("src");
  else if (params.get("collection")) initial = "collection:" + params.get("collection");
  const sel = await initSources(initial);
  if (initial) sel.value = initial;
  else {
    const tagOpt = [...sel.options].find((o) => o.value.startsWith("tag:"));
    sel.value = tagOpt ? tagOpt.value : "shuffle"; // default to apexes, else shuffle
  }
  loadSource(sel.value);
}

function showError(msg) {
  State.loadingTok = null;
  const el = document.getElementById("error");
  el.textContent = msg;
  el.hidden = false;
}

main();
