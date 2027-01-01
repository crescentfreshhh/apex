/* Peaks control panel + explorer. Vanilla JS, no build step. */

// plain words for numbers (static/words.js); fig(): an exact figure, shown small or hidden
const W = window.Words, fig = W.num;
// your library's taste cutoffs (the trained model's scores) — words for tiles and floors
let SCALE = null;
W.tasteScale().then((x) => { SCALE = x; });
const $ = (s) => document.querySelector(s);
// --- the phone app (installed from Chrome): its service worker, and the megaboard
// opening in the same window — a new tab would pop out of the app into Chrome
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
const INSTALLED = matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;
document.documentElement.classList.toggle("installed", INSTALLED);
// a phone: a touch screen that size, upright or on its side. Tablets and narrow windows aren't
const PHONE = matchMedia("(pointer: coarse) and (max-width: 640px), (pointer: coarse) and (max-height: 500px)"), isPhone = () => PHONE.matches;
document.body.classList.toggle("phone", isPhone());
PHONE.addEventListener("change", () => { document.body.classList.toggle("phone", isPhone()); $("#fd-top").of = null; fdTop(); fdBar(); renderConcepts(); });
window.visualViewport?.addEventListener("resize", () => {              // what the on-screen keyboard covers
  if (isPhone()) document.documentElement.style.setProperty("--kb", `${Math.max(0, Math.round(innerHeight - visualViewport.height * visualViewport.scale - visualViewport.offsetTop))}px`);
});
if (INSTALLED) {
  const own = (u) => { try { return new URL(u, location.href).pathname.startsWith("/megaboard"); } catch { return false; } };
  const open = window.open.bind(window);
  window.open = (u, ...rest) => (own(u) ? (location.href = new URL(u, location.href).href, null) : open(u, ...rest));
  document.addEventListener("click", (e) => {
    const a = e.target.closest("a[target=_blank]");
    if (a && own(a.getAttribute("href"))) { e.preventDefault(); location.href = a.href; }
  }, true);
}
// writes that change what the library-management counts show
// writes that change nothing a page shows (exposure pings, watching, 👍/👎, the pause
// button, picture answers, job controls): they don't throw away every cached page
const TELEMETRY_WRITES = /^\/api\/(board\/exposure|taste\/engage|hold|watch|jobs\/|picture\/(answer|rate)|vault\/(no|later|more|place|balance|keep|good)$|floor|seedjobs?|prefs\/|labels$|memory\/|moments\/(check|feedback)|pick\/)/;
const LIBRARY_WRITES = /^\/api\/(vault\/(answer|check|out\/delete)$|catalogue\/(grade|restore|grade-bulk|restore-bulk|delete|tag-sync|train|keep)|verdicts\/|duplicates\/(resolve|ignore)|backups\/|ingest|scene\/)/;
// --- the page cache: never wait on a page you've seen ---------------------------
// GETs remember their last answer (in memory, and in IndexedDB so a reopened app
// draws at once). `swr(path, render)` draws from that copy immediately and again
// when the fresh answer differs; identical GETs in flight share one request; a
// write that changes the library forgets every copy, so a grade is never shown
// stale after you made it. Live/progress endpoints and anything a delete depends
// on (Duplicates) are never served from a copy.
const SWR = new Map();                  // path -> { data, text, at }
const INFLIGHT = new Map();             // path -> Promise
const SWR_SKIP = /^\/api\/(vault|jobs|activity|perf|memory|duplicates|dupes|login|logout|floor|range|warm|hold|watch|seedbox|seedjobs|ingest|today)|\/progress|\/status|[?&](refresh|fresh)=/;
const SWR_MAX = 100;                     // pages remembered in memory (the oldest go first)
const swrDB = (() => {
  let db = null;
  const open = () => db || (db = new Promise((res) => {
    try {
      const r = indexedDB.open("peaks-pages", 1);
      r.onupgradeneeded = () => r.result.createObjectStore("p");
      r.onsuccess = () => res(r.result); r.onerror = () => res(null);
    } catch { res(null); }
  }));
  const tx = async (mode, fn) => {
    try {
      const d = await open(); if (!d) return null;
      return await new Promise((res) => {
        const t = d.transaction("p", mode), q = fn(t.objectStore("p"));
        t.oncomplete = () => res(q && q.result); t.onerror = () => res(null); t.onabort = () => res(null);
      });
    } catch { return null; }
  };
  return {
    get: (k) => tx("readonly", (st) => st.get(k)),
    put: (k, v) => tx("readwrite", (st) => st.put(v, k)),
    clear: () => tx("readwrite", (st) => st.clear()),
  };
})();
function swrForget() { SWR.clear(); swrDB.clear(); }
let swrBusy = 0;
function swrDot(d) {
  swrBusy = Math.max(0, swrBusy + d);
  let el = document.getElementById("swr-dot");
  if (!el && document.body) { el = document.createElement("div"); el.id = "swr-dot"; el.title = "updating…"; document.body.appendChild(el); }
  if (el) el.classList.toggle("on", swrBusy > 0);
}
async function rawApi(path, opts) {
  const r = await fetch(path, opts);
  if (r.status === 401) { location.reload(); throw new Error("session expired"); }
  if (!r.ok) {
    let msg = r.status;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}
// the player's background asks (a scene's moments, its pivots, the next batch): give up
// after a while so a request the server is slow on never keeps one of the browser's few
// connections to Peaks — with all of them held, every other page waits
function apiSoon(path, ms = 15000) {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(Object.assign(new Error("Peaks is busy and didn't answer in time. Try again in a moment."), { slow: true })), ms);
  return api(path, { signal: ctl.signal }).finally(() => clearTimeout(t));
}
// the same, for something you're waiting to see: busy or out of reach for a moment, it asks again (a little
// later each time) for as long as `still()`; `wait(e)` is told each time. Anything else is an answer
async function apiKeep(path, still, wait = () => {}) {
  for (let k = 0; ; k++) {
    try { return await apiSoon(path); } catch (e) {
      if (!(e.slow || e instanceof TypeError) || k >= 40 || !still()) throw e;
      wait(e); await new Promise((ok) => setTimeout(ok, Math.min(15000, 2000 * (k + 1))));
      while (document.hidden && still()) await new Promise((ok) => setTimeout(ok, 1000));
      if (!still()) throw e;
    }
  }
}
const BUSY = "Peaks is busy right now. Still trying…";
const api = async (path, opts) => {
  const method = ((opts && opts.method) || "GET").toUpperCase();
  if (method === "GET" && !(opts && opts.body)) {
    if (INFLIGHT.has(path)) return INFLIGHT.get(path);
    const p = rawApi(path, opts).then((d) => {
      if (!SWR_SKIP.test(path) && d && typeof d === "object" && !(d instanceof Response)) {
        try {
          const text = JSON.stringify(d);
          SWR.delete(path); SWR.set(path, { data: d, text, at: Date.now() });
          while (SWR.size > SWR_MAX) SWR.delete(SWR.keys().next().value);
          if (text.length < 200000) swrDB.put(path, text);           // a 500-row queue isn't worth a disk write
        } catch {}
      }
      return d;
    }).finally(() => INFLIGHT.delete(path));
    INFLIGHT.set(path, p);
    return p;
  }
  const out = await rawApi(path, opts);
  if (!TELEMETRY_WRITES.test(path)) swrForget();   // a library change: no copy outlives it (telemetry isn't one)
  if (LIBRARY_WRITES.test(path) && typeof refreshSidebar === "function") refreshSidebar(/grade|keep/.test(path) ? 10000 : 250);
  return out;
};
// The live stream (/api/events): while it's open, the server pushes job progress,
// the pause, the warm-up banner and "the library changed" — the timers below
// that used to ask for those stand down (live.ok) and only take over if it fails.
const live = { es: null, ok: false, wait: 1000, retry: 0, waiters: new Set() };
// the last answer for a GET, from memory or IndexedDB (null if none)
async function swrPeek(path) {
  const hit = SWR.get(path); if (hit) return hit;
  if (SWR_SKIP.test(path)) return null;
  const text = await swrDB.get(path);
  if (!text) return null;
  try { const v = { data: JSON.parse(text), text, at: 0 }; SWR.set(path, v); return v; } catch { return null; }
}
// draw from the last answer now, and again when the fresh one differs.
// render(data, cached) — `cached` is true for the instant draw.
const SWR_FRESH_MS = 5000;               // answered this recently (a prefetch): no second request
async function swr(path, render) {
  const hit = await swrPeek(path);
  if (hit) { try { render(hit.data, true); } catch (e) { console.warn(e); } }
  if (hit && Date.now() - hit.at < SWR_FRESH_MS && !INFLIGHT.has(path)) return hit.data;
  swrDot(+1);
  try {
    const d = await api(path);
    const now = SWR.get(path);
    if (!hit || !now || now.text !== hit.text) render(d, false);
    if (isUpdating(d)) swrFollow([path], ([x]) => render(x, false));
    return d;
  } catch (e) {
    if (!hit) throw e;               // shown from the copy: keep it, say nothing
    return hit.data;
  } finally { swrDot(-1); }
}
// the same for a page built from several answers; `optional` ones may fail (null)
// a page's figures served while fresh ones are computed ("_updating"): ask again shortly, redraw once they land
const isUpdating = (d) => !!(d && typeof d === "object" && d._updating);
function swrFollow(paths, render, optional = [], tries = 6) {
  if (tries <= 0) return;
  setTimeout(async () => {
    try {
      const ds = await Promise.all(paths.map((p) => (optional.includes(p) ? api(p).catch(() => null) : api(p))));
      if (!ds.some(isUpdating)) render(ds, false);
      else swrFollow(paths, render, optional, tries - 1);
    } catch { /* the page keeps what it shows */ }
  }, 4000);
}
async function swrAll(paths, render, optional = []) {
  const hits = await Promise.all(paths.map(swrPeek));
  const have = hits.every((h, i) => h || optional.includes(paths[i]));
  if (have) { try { render(hits.map((h) => (h ? h.data : null)), true); } catch (e) { console.warn(e); } }
  if (have && hits.every((h) => !h || Date.now() - h.at < SWR_FRESH_MS)) return hits.map((h) => (h ? h.data : null));
  swrDot(+1);
  try {
    const ds = await Promise.all(paths.map((p) => (optional.includes(p) ? api(p).catch(() => null) : api(p))));
    const changed = !have || paths.some((p, i) => (SWR.get(p) || {}).text !== (hits[i] || {}).text);
    if (changed) render(ds, false);
    if (ds.some(isUpdating)) swrFollow(paths, render, optional);
    return ds;
  } catch (e) {
    if (!have) throw e;
    return hits.map((h) => (h ? h.data : null));
  } finally { swrDot(-1); }
}
// warm a page's answers before you open it (hover, idle)
function prefetch(paths) { for (const p of paths) if (!INFLIGHT.has(p)) api(p).catch(() => {}); }
const toast = (msg, bad) => {
  const t = $("#toast");
  t.textContent = msg; t.className = bad ? "bad" : ""; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), 3500);
};

// --- taste profiles ---------------------------------------------------------
// The active taste profile scopes the whole For You surface (feed, radio, labels,
// visual taste) and the tag saved moments are filed under. Default = the server's
// configured marker tag; other profiles carry their own 👍/👎, saved moments, and
// trained model. Persisted per-browser.
const PROFILE = {
  name: (() => { try { return localStorage.getItem("peaks_profile") || ""; } catch { return ""; } })(),
  default: "",   // filled in by loadProfiles()
  isDefault() { return !this.name || this.name === this.default; },
  set(name) {
    this.name = name || "";
    try { localStorage.setItem("peaks_profile", this.name); } catch { /* ignore */ }
  },
};
// query fragment for taste calls — omitted for the default so existing behaviour
// (and cache keys) are untouched.
function pparam(extra = {}) {
  return PROFILE.isDefault() ? { ...extra } : { profile: PROFILE.name, ...extra };
}
// the Stash marker tag a saved moment is filed under (undefined = server default)
function ptag() { return PROFILE.isDefault() ? undefined : PROFILE.name; }

// --- navigation: sidebar pages, remembered in the URL hash ----------------------
const VIEWS = ["foryou", "board", "explore", "performers", "studios", "upgrades", "range", "catalogue", "review", "vault", "dupes",
  "statistics", "lab", "taste", "activity", "seedbox", "dashboard", "perfreview", "highlights", "concepts", "discover"];
// a video plays only where you can see it: not on a page you've left, not in a hidden
// pane or the closed scene viewer. Leaving a page pauses its videos, and any play that
// lands later (metadata loaded, picks arrived, autoplay) on a hidden one is stopped at once.
function mediaVisible(v) {
  if (!v || !v.isConnected || v.closest("[hidden]")) return false;
  const view = v.closest(".view");
  return !view || view.classList.contains("active");
}
function pauseHiddenMedia() {
  document.querySelectorAll("video, audio").forEach((m) => { if (!m.paused && !mediaVisible(m)) m.pause(); });
}
document.addEventListener("play", (e) => {
  const m = e.target;
  if ((m instanceof HTMLMediaElement) && !mediaVisible(m)) m.pause();
}, true);
// show a page without side effects (used when another action lands on it)
// the six areas on the rail; each area's pages are the tabs in the top bar
const AREAS = {
  watch: ["foryou", "highlights", "board"],
  concepts: ["concepts", "discover", "explore"],        // (explore: Find, by the name its bookmarks have)
  library: ["catalogue", "performers", "studios"],
  curate: ["review", "vault", "perfreview", "dupes", "upgrades"],
  understand: ["statistics", "taste", "lab"],
  system: ["activity", "range", "seedbox", "dashboard"],
};
const areaOf = (view) => Object.keys(AREAS).find((a) => AREAS[a].includes(view)) || "watch";
const areaLast = {};
try { Object.assign(areaLast, JSON.parse(localStorage.getItem("peaks.areaLast") || "{}")); } catch { /* fresh */ }
function showArea(area) {
  document.querySelectorAll(".area[data-area]").forEach((x) => x.classList.toggle("active", x.dataset.area === area));
  document.querySelectorAll("#subtabs .nav[data-area], #subtabs .subact[data-area]").forEach((x) => { x.hidden = x.dataset.area !== area; });
}
// an area's badge: what's waiting in its pages (reviews, duplicates, upgrades, jobs…)
function areaBadges() {
  for (const a of Object.keys(AREAS)) {
    let n = 0;
    document.querySelectorAll(`#subtabs .nav[data-area="${a}"] .ct.alert`).forEach((c) => {
      if (!c.hidden) n += parseInt((c.textContent || "0").replace(/\D/g, ""), 10) || 0;
    });
    const b = document.querySelector(`.area[data-area="${a}"] .ab`);
    if (b) { b.hidden = !n; b.textContent = n > 999 ? `${Math.floor(n / 1000)}k` : String(n || ""); }
  }
}
new MutationObserver(() => areaBadges()).observe(document.getElementById("subtabs") || document.body,
  { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ["hidden"] });
document.querySelectorAll(".area[data-area]").forEach((b) => b.addEventListener("click", () => {
  const a = b.dataset.area, v = areaLast[a] && AREAS[a].includes(areaLast[a]) ? areaLast[a] : AREAS[a][0];
  if (v === "review") rv.fromNav = true;
  go(v);
}));
let curView = "foryou";                                  // the page you're on ("discover" and "concepts" share a section, so ask this)
function showView(name) {
  if (!VIEWS.includes(name)) name = "foryou";
  curView = name;
  if (name !== "review" && $("#rvp-more")?.open) $("#rvp-more").close();
  const area = areaOf(name);
  showArea(area);
  if (areaLast[area] !== name) {
    areaLast[area] = name;
    try { localStorage.setItem("peaks.areaLast", JSON.stringify(areaLast)); } catch { /* private window */ }
  }
  if (name !== "taste" && typeof stopPicVideos === "function") stopPicVideos();   // the comparison's two streams
  document.querySelectorAll(".nav[data-view]").forEach((x) => x.classList.toggle("active", x.dataset.view === name));
  document.querySelectorAll(".tab-b[data-tab-view]").forEach((x) => x.classList.toggle("on", x.dataset.tabView === name));
  $("#tab-more")?.classList.toggle("on", !["foryou", "review", "vault", "catalogue"].includes(name));
  const sec = { highlights: "review", discover: "concepts" }[name] || name;          // Highlights plays in the Review player
  $("#concepts")?.classList.toggle("disc", name === "discover");
  if (name !== "vault" && typeof vtLeave === "function") vtLeave();
  if (name !== "highlights" && typeof hlCancelPictures === "function") { hlCancelPictures(); hlLeave(); }
  document.querySelectorAll(".view").forEach((x) => x.classList.toggle("active", x.id === sec));
  $("#review")?.classList.toggle("hl", name === "highlights");
  ambShow(name);
  if (name !== "lab" && typeof sxStop === "function") sxStop();
  pauseHiddenMedia();
  const smart = $("#side-smart"); if (smart) smart.hidden = !["catalogue", "review"].includes(name);
  rvPlace();
  document.body.classList.remove("nav-open");
  $("#content")?.scrollTo(0, 0);
  if (location.hash.split("?")[0] !== "#/" + name) history.replaceState(null, "", "#/" + name);
}
// content that replaces a "Loading…" line fades in (a cached instant draw never shows
// one, so revisits don't flicker); purely visual — nothing waits on it
(() => {
  const root = document.getElementById("content") || document.body;
  if (!root || typeof MutationObserver === "undefined") return;
  const LOADING = /^(Loading|Checking|Asking|Reading|Looking)\b/;
  new MutationObserver((muts) => {
    for (const m of muts) {
      if (!m.addedNodes.length) continue;
      let was = false;
      for (const n of m.removedNodes) {
        if (n.nodeType === 1 && n.classList.contains("dim") && LOADING.test(n.textContent || "")) { was = true; break; }
      }
      if (!was || !(m.target instanceof Element) || m.target.querySelector(":scope > .dim:only-child")) continue;
      const el = m.target;
      el.classList.remove("fresh"); void el.offsetWidth; el.classList.add("fresh");
      el.addEventListener("animationend", () => el.classList.remove("fresh"), { once: true });
    }
  }).observe(root, { childList: true, subtree: true });
})();
// open a page and load what it shows
function go(name) {
  if (name === "find") name = "explore";
  if (name === "floor") {                              // its old name, still bookmarked
    name = "range";
    history.replaceState(null, "", location.hash.replace("#/floor", "#/range"));
  }
  showView(name);
  if (name === "activity") { loadNotes(); pollActlog(); refreshDashboard(); loadRenamerMoves(); loadCleanup(); loadCopies(); loadWatch(); }
  if (name === "foryou") openForYou();
  if (name === "performers") openPerformers();
  if (name === "studios") openStudios();
  if (name === "upgrades") openUpgrades();
  if (typeof openRange === "function") { if (name === "range") openRange(); else stopRange(); }
  if (name === "catalogue") {
    const qs = location.hash.split("?")[1];
    if (qs) applyCatParams(qsToParams(qs));       // a bookmarked / shared list
    else if (!cat.loaded) openCatalogue();
    else catSyncUrl();
  }
  if (name === "review") openReview();
  if (name === "highlights") openHighlights();
  if (name === "dupes") openDupes();
  if (name === "statistics") openStatistics();
  if (name === "taste") openTaste();
  if (name === "lab") openLabPage();
  if (name === "concepts") { cxSetSide(cxVr, false); loadConcepts(true); }
  if (name === "discover") { if (cxOn()) cxDone(true); cxSetSide(cxVr, false); if (cg.d) cgRender(); cgLoad(); }
  if (name === "explore") fdSize();
  if (name === "dashboard") { loadTierNames(); loadTierTags(); }
  if (name === "seedbox") openSeedbox();
  if (name === "perfreview") openPerfReview();
  if (name === "vault") vtOpen();
}
document.querySelectorAll(".nav[data-view]").forEach((b) => b.addEventListener("click", () => {
  if (b.dataset.view === "review") rv.fromNav = true;      // the menu's Review queue: the queue, not the last list
  if (b.dataset.view === "concepts" && curView === "concepts" && cxOn()) return void cxDone(true);      // teaching: back to the list
  go(b.dataset.view);
}));
// pointing at a page starts loading it; once the app is idle, the usual pages are warmed
const VIEW_PREFETCH = {
  statistics: () => STATS_PATHS, lab: () => ["/api/lab"], upgrades: () => ["/api/upgrades"],
  performers: () => ["/api/performers/directory"], activity: () => ["/api/stats", "/api/capabilities"],
  studios: () => ["/api/studios?" + new URLSearchParams({ q: ($("#st-search")?.value || "").trim(), sort: $("#st-sort")?.value || "" })],
};
function prefetchView(name) {
  const f = VIEW_PREFETCH[name]; if (!f) return;
  const fresh = (p) => { const h = SWR.get(p); return h && Date.now() - h.at < 30000; };
  prefetch(f().filter((p) => !fresh(p)));
}
document.querySelectorAll(".nav[data-view], .tab-b[data-tab-view]").forEach((b) => {
  const v = () => b.dataset.view || b.dataset.tabView;
  b.addEventListener("pointerenter", () => prefetchView(v()));
  b.addEventListener("touchstart", () => prefetchView(v()), { passive: true });
});
(window.requestIdleCallback || ((f) => setTimeout(f, 2500)))(() => {
  setTimeout(() => ["lab", "performers"].forEach(prefetchView), 4000);
});
// phones: the bottom tab bar (More opens the full menu)
document.querySelectorAll(".tab-b[data-tab-view]").forEach((b) => b.addEventListener("click", () => {
  if (b.dataset.tabView === "review") rv.fromNav = true;
  go(b.dataset.tabView);
}));
$("#tab-more")?.addEventListener("click", (e) => { e.stopPropagation(); document.body.classList.toggle("nav-open"); });
// any [data-go] button jumps to a page (optionally a Settings section)
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-go]"); if (!b) return;
  go(b.dataset.go);
  if (b.dataset.sec) showSettingsSection(b.dataset.sec);
});
$("#nav-toggle")?.addEventListener("click", (e) => { e.stopPropagation(); document.body.classList.toggle("nav-open"); });
$(".main")?.addEventListener("click", () => document.body.classList.remove("nav-open"));
// tabs inside a page: .seg.tabs [data-tab] ↔ siblings with [data-pane]
function wireTabs(tabsSel, onShow) {
  const tabs = $(tabsSel); if (!tabs) return;
  tabs.addEventListener("click", (e) => {
    const t = e.target.closest("[data-tab]"); if (!t) return;
    tabs.querySelectorAll("[data-tab]").forEach((x) => x.classList.toggle("on", x === t));
    tabs.parentElement.querySelectorAll(":scope > [data-pane]").forEach((p) => { p.hidden = p.dataset.pane !== t.dataset.tab; });
    if (onShow) onShow(t.dataset.tab);
  });
}
// --- Settings → Backup & restore -------------------------------------------------------
async function loadBackup() {
  let b; try { b = await api("/api/backup"); } catch (e) { $("#bk-where").textContent = e.message; return; }
  const free = b.free != null ? ` · ${fmtBytes(b.free)} free` : "";
  $("#bk-where").innerHTML = `<code>${esc(b.root)}</code>${free}<br>` + (b.writable
    ? `<span class="ok">✓ writable</span>` + (b.links_ok === true ? ` · <span class="ok">✓ hard links working</span> (unchanged files take no extra space)`
      : b.links_ok === false ? ` · <span class="warn">⚠ hard links not supported here — every snapshot is a full copy</span>` : "")
    : `<span class="warn">⚠ ${esc(b.reason || "not writable")}</span> — backups are off until this is fixed`);
  $("#bk-on").checked = !!b.backup_on; $("#bk-day").value = String(b.backup_day);
  $("#bk-time").value = `${String(b.backup_hour).padStart(2, "0")}:${String(b.backup_minute).padStart(2, "0")}`;
  $("#bk-keep").value = b.backup_keep; $("#bk-now").disabled = !b.writable;
  const s = b.snapshots || [];
  $("#bk-list").innerHTML = s.length ? s.map((x) => `<div class="bk-row" data-name="${esc(x.name)}">
      <div><b>${esc(new Date((x.created || 0) * 1000).toLocaleString())}</b>${x.label ? ` <span class="faint">· ${esc(x.label)}</span>` : ""}
        <div class="faint small">${x.files.toLocaleString()} files · ${fmtBytes(x.bytes)} in all · ${fmtBytes(x.new_bytes)} new${x.links_ok ? "" : " · full copy"}</div></div>
      <span class="grow"></span>
      <a class="btn sm ghost" href="/api/backup/${encodeURIComponent(x.name)}/download" title="Everything except the embeddings, as one small file">⬇ Small</a>
      <button class="btn sm" data-bk-restore="${esc(x.name)}">Restore…</button></div>`).join("")
    : '<span class="faint">No snapshots yet.</span>';
}
$("#bk-save")?.addEventListener("click", async () => {
  const [h, m] = ($("#bk-time").value || "04:10").split(":").map((x) => +x);
  const qs = new URLSearchParams({ backup_on: $("#bk-on").checked, backup_day: $("#bk-day").value, backup_hour: h, backup_minute: m, backup_keep: $("#bk-keep").value });
  try { await api("/api/backup?" + qs, { method: "POST" }); toast("Backup schedule saved"); loadBackup(); } catch (e) { toast(e.message, true); }
});
$("#bk-now")?.addEventListener("click", async () => {
  $("#bk-now").disabled = true;
  try {
    const job = await api("/api/backup?run=true", { method: "POST" });
    const j = await waitJob(job.id, (x) => { const p = x.progress || {}; $("#bk-status").textContent = `backing up ${p.done ?? 0}/${p.total ?? "?"}…`; });
    if (j.status === "error") throw new Error(j.error);
    const r = j.result || {};
    $("#bk-status").textContent = `✓ ${r.name}: ${fmtBytes(r.new_bytes || 0)} new, ${(r.linked || 0).toLocaleString()} files unchanged`;
  } catch (e) { toast(e.message, true); $("#bk-status").textContent = ""; }
  loadBackup();
});
$("#bk-list")?.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-bk-restore]"); if (!b) return;
  const name = b.dataset.bkRestore;
  let p; try { p = await api(`/api/backup/${encodeURIComponent(name)}/preview`); } catch (err) { return toast(err.message, true); }
  const lines = Object.entries(p.parts).map(([k, v]) => `  ${k}: ${v.snapshot.toLocaleString()} files (you have ${v.now.toLocaleString()} now)`).join("\n");
  if (!confirm(`Restore the snapshot from ${new Date(p.created * 1000).toLocaleString()}?\n\n${lines}\n\nPeaks first takes a safety snapshot of how things are now, then puts this one back (taste, models, settings, playlists, logs, embeddings) and reloads — no restart.`)) return;
  const gf = p.grade_file;
  const grades = gf ? confirm(`Also re-apply grades to Stash from ${gf.name} (${gf.count} scenes, saved ${gf.created.replace("T", " ")} — the grade backup from that snapshot's time)?\n\nOnly needed for a new or rebuilt Stash. Cancel = leave Stash as it is.`) : false;
  try {
    const job = await api(`/api/backup/${encodeURIComponent(name)}/restore?confirm=true&grades=${grades}`, { method: "POST" });
    const j = await waitJob(job.id, () => { $("#bk-status").textContent = "restoring…"; });
    if (j.status === "error") throw new Error(j.error);
    toast(`Restored ${(j.result.restored || 0).toLocaleString()} files — safety snapshot ${j.result.safety}`);
    $("#bk-status").textContent = "";
  } catch (err) { toast(err.message, true); }
  loadBackup();
});
$("#bk-upload")?.addEventListener("change", async (e) => {
  const f = e.target.files[0]; if (!f) return;
  try {
    const r = await api("/api/backup/upload", { method: "POST", headers: { "content-type": "application/gzip" }, body: await f.arrayBuffer() });
    toast(`Uploaded as ${r.name} — press Restore on it`); loadBackup();
  } catch (err) { toast(err.message, true); }
  e.target.value = "";
});
// Peaks's picks as Stash markers (opt-in): HereSphere and Stash's player show them on the timeline
async function loadPickMarkers() {
  const box = $("#chk-pick-markers"); if (!box) return;
  try {
    const s = await api("/api/pick-markers");
    box.checked = s.on;
    $("#pick-markers-status").textContent = s.on ? `on — ${s.written.toLocaleString()} scene(s) marked so far` : "off";
  } catch (e) { $("#pick-markers-status").textContent = e.message; }
}
// Peaks in HereSphere (stash-vr): saved filters as sections, opt-in verdict tags
async function loadHeadset() {
  const on = $("#chk-hs-on"); if (!on) return;
  try {
    const s = await api("/api/headset");
    on.checked = s.on; $("#chk-hs-verdicts").checked = s.verdicts; $("#chk-hs-verdicts").disabled = !s.on;
    $("#hs-sections").textContent = s.on ? "Sections: " + s.sections.map((n) => `“${n}”`).join(", ") : "off";
    $("#hs-save-tag").textContent = s.save_tag;
  } catch (e) { $("#hs-sections").textContent = e.message; }
}
for (const [id, key] of [["#chk-hs-on", "on"], ["#chk-hs-verdicts", "verdicts"]]) {
  $(id)?.addEventListener("change", async (e) => {
    try {
      const s = await api("/api/headset", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ [key]: e.target.checked }) });
      toast(key === "on" ? (s.on ? "Peaks sections are being set up — reopen the library in the headset"
                                 : "Peaks sections and their tags are coming off")
                         : (s.verdicts ? "Verdict tags are being added" : "Verdict tags are coming off"));
      loadHeadset();
    } catch (err) { toast(err.message, true); e.target.checked = !e.target.checked; }
  });
}
$("#chk-pick-markers")?.addEventListener("change", async (e) => {
  try {
    const s = await api("/api/pick-markers", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ on: e.target.checked }) });
    toast(s.on ? "Peaks picks will be written to Stash in the background" : "Peaks pick markers will be removed from Stash");
  } catch (err) { toast(err.message, true); e.target.checked = !e.target.checked; }
  loadPickMarkers();
});
$("#btn-pick-markers-remove")?.addEventListener("click", async () => {
  if (!confirm("Delete every “Peaks pick” marker in Stash? Your saved moments are not touched.")) return;
  try { await api("/api/pick-markers/remove", { method: "POST" }); toast("Removing Peaks pick markers…"); }
  catch (err) { toast(err.message, true); }
  loadPickMarkers();
});
function showSettingsSection(sec) {
  if (sec === "playback") { loadPickMarkers(); loadHeadset(); }
  if (sec === "backup") loadBackup();
  if (sec === "picture") loadPicSettings();
  if (sec === "upgrades") loadUpgSettings();
  if (sec === "seedjobs") loadSjSettings();
  document.querySelectorAll("#set-nav [data-sec]").forEach((b) => b.classList.toggle("on", b.dataset.sec === sec));
  document.querySelectorAll(".sets .sec").forEach((p) => { p.hidden = p.dataset.sec !== sec; });
}
$("#set-nav")?.addEventListener("click", (e) => {
  const b = e.target.closest("[data-sec]"); if (b) showSettingsSection(b.dataset.sec);
});

// --- dashboard --------------------------------------------------------------
async function refreshDashboard() {
  loadSpeed();
  try {
    await swrAll(["/api/stats", "/api/capabilities"], ([stats, caps]) => drawDashboard(stats, caps, dashMem));
    api("/api/memory").then((m) => { dashMem = m; const s = SWR.get("/api/stats"), c = SWR.get("/api/capabilities");
      if (s && c) drawDashboard(s.data, c.data, m); }).catch(() => {});
  } catch (e) {
    $("#conn").textContent = "disconnected"; $("#conn-dot")?.classList.add("off");
    toast("Cannot reach backend: " + e.message, true);
  }
  if (typeof refreshReels === "function") refreshReels();
  if (typeof refreshCollections === "function") refreshCollections();
  if (typeof loadSchedule === "function") loadSchedule();
  if (typeof loadHistory === "function") loadHistory();
  if (typeof loadCrashReport === "function") loadCrashReport();
  if (typeof reattachJobs === "function") reattachJobs();
}
let dashMem = null;
// Activity → Speed: how long each page's answers take (last 30 min), the memory
// purges, and what was running — so a lag can be pinned on a route or a purge
// "This week": the nightly report — verdicts first, then routes, Stash, GPU, disk and jobs
function speedWeekHTML(w) {
  if (!w || !w.samples) return `<h4>This week</h4><p class="dim">Not enough history yet — Peaks samples every 5 minutes and writes the week's report each night.</p>`;
  const ms = (x) => (x == null ? "—" : x >= 1000 ? (x / 1000).toFixed(1) + " s" : x + " ms");
  const tone = (x) => (x >= 3000 ? "bad" : x >= 1000 ? "warn" : "");
  const when = new Date(w.at * 1000).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" });
  const verdicts = (w.verdicts || []).map((v) => `<li class="${/turning it off/.test(v) ? "warn" : ""}">${esc(v)}</li>`).join("");
  const lines = [
    w.stash ? `Stash answered in <b>${ms(w.stash.median_ms)}</b> typically, ${ms(w.stash.p90_ms)} when slow (${w.stash.calls.toLocaleString()} calls)` : "",
    w.gpu ? `GPU busy <b>${w.gpu.busy_pct}%</b> of the time (peak ${(w.gpu.peak_mem_mb / 1024).toFixed(1)} GB)` : "",
    w.disk ? `Peaks read <b>${w.disk.read_gb} GB</b> and wrote ${w.disk.write_gb} GB` : "",
  ].filter(Boolean).join(" · ");
  const jobs = (w.jobs || []).slice(0, 12).map((j) => `<tr><td>${esc(JOB_LABEL[j.kind] || j.kind)}</td><td>${j.runs}</td><td>${j.hours} h</td>
    <td>${j.read_gb} GB${j.approximate ? ' <span class="faint" title="Ran alongside another job: they share this number">≈</span>' : ""}</td>
    <td>${j.gain_pts == null ? "—" : (j.gain_pts > 0 ? "+" : "") + j.gain_pts + " pts"}</td></tr>`).join("");
  const routes = (w.routes || []).slice(0, 6).map((r) => `<tr><td><code>${esc(r.route.replace(/^GET /, "").replace("/api/", "/"))}</code></td>
    <td>${r.n.toLocaleString()}</td><td>${ms(r.p50_ms)}</td><td class="${tone(r.p95_ms)}">${ms(r.p95_ms)}</td></tr>`).join("");
  return `<h4>This week <span class="faint small">· report from ${esc(when)}</span></h4>
    ${verdicts ? `<ul class="speed-verdicts">${verdicts}</ul>` : ""}
    ${lines ? `<p class="dim">${lines}</p>` : ""}
    ${jobs ? `<table class="speed-t"><thead><tr><th>Job</th><th>runs</th><th>time</th><th>read</th><th title="What it adds to grade accuracy (latest retrain)">accuracy</th></tr></thead><tbody>${jobs}</tbody></table>` : ""}
    ${routes ? `<table class="speed-t"><thead><tr><th>Slowest pages this week</th><th>calls</th><th>typical</th><th>slow (p95)</th></tr></thead><tbody>${routes}</tbody></table>` : ""}
    <h4>Last 30 minutes</h4>`;
}
async function loadSpeed() {
  let d, w = null;
  let su = null, wk = null, hg = null;
  try { [d, w, su, wk, hg] = await Promise.all([api("/api/perf?minutes=30"), api("/api/perf/report").catch(() => null),
    api("/api/perf/startup").catch(() => null), api("/api/perf/workers").catch(() => null),
    api("/api/perf/hangs").catch(() => null)]); } catch { return; }
  const slow = d.routes.filter((r) => r.p95_ms >= 1000);
  const sum = $("#speed-sum");
  if (sum) sum.textContent = (slow.length ? `${slow.length} slow route${slow.length > 1 ? "s" : ""}` : "all quick") +
    (d.purges.length ? ` · ${d.purges.length} memory purge${d.purges.length > 1 ? "s" : ""}` : "") +
    (d.running.length ? ` · running: ${d.running.join(", ")}` : "") + " · last 30 min";
  const ms = (x) => (x >= 1000 ? (x / 1000).toFixed(1) + " s" : x + " ms");
  const tone = (x) => (x >= 3000 ? "bad" : x >= 1000 ? "warn" : "");
  const body = $("#speed-body"); if (!body) return;
  const st = d.stash || {}, ld = d.load || {};
  const busy = ld.one_min != null && ld.cores ? ld.one_min / ld.cores : null;
  const why = `<p class="dim">Stash ${st.calls ? `answers in <b class="${tone(st.median_ms)}">${ms(st.median_ms)}</b> typically, <span class="${tone(st.p90_ms)}">${ms(st.p90_ms)}</span> when slow (${st.calls} calls, last 5 min)` : "hasn't been asked anything in the last 5 min"}
    ${busy != null ? ` · server load <b class="${busy >= 1 ? "bad" : busy >= 0.7 ? "warn" : ""}">${ld.one_min}</b> on ${ld.cores} cores${busy >= 1 ? " — every core is busy, so everything waits" : ""}` : ""}</p>`;
  body.innerHTML = speedWeekHTML(w) + why + `<table class="speed-t"><thead><tr><th>Route</th><th>calls</th><th>typical</th><th>slow (p95)</th><th>worst</th><th title="How much of its time was spent waiting on Stash">waiting on Stash</th></tr></thead><tbody>
    ${d.routes.slice(0, 25).map((r) => `<tr><td><code>${esc(r.route.replace(/^GET /, "").replace("/api/", "/"))}</code></td><td>${r.n}</td><td>${ms(r.p50_ms)}</td>
      <td class="${tone(r.p95_ms)}">${ms(r.p95_ms)}</td><td class="${tone(r.max_ms)}">${ms(r.max_ms)}</td><td>${r.stash_share ? Math.round(100 * r.stash_share) + "%" : "—"}</td></tr>`).join("")
      || '<tr><td colspan="6" class="dim">No requests yet.</td></tr>'}</tbody></table>
    <h4>Memory purges</h4>${d.purges.length ? `<ul class="speed-p">${d.purges.map((p) => `<li>${new Date(p.t * 1000).toLocaleTimeString()} ·
      <b>${p.level}</b> · freed ${p.freed_mb} MB (${(p.rss_before_mb / 1024).toFixed(1)} → ${(p.rss_after_mb / 1024).toFixed(1)} GB)
      ${p.dropped.length ? "· " + esc(p.dropped.join("; ")) : ""}</li>`).join("")}</ul>`
      : '<p class="dim">None — pages kept their caches.</p>'}
    ${speedMemHTML(d.memory)}${speedWorkersHTML(wk)}${speedHangsHTML(hg)}${speedStartupHTML(su)}`;
}
// freezes Peaks caught itself in: what every part of it was doing at that moment
function speedHangsHTML(hg) {
  const r = (hg && hg.reports) || [];
  if (!r.length) return "";
  return `<h4>Freezes caught</h4><ul class="speed-p">${r.map((x) => `<li class="warn">${esc(new Date(x.at * 1000).toLocaleString())} ·
    ${esc((x.what || "").replace(/^\S+ /, ""))} · <a href="/api/perf/hangs/${encodeURIComponent(x.name)}" download>⬇ report</a></li>`).join("")}</ul>`
    + (hg.dir ? `<p class="faint small">Kept in ${esc(hg.dir)} inside the container (the folder your settings.json is in), and summed up in crash.log.</p>` : "");
}
// how busy the request workers are right now — all busy means pages wait their turn
function speedWorkersHTML(wk) {
  if (!wk || !wk.shared) return "";
  const lane = (k, x) => `${esc({ covers: "covers", photos: "performer photos", "scene-side": "player extras", hl: "Highlights panels",
    "hl-pivot": "Highlights pivots", "side-threads": "extras in all" }[k] || k)} ${x.busy}/${x.of}`;
  const full = wk.shared.busy >= wk.shared.of;
  return `<h4>Workers</h4><p class="dim">Page requests: <b class="${full ? "bad" : wk.shared.busy > wk.shared.of * 0.7 ? "warn" : ""}">${wk.shared.busy} of ${wk.shared.of}</b> busy${full ? " — every one is busy, so pages wait" : ""}
    ${Object.keys(wk.lanes || {}).length ? ` · ${Object.entries(wk.lanes).map(([k, x]) => lane(k, x)).join(" · ")}` : ""}</p>`;
}
// the start-up timeline: what Peaks did in its first minutes after the container started
function speedStartupHTML(su) {
  if (!su || !su.current) return "";
  const mmss = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
  const ms = (x) => (x >= 60 ? dur(x) : x.toFixed(1) + " s");
  const IC = { stage: "▣", job: "⚙", hold: "⏸", release: "▶", page: "⏱" };
  const rows = (ev) => ev.length ? `<table class="speed-t su-t"><thead><tr><th>at</th><th></th><th>what</th><th>took</th></tr></thead><tbody>${ev.map((e) =>
    `<tr class="su-${e.kind}"><td class="num">${mmss(e.t)}</td><td>${IC[e.kind] || ""}</td><td>${esc(e.text)}</td>
      <td class="num ${e.dur >= 10 ? "bad" : e.dur >= 2 ? "warn" : ""}">${e.dur != null ? ms(e.dur) : ""}</td></tr>`).join("")}</tbody></table>`
    : '<p class="dim">Nothing recorded yet.</p>';
  const c = su.current, since = Date.now() / 1000 - c.started, q = su.quiet || {};
  const quiet = q.minutes ? (q.left > 0
    ? `<p class="dim">Quiet start: heavy background jobs wait <b>${mmss(q.left)}</b> more${q.held.length ? ` (${esc(q.held.join(", "))})` : ""} so pages get the machine first.</p>`
    : (q.held.length ? `<p class="dim">Quiet start over — starting the held jobs one a minute: ${esc(q.held.join(", "))}</p>` : ""))
    : '<p class="dim">Quiet start is off (PEAKS_QUIET_START_MIN=0).</p>';
  const prev = (su.previous || []).slice().reverse();
  return `<h4>Start-up <span class="faint small">· this start ${new Date(c.started * 1000).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" })}${c.recording ? ` · recording its first ${Math.round(c.window / 60)} min (${mmss(since)} in)` : ""}</span></h4>
    ${quiet}${rows(c.events)}
    ${prev.map((r) => `<details><summary class="small">Earlier start · ${esc(new Date(r.started * 1000).toLocaleString())} · ${r.events.length} entries</summary>${rows(r.events)}</details>`).join("")}`;
}
function speedMemHTML(m) {
  if (!m) return "";
  const gb = (mb) => (mb / 1024).toFixed(1) + " GB";
  return `<h4>Memory</h4><p class="dim">Real memory <b>${gb(m.rss_mb)}</b>${m.limit_mb ? ` of ${gb(m.limit_mb)} (purges start at 90%)` : ""}
      · cached from the SSD ${gb(m.file_mb || 0)} <span class="faint">(the kernel frees this whenever it needs the room)</span></p>
    ${(m.index_detail || []).length ? `<ul class="speed-p">${m.index_detail.map((x) => `<li><code>${esc(x.model)}</code> · ${x.rows.toLocaleString()} moments ·
      ${gb(x.mb)} · ${x.on_disk ? "on the SSD (mapped)" : "<b>in memory</b>"}</li>`).join("")}</ul>` : '<p class="dim">No search index loaded.</p>'}`;
}
$("#speed-panel")?.addEventListener("toggle", (e) => { if (e.target.open) loadSpeed(); });
function drawDashboard(stats, caps, mem) {
  {
    $("#conn").textContent = "Stash connected"; $("#conn-dot")?.classList.remove("off");
    const dino = (stats.dino_model || "").replace("dinov2_", "").replace("dinov3_", "v3 ") || stats.model;
    const clip = `${stats.clip_model || "?"} · ${stats.clip_cached ? stats.clip_cached.toLocaleString() + " cached" : "not embedded"}`;
    $("#stat-cards").innerHTML = [
      ["Cached scenes", stats.cached_scenes],
      ["Indexed moments", caps.indexed_frames.toLocaleString()],
      ["Visual model", dino],
      ["Text-search model", clip],
      ["Device", stats.device],
      ["Failed scenes", stats.failures || 0],
      ...(mem && mem.rss_mb ? [["Peaks memory", `${(mem.rss_mb / 1024).toFixed(1)}${mem.limit_mb ? " / " + (mem.limit_mb / 1024).toFixed(1) : ""} GB`]] : []),
      ["Library", stats.library_path],
    ].map(([k, v]) => `<div class="card"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
    // surface the failures panel only when there are casualties to retry
    const nf = stats.failures || 0;
    $("#fail-panel").hidden = nf === 0;
    $("#fail-count").textContent = nf ? `· ${nf}` : "";
  }
}

// recurring-embed schedule + how much of the library is embedded
async function loadSchedule() {
  try {
    const d = await api("/api/schedule");
    const pend = $("#embed-pending");
    // counts are at the library's CURRENT sampling; scenes still at older
    // settings (mid re-embed) are called out instead of counted as done
    const at = d.mode ? ` at ${d.mode} · ${d.interval}s` : "";
    const stale = d.stale ? ` · ${d.stale.toLocaleString()} still at older settings` : "";
    if (pend) pend.textContent = d.total == null
      ? `${(d.embedded || 0).toLocaleString()} scenes embedded${at}${stale} (Stash unreachable for a total)`
      : `${(d.embedded || 0).toLocaleString()} / ${d.total.toLocaleString()} scenes embedded${at}${stale} · ${(d.pending || 0).toLocaleString()} to embed`;
    const on = $("#sched-on"), h = $("#sched-hours"), sy = $("#sched-sync"), pr = $("#sched-prune");
    if (on) on.checked = d.embed_hours > 0;
    if (h) h.value = d.embed_hours > 0 ? d.embed_hours : 6;
    if (sy) sy.checked = !!d.sync;
    if (pr) pr.checked = !!d.prune;
    if ($("#sched-clip")) $("#sched-clip").checked = !!d.clip_new;
    if ($("#sched-owed")) $("#sched-owed").textContent = d.clip_new && d.clip_owed ? `${plural(d.clip_owed, "new scene")} waiting for CLIP` : "";
  } catch { /* dashboard offline */ }
}
$("#btn-sched-save")?.addEventListener("click", async () => {
  const on = $("#sched-on").checked;
  const hours = on ? (parseFloat($("#sched-hours").value) || 6) : 0;
  try {
    await api("/api/schedule?" + new URLSearchParams({
      embed_hours: hours, sync: $("#sched-sync").checked, prune: $("#sched-prune").checked, clip_new: $("#sched-clip").checked,
    }), { method: "POST" });
    $("#sched-status").textContent = on ? `on · every ${hours}h` : `Saved. Auto-embed is off${$("#sched-clip").checked ? "; CLIP follows each ingest" : ""}`;
    loadSchedule();
  } catch (e) { toast(e.message, true); }
});

function wireJob(btn, statusEl, logEl, start, stopBtn) {
  btn.addEventListener("click", async () => {
    btn.disabled = true; statusEl.textContent = "starting…"; logEl.hidden = false; logEl.textContent = "";
    try {
      const job = await start();
      tracked.add(job.id);
      wireStop(stopBtn, statusEl, job.id);
      poll(job.id, statusEl, logEl, btn, stopBtn);
    } catch (e) {
      btn.disabled = false; statusEl.textContent = ""; toast(e.message, true);
    }
  });
}
async function poll(id, statusEl, logEl, btn, stopBtn) {
  const done = () => { btn.disabled = false; if (stopBtn) stopBtn.hidden = true; };
  // the per-job log only matters while Activity is on screen: elsewhere (or in a
  // background tab) the 4 s tray carries the progress — this just checks in every 5 s
  const watching = $("#activity")?.classList.contains("active") && !document.hidden;
  if (!watching) return setTimeout(() => poll(id, statusEl, logEl, btn, stopBtn), 5000);
  try {
    const j = await api("/api/jobs/" + id);
    const p = j.progress || {};
    statusEl.textContent = `${j.status} · ${p.done ?? 0}/${p.total ?? "?"} · ${j.elapsed}s`;
    logEl.textContent = (j.log || []).join("\n"); logEl.scrollTop = logEl.scrollHeight;
    if (j.status === "running") {
      const again = () => poll(id, statusEl, logEl, btn, stopBtn);
      if (!live.ok) return setTimeout(again, 1000);
      let fired = false;                               // the next "jobs" event (≤ 1/s), or 10 s at the latest
      const once = () => { if (fired) return; fired = true; live.waiters.delete(once); clearTimeout(t); again(); };
      const t = setTimeout(once, 10000);
      live.waiters.add(once);
      return;
    }
    done();
    if (j.status === "error") toast("Job failed: " + j.error, true);
    else if (j.status === "cancelled") { toast("Stopped."); refreshDashboard(); }
    else {
      if (j.kind === "sync") syncHeld = j.result?.held_back || 0;
      if (j.kind === "sync" && syncHeld) toast(`${plural(syncHeld, "scene")} vanished from Stash at once. Nothing was removed: if you deleted them, press Sync again to confirm.`, true);
      else toast("Done: " + JSON.stringify(j.result || {}));
      refreshDashboard();
    }
  } catch (e) { done(); toast(e.message, true); }
}

// --- reattach to jobs already running on the server (survives page refresh
//     and shows up on any device — the server, not the tab, owns the job) ----
const JOB_PANELS = {
  embed: { btn: "#btn-embed", status: "#embed-status", log: "#embed-log", stop: "#btn-embed-stop" },
  score: { btn: "#btn-score", status: "#score-status", log: "#score-log", stop: "#btn-score-stop" },
  sync: { btn: "#btn-sync", status: "#sync-status", log: "#sync-log" },
  fix: { btn: "#btn-fix", status: "#fix-status", log: "#fix-log", stop: "#btn-fix-stop" },
  reel: { btn: "#btn-reel", status: "#reel-status", log: "#reel-log", stop: "#btn-reel-stop" },
  playlist: { btn: "#btn-playlist", status: "#playlist-status", log: "#playlist-log" },
  ingest: { btn: "#btn-ingest", status: "#ingest-status", log: "#ingest-log", stop: "#btn-ingest-stop" },
};
const tracked = new Set(); // job ids we're already polling in this tab
function wireStop(stopBtn, statusEl, id) {
  if (!stopBtn) return;
  stopBtn.hidden = false; stopBtn.disabled = false;
  stopBtn.onclick = async () => {
    stopBtn.disabled = true; statusEl.textContent = "stopping…";
    try { await api("/api/jobs/" + id + "/cancel", { method: "POST" }); }
    catch (e) { toast(e.message, true); }
  };
}
async function reattachJobs() {
  let jobs;
  try { jobs = await api("/api/jobs"); } catch { return; }
  for (const j of jobs) {
    if (j.status !== "running" || tracked.has(j.id)) continue;
    const panel = JOB_PANELS[j.kind];
    if (!panel) continue;
    tracked.add(j.id);
    const btn = $(panel.btn), statusEl = $(panel.status), logEl = $(panel.log);
    const stopBtn = panel.stop ? $(panel.stop) : null;
    if (btn) btn.disabled = true;
    if (logEl) logEl.hidden = false;
    wireStop(stopBtn, statusEl, j.id);
    poll(j.id, statusEl, logEl, btn, stopBtn);
  }
}

// --- embed advanced overrides (per-run model / sampling, no restart) --------
// Sampling/interval pre-fill from the LIBRARY'S saved sampling (not config), so a
// reload never silently reverts them; changing them requires a confirm.
let defaultsLoaded = false;
(async () => {
  try {
    const d = await api("/api/defaults");
    $("#adv-model").value = d.model;
    $("#adv-mode").value = d.mode;
    $("#adv-hwaccel").value = d.hwaccel || "";
    $("#adv-interval").value = d.interval;
    $("#adv-workers").value = d.workers;
    $("#adv-timeout").value = d.timeout;
    if ($("#adv-batch")) $("#adv-batch").value = d.batch_size;
    // scoring thresholds
    $("#adv-high").value = d.high;
    $("#adv-low").value = d.low;
    $("#adv-maxdur").value = d.max_duration;
    $("#adv-reduce").value = d.reduce;
    $("#adv-normalize").value = d.normalize;
    defaultsLoaded = true;
  } catch {}
})();
// --- active models (persisted DINOv2 backbone + CLIP variant) ---------------
async function loadModels() {
  try {
    const m = await api("/api/models");
    $("#sel-dino").value = m.dino_model;
    $("#sel-clip").value = m.clip_model;
    savedPeakPool = !!m.peak_pool;
    const pp = $("#chk-peak-pool"); if (pp) pp.checked = savedPeakPool;
    const bits = [];
    if (m.dino_saved) bits.push("DINO override");
    if (m.clip_saved) bits.push("CLIP override");
    $("#models-status").textContent = bits.length ? "saved: " + bits.join(" · ") : "container defaults";
  } catch {}
}
async function saveModels(patch) {
  try {
    const m = await api("/api/models", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    $("#sel-dino").value = m.dino_model;
    $("#sel-clip").value = m.clip_model;
    toast("Active model saved — re-embed to populate its cache");
    refreshDashboard();
    loadModels();
  } catch (e) {
    toast("Couldn't save model: " + e.message, true);
    loadModels();
  }
}
$("#sel-dino")?.addEventListener("change", (e) => saveModels({ dino_model: e.target.value }));
$("#sel-clip")?.addEventListener("change", (e) => saveModels({ clip_model: e.target.value }));
$("#chk-peak-pool")?.addEventListener("change", async (e) => {
  try {
    await api("/api/models", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ peak_pool: e.target.checked }),
    });
    wholePeakOverride = null;   // clear any inline compare override → follow the saved default
    toast(e.target.checked ? "Matching on the whole peak" : "Matching on a single frame");
  } catch (err) { toast(err.message, true); loadModels(); }
});
loadModels();

// --- export quality (reel re-encode target) ---------------------------------
async function loadExportSettings() {
  try {
    const e = await api("/api/export-settings");
    if ($("#exp-res")) $("#exp-res").value = e.res;
    if ($("#exp-fps")) $("#exp-fps").value = e.fps;
    if ($("#exp-codec")) $("#exp-codec").value = e.codec;
  } catch {}
}
async function saveExportSettings() {
  try {
    await api("/api/export-settings", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        res: $("#exp-res").value, fps: $("#exp-fps").value, codec: $("#exp-codec").value,
      }),
    });
    $("#export-status").textContent = "saved";
    setTimeout(() => { if ($("#export-status")) $("#export-status").textContent = ""; }, 1500);
  } catch (err) { toast(err.message, true); }
}
$("#btn-export-save")?.addEventListener("click", saveExportSettings);
loadExportSettings();

// --- tier display names (Settings) --------------------------------------------
const TIER_NAME_KEYS = [["merveilleuse", "19"], ["legendaire", "18"], ["exceptionnelle", "17"],
  ["anomaly", "other O"], ["unreviewed", "unrated"], ["rejected", "1★"]];
async function loadCuration() {
  const cb = $("#cur-auto-leg"); if (!cb) return;
  try {
    const c = await api("/api/library/curation");
    cb.checked = !!c.auto_legendaire_on_save;
    if ($("#cur-follow")) $("#cur-follow").checked = c.follow_renamer !== false;
    if ($("#cur-goal") && c.today_goal) $("#cur-goal").value = c.today_goal;
  } catch {}
  loadVerdicts();
}
async function loadVerdicts() {
  const el = $("#vd-count"); if (!el) return;
  try { const v = await api("/api/verdicts"); el.textContent = `${plural(v.answered, "scene")} answered`; } catch {}
}
$("#btn-vd-clear")?.addEventListener("click", async () => {
  if (!confirm("Forget every answered suggestion? Scenes you've already decided on can be suggested again.")) return;
  try { await api("/api/verdicts/clear", { method: "POST" }); loadVerdicts(); toast("Answered suggestions cleared"); }
  catch (e) { toast(e.message, true); }
});
$("#cur-goal")?.addEventListener("change", async (e) => {
  try { const r = await api("/api/library/curation?today_goal=" + Math.max(1, +e.target.value || 20), { method: "POST" }); toast(`For You: ${r.today_goal} decisions a day (from tomorrow's set)`); }
  catch (err) { toast(err.message, true); }
});
$("#cur-follow")?.addEventListener("change", async (e) => {
  try { await api("/api/library/curation?follow_renamer=" + e.target.checked, { method: "POST" }); toast(e.target.checked ? "Following renamer moves" : "Renamer moves: Sync by hand"); }
  catch (err) { e.target.checked = !e.target.checked; toast(err.message, true); }   // didn't save: show what's really set
});
// Activity → Maintenance: files your renamer moved after a grade, followed automatically
async function loadRenamerMoves() {
  const el = $("#moves-status"); if (!el) return;
  let m; try { m = await api("/api/library/moves"); } catch { return; }
  if (!m.on) { el.innerHTML = 'Off — turn it on in Settings → Tiers &amp; renamer, or Sync by hand.'; return; }
  const bits = [`<span class="mv-n">${m.today ? m.today.toLocaleString() : "No"}</span> move${m.today === 1 ? "" : "s"} followed today`];
  if (m.watching) bits.push(`watching ${m.watching} just-graded scene${m.watching === 1 ? "" : "s"}`);
  const last = (m.recent || [])[0];
  let html = bits.join(" · ") + (last ? `<br><span class="faint">latest: ${esc(last.title || "scene " + last.scene_id)} → ${esc(last.path)}</span>` : "");
  if ((m.unresolved || []).length)
    html += `<br><span class="warn">⚠ ${m.unresolved.length} file${m.unresolved.length === 1 ? "" : "s"} moved where Stash can't see ${m.unresolved.length === 1 ? "it" : "them"} yet</span> — scan in Stash, then <button class="btn sm" id="moves-sync">↻ Sync</button>`;
  el.innerHTML = html;
  $("#moves-sync")?.addEventListener("click", () => $("#btn-sync").click());
}
// Settings → Display: exact numbers beside the words (this browser; megaboard too)
if ($("#set-show-nums")) {
  $("#set-show-nums").checked = W.numbersShown();
  $("#set-show-nums").addEventListener("change", (e) => W.setNumbersShown(e.target.checked));
}
$("#cur-auto-leg")?.addEventListener("change", async (e) => {
  try {
    const r = await api("/api/library/curation?auto_legendaire_on_save=" + e.target.checked, { method: "POST" });
    $("#cur-status").textContent = r.auto_legendaire_on_save ? "On — saving promotes the scene" : "Off";
  } catch (err) { e.target.checked = !e.target.checked; toast(err.message, true); }
});
async function loadTierNames() {
  loadCuration();
  const box = $("#tier-names"); if (!box) return;
  try { TIER_NAMES = { ...TIER_NAMES, ...(await api("/api/catalogue/names")) }; } catch {}
  box.innerHTML = TIER_NAME_KEYS.map(([k, hint]) =>
    `<label title="${esc(k)}">${esc(hint)} <input data-k="${k}" value="${esc(TIER_NAMES[k] || "")}" class="tier-name-in" /></label>`).join("");
  hideRetiredFields();
}
$("#btn-tier-names-save")?.addEventListener("click", async () => {
  const names = {};
  document.querySelectorAll("#tier-names input").forEach((i) => { names[i.dataset.k] = i.value; });
  try {
    TIER_NAMES = { ...TIER_NAMES, ...(await api("/api/catalogue/names", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ names }),
    })) };
    $("#tier-names-status").textContent = "saved";
    setTimeout(() => { if ($("#tier-names-status")) $("#tier-names-status").textContent = ""; }, 1500);
    loadTierNames();
    if (cat.loaded) { renderCatChips(); renderCatList(); }
  } catch (e) { toast(e.message, true); }
});
// (loadTierNames() is called after TIER_NAMES is declared, below)

// --- tier tags for the renamer (Settings) ---------------------------------------
let TIER_TAGS = { legendaire: "legendaire", exceptionnelle: "exceptionnelle",
  merveilleuse: "merveilleuse" };
const TIER_TAG_KEYS = [["merveilleuse", "19"], ["legendaire", "18"], ["exceptionnelle", "17"]];
async function loadTierTags() {
  try { TIER_TAGS = { ...TIER_TAGS, ...(await api("/api/catalogue/tier-tags")) }; } catch {}
  const box = $("#tier-tags"); if (!box) return;
  box.innerHTML = TIER_TAG_KEYS.map(([k, hint]) =>
    `<label title="Stash tag for ${esc(k)}">${esc(hint)} <input data-k="${k}" value="${esc(TIER_TAGS[k] || "")}" class="tier-name-in" /></label>`).join("");
  hideRetiredFields();
}
$("#btn-tier-tags-save")?.addEventListener("click", async () => {
  const tags = {};
  document.querySelectorAll("#tier-tags input").forEach((i) => { tags[i.dataset.k] = i.value; });
  if (!confirm("Change the tier tag names?\n\nScenes already tagged keep their old tag until you run Check & sync — and a renamed tag must match your renamer's rules.")) return;
  try {
    TIER_TAGS = { ...TIER_TAGS, ...(await api("/api/catalogue/tier-tags", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tags }),
    })) };
    $("#tier-tags-status").textContent = "saved";
    setTimeout(() => { if ($("#tier-tags-status")) $("#tier-tags-status").textContent = ""; }, 1500);
    loadTierTags();
  } catch (e) { toast(e.message, true); }
});
$("#btn-tag-sync")?.addEventListener("click", async () => {
  const box = $("#tag-sync-box");
  $("#tier-tags-status").textContent = "checking every graded scene…";
  try {
    const d = await api("/api/catalogue/tag-sync");
    $("#tier-tags-status").textContent = "";
    box.hidden = false;
    if (!d.count) {
      box.innerHTML = `<div class="backup-diff"><p>Every keeper already carries its one tier tag and is organized, and no scene still carries a retired tier tag. Nothing to do.</p>
        <button class="ghost" id="btn-tag-sync-close">Close</button></div>`;
    } else {
      const rows = d.items.map((r) => `<div class="hist-row"><span class="hist-what" title="${esc(r.path)}">${esc(r.title || r.path)}</span>
        <span>${r.present.length ? esc(r.present.map((t) => d.tags[t]).join(" + ")) + " → " : ""}${d.tags[r.tier] ? `<b>${esc(d.tags[r.tier])}</b>${r.organized ? "" : " + organized"}` : "remove the retired tier tag"}</span></div>`).join("");
      box.innerHTML = `<div class="backup-diff">
        <p><b>${plural(d.count, "scene")}</b> would change · the renamer will move about <b>${plural(d.moves, "file")}</b>.
          Grades are not touched — only the tier tag (other tier tags removed) and organized.</p>
        ${rows}${d.count > d.items.length ? `<div class="dim">…and ${d.count - d.items.length} more</div>` : ""}
        <div class="row"><button id="btn-tag-sync-apply" class="primary">Tag ${plural(d.count, "scene")}</button>
          <button id="btn-tag-sync-close" class="ghost">Close</button></div></div>`;
    }
    $("#btn-tag-sync-close").onclick = () => { box.hidden = true; };
    const apply = $("#btn-tag-sync-apply");
    if (apply) apply.onclick = async () => {
      if (!confirm(`Tag ${plural(d.count, "scene")} and mark them organized?\n\nYour renamer plugin will move about ${plural(d.moves, "file")}.`)) return;
      apply.disabled = true;
      try {
        const job = await api("/api/catalogue/tag-sync", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ confirm: true }),
        });
        const j = await waitJob(job.id, (x) => {
          const p = x.progress || {};
          $("#tier-tags-status").textContent = `tagging ${p.done ?? 0}/${p.total ?? d.count}…`;
        });
        $("#tier-tags-status").textContent = "";
        if (j.status === "error") toast("Tag sync failed: " + j.error, true);
        else toast(`Tagged ${plural(j.result.synced, "scene")}${j.result.failed.length ? ` · ${j.result.failed.length} failed` : ""}`);
        box.hidden = true; loadHistory(); if (cat.loaded) openCatalogue({ refresh: true });
      } catch (e) { apply.disabled = false; toast(e.message, true); }
    };
  } catch (e) { $("#tier-tags-status").textContent = ""; toast(e.message, true); }
});
loadTierTags();

// --- moment length (smart clip drift threshold) -----------------------------
async function loadClipSettings() {
  try {
    const c = await api("/api/clip-settings");
    if ($("#clip-sim")) { $("#clip-sim").value = c.similarity; }
    if ($("#clip-sim-val")) $("#clip-sim-val").innerHTML = esc(W.clipLength(+c.similarity)) + fig((+c.similarity).toFixed(2));
    if (c.min != null) document.querySelectorAll("#clip-min").forEach((e) => e.textContent = c.min);
    if (c.max != null) document.querySelectorAll("#clip-max, #clip-max2").forEach((e) => e.textContent = c.max);
  } catch {}
}
async function saveClipSettings() {
  try {
    await api("/api/clip-settings", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ similarity: parseFloat($("#clip-sim").value) }),
    });
    $("#clip-status").textContent = "saved — reload the board to see it";
    setTimeout(() => { if ($("#clip-status")) $("#clip-status").textContent = ""; }, 2500);
  } catch (err) { toast(err.message, true); }
}
$("#clip-sim")?.addEventListener("input", (e) => {
  if ($("#clip-sim-val")) $("#clip-sim-val").innerHTML = esc(W.clipLength(+e.target.value)) + fig((+e.target.value).toFixed(2));
});
$("#btn-clip-save")?.addEventListener("click", saveClipSettings);
loadClipSettings();

// --- library safety net: action history + grade backups (Settings) -------------
// Resolves with the finished job; `onTick(job)` sees each poll while it runs.
async function waitJob(id, onTick, every = 800) {
  for (;;) {
    const j = await api("/api/jobs/" + id);
    if (onTick) onTick(j);
    if (j.status !== "running") return j;
    await new Promise((r) => setTimeout(r, every));
  }
}
const fmtBytes = (b) => {
  b = +b || 0;
  for (const [u, n] of [["TB", 1e12], ["GB", 1e9], ["MB", 1e6]]) if (b >= n) return `${(b / n).toFixed(b >= 10 * n ? 0 : 1)} ${u}`;
  return `${Math.round(b / 1e3)} KB`;
};
const plural = (n, one, many = one + "s") => `${(+n).toLocaleString()} ${n === 1 ? one : many}`;
const tierLabel = (t) => (typeof TIER_NAMES !== "undefined" && TIER_NAMES[t]) || t || "—";
const HIST_VERB = { grade: "Graded", restore: "Restored", delete: "Deleted",
  duplicate: "Duplicate resolved", "tag-sync": "Tier tag synced", ingest: "Ingest" };
function histLine(e) {
  const when = (e.ts || "").replace("T", " ").slice(0, 16);
  const what = e.title || (e.path || "").split("/").pop() || (e.scene_id ? `scene ${e.scene_id}` : "");
  let change = "";
  if (e.before && e.after) change = `${esc(tierLabel(e.before.tier))} → <b>${esc(tierLabel(e.after.tier))}</b>`;
  else if (e.after) change = `→ <b>${esc(tierLabel(e.after.tier))}</b>`;
  if (e.detail) change += ` ${esc(e.detail)}`;
  const src = e.source && e.source !== "catalogue" ? ` <span class="dim">(${esc(e.source)})</span>` : "";
  return `<div class="hist-row"><span class="dim">${esc(when)}</span>
    <span class="hist-act hist-${esc(e.action)}">${esc(HIST_VERB[e.action] || e.action)}</span>
    <span class="hist-what" title="${esc(e.path || "")}">${esc(what)}</span>
    <span>${change}${src}</span></div>`;
}
async function loadHistory() {
  const box = $("#hist-list"); if (!box) return;
  try {
    const [h, b] = await Promise.all([api("/api/history?limit=200"), api("/api/backups")]);
    box.innerHTML = h.items.length ? h.items.map(histLine).join("")
      : `<span class="dim">Nothing logged yet — grades made in Peaks will appear here.</span>`;
    const sel = $("#backup-sel");
    sel.innerHTML = b.items.length
      ? b.items.map((x) => `<option value="${esc(x.name)}">${esc(x.created.replace("T", " ").slice(0, 16))} · ${x.count.toLocaleString()} graded</option>`).join("")
      : `<option value="">no backups yet</option>`;
    $("#btn-backup-preview").disabled = !b.items.length;
  } catch (e) { box.textContent = "History unavailable: " + e.message; }
}
$("#btn-hist-refresh")?.addEventListener("click", loadHistory);
$("#btn-backup-now")?.addEventListener("click", async () => {
  try {
    const r = await api("/api/backups", { method: "POST" });
    toast(`Backed up ${r.count.toLocaleString()} graded scenes`); loadHistory();
  } catch (e) { toast(e.message, true); }
});
$("#btn-backup-preview")?.addEventListener("click", async () => {
  const name = $("#backup-sel").value, box = $("#backup-diff"); if (!name) return;
  $("#backup-status").textContent = "comparing with Stash…";
  try {
    const d = await api(`/api/backups/${encodeURIComponent(name)}/preview`);
    $("#backup-status").textContent = "";
    const rows = d.changes.slice(0, 200).map((c) => `<div class="hist-row">
      <span class="hist-what" title="${esc(c.path)}">${esc(c.title || c.path)}</span>
      <span>${esc(tierLabel(c.from.tier))} → <b>${esc(tierLabel(c.to.tier))}</b></span></div>`).join("");
    box.hidden = false;
    box.innerHTML = `<div class="backup-diff">
      <p><b>${plural(d.changes.length, "scene")}</b> ${d.changes.length === 1 ? "differs" : "differ"} from this backup ·
        ${d.same.toLocaleString()} already match · ${plural(d.missing, "file")} no longer in Stash.</p>
      ${rows}${d.changes.length > 200 ? `<div class="dim">…and ${d.changes.length - 200} more</div>` : ""}
      <div class="row">${d.changes.length ? `<button id="btn-backup-apply" class="primary">Restore ${plural(d.changes.length, "grade")}</button>` : ""}
        <button id="btn-backup-close" class="ghost">Close</button></div></div>`;
    $("#btn-backup-close").onclick = () => { box.hidden = true; };
    const apply = $("#btn-backup-apply");
    if (apply) apply.onclick = async () => {
      if (!confirm(`Re-apply ${plural(d.changes.length, "grade")} from this backup in Stash?`)) return;
      apply.disabled = true;
      try {
        const job = await api(`/api/backups/${encodeURIComponent(name)}/restore`, {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ confirm: true }),
        });
        const j = await waitJob(job.id, (x) => {
          const p = x.progress || {};
          $("#backup-status").textContent = `restoring ${p.done ?? 0}/${p.total ?? d.changes.length}…`;
        });
        $("#backup-status").textContent = "";
        if (j.status === "error") toast("Restore failed: " + j.error, true);
        else toast(`Restored ${j.result.restored} grades${j.result.failed.length ? ` · ${j.result.failed.length} failed` : ""}`);
        box.hidden = true; loadHistory(); if (cat.loaded) openCatalogue({ refresh: true });
      } catch (e) { apply.disabled = false; toast(e.message, true); }
    };
  } catch (e) { $("#backup-status").textContent = ""; toast(e.message, true); }
});

function wireToggle(btnSel, panelSel, hintSel) {
  $(btnSel).addEventListener("click", () => {
    const a = $(panelSel), open = a.hidden;
    a.hidden = !open;
    if (hintSel) $(hintSel).hidden = !open;
    $(btnSel).textContent = open ? "Advanced ▴" : "Advanced ▾";
  });
}
wireToggle("#toggle-adv", "#embed-adv", "#adv-hint");
wireToggle("#toggle-score-adv", "#score-adv", null);
function embedQuery() {
  // only override once we know the current defaults; selects (incl. hwaccel="")
  // are always sent, numbers only when non-empty (avoids a 422 on blanks)
  if (!defaultsLoaded) return "";
  const qs = new URLSearchParams();
  qs.set("model", $("#adv-model").value);
  qs.set("mode", $("#adv-mode").value);
  qs.set("hwaccel", $("#adv-hwaccel").value);
  for (const [k, sel] of [["interval", "#adv-interval"], ["workers", "#adv-workers"], ["timeout", "#adv-timeout"], ["batch_size", "#adv-batch"]]) {
    const v = $(sel).value; if (v !== "") qs.set(k, v);
  }
  return qs.toString();
}
// Start an embed. If the Advanced sampling differs from the library's saved
// sampling, the server refuses with needs_confirm (it would re-embed every scene
// cached at the old settings) — ask, then retry with confirm=true.
async function startEmbed() {
  const q = embedQuery();
  const url = "/api/embed" + (q ? "?" + q : "");
  const r = await fetch(url, { method: "POST" }); swrForget();
  if (r.status === 409) {
    let d = null;
    try { d = (await r.clone().json()).detail; } catch { /* not json */ }
    if (d && d.needs_confirm) {
      if (!confirm(d.message)) throw new Error("Cancelled — library sampling unchanged");
      const job = await api(url + (q ? "&" : "?") + "confirm=true", { method: "POST" });
      loadSchedule();   // the library's sampling just changed — re-base the counter
      return job;
    }
  }
  if (r.status === 401) { location.reload(); throw new Error("session expired"); }
  if (!r.ok) {
    let msg = r.status;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  const job = await r.json();   // the form already shows the (now saved) library sampling
  loadSchedule();               // refresh the counter — a confirmed change re-bases it
  return job;
}
wireJob($("#btn-embed"), $("#embed-status"), $("#embed-log"), startEmbed, $("#btn-embed-stop"));
let syncHeld = 0;           // scenes the last Sync wouldn't forget without asking
wireJob($("#btn-sync"), $("#sync-status"), $("#sync-log"), () => {
  const prune = $("#sync-prune").checked, force = prune && syncHeld > 0
    && confirm(`Last time ${plural(syncHeld, "scene")} had disappeared from Stash at once, so nothing was removed.\n\nOK: you deleted them, remove what Peaks stored for them.\nCancel: sync, but keep it (a disk may be missing).`);
  return api("/api/sync?prune=" + (prune ? "true" : "false") + (force ? "&force=true" : ""), { method: "POST" });
});
wireJob($("#btn-fix"), $("#fix-status"), $("#fix-log"), () => api("/api/fix", { method: "POST" }), $("#btn-fix-stop"));
$("#btn-fail-list").addEventListener("click", async () => {
  const el = $("#fail-list");
  if (!el.hidden) { el.hidden = true; return; }
  try {
    const { failures } = await api("/api/failures");
    el.textContent = failures.length
      ? failures.map((f) => `scene ${f.scene_id}  [${f.mode}/${f.hwaccel || "off"}/${f.pipeline}]  ${f.path}\n    ${f.error}`).join("\n\n")
      : "(none)";
    el.hidden = false;
  } catch (e) { toast(e.message, true); }
});
$("#btn-fail-clean")?.addEventListener("click", async () => {
  try {
    const r = await api("/api/failures/reconcile", { method: "POST" });
    const why = Object.entries(r.reasons).filter(([, n]) => n).map(([k, n]) => `${n} ${{ deleted: "deleted from Stash",
      embedded: "embedded since", replaced: "file replaced", no_file: "no file in Stash", gone: "file gone" }[k]}`).join(", ");
    toast(r.dropped ? `Cleared ${r.dropped} ${r.dropped === 1 ? "entry" : "entries"}: ${why} · ${r.left} still failing` : `Nothing to clear · ${r.left} still failing`);
    refreshDashboard();
    if (!$("#fail-list").hidden) { $("#fail-list").hidden = true; $("#btn-fail-list").click(); }
  } catch (e) { toast(e.message, true); }
});
// Activity → Maintenance: zips and empty folders under /data, cleaned on each Sync
async function loadCleanup(action) {
  const el = $("#cleanup-status"); if (!el) return;
  let c;
  try { c = await api("/api/library/cleanup" + (action ? "?action=" + action : ""), action ? { method: "POST" } : undefined); }
  catch (e) { el.textContent = e.message; return; }
  const L = c.last;
  const what = (x) => `${x.folders.toLocaleString()} empty folder${x.folders === 1 ? "" : "s"} · ${x.zips.toLocaleString()} zip${x.zips === 1 ? "" : "s"}${x.bytes ? " · " + fmtBytes(x.bytes) : ""}`;
  let html = "";
  if (!c.on) html = `Off. <button class="btn sm" data-cl="on">Turn on</button>`;
  else if (!L) html = `Runs at the end of each Sync in <code>${esc(c.root)}</code>. <button class="btn sm" data-cl="preview">Check now</button>`;
  else if (L.skipped) html = `<span class="warn">⚠ ${esc(L.skipped)}</span> <button class="btn sm" data-cl="preview">Check again</button>`;
  else if (L.applied) html = `Last cleanup removed ${what(L)}${L.errors.length ? ` · <span class="warn">${L.errors.length} couldn't be removed</span>` : ""}. <button class="btn sm ghost" data-cl="run">Clean up now</button>`;
  else if (!L.zips && !L.folders) html = `Nothing to clean in <code>${esc(c.root)}</code>.`;
  else {
    const sample = L.sample.slice(0, 8).map((x) => `<div class="faint">${x.kind === "zip" ? "🗜" : "📁"} ${esc(x.path)}</div>`).join("");
    html = `Found ${what(L)}${c.approved ? "" : " — first time, so nothing was deleted yet"}.${sample}
      ${c.approved ? `<button class="btn sm" data-cl="run">Clean up now</button>` : `<button class="btn pri sm" data-cl="approve">Approve &amp; delete — then automatic on every Sync</button>`}`;
  }
  if (c.on) html += ` <button class="btn sm ghost" data-cl="off" title="Stop cleaning up on Sync">Turn off</button>`;
  el.innerHTML = html;
  el.querySelectorAll("[data-cl]").forEach((b) => b.onclick = () => {
    if (b.dataset.cl === "approve" && !confirm(`Delete ${what(L)} under ${c.root}?\n\nZip files and empty folders are removed for good. After this, every Sync cleans up automatically (turn it off here any time).`)) return;
    loadCleanup(b.dataset.cl);
  });
}
// Same-file copies: NOT the Duplicates tool — one scene, the same file twice.
async function loadCopies(action) {
  const el = $("#copies-status"); if (!el) return;
  let c;
  try { c = await api("/api/library/copies" + (action ? "?action=" + action : ""), action ? { method: "POST" } : undefined); }
  catch (e) { el.textContent = e.message; return; }
  const L = c.last;
  const link = (id, t) => c.stash ? `<a href="${esc(c.stash)}/scenes/${esc(id)}" target="_blank" rel="noopener">${esc(t)}</a>` : esc(t);
  const what = (n, b) => `${n.toLocaleString()} extra file${n === 1 ? "" : "s"}${b ? " · " + fmtBytes(b) : ""}`;
  const fold = (title, rows) => rows.length ? `<details class="cp-more"><summary>${title} (${rows.length.toLocaleString()})</summary>${rows.join("")}</details>` : "";
  const plans = (L?.plans || []).slice(0, 40).map((p) => `<div class="cp-plan">
      <div>${link(p.scene_id, p.title || "Scene " + p.scene_id)} <span class="faint">· ${esc(p.why)}</span></div>
      <div class="cp-keep">✓ keep ${esc(p.keep.path)}</div>
      ${p.delete.map((d) => `<div class="cp-drop">✕ ${esc(d.path)}</div>`).join("")}</div>`);
  const looks = (L?.needs_look || []).map((n) => `<div class="cp-plan"><div>${link(n.scene_id, n.title || "Scene " + n.scene_id)} <span class="faint">· ${esc(n.reason)}</span></div>${n.files.map((f) => `<div class="faint">${esc(f)}</div>`).join("")}</div>`);
  const vers = (L?.versions || []).map((v) => `<div class="cp-plan"><div>${link(v.scene_id, v.title || "Scene " + v.scene_id)} <span class="faint">· different sizes, kept both</span></div>${v.files.map((f) => `<div class="faint">${esc(f.path)} · ${fmtBytes(f.size)}</div>`).join("")}</div>`);
  const extras = fold("Same size, can't prove identical — your call", looks) + fold("Different versions — your call", vers);
  let html = "";
  if (!c.on) html = `Off. <button class="btn sm" data-cp="on">Turn on</button>`;
  else if (!L) html = `Runs at the end of each Sync and Ingest. <button class="btn sm" data-cp="preview">Check now</button>`;
  else if (L.applied) html = `Last run removed ${what(L.removed, L.freed)}${L.method === "direct" ? " (deleted on disk — Stash drops them on its next scan)" : ""}${L.errors.length ? ` · <span class="warn">${L.errors.length} scene${L.errors.length === 1 ? "" : "s"} couldn't be cleaned: ${esc(L.errors[0].error)}</span>` : ""}. <button class="btn sm ghost" data-cp="run">Check now</button>${extras}`;
  else if (!L.files) html = `No identical copies found. <button class="btn sm ghost" data-cp="preview">Check again</button>${extras}`;
  else html = `Found ${what(L.files, L.bytes)} across ${L.plans.length.toLocaleString()} scene${L.plans.length === 1 ? "" : "s"}${c.approved ? "" : " — first time, so nothing was deleted yet"}.
      ${c.approved ? `<button class="btn sm" data-cp="run">Remove now</button>` : `<button class="btn pri sm" data-cp="approve">Approve &amp; remove — then automatic on every Sync / Ingest</button>`}
      <div class="cp-list">${plans.join("")}${L.plans.length > 40 ? `<div class="faint">…and ${(L.plans.length - 40).toLocaleString()} more scenes</div>` : ""}</div>${extras}`;
  if (c.on && L?.vault?.length) html += `<div class="cp-list"><div><b>${plural(L.vault.length, "scene")} in the vault ${L.vault.length > 1 ? "have" : "has"} extra copies too.</b> Left alone until you say so. <button class="btn sm" data-cp="vault">Remove those too…</button></div>${L.vault.map((v) => `<div class="cp-plan"><div>${link(v.scene_id, v.title || "Scene " + v.scene_id)}</div>${v.paths.map((p) => `<div class="cp-drop">✕ ${esc(p)}</div>`).join("")}</div>`).join("")}</div>`;
  if (c.on) html += ` <button class="btn sm ghost" data-cp="off" title="Stop removing copies on Sync / Ingest">Turn off</button>`;
  el.innerHTML = html;
  el.querySelectorAll("[data-cp]").forEach((b) => b.onclick = () => {
    if (b.dataset.cp === "vault" && !confirm(`These are in the vault:\n\n${L.vault.map((v) => "  · " + (v.title || "Scene " + v.scene_id)).join("\n")}\n\nDelete their extra, identical files? The scenes and one file each stay.`)) return;
    if (b.dataset.cp === "approve" && !confirm(`Delete ${what(L.files, L.bytes)} from disk?\n\nOnly files with the exact same size and content hash as a file the scene keeps. Scenes, grades, markers and tags stay. After this, every Sync and Ingest does it automatically (turn it off here any time).`)) return;
    b.disabled = true;
    loadCopies(b.dataset.cp);
  });
}
wireJob($("#btn-score"), $("#score-status"), $("#score-log"), () => {
  const tag = $("#score-tag").value.trim();
  const write = $("#score-write").checked;
  if (write && !confirm("Write markers to Stash for every scene the model scores above the threshold?\n\nThis creates markers from the model's output across your library, under your marker tag. Untick 'write' for a dry run first.")) return Promise.reject(new Error("Not started"));
  const qs = new URLSearchParams();
  if (tag) qs.set("tag", tag);
  if (write) qs.set("write", "true");
  if (defaultsLoaded && !$("#score-adv").hidden) {
    if ($("#adv-high").value !== "") qs.set("high", $("#adv-high").value);
    if ($("#adv-low").value !== "") qs.set("low", $("#adv-low").value);
    if ($("#adv-maxdur").value !== "") qs.set("max_duration", $("#adv-maxdur").value);
    qs.set("reduce", $("#adv-reduce").value);
    qs.set("normalize", $("#adv-normalize").value);
  }
  return api("/api/score?" + qs, { method: "POST" });
}, $("#btn-score-stop"));
wireJob($("#btn-playlist"), $("#playlist-status"), $("#playlist-log"), () => {
  const tag = $("#board-tag").value.trim();
  return api("/api/playlist" + (tag ? "?tag=" + encodeURIComponent(tag) : ""), { method: "POST" });
});
wireJob($("#btn-reel"), $("#reel-status"), $("#reel-log"), () => {
  const tag = $("#board-tag").value.trim();
  const all = $("#reel-all")?.checked;
  if (all && !confirm("Export EVERY saved moment under this tag into one video? With a large library this can be many GB and take a while.\n\nCancel to export just the 300 most recent instead.")) {
    return Promise.reject(new Error("Export cancelled"));
  }
  const qs = new URLSearchParams();
  if (tag) qs.set("tag", tag);
  if (all) qs.set("limit", "0");   // 0 = all; omitted = server default cap (300)
  const q = qs.toString();
  return api("/api/reel" + (q ? "?" + q : ""), { method: "POST" });
}, $("#btn-reel-stop"));
async function refreshReels() {
  try {
    const { reels } = await api("/api/reels");
    $("#reels").innerHTML = reels.length
      ? "<div class='dim' style='margin:8px 0 4px'>Exported videos</div>" + reels.map((r) =>
          `<a class="reel-item" href="/api/reel/download?name=${encodeURIComponent(r.name)}" download>
             ⬇ ${esc(r.name)} <span class="dim">${(r.bytes / 1e6).toFixed(0)} MB</span></a>`).join("")
      : "";
  } catch {}
}
refreshReels();

// --- explore / search -------------------------------------------------------
function stars(rating100) {
  const filled = Math.round((rating100 || 0) / 20);
  let s = "";
  for (let i = 1; i <= 5; i++)
    s += `<span class="star ${i <= filled ? "on" : ""}" data-r="${i * 20}">★</span>`;
  return s;
}

// --- tiers: the O-count is a GRADE above 5★, not an event count --------------
// Mirrors peaks/tiers.py (tier_of) — keep the two in sync.
const TIER_ORDER = ["unreviewed", "anomaly", "exceptionnelle", "legendaire", "merveilleuse", "rejected"];
let TIER_NAMES = {
  unreviewed: "Unreviewed", rejected: "Rejected", anomaly: "Anomaly",
  merveilleuse: "Merveilleuse", exceptionnelle: "Exceptionnelle", legendaire: "Légendaire",
};
const GRADES = ["reject", "exceptionnelle", "legendaire", "merveilleuse"];   // keys 1–n, worst → best
// retired tiers (peaks/tiers.py): gone from every list, their O-count reads as an anomaly.
// A draining tier still shows, and its Catalogue view becomes "Drain <tier>".
let RETIRED = new Set(), DRAINING = new Set();
const liveTier = (t) => !RETIRED.has(t);
// what each grade means — one line each, shown on the grade buttons and the drain view
const GRADE_HELP = {
  merveilleuse: "The very top shelf: the few that even your Légendaires don't match.",
  legendaire: "The vault: you'd go looking for it, and re-download it tonight if it were lost.",
  exceptionnelle: "The rotation: a solid keeper you're glad to see come up, but replaceable.",
  reject: "Would you notice it gone in a year? If not, let it go.",
};
function tierOf(rating100, o, vr = false) {
  const r = +rating100 || 0;
  if (r <= 0) return "unreviewed";
  if (r <= 20) return "rejected";
  if (vr) return r === 100 ? "legendaire" : r === 80 ? "exceptionnelle" : r <= 60 ? "unreviewed" : "anomaly";   // VR: stars only
  if (r < 100) return "unreviewed";
  const t = ({ 17: "exceptionnelle", 18: "legendaire", 19: "merveilleuse" })[+o || 0] || "anomaly";
  return RETIRED.has(t) ? "anomaly" : t;
}
// VR quality check: the file's real detail and bitrate, and its studio's years, against
// your VR keepers — the smell test you'd otherwise need the headset for (only a suggestion)
const VRQ_LABEL = { meets: "Meets your VR bar", borderline: "VR: borderline", below: "Below your VR bar",
  unmeasured: "VR quality: not checked yet" };
// the VR grade model: what it still needs, or how sure it is — shown where a VR scene has no suggestion
function vrModelLine() {
  const st = cat.vrModel; if (!st || !st.report) return "";
  const r = st.report;
  if (r.trained) return `<div class="vrq faint">VR model: ${Math.round(100 * r.accuracy)}% right on VR it didn't learn from (a guess would get ${Math.round(100 * r.baseline)}%) · uses ${esc(r.uses.replace(/\+/g, " + "))}</div>`;
  const need = Object.entries(r.needs || {}).map(([c, n]) => `${n} more ${c === "reject" ? "rejects" : esc(TIER_NAMES[c] || c)}`).join(", ");
  return `<div class="vrq faint">VR model: needs ${need} before it suggests grades</div>`;
}
function vrqHTML(v, all = false) {
  if (!v) return "";
  const why = all ? v.reasons.map(esc).join(" · ") : esc(v.reasons[0] || "");
  return `<div class="vrq vrq-${v.verdict}" title="${esc(v.reasons.join("\n"))}"><b>${VRQ_LABEL[v.verdict] || v.verdict}</b>${why ? " · " + why : ""}</div>`;
}
// VR is graded on its stars alone: no Merveilleuse, no O-count, no tier tag
const VR_GRADE_OK = new Set(["exceptionnelle", "legendaire", "reject", "reject-nl"]);
const VR_GRADE_DESC = { legendaire: "5★ · organized", exceptionnelle: "4★ · organized" };
function vrGradeRefused(row, grade) {
  if (!row || !row.vr || VR_GRADE_OK.has(grade)) return false;
  toast(`VR scenes are graded ${TIER_NAMES.exceptionnelle} (4★) or ${TIER_NAMES.legendaire} (5★)`, true);
  return true;
}
function gradeName(g) { return g === "reject" ? "Reject (1★)" : g === NO_LEARN ? "Reject, don't learn" : TIER_NAMES[g]; }
// "Reject, don't learn": 1★ like any reject, but Peaks learns nothing from it — for
// reasons Peaks can't see. Its own button and key (N) everywhere you grade.
const NO_LEARN = "reject-nl";
const NO_LEARN_TIP = "Reject (1★) for your own reasons — Peaks won't learn from it: not in grading, performer or studio records, or your taste (N)";
// a retired tier has no name or tag to set (its inputs stay, so Save keeps their values)
function hideRetiredFields() {
  document.querySelectorAll("#tier-names [data-k], #tier-tags [data-k]").forEach((i) => { i.closest("label").hidden = RETIRED.has(i.dataset.k); });
}
const gradeKey = (k) => k >= "1" && k <= String(GRADES.length);
function applyTierState(st) {
  if (!st) return;
  const before = [...RETIRED].join(), drainBefore = [...DRAINING].join();
  RETIRED = new Set(st.retired || []); DRAINING = new Set(st.draining || []);
  const prune = (arr) => { for (let i = arr.length - 1; i >= 0; i--) if (RETIRED.has(Array.isArray(arr[i]) ? arr[i][0] : arr[i])) arr.splice(i, 1); };
  [TIER_ORDER, GRADES, CAT_CHIPS, PF_TIERS, PR_TIERS, RV_GRADES].forEach(prune);
  // everything that counts grades follows: columns, key hints, the Settings fields
  document.documentElement.style.setProperty("--grades", GRADES.length);
  document.documentElement.classList.toggle("g3", GRADES.length === 3);
  document.querySelectorAll(".gk-n").forEach((el) => { el.textContent = GRADES.length; });
  hideRetiredFields();
  // the drain view exists only while a tier drains
  const di = CAT_VIEWS.findIndex((v) => v[0] === "drain");
  if (di >= 0 && !DRAINING.size) CAT_VIEWS.splice(di, 1);
  const dv = CAT_VIEWS.find((v) => v[0] === "drain");
  if (dv) {
    const n = [...DRAINING].map((t) => TIER_NAMES[t]).join(" + ");
    dv[1] = `Drain ${n}`;
    dv[2] = `Every ${n} scene left, with the tier it looks most like — the surest first, so agreeing ones can be bulk-graded. ${n} retires on its own when this is empty.`;
  }
  const note = st.retired_note;
  if (note && note.at) {
    let seen = 0; try { seen = +localStorage.getItem("peaks_retired_seen") || 0; } catch { /* ok */ }
    if (note.at > seen) {
      toast(`${note.tiers.map((t) => TIER_NAMES[t]).join(" + ")} is empty — retired. Grade keys are now 1–${GRADES.length}.`);
      try { localStorage.setItem("peaks_retired_seen", String(note.at)); } catch { /* ok */ }
    }
  }
  if (before !== [...RETIRED].join() || drainBefore !== [...DRAINING].join()) {
    if (typeof renderCatChips === "function") try { renderCatChips(); } catch { /* not built yet */ }
  }
}
function tierBadge(rating100, o, { showUnreviewed = false, vr = false } = {}) {
  const t = tierOf(rating100, o, vr);
  const vrChip = vr ? '<span class="vr-chip" title="VR — graded on its stars: 4★ Exceptionnelle, 5★ Légendaire">VR</span>' : "";
  if (t === "unreviewed" && !showUnreviewed) return vrChip;
  const stars = rating100 == null ? "unrated" : Math.round(rating100 / 20) + "★";
  return `<span class="tier tier-${t}" title="${esc(TIER_NAMES[t])} · ${stars}${vr ? "" : ` · O ${o ?? 0}`}">${esc(TIER_NAMES[t])}</span>${vrChip ? " " + vrChip : ""}`;
}
// asked first thing: a retired tier must be gone before the first grade buttons are drawn
const tierReady = Promise.race([api("/api/tiers/state").then(applyTierState).catch(() => {}), new Promise((r) => setTimeout(r, 2000))]);
loadTierNames();   // fetches the saved names + fills the Settings panel

// a performer's graded keepers, best tier first, e.g. "3 Légendaire · 5 Exceptionnelle"
function tierTally(tiers, { compact = false } = {}) {
  const parts = ["merveilleuse", "legendaire", "exceptionnelle"]
    .filter((t) => (tiers || {})[t])
    .map((t) => compact
      ? `<span class="tier tier-${t}" title="${esc(TIER_NAMES[t])}">${tiers[t]}</span>`
      : `${tiers[t]} ${esc(TIER_NAMES[t])}`);
  return parts.join(compact ? " " : " · ");
}

// grade undo stack, shared by the Catalogue and the viewer's grade menu
const gradeUndo = [];
// --- the image lane: covers, moment thumbnails and performer photos load at most 3
// at a time, those on screen first. A browser opens only 6 connections to a server;
// on a busy machine a page of thumbnails would take them all, and the Catalogue's list
// and your grades would wait in the browser behind them. Images say data-lsrc="…".
const imgLane = { q: [], active: 0, max: 3, io: null };
function lanePump() {
  while (imgLane.active < imgLane.max && imgLane.q.length) {
    const job = imgLane.q.shift();
    if (job.img && (!job.img.isConnected || !job.img.dataset.lsrc)) continue;     // gone, or already loaded
    imgLane.active++;
    const done = () => { imgLane.active--; lanePump(); };
    if (job.img) {
      const im = job.img, url = im.dataset.lsrc;
      delete im.dataset.lsrc;
      im.addEventListener("load", done, { once: true });
      im.addEventListener("error", done, { once: true });
      im.src = url;
    } else {
      const im = new Image();
      im.onload = im.onerror = done;
      im.src = job.url;
    }
  }
}
function laneWant(img) {
  if (!img.dataset.lsrc || imgLane.q.some((j) => j.img === img)) return;
  if (imgLane.io) imgLane.io.unobserve(img);
  imgLane.q.unshift({ img });                // just came into view: before the ones further away
  lanePump();
}
function lanePrefetch(url, warm = false) { imgLane.q.push({ url, warm }); lanePump(); }     // warming the cache: last in line
function laneWatch(root) {
  const imgs = root.matches?.("img[data-lsrc]") ? [root] : [...(root.querySelectorAll?.("img[data-lsrc]") || [])];
  for (const im of imgs) {
    if (!imgLane.io) { im.src = im.dataset.lsrc; delete im.dataset.lsrc; continue; }    // no observer: plain loading
    imgLane.io.observe(im);
  }
}
if ("IntersectionObserver" in window) {
  imgLane.io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting) laneWant(e.target);
      else imgLane.q = imgLane.q.filter((j) => j.img !== e.target);   // scrolled past before it loaded: not fetched
    }
  }, { rootMargin: "400px 0px" });
}
new MutationObserver((muts) => {
  for (const m of muts) {
    for (const n of m.addedNodes) if (n.nodeType === 1) laneWatch(n);
    if (m.type === "attributes" && m.target.dataset?.lsrc) laneWatch(m.target);
  }
}).observe(document.documentElement, { childList: true, subtree: true, attributes: true, attributeFilter: ["data-lsrc"] });
document.addEventListener("DOMContentLoaded", () => laneWatch(document));

// --- grades never make you wait: the screen moves on at once, and grades go to
// Stash behind it, one at a time, in the order you gave them ------------------------
const GRADE_RO = { legendaire: [100, 18], exceptionnelle: [100, 17], merveilleuse: [100, 19] };
function gradeGuess(grade, vr = false) {     // what the row will say once Stash has it
  if (grade === "reject" || grade === NO_LEARN) return { rating100: 20, tier: "rejected", no_learn: grade === NO_LEARN };
  if (vr) return { rating100: grade === "legendaire" ? 100 : 80, tier: grade, organized: true, no_learn: false };
  const [rating100, o_counter] = GRADE_RO[grade] || [100, 0];
  return { rating100, o_counter, tier: grade, organized: true, no_learn: false };
}
const gradeQ = { chain: Promise.resolve(), n: 0 };
function queueGrade(sid, grade, undoKey, opts) {
  catNoteGone(sid);                            // it may leave the loaded list: the next page starts earlier
  gradeQ.n++; gradeQNote();
  const p = gradeQ.chain.then(() => applyGrade(sid, grade, undoKey, opts));
  gradeQ.chain = p.catch(() => {}).finally(() => { gradeQ.n--; gradeQNote(); });
  return p;
}
async function gradesSaved() {               // undo needs Stash's answer for the grade it undoes
  if (!gradeQ.n) return;
  toast("Saving your last grade first…");
  await gradeQ.chain;
}
function gradeQNote() {
  let el = document.getElementById("grade-q");
  if (!el && document.body) { el = document.createElement("div"); el.id = "grade-q"; document.body.appendChild(el); }
  if (!el) return;
  el.hidden = !gradeQ.n;
  el.textContent = gradeQ.n ? `saving ${gradeQ.n} grade${gradeQ.n > 1 ? "s" : ""} to Stash…` : "";
}
async function applyGrade(sid, grade, undoKey = "Z", { settle = false } = {}) {
  const nl = grade === NO_LEARN;
  const r = await api("/api/catalogue/grade", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scene_id: String(sid), grade: nl ? "reject" : grade, no_learn: nl, settle }),
  });
  const entry = { sid: String(sid), prev: r.previous, grade, settled: !!r.settled, rulingPrev: r.ruling_prev || null };
  gradeUndo.push(entry); if (gradeUndo.length > 200) gradeUndo.shift();
  if (grade === "merveilleuse") tipShow(String(sid), r.scene?.title, undoKey);       // (says it's saved, too)
  else { tipHide(sid); toast(gradeName(grade) + (undoKey ? ` — ${undoKey} to undo` : "")); }
  if (r.in_ingest) {                       // still in the running ingest: once the reject sticks, it's dropped
    setTimeout(() => { if (gradeUndo.includes(entry)) toast(`${gradeName(grade)} — dropped from the running ingest (not embedded)`); }, 5500);
  }
  return r.scene;
}
// "Keep as is": answer a suggestion at the current tier — nothing changes in Stash;
// the scene leaves the suggestion lists until there's new evidence
async function keepAsIs(sid, undoKey = "Z") {
  const r = await api(`/api/catalogue/keep?scene_id=${encodeURIComponent(sid)}`, { method: "POST" });
  gradeUndo.push({ sid: String(sid), keep: true });
  toast(`Kept as ${gradeName(r.scene.tier === "rejected" ? "reject" : r.scene.tier)} — won't be suggested again without new evidence · ${undoKey} to undo`);
  return r.scene;
}
async function undoGrade() {
  await gradesSaved();                       // a grade still on its way: undo that one, once Stash has it
  const u = gradeUndo.pop();
  if (!u) { toast("nothing to undo"); return null; }
  if (u.bulk) return undoBulkGrade(u);
  if (u.keep) {
    try {
      const r = await api(`/api/catalogue/keep?scene_id=${encodeURIComponent(u.sid)}&undo=true`, { method: "POST" });
      toast("Undone — it can be suggested again"); return r.scene;
    } catch (e) { gradeUndo.push(u); toast(e.message, true); return null; }
  }
  try {
    const r = await api("/api/catalogue/restore", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scene_id: u.sid, ...u.prev }),
    });
    if (u.settled) await api(`/api/settle/rule/${encodeURIComponent(u.sid)}`, {     // an earlier "Keep mine" comes back
      method: "DELETE", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ restore: u.rulingPrev }),
    }).catch(() => {});
    tipHide(u.sid);
    toast(`Undone (${gradeName(u.grade)})${u.settled ? " — Settle will ask again" : ""}`);
    return r.scene;
  } catch (e) { gradeUndo.push(u); toast(e.message, true); return null; }
}
// a whole bulk grade is one undo step; restored scene by scene server-side
async function undoBulkGrade(u) {
  try {
    const job = await api("/api/catalogue/restore-bulk", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items: u.items }),
    });
    const j = await waitJob(job.id, (x) => {
      const p = x.progress || {};
      toast(`Undoing ${p.done ?? 0}/${p.total ?? u.items.length}…`);
    });
    if (j.status === "error") throw new Error(j.error);
    toast(`Undone: ${plural(j.result.restored, "scene")} back to how they were`);
    return { bulk: true, ids: u.items.map((x) => x.scene_id) };
  } catch (e) { gradeUndo.push(u); toast(e.message, true); return null; }
}
let lastHits = [];
function renderHits(hits, container, previewMax, from = 0) {          // `from`: only add the ones after that many
  const g = container || $("#results");
  lastHits = hits || [];   // the FULL set (save/push use this)
  const playable = lastHits.some((h) => h.scene_id && h.stream);
  $("#btn-board-search").disabled = !playable;
  $("#btn-save-collection").disabled = !playable;
  if (!lastHits.length) { g.innerHTML = '<p class="dim">No results.</p>'; return; }
  // render only a preview slice when asked (search can return thousands)
  const shown = (previewMax && lastHits.length > previewMax) ? lastHits.slice(0, previewMax) : lastHits;
  const find = g.id === "results", px = find ? fdPx() : 0;
  const html = shown.slice(from).map((h) => {
    const perf = (h.performers || []).slice(0, 3).join(", ");
    const sub = [h.studio, perf].filter(Boolean).join(" · ") || `scene ${h.scene_id ?? "?"}`;
    const title = h.title || `scene ${h.scene_id ?? "?"}`;
    const sid = h.scene_id ?? "";
    return `<div class="tile" data-sid="${sid}">
      <div class="thumbwrap">
        <img data-lsrc="${h.thumb}${px ? `&size=${px}` : ""}" ${px ? `data-px="${px}"` : ""} alt="" onerror="this.style.opacity=.15" />
        ${g.id === "foryou-results" ? tasteChip(h.score)
          : `<span class="score" data-score="${h.score}" title="How closely this frame matches">${(h.score * 100).toFixed(0)}%</span>`}
        <span class="t">${fmt(h.time)}</span>
      </div>
      ${find && h.side ? fdRow : ""}
      <div class="meta">
        <div class="title" title="${esc(title)}">${esc(title)}</div>
        <div class="sub" title="${esc(sub)}">${esc(sub)}</div>
        <div class="edit">
          <span class="rating" title="rating">${stars(h.rating100)}</span>
          <span class="ospacer"></span>
          ${tierBadge(h.rating100, h.o_counter, { vr: h.vr })}
          <button class="orgbtn ${h.organized ? "on" : ""}" title="organized">✓</button>
        </div>
      </div>
      <div class="actions">
        <button class="thumb up" title="Add to my taste (trains your model)">👍</button>
        <button class="thumb down" title="Not my taste">👎</button>
        <button data-key="${h.key}" data-t="${h.time}">Find similar</button>
        ${find ? fdInBtns(h) : ""}
        <button class="apex-btn" title="Save moment — Stash marker + adds to your taste">★ Save</button>
        ${h.stream ? `<button class="play-btn">Play ▸</button>` : ""}
      </div>
    </div>`;
  }).join("");
  if (from) g.insertAdjacentHTML("beforeend", html); else g.innerHTML = html;
  g.querySelectorAll(".tile").forEach((tile, i) => {
    if (i < from) return;
    wireTileEdits(tile);
    const h = lastHits[i];
    const open = () => openViewerAt(i);
    if (tile.querySelector(".cxf")) { tile.fdh = h; fdPaint(tile); }
    tile.querySelector("button[data-key]")?.addEventListener("click", () => similar(h.key, h.time, h));
    tile.querySelector("[data-in-scene]")?.addEventListener("click", () => within(h));
    tile.querySelector("[data-in-perf]")?.addEventListener("click", (e) => withinWho(e.currentTarget, h));
    tile.querySelector(".play-btn")?.addEventListener("click", open);
    tile.querySelector(".thumbwrap")?.addEventListener("click", open);
    tile.querySelector(".thumb.up")?.addEventListener("click", (e) => thumb(h.key, h.time, 1, h.scene_id, e.currentTarget));
    tile.querySelector(".thumb.down")?.addEventListener("click", (e) => thumb(h.key, h.time, 0, h.scene_id, e.currentTarget));
    tile.querySelector(".apex-btn")?.addEventListener("click", (e) => { saveMoment(h.scene_id, h.time); e.currentTarget.classList.add("flash"); });
  });
}

// --- taste: explicit thumbs → trained preference ranking -------------------
async function thumb(key, time, label, sceneId, btn) {
  if (btn) { btn.classList.add("flash"); setTimeout(() => btn.classList.remove("flash"), 600); }
  try {
    const qs = new URLSearchParams(pparam({ key, t: (+time).toFixed(2), label }));
    if (sceneId) qs.set("scene_id", sceneId);
    const c = await api("/api/label?" + qs, { method: "POST" });
    toast(label ? "👍 More like this — noted" : "👎 Less like this — noted");
    updateTasteUI(c);
  } catch (e) { toast(e.message, true); }
}
function updateTasteUI(c) {
  if (c && c.positive != null) $("#btn-train").textContent = `Train (${c.positive + c.negative})`;
}
$("#btn-train").addEventListener("click", async () => {
  const btn = $("#btn-train"); btn.disabled = true;
  try {
    const s = await api("/api/train?" + new URLSearchParams(pparam()), { method: "POST" });
    toast(trainSummary(s)); loadTasteQuality();
  } catch (e) { toast(e.message, true); }
  btn.disabled = false;
});
(async () => { try { updateTasteUI(await api("/api/labels")); } catch {} })();

async function patchScene(sid, body) {
  return api(`/api/scene/${sid}`, {
    method: "PATCH", headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
}
// editable rating/O/organized, shared by result tiles and the scene viewer
function wireStars(sid, root) {
  root.querySelectorAll(".star").forEach((s) =>
    s.addEventListener("click", async () => {
      try {
        const m = await patchScene(sid, { rating100: +s.dataset.r });
        const rt = root.querySelector(".rating");
        if (rt) { rt.innerHTML = stars(m.rating100); wireStars(sid, root); }
        toast("rating saved");
      } catch (e) { toast(e.message, true); }
    }));
}
function wireSceneEdits(sid, root) {
  if (!sid) return;
  wireStars(sid, root);
  const org = root.querySelector(".orgbtn");
  if (org) org.addEventListener("click", async () => {
    try {
      const m = await patchScene(sid, { organized: !org.classList.contains("on") });
      org.classList.toggle("on", !!m.organized); toast("organized " + (m.organized ? "on" : "off"));
    } catch (e) { toast(e.message, true); }
  });
}
function wireTileEdits(tile) { wireSceneEdits(tile.dataset.sid, tile); }

let currentContext = {}; // what produced the current hits → drives the heatmap
const PREVIEW_MAX = 300; // tiles rendered; the full set still lives in lastHits
const tasteOn = () => ($("#taste-toggle").checked ? "&taste=true" : "");
let searchResults = [];  // the full ranked pool from the last search
// peak-level matching: savedPeakPool = the Dashboard default; wholePeakOverride =
// the inline Explore compare toggle (null → follow the saved default).
let savedPeakPool = false, wholePeakOverride = null;
const effectivePeak = () => (wholePeakOverride === null ? savedPeakPool : wholePeakOverride);
// the Explore "search options" — per-scene cap, negation (match % is a display filter)
function searchParams() {
  const per = $("#s-per-scene") ? (parseInt($("#s-per-scene").value, 10) || 0) : 3;
  const neg = $("#s-neg") ? (parseFloat($("#s-neg").value) || 0) : 0.5;
  return { min: matchMin(), per, neg };
}
function searchQuery() {
  const { per, neg } = searchParams();
  let q = `&per_scene=${per}&neg_weight=${neg}&enrich=${PREVIEW_MAX}&top_k=1000` + tasteOn();
  if (currentContext.kind === "frame") q += "&whole_peak=" + (effectivePeak() ? "true" : "false");
  return q;
}
// the match-% slider is the SAME number printed on the tiles; it live-hides weaker ones
const matchMin = () => parseFloat($("#match-min")?.value) || 0;
function onSearchResults(items, ordered = false) {
  searchResults = (items || []).slice(); if (!ordered) searchResults.sort((a, b) => b.score - a.score);
  fdSize();
  const bar = $("#results-bar");
  const sl = $("#match-min");
  if (!searchResults.length) { if (bar) bar.hidden = true; $("#fd-next").hidden = true; renderHits([]); return; }
  const scores = searchResults.map((h) => h.score);
  const lo = Math.floor(Math.min(...scores) * 100) / 100;
  const hi = Math.ceil(Math.max(...scores) * 100) / 100;
  sl.min = lo; sl.max = hi; sl.step = 0.01; sl.value = lo;   // start showing everything
  if (bar) bar.hidden = false;
  // the "whole peak" compare toggle only applies to similar-moment (frame) results
  const pw = $("#rb-peak-wrap"), pc = $("#rb-peak");
  if (pw) pw.hidden = currentContext.kind !== "frame" || fdIn();
  if (pc) pc.checked = effectivePeak();
  applyMatchFilter();
}
$("#rb-peak")?.addEventListener("change", (e) => {
  wholePeakOverride = e.target.checked;
  if (currentContext.kind === "frame" && currentContext.key != null) {
    fdRun(true);   // re-run the same query both ways
  }
});
function applyMatchFilter(from = 0) {
  const v = matchMin(), s = fdStep(), cx = curView === "explore" && s?.kind === "concept" ? s : null, inn = curView === "explore" && fdIn(s) ? s : null, max = ((cx || inn) && s.show) || PREVIEW_MAX;
  $("#match-min-val").textContent = `${Math.round(v * 100)}%`;
  const shown = searchResults.filter((h) => h.score >= v);
  renderHits(shown, null, max, +from || 0);   // sets lastHits to the filtered set (save/push use it)
  const el = $("#search-count"), all = cx?.found?.moments || 0, whole = shown.length === searchResults.length;
  $("#fd-swipe").hidden = !(cx?.weak && isPhone() && shown.length);
  $("#fd-order").hidden = !cx; $("#match-w").hidden = !!(inn || cx?.weak || cx?.teach || cx?.aside); $("#fd-in").hidden = inn?.kind !== "scene"; $("#results").classList.toggle("teach", !!cx?.teach);
  document.querySelectorAll("#fd-order button").forEach((b) => { const on = b.dataset.fdWeak === (cx?.aside ? "aside" : cx?.teach ? "teach" : cx?.weak ? "1" : ""); b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
  document.querySelectorAll("#fd-in button").forEach((b) => { const on = b.dataset.fdIn === inn?.order; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
  const more = $("#fd-next"), left = inn ? inn.found.more : cx && whole ? (cx.teach ? 1 : cx.weak ? cx.found.more : all - Math.min(max, shown.length)) : 0;
  more.hidden = !(left > 0 || cx?.weak); if (!more.hidden) more.innerHTML = left > 0 ? `<button class="btn" data-fd-next>${cx?.teach ? "More" : cx?.weak ? `Next ${Math.min(left, FD_WEAK)}` : `Show ${Math.min(left, PREVIEW_MAX).toLocaleString()} more`}</button>` : '<span class="faint">That\'s the last of them.</span>';
  if (inn && el) el.textContent = inn.order === "spread" ? `${plural(inn.found.moments, "frame")} from start to end` : `Showing ${shown.length.toLocaleString()} of ${plural(inn.found.moments, "frame")}`;
  else if (cx && whole && el) el.textContent = cx.teach ? `${plural(shown.length, "frame")} to answer, then the next set loads` : cx.weak ? `${plural(all, "scene")} you haven't answered. These are the least sure` : cx.aside ? `${plural(all, "moment")} the second look set aside` : `Showing ${Math.min(shown.length, max).toLocaleString()} of ${all.toLocaleString()} matches`;
  else if (el) el.textContent = `Showing ${Math.min(shown.length, max).toLocaleString()} of ${shown.length.toLocaleString()}` +
    (shown.length !== searchResults.length ? ` (of ${searchResults.length.toLocaleString()} matches)` : " matches");
}
$("#match-min")?.addEventListener("input", () => applyMatchFilter());
// --- Find: a concept's results, a search in words, and what looks like a frame, on one page. The steps
// that got you here are a trail. Yes and No go to the concept you came from, or are held for a new one:
// nothing is saved to a new concept until you name it.
const fd = { trail: [], at: -1, gen: 0, from: "", to: "", bar: "", q: Promise.resolve(),
  picks: { "": new Map((() => { try { return JSON.parse(localStorage.getItem("peaks.fdPicks")) || []; } catch { return []; } })()) } };                 // what you said, by concept ("" = the one without a name yet)
const FD_WEAK = 60;                                                      // least sure first: a page of these, so you've seen each one before you say No to the rest
const FD_HEAD = { method: "POST", headers: { "Content-Type": "application/json" } };
const fdId = (h) => `${h.key}|${(+(h.time ?? h.t)).toFixed(2)}`;
const fdSet = (to = fd.to) => (fd.picks[to] ||= new Map());
const fdOf = (label, to = fd.to) => [...fdSet(to).values()].filter((p) => p.label === label);
const fdCx = (slug = fd.to) => (slug ? cxList.find((c) => c.slug === slug) : null);
const fdVr = () => { const p = fdSet("").values().next().value; return p ? !!p.vr : cxVr; };       // a new concept is Flat or VR by its first pick
const fdSide = () => cxList.filter((c) => (c.kind || "visual") === "visual" && !!c.vr === fdVr());
const fdKeep = () => lsSet("peaks.fdPicks", [...fdSet("")]);
const fdStep = () => fd.trail[fd.at];
const fdIn = (s = fdStep()) => s?.kind === "scene" || s?.kind === "performer";      // more from one scene, or from one performer
const fdTell = (s = fdStep()) => s?.kind === "concept" && !!(s.teach || s.weak) && fd.to === s.slug;      // where Peaks asks: "Can't tell" is an answer
const fdKeys = (s) => s?.kind === "concept" || fdIn(s);
const fdSaid = (h) => { const p = fdSet().get(fdId(h)); return p ? p.label : fd.to && h.saidTo === fd.to ? h.said ?? null : null; };
const fdRow = '<div class="cxf"><button type="button" data-say="1" aria-pressed="false">Yes</button><button type="button" data-say="0" aria-pressed="false">No</button><button type="button" data-say="2" aria-pressed="false" title="Teaches nothing, and it isn\'t asked again (S)">Can\'t tell</button></div>';
function fdPaint(el) {
  const v = fdSaid(el.fdh);
  el.classList.toggle("cxf-no", v === 0 || v === 2); el.classList.toggle("said", v != null);
  el.querySelectorAll(".cxf button").forEach((b) => b.setAttribute("aria-pressed", String(v === +b.dataset.say)));
}
const fdPaintAll = () => document.querySelectorAll("#results .tile, #fd-top .fd-pin").forEach((el) => { if (el.fdh) fdPaint(el); });
function fdPut(h, label, auto = false) {
  const id = fdId(h), set = fdSet(), was = set.get(id);
  if (!fd.to && label == null) set.delete(id);
  else set.set(id, { key: h.key, t: +h.time, scene_id: h.scene_id, vr: h.side === "vr", thumb: h.thumb, label, was: was ? was.was : fd.to ? fdSaid(h) : null, ...(auto ? { auto } : {}) });
  if (!fd.to) fdKeep();
}
function fdAnswer(h, v) {                                               // the same answer again takes it back
  const c = fdCx(), vr = h.side === "vr", to = fd.to;
  if ((to ? !!c?.vr : fdSet().size ? fdVr() : vr) !== vr) return toast(`${c ? `“${c.name}”` : "Your new concept"} is for ${vr ? "flat" : "VR"} scenes, and this one is ${vr ? "VR" : "flat"}.`, true);
  const was = fdSaid(h), now = was === v ? null : v;
  fdPut(h, now); fdPaintAll(); fdBar();
  if (!to) return;
  fd.q = fd.q.then(() => cxSend(to, { key: h.key, t: h.time, scene_id: h.scene_id, rank: h.cx === to ? h.rank ?? null : null }, now, was))
    .then((r) => { const x = fdCx(to); if (!x) return; cxStood(x, r); fdTop(); cxdTop(); })
    .catch((x) => {                                                     // one at a time, in the order you gave them
      toast(`That answer wasn't saved: ${x.message}`, true);
      const p = fdSet(to).get(fdId(h)); if (p?.label === now) { p.label = was; fdPaintAll(); fdBar(); if (cxD.open && was == null) cxdBack(h); }
    });
  fdTaught();
}
// the Teach list: once a set is all answered the next one loads; a third of the way in, its pictures are got ready
const fdOpen = () => { const s = fdStep(); return s?.teach && s.items && fd.to === s.slug ? s.items.filter((h) => fdSaid(h) == null).length : -1; };
function fdTaught() {
  clearTimeout(fd.timer);
  const s = fdStep(), g = fd.gen, left = fdOpen(); if (left < 0) return;
  if (!left && !cxD.open) fd.timer = setTimeout(async () => { await fd.q; if (g === fd.gen && curView === "explore" && fdOpen() === 0) fdNext(); }, 900);
  const all = s.items.length, at = left <= Math.max(2, all / 4) ? 2 : all - left >= all / 3 ? 1 : 0;
  if (at <= s.ready) return;
  s.ready = at; s.soon ||= cxDrawNo();
  const px = cxD.open ? cxdPx() : fdPx(), draw = s.soon;
  fd.q.then(() => g === fd.gen && api(fdTeachUrl(s, draw) + "&ahead=1")).then((next) => {
    if (next && g === fd.gen) next.map((x) => `${x.thumb}&size=${px}`).filter((u) => !s.cut.has(u)).forEach((u) => { s.cut.add(u); lanePrefetch(u); });
  }).catch(() => { /* only a head start */ });
}
const fdTeachUrl = (s, draw) => `/api/concepts/${encodeURIComponent(s.slug)}/teach?n=${s.n}&fresh=1&draw=${draw}&skip=${[...s.skip].slice(-600).join(",")}`;
function fdFit() {                                                      // as many cards as fill the screen under the heading
  const w = fdWide(), n = Math.max(1, Math.floor((w + FD_GAP) / (fdCard() + FD_GAP))), sc = $("#content"), t = $("#results .tile")?.getBoundingClientRect();
  const high = (t?.height || ((w - FD_GAP * (n - 1)) / n) * 9 / 16 + 150) + FD_GAP, from = $("#results").getBoundingClientRect().top - sc.getBoundingClientRect().top + sc.scrollTop;
  return Math.max(n < 3 ? 6 : 4, Math.min(48, n * Math.max(1, Math.floor((sc.clientHeight - from) / high))));
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("#explore .cxf [data-say]"), el = b?.closest(".tile, .fd-pin");
  if (el?.fdh) fdAnswer(el.fdh, +b.dataset.say);
});
// a new trail: `from` is the concept it starts at, if any
function fdStart(step, from = "") {
  fd.trail = [step]; fd.at = 0; fd.from = fd.to = from; fdDraw();
  return ++fd.gen;
}
function fdLeave() { const s = fdStep(); if (s) s.y = $("#content").scrollTop; }
function fdPush(step) { fdLeave(); fd.trail = [...fd.trail.slice(0, fd.at + 1), step]; fd.at = fd.trail.length - 1; return fdRun(); }
function findConcept(slug) {
  const c = cxList.find((x) => x.slug === slug); if (!c) return;
  if (curView !== "explore") showView("explore");
  $("#q").value = ""; fdStart({ kind: "concept", slug, name: cxFull(c) }, slug);
  return fdRun();
}
function similar(key, t, h = null) {                                    // from a result: the trail goes on. From anywhere else: a new one
  const on = curView === "explore" && $("#viewer").hidden || (curView === "explore" && fd.trail.length > 0);
  if (curView !== "explore") setActiveView("explore");
  const step = { kind: "frame", key, t: +t, h: { ...(h || {}), key, time: +t, thumb: h?.key === key && +h.time === +t && h.thumb ? h.thumb : `/api/frame?key=${encodeURIComponent(key)}&t=${t}` } };
  if (on && fd.trail.length) return fdPush(step);
  fdStart(step); return fdRun();
}
// from a result: the rest of its scene, or its performer's other scenes. The percentages are for the concept
// you came from, or else for how alike each is to this frame
const fdWho = (h) => (h.people || []).filter((p) => p.name && !(fdStep()?.kind === "performer" && fdStep().id === p.id));
const fdInBtns = (h) => (!h.scene_id || fdStep()?.kind === "scene" ? "" : `<button class="fd-inb" data-in-scene title="More frames from this scene">This scene</button>${fdWho(h).length ? `<button class="fd-inb" data-in-perf title="${esc(fdWho(h).length > 1 ? "More from one of its performers" : `More from ${fdWho(h)[0].name}`)}">Performer</button>` : ""}`);
function within(h, who = null) {
  const step = { kind: who ? "performer" : "scene", id: who?.id, name: who?.name || "This scene", order: who ? "" : "spread", slug: fd.to || fd.from, key: h.key, t: +h.time, h };
  if (fd.trail.length) return fdPush(step);
  fdStart(step); return fdRun();
}
function withinWho(b, h) {
  const all = fdWho(h); if (all.length < 2) return void within(h, all[0]);
  const m = menuAt(b, "More from", all.map((p, i) => `<button role="menuitem" data-k="${i}">${esc(p.name)}</button>`).join(""));
  m.onclick = (e) => { const k = e.target.closest("[data-k]"); if (k) { vmenuClose(); within(h, all[+k.dataset.k]); } };
}
const fdInUrl = (s, start = 0) => `/api/search/within?key=${encodeURIComponent(s.key)}&t=${s.t}&by=${encodeURIComponent(s.slug)}&concept=${encodeURIComponent(fd.to)}&start=${start}` + (s.kind === "scene" ? `&order=${s.order}` : `&performer=${encodeURIComponent(s.id)}`);
const fdHere = (s) => s.kind === "scene" && [...document.querySelectorAll("#results .tile")].find((el) => el.fdh?.key === s.key && el.fdh.time === s.found?.at);
async function textSearch() {
  const q = $("#q").value.trim(); if (!q) return;
  const mine = cxList.filter((c) => c.trained && (c.kind || "visual") === "visual" && c.name.trim().toLowerCase() === q.toLowerCase());
  if (mine.length) return findConcept((mine.find((c) => !!c.vr === cxVr) || mine[0]).slug);       // one of yours: what it learned beats its name
  fdStart({ kind: "text", q }); return fdRun();
}
// show the step you're on. `again`: ask even if its results are still here
async function fdRun(again = false) {
  const s = fdStep(); if (!s) return false;
  const g = ++fd.gen, to = fd.to, kept = !again && s.items && (!to || s.to === to);
  currentContext = s.kind === "frame" ? { kind: "frame", key: s.key, t: s.t } : s.kind === "concept" ? { kind: "text", q: fdCx(s.slug)?.name || s.name, slug: s.slug, concept: true }
    : fdIn(s) ? (fdCx(s.slug) ? { kind: "text", q: fdCx(s.slug).name, slug: s.slug, concept: true } : { kind: "frame", key: s.key, t: s.t })
    : s.kind === "text" ? { kind: "text", q: s.q } : { kind: s.kind };
  if (s.kind === "text") $("#q").value = s.q;
  fdDraw(); clearTimeout(fd.timer);
  if (!kept) {
    if (s.kind === "concept" && !s.on) { s.show = 0; s.skip = new Set(); s.soon = 0; s.n = s.teach ? cxD.open ? 12 : fdFit() : 0; }
    s.err = "";
    $("#fd-next").hidden = true;
    if (!again) { $("#results-bar").hidden = true; $("#results").innerHTML = `<p class="dim">${s.kind === "text" ? "Searching…" : s.teach ? "Finding frames to ask you about…" : s.kind === "concept" ? "Finding its moments…" : fdIn(s) ? "Getting the frames…" : "Finding similar moments…"}</p>`; $("#content").scrollTo(0, 0); }
    const as = to ? `&concept=${encodeURIComponent(to)}` : "";
    const weak = s.weak ? `&weakest=true&skip=${[...s.skip].slice(-600).join(",")}` : s.aside ? "&aside=true" : "";
    if (s.kind === "concept") fdCloser(s);
    try {
      await fd.q;                                                       // your last answers count
      const d = s.kind === "frame" ? await api(`/api/search/similar?find=true&key=${encodeURIComponent(s.key)}&t=${s.t}${as}` + searchQuery())
        : fdIn(s) ? await api(fdInUrl(s))
        : s.teach ? { items: await api(fdTeachUrl(s, s.soon || cxDrawNo()) + "&cards=1"), found: { why: CX_NONE } }
        : s.kind === "concept" ? await api(`/api/search/text?q=${encodeURIComponent(s.name)}&concept=${encodeURIComponent(s.slug)}` + (s.weak ? searchQuery().replace(/top_k=\d+/, `top_k=${FD_WEAK}`) : searchQuery()) + weak)
          : s.kind === "text" ? await api("/api/search/text?q=" + encodeURIComponent(s.q) + searchQuery())
            : s.kind === "picks" ? await api("/api/search/picks", { ...FD_HEAD, body: JSON.stringify({ yes: s.yes, no: s.no, concept: to, per_scene: searchParams().per }) })
              : { items: s.items || [] };
      if (g !== fd.gen) return false;
      if (fdIn(s)) s.show = s.at0 = d.items.length;
      s.items = d.items; s.to = to; s.found = d.found; s.items.forEach((h) => { h.saidTo = h.cx || to; if (s.weak || s.teach) s.skip.add(String(h.scene_id)); });
      s.cur = s.teach ? 0 : null; s.soon = 0; s.ready = 0; s.cut = new Set();
      if (s.kind === "concept") for (const [id, p] of fdSet(s.slug)) if (p.label !== p.was) p.was = p.label;       // counted from here again
      if (s.kind === "text" && d.concept) s.concept = d.concept;
    } catch (e) { if (g === fd.gen) { s.err = e.message; $("#results").innerHTML = `<p class="dim">${esc(e.message)}</p>`; $("#results-bar").hidden = true; } return false; }
    if (s.kind === "frame") {
      s.h.side ||= s.items[0]?.side;
      if (!to && s.h.side) fdFirst(s);
    }
  }
  if (g !== fd.gen) return false;
  onSearchResults(s.items, fdIn(s) || !!(s.weak || s.teach || s.aside)); fdCur();
  if (s.kind === "scene" && !s.items.length && s.order !== "spread") $("#results-bar").hidden = false;
  if (s.kind === "concept" && (s.weak || s.teach || s.aside) && !s.items.length) { $("#results-bar").hidden = false; $("#fd-order").hidden = false; $("#match-w").hidden = true; $("#search-count").textContent = ""; }
  fdDraw();
  if (fdKeys(s) && !s.items.length) $("#results").innerHTML = `<p class="dim">${esc(s.found?.why || "Nothing shows it clearly enough yet. Teach it some more and try again.")}</p>`;
  if (kept) $("#content").scrollTop = s.y || 0;
  else if (!again && s.order === "spread") fdHere(s)?.scrollIntoView({ block: "center" });      // where you came from
  return s.items.length > 0;
}
// a concept's results: further down the list, or the next page of the ones it's least sure of
async function fdNext(b) {
  const s = fdStep(); if (!fdKeys(s) || b?.disabled) return; if (b) b.disabled = true;
  if (s.weak) { s.on = true; s.items = null; const ok = await fdRun(); s.on = false; return ok; }
  if (s.teach) {                                                        // the last set stays till this one's here
    s.on = true; const ok = await fdRun(true); s.on = false; if (!ok) return ok;
    const sc = $("#content"), y = $("#fd-top").getBoundingClientRect().bottom - sc.getBoundingClientRect().top + sc.scrollTop;
    if (sc.scrollTop > y) sc.scrollTop = Math.max(0, y);
    return ok;
  }
  const g = fd.gen, had = s.show || PREVIEW_MAX, id = fdId;
  try {
    await fd.q;
    const d = await api(fdIn(s) ? fdInUrl(s, s.at0) : `/api/search/text?q=${encodeURIComponent(s.name)}&concept=${encodeURIComponent(s.slug)}&start=${had}${s.aside ? "&aside=true" : ""}` + searchQuery());
    if (g !== fd.gen) return;
    const top = searchResults.slice(0, had), seen = new Set(top.map(id)), next = d.items.filter((h) => !seen.has(id(h)));      // (your answers may have moved some since)
    next.forEach((h) => { h.saidTo = h.cx || s.to; seen.add(id(h)); });
    searchResults = s.items = [...top, ...next, ...searchResults.slice(had).filter((h) => !seen.has(id(h)))];
    if (fdIn(s)) { s.at0 += d.items.length; s.found.more = d.found.more; }
    s.show = d.items.length ? had + next.length : had; s.found = { ...s.found, moments: d.items.length ? d.found.moments : s.show };
    const sl = $("#match-min"), lo = Math.floor(Math.min(...searchResults.map((h) => h.score)) * 100) / 100;
    if (lo < +sl.min) sl.min = sl.value = lo;
    applyMatchFilter(had); fdPaintAll();
  } catch (e) { toast(e.message, true); if (b) b.disabled = false; }
}
function fdList(which) {                                                // "" surest first, "1" least sure first, "teach", "aside" (what the second look set aside)
  const s = fdStep(), on = !!which; if (s?.kind !== "concept" || (s.aside ? "aside" : s.teach ? "teach" : s.weak ? "1" : "") === which) return;
  if (which === "teach" && isPhone()) return cxdOpen(s.slug, "teach", "find");
  s.weak = which === "1"; s.teach = which === "teach"; s.aside = which === "aside"; s.items = null; fd.undo = null;
  if (on && fd.to !== s.slug) fd.to = s.slug;                           // what you say here is about this one
  return fdRun();
}
// every one on the page you haven't answered, in one go: learned from once, and one click takes it back
const fdRest = () => { const s = fdStep(); return s?.kind === "concept" && s.weak && fd.to === s.slug ? (s.items || []).filter((h) => fdSaid(h) == null) : []; };
const fdMarkAll = (slug, hs, label) => api("/api/concepts-mark", { ...FD_HEAD, body: JSON.stringify({ slug, items: hs.map((h) => ({ key: h.key, t: h.time, scene_id: h.scene_id, label })) }) });
async function fdRestSay(label) {
  const s = fdStep(), hs = fdRest(); if (!hs.length || fd.busy) return;
  fd.busy = true; hs.forEach((h) => fdPut(h, label)); fdPaintAll(); fdBar();
  const save = fd.q.then(() => fdMarkAll(s.slug, hs, label)); fd.q = save.catch(() => {});
  try {
    await save;
    fd.undo = { step: s, slug: s.slug, hs, label, items: s.items, skip: new Set(s.skip), found: s.found };
    fd.busy = false; loadConcepts(true).then(() => fdTop());
    if (fdStep() === s && s.weak && curView === "explore") await fdNext();      // the next ones follow
    fdBar();
  } catch (x) { fd.busy = false; hs.forEach((h) => fdPut(h, null)); fdPaintAll(); fdBar(); toast(`Those weren't saved: ${x.message}`, true); }
}
async function fdRestUndo() {
  const u = fd.undo; if (!u || fd.busy) return;
  fd.busy = true; fdBar();
  const hs = u.hs.filter((h) => (fdSet(u.slug).get(fdId(h))?.label ?? u.label) === u.label);      // the ones you've answered again since stand
  const save = fd.q.then(() => (hs.length ? fdMarkAll(u.slug, hs, null) : null)); fd.q = save.catch(() => {});
  try {
    await save; fd.undo = null;
    for (const h of hs) fdSet(u.slug).delete(fdId(h));
    if (fdStep() === u.step) { u.step.items = u.items; u.step.skip = u.skip; u.step.found = u.found; u.step.y = 0; u.step.weak = true; u.step.teach = u.step.aside = false; fd.busy = false; fdRun(); }       // the page they were on
    loadConcepts(true).then(() => fdTop());
  } catch (x) { toast(`Couldn't take them back: ${x.message}`, true); }
  fd.busy = false; fdBar();
}
function fdFirst(s) {                                                   // a new concept starts with the frame you started from
  const set = fdSet(""), all = [...set.values()];
  if (all.length && !all.every((p) => p.auto)) return;
  set.clear(); fdPut(s.h, 1, true);
}
function fdTo(slug) {
  if (fd.to === slug) return;
  fd.to = slug; const s = fdStep();
  if (!slug && s?.kind === "frame" && s.h.side) fdFirst(s);
  if (slug && s && s.to !== slug) return fdRun(true);                   // what you've said for that one before
  fdDraw(); fdPaintAll();
}
function fdMore() {
  const pin = fdStep()?.kind === "frame" ? fdStep().h : null, yes = fdOf(1), no = fdOf(0), at = (p) => [p.key, p.t ?? p.time];
  if (pin && fdSaid(pin) == null) yes.unshift(pin);                     // the frame on top counts, unless you said no to it
  if (!yes.length) return toast("Say yes to a frame first", true);
  const step = { kind: "picks", n: yes.length, yes: yes.map(at), no: no.map(at) };
  if (fdStep()?.kind === "picks") { fd.trail = fd.trail.slice(0, fd.at + 1); fd.trail[fd.at] = step; return fdRun(); }
  return fdPush(step);
}
async function fdSave() {
  const name = $("#fd-name").value.trim(), items = [...fdSet("").values()], b = $("#fd-save");
  if (!name) { toast("Give it a name first", true); return $("#fd-name").focus(); }
  if (b.disabled) return; b.disabled = true;
  try {
    const r = await api("/api/concepts-mark", { ...FD_HEAD, body: JSON.stringify({ name, vr: fdVr(), items: items.map(({ key, t, scene_id, label }) => ({ key, t, scene_id, label })) }) });
    for (const p of items) if (fdSet("").get(fdId(p))?.label === p.label) fdSet("").delete(fdId(p));      // (what you picked while it saved stays)
    fdKeep(); fd.name = ""; fd.bar = "";
    toast(`“${r.name}”: ${r.yes} yes, ${r.no} no saved`);
    fd.trail = []; fd.at = -1; fd.from = fd.to = r.slug; fdDraw(); $("#results").innerHTML = ""; $("#results-bar").hidden = true;
    await loadConcepts(true); cxTeach(r.slug, "find");
  } catch (e) { toast(e.message, true); b.disabled = false; }
}
function fdDraw() { fdTrail(); fdTop(); fdBar(); }
function fdTrail() {
  const el = $("#fd-trail"); el.hidden = !fd.trail.length; if (el.hidden) return;
  const name = (s) => (s.kind === "concept" ? esc(s.name = fdCx(s.slug) ? cxFull(fdCx(s.slug)) : s.name) : s.kind === "text" ? `“${esc(s.q)}”` : s.kind === "picks" ? `Like your ${plural(s.n, "pick")}` : s.kind === "frame" ? `<img src="${esc(s.h.thumb)}&size=320" alt="" />Similar` : s.kind === "scene" ? `<img src="${esc(s.h.thumb)}&size=320" alt="" />This scene` : esc(s.name));
  el.innerHTML = (fd.trail[0].kind === "concept" ? '<button type="button" data-go="concepts">My concepts</button><i>›</i>' : "")
    + fd.trail.map((s, i) => `<button type="button" data-fd-at="${i}" class="${i > fd.at ? "past" : ""}" ${i === fd.at ? 'aria-current="step"' : ""}>${name(s)}</button>`).join("<i>›</i>");
}
function fdTop() {                                                      // what these results are of
  const el = $("#fd-top"), s = fdStep(), c = s?.kind === "concept" ? fdCx(s.slug) : null; if (!el) return;
  document.querySelector("#explore > .head").hidden = !!c || fdIn(s); $("#explore").classList.toggle("cxpage", !!c || fdIn(s)); $("#explore").classList.toggle("within", fdIn(s)); $("#explore").classList.toggle("deep", fd.trail.length > 1); $("#explore").classList.toggle("asks", fdTell(s));
  el.hidden = !(c || s?.kind === "frame" || fdIn(s)); if (el.hidden) { el.innerHTML = ""; el.of = null; return; }
  if (c) {
    const is = JSON.stringify([c.slug, c.name, !!c.trained, !!c.off, !!c.done, c.bucket, (c.frames || []).map((f) => f.thumb)]), how = `<div class="cx-meter">${cxMeter(c)}<span class="faint">${c.yes} yes, ${c.no} no</span></div><div class="small">${cxDn(c)}</div>`;
    if (el.of === is) { const m = el.querySelector(".fd-m"); if (m.how !== how) m.innerHTML = m.how = how; cxTimePaint(c); return; }      // only the numbers: a slider you're holding stays yours
    el.of = is;
    el.innerHTML = `<div class="fd-c" data-cx="${esc(c.slug)}"><div class="fd-c-t"><h1>${esc(c.name)}${cxTag(c)}</h1><div class="fd-m">${how}</div>
        <div class="row"><button class="btn pri" data-fd-teach>Teach</button>${isPhone() ? `<button class="btn" data-fd-fold aria-expanded="${$("#explore").classList.contains("fd-open")}">More</button>` : ""}<button class="btn" data-fd-full title="Teach with the frames filling the screen">Full screen</button><button class="btn" data-cx-yesses>Yes frames</button>
          <a class="btn" href="/megaboard/?src=concept&key=${encodeURIComponent(c.slug)}" target="_blank">Megaboard</a></div><div class="fd-cl small" hidden></div>${cxTimeRow(c)}${cxStrictRow(c)}</div>
        <div class="fd-side"><span class="fd-cap faint small"></span><div class="cx-strip fd-yes">${cxStrip(c)}</div><div class="cx-strip fd-edge" hidden></div></div></div>`;
    el.querySelector(".fd-m").how = how; fdEdge(el.firstElementChild, null); fdCloserShow();
    return;
  }
  if (fdIn(s)) {
    if (el.of === s) return; el.of = s;
    const by = fdCx(s.slug), of = by ? `Each percentage is for “${cxFull(by)}”` : "Each percentage is how alike it is to the frame you came from";
    el.innerHTML = `<div class="fd-pin in"><img src="${esc(s.h.thumb)}&size=640" alt="The frame you came from" /><div><h2>${s.kind === "scene" ? "More from this scene" : `More from ${esc(s.name)}`}</h2><p class="faint">${esc(s.kind === "scene" ? s.h.title || `scene ${s.h.scene_id}` : "From their other scenes, up to 3 frames each")}</p><p class="faint small">${esc(of)}</p>${s.kind === "scene" && fdWho(s.h).length ? `<button class="btn sm" data-fd-who title="More from its performer">${fdWho(s.h).length > 1 ? "More from a performer" : `More from ${esc(fdWho(s.h)[0].name)}`}</button>` : ""}</div></div>`;
    return;
  }
  if (el.of !== s) {
    el.of = s; const sub = [s.h.title, (s.h.performers || []).slice(0, 3).join(", ")].filter(Boolean).join(" · ");
    el.innerHTML = `<div class="fd-pin"><img src="${esc(s.h.thumb)}&size=960" alt="The frame you started from" /><div><h2>Similar to this frame</h2><p class="faint">${esc(sub ? `${sub} · ` : "")}${fmt(s.t)}</p>${s.h.side ? fdRow : ""}
      ${s.h.stream ? '<button class="btn sm ghost" data-fd-play>Play ▸</button>' : ""}</div></div>`;
    el.firstElementChild.fdh = s.h;
  } else if (s.h.side && !el.querySelector(".cxf")) el.querySelector("p").insertAdjacentHTML("afterend", fdRow);
  fdPaint(el.firstElementChild);
}
// the second look: what it set aside among this concept's finds, for those it helps
async function fdCloser(s) {
  const put = (d) => { if (fdStep() === s) { s.cl = d; fdCloserShow(); } };
  try { await fd.q; put(await api(`/api/concepts/${encodeURIComponent(s.slug)}/closer`)); } catch { /* the line stays as it was */ }
}
function fdCloserShow() {
  const el = $("#fd-top .fd-cl"), s = fdStep(), d = s?.cl; if (!el) return;
  const b = (a, t) => `<button class="btn sm ghost" data-fd-cl="${a}">${t}</button>`;
  const say = !d || d.state === "few" ? "" : s.aside ? `<span>Set aside: they didn't hold up. Say Yes to any that's right, and it's back.</span>${b("back", "Back to its finds")}`
    : d.state === "on" ? `<span><b>Second look:</b> checked ${d.checked.toLocaleString()}, ${d.aside ? `set ${d.aside.toLocaleString()} aside` : "none set aside"}</span>${d.aside ? b("show", "Show them") : ""}${b("off", "Turn off")}`
      : d.state === "off" ? `<span>Second look is off for this one</span>${b("on", "Turn on")}`
        : d.state === "no" ? "<span>Second look: it doesn't help this one, so it isn't used</span>"
          : `<span>${d.error ? `Second look couldn't run: ${esc(d.error)}` : d.running ? `Second look: ${esc(d.running)}` : "Second look: it checks this one when nothing else is running"}</span>`;
  el.hidden = !say; el.classList.toggle("on", !!s?.aside); if (el.dataset.say !== say) { el.dataset.say = say; el.innerHTML = say; }
}
document.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-fd-cl]"), s = fdStep(); if (!b || s?.kind !== "concept") return;
  const act = b.dataset.fdCl;
  if (act === "show" || act === "back") return void fdList(act === "show" ? "aside" : "");
  b.disabled = true;
  try {
    s.cl = await api(`/api/concepts/${encodeURIComponent(s.slug)}/closer`, { ...FD_HEAD, body: JSON.stringify({ on: act === "on" }) });
    if (fdStep() === s) { fdCloserShow(); if (!s.weak && !s.teach) await fdRun(true); }
  } catch (err) { toast(err.message, true); b.disabled = false; }
});
// while you move the strictness slider: the last ones that still count, where your yes frames were
function fdEdge(top, edge) {
  const e = top.querySelector(".fd-edge"), yes = top.querySelector(".fd-yes"), cap = top.querySelector(".fd-cap");
  e.hidden = !edge; yes.hidden = !!edge;
  cap.textContent = !edge ? (yes.childElementCount ? "Frames you said yes to" : "") : edge.length ? "The last ones that still count" : "Nothing left at this setting";
  e.innerHTML = (edge || []).map((f) => `<img data-lsrc="${esc(f.thumb)}&size=640" alt="" />`).join("");
}
function fdBar() {                                                      // where your Yes and No go, and what to do with them
  const el = $("#fd-bar"), s = fdStep(); if (!el) return;
  const c = fdCx(), held = fdSet("").size, yes = fdOf(1), no = fdOf(0);
  el.hidden = !(s && (s.kind !== "text" || held || s.items?.some((h) => h.side))) && !held; if (el.hidden) { fd.bar = ""; return; }
  const from = fdCx(fd.from), n = c ? [...fdSet().values()].filter((p) => p.label !== p.was).length : 0;
  const weak = s?.kind === "concept" && s.weak && fd.to === s.slug, rest = weak ? fdRest().length : 0;
  const kind = `${fd.to}|${from ? cxFull(from) : ""}|${!c && held > 0}|${weak}`;
  if (fd.bar !== kind) {
    fd.bar = kind;
    const seg = from ? `<div class="seg" role="group" aria-label="Where your answers go"><span role="button" tabindex="0" data-fd-to="${esc(from.slug)}" class="${fd.to ? "on" : ""}" aria-pressed="${!!fd.to}">${esc(cxFull(from))}</span><span role="button" tabindex="0" data-fd-to="" class="${fd.to ? "" : "on"}" aria-pressed="${!fd.to}">A new concept<em id="fd-held"></em></span></div>` : "<b>A new concept</b>";
    el.innerHTML = `<div class="fd-r"><span class="faint">Yes and No teach</span>${seg}<span id="fd-say"></span>${weak ? '<button class="btn" data-fd-rest="0"></button><button class="btn" data-fd-rest="1"></button><button class="btn ghost" data-fd-undo></button>' : ""}<button class="btn" data-fd-more title="Search with every frame you said yes to, and away from the no's">More from my picks</button>${c ? '<button class="btn ghost" data-fd-again title="Search again with what it learned">Find again</button>' : ""}
        ${!c && held ? `<span class="grow"></span>${cxpBox("fd-name", fd.name || "", "Name it…")}<button class="btn pri" id="fd-save">Save and teach</button><button class="btn ghost" data-fd-drop>Drop them</button>` : ""}</div>
      ${!c && held ? '<div id="fd-got"></div>' : ""}`;
  }
  $("#fd-say").textContent = c ? (n ? `${plural(n, "answer")} saved` : "") : held ? `${yes.length} yes, ${no.length} no. Nothing is saved until you name it` : "Nothing is saved until you name it";
  const h = $("#fd-held"); if (h) h.textContent = c && held ? ` (${held} held)` : "";
  if (weak) {
    const some = (s.items || []).length > rest;
    el.querySelectorAll("[data-fd-rest]").forEach((b) => { b.textContent = `${+b.dataset.fdRest ? "Yes" : "No"} to ${some ? `the other ${rest}` : `all ${rest}`}`; b.hidden = !rest; b.disabled = !!fd.busy; });
    const u = el.querySelector("[data-fd-undo]"); u.hidden = !(fd.undo?.slug === s.slug); u.disabled = !!fd.busy;
    if (!u.hidden) u.textContent = `Undo ${fd.undo.hs.length} ${fd.undo.label ? "Yes" : "No"}`;
  }
  el.querySelector("[data-fd-more]").hidden = weak || !!s?.teach || !(yes.length || (s?.kind === "frame" && fdSaid(s.h) !== 0));
  const again = el.querySelector("[data-fd-again]"); if (again) again.hidden = weak || !!s?.teach || !n || s?.kind !== "concept";
  el.classList.toggle("bare", !held && !n && !el.querySelector(".fd-r > .btn:not([hidden])"));      // (a phone shows it only when it has something to say)
  const got = $("#fd-got"); if (!got) return;
  const all = [...fdSet("")].reverse();                                 // newest first; one row of them
  const now = all.map(([id, p]) => `${id}${p.label}`).join(); if (got.dataset.now === now) return; got.dataset.now = now;
  got.innerHTML = all.slice(0, 40).map(([id, p]) => `<button type="button" class="${p.label ? "" : "no"}" data-fd-un="${esc(id)}" title="${p.label ? "Yes" : "No"}. Click to take it back" aria-label="Take back this ${p.label ? "yes" : "no"}"><img src="${esc(p.thumb)}&size=320" alt="" /></button>`).join("");
}
document.addEventListener("click", (e) => {
  const at = (q) => e.target.closest(q), x = at("[data-fd-at]"), to = at("[data-fd-to]"), un = at("[data-fd-un]");
  if (x) { const i = +x.dataset.fdAt; if (i === fd.at) return void $("#content").scrollTo(0, 0); fdLeave(); fd.at = i; return void fdRun(); }
  if (to) return void fdTo(to.dataset.fdTo);
  if (un) { fdSet("").delete(un.dataset.fdUn); fdKeep(); fdPaintAll(); return fdBar(); }
  if (at("[data-fd-more]")) return void fdMore();
  if (at("[data-fd-next]")) return void fdNext(at("[data-fd-next]"));
  if (at("[data-fd-who]")) return void withinWho(at("[data-fd-who]"), fdStep().h);
  if (at("[data-fd-in]")) { const s = fdStep(), o = at("[data-fd-in]").dataset.fdIn; if (s?.kind !== "scene" || s.order === o) return; s.order = o; s.items = null; return void fdRun(); }
  if (at("[data-fd-weak]")) return void fdList(at("[data-fd-weak]").dataset.fdWeak);
  if (at("[data-fd-rest]")) return void fdRestSay(+at("[data-fd-rest]").dataset.fdRest);
  if (at("[data-fd-undo]")) return void fdRestUndo();
  if (at("[data-fd-again]")) return void fdRun(true);
  if (at("[data-fd-fold]")) return void at("[data-fd-fold]").setAttribute("aria-expanded", $("#explore").classList.toggle("fd-open"));
  if (at("[data-fd-swipe]")) return void cxdOpen(fdStep().slug, "1", "find");
  if (at("[data-fd-teach]")) return void fdList("teach");
  if (at("[data-fd-full]")) return void cxTeach(at("[data-cx]").dataset.cx, "find");
  if (at("[data-fd-play]")) return openViewer(fdStep().h);
  if (at("#fd-save")) return void fdSave();
  if (at("[data-fd-drop]")) {
    const was = [...fdSet("")]; fdSet("").clear(); fdKeep(); fd.name = ""; fdPaintAll(); fdBar();
    vmenuUndo(`${plural(was.length, "pick")} dropped.`, () => { fd.picks[""] = new Map(was); fdKeep(); fdPaintAll(); fdBar(); });
  }
});
document.addEventListener("input", (e) => { if (e.target.id === "fd-name") fd.name = e.target.value; });
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.target.id === "fd-name") { e.preventDefault(); fdSave(); }
  if ((e.key === "Enter" || e.key === " ") && e.target.matches?.("[data-fd-to]")) { e.preventDefault(); e.target.click(); }
});
// the keys Teach has, on a concept's own page: arrows move, Y and N answer (again takes it back), M gets more
function fdCur(show = false) {
  const s = fdStep(), t = document.querySelectorAll("#results .tile"); t.forEach((el, i) => { el.classList.toggle("at", fdKeys(s) && i === s.cur); el.classList.toggle("here", s?.kind === "scene" && el.fdh?.time === s.found?.at); });
  if (show) t[s.cur]?.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}
document.addEventListener("keydown", (e) => {
  const s = fdStep(); if (cxD.open || curView !== "explore" || !fdKeys(s) || !s.items?.length) return;
  if (!$("#viewer").hidden || !$("#cmdk").hidden || document.querySelector("dialog[open]") || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase(), on = e.target.closest?.("input, select, textarea, [contenteditable]"), t = [...document.querySelectorAll("#results .tile")];
  if (!t.length || (on && !(on.type === "range" && k.length === 1))) return;         // (letters do nothing on a slider; arrows are its own)
  const cols = t.filter((x) => x.offsetTop === t[0].offsetTop).length, step = { arrowright: 1, arrowleft: -1, arrowdown: cols, arrowup: -cols }[k];
  const top = $("#content").getBoundingClientRect().top, seen = () => Math.max(0, t.findIndex((x) => x.getBoundingClientRect().top >= top));
  if (step) { e.preventDefault(); s.cur = s.cur == null ? seen() : Math.max(0, Math.min(t.length - 1, s.cur + step)); fdCur(true); }
  else if (e.repeat) return;
  else if (k === "y" || k === "n" || (k === "s" && fdTell(s))) {
    e.preventDefault(); if (s.cur == null) { s.cur = seen(); return fdCur(true); }          // the first press only shows where you are
    const h = t[s.cur]?.fdh; if (!h) return;
    fdAnswer(h, k === "y" ? 1 : k === "n" ? 0 : 2);
    if (fdSaid(h) != null && s.cur < t.length - 1) { s.cur++; fdCur(true); }
  } else if (k === "m") { const b = $("#fd-next:not([hidden]) [data-fd-next]"); if (b) { e.preventDefault(); b.click(); } }
});
// --- on a phone: one big picture at a time. Right is Yes, left is No, or the two buttons. It goes through the
// list Find is on (a Teach set, or the least sure) and answers the same way; a new set follows the last one.
const cxD = { open: false, h: null, state: "", home: "", hist: [], back: [], last: "", timer: 0, again: null, el: null };
const cxdPx = () => { const px = Math.min(innerWidth, innerHeight * 16 / 9) * Math.min(devicePixelRatio || 1, 3); return [640, 960, 1280].find((x) => x >= px * 0.95) || 1280; };
const cxdPic = (h) => `${h.thumb}&size=${cxdPx()}`, cxdCard = () => cxD.el.querySelector(".cxd-card:not(.out)");
function cxdMake() {
  const el = cxD.el = document.createElement("div"); el.id = "cxd"; el.setAttribute("role", "dialog"); el.setAttribute("aria-modal", "true"); el.setAttribute("aria-label", "One picture at a time"); el.hidden = true;
  el.innerHTML = `<div class="cxd-top"><b></b><span class="cxd-sc"></span><span class="cxd-n faint"></span><button class="btn ghost" data-cxd="close" aria-label="Close">✕</button><i class="cxd-bar"><i></i></i></div>
    <div class="cxd-stage"></div><p class="cxd-say faint" aria-live="polite"></p>
    <button class="btn cxd-no" data-cxd="0">No</button><button class="btn pri cxd-yes" data-cxd="1">Yes</button>
    <button class="btn ghost cxd-un" data-cxd="undo">Undo</button><button class="btn ghost cxd-sk" data-cxd="skip">Can't tell</button>`;
  document.body.append(el);
  // the answers go by the finger lifting: a browser drops the click of a tap that comes right after a swipe
  let on = null, did = 0;
  el.addEventListener("pointerdown", (e) => { on = e.button ? null : e.target.closest("[data-cxd]"); });
  el.addEventListener("pointerup", (e) => {
    const b = on, a = b?.dataset.cxd, r = b?.getBoundingClientRect(); on = null;
    if (!a || b.disabled || a === "close" || a === "again" || e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) return;
    did = performance.now(); act(a);
  });
  el.addEventListener("click", (e) => { const a = e.target.closest("[data-cxd]")?.dataset.cxd; if (a && (a === "close" || a === "again" || performance.now() - did > 500)) act(a); });
  const act = (a) => {
    if (a === "close") cxdShut(); else if (a === "undo") cxdUndo(); else if (a === "skip") cxdSkip(); else if (a === "again") cxdLoad(cxD.again); else cxdSay(+a);
  };
  const st = el.querySelector(".cxd-stage"), down = new Set(); let d = null, tap = 0;
  const rest = () => { if (!d) return; d.card.classList.remove("held", "y", "n"); d.card.style.transform = ""; d = null; };
  st.addEventListener("pointerdown", (e) => {
    down.add(e.pointerId); if (down.size > 1) return rest();            // two fingers: not an answer
    const card = e.target.closest(".cxd-card:not(.out)"); if (!card || e.button || !cxdReady() || e.clientX < 24 || e.clientX > innerWidth - 24) return;      // (the edges are the phone's own "back")
    d = { id: e.pointerId, x: e.clientX, y: e.clientY, t: performance.now(), card, on: 0 }; st.setPointerCapture(e.pointerId);
  });
  st.addEventListener("pointermove", (e) => {
    if (!d || e.pointerId !== d.id) return;
    const x = e.clientX - d.x, y = e.clientY - d.y;
    if (!d.on) { if (Math.abs(x) < 8 && Math.abs(y) < 8) return; d.on = Math.abs(x) > Math.abs(y) * 1.2 ? 1 : -1; d.card.classList.toggle("held", d.on > 0); }
    if (d.on < 0) return;
    d.card.style.transform = `translateX(${x}px) rotate(${x / 40}deg)`; d.card.classList.toggle("y", x > 30); d.card.classList.toggle("n", x < -30);
  });
  const up = (e) => {
    if (!d || e.pointerId !== d.id) return;
    const x = e.clientX - d.x, y = e.clientY - d.y, ms = performance.now() - d.t, on = d.on, far = Math.max(80, st.clientWidth * 0.24);
    rest(); if (e.type !== "pointerup") return;
    if (!on && ms < 350) { tap = performance.now(); return; }
    if (on > 0 && Math.abs(x) > Math.abs(y) * 1.2 && (Math.abs(x) > far || (Math.abs(x) > 50 && Math.abs(x) / ms > 0.6))) cxdSay(x > 0 ? 1 : 0);
  };
  st.addEventListener("click", () => { if (performance.now() - tap < 500 && cxD.h?.stream) openViewer(cxD.h); });      // on the click, or it would land on the player's buttons
  st.addEventListener("pointerup", up); st.addEventListener("pointercancel", up);
  for (const k of ["pointerup", "pointercancel"]) window.addEventListener(k, (e) => down.delete(e.pointerId), true);
}
async function cxdOpen(slug, list, home = "") {
  const c = cxList.find((x) => x.slug === slug); if (!c || cxD.open) return;
  if (!cxD.el) cxdMake();
  let s = fdStep(); const here = curView === "explore" && s?.kind === "concept" && s.slug === slug;
  Object.assign(cxD, { open: true, h: null, state: "wait", home, hist: [], back: [], last: "" });
  document.body.classList.add("deck"); cxD.el.hidden = false;
  if (!here) { if (curView !== "explore") showView("explore"); $("#q").value = ""; cxSetSide(!!c.vr); fdStart({ kind: "concept", slug, name: cxFull(c) }, slug); s = fdStep(); }
  history.pushState({ deck: 1 }, "", location.hash);                    // the phone's back button closes it
  fd.to = slug;
  if (here && list === "1" && s.weak && s.items?.length) return cxdGo();
  s.weak = list === "1"; s.teach = list === "teach"; s.aside = false; s.items = null; fd.undo = null;
  return cxdLoad(() => fdRun());
}
async function cxdLoad(fn) {
  cxD.state = "wait"; cxD.again = fn; cxD.h = null; cxdDraw();
  const ok = await fn(), s = fdStep(); if (!cxD.open) return;
  if (ok) return cxdGo();
  cxD.state = s?.err ? "fail" : "none"; cxdDraw();
}
function cxdGo() {
  const s = fdStep(), all = s.items ||= [], open = (h) => fdSaid(h) == null, back = cxD.back.shift();
  if (back && !all.includes(back)) all.splice(Math.max(0, all.indexOf(cxD.h)), 0, back);
  cxD.h = back || all.slice(all.indexOf(cxD.h) + 1).find(open) || all.find(open) || null;
  cxD.state = cxD.h ? "" : "done"; cxdDraw(); clearTimeout(cxD.timer);
  if (cxD.h) return;
  const g = fd.gen;
  cxD.timer = setTimeout(async () => { await fd.q; if (cxD.open && cxD.state === "done" && g === fd.gen) cxdLoad(() => fdNext()); }, 700);
}
const cxdReady = () => cxD.open && !cxD.state && !!cxD.h && cxdCard()?.dataset.ok === "1";
function cxdTop() {
  if (!cxD.open) return;
  const s = fdStep(), c = fdCx(s.slug), all = s.items || [], n = all.filter((h) => fdSaid(h) != null).length, q = (x) => cxD.el.querySelector(x);
  q(".cxd-top b").textContent = c?.name || s.name; q(".cxd-sc").innerHTML = c ? cxShort(c) : "";
  q(".cxd-n").textContent = cxD.h ? `${Math.min(n + 1, all.length)} of ${all.length}` : ""; q(".cxd-bar i").style.width = `${all.length && cxD.state !== "wait" ? 100 * n / all.length : 0}%`;
  q(".cxd-say").innerHTML = cxD.last; q(".cxd-un").disabled = !cxD.hist.length || cxD.state === "wait"; q(".cxd-sk").disabled = !!cxD.state;
  for (const b of cxD.el.querySelectorAll(".cxd-no, .cxd-yes")) b.disabled = !cxdReady();
}
function cxdDraw() {
  const st = cxD.el.querySelector(".cxd-stage"), h = cxD.h; cxdCard()?.remove();
  const say = { wait: "Finding frames…", done: "", fail: `<p>${esc(fdStep()?.err || "Couldn't load them")}</p><button class="btn" data-cxd="again">Try again</button>`, none: `<p>${esc(fdStep()?.found?.why || CX_NONE)}</p><button class="btn" data-cxd="close">Close</button>` }[cxD.state];
  st.insertAdjacentHTML("afterbegin", h ? `<div class="cxd-card"><span class="cxd-wait faint">Loading the picture…</span><img alt="" draggable="false" /><em class="cxd-y">Yes</em><em class="cxd-x">No</em></div>` : `<div class="cxd-card msg">${say ?? ""}</div>`);
  if (h) {
    const card = cxdCard(), im = card.querySelector("img"), w = card.querySelector(".cxd-wait");
    im.onload = () => { card.dataset.ok = "1"; w.remove(); cxdTop(); };
    im.onerror = () => { im.remove(); w.textContent = "This picture can't be read. Tap “Can't tell”."; };
    im.src = cxdPic(h);
    const all = fdStep().items, i = all.indexOf(h);                     // the next two, so they're there when you get to them
    all.slice(i + 1, i + 3).forEach((x) => { new Image().src = cxdPic(x); });
  }
  cxdTop();
}
function cxdSay(v) {
  if (!cxdReady()) return;
  const h = cxD.h, card = cxdCard(), p = h.score;
  card.classList.add("out"); card.classList.toggle("y", !!v); card.classList.toggle("n", !v);
  card.style.transform = `translateX(${v ? 110 : -110}vw) rotate(${v ? 8 : -8}deg)`; setTimeout(() => card.remove(), 260);
  cxD.hist.push({ h }); cxD.last = `You said ${v ? "Yes" : "No"}.${p ? ` Peaks: <b>${p >= 0.5 ? `${cxPc(p)}% yes` : `${100 - cxPc(p)}% no`}</b>` : ""}`;
  fdAnswer(h, v); cxdGo();
}
function cxdSkip() { if (cxD.state || !cxD.h) return; const h = cxD.h; cxD.hist.push({ h }); cxD.last = "Can't tell. That one doesn't count."; fdAnswer(h, 2); cxdGo(); }
function cxdUndo() {
  const x = cxD.state === "wait" ? null : cxD.hist.pop(); if (!x) return;
  clearTimeout(cxD.timer);
  if (fdSaid(x.h) != null) fdAnswer(x.h, fdSaid(x.h));
  cxD.last = "Taken back."; cxD.back.unshift(x.h); cxdGo();
}
function cxdBack(h) {                                                   // it wasn't saved: here it is again
  cxD.hist = cxD.hist.filter((x) => x.h !== h); cxD.back.push(h); cxD.last = "That one wasn't saved. Here it is again.";
  if (cxD.state !== "wait") cxdGo();
}
function cxdShut() { if (history.state?.deck) history.back(); else cxdClose(); }
function cxdClose() {
  if (!cxD.open) return;
  cxD.open = false; clearTimeout(cxD.timer); document.body.classList.remove("deck"); cxD.el.hidden = true;
  const s = fdStep(), c = fdCx(s?.slug);
  if (cxD.home !== "find" || !c?.trained) go("concepts"); else if (s.teach) fdList(""); else fdRun();
  fd.q.then(() => loadConcepts(true)).then(() => fdTop());
}
window.addEventListener("popstate", (e) => {
  if (!cxD.open) return;
  e.stopImmediatePropagation();
  if (!$("#viewer").hidden) { closeViewer(); history.pushState({ deck: 1 }, "", location.hash); return; }
  cxdClose();
});
// how big the cards are: up to two across, remembered. Pictures get sharper as they grow, and your place is kept
const FD_GAP = 18;
const fdWide = () => $("#results").clientWidth || 0;
const fdCard = () => { const w = fdWide(), small = w < 700; return Math.max(small ? 140 : 200, Math.min(small ? w : Math.floor((w - FD_GAP) / 2), lsGet("peaks.fdCard", 0) || (w > 2600 ? 400 : isPhone() ? (small ? Math.floor((w - FD_GAP) / 2) : 200) : 260))); };
function fdPx() {                                                       // the picture size that's sharp at the width a card really gets
  const w = fdWide(), n = Math.max(1, Math.floor((w + FD_GAP) / (fdCard() + FD_GAP))), px = ((w - FD_GAP * (n - 1)) / n) * Math.min(devicePixelRatio || 1, 3);
  return [320, 640, 960, 1280, 1920].find((x) => x >= px * 0.95) || 1920;
}
function fdSize() {
  const w = fdWide(), sl = $("#fd-size"); if (!w) return;
  sl.min = w < 700 ? 140 : 200; sl.max = w < 700 ? w : Math.floor((w - FD_GAP) / 2); sl.value = fdCard();
  $("#results").style.setProperty("--card", `${fdCard()}px`);
  clearTimeout(fd.sharp); fd.sharp = setTimeout(() => {
    const px = fdPx();
    document.querySelectorAll("#results img[data-px]").forEach((im) => {
      if (+im.dataset.px >= px) return;
      const u = (im.dataset.lsrc || im.getAttribute("src") || "").replace(/&size=\d+/, ""); im.dataset.px = px; im.dataset.lsrc = `${u}&size=${px}`;
    });
  }, 250);
}
$("#fd-size")?.addEventListener("input", (e) => {
  const sc = $("#content"), top = sc.getBoundingClientRect().top, first = [...document.querySelectorAll("#results .tile")].find((t) => t.getBoundingClientRect().bottom > top + 80), y = first?.getBoundingClientRect().top;
  lsSet("peaks.fdCard", +e.target.value); fdSize();
  if (first && y < top + 80) sc.scrollTop += first.getBoundingClientRect().top - y;
});
new ResizeObserver(() => { if (curView === "explore") fdSize(); }).observe($("#explore"));

// --- scene viewer (in-app player + score heatmap + save-a-moment) ----------
function sceneStreamUrl(u) {
  try { const x = new URL(u, location.href); x.searchParams.set("start", "0"); return x.toString(); }
  catch { return u; }
}
function heatColor(x) {
  x = Math.max(0, Math.min(1, x));
  const a = [34, 34, 42], b = [200, 162, 74]; // panel → apex gold
  const c = a.map((v, i) => Math.round(v + (b[i] - v) * x));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
async function renderHeat(hit) {
  const heat = $("#viewer-heat"); heat.innerHTML = "";
  const v = $("#viewer-v"); const dur = v.duration || 0;
  let url = "/api/timeline?key=" + encodeURIComponent(hit.key);
  if (currentContext.kind === "text") url += "&q=" + encodeURIComponent(currentContext.q);
  else if (currentContext.kind === "frame")
    url += "&ref_key=" + encodeURIComponent(currentContext.key) + "&ref_t=" + currentContext.t;
  let data; try { data = await api(url); } catch { return; }
  const pts = data.points || []; if (pts.length < 2 || !dur) return;
  const ss = pts.map((p) => p[1]); const mn = Math.min(...ss), mx = Math.max(...ss); const span = (mx - mn) || 1;
  const frag = document.createDocumentFragment();
  for (let i = 0; i < pts.length; i++) {
    const t = pts[i][0], next = i + 1 < pts.length ? pts[i + 1][0] : dur;
    const left = Math.max(0, Math.min(100, (t / dur) * 100));
    const width = Math.max(0.2, ((Math.min(next, dur) - t) / dur) * 100);
    const seg = document.createElement("span");
    seg.style.cssText = `position:absolute;top:0;bottom:0;left:${left}%;width:${width}%;background:${heatColor((pts[i][1] - mn) / span)};`;
    frag.appendChild(seg);
  }
  heat.appendChild(frag);
}
function wireViewerTransport(v) {
  const play = $("#viewer-play"), seek = $("#viewer-seek"), time = $("#viewer-time");
  play.onclick = () => { if (v.paused) v.play().catch(() => {}); else v.pause(); };
  v.onplay = () => (play.textContent = "⏸");
  v.onpause = () => (play.textContent = "▶");
  // volume: restore the last-used level, and reflect mute state in the icon
  const vol = $("#viewer-vol"), muteBtn = $("#viewer-mute");
  const stored = parseFloat(localStorage.getItem("peaks_vol"));
  v.volume = isNaN(stored) ? 1 : stored;
  v.muted = localStorage.getItem("peaks_muted") === "1";
  const paintVol = () => {
    vol.value = v.muted ? 0 : v.volume;
    muteBtn.textContent = v.muted || v.volume === 0 ? "🔇" : v.volume < 0.5 ? "🔉" : "🔊";
  };
  paintVol();
  vol.oninput = () => {
    v.volume = parseFloat(vol.value);
    v.muted = v.volume === 0;
    localStorage.setItem("peaks_vol", v.volume);
    localStorage.setItem("peaks_muted", v.muted ? "1" : "0");
    paintVol();
  };
  muteBtn.onclick = () => {
    v.muted = !v.muted;
    localStorage.setItem("peaks_muted", v.muted ? "1" : "0");
    paintVol();
  };
  v.onvolumechange = paintVol;
  let drag = false;
  seek.oninput = () => { drag = true; if (v.duration) time.textContent = `${fmt(seek.value / 1000 * v.duration)} / ${fmt(v.duration)}`; };
  seek.onchange = () => { if (v.duration) v.currentTime = seek.value / 1000 * v.duration; drag = false; };
  v.ontimeupdate = () => {
    if (drag || !v.duration) return;
    seek.value = Math.round(v.currentTime / v.duration * 1000);
    time.textContent = `${fmt(v.currentTime)} / ${fmt(v.duration)}`;
  };
}
async function loadViewerMeta(sid) {
  const edit = $("#viewer-edit");
  $("#viewer-title").textContent = "loading…"; $("#viewer-sub").textContent = ""; edit.innerHTML = "";
  let m = {}; try { m = await api("/api/scene/" + sid); } catch {}
  $("#viewer-title").textContent = m.title || `scene ${sid}`;
  const perf = (m.performers || []).slice(0, 6).join(", ");
  $("#viewer-sub").textContent =
    [m.studio, perf, m.date, (m.tags || []).slice(0, 6).join(", ")].filter(Boolean).join("  ·  ") || "—";
  edit.innerHTML = `<span class="rating">${stars(m.rating100)}</span>
    ${tierBadge(m.rating100, m.o_counter, { showUnreviewed: true, vr: m.vr })}
    <select class="grade-sel" title="Grade this scene (5★ + O-count) — Z undoes">
      <option value="">Grade…</option>
      ${GRADES.map((g) => `<option value="${g}">${esc(gradeName(g))}</option>`).join("")}
    </select>
    <button class="orgbtn ${m.organized ? "on" : ""}">✓ organized</button>
    <button class="btn sm ghost" data-timeline="${esc(sid)}" title="Everything about this scene: what Peaks suggested, what you decided, what changed in Stash — and why">🕘 History</button>
    <div class="crit" data-crit-sid="${esc(sid)}"></div>`;
  wireSceneEdits(sid, edit);
  critLoad(sid);
  const gs = edit.querySelector(".grade-sel");
  if (gs) gs.addEventListener("change", async () => {
    if (!gs.value) return;
    try { await applyGrade(sid, gs.value); loadViewerMeta(sid); }
    catch (e) { toast(e.message, true); gs.value = ""; }
  });
}
async function saveMoment(sid, t, end) {
  if (!sid) return toast("no scene id for this result", true);
  try {
    const p = { t: (t || 0).toFixed(2) };
    if (end != null && end > t) p.end = (+end).toFixed(2);   // a span: its own in/out points
    if (ptag()) p.tag = ptag();   // file the moment under the active profile's tag
    const r = await api(`/api/scene/${sid}/apex?` + new URLSearchParams(p), { method: "POST" });
    if (r && r.promoted_from && r.previous) gradeUndo.push({ sid: String(sid), prev: r.previous, grade: "legendaire" });
    toast("Saved moment + added to taste @ " + fmt(t) + (PROFILE.isDefault() ? "" : ` · ${PROFILE.name}`)
      + (r && r.promoted_from ? ` · scene promoted to ${gradeName("legendaire")}${r.previous ? " — Z to undo the promotion" : ""}` : ""));
    if (r && r.promoted_from) refreshSidebar();
  } catch (e) { toast(e.message, true); }
}
let viewerIndex = -1;
let currentHit = null;
function openViewerAt(i) {
  if (i < 0 || i >= lastHits.length) return;
  viewerIndex = i;
  openViewer(lastHits[i]);
}
function nextViewer() { if (lastHits.length) openViewerAt((viewerIndex + 1) % lastHits.length); }
function prevViewer() { if (lastHits.length) openViewerAt((viewerIndex - 1 + lastHits.length) % lastHits.length); }
async function similarFromViewer() {
  if (!currentHit) return;
  const v = $("#viewer-v"); const t = v.currentTime || +currentHit.time;
  if (await similar(currentHit.key, +t.toFixed(2), currentHit)) { openViewerAt(0); toast("More like this moment"); }
  else toast("No similar moments found");
}
function openViewer(hit) {
  if (!hit || !hit.stream) return;
  currentHit = hit;
  const V = $("#viewer"), v = $("#viewer-v");
  V.hidden = false;
  const vbox = $(".viewer-video"); if (vbox) vbox.dataset.vr = hit.vr ? "1" : hit.vr === false ? "0" : "";
  const startAt = +hit.time || 0;
  v.src = sceneStreamUrl(hit.stream);
  v.onloadedmetadata = () => {
    try { v.currentTime = Math.min(startAt, (v.duration || startAt) - 0.1); } catch {}
    renderHeat(hit);
  };
  v.onclick = () => { if (v.paused) v.play().catch(() => {}); else v.pause(); }; // click video = play/pause
  v.play().catch(() => {});
  wireViewerTransport(v);
  $("#viewer-prev").onclick = prevViewer;
  $("#viewer-next").onclick = nextViewer;
  $("#viewer-similar").onclick = similarFromViewer;
  $("#viewer-save").onclick = () => saveMoment(hit.scene_id, v.currentTime);
  $("#viewer-up").onclick = (e) => thumb(hit.key, v.currentTime, 1, hit.scene_id, e.currentTarget);
  $("#viewer-down").onclick = (e) => thumb(hit.key, v.currentTime, 0, hit.scene_id, e.currentTarget);
  try { $("#viewer-stash").href = new URL(hit.stream, location.href).origin + "/scenes/" + hit.scene_id; }
  catch { $("#viewer-stash").href = "#"; }
  loadViewerMeta(hit.scene_id);
  cxlSetup(v, String(hit.scene_id));
  api(`/api/scene/${encodeURIComponent(hit.scene_id)}/picks`).then((picks) => {
    if (currentHit === hit && picks.some((p) => p.score != null)) pickSetup(v, hit.scene_id, picks, $(".viewer-video"), $("#viewer-heat"));
  }).catch(() => {});
}
function closeViewer() {
  const V = $("#viewer"), v = $("#viewer-v");
  if (cxM.v === v) cxmClose(false);
  try { v.pause(); } catch {}
  v.removeAttribute("src"); v.load(); V.hidden = true;
  cxlResume();                                             // Review's scene behind it, if its concepts hadn't come yet
}
$("#viewer-close").addEventListener("click", closeViewer);
$("#viewer-heat").addEventListener("click", (e) => {
  const v = $("#viewer-v"); if (!v.duration) return;
  const r = e.currentTarget.getBoundingClientRect();
  v.currentTime = ((e.clientX - r.left) / r.width) * v.duration;
});
document.addEventListener("keydown", (e) => {
  if ($("#viewer").hidden) return;
  const v = $("#viewer-v");
  if (e.key === "Escape") closeViewer();
  else if (e.key === "ArrowRight") nextViewer();
  else if (e.key === "ArrowLeft") prevViewer();
  else if (e.key === " ") { e.preventDefault(); if (v.paused) v.play().catch(() => {}); else v.pause(); }
  else if (e.key === "s" || e.key === "S") saveMoment(currentHit?.scene_id, v.currentTime);
  else if (e.key === "m" || e.key === "M") $("#viewer-mute").click();
});
$("#btn-text").addEventListener("click", textSearch);
$("#q").addEventListener("keydown", (e) => { if (e.key === "Enter") textSearch(); });
wireToggle("#toggle-search-adv", "#search-adv", null);

// hand the current results to the megaboard: each tile starts at its matched
// moment (the stream URL already carries start=<time>). Passed via localStorage
// (same origin) so we don't clobber the saved apex playlist.json.
const BOARD_CLIP_SECONDS = 20;
function hitsToApexes(hits) {
  return (hits || []).filter((h) => h.scene_id && h.stream).map((h) => {
    // prefer the server's smart, content-aware clip length (clip_span);
    // fall back to the fixed BOARD_CLIP_SECONDS for older payloads.
    const dur = (Number.isFinite(+h.duration) && +h.duration > 0) ? +h.duration : BOARD_CLIP_SECONDS;
    return {
      scene_id: h.scene_id, start: +h.time, end: +h.time + dur,
      duration: dur, url: h.stream, score: h.score ?? 1, title: h.title || "",
    };
  });
}
function sendToMegaboard(hits, storeKey, src) {
  const apexes = hitsToApexes(hits);
  if (!apexes.length) { toast("Nothing playable to send to the megaboard yet"); return; }
  localStorage.setItem(storeKey, JSON.stringify({ tag: src, count: apexes.length, apexes }));
  window.open("/megaboard/?src=" + src, "_blank");
}
// soft net: no hard cap, but confirm before committing a very large set
const SOFT_MAX = 2000;
function bigSetOk(n, verb) {
  if (n <= SOFT_MAX) return true;
  return confirm(`This will ${verb} ${n.toLocaleString()} moments (~${Math.round(n * 0.2)} KB` +
    `${n > 8000 ? " — that's a lot" : ""}). Continue?`);
}
$("#btn-board-search").addEventListener("click", () => {
  if (!lastHits.length) return;
  if (!bigSetOk(lastHits.length, "play")) return;
  if (currentContext.slug) return void window.open(`/megaboard/?src=concept&key=${encodeURIComponent(currentContext.slug)}`, "_blank");
  // for a text search, let the board RE-FETCH the full set (no localStorage cap)
  if (currentContext.kind === "text" && currentContext.q) {
    const { min, per, neg } = searchParams();
    const qs = new URLSearchParams({ src: "search", q: currentContext.q, per_scene: per, neg: neg, top_k: currentContext.concept ? 20000 : 1000 });
    if (min > 0 && !(currentContext.concept && min <= +$("#match-min").min)) qs.set("min_score", min);   // (left at "everything": the board plays them all)
    if ($("#taste-toggle").checked) qs.set("taste", "true");
    window.open("/megaboard/?" + qs.toString(), "_blank");
  } else {
    sendToMegaboard(lastHits, "mb_search", "search");   // frame-similar / small: snapshot
  }
});
$("#btn-save-collection").addEventListener("click", async () => {
  if (!lastHits.length) return;
  if (!bigSetOk(lastHits.length, "save")) return;
  const apexes = hitsToApexes(lastHits);
  if (!apexes.length) return;
  const name = prompt("Name this playlist:");
  if (!name) return;
  // remember how it was built (query + filters) for a future refresh
  const meta = currentContext.kind === "text"
    ? { query: currentContext.q, params: searchParams() } : {};
  try {
    const r = await api("/api/collection", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ name, apexes, ...meta }),
    });
    toast(`Saved "${r.name}" (${r.count} moments)`); refreshCollections();
  } catch (e) { toast(e.message, true); }
});
async function refreshCollections() {
  try {
    const { collections } = await api("/api/collections");
    const el = $("#collections");
    el.innerHTML = collections.length
      ? "<div class='dim' style='margin:8px 0 4px'>Playlists</div><div class='pl-grid'>" + collections.map((c) =>
          `<div class="coll-row pl-card" data-safe="${esc(c.safe)}" data-name="${esc(c.name)}">
            <a class="pl-cover" href="/megaboard/?collection=${encodeURIComponent(c.safe)}" target="_blank" title="Play on megaboard">
              ${c.thumb ? `<img data-lsrc="${c.thumb}" onerror="this.style.display='none'" />` : ""}
              <span class="pl-play">▶</span>
            </a>
            <div class="pl-meta">
              <span class="pl-name" title="${esc(c.name)}">${c.live ? '<span class="pl-live" title="Live — re-derives on open">🔴</span> ' : ""}${esc(c.name)}</span>
              <span class="dim pl-count">${c.live ? "live" : c.count + " moments"}</span>
              <span class="pl-actions">
                <button class="coll-rename" title="Rename">✏️</button>
                <button class="coll-export" title="Export to a video file">⬇</button>
                <button class="coll-del" title="Delete">🗑</button>
              </span>
            </div>
          </div>`).join("") + "</div>"
      : "";
  } catch {}
}
// --- Performers tab: leaderboard + best-of collections ----------------------
let perfLoaded = false;
// --- Performers: every performer in Stash, searchable, with cached pictures ----
// The directory (/api/performers/directory) is small enough to hold in the
// browser, so search, filters and sorting are instant; the grid is built 60
// cards at a time as you scroll.
let perfDir = [], perfList = [], perfShown = 0, perfDirTries = 0;
const perfFilters = new Set();
const pfold = (t) => String(t || "").normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
function perfSet(d) {
  perfDir = d.performers || [];
  perfDir.forEach((p) => { p._names = [p.name, ...(p.aliases || [])].map(fold); });
  perfAffinities = perfDir.map((p) => p.taste && p.taste.affinity).filter((a) => a != null).sort((x, y) => y - x);
}
async function openPerformers(refresh, quiet = false) {
  const grid = $("#perf-grid"); if (!grid) return;
  loadConcepts();                      // "Most <concept>" in the sort
  if (!quiet) showPerfDetail(false);   // land on the directory — but a background re-read never closes her page
  if (perfLoaded && !refresh) { renderPerformers(); return; }
  if (!perfDir.length) {
    const hit = !refresh && await swrPeek("/api/performers/directory");   // last visit's directory, at once
    if (hit) { perfSet(hit.data); renderPerformers(); }
    else grid.innerHTML = '<p class="dim">Reading performers…</p>';
  }
  try {
    const d = await api("/api/performers/directory" + (refresh ? "?refresh=true" : ""));
    perfSet(d);
    perfLoaded = true;
    renderPerformers();
    // Peaks' own figures (moments, taste) are built in the background the first time
    const again = !d.stats_ready || d.photos_missing;
    if (again && perfDirTries++ < 12) setTimeout(() => { perfLoaded = false; if ($("#performers.active")) openPerformers(false, true); else perfLoaded = true; }, 6000);
    else perfDirTries = 0;
  } catch (e) { grid.innerHTML = `<p class="dim">${esc(e.message)}</p>`; }
}
// a performer's taste in words: where she ranks among all your performers
let perfAffinities = [];     // every performer's mean taste, best first
function perfTasteHTML(aff, { cls = "perf-taste" } = {}) {
  if (aff == null) return "";
  const p = Math.round(aff * 100) + "%";
  if (!perfAffinities.length) return `<span class="${cls}" title="mean taste affinity">★ ${p}</span>`;
  const at = perfAffinities.findIndex((a) => a <= aff);
  const [k, w] = W.rank((at < 0 ? perfAffinities.length : at) / perfAffinities.length);
  return `<span class="${cls} rk-${k}" title="Mean taste ${p} — ranked ${at + 1} of ${perfAffinities.length} performers">★ ${esc(w)}${fig(p)}</span>`;
}
function perfPhotoURL(p) {
  if (!p.photo && !p.lib && !p.img) return "";
  return `/api/performer/${encodeURIComponent(p.id)}/photo?v=${p.photo || 0}`;
}
function perfInitials(name) {
  return esc(String(name || "?").split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0]).join("").toUpperCase());
}
function perfPicHTML(p, { clip = true } = {}) {
  const url = perfPhotoURL(p);
  const img = url ? `<img data-lsrc="${url}" alt="" onerror="this.remove()" />` : "";
  const hover = clip && p.clip ? `<video class="perf-hover" muted loop playsinline preload="none" data-stream="${esc(p.clip)}"></video>` : "";
  return `<div class="pf-pic"><span class="pf-initials">${perfInitials(p.name)}</span>${img}${hover}${p.fav ? '<span class="pf-fav" title="Favourite in Stash">♥</span>' : ""}</div>`;
}
// her record + taste in plain words (figures small beside them)
function perfWordsHTML(p) {
  const bits = [];
  if (p.record) bits.push(`<span class="wr-${p.record.tone}" title="Your grades: ${p.record.n} scenes · kept ${Math.round(p.record.keep * 100)}% · ${Math.round(p.record.top * 100)}% ${esc(className("exceptionnelle"))}+">${esc(p.record.verdict)}</span>`);
  if (p.taste) bits.push(`<span class="rk-${p.taste.key}" title="Mean taste ${Math.round(p.taste.affinity * 100)}%">★ ${esc(p.taste.word)}</span>`);
  return bits.length ? `<div class="pf-words">${bits.join(" · ")}</div>` : "";
}
function perfCardHTML(p, q = "") {
  const alias = q && !pfold(p.name).includes(q) ? (p.aliases || []).find((a) => pfold(a).includes(q)) : null;
  const counts = [p.scenes ? `${p.scenes.toLocaleString()} scene${p.scenes === 1 ? "" : "s"}` : "", p.lib ? `${p.lib.toLocaleString()} in Peaks` : ""].filter(Boolean).join(" · ");
  return `<div class="pf-card perf-card" data-id="${esc(p.id)}" data-name="${esc(p.name)}">
    ${perfPicHTML(p)}
    <div class="pf-quick"><button class="perf-best" title="Her best moments">⭐ Best</button><button class="perf-play" title="Endless megaboard channel">▶ Board</button><button class="perf-reel" title="Export a single video of her top 300 moments">⬇</button></div>
    <div class="pf-info">
      <div class="pf-name" title="${esc(p.name)}">${esc(p.name)}</div>
      ${alias ? `<div class="pf-alias">aka ${esc(alias)}</div>` : ""}
      ${perfWordsHTML(p)}
      ${counts ? `<div class="pf-counts">${counts}</div>` : ""}
    </div>
  </div>`;
}
// search: prefix of a name/alias > start of a word > anywhere; then more scenes first
function perfMatch(p, q) {
  let best = 0;
  for (const n of p._names) {
    if (n.startsWith(q)) best = Math.max(best, 3);
    else if (n.includes(" " + q) || n.includes("-" + q)) best = Math.max(best, 2);
    else if (n.includes(q)) best = Math.max(best, 1);
  }
  return best;
}
const VERDICT_RANK = { "a favourite": 6, "a good bet": 5, "mixed": 4, "early days": 3, "hit and miss": 2, "usually a miss": 1 };
function perfSorted(list) {
  const sort = $("#perf-sort").value;
  const by = {
    taste: (p) => [p.taste ? p.taste.affinity : -9, p.lib, p.scenes],
    record: (p) => [p.record ? VERDICT_RANK[p.record.verdict] || 0 : -1, p.record ? p.record.n : 0, p.lib],
    scenes: (p) => [p.scenes, p.lib],
    added: (p) => [p.created || ""],
    az: null,
  }[sort] || (sort.startsWith("cx:") ? (p) => [perfCx.order[p.id] ?? -1, p.lib] : null);
  if (!by) return list.slice().sort((a, b) => a.name.localeCompare(b.name));
  return list.slice().sort((a, b) => {
    const x = by(a), y = by(b);
    for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return x[i] < y[i] ? 1 : -1;
    return a.name.localeCompare(b.name);
  });
}
function renderPerformers() {
  const grid = $("#perf-grid");
  const q = pfold(($("#perf-search")?.value || "").trim());
  const min = +($("#perf-min")?.value || 0);
  let list = perfDir.filter((p) => (!perfFilters.has("fav") || p.fav) && (!perfFilters.has("graded") || p.record)
    && (!perfFilters.has("lib") || p.lib) && p.scenes >= min);
  if (q) {
    const scored = list.map((p) => [perfMatch(p, q), p]).filter(([m]) => m > 0);
    scored.sort((a, b) => b[0] - a[0] || b[1].lib - a[1].lib || b[1].scenes - a[1].scenes);
    list = scored.map(([, p]) => p);
  } else list = perfSorted(list);
  perfList = list; perfShown = 0;
  const browsing = !q && !perfFilters.size && !min;
  $("#perf-sections").innerHTML = browsing ? perfSectionsHTML() : "";
  wirePerfHover($("#perf-sections"));
  $("#perf-gridtitle").textContent = q ? "Results" : browsing ? "Everyone" : "Matching";
  $("#perf-count").textContent = `${list.length.toLocaleString()} of ${perfDir.length.toLocaleString()}`;
  $("#perf-sub").textContent = `${perfDir.length.toLocaleString()} in your Stash · ${perfDir.filter((p) => p.lib).length.toLocaleString()} with scenes in Peaks`;
  grid.innerHTML = list.length ? "" : `<p class="dim">${q ? `No one matches “${esc(q)}”.` : "No performers match these filters."}</p>`;
  perfMore();
}
function perfMore() {
  const grid = $("#perf-grid"), q = pfold(($("#perf-search")?.value || "").trim());
  if (perfShown >= perfList.length) return;
  const next = perfList.slice(perfShown, perfShown + 60);
  perfShown += next.length;
  grid.insertAdjacentHTML("beforeend", next.map((p) => perfCardHTML(p, q)).join(""));
  wirePerfHover(grid);
}
new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting) && $("#performers.active") && !$("#perf-home").hidden) perfMore(); },
  { rootMargin: "800px" }).observe($("#perf-more"));
function perfSectionsHTML() {
  const row = (title, sub, list) => list.length ? `<div class="pf-section"><h3>${title}</h3><div class="dim">${sub}</div>
    <div class="pf-row">${list.slice(0, 16).map((p) => perfCardHTML(p)).join("")}</div></div>` : "";
  const favs = perfDir.filter((p) => (p.record && p.record.verdict === "a favourite") || p.fav)
    .sort((a, b) => (b.record ? b.record.n : 0) - (a.record ? a.record.n : 0));
  const fresh = perfDir.filter((p) => p.new_to_you).sort((a, b) => b.lib - a.lib);
  const stale = perfDir.filter((p) => p.stale).sort((a, b) => (b.last_seen_days ?? 9999) - (a.last_seen_days ?? 9999));
  return row("Your favourites", "the performers you grade highest, and your ♥ in Stash", favs)
    + row("New to you", "in scenes added lately — nothing graded yet", fresh)
    + row("Not seen in a while", "ones you grade well that the megaboard hasn't shown you in two months", stale);
}
function wirePerfHover(container) {
  container.querySelectorAll(".perf-card, .perf-hero, .pf-detail-head").forEach((card) => {
    const v = card.querySelector(".perf-hover"); if (!v || v.dataset.wired) return;
    v.dataset.wired = "1";
    card.addEventListener("mouseenter", () => { if (!v.src) v.src = v.dataset.stream; v.style.opacity = 1; v.play().catch(() => {}); });
    card.addEventListener("mouseleave", () => { v.pause(); v.style.opacity = 0; });
  });
}
async function performerBestOf(id, name, query = "") {
  query = (query || "").trim();
  setActiveView("explore");
  const g = fdStart({ kind: "performer", name: `Best of ${name}` });
  currentContext = { kind: "performer", id, name, query };
  $("#results").innerHTML = `<p class="dim">Finding ${esc(name)}'s best moments…</p>`;
  const qs = new URLSearchParams({ per_scene: 6, count: 500 });
  if (id) qs.set("id", id);
  if (name) qs.set("name", name);   // resolve by id or by name; name also labels the result
  if (query) qs.set("query", query);
  try {
    const d = await api("/api/performer/best?" + qs.toString());
    if (g !== fd.gen) return;
    fd.trail[fd.at].items = searchResults = d.items; fdSize(); $("#fd-next").hidden = $("#fd-order").hidden = true; $("#match-w").hidden = false; $("#results-bar").hidden = false; $("#rb-peak-wrap").hidden = true; $("#match-min").value = $("#match-min").min = 0; $("#match-min-val").textContent = "0%";
    renderHits(d.items, null, PREVIEW_MAX);
    $("#search-count").textContent = `${(d.items || []).length.toLocaleString()} best moments for ${d.performer || name}` +
      (query ? ` · focus: ${query}` : "") + " — Save playlist to keep them";
    if (!d.items.length) toast(`No embedded moments for ${name}`);
  } catch (e) { toast(e.message, true); }
}
function playPerformerBoard(id, name, query = "") {
  const qs = new URLSearchParams({ src: "performer", id: id || "", name: name || "" });
  if ((query || "").trim()) qs.set("pq", query.trim());
  window.open("/megaboard/?" + qs.toString(), "_blank");
}
// one-click: stitch a performer's top-N taste-ranked moments into a single video.
// Reuses the reel builder, so it honors the Export-quality setting (mixed sources
// → re-encode). The finished file lands under Megaboard → Exported videos.
async function exportPerformerReel(id, name, count = 300) {
  if (!confirm(`Export ${name}'s top ${count} moments as one video?\n\n` +
    `This stitches clips from many scenes and re-encodes to your current ` +
    `Export-quality setting (Settings → Export quality), so it can take a while. ` +
    `The file appears under Megaboard → Exported videos when done.`)) return;
  const qs = new URLSearchParams({ count });
  if (id) qs.set("id", id);
  if (name) qs.set("name", name);
  try {
    const j = await api("/api/performer/reel?" + qs.toString(), { method: "POST" });
    toast(`Building ${name}'s top ${count}… (Megaboard → Exported videos when ready)`);
    if (j && j.id) pollPerformerReel(j.id, name);
  } catch (e) { toast(e.message, true); }
}
async function pollPerformerReel(id, name) {
  try {
    const j = await api("/api/jobs/" + id);
    if (j.status === "running") return setTimeout(() => pollPerformerReel(id, name), 3000);
    if (j.status === "error") toast(`${name}'s reel failed: ${j.error}`, true);
    else if (j.status === "cancelled") toast(`${name}'s reel stopped.`);
    else {
      const r = j.result || {};
      toast(`✅ ${name}'s reel ready: ${r.clips || "?"} clips → Megaboard → Exported videos`);
    }
  } catch { /* transient; the job still finishes server-side and shows in the reel list */ }
}
$("#perf-home")?.addEventListener("click", (e) => {
  const card = e.target.closest(".perf-card"); if (!card) return;
  const { id, name } = card.dataset;
  if (e.target.closest(".perf-best")) performerBestOf(id, name);
  else if (e.target.closest(".perf-play")) playPerformerBoard(id, name);
  else if (e.target.closest(".perf-reel")) exportPerformerReel(id, name);
  else openPerformerDetail(id);   // the card itself → her page
});
let perfSearchT = null;
$("#perf-search")?.addEventListener("input", () => {   // live: every keystroke (lightly debounced)
  clearTimeout(perfSearchT); perfSearchT = setTimeout(renderPerformers, 60);
});
$("#perf-search")?.addEventListener("keydown", (e) => {
  if (e.key === "Enter") { const first = perfList[0]; if (first) openPerformerDetail(first.id); }
  if (e.key === "Escape") { e.target.value = ""; renderPerformers(); }
});
document.querySelectorAll(".pf-f").forEach((b) => b.addEventListener("click", () => {
  const f = b.dataset.f; perfFilters.has(f) ? perfFilters.delete(f) : perfFilters.add(f);
  b.classList.toggle("on", perfFilters.has(f)); renderPerformers();
}));
$("#perf-min")?.addEventListener("change", renderPerformers);
const perfCx = { slug: null, order: {} };                 // "Most <concept> first": how each compares with the others
$("#perf-sort")?.addEventListener("change", async (e) => {
  const v = e.target.value;
  if (v.startsWith("cx:")) {
    try { const d = await apiSoon("/api/performers/by-concept?slug=" + encodeURIComponent(v.slice(3))); if (e.target.value !== v) return; Object.assign(perfCx, { slug: v.slice(3), order: d.order }); }
    catch (err) { return toast(err.message, true); }
    if (!Object.keys(perfCx.order).length) toast("Peaks is still working that concept out. Try again in a minute.");
  }
  renderPerformers();
});
$("#btn-perf-refresh")?.addEventListener("click", () => openPerformers(true));
$("#btn-perf-roulette")?.addEventListener("click", async () => {
  try { const r = await api("/api/performer/roulette"); if (r.id) playPerformerBoard(r.id, r.name); else toast("No performers yet"); }
  catch (e) { toast(e.message, true); }
});
$("#btn-perf-hof")?.addEventListener("click", async () => {
  if (!confirm("Auto-build best-of playlists for your top 10 performers?")) return;
  $("#perf-status").textContent = "building hall of fame…";
  try { const r = await api("/api/performers/hall-of-fame", { method: "POST" }); $("#perf-status").textContent = `🏆 created ${r.created.length} playlists`; refreshCollections(); }
  catch (e) { toast(e.message, true); $("#perf-status").textContent = ""; }
});

// --- performer detail page --------------------------------------------------
function showPerfDetail(on) {
  $("#perf-home").hidden = on; $("#perf-detail").hidden = !on;
  document.querySelector("#performers .pf-bar").hidden = on;
}
async function openPerformerDetail(id) {
  const box = $("#perf-detail");
  setActiveView("performers");
  showPerfDetail(true);
  box.innerHTML = '<p class="dim">Loading…</p>';
  // her library facts come fast; the moments (taste ranking) can take a moment longer
  const [prof, det] = await Promise.all([
    api(`/api/performer/${encodeURIComponent(id)}/profile`).catch(() => null),
    api("/api/performer/detail?id=" + encodeURIComponent(id)).catch(() => null),
  ]);
  if (!prof && !det) { box.innerHTML = '<p class="dim">Couldn\'t load this performer.</p>'; return; }
  renderPerfDetail(det || { id, performer: prof.name, items: [], stats: {} }, prof || {});
}
// what a performer is strongest in, next to your other performers, and who has the same mix
async function loadPerfConcepts(id) {
  const box = $("#pd-cx"); if (!box) return;
  let d; try { d = await apiSoon(`/api/performer/${encodeURIComponent(id)}/concepts`); } catch { return; }
  if (!box.isConnected || box.dataset.pid !== String(id) || !d.ready) return;
  if (d.scenes < d.need) { box.innerHTML = `<h3>Strongest in</h3><p class="dim small">Peaks has looked at ${plural(d.scenes, "scene")} so far, and needs ${d.need} to compare with your other performers.</p>`; return; }
  const strong = d.strong.map((x) => `<button class="pcx" data-pid="${esc(String(id))}" data-pcx="${esc(x.slug)}" title="Play these moments">${x.thumb ? `<img data-lsrc="${esc(x.thumb)}&size=640" alt="" />` : ""}<b>${esc(x.name)}</b><i><i style="width:${Math.round(100 * x.above)}%"></i></i><span>more than ${Math.min(99, Math.round(100 * x.above))}% of your performers</span></button>`).join("");
  const same = d.same.map((p) => { const pp = perfDir.find((x) => x.id === String(p.id)) || { id: p.id, name: p.name, lib: 1 };
    return `<button class="pd-sim" data-id="${esc(p.id)}" title="${esc(p.both.length ? `Both strong in ${p.both.join(" and ")}` : "A similar mix")}">${perfPicHTML(pp, { clip: false })}<span>${esc(p.name)}</span></button>`; }).join("");
  box.innerHTML = `<h3>Strongest in <span class="dim small">your concepts, next to your other performers</span></h3>${strong ? `<div class="pcx-g">${strong}</div>` : '<p class="dim small">Nothing stands out: about like your other performers in all of your concepts.</p>'}
    ${same ? `<h3>Same mix <span class="dim small">strong in the same concepts</span></h3><div class="pd-similar">${same}</div>` : ""}`;
  box.querySelectorAll(".pd-sim").forEach((b) => b.onclick = () => openPerformerDetail(b.dataset.id));
}
const PF_TIERS = ["merveilleuse", "legendaire", "exceptionnelle", "anomaly", "unreviewed", "rejected"];   // best first
function renderPerfDetail(d, prof = {}) {
  const box = $("#perf-detail");
  const items = d.items || [];
  const s = d.stats || {};
  const me = perfDir.find((p) => p.id === String(d.id)) || { id: String(d.id), name: d.performer || prof.name, photo: prof.photo, lib: 1, fav: prof.fav };
  const name = d.performer || prof.name || me.name || "performer";
  const stream = items[0] && items[0].stream;
  const dist = d.distribution ? sparkHTML(d.distribution.counts) : "";
  const sim = (d.similar || []).map((p) => {
    const pp = perfDir.find((x) => x.id === String(p.id)) || { id: p.id, name: p.name, lib: 1 };
    return `<button class="pd-sim" data-id="${esc(p.id)}">${perfPicHTML(pp, { clip: false })}<span>${esc(p.name)}</span></button>`;
  }).join("");
  const r = prof.record;
  const tiers = prof.tiers || {};
  const total = Object.values(tiers).reduce((a, b) => a + b, 0) || 1;
  const bars = PF_TIERS.filter((t) => tiers[t]).map((t) =>
    `<i class="tier-bg-${t}" style="width:${(100 * tiers[t] / total).toFixed(1)}%" title="${esc(TIER_NAMES[t] || t)}: ${tiers[t]}"></i>`).join("");
  const tally = PF_TIERS.filter((t) => tiers[t]).map((t) => `${tierChip(t)} ${tiers[t]}`).join(" · ");
  const record = r ? `<div class="pf-record"><b class="wr-${r.tone}">${esc(cap(r.verdict))}</b> — of ${r.n} graded, you kept ${esc(r.keep_words)}${fig(Math.round(r.keep * 100) + "%")},
      and ${esc(r.top_words)} were ${esc(className("exceptionnelle"))} or better${fig(Math.round(r.top * 100) + "%")}.</div>`
    : `<div class="pf-record dim">No graded scenes yet — her record starts with your first grade.</div>`;
  const studios = (prof.studios || []).map((x) => `<button class="cat-chip pf-studio" data-studio="${esc(x.name)}">${esc(x.name)} <span class="n">${x.n}</span></button>`).join("");
  const scenes = (prof.scenes || []).length ? `<div class="scene-cards" data-cards></div>` : "";
  box.innerHTML = `
    <div class="row"><button id="pd-back" class="ghost">← Performers</button></div>
    <div class="pf-detail-head">
      <div>
        ${perfPicHTML({ ...me, clip: stream }, { clip: !!stream })}
        <div class="row" style="margin-top:8px"><button id="pd-pick" class="btn sm">🖼 Choose picture</button></div>
      </div>
      <div class="pd-info">
        <h2>${esc(name)}${me.fav ? ' <span class="pf-favtxt" title="Favourite in Stash">♥</span>' : ""}</h2>
        <div class="pcrit-box" id="pd-crit" data-pid="${esc(String(d.id))}">${pcritHTML({})}</div>
        ${(prof.aliases || []).length ? `<div class="dim small">also known as ${esc(prof.aliases.slice(0, 6).join(", "))}</div>` : ""}
        ${record}
        ${bars ? `<div class="pf-tierbars">${bars}</div><div class="small">${tally}</div>` : ""}
        <div class="pd-stats" style="margin-top:8px">
          ${s.moments ? `<span class="pd-stat">moments <b>${(s.moments || 0).toLocaleString()}</b></span>` : ""}
          ${s.affinity != null ? `<span class="pd-stat">taste <b>${perfTasteHTML(s.affinity, { cls: "" })}</b></span>` : ""}
        </div>
        ${dist ? `<div class="dim" style="margin-top:6px">how on-taste her moments are</div>${dist}` : ""}
        <div class="pf-focus"><input id="pd-focus" class="search" placeholder="Her best, focused on… (e.g. lingerie) — optional" />
          <button id="pd-bestof" class="btn pri">⭐ Best of</button></div>
        <div class="perf-actions" style="margin-top:10px">
          <button id="pd-vault" class="btn" title="Their scenes for ${esc(gradeName("merveilleuse"))}, without showing the grades they have now">Judge these blind</button>
          <button id="pd-board" class="ghost" title="Her best moments on the megaboard, endlessly">▶ Megaboard</button>
          <button id="pd-best" class="ghost">💾 Save best-of</button>
          <button id="pd-reel" class="ghost" title="Export a single video of her top 300 taste-ranked moments">⬇ Reel</button>
          <button id="pd-compare" class="ghost">⚔ Compare</button>
          <button id="pd-catalogue" class="ghost">☰ Her scenes in Catalogue</button>
        </div>
      </div>
    </div>
    ${studios ? `<h3 style="margin:18px 0 0">Studios</h3><div class="pf-studios">${studios}</div>` : ""}
    <div id="pd-cx" data-pid="${esc(String(d.id))}"></div>
    <div id="pd-costars"></div>
    <div id="pd-uncredited"></div>
    <div id="pd-grab" data-pid="${esc(String(d.id))}"></div>
    ${sim ? `<h3 style="margin:18px 0 6px">If you like her, try…</h3><div class="pd-similar">${sim}</div>` : ""}
    ${items.length ? `<h3 style="margin:18px 0 6px">Her best moments</h3><div id="pd-strip" class="grid"></div>` : ""}
    ${scenes ? `<h3 style="margin:18px 0 6px">Her scenes <span class="dim small">${(prof.scenes || []).length} · best first</span></h3>${scenes}` : ""}`;
  if (items.length) renderHits(items, $("#pd-strip"), 60);   // sets lastHits to her best (for save/play)
  wirePerfHover(box);
  const focus = () => $("#pd-focus").value;
  $("#pd-back").onclick = () => showPerfDetail(false);
  $("#pd-bestof").onclick = () => performerBestOf(d.id, name, focus());
  $("#pd-focus").onkeydown = (e) => { if (e.key === "Enter") performerBestOf(d.id, name, focus()); };
  $("#pd-board").onclick = () => playPerformerBoard(d.id, name, focus());
  $("#pd-reel").onclick = () => exportPerformerReel(d.id, name);
  $("#pd-best").onclick = () => saveCollectionPrompt(items, `${name} — best of`);
  $("#pd-compare").onclick = () => addToCompare(d.id, name);
  $("#pd-pick").onclick = () => openPhotoPicker(d.id, name);
  $("#pd-catalogue").onclick = () => openCatWith({ performer_ids: [String(d.id)], pnames: [name] });
  box.querySelectorAll(".pd-sim").forEach((b) => b.onclick = () => openPerformerDetail(b.dataset.id));
  box.querySelectorAll(".pf-studio").forEach((b) => b.onclick = () => openCatWith({ performer_ids: [String(d.id)], pnames: [name], studios: [b.dataset.studio] }));
  wireSceneCards(box, prof.scenes || []);
  loadCostars(d.id, name);
  loadPerfCrit(d.id);
  loadPerfConcepts(d.id);
  loadUncredited(d.id, name);
  loadPerfGrab(d.id, name);
}
// her missing scenes in 4K: Find (StashDB → Prowlarr, in the background), then Grab all on a confirmed click
const pgBytes = (b) => { const g = (b || 0) / 1e9; return g >= 1000 ? `${(g / 1000).toFixed(2)} TB` : `${g.toFixed(g < 10 ? 1 : 0)} GB`; };
const pgUntick = new Set();   // scenes you unticked (kept while the list refreshes during a Find)
async function loadPerfGrab(pid, name) {
  const box = $("#pd-grab"); if (!box || box.dataset.pid !== String(pid)) return;   // (a poll after leaving her page)
  let d;
  try { d = await api(`/api/performer/${encodeURIComponent(pid)}/grab`); } catch (e) { box.innerHTML = ""; return; }
  if ($("#pd-grab") !== box) return;                                     // left her page
  const run = d.running && d.running.args && String(d.running.args.pid) === String(pid) ? d.running : null;
  const inLine = (d.queue || []).indexOf(String(pid));          // waiting behind other performers' searches
  const head = `<h3 style="margin:18px 0 6px">Her missing scenes in 4K
      <span class="dim small">${d.at ? "checked " + new Date(d.at * 1000).toLocaleDateString() : "StashDB scenes you don't have, live 4K copies only"}</span></h3>`;
  let body = "";
  if (run) {
    const p = run.progress || {};
    body = `<p class="dim">Searching… ${p.total ? `${p.done} of ${p.total} searches` : "getting her scene list"} — you can leave this page; what's found so far can be grabbed now.
      You'll get a note in <a href="#" data-go="activity">Activity</a> when it's done.</p>`;
    setTimeout(() => { if (!document.hidden) loadPerfGrab(pid, name); }, 5000);
  } else if (inLine >= 0) {
    const who = d.running && d.running.progress && d.running.progress.who;
    body = `<p class="dim">In line for a search — ${inLine ? `${inLine} performer${inLine > 1 ? "s" : ""} ahead of her` : "next"}${who ? ` (searching ${esc(who)} now)` : ""}.
      You can leave this page; you'll get a note in <a href="#" data-go="activity">Activity</a> when hers is done.
      <button class="btn sm ghost" id="pg-unqueue">Take her out of line</button></p>`;
    setTimeout(() => { if (!document.hidden) loadPerfGrab(pid, name); }, 15000);
  }
  if (inLine >= 0 && !run) { /* the line note above says it all */ } else if (d.unlinked && !run) {
    body = `<p class="dim">${esc(name)} isn't linked to StashDB in your Stash — link her there (her Stash page → Edit → Stash IDs), then Find.</p>`;
  } else if (d.at) {
    const ready = d.items.filter((x) => x.state === "ready"), got = d.items.filter((x) => x.state === "grabbed"),
      no4k = d.items.filter((x) => x.state === "no4k");
    const row = (x, tick) => `<label class="pg-row${tick ? "" : " dim"}">
        ${tick ? `<input type="checkbox" class="pg-tick" data-id="${esc(x.id)}" data-size="${x.release.size || 0}" ${pgUntick.has(x.id) ? "" : "checked"} />` : "<span class=\"pg-pad\"></span>"}
        <span class="pg-t"><b>${esc(x.title || "(untitled)")}</b> <span class="dim small">${esc(x.studio || "")} · ${esc(x.date || "")}</span></span>
        <span class="small">${x.release ? `${pgBytes(x.release.size)} · ${x.release.seeders} seeders` : ""}${tick ? "" : " · grabbed"}</span></label>`;
    body += (d.items.length || run ? "" : `<p class="dim">You have every scene of hers StashDB knows. 🎉</p>`)
      + (ready.length ? `<div class="pg-list">${ready.map((x) => row(x, true)).join("")}</div>` : (d.items.length ? `<p class="dim">No live 4K copies to grab right now.</p>` : ""))
      + (got.length ? `<details><summary class="small">${got.length} already grabbed</summary><div class="pg-list">${got.map((x) => row(x, false)).join("")}</div></details>` : "")
      + (no4k.length ? `<details><summary class="small">${no4k.length} ${run ? "without a 4K copy so far" : "with no live 4K copy yet"}</summary><div class="pg-list small">${no4k.map((x) =>
          `<div class="pg-row dim"><span class="pg-pad"></span><span class="pg-t">${esc(x.title || "(untitled)")} <span class="small">${esc(x.studio || "")} · ${esc(x.date || "")}</span></span>${x.error ? `<span class="small">search failed</span>` : ""}</div>`).join("")}</div></details>` : "")
      + (d.partial && !run ? `<p class="dim small">The last Find was stopped part-way — Find again for the rest.</p>` : "");
  }
  box.innerHTML = head + body + `<div class="row" style="margin-top:8px">
      <button id="pg-find" class="btn sm" ${run || inLine >= 0 ? "disabled" : ""} title="${d.running && !run ? "Another performer's search is running — she'll be put in line after it" : ""}">${d.at ? "🔎 Find again" : "🔎 Find missing scenes"}</button>
      ${d.ready ? `<button id="pg-grab" class="btn sm pri"></button>` : ""}<span id="pg-status" class="dim small"></span></div>`;
  const sum = () => {
    const t = [...box.querySelectorAll(".pg-tick:checked")];
    const b = $("#pg-grab"); if (!b) return t;
    b.textContent = `⬇ Grab all (${t.length} · ${pgBytes(t.reduce((a, x) => a + +x.dataset.size, 0))})`;
    b.disabled = !t.length; return t;
  };
  box.querySelectorAll(".pg-tick").forEach((c) => c.onchange = () => {   // remembered across the live refreshes
    if (c.checked) pgUntick.delete(c.dataset.id); else pgUntick.add(c.dataset.id); sum();
  }); sum();
  $("#pg-find").onclick = async () => {
    try {
      const r = await api(`/api/performer/${encodeURIComponent(pid)}/grab/find`, { method: "POST" });
      if (r.position > 1) toast(`${name} is in line — ${r.position - 1} search${r.position > 2 ? "es" : ""} ahead. You'll get a note in Activity when hers is done.`);
      loadPerfGrab(pid, name);
    } catch (e) { toast(e.message, true); }
  };
  if ($("#pg-unqueue")) $("#pg-unqueue").onclick = async () => {
    try { await api(`/api/performer/${encodeURIComponent(pid)}/grab/find`, { method: "DELETE" }); } catch (e) { toast(e.message, true); }
    loadPerfGrab(pid, name);
  };
  if ($("#pg-grab")) $("#pg-grab").onclick = async () => {
    const t = sum(); if (!t.length) return;
    const size = pgBytes(t.reduce((a, x) => a + +x.dataset.size, 0));
    if (!confirm(`Send ${t.length} 4K torrent(s) of ${name}'s scenes — ${size} — to your seedbox qBittorrent?`)) return;
    $("#pg-status").textContent = "adding…";
    try {
      const r = await api(`/api/performer/${encodeURIComponent(pid)}/grab`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ids: t.map((x) => x.dataset.id), confirm: true }) });
      toast(`Added ${r.grabbed} to qBittorrent${r.category ? ` (${r.category})` : ""}` + (r.failed.length ? ` · ${r.failed.length} failed: ${r.failed[0].error}` : ""), !!r.failed.length);
    } catch (e) { toast(e.message, true); }
    loadPerfGrab(pid, name);
  };
}
// scene covers (performer and studio pages): a page at a time, click to play
function wireSceneCards(box, scenes, per = 48) {
  const host = box.querySelector("[data-cards]"); if (!host) return;
  let shown = 0;
  const card = (x) => `<button class="scene-card" data-sid="${esc(x.scene_id)}" title="${esc(x.title)}">
      <span class="sc-img"><img data-lsrc="/api/scene/${encodeURIComponent(x.scene_id)}/cover" alt="" onerror="this.style.visibility='hidden'" /></span>
      <span class="sc-meta">${tierChip(x.tier)}<span class="sc-t">${esc(x.title)}</span></span>
      <span class="faint small">${esc([(x.date || "").slice(0, 4), x.studio || (x.performers || []).join(", ")].filter(Boolean).join(" · "))}</span></button>`;
  const more = () => {
    host.querySelector(".sc-more")?.remove();
    host.insertAdjacentHTML("beforeend", scenes.slice(shown, shown + per).map(card).join(""));
    shown = Math.min(scenes.length, shown + per);
    if (shown < scenes.length) host.insertAdjacentHTML("beforeend", `<button class="btn ghost sc-more">Show more (${scenes.length - shown})</button>`);
  };
  host.onclick = (e) => {
    if (e.target.closest(".sc-more")) { more(); return; }
    const c = e.target.closest(".scene-card"); if (!c) return;
    const x = scenes.find((y) => String(y.scene_id) === c.dataset.sid);
    if (x && x.stream) openViewer(sceneHit(x));
  };
  more();
}
// her face and body, rated once: applies to every scene she's in (Faces finds the uncredited ones)
const PCRIT_V = [[-1, "−"], [0, "ok"], [1, "+"], [2, "++"]];
function pcritHTML(r, head = true) {
  return (head ? `<div class="pcrit-h"><b>Your rating</b> <span class="faint small">— applies to every scene she's in (three of your five criteria)</span></div>` : "")
    + `<div class="pcrit">` + ["face", "body", "action"].map((a) =>
    `<span class="small" ${a === "action" ? 'title="Her enthusiasm, energy, passion — what she brings to a scene"' : ""}><b>${{ face: "Face", body: "Body", action: "Action" }[a]}</b> <span class="seg">${PCRIT_V.map(([v, t]) =>
      `<button class="${r[a] === v ? "on" : ""}" data-pcrit="${a}" data-v="${v}">${t}</button>`).join("")}</span></span>`).join("") + `</div>`;
}
async function loadPerfCrit(id) {
  const box = $("#pd-crit"); if (!box) return;
  let d; try { d = await api(`/api/performer/${encodeURIComponent(id)}/criteria`); } catch { return; }
  box.innerHTML = pcritHTML(d.ratings || {});
}
document.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-pcrit]"); if (!b) return;
  const box = b.closest("[data-pid]"), id = box && box.dataset.pid; if (!id) return;
  const on = b.classList.contains("on");
  try {
    const r = await api(`/api/performer/${encodeURIComponent(id)}/criteria`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ aspect: b.dataset.pcrit, value: on ? null : +b.dataset.v }) });
    if (box.id === "pd-crit") box.innerHTML = pcritHTML(r.ratings || {});
    else { rateP.ratings[id] = r.ratings || {}; box.outerHTML = rateTileHTML(rateP.list.find((p) => p.id === id)); }
  } catch (err) { toast(err.message, true); }
});
// --- Rate performers: face and body for many performers, fast ---------------------------------
const rateP = { ratings: {}, list: [], all: false };
function rateTileHTML(p) {
  const r = rateP.ratings[p.id] || {}, url = perfPhotoURL(p);
  const done = r.face != null && r.body != null && r.action != null;
  return `<div class="rate-tile ${done ? "done" : ""}" data-pid="${esc(p.id)}">
    <div class="rate-pic">${url ? `<img data-lsrc="${url}" alt="" onerror="this.style.visibility='hidden'" />` : `<span>${perfInitials(p.name)}</span>`}</div>
    <div class="rate-name"><b>${esc(p.name)}</b> <span class="faint small">${p.lib || 0} scene${p.lib === 1 ? "" : "s"}${done ? " · ✓" : ""}</span></div>
    ${pcritHTML(r, false)}</div>`;
}
async function openRatePerformers() {
  let dlg = $("#rate-dlg");
  if (!dlg) {
    dlg = document.createElement("dialog"); dlg.id = "rate-dlg"; dlg.className = "tl-dlg rate-dlg";
    document.body.appendChild(dlg);
    dlg.addEventListener("click", (e) => {
      if (e.target === dlg || e.target.closest("[data-rate-close]")) { dlg.close(); loadCritCard(); return; }
      const f = e.target.closest("[data-rate-all]"); if (f) { rateP.all = f.dataset.rateAll === "1"; renderRatePerformers(); }
    });
  }
  dlg.innerHTML = '<p class="dim">Loading your performers…</p>';
  if (!dlg.open) dlg.showModal();
  try {
    if (!perfDir.length) perfSet(await api("/api/performers/directory"));
    rateP.ratings = await api("/api/performers/criteria");
  } catch (e) { dlg.innerHTML = `<p class="dim">${esc(e.message)}</p><button class="btn sm" data-rate-close>Close</button>`; return; }
  // most-graded first: the performers whose scenes you've judged most
  const graded = (p) => Object.entries(p.tiers || {}).reduce((a, [t, n]) => a + (t === "unreviewed" ? 0 : n), 0);
  rateP.list = perfDir.filter((p) => p.lib > 0).sort((a, b) => graded(b) - graded(a) || (b.lib || 0) - (a.lib || 0));
  renderRatePerformers();
}
function renderRatePerformers() {
  const dlg = $("#rate-dlg"); if (!dlg) return;
  const rated = (p) => { const r = rateP.ratings[p.id] || {}; return r.face != null && r.body != null && r.action != null; };
  const n = rateP.list.filter(rated).length;
  const show = (rateP.all ? rateP.list : rateP.list.filter((p) => !rated(p))).slice(0, 120);
  dlg.innerHTML = `<div class="row between"><h3>Rate performers <span class="faint small">— ${n} of ${rateP.list.length} rated</span></h3>
      <span><span class="seg"><button class="${rateP.all ? "" : "on"}" data-rate-all="0">Unrated</button><button class="${rateP.all ? "on" : ""}" data-rate-all="1">All</button></span>
      <button class="btn sm ghost" data-rate-close>Done</button></span></div>
    <p class="faint small">Face, body and action (her enthusiasm), once per performer — it applies to every scene she's in. Most-graded first. One tap saves; tap again to clear.</p>
    <div class="rate-grid">${show.map(rateTileHTML).join("") || '<p class="faint">Everyone here is rated. 🎉</p>'}</div>`;
}
document.addEventListener("click", (e) => { if (e.target.closest("[data-rate-performers]")) { e.preventDefault(); openRatePerformers(); } });
// scenes her face is in that don't credit her (Faces) — one click adds her in Stash
async function loadUncredited(id, name) {
  const box = $("#pd-uncredited"); if (!box) return;
  let d; try { d = await api(`/api/performer/${encodeURIComponent(id)}/uncredited`); } catch { return; }
  if (!(d.scenes || []).length) return;
  box.innerHTML = `<h3 style="margin:18px 0 6px">May also be in <span class="faint small">— by face, not credited in Stash</span></h3>
    <div class="unc-grid">${d.scenes.map((s) => `<div class="unc" data-sid="${esc(s.scene_id)}">
      <img data-lsrc="${s.thumb}" alt="" onerror="this.style.visibility='hidden'" />
      <span class="small"><b>${esc(s.title)}</b> ${tierChip(s.tier)} · ${s.faces} faces</span>
      <span class="row"><button class="btn sm pri" data-unc-add="${esc(s.scene_id)}" data-pid="${esc(id)}">Add ${esc(name)}</button>
        <button class="btn sm ghost" data-unc-no="${esc(s.scene_id)}" data-pid="${esc(id)}" title="Not her — don't suggest again">✕</button></span></div>`).join("")}</div>`;
}
document.addEventListener("click", async (e) => {
  const a = e.target.closest("[data-unc-add],[data-unc-no]"); if (!a) return;
  const sid = a.dataset.uncAdd || a.dataset.uncNo, pid = a.dataset.pid;
  a.disabled = true;
  try {
    const body = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ performer_id: pid }) };
    if (a.dataset.uncAdd) { await api(`/api/scene/${encodeURIComponent(sid)}/performers/add`, body); toast("Added in Stash"); }
    else await api(`/api/orphans/${encodeURIComponent(sid)}/not-them`, body);
    a.closest(".unc")?.remove();
  } catch (err) { a.disabled = false; toast(err.message, true); }
});
// who she shares scenes with: click for the scenes with both of them
async function loadCostars(id, name) {
  const box = $("#pd-costars"); if (!box) return;
  let d; try { d = await api(`/api/performer/${encodeURIComponent(id)}/costars`); } catch { return; }
  const c = d.costars || [];
  if (!c.length) return;
  box.innerHTML = `<h3 style="margin:18px 0 6px">Often with</h3><div class="costars">${c.map((p) =>
    `<button class="costar" data-id="${esc(p.id)}" data-name="${esc(p.name)}" title="Scenes with ${esc(name)} and ${esc(p.name)} in the Catalogue">
      ${perfMiniPic(p)}<span>${esc(p.name)}</span><span class="faint small">${p.n}</span>
      <span class="costar-go" data-her title="${esc(p.name)}'s page">→</span></button>`).join("")}</div>`;
  box.querySelectorAll(".costar").forEach((b) => b.onclick = (e) => {
    if (e.target.closest("[data-her]")) { openPerformerDetail(b.dataset.id); return; }
    openCatWith({ performer_ids: [String(id), b.dataset.id], pnames: [name, b.dataset.name] });
  });
}
// --- Studios: every studio in the library, and a page per studio --------------------------
const st = { t: null, loaded: false };
function tierBarsHTML(tiers) {
  const total = Object.values(tiers || {}).reduce((a, b) => a + b, 0) || 1;
  return PF_TIERS.filter((t) => tiers[t]).map((t) =>
    `<i class="tier-bg-${t}" style="width:${(100 * tiers[t] / total).toFixed(1)}%" title="${esc(TIER_NAMES[t] || t)}: ${tiers[t]}"></i>`).join("");
}
function recordHTML(r, what) {
  return r ? `<div class="pf-record"><b class="wr-${r.tone}">${esc(cap(r.verdict))}</b> — of ${r.n} graded, you kept ${esc(r.keep_words)}${fig(Math.round(r.keep * 100) + "%")},
      and ${esc(r.top_words)} were ${esc(className("exceptionnelle"))} or better${fig(Math.round(r.top * 100) + "%")}.</div>`
    : `<div class="pf-record dim">No graded scenes yet — ${what} record starts with your first grade.</div>`;
}
async function openStudios() {
  $("#st-detail").hidden = true; $("#st-grid").hidden = false; $("#st-bar").hidden = false;
  const q = $("#st-search").value.trim();
  $("#st-status").textContent = "loading…";
  try { await swr("/api/studios?" + new URLSearchParams({ q, sort: $("#st-sort").value }), (d) => drawStudios(d, q)); }
  catch (e) { $("#st-grid").innerHTML = `<p class="dim">${esc(e.message)}</p>`; }
  $("#st-status").textContent = "";
  st.loaded = true;
}
function drawStudios(d, q) {
  $("#st-sub").textContent = q ? `${d.total} matching` : `${d.total} in your library`;
  $("#st-grid").innerHTML = d.studios.map((x) => `<button class="st-card" data-name="${esc(x.name)}">
      <span class="sc-img"><img data-lsrc="/api/scene/${encodeURIComponent(x.cover)}/cover" alt="" onerror="this.style.visibility='hidden'" /></span>
      <span class="st-name">${esc(x.name)}</span>
      <span class="pf-tierbars">${tierBarsHTML(x.tiers)}</span>
      <span class="faint small">${plural(x.scenes, "scene")}${x.top ? ` · ${x.top} top-tier` : ""}${x.record ? ` · <span class="wr-${x.record.tone}">${esc(x.record.verdict)}</span>` : ""}</span>
    </button>`).join("") || '<p class="dim">No studios match.</p>';
}
$("#st-search")?.addEventListener("input", () => { clearTimeout(st.t); st.t = setTimeout(openStudios, 200); });
$("#st-sort")?.addEventListener("change", openStudios);
$("#st-grid")?.addEventListener("click", (e) => {
  const c = e.target.closest(".st-card"); if (c) openStudioDetail(c.dataset.name);
});
async function openStudioDetail(name) {
  showView("studios");
  const box = $("#st-detail");
  $("#st-grid").hidden = true; $("#st-bar").hidden = true; box.hidden = false;
  box.innerHTML = '<p class="dim">Loading…</p>';
  let d;
  try { d = await api("/api/studio?name=" + encodeURIComponent(name)); }
  catch (e) { box.innerHTML = `<div class="row"><button id="sd-back" class="ghost">← Studios</button></div><p class="dim">${esc(e.message)}</p>`; $("#sd-back").onclick = openStudios; return; }
  const tally = PF_TIERS.filter((t) => d.tiers[t]).map((t) => `${tierChip(t)} ${d.tiers[t]}`).join(" · ");
  const span = d.first ? (d.first.slice(0, 4) === (d.latest || "").slice(0, 4) ? d.first.slice(0, 4) : `${d.first.slice(0, 4)}–${(d.latest || "").slice(0, 4)}`) : "";
  box.innerHTML = `<div class="row"><button id="sd-back" class="ghost">← Studios</button></div>
    <div class="pd-info" style="margin-top:8px">
      <h2>${esc(d.name)}</h2>
      <div class="dim">${plural(d.scenes, "scene")}${d.rejected ? ` · ${d.rejected} rejected` : ""}${span ? ` · released ${esc(span)}` : ""} · ${d.gb} GB</div>
      ${recordHTML(d.record, "its")}
      <div class="pf-tierbars">${tierBarsHTML(d.tiers)}</div><div class="small">${tally}</div>
      <div class="perf-actions" style="margin-top:10px">
        <button id="sd-cat" class="btn pri">☰ Open in Catalogue</button>
        <button id="sd-board" class="btn" title="The best moments of its scenes on the megaboard">▶ Megaboard</button>
        <button id="sd-review" class="ghost" title="Grade its scenes one at a time, best first">▶ Review its scenes</button>
      </div>
    </div>
    ${d.performers.length ? `<h3 style="margin:18px 0 6px">Its performers</h3><div class="costars">${d.performers.map((p) =>
      `<button class="costar" data-id="${esc(p.id)}" data-name="${esc(p.name)}" title="${esc(p.name)} at ${esc(d.name)} — in the Catalogue">
        ${perfMiniPic(p)}<span>${esc(p.name)}</span><span class="faint small">${p.n}${p.top ? ` · ${p.top}★` : ""}</span>
        <span class="costar-go" data-her title="${esc(p.name)}'s page">→</span></button>`).join("")}</div>` : ""}
    <h3 style="margin:18px 0 6px">Best scenes</h3><div class="scene-cards" data-cards></div>`;
  $("#sd-back").onclick = openStudios;
  $("#sd-cat").onclick = () => openCatWith({ studios: [d.name] });
  $("#sd-board").onclick = () => window.open("/megaboard/?" + new URLSearchParams({ src: "studio", name: d.name }), "_blank");
  $("#sd-review").onclick = async () => {
    await openCatWith({ studios: [d.name], sort: "tier" });
    if (cat.items.length) $("#btn-cat-review")?.click();
  };
  box.querySelectorAll(".costar").forEach((b) => b.onclick = (e) => {
    if (e.target.closest("[data-her]")) { openPerformerDetail(b.dataset.id); return; }
    openCatWith({ studios: [d.name], performer_ids: [b.dataset.id], pnames: [b.dataset.name] });
  });
  wireSceneCards(box, d.best);
}

// 🖼 Choose picture: her Stash photo, covers of her scenes, her best frames
async function openPhotoPicker(id, name) {
  const pk = $("#perf-picker");
  pk.hidden = false;
  pk.innerHTML = `<div class="box"><div class="row between"><h3 style="margin:0">Picture for ${esc(name)}</h3><button class="ghost" id="pk-x">✕</button></div><p class="dim">Loading…</p></div>`;
  $("#pk-x").onclick = () => { pk.hidden = true; };
  let d;
  try { d = await api(`/api/performer/${encodeURIComponent(id)}/photo/options`); } catch (e) { pk.querySelector("p").textContent = e.message; return; }
  const opts = d.options || [];
  pk.querySelector(".box").innerHTML = `<div class="row between"><h3 style="margin:0">Picture for ${esc(name)}</h3>
      <span><button class="ghost" id="pk-auto" title="Let Peaks choose (Stash photo first)">Automatic</button> <button class="ghost" id="pk-x">✕</button></span></div>
    <p class="dim small">Her Stash photo, frames where she's the only face (🙂), covers of her scenes (solo ones marked), and her best moments. Click one to use it everywhere.</p>
    <div class="pf-opts">${opts.map((o, i) => `<div class="pf-opt ${o.chosen ? "on" : ""} ${o.kind !== "stash" && o.kind !== "face" ? "wide" : ""}" data-i="${i}">
      <img data-lsrc="${o.thumb}" onerror="this.parentNode.remove()" /><span>${o.kind === "stash" ? "📷 Stash photo" : o.kind === "face" ? "🙂 her face · " + esc(o.label) : o.kind === "cover" ? (o.solo ? "🎬 solo · " : "🎬 ") + esc(o.label) : "✨ a moment"}</span></div>`).join("") || '<p class="dim">Nothing to choose from yet.</p>'}</div>`;
  $("#pk-x").onclick = () => { pk.hidden = true; };
  const done = async (body) => {
    try {
      const r = await api(`/api/performer/${encodeURIComponent(id)}/photo`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      const p = perfDir.find((x) => x.id === String(id)); if (p) p.photo = r.photo;
      document.querySelectorAll(`img[src*="/api/performer/${encodeURIComponent(id)}/photo"], img[data-lsrc*="/api/performer/${encodeURIComponent(id)}/photo"]`).forEach((im) => {
        const url = `/api/performer/${encodeURIComponent(id)}/photo?v=${r.photo}`;
        if (im.dataset.lsrc) im.dataset.lsrc = url; else im.src = url;
      });
      pk.hidden = true; toast("Picture updated");
    } catch (e) { toast(e.message, true); }
  };
  $("#pk-auto").onclick = () => done({});
  pk.querySelectorAll(".pf-opt").forEach((el) => el.onclick = () => {
    const o = opts[+el.dataset.i]; done({ kind: o.kind, scene_id: o.scene_id, key: o.key, t: o.t });
  });
}
function sparkHTML(counts) {
  const hi = Math.max(...counts) || 1;
  return `<div class="m-spark">${counts.map((c) => `<span class="mbar" style="height:${Math.round((c / hi) * 100)}%"></span>`).join("")}</div>`;
}
async function saveCollectionPrompt(items, defName) {
  const apexes = hitsToApexes(items);
  if (!apexes.length) return toast("nothing to save");
  const name = prompt("Save playlist:", defName); if (!name) return;
  try { const r = await api("/api/collection", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ name, apexes }) }); toast(`Saved "${r.name}" (${r.count})`); refreshCollections(); }
  catch (e) { toast(e.message, true); }
}

// --- compare two performers -------------------------------------------------
let compareList = [];
async function addToCompare(id, name) {
  if (compareList.some((c) => c.id === id)) return;
  compareList.push({ id, name });
  if (compareList.length > 2) compareList.shift();
  const tray = $("#compare-tray");
  tray.hidden = false;
  tray.innerHTML = "compare: " + compareList.map((c) => esc(c.name)).join(" vs ") +
    (compareList.length === 2 ? ` <button id="cmp-go" class="ghost">⚔ Go</button>` : " · add one more") +
    ` <button id="cmp-clear" class="ghost">clear</button>`;
  $("#cmp-clear").onclick = () => { compareList = []; tray.hidden = true; };
  if ($("#cmp-go")) $("#cmp-go").onclick = renderCompare;
}
async function renderCompare() {
  const box = $("#perf-detail"); showPerfDetail(true);
  box.innerHTML = '<p class="dim">Loading compare…</p>';
  try {
    const [a, b] = await Promise.all(compareList.map((c) => api("/api/performer/detail?id=" + encodeURIComponent(c.id))));
    const col = (d) => {
      const s = d.stats || {};
      const thumb = `/api/performer/${encodeURIComponent(d.id)}/photo?v=${(perfDir.find((p) => p.id === String(d.id)) || {}).photo || 0}`;
      return `<div class="cmp-col">
        <img src="${thumb}" onerror="this.style.opacity=.15"/>
        <h3>${esc(d.performer)}</h3>
        <div class="dim">${(s.moments || 0).toLocaleString()} moments · ${s.scenes || 0} scenes</div>
        <div class="dim">${s.affinity != null ? perfTasteHTML(s.affinity, { cls: "" }) : "★ —"} · ${tierTally(s.tiers, { compact: true }) || "no tiered scenes"} · ✩ ${s.rating ?? "—"}</div>
      </div>`;
    };
    box.innerHTML = `<div class="row"><button id="pd-back" class="ghost">← Performers</button></div>
      <div class="cmp-grid">${col(a)}${col(b)}</div>`;
    $("#pd-back").onclick = () => showPerfDetail(false);
  } catch (e) { box.innerHTML = `<p class="dim">${esc(e.message)}</p>`; }
}

// delegated collection actions (the list is innerHTML-rendered)
$("#collections")?.addEventListener("click", async (e) => {
  const row = e.target.closest(".coll-row"); if (!row) return;
  const name = row.dataset.name;
  if (e.target.closest(".coll-rename")) {
    e.preventDefault();
    const nn = prompt("Rename collection:", name); if (!nn || nn === name) return;
    try { await api("/api/collection/rename", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ name, new_name: nn }) }); refreshCollections(); }
    catch (err) { toast(err.message, true); }
  } else if (e.target.closest(".coll-del")) {
    e.preventDefault();
    if (!confirm(`Delete playlist "${name}"?`)) return;
    try { await api("/api/collection?name=" + encodeURIComponent(row.dataset.safe), { method: "DELETE" }); refreshCollections(); }
    catch (err) { toast(err.message, true); }
  } else if (e.target.closest(".coll-export")) {
    e.preventDefault();
    exportCollection(name, row.dataset.safe, e.target.closest(".coll-export"));
  }
});
async function exportCollection(name, safe, btn) {
  btn.textContent = "…"; btn.disabled = true;
  try {
    await api("/api/collection/export?name=" + encodeURIComponent(name), { method: "POST" });
    toast(`Exporting "${name}" to video…`);
    const file = safe + ".mp4";
    // poll the exports list until the file appears (stream-copy is usually quick)
    for (let i = 0; i < 60; i++) {
      await new Promise((r) => setTimeout(r, 3000));
      const { reels } = await api("/api/reels").catch(() => ({ reels: [] }));
      if ((reels || []).some((r) => r.name === file)) {
        btn.outerHTML = `<a class="coll-dl" href="/api/reel/download?name=${encodeURIComponent(safe)}" title="Download video">⬇ video</a>`;
        toast(`"${name}" exported`);
        return;
      }
    }
    btn.textContent = "⬇"; btn.disabled = false;
    toast("Export is taking a while — check back (exports dir).");
  } catch (err) { btn.textContent = "⬇"; btn.disabled = false; toast(err.message, true); }
}
refreshCollections();

// --- For You: taste-centroid recommender + active-learning swipe trainer ----
function recentN() { return $("#foryou-recent")?.checked ? 40 : 0; }
let foryouItems = [];  // the current feed, for the "Play on megaboard" handoff

async function loadForYou(rebuild) {
  const grid = $("#foryou-results");
  grid.innerHTML = '<p class="dim">Reading your taste…</p>';
  try {
    const qs = new URLSearchParams(pparam({ top_k: 12, recent: recentN(), rebuild: rebuild ? "true" : "false",
      daily: rebuild ? "false" : "true" }));
    const d = await api("/api/foryou?" + qs);
    foryouItems = d.items || [];
    if (!d.items.length) {
      grid.innerHTML = "";
      renderHero(null);
      $("#foryou-status").textContent =
        "No taste yet — save some moments (★) or thumb up moments, then rebuild.";
      return;
    }
    $("#foryou-status").textContent =
      `Built from ${d.sources} loved moment${d.sources === 1 ? "" : "s"}` +
      (recentN() ? " (lately)" : "") +
      (d.reranked ? " · reranked by your taste model" : " · taste centroid (train to sharpen)") +
      (d.diversified ? " · diverse mix" : "") +
      ` · ${d.model}`;
    currentContext = { kind: "foryou" };
    renderHits(d.items, grid, 12);
  } catch (e) { grid.innerHTML = ""; toast(e.message, true); }
}

// --- Visual taste: what the model thinks you like, shown as frames ----------
// (replaces the old CLIP "what you're into" words, which weren't accurate)
async function loadTasteVisual() {
  const el = $("#foryou-words");
  if (!el) return;
  try {
    const d = await api("/api/taste/visual?" + new URLSearchParams(pparam({ per_mode: 6 })));
    if (!d.modes || !d.modes.length) { el.innerHTML = ""; return; }
    el.innerHTML =
      `<div class="dim" style="margin-bottom:6px">What you like — your taste as frames
        (${d.sources} loved moments). Hit ✕ on any that are <em>wrong</em> to correct it.</div>` +
      d.modes.map((m) => `<div class="taste-strip">` + m.frames.map((f) =>
        `<span class="taste-frame">
           <img data-lsrc="${f.thumb}" title="${(f.score * 100).toFixed(0)}% like your taste"
             onerror="this.closest('.taste-frame').style.display='none'" />
           <button class="tf-x" title="Not my taste — down-vote this frame"
             data-key="${esc(f.key)}" data-t="${f.time}" data-sid="${esc(f.scene_id || "")}">✕</button>
         </span>`).join("") + `</div>`).join("");
  } catch { el.innerHTML = ""; }
}
// cheap header counts (no frame decodes) — shown even while the gallery is collapsed
async function loadLabelCounts() {
  const el = $("#taste-labels-counts");
  if (!el) return;
  try { const d = await api("/api/labels?" + new URLSearchParams(pparam())); el.textContent = `${d.positive}👍 / ${d.negative}👎`; }
  catch { /* leave as-is */ }
}
// the editable label gallery: your explicit 👍/👎, flip or remove — paginated so
// it doesn't decode every thumbnail at once. reset=true reloads from the top.
const LABELS_PAGE = 30;
let labelsOffset = 0;
async function loadTasteLabels(reset = true) {
  const el = $("#taste-labels");
  if (!el) return;
  if (reset) { labelsOffset = 0; el.innerHTML = '<span class="dim">Loading…</span>'; }
  try {
    const d = await api("/api/taste/labels?" + new URLSearchParams(pparam({ limit: LABELS_PAGE, offset: labelsOffset })));
    const cnt = $("#taste-labels-counts");
    if (cnt) cnt.textContent = `${d.positive}👍 / ${d.negative}👎`;
    if (reset) el.innerHTML = "";
    if (!d.total) { if (reset) el.innerHTML = '<span class="dim">No labels yet — save moments (★) or thumb some up.</span>'; return; }
    el.insertAdjacentHTML("beforeend", d.labels.map((l) =>
      `<span class="taste-label ${l.label ? "pos" : "neg"}" data-key="${esc(l.key)}" data-t="${l.time}" data-sid="${esc(l.scene_id || "")}" data-label="${l.label}">
         <img data-lsrc="${l.thumb}" onerror="this.closest('.taste-label').style.opacity=.25" />
         <button class="tl-flip" title="Flip 👍/👎">${l.label ? "👍" : "👎"}</button>
         <button class="tl-x" title="Remove this label">✕</button>
       </span>`).join(""));
    labelsOffset += d.labels.length;
    const more = $("#btn-taste-labels-more");
    if (more) more.hidden = labelsOffset >= d.total;
  } catch (e) { if (reset) el.innerHTML = `<span class="dim">${esc(e.message)}</span>`; }
}
// collapse handles for the two lazy taste panels (assigned at module load)
let tasteVisualCollapse = null, tasteLabelsCollapse = null;
// retrain so label edits take effect (shared by the swipe trainer + label editor)
async function trainNow(btn) {
  if (btn) btn.disabled = true;
  try {
    const s = await api("/api/train?" + new URLSearchParams(pparam()), { method: "POST" });
    toast(trainSummary(s)); loadTasteQuality();
    loadForYou(false); loadLabelCounts();
    tasteVisualCollapse?.reloadIfOpen();   // refresh only the panels you're actually viewing
  } catch (e) { toast(e.message, true); }
  if (btn) btn.disabled = false;
}
// down-vote a "what you like" frame (correct a wrong association)
$("#foryou-words")?.addEventListener("click", async (e) => {
  const x = e.target.closest(".tf-x"); if (!x) return;
  const { key, t, sid } = x.dataset;
  try {
    await api("/api/label?" + new URLSearchParams(pparam({ key, t, label: 0, ...(sid ? { scene_id: sid } : {}) })), { method: "POST" });
    x.closest(".taste-frame").style.display = "none";
    toast("👎 noted — Train now to apply to similar frames");
  } catch (err) { toast(err.message, true); }
});
// flip / remove an explicit label
$("#taste-labels")?.addEventListener("click", async (e) => {
  const cell = e.target.closest(".taste-label"); if (!cell) return;
  const { key, t, sid } = cell.dataset;
  if (e.target.closest(".tl-flip")) {
    const next = cell.dataset.label === "1" ? 0 : 1;
    try {
      await api("/api/label?" + new URLSearchParams(pparam({ key, t, label: next, ...(sid ? { scene_id: sid } : {}) })), { method: "POST" });
      cell.dataset.label = String(next);
      cell.classList.toggle("pos", !!next); cell.classList.toggle("neg", !next);
      cell.querySelector(".tl-flip").textContent = next ? "👍" : "👎";
      loadLabelCounts();   // cheap counts refresh (no re-decode of the page)
    } catch (err) { toast(err.message, true); }
  } else if (e.target.closest(".tl-x")) {
    try {
      await api("/api/label?" + new URLSearchParams(pparam({ key, t })), { method: "DELETE" });
      cell.remove();
      loadLabelCounts();
    } catch (err) { toast(err.message, true); }
  }
});
$("#btn-taste-train")?.addEventListener("click", (e) => trainNow(e.currentTarget));
$("#btn-taste-labels-refresh")?.addEventListener("click", () => loadTasteLabels(true));
$("#btn-taste-labels-more")?.addEventListener("click", () => loadTasteLabels(false));

// collapsible sections with a lazy first-open loader + remembered state
function wireCollapse(btnSel, panelSel, opts = {}) {
  const btn = $(btnSel), panel = $(panelSel);
  if (!btn || !panel) return null;
  let loaded = false;
  const set = (open) => {
    panel.hidden = !open;
    btn.textContent = (open ? "▾ " : "▸ ") + (opts.label || "");
    try { if (opts.storeKey) localStorage.setItem(opts.storeKey, open ? "1" : "0"); } catch { /* ignore */ }
    if (opts.onToggle) opts.onToggle(open);
    if (open && !loaded) { loaded = true; opts.onFirstOpen?.(); }
  };
  btn.addEventListener("click", () => set(panel.hidden));
  let remembered = false;
  try { remembered = opts.storeKey ? localStorage.getItem(opts.storeKey) === "1" : false; } catch { /* ignore */ }
  set(!!remembered);
  return { isOpen: () => !panel.hidden, reloadIfOpen: () => { if (!panel.hidden) opts.onFirstOpen?.(); } };
}
tasteVisualCollapse = wireCollapse("#toggle-taste-visual", "#foryou-words",
  { label: "What you like", storeKey: "fy_show_visual", onFirstOpen: loadTasteVisual });
tasteLabelsCollapse = wireCollapse("#toggle-taste-labels", "#taste-labels",
  { label: "your labels", storeKey: "fy_show_labels",
    onFirstOpen: () => loadTasteLabels(true),
    onToggle: (open) => { const r = $("#btn-taste-labels-refresh"); if (r) r.hidden = !open; } });

// --- Taste bands: colour For You tiles by how on-taste each moment is --------
let tasteBands = null;   // [{pct,cutoff}] high→low, for tile coloring
let metricsCdf = null;   // {thresholds,moments_ge,scenes_ge} for the Statistics coverage slider
let metricsCuts = null;  // that slider's own percentile cutoffs, for its words
const pctText = (v) => `${(v * 100).toFixed(0)}%`;

// a For You tile's score chip: the band word, the % small beside it
function tasteChip(score) {
  const b = W.tasteBand(score, SCALE && SCALE.moment);
  const p = (score * 100).toFixed(0) + "%";
  if (!b) return `<span class="score ${scoreBandClass(score)}" data-score="${score}">${p}</span>`;
  return `<span class="score ${scoreBandClass(score)}" data-score="${score}" title="Taste ${p} — ${W.TASTE_HINT[b[0]]}">${b[1]}${fig(p)}</span>`;
}
function scoreBandClass(score) {
  const b = W.tasteBand(score, SCALE && SCALE.moment);    // same scale as the words
  if (b) return { standout: "band-top99", strong: "band-top95", good: "band-top90", decent: "band-top75" }[b[0]] || "band-low";
  if (!tasteBands) return "";
  for (const b of tasteBands) if (score >= b.cutoff) return "band-top" + b.pct;
  return "band-low";
}
function recolorForYouTiles() {
  document.querySelectorAll("#foryou-results .score[data-score]").forEach((el) => {
    el.className = "score " + scoreBandClass(+el.dataset.score);
  });
}
// The old "Taste Metrics" panel is gone; we still fetch its bands so For You tiles
// stay colour-graded, and its useful coverage read-out now lives on Statistics.
async function loadTasteBands() {
  try {
    const m = await api("/api/taste/metrics");
    tasteBands = m.has_taste ? m.bands.map((b) => ({ pct: b.pct, cutoff: b.cutoff })) : null;
    recolorForYouTiles();
  } catch { /* leave tiles uncolored */ }
}

// The taste floor is shared with the megaboard (and its tabs) via localStorage.
const FLOOR_KEY = "peaks_taste_floor";
function readFloor() {
  try { const v = parseFloat(localStorage.getItem(FLOOR_KEY)); return isFinite(v) ? v : null; }
  catch { return null; }
}
function writeFloor(v) { try { localStorage.setItem(FLOOR_KEY, String(v)); } catch { /* ignore */ } }
window.addEventListener("storage", (e) => {   // board changed the floor → reflect it live
  if (e.key !== FLOOR_KEY || e.newValue == null) return;
  const slider = $("#stats-floor");
  if (!slider) return;
  const v = Math.min(Math.max(parseFloat(e.newValue), +slider.min), +slider.max);
  if (isFinite(v) && v !== +slider.value) { slider.value = v; updateThreshOut(); }
});
function updateThreshOut() {
  const slider = $("#stats-floor"), out = $("#stats-floor-out");
  if (!slider || !out || !metricsCdf) return;
  const v = +slider.value;
  const th = metricsCdf.thresholds;
  let i = 0; while (i < th.length - 1 && th[i + 1] <= v) i++;   // nearest step ≤ v
  const mo = metricsCdf.moments_ge[i], sc = metricsCdf.scenes_ge[i];
  const frames = metricsCdf.moments_ge[0] || 1;
  const pctile = Math.round((1 - mo / frames) * 100);
  const word = W.floorWord(v, metricsCuts);
  out.innerHTML = `<b>${esc(word)}</b>${fig(`≥ ${pctText(v)} · your ${pctile}th percentile`)} → <b>${mo.toLocaleString()}</b> moments ·
    <b>${sc.toLocaleString()}</b> scenes`;
}

// --- Statistics tab ---------------------------------------------------------
const num = (n) => (n == null ? "—" : Number(n).toLocaleString());
function agoText(unixSec) {
  if (!unixSec) return "";
  const s = Date.now() / 1000 - unixSec;
  if (s < 3600) return Math.max(1, Math.round(s / 60)) + "m ago";
  if (s < 86400) return Math.round(s / 3600) + "h ago";
  return Math.round(s / 86400) + "d ago";
}
// ▶ button that opens a distinct megaboard playlist for a stat
function statBoardBtn(metric, id, label) {
  const qs = new URLSearchParams({ src: "stat", metric });
  if (id) qs.set("id", id);
  return `<a class="ghost stat-play" target="_blank" href="/megaboard/?${qs.toString()}">▶ ${esc(label || "Play")}</a>`;
}
const STATS_PATHS = ["/api/statistics", "/api/taste/metrics", "/api/storage"];
async function openStatistics(refresh) {
  const body = $("#stats-body");
  if (!body) return;
  $("#stats-status").textContent = "";
  if (refresh) swrForget();
  if (!body.dataset.loaded) body.innerHTML = '<p class="dim">Crunching your library…</p>';
  try {
    await swrAll(STATS_PATHS, ([st, metrics, storage]) => {
      renderStatistics(st, metrics, storage);
      body.dataset.loaded = "1";
    }, STATS_PATHS.slice(1));
  } catch (e) { if (!body.dataset.loaded) body.innerHTML = `<p class="dim">${esc(e.message)}</p>`; }
}
$("#btn-stats-refresh")?.addEventListener("click", () => openStatistics(true));

function renderStatistics(st, metrics, storage) {
  const body = $("#stats-body");
  const b = st.build, f = st.freshness;
  const cov = (b.library_scenes && b.library_scenes > 0)
    ? Math.round((b.embedded_scenes / b.library_scenes) * 100) : null;
  const hi = Math.max(...(f.timeline_weeks || [0]), 1);
  const spark = (f.timeline_weeks || []).map((c) =>
    `<span class="mbar" style="height:${Math.round((c / hi) * 100)}%" title="${c} scene(s)"></span>`).join("");
  const last = f.last_analyzed;

  // build health
  const buildCard = `
    <div class="panel stat-card">
      <h3>Peaks build</h3>
      <div class="pd-stats">
        ${statTile("scenes analyzed", cov != null ? `${esc(cap(W.share(cov / 100)))} of your library${fig(`${num(b.embedded_scenes)} / ${num(b.library_scenes)} · ${cov}%`)}` : num(b.embedded_scenes))}
        ${b.backlog != null && b.backlog > 0 ? statTile("awaiting analysis", num(b.backlog)) : ""}
        ${statTile("total peaks", num(b.total_peaks))}
        ${statTile("frames indexed", num(b.frames))}
        ${statTile("performers", num(b.performers))}
        ${b.failures ? statTile("failures", `<span class="warn">${num(b.failures)}</span>`) : ""}
      </div>
      <p class="dim" style="margin-top:8px">peaks scored via ${esc(st.peak_source)}.</p>
    </div>`;

  // freshness / ongoing incorporation
  const freshCard = `
    <div class="panel stat-card">
      <h3>Still ingesting your library</h3>
      <p class="dim">Scenes Peaks has analyzed into the build, by week (oldest → newest).</p>
      <div class="m-spark">${spark || '<span class="dim">no data yet</span>'}</div>
      <div class="pd-stats" style="margin-top:10px">
        ${statTile("last 24h", `${num(f.last_24h.scenes)} scenes · ${num(f.last_24h.peaks)} peaks`)}
        ${statTile("last 7 days", `${num(f.last_7d.scenes)} scenes · ${num(f.last_7d.peaks)} peaks`)}
        ${statTile("last 30 days", `${num(f.last_30d.scenes)} scenes · ${num(f.last_30d.peaks)} peaks`)}
      </div>
      ${last ? `<p class="dim" style="margin-top:8px">last analyzed:
        <b>${esc(last.title)}</b>${last.performers ? " · " + esc(last.performers) : ""}
        <span class="dim">${agoText(last.at)}</span></p>` : ""}
      <div class="perf-actions">${statBoardBtn("fresh", null, "Play fresh peaks")}</div>
    </div>`;

  // performers by peaks
  const top = st.top_actress_by_peaks;
  // taste in words: where each performer ranks among these for your taste
  const tastes = (st.leaderboard || []).map((r) => r.taste).filter((t) => t != null).sort((a, b) => b - a);
  const tasteWord = (t) => {
    if (t == null || !tastes.length) return "";
    const [k, w] = W.rank(tastes.indexOf(t) / tastes.length);
    return `<span class="rk rk-${k}" title="Mean taste ${pctText(t)}">★ ${esc(w)}</span>${fig(pctText(t))}`;
  };
  const rows = (st.leaderboard || []).map((r, i) =>
    `<tr><td class="dim">${i + 1}</td><td>${esc(r.name || "—")}</td>
      <td><b>${num(r.peaks)}</b> peaks</td><td class="dim">${num(r.scenes)} scenes</td>
      <td>${tasteWord(r.taste)}</td>
      <td>${statBoardBtn("actress", r.id, "Play")}</td></tr>`).join("");
  const perfCard = `
    <div class="panel stat-card">
      <h3>Peaks by performer</h3>
      ${top ? `<p>Most peaks: <b>${esc(top.name)}</b> — <b>${num(top.peaks)}</b> peaks across
        ${num(top.scenes)} scenes ${statBoardBtn("most_peaks_actress", null, "Play her peaks")}</p>` : '<p class="dim">No peaks yet.</p>'}
      ${st.top_actress_by_taste ? `<p class="dim">Most on-taste: <b>${esc(st.top_actress_by_taste.name)}</b>
        ${fig("★ " + pctText(st.top_actress_by_taste.taste))} ${statBoardBtn("most_ontaste_actress", null, "Play")}</p>` : ""}
      ${rows ? `<table class="m-bands stat-lb">${rows}</table>` : ""}
    </div>`;

  // most on-taste scene
  const sc = st.most_ontaste_scene;
  const sceneCard = sc ? `
    <div class="panel stat-card">
      <h3>Most on-taste scene</h3>
      <p>Your library's single highest peak — <b>${esc(sc.title)}</b>${sc.performers ? " · " + esc(sc.performers) : ""}
        ${sc.score != null ? fig(`peak ${pctText(sc.score)}`) : ""}</p>
      <div class="perf-actions">${statBoardBtn("most_ontaste_scene", sc.scene_id, "Play its best moments")}</div>
    </div>` : "";

  // taste coverage (salvaged from Taste Metrics) — the shared floor slider
  let coverageCard = "";
  if (metrics && metrics.has_taste) {
    metricsCdf = metrics.cdf;
    const d = metrics.distribution;
    metricsCuts = d;
    const v = Math.min(Math.max(readFloor() ?? d.p90, d.min), d.max);
    coverageCard = `
      <div class="panel stat-card">
        <h3>Taste coverage</h3>
        <p class="dim">How much of your library clears a taste bar — the same floor the megaboard uses.</p>
        <div class="m-thresh"><label>Count moments that are
          <input type="range" id="stats-floor" min="${d.min}" max="${d.max}" step="0.005" value="${v}" /></label>
          <span id="stats-floor-out" class="dim"></span></div>
      </div>`;
  }

  body.innerHTML = '<div id="settle-mini"></div>' + buildCard + freshCard + perfCard + sceneCard + coverageCard + storageCard(storage);
  loadSettleMini();

  const slider = $("#stats-floor");
  if (slider) {
    slider.addEventListener("input", () => { updateThreshOut(); writeFloor(+slider.value); });
    updateThreshOut();
  }
}
// disk space by tier, and the biggest files in tiers you might trim
function storageCard(d) {
  if (!d) return "";
  const order = ["merveilleuse", "legendaire", "exceptionnelle", "anomaly", "unreviewed", "rejected"].filter(liveTier);
  const tot = d.total.bytes || 1;
  const bars = order.filter((t) => d.tiers[t]).map((t) => {
    const x = d.tiers[t];
    return `<div class="stor-row"><span class="tier tier-${t}">${esc(TIER_NAMES[t])}</span>
      <span class="stor-bar"><i class="tier-bg-${t}" style="width:${Math.max(1, Math.round(100 * x.bytes / tot))}%"></i></span>
      <span class="dim">${fmtBytes(x.bytes)} · ${plural(x.count, "scene")}${t === "rejected" ? " · to delete" : ""}</span></div>`;
  }).join("");
  const big = (d.largest_low || []).map((r) => `<div class="hist-row"><span class="hist-what" title="${esc(r.path || "")}">${esc(r.title || r.path)}</span>
    <span><span class="tier tier-${r.tier}">${esc(TIER_NAMES[r.tier])}</span> <span class="dim">${esc((r.quality || {}).res || "")} ${fmtBytes(r.size)}</span></span></div>`).join("");
  return `<div class="panel stat-card">
    <h3>Storage</h3>
    <p class="dim">${fmtBytes(d.total.bytes)} across ${plural(d.total.count, "scene")}, by tier.</p>
    ${bars}
    ${big ? `<h4>Largest files outside your top tiers</h4><div class="dlg-list">${big}</div>` : ""}
  </div>`;
}
function statTile(label, value) {
  return `<span class="pd-stat">${label} <b>${value}</b></span>`;
}

let swipeHit = null;
async function loadNextSwipe() {
  const card = $("#swipe-card");
  card.classList.add("dim"); card.textContent = "Finding a frame to rate…";
  try {
    const d = await api("/api/foryou/next?" + new URLSearchParams(pparam()));
    swipeHit = d.item;
    if (!swipeHit) {
      card.textContent = "Embed some scenes first, then come back to train.";
      return;
    }
    card.classList.remove("dim");
    const title = swipeHit.title || `scene ${swipeHit.scene_id ?? "?"}`;
    card.innerHTML = `<img src="${swipeHit.thumb}" alt="" onerror="this.style.opacity=.15" />
      <div class="swipe-meta"><div class="title">${esc(title)}</div>
      <div class="dim">${fmt(swipeHit.time)}</div></div>`;
    card.onclick = () => openViewer(swipeHit);
    const mini = $("#fy-teach-img");
    if (mini) { mini.innerHTML = `<img src="${swipeHit.thumb}" alt="" />`; mini.onclick = () => openViewer(swipeHit); }
  } catch (e) { card.textContent = e.message; }
}
$("#fy-teach-yes")?.addEventListener("click", () => swipeRate(1));
$("#fy-teach-no")?.addEventListener("click", () => swipeRate(0));
$("#fy-teach-skip")?.addEventListener("click", () => loadNextSwipe());
async function swipeRate(label) {
  if (!swipeHit) return;
  try {
    const c = await api("/api/label?" + new URLSearchParams(pparam({
      key: swipeHit.key, t: (+swipeHit.time).toFixed(2), label,
      ...(swipeHit.scene_id ? { scene_id: swipeHit.scene_id } : {}),
    })), { method: "POST" });
    updateTasteUI(c);
    $("#swipe-status").textContent = `${c.positive}👍 / ${c.negative}👎` + (c.autotrain ? " · training…" : "");
    if (c.autotrain) {
      // the model refits in the background (a second or two); refresh the feed +
      // taste words shortly after so the freshly-sharpened ranking shows.
      setTimeout(() => { loadForYou(false); loadTasteVisual(); }, 4000);
    }
  } catch (e) { toast(e.message, true); }
  loadNextSwipe();
}

// --- taste-profile switcher -------------------------------------------------
let profilesLoaded = false;
async function loadProfiles() {
  const sel = $("#profile-select");
  if (!sel) return;
  try {
    const d = await api("/api/profiles");
    PROFILE.default = d.default || "";
    const names = d.profiles || [PROFILE.default];
    // drop a stale stored profile that no longer exists → fall back to default
    if (PROFILE.name && !names.includes(PROFILE.name)) PROFILE.set("");
    const cur = PROFILE.isDefault() ? PROFILE.default : PROFILE.name;
    sel.innerHTML = names.map((n) =>
      `<option value="${esc(n)}"${n === cur ? " selected" : ""}>${esc(n)}${n === PROFILE.default ? " (default)" : ""}</option>`).join("");
    $("#btn-profile-del").hidden = PROFILE.isDefault();
    profilesLoaded = true;
  } catch { /* profiles are optional — leave the default in effect */ }
}
// re-scope the whole For You surface to the active profile
function reloadForProfile() {
  $("#btn-profile-del").hidden = PROFILE.isDefault();
  loadNextSwipe(); loadForYou(false); loadTasteBands(); loadLabelCounts();
  tasteVisualCollapse?.reloadIfOpen(); tasteLabelsCollapse?.reloadIfOpen();
}
$("#profile-select")?.addEventListener("change", (e) => {
  const v = e.target.value;
  PROFILE.set(v === PROFILE.default ? "" : v);
  reloadForProfile();
});
$("#btn-profile-new")?.addEventListener("click", async () => {
  const name = (prompt("Name for the new taste profile:") || "").trim();
  if (!name) return;
  try {
    await api("/api/profiles?" + new URLSearchParams({ name }), { method: "POST" });
    PROFILE.set(name);
    await loadProfiles();
    reloadForProfile();
    toast(`Switched to “${name}” — save moments or thumb some up to teach it.`);
  } catch (e) { toast(e.message, true); }
});
$("#btn-profile-del")?.addEventListener("click", async () => {
  if (PROFILE.isDefault()) return;
  const name = PROFILE.name;
  if (!confirm(`Delete taste profile “${name}”?\n\nIts 👍/👎 ratings and trained model are erased. Saved ⭐ moments stay in Stash.`)) return;
  try {
    await api("/api/profiles?" + new URLSearchParams({ name }), { method: "DELETE" });
    PROFILE.set("");
    await loadProfiles();
    reloadForProfile();
    toast(`Deleted “${name}” — back to the default profile.`);
  } catch (e) { toast(e.message, true); }
});

// the For You hero: the single best moment right now, big
function renderHero(h) {
  const el = $("#fy-hero"); if (!el) return;
  if (!h) {
    el.onclick = null;
    el.innerHTML = `<div class="hero-empty"><h2>Your feed starts with a few likes</h2>
      <p class="muted">Tap 👍 on the card to the right, ★-save moments while you watch, or pick frames in Taste → Picker. Then ↻ rebuild.</p>
      <button class="btn pri" data-go="taste">Teach your taste →</button></div>`;
    return;
  }
  const title = h.title || `scene ${h.scene_id ?? "?"}`;
  const who = (h.performers || []).slice(0, 2).join(", ");
  el.innerHTML = `<img src="${h.thumb}" alt="" onerror="this.style.opacity=.15" />
    <div class="ov"><div class="row">${tierBadge(h.rating100, h.o_counter, { vr: h.vr })}<span class="muted">${W.tasteBand(h.score, SCALE && SCALE.moment) ? esc(W.tasteBand(h.score, SCALE.moment)[1]) + " match" + fig(Math.round(h.score * 100) + "%") : Math.round(h.score * 100) + "% match"} · ${fmt(h.time)}</span></div>
      <h2>${esc(who ? who + " — " + title : title)}</h2>
      <div class="row"><button class="btn pri" data-hero="play">▶ Play</button><button class="btn" data-hero="similar">⟳ More like this</button>
        <button class="btn" data-hero="save">★ Save</button></div></div>`;
  el.onclick = (e) => {
    const a = e.target.closest("[data-hero]")?.dataset.hero;
    if (a === "similar") similar(h.key, h.time, h);
    else if (a === "save") saveMoment(h.scene_id, h.time);
    else openViewerAt(0);
  };
}
// "your library today": counts that point at the next job to do
async function loadLibraryToday() {
  const box = $("#fy-today-body"); if (!box) return;
  try {
    const d = await api("/api/catalogue?limit=1&tier=unreviewed");
    const likely = (d.views || {}).likely || 0, rej = (d.storage || {}).rejected;
    let dupes = 0;
    try { const x = await api("/api/duplicates"); dupes = x.groups ? x.groups.filter((g) => g.kind !== "part").length : 0; } catch {}
    const n = (v) => (+v || 0).toLocaleString();
    box.innerHTML = `<div><b>${n(d.counts.unreviewed)}</b><span>to review</span></div>
      <div><b>${n(likely)}</b><span>likely keepers</span></div>
      <div><b class="bad">${rej ? fmtBytes(rej.bytes) : "0"}</b><span>rejects to delete</span></div>
      <div><b class="gold">${n(dupes)}</b><span>duplicate groups</span></div>`;
    setNavCounts(d);
  } catch { box.innerHTML = '<span class="faint">Stash unreachable</span>'; }
}
function openTaste() { loadNextSwipe(); loadLabelCounts(); loadTasteQuality(); }

// --- taste quality: the held-out benchmark, in plain words -------------------
function trainSummary(s) {
  const h = s.holdout || {};
  if (s.mode === "quick")
    return `Retrained on ${s.samples.toLocaleString()} moments · ${s.kind === "mlp" ? "non-linear" : "linear"} model` +
      (s.context ? `, ±${s.context} frames` : "") + " (from the last measure)";
  const bits = [`Trained on ${s.samples.toLocaleString()} moments`];
  if (h.peak_hit != null) bits.push(`jump-to-peak lands on your moment ${W.howOften(h.peak_hit)} (${Math.round(h.peak_hit * 100)}%)`);
  if (h.auc != null) bits.push(`tells love from pass: ${W.auc(h.auc).toLowerCase()} (AUC ${h.auc}` + (s.auc_delta ? `, ${s.auc_delta > 0 ? "+" : ""}${s.auc_delta}` : "") + ")");
  return bits.join(" · ");
}
const pct = (x) => (x == null ? "—" : Math.round(x * 100) + "%");
function tqSpark(hist, key) {
  const pts = hist.map((h) => h[key]).filter((x) => x != null);
  if (pts.length < 2) return "";
  const lo = Math.min(...pts) - 0.03, hi = Math.max(...pts) + 0.03, W = 120, H = 28;
  const xy = pts.map((p, i) => `${(i / (pts.length - 1) * W).toFixed(1)},${(H - 2 - (p - lo) / (hi - lo || 1) * (H - 4)).toFixed(1)}`);
  return `<svg class="tq-spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><polyline points="${xy.join(" ")}" /></svg>`;
}
const TQ_SRC = [["explicit", "your ratings"], ["marker", "saved moments with no 👍 yet"], ["tier", "graded-scene moments"],
  ["reject", "reject moments"], ["engage", "from watching"], ["background", "library background"]];
// the full measure runs as a background job; the card follows it
const tqJob = { id: null, timer: null };
async function startMeasure() {
  try {
    const r = await api("/api/taste/measure?" + new URLSearchParams(pparam()), { method: "POST" });
    tqJob.id = r.job;
    toast("Measuring in the background — follow it in the sidebar tray");
  } catch (e) { toast(e.message, true); }
  followMeasure();
}
async function followMeasure() {
  clearTimeout(tqJob.timer);
  let job = null;
  try {
    const jobs = await api("/api/jobs");
    job = tqJob.id ? jobs.find((j) => j.id === tqJob.id) : jobs.find((j) => j.kind === "taste-measure" && j.status === "running");
  } catch { return; }
  if (!job) { renderMeasureRun(null); return; }
  tqJob.id = job.id;
  if (job.status === "running") {
    renderMeasureRun(job);
    tqJob.timer = setTimeout(followMeasure, 3000);
    return;
  }
  tqJob.id = null;
  renderMeasureRun(null);
  if (job.status === "done" && job.result) { toast(trainSummary(job.result)); loadTasteQuality(); loadForYou(false); }
  else if (job.status === "error") toast("Measure failed: " + (job.error || "unknown error"), true);
}
function renderMeasureRun(job) {
  const run = $("#tq-run");
  const p = (job && job.progress) || {}, pct = Math.round(100 * (p.pct || 0));
  document.querySelectorAll(".tq-train").forEach((b) => {
    b.disabled = !!job;
    b.classList.toggle("running", !!job);
    b.style.setProperty("--fill", job ? pct + "%" : "0%");
    b.textContent = job ? `Measuring… ${pct}%` : "⟳ Train & measure";
  });
  if (job) { const cap = $("#tq-train-cap"); if (cap) cap.textContent = p.stage || "Starting…"; }
  else tqCaption();
  if (!run) return;
  run.hidden = !job;
  if (!job) return;
  run.innerHTML = `<div class="row between small"><span>${esc(p.stage || "Starting…")}</span>
    <span class="muted">${pct}% · ${Math.round(job.elapsed / 60)} min
      <button class="btn ghost sm" data-cancel-job="${esc(job.id)}">Cancel</button></span></div>
    <div class="bar"><i style="width:${pct}%"></i></div>`;
}
// the header button's caption: when the last full measure ran
let tqLast = null;
function ago(ts) {
  const m = Math.max(0, (Date.now() / 1000 - ts) / 60);
  if (m < 1) return "just now";
  if (m < 60) return `${Math.round(m)} min ago`;
  if (m < 48 * 60) return `${Math.round(m / 60)} h ago`;
  return `${Math.round(m / 1440)} days ago`;
}
function tqCaption() {
  const cap = $("#tq-train-cap"); if (!cap) return;
  cap.textContent = tqLast ? `Last measured ${ago(tqLast)}` : "Never measured";
}
function tqScheduleLine(sch) {
  if (!sch) return "";
  const quick = "Quick retrain after every 25 ratings.";
  if (sch.hour < 0) return `${quick} Full measure: only when you click it.`;
  const at = new Date(); at.setHours(sch.hour, 0, 0, 0);
  const when = at.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  const left = Math.max(0, sch.needed - sch.signals);
  return `${quick} Next full measure: overnight at ${when}` +
    (left ? ` once ${left.toLocaleString()} more ratings or grades come in (${sch.signals.toLocaleString()} / ${sch.needed.toLocaleString()}).` : " — enough is new, so tonight.");
}
async function loadTasteQuality() {
  const box = $("#taste-quality"); if (!box) return;
  let q;
  try { q = await api("/api/taste/quality?" + new URLSearchParams(pparam())); } catch { return; }
  const L = q.latest, hist = q.history || [];
  if (!L) {
    box.innerHTML = `<div class="tq-empty"><b>How well does Peaks know your taste?</b>
      <span class="muted">Click <b>Train &amp; measure</b> (top right) — it retrains and tests itself on scenes it didn't learn from. A background job; it can take a few minutes.</span>
      </div><div id="tq-run" class="tq-run" hidden></div>`;
    tqLast = null; tqCaption();
    followMeasure();
    return;
  }
  tqLast = L.ts; tqCaption();
  const prev = hist.length > 1 ? hist[hist.length - 2] : null;
  const delta = (k) => {        // percentage points, or raw for AUC
    if (!prev || prev[k] == null || L[k] == null) return "";
    const d = Math.round((L[k] - prev[k]) * 100);
    const txt = k === "auc" ? (Math.abs(d) / 100).toFixed(2) : `${Math.abs(d)} pts`;
    const word = W.trend(L[k] - prev[k]);
    return d ? `<span class="tq-d ${d > 0 ? "up" : "down"}" title="${d > 0 ? "▲" : "▼"} ${txt} since the previous training">${d > 0 ? "▲" : "▼"} ${esc(word)}${fig(txt)}</span>` : "";
  };
  const model = `${L.kind === "mlp" ? "Non-linear" : "Linear"} model` + (L.context ? ` · sees ±${L.context} frames of context` : " · single frames");
  const src = TQ_SRC.filter(([k]) => (L.sources || {})[k]).map(([k, n]) => `<span><b>${L.sources[k].toLocaleString()}</b> ${n}</span>`).join("");
  box.innerHTML = `
    <div class="tq-head"><b>How well Peaks knows your taste</b>
      <span class="faint small">measured on scenes it didn't train on · ${new Date(L.ts * 1000).toLocaleString()}</span></div>
    <div class="tq-stats">
      <div class="tq-stat" title="For scenes holding a moment you loved: how often the model's single best moment lands within 10 s of it — i.e. how often 'jump to peak' lands on your moment.">
        <span class="tq-l">Jump-to-peak lands on your moment</span><span class="tq-v tq-words">${L.peak_hit != null ? esc(cap(W.howOften(L.peak_hit))) + fig(pct(L.peak_hit)) : "—"}${delta("peak_hit")}</span>
        <span class="faint small">${L.peak_scenes || 0} held-out scenes</span></div>
      <div class="tq-stat" title="Of the held-out moments it ranks highest, the share you actually loved.">
        <span class="tq-l">Its top picks you love</span><span class="tq-v tq-words">${L.p_at_50 != null ? esc(cap(W.lift(L.p_at_50, L.base_rate) || pct(L.p_at_50))) + fig(pct(L.p_at_50)) : "—"}${delta("p_at_50")}</span>
        <span class="faint small">${L.p_at_50 != null ? `${esc(W.share(L.p_at_50))} of its top picks are moments you loved · ${pct(L.base_rate)} by chance` : ""}</span></div>
      <div class="tq-stat" title="ROC-AUC on your held-out ratings: 1.0 = always ranks a loved moment above a passed one, 0.5 = coin flip.">
        <span class="tq-l">Tells love from pass</span><span class="tq-v tq-words">${L.auc != null ? esc(W.auc(L.auc)) + fig(L.auc.toFixed(2)) : "—"}${delta("auc")}</span>
        ${tqSpark(hist, "auc") || '<span class="faint small">AUC · trend after 2 trainings</span>'}</div>
    </div>
    <div class="tq-src"><span class="faint">Learned from</span>${src}${L.pu_dropped ? `<span class="faint">· ${L.pu_dropped} look-alike background frames set aside</span>` : ""}</div>
    <div class="tq-saved small" id="tq-saved"></div>
    <div class="faint small">${model}</div>
    <div class="faint small">${esc(tqScheduleLine(q.schedule))}</div>
    <div id="tq-run" class="tq-run" hidden></div>`;
  followMeasure();
  loadSavedAudit();
}
// your saved moments: how they feed the taste model (live from Stash)
async function loadSavedAudit() {
  const el = $("#tq-saved"); if (!el) return;
  let a;
  try { a = await api("/api/taste/saved?" + new URLSearchParams(pparam())); } catch { return; }
  const n = (x) => x.toLocaleString();
  const parts = [`<b>${n(a.saved)}</b> saved moments`];
  if (a.rated) parts.push(`${n(a.rated)} already count as a 👍 — weighted double`);
  if (a.added) parts.push(`${n(a.added)} added from the save alone`);
  if (a.not_embedded) parts.push(`${n(a.not_embedded)} on scenes not embedded yet`);
  el.innerHTML = parts.join(" · ")
    + (a.auto_ignored ? `<br><span class="faint">Ignoring ${n(a.auto_ignored)} auto-detected markers the old “Write markers” scorer left under “${esc(a.tag)}” — they aren't your picks.</span>` : "");
}
document.addEventListener("click", async (e) => {
  if (e.target.closest(".tq-train")) startMeasure();
  const c = e.target.closest("[data-cancel-job]");
  if (c) {
    c.disabled = true;
    try { await api(`/api/jobs/${encodeURIComponent(c.dataset.cancelJob)}/cancel`, { method: "POST" }); toast("Cancelling after the current step…"); }
    catch (err) { toast(err.message, true); }
  }
});
// --- What makes a Légendaire: what turns up more in them than in your other graded scenes ----------
const fndSeg = () => `<div class="seg fnd-which" role="tablist">${["merveilleuse", "legendaire"].map((t) => `<span class="${(loadFindings.which || "merveilleuse") === t ? "on" : ""}" data-fnd-which="${t}" role="tab">${esc(gradeName(t))}</span>`).join("")}</div>`;
function fndAgain(fn) {                                  // worked out behind, then shown
  if (Date.now() - (loadFindings._ask || 0) > 20000) { loadFindings._ask = Date.now(); api("/api/highlights/warm", { method: "POST" }).catch(() => {}); }
  const el = $("#fnd"), again = () => { if (el.hidden || !$("#taste").classList.contains("active")) return; document.hidden ? (loadFindings._t = setTimeout(again, 3000)) : fn(); };
  loadFindings._t = setTimeout(again, 3000);
}
async function loadFindings() {
  const el = $("#fnd"); clearTimeout(loadFindings._t);
  if ((loadFindings.which || "merveilleuse") === "merveilleuse") return loadTopShelf();
  let d; try { d = await apiSoon("/api/findings"); } catch (e) { el.innerHTML = `<p class="dim">${esc(e.message)}</p>`; return; }
  if (el.hidden || loadFindings.which !== "legendaire") return;
  const L = esc(gradeName("legendaire")), pc = (x) => `${Math.round(100 * x)}%`, w = (x) => `width:${Math.max(1, 100 * x).toFixed(1)}%`;
  const busy = d.stale && !d.loading;
  if (busy) {                                            // your grades or concepts changed: worked out behind, then shown
    fndAgain(loadFindings);
  }
  const card = (c, up) => `<article class="fnd-c"><div class="fnd-p">${c.frames.map((x) => `<img data-lsrc="${esc(x.thumb)}&size=640" alt="" />`).join("")}</div><div class="fnd-b"><b>${c.names.map(esc).join(" + ")}</b>
      <div class="fnd-r ${up ? "up" : ""}"><span>Your ${L}s</span><i style="${w(c.in)}"></i><em>${pc(c.in)}</em></div><div class="fnd-r"><span>Your other grades</span><i style="${w(c.others)}"></i><em>${pc(c.others)}</em></div>
      ${up ? `<div class="row"><button class="btn sm pri" data-fnd-mix="${esc(c.concepts.join(","))}">Make it a recipe</button><a class="btn sm ghost" href="/megaboard/?src=mix&with=${encodeURIComponent(c.concepts.join(","))}" target="_blank">Megaboard</a></div>` : ""}</div></article>`;
  const left = d.left_out.length ? `<p class="faint small">Left out until they're taught well: ${d.left_out.slice(0, 12).map(esc).join(", ")}${d.left_out.length > 12 ? ` and ${d.left_out.length - 12} more` : ""}.</p>` : "";
  let body;
  if (!d.ready) body = `<p class="dim">${d.loading ? "Peaks is still loading your library's frames. Try again in a minute." : busy ? "Comparing your concepts with your grades… This takes a minute or two the first time." : "Nothing worked out yet."}</p>`;
  else if (!d.taught) body = '<p class="dim">None of your Flat concepts is taught well yet. Once one is, Peaks can compare it with your grades.</p>';
  else if (d.best < d.need || d.others < d.need) body = `<p class="dim">Not enough to go on yet. Peaks has looked at ${plural(d.best, `${L}`)} and ${plural(d.others, "other graded scene")} of yours, and needs ${d.need} of each.</p>`;
  else body = (d.more.length ? `<div class="fnd-list">${d.more.map((c) => card(c, true)).join("")}</div>` : `<p class="dim">None of your ${plural(d.used, "concept")}, alone or in pairs, turns up clearly more often in your ${L}s. More concepts give it more to find.</p>`)
    + (d.less.length ? `<h3>Less often in your ${L}s</h3><div class="fnd-list">${d.less.map((c) => card(c, false)).join("")}</div>` : "");
  el.innerHTML = `${fndSeg()}<h3>What makes a ${L}</h3><p class="cap">Which of your concepts turn up more often in your ${L}s than in the other scenes you graded. Only what's too strong to be luck is shown.${busy && d.ready ? " Updating…" : ""}</p>${body}${left}`;
}
// --- What makes a Merveilleuse: how the few at the very top differ from your Légendaires ------------
const TS_PARTS = { picture: "Picture", light: "Lighting", performer: "Who's in it", looks: "Looks", outfit: "Outfit", action: "Action", other: "Your concepts", sound: "Sound", rest: "The rest" };
const tsImg = (c) => c.thumb ? `<img data-lsrc="${esc(c.thumb)}&size=640" alt="" onerror="this.style.opacity=0" />` : '<span class="ts-noimg"></span>';
const tsTaps = (sid, what) => Object.entries(loadTopShelf.groups || TIP).map(([g, w]) => `<button class="ts-tap ${what.includes(g) ? "on" : ""}" data-ts-tap="${g}" data-sid="${esc(sid)}" aria-pressed="${what.includes(g)}">${w}</button>`).join("");
async function loadTopShelf(quiet) {
  const el = $("#fnd");
  let d; try { d = await apiSoon("/api/topshelf"); } catch (e) { el.innerHTML = `${fndSeg()}<p class="dim">${esc(e.message)}</p>`; return; }
  if (el.hidden || (loadFindings.which || "merveilleuse") !== "merveilleuse") return;
  clearTimeout(loadFindings._t);
  if (d.stale) fndAgain(loadFindings);
  loadTopShelf.groups = d.groups;
  const M = esc(gradeName("merveilleuse")), L = esc(gradeName("legendaire")), pc = (x) => `${Math.round(100 * x)}%`, w = (x) => `width:${Math.max(1, 100 * x).toFixed(1)}%`;
  const said = Object.entries(d.said).filter(([, n]) => n).sort((a, b) => b[1] - a[1]);
  const sayRow = said.length ? `<p class="ts-said"><b>You said:</b> ${said.map(([g, n]) => `<span>${esc(d.groups[g])} <em>${n}</em></span>`).join("")}<i class="faint small">out of ${d.answered} you answered for</i></p>` : "";
  const bar = (f) => f.how
    ? `<div class="fnd-r ts-up"><span>Your ${M}s</span><i style="${w(f.in)}"></i><em>${pc(f.in)}</em></div><div class="fnd-r"><span>Your ${L}s</span><i style="${w(f.others)}"></i><em>${pc(f.others)}</em></div>`
    : `<div class="ts-line" role="img" aria-label="${esc(f.text)}"><i style="left:${(100 * (0.5 + Math.abs(f.far))).toFixed(1)}%"></i></div><div class="ts-ends">Typical ${L}</div>`;
  const card = (f) => `<article class="fnd-c"><div class="fnd-p">${f.scenes.map(tsImg).join("")}</div><div class="fnd-b"><small class="ts-part">${TS_PARTS[f.group] || ""}</small><b>${esc(f.text)}</b>
      ${f.how ? `<p class="dim small ts-how">${f.how === "has" ? "How many scenes have it" : "How much of the scene shows it"}</p>` : ""}${bar(f)}${f.you ? `<p class="small ts-you">You named this too, on ${plural(f.you, "scene")}</p>` : ""}</div></article>`;
  const left = d.n < d.early ? `${d.early - d.n} more and Peaks can show early signs.` : d.n < d.full ? `${d.full - d.n} more and it can tell a finding from luck.` : "";
  let body;
  if (!d.n) body = `<p class="dim">You haven't graded a ${M} yet. Grade a few and Peaks starts comparing them with your ${L}s: the picture, the light, who's in it, what happens and how it sounds.</p>`;
  else if (d.others < d.need_others) body = `<p class="dim">Peaks compares them with your ${L}s, and needs ${d.need_others} of those. You have ${d.others}.</p>`;
  else if (!d.ready || (d.stale && !d.scenes.some((s) => s.facts.length) && !d.found.length)) body = '<p class="dim">Comparing them… This takes a minute or two the first time.</p>';
  else {
    const few = d.stage === "facts" && d.n >= d.early ? `They need to be by at least ${d.need_voices} performers, so one favourite doesn't decide it. Yours are by ${d.voices}.` : "";
    const head = d.stage === "sure" ? (d.found.length ? `<h3>What sets them apart</h3><p class="cap">Only what's too strong to be luck.</p>` : "")
      : d.stage === "early" ? `<h3>Early signs</h3><p class="cap ts-early"><b>Not proven.</b> With ${d.n} of them, some of this can still be luck. ${left}</p>` : `<p class="cap">${few || `${plural(d.n, M)} so far: facts about each one, no conclusions yet. ${left}`}</p>`;
    body = head + (d.found.length ? `<div class="fnd-list">${d.found.map(card).join("")}</div>` : d.stage === "facts" ? "" : `<p class="dim">Nothing stands out clearly from your ${L}s yet. Your answers to "What tipped it?" help it look in the right place.</p>`);
    if (d.list.length) body += `<div class="ts-h"><h3>Worth another look</h3><button class="btn sm pri" data-ts-open>▶ Open in Review</button></div><p class="cap">${L}s that share the most of this. It picks out a ${M} it hasn't seen ${Math.round(10 * d.held.right)} times in 10. Only you decide.</p>
      <div class="ts-grid">${d.list.map((c) => `<article class="ts-c" data-sid="${esc(c.scene_id)}"><button class="ts-pic" data-ts-open="${esc(c.scene_id)}" aria-label="Open ${esc(c.title)} in Review">${tsImg(c)}</button><div><b>${esc(c.title)}</b><small class="dim">${c.performers.map(esc).join(", ")}</small><ul>${c.because.map((x) => `<li>${esc(x)}</li>`).join("")}</ul><button class="btn sm ghost" data-ts-stays="${esc(c.scene_id)}">Stays ${L}</button></div></article>`).join("")}</div>`;
    else if (d.stage === "sure" && d.held) body += `<p class="dim small">${L}s that share these traits will show here once Peaks can pick out a ${M} it hasn't seen well enough. It isn't there yet.</p>`;
  }
  if (d.n) body += `<h3>Each one</h3>${d.who.length ? `<p class="cap">Seen more than once: ${d.who.map((x) => `${esc(x.name)} (${x.n})`).join(", ")}</p>` : ""}<div class="ts-grid">${d.scenes.map((c) => `<article class="ts-c"><button class="ts-pic" data-ts-mine="${esc(c.scene_id)}" aria-label="Open ${esc(c.title)} in Review">${tsImg(c)}</button><div><b>${esc(c.title)}</b><small class="dim">${c.performers.map(esc).join(", ")}</small>${c.facts.length ? `<ul>${c.facts.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}<small class="dim">What tipped it?</small><div class="ts-taps">${tsTaps(c.scene_id, c.what)}</div></div></article>`).join("")}</div>`;
  const miss = d.n && d.ready ? [["picture", "picture"], ["light", "light"], ["sound", "sound"]].filter(([k]) => d.known[k] !== undefined && d.known[k] < 0.9).map(([k, n]) => `${n} for ${pc(d.known[k])}`) : [];
  el.innerHTML = `${fndSeg()}<h3>What makes a ${M}</h3><p class="cap">How your ${M}s differ from your ${L}s.${d.stale && d.ready && d.n ? " Updating…" : ""}</p>${sayRow}${body}${miss.length ? `<p class="faint small">Measured so far: ${miss.join(", ")} of these scenes. What isn't measured is left out.</p>` : ""}`;
}
async function tsOpen(p, sid) {                          // one of these lists, in Review, from this scene on
  cat.view = p.view || ""; cat.tier = p.tier || ""; cat.isNew = false; cat.performerId = ""; cat.sortTouched = false; cat.sortDir = "";
  $("#cat-q").value = ""; $("#cat-res").value = ""; $("#cat-mbps").value = ""; cat.f = CF_EMPTY();
  await openCatalogue();
  if (!cat.items.length) return toast("That list is empty now");
  cat.focus = Math.max(0, cat.items.findIndex((r) => r.scene_id === sid)); rv.fromCatalogue = true; rv.graded = new Set();
  go("review");
}
// after a Merveilleuse: what tipped it? A few taps if you like, gone by itself if you don't
const TIP = { performer: "Performer", body: "Body", outfit: "Outfit", action: "Action", light: "Lighting", picture: "Picture", sound: "Sound" };
function tipHide(sid) { const t = $("#tip-row"); if (t && (sid === undefined || t.dataset.sid === String(sid))) { clearTimeout(tipShow._t); t.remove(); } }
function tipShow(sid, title, undoKey = "Z") {
  tipHide(); $("#toast").hidden = true;
  const t = document.createElement("div"); t.id = "tip-row"; t.dataset.sid = sid; t.setAttribute("role", "group"); t.setAttribute("aria-label", "What tipped it?");
  t.innerHTML = `<p><b>What tipped it?</b> <span>${esc(title || "")}</span><small>${esc(gradeName("merveilleuse"))} ${undoKey ? ` — ${esc(undoKey)} to undo` : ""}</small><button class="tip-x" aria-label="Close">✕</button></p><div class="ts-taps">${Object.entries(TIP).map(([g, w]) => `<button class="ts-tap" data-ts-tap="${g}" data-sid="${esc(sid)}" aria-pressed="false">${w}</button>`).join("")}</div>`;
  (document.fullscreenElement || document.body).appendChild(t);
  const wait = (ms) => { clearTimeout(tipShow._t); tipShow._t = setTimeout(() => tipHide(sid), ms); };
  t.addEventListener("click", (e) => { if (e.target.closest(".tip-x")) tipHide(sid); else wait(5000); });
  wait(12000);
}
const tsWhyQ = {};
document.addEventListener("click", (e) => {
  const b = e.target.closest?.("[data-ts-tap]"); if (!b) return;
  const sid = b.dataset.sid, box = b.closest(".ts-taps"), on = !b.classList.contains("on");
  b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); b.blur();      // (keys go on grading)
  const what = [...box.querySelectorAll(".ts-tap.on")].map((x) => x.dataset.tsTap);
  tsWhyQ[sid] = (tsWhyQ[sid] || Promise.resolve()).then(() => api("/api/topshelf/why", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scene_id: sid, what }) }))
    .catch((x) => { b.classList.toggle("on", !on); b.setAttribute("aria-pressed", !on); toast(x.message, true); });
});
$("#fnd")?.addEventListener("click", async (e) => {
  const q = (s) => e.target.closest(s), which = q("[data-fnd-which]"), open = q("[data-ts-open]"), mine = q("[data-ts-mine]"), stay = q("[data-ts-stays]");
  if (which) { loadFindings.which = which.dataset.fndWhich; return loadFindings(); }
  if (open) return tsOpen({ view: "topshelf" }, open.dataset.tsOpen);
  if (mine) return tsOpen({ tier: "merveilleuse" }, mine.dataset.tsMine);
  if (!stay) return;
  const on = !stay.classList.contains("on"), c = stay.closest(".ts-c");
  stay.disabled = true;
  try {
    await api("/api/topshelf/stays", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scene_id: stay.dataset.tsStays, on }) });
    stay.classList.toggle("on", on); c.classList.toggle("off", on); stay.textContent = on ? "Undo" : `Stays ${gradeName("legendaire")}`;
  } catch (x) { toast(x.message, true); }
  stay.disabled = false;
});
$("#fnd")?.addEventListener("click", (e) => {
  const b = e.target.closest("[data-fnd-mix]"); if (!b) return;
  const slugs = b.dataset.fndMix.split(",");
  rcpOpen(null, slugs.map((slug) => ({ slug, name: slug })));
});
wireTabs("#taste-tabs", (t) => { if (t === "why") loadFindings(); if (t === "picker" && !pickItems.length) loadPicks(); if (t === "teach") loadNextSwipe(); $("#taste")?.classList.toggle("pic-wide", t === "picture");   // the players get the whole width
  if (t === "concepts") loadConcepts(true);
  if (t === "picture") { loadPic(); picToTop(); } else stopPicVideos(); });

// --- Picture quality: "which looks better?" and the measuring status -----------------------
const pic = { pair: null, busy: false, poll: null, playing: true, sound: false, hear: "a", frac: 0.5, mode: "pair" };
// how far your ratings are from switching on real scores
function picCalibWords(m) {
  if (!m) return "";
  if (m.calibrated) return `Scores are on — calibrated by ${plural(m.rated, "rating")} across ${m.bands_rated} bands.`;
  const more = Math.max(0, (m.need_rated || 20) - (m.rated || 0)), bands = Math.max(0, (m.need_bands || 3) - (m.bands_rated || 0));
  return `Rate one: ${m.rated || 0} of ${m.need_rated || 20} files rated` + (m.rated ? `, ${m.bands_rated} band${m.bands_rated === 1 ? "" : "s"} so far` : "") +
    ` — ${more ? `${more} more` : ""}${more && bands ? " and " : ""}${bands ? `at least ${bands} more band${bands === 1 ? "" : "s"}` : ""} to switch on scores.`;
}
function picModelWords(m, picks) {
  if (!m) return "";
  if (!m.trained) {
    const left = Math.max(0, (m.need || 25) - (m.pairs || 0));
    const own = (m.pairs || 0) + (m.implied || 0);
    return (Math.max(0, (m.need || 25) - own) ? `${plural(m.pairs || 0, "pick")} so far — ${Math.max(0, (m.need || 25) - own)} more (or a few ratings) and Peaks can start judging pictures your way.`
      : "Enough picks — Peaks learns from them as soon as more files are measured.") + " " + picCalibWords(m);
  }
  const pct = (x) => Math.round(x * 100) + "%";
  return `Agrees with your picks ${pct(m.agree)} of the time (bitrate alone: ${pct(m.baseline)}) — ` +
    (m.trusted ? "<b>used</b> for duplicate choices." : "not better than bitrate yet, so duplicates still go by file facts. More picks help.") +
    " " + picCalibWords(m);
}
// the two videos are stacked: Top and Bottom
const picStacked = () => true;              // one above the other, everywhere (largest on a widescreen too)
const picWord = (side) => (picStacked() ? (side === "a" ? "Top" : "Bottom") : (side === "a" ? "Left" : "Right"));
// both videos play the same stretch: a shared point (as a share of each scene), looped
const PIC_LOOP = 20;
function picSideHTML(x, side, label) {
  const facts = [x.res, x.mbps != null ? `${x.mbps} Mbps` : null, x.codec].filter(Boolean).join(" · ");
  return `<div class="pic-side" data-side="${side}">
      <div class="pic-vid"><video playsinline muted preload="auto" ${x.poster ? `poster="${esc(x.poster)}"` : ""}></video>
        <button class="pic-full" title="Fullscreen">⛶</button><button class="pic-ear" title="Hear this side">🔈</button></div>
      <div class="pic-meta"><b>${esc(label || picWord(side))}</b> · ${esc(facts || "?")}<div class="faint small pic-title" title="${esc(x.title)}">${esc(x.title)}</div></div>
    </div>`;
}
function picVideos() { return [...document.querySelectorAll("#pic-pair .pic-side video")]; }
function stopPicVideos() {
  for (const v of picVideos()) { try { v.pause(); } catch {} v.removeAttribute("src"); v.load(); }
}
function picApplySound() {
  for (const el of document.querySelectorAll("#pic-pair .pic-side")) {
    const v = el.querySelector("video"), on = pic.sound && el.dataset.side === pic.hear;
    v.muted = !on; el.classList.toggle("hearing", on);
  }
  const b = $("#pic-sound"); if (b) b.textContent = pic.sound ? `🔊 Sound: ${picWord(pic.hear).toLowerCase()}` : "🔇 Sound off";
}
function picSeek(frac) {
  pic.frac = frac;
  const p = pic.pair; if (!p) return;
  document.querySelectorAll("#pic-pair .pic-side").forEach((el) => {
    const v = el.querySelector("video"), x = p[el.dataset.side];
    const dur = v.duration || x.duration || 0, span = Math.min(PIC_LOOP, dur * 0.9);
    const at = Math.max(0, Math.min(dur - span, dur * frac));
    el.dataset.start = at; el.dataset.span = span;
    const go = () => { try { v.currentTime = at; } catch {} if (pic.playing) v.play().catch(() => {}); };
    if (v.readyState >= 1) go(); else v.addEventListener("loadedmetadata", go, { once: true });
  });
}
function picSetPlaying(on) {
  pic.playing = on;
  for (const v of picVideos()) { if (on) v.play().catch(() => {}); else v.pause(); }
  const both = pic.mode === "one" ? "" : " both";
  const b = $("#pic-play"); if (b) b.textContent = on ? `⏸ Pause${both}` : `▶ Play${both}`;
}
async function loadPicPair() {
  const box = $("#pic-pair"); if (!box) return;
  const la = document.querySelector('.pic-ans[data-ans="a"]'), lb = document.querySelector('.pic-ans[data-ans="b"]');
  if (la) la.textContent = picStacked() ? "▲ Top looks better" : "◀ Left looks better";
  if (lb) lb.textContent = picStacked() ? "▼ Bottom looks better" : "Right looks better ▶";
  stopPicVideos();
  box.classList.remove("enlarged"); box.dataset.big = "";
  let d;
  try { d = await api("/api/picture/pair"); } catch (e) { box.innerHTML = `<p class="dim">${esc(e.message)}</p>`; return; }
  pic.pair = d.pair;
  if (!d.pair) {
    box.innerHTML = `<div class="empty">Nothing to compare yet — Peaks needs at least two measured files.<br>
      <button class="btn sm" data-go="dashboard" data-sec="picture">Measure your library…</button></div>`;
  } else {
    box.innerHTML = picSideHTML(d.pair.a, "a") + picSideHTML(d.pair.b, "b");
    wirePicSides(box);
    pic.playing = true;
    picApplySound();
    picSeek(0.15 + Math.random() * 0.7);
    picSetPlaying(true);
  }
  picStatusLine();
}
function wirePicSides(box) {
  box.querySelectorAll(".pic-side").forEach((el) => {
    const v = el.querySelector("video"), side = el.dataset.side;
    v.src = sceneStreamUrl(pic.pair[side].stream);
    v.loop = true;                                              // a short file just starts over
    v.addEventListener("timeupdate", () => {                    // keep watching the same stretch
      const s0 = +el.dataset.start || 0, span = +el.dataset.span || PIC_LOOP;
      if (v.currentTime > s0 + span || v.currentTime < s0 - 1) { try { v.currentTime = s0; } catch {} }
    });
    el.addEventListener("mouseenter", () => { if (pic.hear !== side) { pic.hear = side; picApplySound(); } });
    el.querySelector(".pic-ear").onclick = (e) => { e.stopPropagation(); pic.hear = side; pic.sound = true; picApplySound(); };
    el.querySelector(".pic-full").onclick = (e) => { e.stopPropagation(); (v.requestFullscreen || v.webkitEnterFullscreen || (() => {})).call(v); };
    el.querySelector(".pic-vid").onclick = () => picEnlarge(side);
  });
}
// one file at a time: rate its picture on your scale (this is what pins the scores to your eye)
async function loadPicOne() {
  const box = $("#pic-pair"); if (!box) return;
  stopPicVideos();
  box.classList.remove("enlarged"); box.dataset.big = "";
  let d;
  try { d = await api("/api/picture/one"); } catch (e) { box.innerHTML = `<p class="dim">${esc(e.message)}</p>`; return; }
  if (!d.one) {
    pic.pair = null;
    box.innerHTML = `<div class="empty">Every measured file is rated — VR files aren't rated. Measure more of the library to rate more.</div>`;
  } else {
    pic.pair = { a: d.one };
    box.innerHTML = picSideHTML(d.one, "a", "Rate this picture");
    wirePicSides(box);
    pic.playing = true; pic.hear = "a";
    picApplySound();
    picSeek(0.15 + Math.random() * 0.7);
    picSetPlaying(true);
  }
  picStatusLine();
}
async function picRate(band) {
  if (pic.busy) return;
  const p = pic.pair;
  if (band === "skip" || !p) return loadPicOne();
  pic.busy = true;
  stopPicVideos();
  try {
    await api("/api/picture/rate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: p.a.key, band: +band }) });
  } catch (e) { toast(e.message, true); }
  pic.busy = false;
  loadPicOne();
}
const PIC_CAPS = {
  pair: `Which picture looks better? Both play the same stretch of their scene — judge the <b>picture</b>, not the scene: detail, smearing in motion, blocks, grain, judder. Tap a video to enlarge it.
    <span class="kbd-hint"><kbd>Space</kbd> play/pause · <kbd>N</kbd> another spot · <kbd>M</kbd> sound · <kbd>←</kbd> left · <kbd>→</kbd> right · <kbd>↑</kbd> both fine · <kbd>↓</kbd> both bad · <kbd>S</kbd> skip</span>`,
  one: `How good is this picture, to you? <b>Good</b> = just good enough; <b>Poor</b> = you'd replace it; <b>Reference</b> = as good as it gets. Your ratings set the scale every file's score is measured on.
    <span class="kbd-hint"><kbd>5</kbd>–<kbd>1</kbd> Reference … Poor · <kbd>Space</kbd> play/pause · <kbd>N</kbd> another spot · <kbd>M</kbd> sound · <kbd>S</kbd> skip</span>`,
};
// the big players fit under the controls only with the panel at the top of the page
function picToTop() { requestAnimationFrame(() => $("#pic-panel")?.scrollIntoView({ block: "start" })); }
function loadPic() {
  const one = pic.mode === "one";
  $("#pic-cap").innerHTML = PIC_CAPS[pic.mode];
  $("#pic-cap").hidden = !one;                            // compare: the help lives in a tooltip, the videos get the room
  $("#pic-mode").title = one ? "" : PIC_CAPS.pair.replace(/<[^>]+>/g, "").replace(/\s+/g, " ").trim();
  $("#pic-panel").classList.toggle("pic-compare", !one);
  document.querySelector("#pic-panel .pic-controls").hidden = one;
  $("#pic-rate").hidden = !one;
  document.querySelectorAll("#pic-mode [data-mode]").forEach((x) => x.classList.toggle("on", x.dataset.mode === pic.mode));
  $("#pic-play").textContent = one ? "⏸ Pause" : "⏸ Pause both";
  $("#pic-pair").classList.toggle("solo", one);
  const note = $("#pic-two-note"); if (note) note.hidden = one;
  return one ? loadPicOne() : loadPicPair();
}
$("#pic-mode")?.addEventListener("click", (e) => {
  const m = e.target.closest("[data-mode]"); if (!m || m.dataset.mode === pic.mode) return;
  pic.mode = m.dataset.mode; loadPic();
  picToTop();
});
$("#pic-rate")?.addEventListener("click", (e) => { const b = e.target.closest("[data-band]"); if (b) picRate(b.dataset.band); });
// tap a video: it fills the panel (the other stays small beside it — paused on a phone)
function picEnlarge(side) {
  const box = $("#pic-pair"), same = box.dataset.big === side;
  box.dataset.big = same ? "" : side;
  box.classList.toggle("enlarged", !same);
  for (const el of box.querySelectorAll(".pic-side")) {
    const v = el.querySelector("video");
    if (!same && el.dataset.side !== side) v.pause();     // the other one waits while you study this one
    else if (pic.playing) v.play().catch(() => {});
  }
}
async function picStatusLine() {
  try {
    const st = await api("/api/picture/status");
    $("#pic-status").innerHTML = picModelWords(st.model) +
      ` <span class="faint">· ${st.measured.toLocaleString()} of ${st.total.toLocaleString()} files measured</span>`;
  } catch { /* the pair still works */ }
}
async function picAnswer(ans) {
  if (pic.busy) return;
  const p = pic.pair;
  if (ans === "skip" || !p) return loadPicPair();
  pic.busy = true;
  stopPicVideos();
  try {
    await api("/api/picture/answer", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ a: p.a.key, b: p.b.key, ans }) });
  } catch (e) { toast(e.message, true); }
  pic.busy = false;
  loadPicPair();
}
$("#pic-panel")?.addEventListener("click", (e) => { const b = e.target.closest(".pic-ans"); if (b) picAnswer(b.dataset.ans); });
$("#pic-play")?.addEventListener("click", () => picSetPlaying(!pic.playing));
$("#pic-spot")?.addEventListener("click", () => picSeek(0.15 + Math.random() * 0.7));
$("#pic-sound")?.addEventListener("click", () => { pic.sound = !pic.sound; picApplySound(); });
document.addEventListener("keydown", (e) => {
  if (!$("#taste")?.classList.contains("active") || $("#pic-panel")?.hidden) return;
  if (e.target.closest("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (pic.mode === "one") {
    const band = { 1: "1", 2: "2", 3: "3", 4: "4", 5: "5", s: "skip", S: "skip" }[e.key];
    if (band) { e.preventDefault(); picRate(band); return; }
  } else {
    const k = { ArrowLeft: "a", ArrowRight: "b", ArrowUp: "fine", ArrowDown: "bad", s: "skip", S: "skip" }[e.key];
    if (k) { e.preventDefault(); picAnswer(k); return; }
  }
  if (e.key === " ") { e.preventDefault(); picSetPlaying(!pic.playing); }
  else if (e.key === "n" || e.key === "N") { e.preventDefault(); picSeek(0.15 + Math.random() * 0.7); }
  else if (e.key === "m" || e.key === "M") { e.preventDefault(); pic.sound = !pic.sound; picApplySound(); }
});
// Settings → Picture quality
async function loadPicSettings() {
  const box = $("#pic-set"); if (!box) return;
  clearTimeout(pic.poll);
  let st;
  try { st = await api("/api/picture/status"); } catch (e) { box.innerHTML = `<p class="dim">${esc(e.message)}</p>`; return; }
  const run = st.running, pr = (run && run.progress) || {};
  const eta = pr.eta_s != null ? (pr.eta_s > 5400 ? `${(pr.eta_s / 3600).toFixed(1)} h left` : `${Math.max(1, Math.round(pr.eta_s / 60))} min left`) : "";
  const pct = st.total ? Math.round(100 * st.measured / st.total) : 0;
  box.innerHTML = `
    <div class="field"><div class="l"><b>Measured</b><span>files Peaks has looked at</span></div>
      <div><b>${st.measured.toLocaleString()}</b> of ${st.total.toLocaleString()} (${pct}%)${st.failed ? ` · <span class="warn">${st.failed} unreadable</span>` : ""}
        <div class="bar"><i style="width:${pct}%"></i></div>
        ${run ? `<div class="small">Measuring now — ${pr.done || 0} of ${pr.total || "?"} this pass${eta ? ` · ${eta}` : ""}</div>` : ""}</div></div>
    <div class="field"><div class="l"><b>Your library</b><span>only when you ask; idle time only</span></div>
      <div>${st.backfill
        ? `<button class="btn" id="pic-stop">Stop measuring the library</button> <span class="dim small">it carries on whenever nothing heavier is running</span>`
        : `<button class="btn pri" id="pic-start">${st.finished ? "Measure what's new" : "Measure the library"}</button> <span class="dim small">${st.finished
          ? `last full pass finished ${esc(new Date(st.finished * 1000).toLocaleDateString())}; new files are measured after each ingest anyway`
          : "a few seconds per file, unreviewed scenes first; you can stop any time"}</span>`}</div></div>
    ${Object.values(st.bands || {}).some(Boolean) ? `<div class="field"><div class="l"><b>Across your library</b><span>scored files by band</span></div>
      <div class="pic-bands">${Object.entries(st.bands).reverse().map(([b, n]) => `<span class="pic-bandc b-${b.toLowerCase()}">${esc(b)} <b>${n.toLocaleString()}</b></span>`).join("")}
        ${st.vr ? `<span class="faint small">· ${st.vr.toLocaleString()} VR not scored</span>` : ""}</div></div>` : ""}
    <div class="field"><div class="l"><b>Your bar</b><span>learned from your picks and ratings</span></div>
      <div>${picModelWords(st.model)}<div class="small" style="margin-top:6px">${plural(st.picks, "pick")} and ${plural(st.rated || 0, "rating")} in Taste → Picture${st.from_duplicates ? ` · ${st.from_duplicates} from duplicates you resolved` : ""}
        · <button class="btn sm ghost" data-go="taste" id="pic-go-teach">Compare pictures…</button></div></div></div>`;
  $("#pic-start")?.addEventListener("click", async () => { await api("/api/picture/backfill?on=true", { method: "POST" }); loadPicSettings(); });
  $("#pic-stop")?.addEventListener("click", async () => { await api("/api/picture/backfill?on=false", { method: "POST" }); loadPicSettings(); });
  $("#pic-go-teach")?.addEventListener("click", () => setTimeout(() => document.querySelector('#taste-tabs [data-tab="picture"]')?.click(), 0));
  if (run && !$("#pic-set").closest(".sec").hidden) pic.poll = setTimeout(() => { if (!document.hidden && $("#pic-set")?.closest(".view")?.classList.contains("active")) loadPicSettings(); else pic.poll = setTimeout(loadPicSettings, 15000); }, 5000);
}
// a file's picture in a few words: the score once Peaks has learned your bar, else what's wrong
const PIC_SUBS = [["detail", "Detail"], ["compression", "Compression"], ["noise", "Noise"], ["motion", "Motion"], ["framing", "Framing"]];
function picSubsText(p) {
  const s = p.subs || {};
  return PIC_SUBS.filter(([k]) => s[k] != null).map(([k, n]) => `${n} ${s[k]}`).join(" · ");
}
function picChipHTML(p, { long = false } = {}) {
  if (!p) return "";
  if (p.vr) return long ? `<span class="faint">VR — not scored</span>` : "";
  const words = (p.reasons || []).slice(0, long ? 3 : 1).join(" · ");
  const tip = [p.score != null ? `Picture ${p.score}/100 — ${p.band}${p.conf ? ` (${p.conf})` : ""}` : "", picSubsText(p), (p.reasons || []).join(" · ")].filter(Boolean).join("\n");
  if (p.score == null) {
    if (!words) return long ? `<span class="faint">measured — nothing wrong found · ${esc(picSubsText(p))}</span>` : "";
    return `<span class="q qpic ${long ? "long" : ""}" title="${esc(tip)}">Picture · ${esc(words)}</span>`;
  }
  const cls = p.score < 50 ? "warn" : p.score >= 70 ? "hi" : "";
  const head = `Picture ${p.score} · ${p.band}${p.conf && p.conf !== "sure" ? ` · ${p.conf}` : ""}`;
  return `<span class="q qpic ${cls} ${long ? "long" : ""}" title="${esc(tip)}">${esc(head)}${words && long ? ` · ${esc(words)}` : ""}</span>` +
    (long ? `<div class="faint small pic-subs">${esc(picSubsText(p))}</div>` : "");
}
wireTabs("#ins-tabs", (t) => {
  if (t === "coverage") openExperimental();
  if (t === "health") openHealth();
  if (t === "arbiter") openArbiter();
  if (t === "moments") openMoments();
  if (t === "lab") openLab();
});

// --- Library health: saves, the model's view of each tier, the trim pool -------------
async function openHealth() {
  const box = $("#health-body"); if (!box) return;
  box.innerHTML = '<p class="dim">Reading your library…</p>';
  let h;
  try { h = await api("/api/library/health"); } catch (e) { box.innerHTML = `<p class="dim">${esc(e.message)}</p>`; return; }
  const n = (x) => (x ?? 0).toLocaleString();
  const pct = (a, b) => (b ? Math.round(100 * a / b) + "%" : "—");
  const order = ["merveilleuse", "legendaire", "exceptionnelle", "anomaly", "unreviewed", "rejected"].filter(liveTier);
  const rows = order.filter((t) => h.per_tier[t]).map((t) => {
    const x = h.per_tier[t];
    const w = x.scenes ? 100 * x.with_saves / x.scenes : 0;
    return `<tr><td>${tierChip(t)}</td><td>${n(x.scenes)}</td>
      <td><div class="hb"><i style="width:${w.toFixed(1)}%"></i></div><span>${esc(x.with_saves_words || "")}${fig(pct(x.with_saves, x.scenes))}</span></td>
      <td>${x.median_best != null ? W.sceneHTML(x.median_best, x.median_word && [x.median_band, x.median_word], x.median_rank ?? null) : "—"}</td></tr>`;
  }).join("");
  const bk = h.save_buckets, bmax = Math.max(1, ...Object.values(bk));
  const bars = Object.entries(bk).map(([k, v]) =>
    `<div class="hbk"><i style="height:${(100 * v / bmax).toFixed(1)}%"></i><b>${n(v)}</b><span>${k}</span></div>`).join("");
  const t = h.trim, a = t.ages;
  const trend = await trendHTML();
  box.innerHTML = trend + `
    <div class="hgrid">
      <div class="card pad hcard"><span class="tq-l">Scenes with saved moments</span>
        <span class="tq-v tq-words">${esc(cap(h.with_saves_words || ""))}${fig(pct(h.with_saves, h.scenes))}</span>
        <span class="faint small">${n(h.with_saves)} of ${n(h.scenes)} scenes · ${n(h.saves_total)} saves</span></div>
      <div class="card pad hcard hlink" data-open-view="saved"><span class="tq-l">Ready for ${esc(gradeName("legendaire"))}</span>
        <span class="tq-v">${n(h.legendaire_candidates)}</span>
        <span class="faint small">scenes with saves that aren't ${esc(gradeName("legendaire"))} yet → review</span></div>
      <div class="card pad hcard hlink" data-open-view="passed"><span class="tq-l">Passed over on the megaboard</span>
        <span class="tq-v">${n(h.passed_over)}</span>
        <span class="faint small">shown often, never saved or explored → review</span></div>
      <div class="card pad hcard hlink" data-open-view="trim"><span class="tq-l">Trim pool</span>
        <span class="tq-v">${n(t.count)}</span>
        <span class="faint small">no saves, past ${h.grace_days} days · ${fmtBytes(t.bytes)} · ${n(t.suggest_reject)} suggested to reject → review</span></div>
    </div>
    <div class="hgrid two">
      <div class="card pad"><h3>By tier</h3>
        <table class="htab"><thead><tr><th>Tier</th><th>Scenes</th><th>With saved moments</th><th title="How the taste model rates a typical scene in this tier (its median best moment, against all your scenes) — do your grades and the model agree?">Typical best moment</th></tr></thead>
        <tbody>${rows}</tbody></table>
        ${h.weak_legendaire ? `<p class="faint small">${n(h.weak_legendaire)} ${esc(gradeName("legendaire"))} scenes have a best moment in the library's bottom quarter — the model disagrees with you there (your grade wins; it's a hint for the model).</p>` : ""}</div>
      <div class="card pad"><h3>Saved moments per scene</h3><div class="hbars">${bars}</div>
        <h3 style="margin-top:14px">Scenes without saves, by age</h3>
        <p class="small">${n(a.new)} new (under ${h.grace_days} days, protected) · ${n(a["30d-6mo"])} 30 days–6 months · ${n(a["6mo+"])} over 6 months${a.unknown ? ` · ${n(a.unknown)} unknown age` : ""}${t.unembedded ? ` · ${n(t.unembedded)} not embedded yet (can't be judged)` : ""}</p></div>
    </div>${whoHealth(h.who)}`;
}
// --- the Arbiter: why Peaks agrees or disagrees with your grade --------------------------
// The verdict on a graded scene comes from a model that never saw that grade, and the
// argument is its log-odds gap split exactly into what it looked at.
const ARG_COLOR = { legendaire: "var(--cv-leg)", exceptionnelle: "var(--cv-exc)", reject: "var(--cv-rej)", merveilleuse: "var(--cv-mer)" };
const argCache = {};
async function argueLoad(sid, el, i) {
  el.hidden = false;
  if (!argCache[sid]) el.innerHTML = '<span class="faint small">Weighing it up…</span>';
  try { argCache[sid] = argCache[sid] || await api(`/api/tiers/explain/${encodeURIComponent(sid)}`); }
  catch (e) { el.innerHTML = `<span class="faint small">${esc(e.message)}</span>`; return; }
  el.innerHTML = argueHTML(argCache[sid], i) + `<div class="crit" data-crit-sid="${esc(sid)}">${critState[sid] ? critHTML(sid, critState[sid]) : ""}</div>`;
  if (!critState[sid]) critLoad(sid);
}
function argueHTML(e, i) {
  if (!e.ok) return `<span class="faint small">${esc(e.reason || "no argument to make")}</span>`;
  const nm = (c) => esc(e.names[c] || c), a = e.verdict, b = e.against;
  const head = e.yours
    ? (e.agree === "agree"
      ? `Peaks agrees: <b>${nm(a)}</b> ${Math.round(e.conf * 100)}%`
      : `You: <b>${esc(e.yours_name || nm(e.yours))}</b> · Peaks: <b>${nm(a)}</b> ${Math.round(e.conf * 100)}% — it rates this <b>${e.agree}</b> than you`)
    : `Peaks: <b>${nm(a)}</b> ${Math.round(e.conf * 100)}% over ${nm(b)}`;
  const honest = e.honest ? `<span class="faint small" title="Judged by a model trained without this scene's grade, so your grade can't sway it">· judged without your grade</span>` : "";
  const max = Math.max(0.5, ...e.groups.map((g) => Math.abs(g.push)));
  const rows = e.groups.map((g) => {
    const w = (50 * Math.abs(g.push) / max).toFixed(1), toA = g.push >= 0;
    const facts = (g.facts || []).map((f) => `<div class="arg-fact">${esc(f)}</div>`).join("");
    return `<div class="arg-row" title="${esc(g.label)}: ${g.push >= 0 ? "+" : ""}${g.push.toFixed(2)} log-odds toward ${toA ? (e.names[a] || a) : (e.names[b] || b)}">
      <span class="arg-l">${esc(g.label)}</span>
      <span class="arg-bar"><i style="${toA ? `left:50%;width:${w}%` : `right:50%;width:${w}%`};background:${ARG_COLOR[toA ? a : b] || "var(--cv-1)"}"></i></span>
      <span class="arg-v">${g.push >= 0 ? "+" : "−"}${Math.abs(g.push).toFixed(2)}</span>${facts}</div>`;
  }).join("");
  const look = (c) => ((e.lookalikes || {})[c] || []).map((x) =>
    `<span class="arg-look" title="${esc(x.title)} · ${Math.round(x.sim * 100)}% alike"><img data-lsrc="${x.cover}" alt="" onerror="this.style.visibility='hidden'" /></span>`).join("");
  const moms = (c) => ((e.moments || {})[c] || []).map((m) =>
    `<img class="arg-m" data-lsrc="${m.thumb}" data-sid="${esc(e.scene_id)}" data-t="${m.t}" title="${fmt(m.t)} — pulls toward ${esc(e.names[c] || c)}" />`).join("");
  const words = e.words && Object.keys(e.words).length
    ? `<div class="arg-words"><span class="faint small" title="Your concepts, shown only when they genuinely separate these two tiers in your library">hint ·</span> ${[a, b].map((c) =>
      (e.words[c] || []).length ? `leans ${(e.words[c] || []).map((w) => w.kind === "concept"
        ? `<b class="arg-cx" title="Your concept — learned from your marks">◇ ${esc(w.term)}</b>` : `<i>${esc(w.term)}</i>`).join(", ")} <span class="faint">(like your ${nm(c)})</span>` : "").filter(Boolean).join(" · ")}</div>` : "";
  const ruling = e.yours && e.agree !== "agree" && i != null ? `<div class="arg-rule">
      <button class="btn sm pri" data-arg-grade="${esc(a)}" data-i="${i}">Peaks is right → ${nm(a)}</button>
      <button class="btn sm" data-arg-keep data-i="${i}">I'm right — keep ${esc(e.yours_name || nm(e.yours))}</button></div>
    <div class="arg-say"><input data-arg-say placeholder="Because… say it in your words (e.g. “flat lighting”)" maxlength="60" />
      <button class="btn sm ghost" data-arg-say-btn title="Turn your words into a concept Peaks learns from a few marks">Teach Peaks this</button></div>` : "";
  return `<div class="arg-head">${head} ${honest}</div>
    <div class="arg-axis"><span style="color:${ARG_COLOR[b] || ""}">← ${nm(b)}</span><span style="color:${ARG_COLOR[a] || ""}">${nm(a)} →</span></div>
    ${rows}
    <div class="arg-row arg-total"><span class="arg-l">Overall</span><span class="arg-v">${e.gap >= 0 ? "+" : "−"}${Math.abs(e.gap).toFixed(2)}</span><span class="faint small">${esc(e.summary || "")}</span></div>
    <div class="arg-cols"><div><span class="faint small">Looks most like your ${nm(a)}</span><div>${look(a)}</div></div>
      <div><span class="faint small">…and your ${nm(b)}</span><div>${look(b)}</div></div></div>
    ${(e.moments || {})[a] ? `<div class="arg-cols"><div><span class="faint small">Moments that say ${nm(a)}</span><div>${moms(a)}</div></div>
      <div><span class="faint small">Moments that say ${nm(b)}</span><div>${moms(b)}</div></div></div>` : ""}
    ${words}${ruling}`;
}
document.addEventListener("click", (ev) => {
  const why = ev.target.closest("[data-why]");
  if (why) {
    const card = why.closest(".cat-card"), el = card && card.querySelector(".argue");
    if (el) { if (!el.hidden && el.innerHTML) { el.hidden = true; return; } argueLoad(why.dataset.why, el, +card.dataset.i); }
    return;
  }
  const g = ev.target.closest("[data-arg-grade]");
  if (g) { const i = +g.dataset.i; focusCat(i, false); gradeCat(i, g.dataset.argGrade === "reject" ? "reject" : g.dataset.argGrade); return; }
  const say = ev.target.closest("[data-arg-say-btn]");
  if (say) {                                        // your reason, in your words → a concept to teach
    const v = say.parentElement.querySelector("[data-arg-say]").value.trim(); if (!v) return;
    api("/api/concepts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: v, vr: !!cat.items[+(say.closest(".cat-card")?.dataset.i ?? -1)]?.vr }) })
      .then(async (c) => {
        labTab("concepts");
        await loadConcepts(true); cxTeach(c.slug);
        toast(`“${c.name}” — mark a few frames and Peaks learns it`);
      }).catch((err) => toast(err.message, true));
    return;
  }
  const k = ev.target.closest("[data-arg-keep]");
  if (k) { const i = +k.dataset.i; focusCat(i, false); keepCat(i); return; }
  const m = ev.target.closest(".arg-m");
  if (m) {
    const it = cat.items.find((x) => x.scene_id === m.dataset.sid);
    if (it) openViewer({ ...it, stream: it.stream, time: +m.dataset.t, key: (it.moments[0] || {}).key });
  }
});
// cards in the disagreement lists open their argument straight away
const argueQ = { q: [], active: 0, io: null };
function arguePump() {
  while (argueQ.active < 3 && argueQ.q.length) {
    const { c } = argueQ.q.shift();
    const el = c.querySelector(".argue"), it = cat.items[+c.dataset.i];
    if (!el || !it || !it.pred || !el.hidden || !c.isConnected) continue;
    argueQ.active++;
    Promise.resolve(argueLoad(it.scene_id, el, +c.dataset.i)).finally(() => { argueQ.active--; arguePump(); });
  }
}
function argueAutoOpen() {
  if (!["promote", "second", "arbiter"].includes(cat.view)) return;
  // as each card scrolls into view, three at a time — not ~120 requests the moment the page draws
  if (!argueQ.io && "IntersectionObserver" in window) {
    argueQ.io = new IntersectionObserver((entries) => {
      for (const e of entries) if (e.isIntersecting) { argueQ.io.unobserve(e.target); argueQ.q.push({ c: e.target }); }
      arguePump();
    }, { rootMargin: "200px 0px" });
  }
  document.querySelectorAll("#cat-list .cat-card").forEach((c) => {
    const el = c.querySelector(".argue"), it = cat.items[+c.dataset.i];
    if (!(el && it && it.pred && el.hidden)) return;
    if (argueQ.io) argueQ.io.observe(c); else { argueQ.q.push({ c }); }
  });
  if (!argueQ.io) arguePump();
}

// --- charts (small, single-series, plain SVG + a hover readout) ----------------------------
function lineChart(pts, { y, fmtY, dashedUntil, h = 140 } = {}) {
  if (pts.length < 2) return '<p class="faint small">Not enough history yet.</p>';
  const W = 640, H = h, L = 44, R = 8, T = 8, B = 20;
  const ys = pts.map((p) => p[y]), lo = Math.min(...ys), hi = Math.max(...ys), span = hi - lo || 1;
  const X = (i) => L + (W - L - R) * i / (pts.length - 1), Y = (v) => T + (H - T - B) * (1 - (v - lo) / span);
  const path = (seg) => seg.map(([i, v], k) => `${k ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join("");
  const all = pts.map((p, i) => [i, p[y]]);
  const cut = dashedUntil != null ? pts.findIndex((p) => !p.rec) : 0;      // 0: all solid
  const solid = cut > 0 ? all.slice(cut - 1) : (cut === 0 ? all : []), dashed = cut > 0 ? all.slice(0, cut) : (cut < 0 ? all : []);
  const grid = [lo, lo + span / 2, hi].map((v) => `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" class="cg"/><text x="${L - 6}" y="${Y(v) + 4}" class="ct" text-anchor="end">${esc(fmtY(v))}</text>`).join("");
  const first = pts[0].d, last = pts[pts.length - 1].d;
  return `<div class="chart" data-pts='${esc(JSON.stringify(pts.map((p) => [p.d, p[y], !!p.rec])))}' data-fmt="${y}">
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${esc(y)} over time">
      ${grid}
      ${dashed.length > 1 ? `<path d="${path(dashed)}" class="cl dashed"/>` : ""}
      ${solid.length > 1 ? `<path d="${path(solid)}" class="cl"/>` : ""}
      <text x="${L}" y="${H - 4}" class="ct">${esc(first)}</text><text x="${W - R}" y="${H - 4}" class="ct" text-anchor="end">${esc(last)}</text>
      <line class="cx" x1="0" x2="0" y1="${T}" y2="${H - B}" visibility="hidden"/>
    </svg><div class="ctip" hidden></div></div>`;
}
function barChart(items, { label, value, fmtV }) {
  if (!items.length) return '<p class="faint small">Nothing yet.</p>';
  const max = Math.max(...items.map(value), 1e-9);
  return `<div class="ibars">${items.map((x) => `<div class="ibar" title="${esc(label(x))}: ${esc(fmtV(value(x)))}">
    <span class="bl">${esc(label(x))}</span><span class="bt"><i style="width:${(100 * value(x) / max).toFixed(1)}%"></i></span><span class="bv">${esc(fmtV(value(x)))}</span></div>`).join("")}</div>`;
}
document.addEventListener("mousemove", (ev) => {
  const c = ev.target.closest(".chart"); if (!c) return;
  const svg = c.querySelector("svg"), tip = c.querySelector(".ctip"), x = c.querySelector(".cx");
  const pts = JSON.parse(c.dataset.pts), r = svg.getBoundingClientRect();
  const fx = (ev.clientX - r.left) / r.width * 640, L = 44, R = 8;
  const i = Math.max(0, Math.min(pts.length - 1, Math.round((fx - L) / (640 - L - R) * (pts.length - 1))));
  const px = L + (640 - L - R) * i / (pts.length - 1);
  x.setAttribute("x1", px); x.setAttribute("x2", px); x.setAttribute("visibility", "visible");
  const [d, v, rec] = pts[i];
  tip.hidden = false; tip.style.left = `${(100 * px / 640).toFixed(1)}%`;
  tip.textContent = `${d} · ${c.dataset.fmt === "gb" ? fmtBytes(v * 1e9) : (+v).toLocaleString() + " scenes"}${rec ? " (reconstructed)" : ""}`;
});
document.addEventListener("mouseout", (ev) => {
  const c = ev.target.closest && ev.target.closest(".chart");
  if (c && !c.contains(ev.relatedTarget)) { c.querySelector(".ctip").hidden = true; c.querySelector(".cx").setAttribute("visibility", "hidden"); }
});

// --- settling the library: the questions left ------------------------------------------------
async function loadSettleMini() {                 // Insights → Overview: one line, the card lives in the Lab
  const box = $("#settle-mini"); if (!box) return;
  let d; try { d = await api("/api/settle"); } catch { return; }
  if (!d.ok) return;
  box.innerHTML = `<p class="small settle-mini"><b>${(d.unsettled || 0).toLocaleString()}</b> question${d.unsettled === 1 ? "" : "s"} left before your library is settled ·
    <a href="#/lab" data-lab-tab="settle">Lab → Settle</a></p>`;
}
async function loadSettleCard() {
  const box = $("#settle-card"); if (!box) return;
  let d;
  try { d = await api("/api/settle"); } catch { return; }
  if (!d.ok) { box.innerHTML = ""; return; }
  const n = (x) => (x ?? 0).toLocaleString(), t = d.threshold;
  const pts = (d.history || []).map((h) => ({ d: new Date(h.at * 1000).toLocaleDateString(), unsettled: h.unsettled }));
  const cal = t.measured ? `Peaks is right ${Math.round(100 * t.accuracy)}% of the time above ${Math.round(100 * t.t)}% sure (checked on ${n(t.above)} of your grades, each judged without its own grade) — those disagreements are marked “sure”, the rest “leaning”.`
    : `Not enough grades yet to measure where Peaks is right 9 times in 10 — it uses ${Math.round(100 * t.t)}% sure until it can.`;
  box.innerHTML = `<div class="panel stat-card settle-card"><h3>Settling your library</h3>
    <div class="settle-top"><div><span class="settle-n">${n(d.unsettled)}</span><span class="settle-l">question${d.unsettled === 1 ? "" : "s"} left</span></div>
      <div class="settle-parts"><span><b>${n(d.disagree)}</b> grades Peaks disagrees with <span class="faint">(${n(d.disagree_sure)} confidently)</span></span>
        ${d.drain ? `<span><b>${n(d.drain)}</b> to place</span>` : ""}
        <span><b>${n(d.agree)}</b> grades it agrees with</span></div>
      <button class="btn pri" data-settle-start ${d.unsettled ? "" : "disabled"}>Start settling</button></div>
    ${d.projection ? `<p class="small">At the rate your answers have been settling others (about ${d.projection.per_answer} each), that's roughly <b>${n(d.projection.answers)} more answers</b>.</p>` : ""}
    ${pts.length > 1 ? lineChart(pts, { y: "unsettled", fmtY: (v) => Math.round(v).toLocaleString(), h: 110 }) : ""}
    <p class="faint small">${esc(cal)} Only graded scenes — unreviewed ones are left to <a href="#" data-settle-likely>Likely keepers</a> and Quality check. Peaks never grades anything itself.</p></div>
    <div id="crit-card"></div>`;
  loadCritCard();
}
// Insights: what matters to you — your five criteria, how much each moves your grades
async function loadCritCard() {
  const box = $("#crit-card"); if (!box) return;
  let d; try { d = await api("/api/criteria"); } catch { return; }
  const rows = d.criteria.map((c) => {
    const status = c.used ? `<b class="lab-win">learned</b> · right ${Math.round(100 * c.acc)}% on answers it didn't learn from`
      : c.needs ? `<span class="faint">needs ${c.needs} more answer${c.needs === 1 ? "" : "s"}</span>`
      : `<span class="faint">not reliable yet${c.acc != null ? ` (${Math.round(100 * c.acc)}%)` : ""}</span>`;
    const bar = c.moves != null ? `<span class="crit-bar" title="How strongly it goes with your grades (rank correlation)"><i style="width:${Math.max(2, Math.round(100 * Math.max(0, c.moves)))}%"></i></span> ${c.moves.toFixed(2)}` : "—";
    return `<tr><td><b>${esc(c.word)}</b></td><td class="small">${c.labels} (${c.yes}▲ ${c.no}▼)</td><td class="small">${status}</td><td class="small">${bar}</td></tr>`;
  }).join("");
  const top = d.criteria.filter((c) => c.moves != null && c.moves >= 0.15).sort((a, b) => b.moves - a.moves);   // a real link only
  box.innerHTML = `<div class="panel stat-card"><h3>What matters to you</h3>
    <p class="faint small">Your five criteria. Tell Peaks why with the ▲/▼ chips when you settle (or in Why? and the player), and rate performers' face and body on their page.
      ${top.length ? `So far <b>${esc(top[0].word)}</b> goes with your grades most${top.length > 1 ? `, then ${esc(top[1].word)}` : ""}.` : ""}</p>
    <table class="htab"><thead><tr><th></th><th>answers</th><th>Peaks' score</th><th>moves your grade</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="small">${d.in_grading ? `<b class="lab-win">In use for grading</b> — it made Peaks' verdicts better on scenes it didn't learn from (${d.gain > 0 ? "+" : ""}${Math.round(100 * (d.gain || 0))} pts).`
      : '<span class="faint">Not used for grading yet — it switches on by itself once it makes Peaks\' verdicts better on scenes it didn\'t learn from.</span>'}
      ${d.performers_rated ? ` · ${d.performers_rated} performer${d.performers_rated === 1 ? "" : "s"} rated` : ""}</p>
    <button class="btn sm" data-rate-performers>⭐ Rate performers (face, body, action)</button></div>`;
}
document.addEventListener("click", (e) => {
  if (e.target.closest("[data-settle-start]")) { cat.view = "settle"; cat.tier = ""; go("catalogue"); openCatalogue(); }
  else if (e.target.closest("[data-settle-likely]")) { e.preventDefault(); cat.view = "likely"; cat.tier = ""; go("catalogue"); openCatalogue(); }
});
function rvSettleBanner(r) {
  const box = $("#rv-settle"); if (!box) return;
  const s = r.settle;
  box.hidden = !s;
  if (!s) return;
  box.className = "rv-settle " + s.kind;
  box.innerHTML = (s.kind === "disagree"
    ? `<span>⚖ ${esc(s.why)} — keep yours (Keep mine, or press your grade) or grade again; either way it won't be asked again</span><button class="btn sm" data-settle-keep="${esc(r.scene_id)}">Keep mine</button>`
    : `<span>↪ ${esc(s.why)} — grade it into a live tier</span>`);
}
// the chips under the grade buttons — every scene in the player, new or settling
function rvCritRow(r) {
  const el = $("#rv-crit"); if (!el) return;
  const sid = String(r.scene_id);
  const have = critState[sid] || (r.settle && r.settle.criteria);   // latest known (your taps update it) before a list's copy
  el.dataset.critSid = sid;
  el.innerHTML = have ? critHTML(sid, have) : "";
  critLoad(sid);                                                   // always: end up exactly what's saved
}
// a reply that left before your last tap on that scene is older than what you see: never used
const critTapAt = {};
async function critFetch(sid) {
  const asked = Date.now();
  const c = await apiSoon(`/api/scene/${encodeURIComponent(sid)}/criteria`);
  if ((critTapAt[sid] || 0) >= asked) return null;
  critState[sid] = { ...(critState[sid] || {}), ...c };
  return critState[sid];
}
async function critPrefetch(sid) {
  sid = String(sid); if (critState[sid]) return;
  try { await critFetch(sid); } catch {}
}
// --- your criteria: tell Peaks why (▲ better than it gave credit for, ▼ worse) -----------------
const CRIT = [["body", "Body"], ["face", "Face"], ["outfit", "Outfit"], ["action", "Action"], ["quality", "Quality"]];
const critState = {};
function critHTML(sid, c) {
  critState[sid] = c;
  const mine = c.reasons || {}, read = c.read || {};
  return `<span class="crit-h small" title="Tap ▲ for a strength of this scene, ▼ for a weakness (or where it's better / worse than Peaks gave it credit for) — Peaks learns your five criteria from it">What made it?</span>`
    + CRIT.map(([a, w]) => {
      const v = mine[a] || 0, rd = read[a];
      return `<span class="crit-c ${c.teach === a && !v ? "teach" : ""}" title="${rd ? `Peaks reads ${w}: ${rd.band}` : `${w}: Peaks has no read yet`}${c.teach === a && !v ? " — the one Peaks would most like to know" : ""}">
        <b>${w}</b>${rd ? `<i class="crit-rd ${rd.band}">${rd.band}</i>` : ""}
        <button class="crit-b ${v > 0 ? "on" : ""}" data-crit="${esc(sid)}" data-a="${a}" data-v="${v > 0 ? 0 : 1}" aria-label="${w} better">▲</button><button class="crit-b ${v < 0 ? "on" : ""}" data-crit="${esc(sid)}" data-a="${a}" data-v="${v < 0 ? 0 : -1}" aria-label="${w} worse">▼</button>${a === "outfit" ? ` <a class="small faint" href="#" data-crit-word title="Teach Peaks a word for it — heels, lingerie, fishnets…">+word</a>` : ""}</span>`;
    }).join("");
}
const critHere = (sid) => $("#rv-crit")?.dataset.critSid === sid && $("#review").classList.contains("active") && !hlShowing() && !document.hidden;
document.addEventListener("visibilitychange", () => { const el = $("#rv-crit"), sid = el?.dataset.critSid; if (sid && !el.firstChild && critHere(sid)) critLoad(sid); });
async function critLoad(sid, n = 0) {
  sid = String(sid);
  let c; try { c = await critFetch(sid); }
  catch {                                                          // Review's scene asks again, while it's the one on screen
    if (n < CXL_AGAIN.length && critHere(sid)) setTimeout(() => { if (critHere(sid)) critLoad(sid, n + 1); }, CXL_AGAIN[n]);
    return;
  }
  if (!c) return;
  // the rows are looked up now, not before asking: one you've moved to another scene is left alone
  document.querySelectorAll(`.crit[data-crit-sid="${CSS.escape(sid)}"]`).forEach((el) => { el.innerHTML = critHTML(sid, c); });
}
document.addEventListener("click", async (e) => {
  if (e.target.closest("[data-crit-word]")) { e.preventDefault(); go("concepts"); return; }
  const b = e.target.closest("[data-crit]"); if (!b) return;
  e.preventDefault(); e.stopPropagation();
  const sid = b.dataset.crit, a = b.dataset.a, v = +b.dataset.v;
  const paint = (c) => document.querySelectorAll(`.crit[data-crit-sid="${CSS.escape(sid)}"]`).forEach((el) => { el.innerHTML = critHTML(sid, c); });
  critTapAt[sid] = Date.now();
  const before = critState[sid] || {};
  const reasons = { ...(before.reasons || {}) }; if (v) reasons[a] = v; else delete reasons[a];
  paint({ ...before, reasons, teach: null });            // show the tap at once; the save follows
  try {
    const r = await api(`/api/scene/${encodeURIComponent(sid)}/criteria`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ aspect: a, value: v }) });
    const now = critState[sid] || {};
    paint({ ...now, reasons: { ...(now.reasons || {}), [a]: r.reasons[a] || 0 }, read: r.read || now.read, teach: null });
  } catch (err) {
    const now = critState[sid] || {}, back = { ...(now.reasons || {}) };
    if ((before.reasons || {})[a]) back[a] = before.reasons[a]; else delete back[a];
    paint({ ...now, reasons: back }); toast(err.message, true);
  }
});
document.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-settle-keep]"); if (!b) return;
  b.disabled = true;
  // move on at once (like a grade): the ruling saves behind you, and comes back if it fails
  const r = rv.items[rv.i], was = r && r.settle;
  const saving = api(`/api/settle/rule/${encodeURIComponent(b.dataset.settleKeep)}`, { method: "POST" });
  if (r && r.scene_id === b.dataset.settleKeep) r.settle = null;
  toast("Your grade stands — settled");
  try { rvMove(1); } catch (err) { console.warn(err); }
  try {
    await saving;
  } catch (err) {
    if (r && was && !r.settle) r.settle = was;
    toast(`Keep mine didn't save (${err.message}) — the question is back on that scene`, true);
  }
});

// --- Insights → Arbiter ----------------------------------------------------------------
async function openArbiter(again = 0) {
  const box = $("#arbiter-body"); if (!box) return;
  if (!again) box.innerHTML = '<p class="dim">Asking for honest verdicts…</p>';
  let s;
  try { s = await api("/api/insights/arbiter"); } catch (e) { box.innerHTML = `<p class="dim">${esc(e.message)}</p>`; return; }
  if (isUpdating(s) && again < 6) setTimeout(() => { if ($("#arbiter-body")?.offsetParent) openArbiter(again + 1); }, 4000);
  if (!s.ok) { box.innerHTML = `<p class="dim">${esc(s.reason)}</p>`; return; }
  const nm = (c) => esc(s.names[c] || c), pc = (x) => Math.round(100 * x) + "%";
  const BEST_FIRST = ["legendaire", "exceptionnelle", "reject"];
  const cls = BEST_FIRST.filter((c) => s.classes.includes(c));
  const grid = `<table class="arb-grid"><thead><tr><th class="faint small">You ↓ · Peaks →</th>${cls.map((c) => `<th>${nm(c)}</th>`).join("")}</tr></thead><tbody>${cls.map((g) => {
    const tot = Object.values(s.grid[g]).reduce((a, b) => a + b, 0) || 1;
    return `<tr><th>${nm(g)}</th>${cls.map((v) => {
      const n = s.grid[g][v], sh = n / tot, diag = g === v;
      return `<td class="${diag ? "diag" : n ? "dis" : ""}" ${!diag && n ? `data-cell="${g}>${v}"` : ""} style="--sh:${sh.toFixed(3)}" title="You graded ${n} ${s.names[g] || g}; Peaks says ${s.names[v] || v}${!diag && n ? " — click to review them" : ""}">${n ? n.toLocaleString() : "·"}</td>`;
    }).join("")}</tr>`;
  }).join("")}</tbody></table>`;
  const per = cls.map((c) => `<div class="card pad hcard"><span class="tq-l">${nm(c)}</span><span class="tq-v">${s.per_tier[c].n ? pc(s.per_tier[c].agree / s.per_tier[c].n) : "—"}</span><span class="faint small">${s.per_tier[c].agree} of ${s.per_tier[c].n} agree</span></div>`).join("");
  const clusters = s.clusters.length ? s.clusters.map((c) => `<li><b>${esc(c.value)}</b> <span class="faint">(${c.kind})</span> — Peaks rates these <b>${c.way}</b> than you: ${c.same_way} of ${c.n}</li>`).join("")
    : '<li class="faint">Nothing stands out: where you disagree, it isn\'t one studio, performer, resolution or picture band.</li>';
  const calib = barChart(s.calibration, { label: (b) => `says ${Math.round(b.lo * 100)}–${Math.round(b.hi * 100)}% (${b.n})`, value: (b) => b.right, fmtV: (v) => `right ${pc(v)}` });
  const drivers = s.drivers && s.drivers.groups ? barChart(s.drivers.groups, { label: (g) => g.label, value: (g) => g.share, fmtV: pc }) : '<p class="faint small">Needs both Légendaire and Exceptionnelle graded.</p>';
  const words = s.words.length ? `<p class="small">${s.words.map((w) => `<span class="q ${w.kind === "concept" ? "cx" : ""}" title="${w.kind === "concept" ? "your concept · " : ""}effect size ${w.d}">${w.kind === "concept" ? "◇ " : ""}${esc(w.term)} → ${esc(w.favours)}</span>`).join(" ")}</p>`
    : '<p class="faint small">None of your concepts reliably separate your tiers, so none are shown. Teach some in Concepts.</p>';
  box.innerHTML = `
    <div class="hgrid"><div class="card pad hcard"><span class="tq-l">Peaks agrees with you</span><span class="tq-v">${pc(s.agree)}</span>
      <span class="faint small">on ${s.n.toLocaleString()} graded scenes, each judged without its grade${s.trained_at ? ` · trained ${esc(s.trained_at)}` : ""}</span></div>${per}</div>
    <div class="hgrid two">
      <div class="card pad"><h3>Your grade vs Peaks' verdict</h3>${grid}<p class="faint small">Off the diagonal are the disagreements — click a number to rule on them.</p></div>
      <div class="card pad"><h3>Where you part ways</h3><ul class="arb-cl">${clusters}</ul>
        <h3 style="margin-top:14px">How much its confidence is worth</h3>${calib}</div></div>
    <div class="hgrid two">
      <div class="card pad"><h3>What separates ${nm("legendaire")} from ${nm("exceptionnelle")}</h3>${drivers}</div>
      <div class="card pad"><h3>In words <span class="faint small">(hint)</span></h3>${words}</div></div>`;
}
document.addEventListener("click", (ev) => {
  const c = ev.target.closest("[data-cell]"); if (!c) return;
  cat.view = "arbiter"; cat.cell = c.dataset.cell; cat.tier = ""; go("catalogue"); openCatalogue();
});

// --- Insights → Moments -------------------------------------------------------------------
async function openMoments() {
  const box = $("#moments-body"); if (!box) return;
  if (!box.dataset.drawn) box.innerHTML = '<p class="dim">Checking Peaks\' picks against your saves…</p>';
  try {
    await swrAll(["/api/insights/moments", "/api/moments/zoom"], ([m, z]) => { drawMoments(m, z); box.dataset.drawn = "1"; },
      ["/api/moments/zoom"]);                      // the zoom is extra
  } catch (e) { box.innerHTML = `<p class="dim">${esc(e.message)}</p>`; }
}
function drawMoments(m, z) {
  const box = $("#moments-body"); if (!box) return;
  const pc = (x) => (x == null ? "—" : Math.round(100 * x) + "%");
  const pair = (x) => `<div class="mc-pair ${x.rank ? "hit" : "miss"}">
      <figure><img data-lsrc="${x.saved_thumb || ""}" alt="" onerror="this.style.visibility='hidden'" /><figcaption>you saved ${fmt(x.saved)}</figcaption></figure>
      <figure><img data-lsrc="${x.pick_thumb || ""}" alt="" onerror="this.style.visibility='hidden'" /><figcaption>${x.rank ? `Peaks' #${x.rank} pick` : "Peaks' nearest pick"}${x.pick != null ? " " + fmt(x.pick) : ""}</figcaption></figure></div>`;
  box.innerHTML = `
    <div class="hgrid">
      <div class="card pad hcard"><span class="tq-l">Found before you saved it</span><span class="tq-v">${pc(m.live.top3)}</span>
        <span class="faint small">top ${m.top_k} picks · ${m.live.n} saves since this started${m.live.top1 != null ? ` · first pick ${pc(m.live.top1)}` : ""}</span></div>
      <div class="card pad hcard"><span class="tq-l">Estimate from older saves</span><span class="tq-v">${pc(m.estimate.top3)}</span>
        <span class="faint small">${m.estimate.n} saves in ${m.estimate.scenes} scenes, each judged without its own saves</span></div>
      <div class="card pad hcard"><span class="tq-l">Your kind of moment</span><span class="tq-v">${pc(m.approval.rate)}</span>
        <span class="faint small">👍 on Peaks' picks while watching · ${m.approval.n} answers</span></div>
    </div>
    <div class="hgrid two">
      <div class="card pad"><h3>Found, by month</h3>${barChart(m.live.by_month, { label: (x) => `${x.month} (${x.n})`, value: (x) => x.rate, fmtV: pc })}</div>
      <div class="card pad"><h3>Your kind, by month</h3>${barChart(m.approval.by_month, { label: (x) => `${x.month} (${x.n})`, value: (x) => x.rate, fmtV: pc })}</div></div>
    ${zoomCard(z)}
    <div class="card pad"><h3>Misses <span class="faint small">— where Peaks looked elsewhere (${m.examples_from})</span></h3><div class="mc-grid">${m.misses.map(pair).join("") || '<p class="faint small">None yet.</p>'}</div></div>
    <div class="card pad"><h3>Hits</h3><div class="mc-grid">${m.hits.map(pair).join("") || '<p class="faint small">None yet.</p>'}</div></div>
    <p class="faint small">A save counts as found when it's within ${m.window} s of one of Peaks' top ${m.top_k} picks for that scene.</p>`;
}

// Moments tab: the moment zoom — frame picks vs shape picks, judged on scenes held out
const ZOOM_SET_NAMES = {
  shape: "Shape picks (how the moment unfolds)", "shape + sound": "Shape + sound (how it sounds too)",
  "shape + motion": "Shape + motion (how it moves)", all: "Shape + sound + motion",
};
function zoomCard(z) {
  if (!z) return "";
  const pc = (x) => (x == null ? "—" : Math.round(100 * x) + "%");
  const md = z.model || {}, run = z.running;
  const status = run ? `zooming… ${(run.progress || {}).done ?? 0} of ${(run.progress || {}).total ?? "?"}`
    : `${(z.zoomed || 0).toLocaleString()} of ${(z.embedded || 0).toLocaleString()} scenes zoomed`;
  const cmp = md.trained ? `<table class="htab cmp-t"><thead><tr><th></th><th>First pick</th><th>Top 3</th></tr></thead><tbody>
      <tr class="${md.use_shape ? "" : "on"}"><td>Frame picks <span class="faint small">(single frames)</span></td><td>${pc(md.frame.top1)}</td><td>${pc(md.frame.top3)}</td></tr>
      ${Object.entries(md.sets || { shape: md.shape }).map(([k, v]) => `<tr class="${md.use_shape && (md.uses || "shape") === k ? "on" : ""}">
        <td>${esc(ZOOM_SET_NAMES[k] || k)}</td><td>${pc(v.top1)}</td><td>${pc(v.top3)}</td></tr>`).join("")}</tbody></table>
      <p class="small">${esc(md.verdict || "")} <span class="faint">· compared on ${md.compared} scene(s) it didn't learn from</span></p>`
    : `<p class="faint small">${esc(md.reason || "Not trained yet — it trains after each zoom run.")}</p>`;
  const words = (md.weights || []).length ? `<p class="small">What your moments have: ${md.weights.map((w) =>
    `<span class="q ${w.weight > 0 ? "" : "neg"}" title="weight ${w.weight}">${w.weight > 0 ? "" : "not "}${esc(w.words)}</span>`).join(" ")}</p>` : "";
  return `<div class="card pad"><h3>Moment shape <span class="faint small">— ${esc(status)}</span></h3>
    <p class="faint small">Peaks takes a closer look (a frame every 2 s) around its candidate moments and learns which <i>shapes</i> you save —
      a build-up, a hold, movement, your concepts. It only switches to shape picks when they beat frame picks on scenes held out.</p>
    ${cmp}${words}
    <div class="row"><button class="btn sm" id="zoom-run" ${run ? "disabled" : ""}>Zoom more now</button>
      <button class="btn sm ghost" id="zoom-train">Retrain</button>
      <button class="btn sm ghost" id="zoom-onoff" data-on="${z.settings && z.settings.on === false ? 1 : 0}"
        title="Whether Peaks zooms on its own when nothing else runs">${z.settings && z.settings.on === false ? "Turn on" : "Turn off"}</button></div></div>`;
}
document.addEventListener("click", async (e) => {
  const oo = e.target.closest("#zoom-onoff");
  if (oo) {
    oo.disabled = true;
    try {
      const r = await api("/api/zoom/settings", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ on: oo.dataset.on === "1" }) });
      toast(r.on ? "Moment zoom on — it runs when nothing else does" : "Moment zoom off");
    } catch (err) { toast(err.message, true); }
    oo.disabled = false;
    openMoments();
    return;
  }
  if (e.target.closest("#zoom-run")) {
    try {
      const d = await api("/api/moments/zoom", { method: "POST" });
      toast(d && d.queued ? `Queued — zooms after ${d.after}` : "Zooming in the background — this page updates when you come back");
    }
    catch (err) { toast(err.message, true); }
    openMoments();
  } else if (e.target.closest("#zoom-train")) {
    e.target.closest("#zoom-train").disabled = true;
    try { const r = await api("/api/moments/train", { method: "POST" }); toast(r.verdict || r.reason || "Trained"); }
    catch (err) { toast(err.message, true); }
    openMoments();
  }
});

// --- the Lab page: everything experimental in one place ---------------------------------------
let labCur = "sound";
function openLabPage() { labShow(labCur); }
function labShow(t) {
  labCur = t;
  if (t === "sound" || t === "motion") sxOpen(t);
  else { sxStop(); }
  if (t === "moments") openMoments();
  if (t === "models") openLab();
  if (t === "settle") loadSettleCard();
}
wireTabs("#labx-tabs", labShow);
function labTab(t) {
  if (t === "concepts") return go("concepts");            // they have their own section now
  go("lab");
  document.querySelector(`#labx-tabs [data-tab="${t}"]`)?.click();
}
document.addEventListener("click", (e) => {
  const a = e.target.closest("[data-lab-tab]"); if (!a) return;
  e.preventDefault(); labTab(a.dataset.labTab);
});

// --- Lab → Sound / Motion: one clip at a time, "more of this" / "less of this" ------------------
const SX = {};
const SX_WORD = { sound: { start: "Start listening", verb: "heard", api: "/api/hear", run: "Hearing" },
                  motion: { start: "Start watching", verb: "seen", api: "/api/motion", run: "Motion" } };
function sxS(sense) {
  return SX[sense] ||= { mode: "discover", concept: null, deck: [], i: 0, more: 0, less: 0, started: false, hist: [], taste: null };
}
function sxStop() { for (const k of ["sound", "motion"]) { const v = $(`#sx-v-${k}`); if (v) v.pause(); } }
async function sxOpen(sense) {
  sxStop();
  const box = $(`#sx-${sense}`); if (!box) return;
  const st = sxS(sense);
  if (!box.dataset.built) {
    box.dataset.built = "1";
    box.innerHTML = `<div class="sx-grid">
      <div class="sx-main">
        <div class="seg sx-modes" data-sx-sense="${sense}"></div>
        <div class="sx-player"><video id="sx-v-${sense}" playsinline preload="auto"></video>
          <div class="sx-start"><button class="btn pri xl" data-sx-start="${sense}">▶ ${SX_WORD[sense].start}</button>
            <p class="faint small">${sense === "sound" ? "Sound on — each clip is about 10 seconds." : "Each clip is about 8 seconds."}</p></div></div>
        <div class="sx-meta"><b class="sx-title"></b><span class="sx-why faint small"></span><span class="grow"></span><span class="sx-count faint small"></span>
          <span class="sx-vol"><button class="btn sm ghost" data-sx-mute="${sense}" title="Mute / unmute (M)">🔊</button>
            <input type="range" min="0" max="1" step="0.05" data-sx-vol="${sense}" title="Volume (↑ / ↓)" aria-label="Volume" /></span></div>
        <div class="sx-ctl">
          <button class="btn sx-less" data-sx="less" data-sense="${sense}">◀ Less of this <kbd>H</kbd></button>
          <button class="btn ghost" data-sx="skip" data-sense="${sense}">Skip <kbd>S</kbd></button>
          <button class="btn pri sx-more" data-sx="more" data-sense="${sense}">More of this ▶ <kbd>L</kbd></button></div>
        <div class="sx-ctl2"><button class="btn ghost sm" data-sx="replay" data-sense="${sense}">↺ Again <kbd>R</kbd></button>
          <button class="btn ghost sm" data-sx="undo" data-sense="${sense}">Undo <kbd>Z</kbd></button>
          <button class="btn ghost sm" data-sx="open" data-sense="${sense}">Open the scene</button></div>
        <div class="sx-strip"></div>
      </div>
      <aside class="sx-side card pad"></aside></div>`;
  }
  sxVolApply(sense);
  await sxSide(sense);
  if (!st.deck.length) await sxLoad(sense, true);
  sxRender(sense);
}
// --- the Lab players' volume: one level for Sound and Motion, remembered on this device ---
const sxVol = (() => {
  let vol = 0.8, muted = false;
  try { const v = parseFloat(localStorage.getItem("peaks.lab.vol")); if (!isNaN(v)) vol = v; muted = localStorage.getItem("peaks.lab.muted") === "1"; } catch {}
  return { vol, muted };
})();
function sxVolApply(sense) {
  const v = $(`#sx-v-${sense}`); if (!v) return;
  v.volume = sxVol.vol; v.muted = sxVol.muted || sxVol.vol === 0;
  const r = document.querySelector(`[data-sx-vol="${sense}"]`), b = document.querySelector(`[data-sx-mute="${sense}"]`);
  if (r) r.value = v.muted ? 0 : sxVol.vol;
  if (b) b.textContent = v.muted ? "🔇" : sxVol.vol < 0.5 ? "🔉" : "🔊";
}
function sxVolSet(sense, vol, muted) {
  if (vol != null) sxVol.vol = Math.max(0, Math.min(1, Math.round(vol * 100) / 100));
  sxVol.muted = muted != null ? muted : sxVol.vol === 0;
  try { localStorage.setItem("peaks.lab.vol", sxVol.vol); localStorage.setItem("peaks.lab.muted", sxVol.muted ? "1" : "0"); } catch {}
  ["sound", "motion"].forEach(sxVolApply);
}
document.addEventListener("input", (e) => {
  const r = e.target.closest?.("[data-sx-vol]"); if (!r) return;
  const v = parseFloat(r.value); sxVolSet(r.dataset.sxVol, v, v === 0);
});
document.addEventListener("click", (e) => {
  const b = e.target.closest?.("[data-sx-mute]"); if (!b) return;
  if (sxVol.vol === 0) sxVolSet(b.dataset.sxMute, 0.8, false); else sxVolSet(b.dataset.sxMute, null, !sxVol.muted);
});
async function sxLoad(sense, reset) {
  const st = sxS(sense);
  const qs = new URLSearchParams({ mode: st.mode, n: 12 });
  if (st.mode === "teach" && st.concept) qs.set("concept", st.concept);
  let d; try { d = await api(`/api/lab/${sense}/deck?` + qs); } catch (e) { toast(e.message, true); return; }
  st.note = d.note || d.reason || "";
  if (d.taste) st.taste = d.taste;
  const have = new Set(st.deck.map((x) => x.scene_id + "@" + x.t));
  const fresh = d.items.filter((x) => !have.has(x.scene_id + "@" + x.t));
  if (reset) { st.deck = fresh; st.i = 0; } else st.deck.push(...fresh);
}
function sxModes(sense) {
  const st = sxS(sense), el = document.querySelector(`.sx-modes[data-sx-sense="${sense}"]`); if (!el) return;
  const cs = (st.concepts || []);
  el.innerHTML = `<span data-sx-mode="discover" class="${st.mode === "discover" ? "on" : ""}">Discover</span>
    <span data-sx-mode="more" class="${st.mode === "more" ? "on" : ""}">More like my picks</span>
    ${st.mode === "teach" && st.concept ? `<span class="on">Teach “${esc((cs.find((c) => c.slug === st.concept) || {}).name || st.concept)}”</span>` : ""}`;
}
function sxRender(sense) {
  const st = sxS(sense), box = $(`#sx-${sense}`); if (!box) return;
  sxModes(sense);
  const it = st.deck[st.i], v = $(`#sx-v-${sense}`);
  box.querySelector(".sx-start").hidden = st.started;
  box.querySelector(".sx-title").textContent = it ? it.title : (st.note || "Nothing to play yet");
  box.querySelector(".sx-why").textContent = it ? ` · ${fmt(it.start)}–${fmt(it.end)} · ${it.why}` : "";
  box.querySelector(".sx-count").textContent = `${st.more} more · ${st.less} less this session`;
  box.querySelectorAll("[data-sx]").forEach((b) => { b.disabled = !it && b.dataset.sx !== "undo"; });
  box.querySelector(".sx-strip").innerHTML = st.deck.slice(st.i + 1, st.i + 9).map((x, k) =>
    `<button class="sx-thumb" data-sx-jump="${st.i + 1 + k}" data-sense="${sense}" title="${esc(x.title)} · ${fmt(x.start)}">
      ${x.thumb ? `<img data-lsrc="${x.thumb}" alt="" onerror="this.style.visibility='hidden'" />` : ""}<span>${fmt(x.start)}</span></button>`).join("");
  if (st.note && it) box.querySelector(".sx-why").textContent += ` · ${st.note}`;
  if (it && st.started) sxPlay(sense, it, v);
}
function sxPlay(sense, it, v) {
  if (v.dataset.src !== it.stream) { v.dataset.src = it.stream; v.src = it.stream; }
  const go2 = () => { try { v.currentTime = it.start; } catch {} v.play().catch(() => {}); };
  if (v.readyState >= 1) go2(); else v.addEventListener("loadedmetadata", go2, { once: true });
  v.ontimeupdate = () => {
    if (v.currentTime >= it.end) { v.pause(); v.closest(".sx-player").classList.add("asks"); }
    else v.closest(".sx-player").classList.remove("asks");
  };
}
async function sxSide(sense) {
  const st = sxS(sense);
  let t = null, cov = null;
  try { t = await api(`/api/lab/${sense}/taste`); } catch {}
  try { cov = await api(SX_WORD[sense].api); } catch {}
  st.taste = t; st.concepts = (t && t.concepts) || [];
  const side = document.querySelector(`#sx-${sense} .sx-side`); if (!side) return;
  const c = cov ? (cov.heard ?? cov.seen) : null;
  side.innerHTML = `<h3>Your ${sense} taste</h3>
    <p class="small">${t ? (t.trained ? `Learned from <b>${t.likes}</b> more · ${t.dislikes} less.` : `Not yet — mark <b>${t.needs}</b> more “more of this”.`) : "—"}</p>
    <p class="faint small">It steers “More like my picks”, and Peaks' picks use it where it helps on your library.</p>
    <div class="row"><input id="sx-name-${sense}" placeholder="Save my likes as… (e.g. ${sense === "sound" ? "breathless" : "slow grind"})" maxlength="60" />
      <button class="btn sm" data-sx-save="${sense}">Save</button></div>
    <h3>Named ${sense} concepts</h3>
    ${st.concepts.length ? st.concepts.map((x) => `<div class="sx-cx"><b>${esc(x.name)}</b><span class="faint small">${x.yes} more · ${x.no} less</span>
      <span class="grow"></span><button class="btn sm ghost" data-sx-teach="${esc(x.slug)}" data-sense="${sense}">Teach</button>
      <button class="btn sm ghost" data-sx-cat="${esc(x.slug)}">In Catalogue</button>
      ${x.trained ? `<a class="btn sm ghost" href="/megaboard/?src=concept&key=${encodeURIComponent(x.slug)}" target="_blank" title="A megaboard of its best moments">▶ Board</a>` : ""}
      <button class="btn sm ghost" data-sx-del="${esc(x.slug)}" data-sense="${sense}" title="Forget it">✕</button></div>`).join("")
      : `<p class="faint small">None yet. Save your likes under a word and search it as <code>${sense}: word</code>.</p>`}
    <h3>Coverage</h3>
    ${senseCoverage(sense, cov)}
    <button class="btn sm ghost" data-sense-run="${sense}">Run ${SX_WORD[sense].run} now</button>`;
}
async function sxAnswer(sense, label) {
  const st = sxS(sense), it = st.deck[st.i]; if (!it) return;
  if (label) {
    st.hist.push({ it, i: st.i, label });
    if (label > 0) st.more++; else st.less++;
    api(`/api/lab/${sense}/mark`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scene_id: it.scene_id, t: it.t, label, concept: st.mode === "teach" ? st.concept : null }) })
      .then((t) => { st.taste = t; if (label > 0 && t.trained && st.mode === "discover" && t.likes === 3) toast("Peaks has a first idea of your taste — try “More like my picks”"); })
      .catch((e) => toast(e.message, true));
  }
  st.i++;
  if (st.deck.length - st.i < 4) await sxLoad(sense, false);
  sxRender(sense);
}
async function sxUndo(sense) {
  const st = sxS(sense), h = st.hist.pop(); if (!h) return;
  if (h.label > 0) st.more--; else st.less--;
  try { await api(`/api/lab/${sense}/mark`, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scene_id: h.it.scene_id, t: h.it.t, label: 0, concept: st.mode === "teach" ? st.concept : null }) }); } catch {}
  st.deck.splice(st.i, 0, h.it); sxRender(sense);
}
document.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-sx],[data-sx-start],[data-sx-mode],[data-sx-jump],[data-sx-save],[data-sx-teach],[data-sx-cat],[data-sx-del]");
  if (!b) return;
  const sense = b.dataset.sense || b.dataset.sxStart || b.dataset.sxSave || b.closest("[data-sx-sense]")?.dataset.sxSense
    || (b.closest(".sx") || {}).id?.replace("sx-", "");
  const st = sxS(sense);
  if (b.dataset.sxStart) { st.started = true; sxRender(sense); }
  else if (b.dataset.sxMode) { st.mode = b.dataset.sxMode; st.concept = null; await sxLoad(sense, true); sxRender(sense); }
  else if (b.dataset.sxJump) { st.i = +b.dataset.sxJump; st.started = true; sxRender(sense); }
  else if (b.dataset.sxTeach) { st.mode = "teach"; st.concept = b.dataset.sxTeach; st.started = true; await sxLoad(sense, true); sxRender(sense); }
  else if (b.dataset.sxCat) { await loadConcepts(); cat.view = ""; cat.tier = ""; go("catalogue"); $("#cat-sort").value = "concept:" + b.dataset.sxCat; openCatalogue(); }
  else if (b.dataset.sxDel) {
    if (!confirm(`Forget the concept “${b.dataset.sxDel.split(":").pop()}” and its marks?`)) return;
    try { await api(`/api/concepts/${encodeURIComponent(b.dataset.sxDel)}`, { method: "DELETE" }); } catch (err) { toast(err.message, true); }
    sxSide(sense); loadConcepts();
  } else if (b.dataset.sxSave) {
    const inp = $(`#sx-name-${sense}`), v = inp.value.trim(); if (!v) return inp.focus();
    try { const c = await api(`/api/lab/${sense}/concepts`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: v }) });
      toast(`Saved “${c.name}” — search it as ${sense}: ${c.name}`); inp.value = ""; sxSide(sense); loadConcepts();
    } catch (err) { toast(err.message, true); }
  } else {
    const a = b.dataset.sx, it = st.deck[st.i];
    if (a === "more") sxAnswer(sense, 1);
    else if (a === "less") sxAnswer(sense, -1);
    else if (a === "skip") sxAnswer(sense, 0);
    else if (a === "undo") sxUndo(sense);
    else if (a === "replay" && it) { st.started = true; sxRender(sense); }
    else if (a === "open" && it) { sxStop(); openViewer({ scene_id: it.scene_id, stream: it.stream, key: (it.thumb || "").split("key=")[1]?.split("&")[0], time: it.start }); }
  }
});
document.addEventListener("keydown", (e) => {
  if (!$("#lab")?.classList.contains("active") || !["sound", "motion"].includes(labCur)) return;
  if (e.target.closest("input,textarea,select") || e.metaKey || e.ctrlKey || e.altKey) return;
  const st = sxS(labCur); if (!st.started) return;
  const k = e.key.toLowerCase();
  if (k === "l" || k === "arrowright") { e.preventDefault(); sxAnswer(labCur, 1); }
  else if (k === "h" || k === "arrowleft") { e.preventDefault(); sxAnswer(labCur, -1); }
  else if (k === "s") { e.preventDefault(); sxAnswer(labCur, 0); }
  else if (k === "z") { e.preventDefault(); sxUndo(labCur); }
  else if (k === "r") { e.preventDefault(); sxRender(labCur); }
  else if (k === " ") { e.preventDefault(); const v = $(`#sx-v-${labCur}`); if (v.paused) v.play().catch(() => {}); else v.pause(); }
  else if (k === "m") { e.preventDefault(); sxVolSet(labCur, sxVol.vol || 0.8, !sxVol.muted && sxVol.vol > 0 ? true : false); }
  else if (k === "arrowup") { e.preventDefault(); sxVolSet(labCur, sxVol.vol + 0.1, false); }
  else if (k === "arrowdown") { e.preventDefault(); sxVolSet(labCur, sxVol.vol - 0.1); }
});

// --- the Lab: a new model has to beat the current one on your library first ---------------------
let labPoll = null;
async function openLab(poll) {
  const box = $("#lab-body"); if (!box) return;
  clearTimeout(labPoll);
  try {
    if (poll) drawLab(await api("/api/lab"));       // a running trial: just the fresh answer
    else await swr("/api/lab", drawLab);
  } catch (e) { box.innerHTML = `<p class="dim">${esc(e.message)}</p>`; }
}
// trial embeddings on disk: what each candidate takes, deletable once its trial is over
async function loadLabData() {
  const box = $("#lab-data"); if (!box) return;
  let d; try { d = await api("/api/lab/data"); } catch { return; }
  if (!d.items.length) { box.innerHTML = ""; return; }
  box.innerHTML = `<h3 class="lab-h">Trial data on disk <span class="faint small">${fmtBytes(d.bytes)} in all</span></h3>
    <table class="htab"><tbody>${d.items.map((x) => `<tr><td>${esc(x.label)}${x.active ? ' <span class="q">active</span>' : ""}</td>
      <td>${x.scenes.toLocaleString()} scenes</td><td>${fmtBytes(x.bytes)}</td>
      <td>${x.deletable ? `<button class="btn sm ghost" data-lab-del="${x.id}" data-label="${esc(x.label)}" data-size="${x.bytes}">🗑 Delete</button>`
        : `<span class="faint small">${x.active ? "in use" : "trial running"}</span>`}</td></tr>`).join("")}</tbody></table>`;
}
function drawLab(d) {
  setTimeout(loadLabData, 0);
  const box = $("#lab-body"); if (!box) return;
  clearTimeout(labPoll);
  const run = d.running;
  box.innerHTML = `<div id="sl-card"></div><div id="ey-card"></div><div id="pt-card"></div><p class="faint small">Before Peaks swaps its eyes, the new model is tried on a sample of <b>your</b> library — up to
      ${d.sample_cap} graded scenes plus every scene with saved moments, at your sampling. Both models are judged on exactly the same
      scenes: grading (each scene graded by a model that never saw it) and finding your saved moments. A switch is only offered on a
      clear win. Now using <b>${esc(d.active_label)}</b>.</p>
    <div class="lab-grid">${d.candidates.map((c) => labCard(c, run)).join("")}</div>
    <div id="lab-data" class="lab-data"></div>
    <h3 class="lab-h">Senses</h3>
    <p class="faint small">Extra senses Peaks can learn from. Each runs in the background when nothing else does, and is used only where
      it makes Peaks better on your library — finding your moments, or grading — tested on scenes it didn't learn from.</p>
    <div class="lab-grid">${(d.senses || []).map(senseCard).join("")}<div id="lab-faces"></div></div>`;
  loadFacesCard(); slLoad(); eyLoad(); ptLoad();
  if (run && run.status === "running") labPoll = setTimeout(() => { if (!$("#lab-body").hidden && $("#lab")?.classList.contains("active") && !document.hidden) openLab(true); else openLab.resume = labPoll = setTimeout(() => openLab(true), 15000); }, 4000);
}
// --- the eye test: which picture model learns your concepts best (nothing to judge) ----
const ey = { d: null, timer: null, busy: false };
const EY = { today: ["Today", "the middle square of each frame"], whole: ["Today's models, whole frame", "same sharpness"],
  sharp: ["Main model, whole frame, sharper", "on its own"], "sharp+": ["Main model, whole frame, sharper", "with the colour model"],
  v3: ["DINOv3", "whole frame, on its own"], "v3+": ["DINOv3", "whole frame, with the colour model"],
  radio: ["C-RADIOv4", "whole frame, on its own"], "radio+": ["C-RADIOv4", "whole frame, with the colour model"] };
const EY_MODEL = { dino: "today's main model", clip: "the colour model", v3: "DINOv3", radio: "C-RADIOv4" };
const eyName = (o) => `${EY[o][0]} (${EY[o][1]})`;
async function eyLoad() {
  clearTimeout(ey.timer);
  try { ey.d = await api("/api/eye-test"); } catch { return; }
  eyDraw();
  if (ey.d.running || ey.d.waiting) ey.timer = setTimeout(function again() {
    if (document.hidden || !$("#lab")?.classList.contains("active") || $("#lab-body")?.hidden) ey.timer = setTimeout(again, 5000); else eyLoad();
  }, 3000);
}
function eyDraw() {
  const box = $("#ey-card"), d = ey.d; if (!box || !d) return;
  const j = d.running, p = (j && j.progress) || {}, b = (act, text, cls = "") => `<button class="btn sm ${cls}" data-ey="${act}">${text}</button>`;
  const del = b("delete", "🗑 Delete the test's data", "ghost pt-del");
  let body;
  if (j) {
    const who = EY_MODEL[p.model] || "", pc = p.total ? Math.round(100 * p.done / p.total) : 0;
    const what = { "paused while you watch": "Paused while you watch", "reading the frames": `Reading the frames: ${(p.done || 0).toLocaleString()} of ${(p.total || 0).toLocaleString()}`,
      "getting a model ready": `Getting ${who} ready (the first time, it downloads)…`, looking: `Looking at them with ${who}`, comparing: "Your concepts are relearning with each option…" }[p.stage] || "Getting ready…";
    body = `<p>${what}${p.eta_s ? ` <span class="faint">· about ${ptTime(p.eta_s)} left for this step</span>` : ""}</p>
      <div class="lab-prog"><i style="width:${pc}%"></i></div><div class="row"><button class="btn sm" data-ey="stop" data-job="${esc(j.id)}">Stop</button></div>`;
  } else if (d.waiting) body = `<p>Waiting for ${esc(d.waiting.after || "other work")} to finish. It starts by itself.</p><div class="row">${b("unwait", "Cancel")}</div>`;
  else if (d.result) body = eyResult(d.result) + `<div class="row">${del}</div>`;
  else {
    const all = d.concepts + d.vr;
    body = `<p>Peaks' picture model sees only the middle of a widescreen frame. This finds out whether seeing the <b>whole frame</b>, or using a newer model, would learn <b>your concepts</b> better.</p>
      <p>${all ? `It replays ${plural(d.marks, "frame")} you already marked, from ${plural(d.concepts, "flat concept")}${d.vr ? ` and ${plural(d.vr, "VR concept")}` : ""}. Nothing for you to grade.` : `None of your ${plural(d.taught, "concept")} can take part yet.`}
        ${d.concepts < d.fewest ? `It needs ${d.fewest} flat concepts with at least ${d.least} Yes and ${d.least} No each, from different scenes, to name a winner.` : ""}</p>
      <p class="faint small">Runs once, only when you start it, and pauses while you watch. Your concepts, marks and library don't change. C-RADIOv4 downloads once (1.7 GB), and so does DINOv3 (1.2 GB) if you've accepted Meta's licence on Hugging Face and set your token; without them it's left out.</p>
      ${d.error ? `<p class="small lab-err">${esc(d.error)}</p>` : ""}
      <div class="row">${all || d.started ? b("run", d.started ? "Carry on" : "Start eye test", "pri") : ""}${d.started ? del : ""}</div>`;
  }
  box.innerHTML = `<div class="card pad lab-card pt-card ey"><h3>Eye test</h3>${body}</div>`;
}
function eyResult(r) {
  const T = r.options, pct = (x) => `${(100 * x).toFixed(1)}%`, pts = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(100 * x).toFixed(1)}`, os = Object.keys(EY).filter((o) => (T.today ? T : r.vr)[o]);
  const flat = r.concepts.filter((c) => !c.vr), w = r.best && T[r.best];
  const say = w ? `Clear win: ${EY[r.best][0]}, ${EY[r.best][1]}` : r.few ? "Too few flat concepts to name a winner" : "No clear winner: stay with today's models";
  const about = w ? `Right on ${pct(w.right)} of your marks, against ${pct(T.today.right)} today. Better on ${w.better} of ${plural(flat.length, "concept")}, worse on ${w.worse}. Redoing your whole library with it would take the graphics card about ${ptTime(w.hours * 3600)}, plus reading the videos again.`
    : r.few ? `Only ${plural(flat.length, "flat concept")} had enough marks from enough scenes. Teach a few more, delete this data and run it again.` : `Nothing was better by enough, on enough concepts, to be sure it isn't luck.${flat.length < 15 ? ` With ${plural(flat.length, "flat concept")}, only a big difference can show.` : ""}`;
  const row = (t, o) => `<tr class="${o === r.best && t.hours != null ? "ey-win" : ""}"><td>${esc(EY[o][0])}<br><span class="faint small">${esc(EY[o][1])}</span></td><td>${pct(t.right)}${o === "today" ? "" : ` <span class="faint">${pts(t.gain)}</span>`}</td>
    <td class="ey-n">${o === "today" ? "" : `${t.better} / ${t.worse}`}</td><td class="ey-r">${pct(t.above)}</td>${t.hours == null ? "" : `<td class="ey-n">${t.hours ? (t.hours < 1 ? "under 1 h" : `${Math.round(t.hours)} h`) : ""}</td>`}</tr>`;
  const table = (by, lib) => `<div class="ey-scroll"><table class="htab ey-t"><thead><tr><th>Option</th><th title="On scenes it didn't learn from">Right on your marks</th><th>Concepts better / worse</th><th class="ey-r" title="How many random moments your held-back Yes frames come above">Your Yes above random</th>${lib ? "<th>Whole library</th>" : ""}</tr></thead><tbody>${os.filter((o) => by[o]).map((o) => row(by[o], o)).join("")}</tbody></table></div>`;
  const each = r.concepts.map((c) => { const best = Object.keys(c.right).reduce((a, o) => (c.right[o] > c.right[a] ? o : a), "today"), o = r.best || best;
    return `<tr><td>${esc(c.name)}${c.vr ? ' <span class="q">VR</span>' : ""}<br><span class="faint small">${c.yes} Yes, ${c.no} No</span></td><td>${pct(c.right.today)}</td><td>${pct(c.right[o])}${r.best || o === "today" ? "" : `<br><span class="faint small">${esc(eyName(o))}</span>`}</td></tr>`; }).join("");
  const left = Object.entries(r.skipped || {}).map(([k, why]) => `<p class="small">${esc(EY_MODEL[k])} was left out. ${k === "v3" ? "It needs Meta's licence accepted on Hugging Face and your token on the server." : "It couldn't be loaded."}<br><span class="faint">${esc(why)}</span></p>`).join("");
  return `<p class="pt-say">${esc(say)}</p><p>${esc(about)}</p>${T.today ? table(T, true) : ""}${left}
    <details><summary>Each concept</summary><div class="ey-scroll"><table class="htab ey-t"><thead><tr><th>Concept</th><th>Today</th><th>${r.best ? "The winner" : "Its best option"}</th></tr></thead><tbody>${each}</tbody></table></div></details>
    ${r.vr.today ? `<details><summary>VR concepts</summary>${table(r.vr, false)}</details>` : ""}
    <p class="faint small">Most of the frames you marked were found by today's model, so the marks lean its way: a win is believable, but no win doesn't prove the others are no better.${r.bad ? ` ${plural(r.bad, "frame")} couldn't be read.` : ""}</p>`;
}
async function eyDo(act, el) {
  if (ey.busy || (act === "delete" && !confirm("Delete everything the eye test saved, its answer included?"))) return;
  ey.busy = true;
  try {
    if (act === "run") { const r = await api("/api/eye-test/run", { method: "POST" }); if (r.queued) toast(`Queued: it starts after ${r.after}`); }
    else if (act === "stop") { await api(`/api/jobs/${el.dataset.job}/cancel`, { method: "POST" }); toast("Stopping. What's done is kept"); }
    else if (act === "unwait") await api("/api/jobs/waiting/eyetest", { method: "DELETE" });
    else if (act === "delete") { await api("/api/eye-test", { method: "DELETE" }); toast("Eye test data deleted"); }
    await eyLoad();
  } catch (e) { toast(e.message, true); } finally { ey.busy = false; }
}
document.addEventListener("click", (e) => { const b = e.target.closest("[data-ey]"); if (b) eyDo(b.dataset.ey, b); });
// --- the second look: does looking closely at a find sort the wrong ones out? (nothing to judge) ----
const sl = { d: null, timer: null, busy: false };
const SL = { dino: "today's main model", v3: "DINOv3" };
async function slLoad() {
  clearTimeout(sl.timer);
  try { sl.d = await api("/api/second-look"); } catch { return; }
  slDraw();
  if (sl.d.running || sl.d.waiting) sl.timer = setTimeout(function again() {
    if (document.hidden || !$("#lab")?.classList.contains("active") || $("#lab-body")?.hidden) sl.timer = setTimeout(again, 5000); else slLoad();
  }, 3000);
}
function slDraw() {
  const box = $("#sl-card"), d = sl.d; if (!box || !d) return;
  const j = d.running, p = (j && j.progress) || {}, b = (act, text, cls = "") => `<button class="btn sm ${cls}" data-sl="${act}">${text}</button>`;
  const del = b("delete", "🗑 Delete the test's data", "ghost pt-del");
  let body;
  if (j) {
    const who = SL[p.model] || "", pc = p.total ? Math.round(100 * p.done / p.total) : 0;
    const what = { "paused while you watch": "Paused while you watch", "reading the frames": `Reading the frames: ${(p.done || 0).toLocaleString()} of ${(p.total || 0).toLocaleString()}`,
      "getting a model ready": `Getting ${who} ready…`, looking: `Looking closely with ${who}`, comparing: "Your concepts are learning where to look…" }[p.stage] || "Getting ready…";
    body = `<p>${what}${p.eta_s ? ` <span class="faint">· about ${ptTime(p.eta_s)} left for this step</span>` : ""}</p>
      <div class="lab-prog"><i style="width:${pc}%"></i></div><div class="row"><button class="btn sm" data-sl="stop" data-job="${esc(j.id)}">Stop</button></div>`;
  } else if (d.waiting) body = `<p>Waiting for ${esc(d.waiting.after || "other work")} to finish. It starts by itself.</p><div class="row">${b("unwait", "Cancel")}</div>`;
  else if (d.result) body = slResult(d.result) + `<div class="row">${del}</div>`;
  else body = `<p>Small details get lost when Peaks sums a whole frame up. This finds out whether <b>looking closely</b> at what a concept finds would sort out the wrong ones.</p>
      <p>${d.concepts ? `It replays ${plural(d.marks, "frame")} you already marked, from ${plural(d.concepts, "concept")}. Nothing for you to grade.` : ""}
        ${d.concepts < d.fewest ? `It needs ${d.fewest} flat concepts with at least ${d.least} Yes and ${d.least} No each.` : ""}</p>
      <p class="faint small">Runs once, only when you start it, and pauses while you watch. Your concepts, marks and library don't change. It needs about ${Math.max(1, Math.ceil(d.gb || 0))} GB of disk while it runs. DINOv3 takes part if it's set up; without it, it's left out.</p>
      ${d.error ? `<p class="small lab-err">${esc(d.error)}</p>` : ""}
      <div class="row">${d.concepts || d.started ? b("run", d.started ? "Carry on" : "Start second look test", "pri") : ""}${d.started ? del : ""}</div>`;
  box.innerHTML = `<div class="card pad lab-card pt-card ey"><h3>Second look test</h3>${body}</div>`;
}
function slResult(r) {
  const T = r.options, pct = (x) => (x == null ? "–" : `${(100 * x).toFixed(1)}%`), pts = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(100 * x).toFixed(1)}`, os = Object.keys(T), w = r.best && T[r.best];
  const top = os.reduce((a, o) => (!a || T[o].gain > T[a].gain ? o : a), ""), show = r.best || top, t = T[show];
  const say = w ? `It works, with ${SL[r.best]}` : r.few ? "Too few concepts to tell" : "Not proven: leave things as they are";
  const why = r.few ? `Only ${plural(r.concepts.length, "concept")} had enough marks.` : t.why.length ? `It fell short: ${esc(t.why.join("; "))}.` : "";
  const about = w ? `Right on ${pct(w.right)} of your marks, against ${pct(r.today)} today. It would take out ${pct(w.removed)} of the wrong finds and keep ${pct(w.kept)} of the right ones. ${plural(w.used, "concept")} of ${r.concepts.length} would use it; looking at their best 500 finds each would take about ${ptTime(w.seconds)}.` : why;
  const table = `<div class="ey-scroll"><table class="htab ey-t"><thead><tr><th>Second look with</th><th title="On scenes it didn't learn from">Right on your marks</th><th>Concepts better / worse</th><th>Wrong finds removed</th><th>Right finds kept</th></tr></thead><tbody>
    <tr><td>None (today)</td><td>${pct(r.today)}</td><td></td><td></td><td></td></tr>${os.map((o) => `<tr class="${o === r.best ? "ey-win" : ""}"><td>${esc(SL[o][0].toUpperCase() + SL[o].slice(1))}</td><td>${pct(T[o].right)} <span class="faint">${pts(T[o].gain)}</span></td><td class="ey-n">${T[o].better} / ${T[o].worse}</td><td>${pct(T[o].removed)}</td><td>${pct(T[o].kept)}</td></tr>`).join("")}</tbody></table></div>`;
  const each = r.concepts.slice().sort((a, b) => (b.right[show] - b.today) - (a.right[show] - a.today)).map((c) => `<tr><td>${esc(c.name)}<br><span class="faint small">${c.yes} Yes, ${c.no} No</span></td><td>${pct(c.today)}</td><td>${pct(c.right[show])}${c.used[show] ? "" : '<br><span class="faint small">keeps to today\'s</span>'}</td></tr>`).join("");
  const left = Object.entries(r.skipped || {}).map(([k, e]) => `<p class="small">${esc(SL[k])} was left out.<br><span class="faint">${esc(e)}</span></p>`).join("");
  return `<p class="pt-say">${esc(say)}</p><p>${about}</p>${os.length ? table : ""}${left}
    ${os.length ? `<details><summary>Each concept, with ${esc(SL[show])}</summary><div class="ey-scroll"><table class="htab ey-t"><thead><tr><th>Concept</th><th>Today</th><th>With a second look</th></tr></thead><tbody>${each}</tbody></table></div></details>` : ""}
    ${r.bad ? `<p class="faint small">${plural(r.bad, "frame")} couldn't be read.</p>` : ""}`;
}
async function slDo(act, el) {
  if (sl.busy || (act === "delete" && !confirm("Delete everything the second look test saved, its answer included?"))) return;
  sl.busy = true;
  try {
    if (act === "run") { const r = await api("/api/second-look/run", { method: "POST" }); if (r.queued) toast(`Queued: it starts after ${r.after}`); }
    else if (act === "stop") { await api(`/api/jobs/${el.dataset.job}/cancel`, { method: "POST" }); toast("Stopping. What's done is kept"); }
    else if (act === "unwait") await api("/api/jobs/waiting/secondlook", { method: "DELETE" });
    else if (act === "delete") { await api("/api/second-look", { method: "DELETE" }); toast("Second look test data deleted"); }
    await slLoad();
  } catch (e) { toast(e.message, true); } finally { sl.busy = false; }
}
document.addEventListener("click", (e) => { const b = e.target.closest("[data-sl]"); if (b) slDo(b.dataset.sl, b); });
// --- the pose test: batches made from how people are placed, against today's Positions — judged blind ----
const pt = { d: null, i: null, timer: null, busy: false };
const ptTime = (s) => { const m = Math.max(1, Math.round((s || 0) / 60)), h = Math.floor(m / 60); return m < 60 ? plural(m, "minute") : h < 10 && m % 60 ? `${plural(h, "hour")} ${m % 60} min` : plural(Math.round(m / 60), "hour"); };
const PT_WAY = { today: "Today's matching", pose: "Pose" };
async function ptLoad() {
  clearTimeout(pt.timer);
  try { pt.d = await api("/api/pose-test"); } catch { return; }
  ptDraw();
  if (pt.d.running || pt.d.waiting) pt.timer = setTimeout(function again() {
    if (document.hidden || !$("#lab")?.classList.contains("active") || $("#lab-body")?.hidden) pt.timer = setTimeout(again, 5000); else ptLoad();
  }, 3000);
}
function ptDraw() {
  const box = $("#pt-card"), d = pt.d; if (!box || !d) return;
  const j = d.running, p = (j && j.progress) || {}, n = (d.batches || []).length, judged = (d.batches || []).filter((b) => b.mark != null).length;
  const b = (act, text, cls = "") => `<button class="btn sm ${cls}" data-pt="${act}">${text}</button>`;
  let body;
  if (j) {
    const pc = p.total ? Math.round(100 * p.done / p.total) : 0;
    const what = p.stage === "paused while you watch" ? "Paused while you watch" : p.stage === "making the batches" ? "Making the batches…" : p.total ? `Looking at your scenes: ${p.done} of ${p.total}` : "Getting ready…";
    body = `<p>${what}${p.eta_s && p.stage === "looking at your scenes" ? ` <span class="faint">· about ${ptTime(p.eta_s)} left</span>` : ""}</p>
      <div class="lab-prog"><i style="width:${pc}%"></i></div><div class="row"><button class="btn sm" data-pt="stop" data-job="${esc(j.id)}">Stop</button></div>`;
  } else if (d.waiting) body = `<p>Waiting for ${esc(d.waiting.after || "other work")} to finish. It starts by itself.</p><div class="row">${b("unwait", "Cancel")}</div>`;
  else if (!d.batches) body = `<p>Matches ${d.scenes} of your scenes by <b>how the people are placed</b> instead of by the whole picture. Then you judge up to 20 batches of six, without being told which way made them.</p>
      <p class="faint small">Runs once, only when you start it, and pauses while you watch. Discover, your concepts and your grades don't change. The pose model downloads once (170 MB).</p>
      ${d.error ? `<p class="small lab-err">${esc(d.error)}</p>` : ""}
      <div class="row">${b("run", d.started ? "Carry on" : "Start pose test", "pri")}${d.started ? b("delete", "🗑 Delete test data", "ghost pt-del") : ""}</div>`;
  else if (!d.told) body = `<p>Ready: ${n} batches to look at${judged ? `, ${judged} done` : ""}.</p><div class="row">${b("open", judged ? "Carry on" : "Judge the batches", "pri")}${b("show", "Just show me", "ghost")}</div>`;
  else body = ptResult(d) + `<div class="row">${b("open", "See all batches", "pri")}${b("delete", "🗑 Delete test data", "ghost pt-del")}</div>`;
  box.innerHTML = `<div class="card pad lab-card pt-card"><h3>Pose test</h3>${body}</div>`;
}
function ptResult(d) {
  const s = d.score, f = d.facts, line = (w) => `<b>${PT_WAY[w]}</b> ${s[w].judged ? `${s[w].good} of ${s[w].judged} show the same position` : `${plural(s[w].batches, "batch", "batches")}, not judged`}`;
  const say = d.verdict === "better" ? "Pose is clearly better on your library." : d.verdict ? "Not proven: pose isn't clearly better on your library." : "You haven't judged them all, so there's no verdict.";
  return `<p class="pt-say">${say}</p><p>${line("pose")}<br>${line("today")}</p>
    <p class="faint small">${f.scenes} scenes took ${ptTime(f.spent)} on the ${f.device === "cuda" ? "graphics card" : "processor"}. All ${f.library.toLocaleString()} of your flat scenes would take about ${ptTime(f.library_s)}.
      ${(f.unclear || 0).toLocaleString()} of ${(f.tried || 0).toLocaleString()} frames didn't show anyone clearly enough and were left out; ${(f.two || 0).toLocaleString()} of those used show two people together.${f.bad ? ` ${plural(f.bad, "video")} couldn't be read.` : ""}</p>`;
}
const ptCells = (b) => b.items.map((x) => `<div class="pt-pic"><img src="${esc(x.thumb)}&size=960" alt="" loading="lazy" onerror="this.style.visibility='hidden'" /></div>`).join("");
function ptOpen(i) {
  const d = pt.d; if (!d?.batches) return;
  let el = $("#pt-view");
  if (!el) { el = document.createElement("div"); el.id = "pt-view"; el.setAttribute("role", "dialog"); el.setAttribute("aria-modal", "true"); el.setAttribute("aria-label", "Pose test"); el.tabIndex = -1; document.body.append(el); document.body.classList.add("pt-on"); }
  const close = '<button class="btn sm ghost" data-pt="close" title="Close (Esc)">✕ Close</button>';
  if (d.told) {
    pt.i = null;
    const col = (w) => { const its = d.batches.filter((b) => b.way === w), s = d.score[w]; return `<section><h3>${PT_WAY[w]} <span class="faint small">${s.judged ? `${s.good} of ${s.judged} show the same position` : ""}</span></h3>${its.map((b) => `<div class="pt-row">
      <div class="pt-six">${ptCells(b)}</div><span class="pt-m ${b.mark === true ? "y" : b.mark === false ? "n" : ""}">${b.mark === true ? "✓ Same position" : b.mark === false ? "✕ Not the same" : ""}</span></div>`).join("")}</section>`; };
    el.className = "told"; el.innerHTML = `<header><h2>${d.verdict === "better" ? "Pose is clearly better" : d.verdict ? "Not proven" : "Side by side"}</h2><span class="grow"></span>${close}</header><div class="pt-both">${col("pose")}${col("today")}</div>`;
  } else {
    const n = d.batches.length, next = d.batches.findIndex((b) => b.mark == null);
    pt.i = Math.max(0, Math.min(n - 1, i ?? next)); const b = d.batches[pt.i];
    el.className = ""; el.innerHTML = `<header><h2>Do these show the same position?</h2><span class="faint">${pt.i + 1} of ${n}</span><span class="grow"></span>${close}</header>
      <div class="pt-six big">${ptCells(b)}</div>
      <footer><button class="btn" data-pt="back" ${pt.i ? "" : "disabled"} title="←">← Back</button>
        <button class="btn pt-y ${b.mark === true ? "on" : ""}" data-pt="yes" title="Y">✓ Same position</button><button class="btn pt-n ${b.mark === false ? "on" : ""}" data-pt="no" title="N">✕ Not the same</button>
        <button class="btn ghost" data-pt="show">Just show me</button></footer>`;
  }
  el.focus({ preventScroll: true });
}
function ptClose() { $("#pt-view")?.remove(); document.body.classList.remove("pt-on"); pt.i = null; ptDraw(); }
async function ptDo(act, el) {
  if (act === "open") return ptOpen(); if (act === "close") return ptClose();
  if (act === "back") return ptOpen(pt.i - 1);
  if (pt.busy) return;
  if (act === "delete" && !confirm("Delete everything the pose test saved, your answers included?")) return;
  if (act === "delete") ptClose();
  pt.busy = true;
  try {
    if (act === "yes" || act === "no") {
      const i = pt.i;
      pt.d = { ...pt.d, ...await api("/api/pose-test/mark", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: pt.d.batches[i].id, ok: act === "yes" }) }) };
      if ($("#pt-view")) { const after = pt.d.batches.findIndex((b, k) => k > i && b.mark == null); ptOpen(after < 0 ? undefined : after); }
    } else if (act === "show") { pt.d = { ...pt.d, ...await api("/api/pose-test/show", { method: "POST" }) }; ptOpen(); ptDraw(); }
    else if (act === "run") { const r = await api("/api/pose-test/run", { method: "POST" }); if (r.queued) toast(`Queued: it starts after ${r.after}`); await ptLoad(); }
    else if (act === "stop") { await api(`/api/jobs/${el.dataset.job}/cancel`, { method: "POST" }); toast("Stopping. What's done is kept"); await ptLoad(); }
    else if (act === "unwait") { await api("/api/jobs/waiting/posetest", { method: "DELETE" }); await ptLoad(); }
    else if (act === "delete") { await api("/api/pose-test", { method: "DELETE" }); toast("Pose test data deleted"); await ptLoad(); }
  } catch (e) { toast(e.message, true); } finally { pt.busy = false; }
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-pt]"); if (b) ptDo(b.dataset.pt, b);
});
document.addEventListener("keydown", (e) => {
  if (!$("#pt-view") || e.ctrlKey || e.metaKey || e.altKey) return;
  const act = { Escape: "close", y: "yes", n: "no", ArrowLeft: "back" }[e.key.length === 1 ? e.key.toLowerCase() : e.key];
  if (e.key === "Tab") { const f = [...$("#pt-view").querySelectorAll("button:not(:disabled)")], at = f.indexOf(document.activeElement); if (e.shiftKey ? at <= 0 : at === f.length - 1) { e.preventDefault(); f.at(e.shiftKey ? -1 : 0).focus(); } }
  e.stopImmediatePropagation();                    // the page behind has shortcuts of its own
  if (!act || (act !== "close" && (pt.i == null || (act === "back" && !pt.i)))) return;
  e.preventDefault(); if (!e.repeat) ptDo(act);
}, true);
const SENSE_API = { sound: "/api/hear", motion: "/api/motion", faces: "/api/faces" };
// Faces: who is in each scene (InsightFace) — names for Orphans, "may also be in" on a performer's page
async function loadFacesCard() {
  const box = $("#lab-faces"); if (!box) return;
  let st; try { st = await api("/api/faces"); } catch { return; }
  const n = (v) => (v ?? 0).toLocaleString();
  const on = !st.settings || st.settings.on !== false;
  box.outerHTML = `<div class="card pad lab-card" id="lab-faces"><h3>Faces ${on ? "" : '<span class="q">off</span>'}</h3>
    <p class="faint small">Finds the faces in a dozen frames of each scene and recognises them (InsightFace ArcFace — open weights,
      non-commercial licence). Each performer is known by her Stash photo and the scenes she's credited in. Peaks then suggests names
      for Orphans and, on a performer's page, scenes she seems to be in but isn't credited for. Nothing is written without a click.</p>
    ${senseCoverage("faces", { ...st, seen: st.seen })}
    ${st.performers != null ? `<p class="small">${n(st.performers)} performers recognisable so far</p>` : ""}
    <div class="row"><button class="btn sm" data-sense-run="faces" title="One batch of ${n(st.settings && st.settings.per_run)} scenes">Run now</button>
      ${st.left ? `<button class="btn sm" id="faces-all" title="Every scene not looked at yet, in one run — it still steps aside for an ingest or embed, and Stop keeps what's done">Run all (${n(st.left)} left)</button>` : ""}
      <button class="btn sm ghost" data-sense-on="faces" data-on="${on ? 0 : 1}">${on ? "Turn off" : "Turn on"}</button></div>
    <label class="small faint">Scenes per automatic run
      <input type="number" id="faces-per-run" min="50" max="5000" step="50" value="${(st.settings && st.settings.per_run) || 150}" style="width:6em" /></label></div>`;
}
document.addEventListener("click", async (e) => {
  const b = e.target.closest("#faces-all"); if (!b) return;
  b.disabled = true;
  try {
    const d = await api("/api/faces?all=true", { method: "POST" });
    toast(d && d.queued ? `Queued — starts after ${d.after}` : "Looking at every scene — see Activity for progress and time left");
  } catch (err) { toast(err.message, true); }
  openLab();
});
document.addEventListener("change", async (e) => {
  const i = e.target.closest("#faces-per-run"); if (!i) return;
  const v = Math.max(50, Math.min(5000, Math.round(+i.value || 150)));
  try {
    const r = await api("/api/faces/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ per_run: v }) });
    i.value = r.per_run; toast(`Faces: ${r.per_run} scenes per automatic run`);
  } catch (err) { toast(err.message, true); }
});
const SENSE_DESC = {
  sound: "Listens to each scene: loudness, how much is happening, rhythm, and what it sounds like (CLAP — open weights, no token). Also lets you search by sound: type <code>sound: …</code> in search.",
  motion: "Watches how your candidate moments move, 4-second clips at a time (V-JEPA 2.1 — open weights, no token).",
};
// coverage with its denominator named, and what the last run actually did
function senseCoverage(sense, st) {
  if (!st) return '<p class="small">—</p>';
  const n = (v) => (v ?? 0).toLocaleString();
  const c = st.heard ?? st.seen;
  const of = sense === "sound" || sense === "faces" ? `${n(st.embedded)} scenes in your library`
    : `${n(st.embedded)} zoomed scenes <span class="faint">(motion watches the moments zoom found)</span>`;
  const r = st.last_run;
  const live = r && r.running && st.running;              // the run is going now
  const cut = r && r.running && !st.running;               // a run that never got to finish (a restart, a pause)
  const word = sense === "sound" ? "heard" : sense === "faces" ? "looked at" : "watched";
  const bad = r && ((r.failed && !r.done) || r.stopped && !/^(you stopped it|paused for )/.test(r.stopped));
  const when = r ? new Date(r.at * 1000).toLocaleString([], { dateStyle: "short", timeStyle: "short" }) : "";
  const clear = `<a href="#" class="small" data-sense-clear="${sense}">Clear</a>`;
  const last = r ? `<p class="small ${bad ? "lab-err" : ""}">${live ? "Running now" : cut ? `Last run ${when} (cut short)` : `Last run ${when}`} ·
      ${n(r.done)} ${word}${live ? " so far" : ""}${r.silent ? ` (${n(r.silent)} without sound)` : ""} · ${n(r.failed)} failed${r.stopped ? ` — stopped: ${esc(r.stopped)}` : ""}
      ${bad || (r.first_errors || []).length ? clear : ""}</p>
      ${(r.first_errors || []).length && !r.stopped ? `<p class="small lab-err">${r.first_errors.map(esc).join("<br>")}</p>` : ""}` : "";
  const skip = st.unreadable ? `<p class="small faint" title="Files that couldn't be read are left out for a week — after 3 failures, until the file changes — so runs don't start on them every time">${n(st.unreadable)} unreadable file${st.unreadable === 1 ? "" : "s"} skipped · <a href="#" data-sense-retry="${sense}">Retry them</a></p>` : "";
  return `<p class="small">${c != null ? `${sense === "sound" ? "Heard" : "Seen"} ${n(c)} of ${of}` : "—"}</p>${last}${skip}
    ${st.error && !(r && r.stopped === st.error) ? `<p class="small lab-err">${esc(st.error)} ${r ? "" : clear}</p>` : ""}`;
}
function lengthRow(L, pc) {
  const v = !L ? '<span class="faint">not tested yet</span>'
    : L.on ? '<b class="lab-win">in use</b>'
    : L.iou_with == null ? `<span class="faint" title="${esc(L.verdict || "")}">needs ${20 - (L.n || 0)} more</span>`
    : '<span class="faint">not better yet</span>';
  return `<tr><td>Moment length <span class="faint small" title="How much Peaks' start–end overlaps the start–end you set on saved moments">(overlap with yours)</span></td>
    <td>${pc(L && L.iou_without)}</td><td>${pc(L && L.iou_with)}</td><td>${v} <a href="#" class="small" data-span-check>Check</a></td></tr>`;
}
document.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-span-check]");
  if (!b) return;
  e.preventDefault();
  try { const r = await api("/api/motion/span-check", { method: "POST" }); toast(r.verdict); } catch (err) { toast(err.message, true); }
  openLab();
});
function senseCard(x) {
  const pc = (v) => (v == null ? "—" : Math.round(100 * v) + "%");
  const st = x.status || {}, m = x.moments || {}, g = x.grading || {};
  const cov = st.heard ?? st.seen;
  const verdict = (inUse, w, wo) => inUse ? '<b class="lab-win">in use</b>'
    : w == null ? '<span class="faint">not tested yet</span>'
    : (wo != null && w >= wo + 0.02) ? '<span class="faint" title="Better than without it, but no better than what Peaks already uses">helps — nothing extra yet</span>'
    : '<span class="faint">not better yet</span>';
  return `<div class="card pad lab-card"><h3>${esc(x.label)} ${st.settings && !st.settings.on ? '<span class="q">off</span>' : ""}</h3>
    <p class="faint small">${SENSE_DESC[x.id] || ""}</p>
    ${senseCoverage(x.id, st)}
    <table class="htab cmp-t"><thead><tr><th></th><th>without</th><th>with</th><th></th></tr></thead><tbody>
      <tr><td>Finds your moments <span class="faint small">(top 3)</span></td><td>${pc((m.without || {}).top3)}</td><td>${pc((m.with || {}).top3)}</td><td>${verdict(m.in_use, (m.with || {}).top3, (m.without || {}).top3)}</td></tr>
      <tr><td>Grades right</td><td>${pc(g.without)}</td><td>${pc(g.with)}</td><td>${verdict(g.in_use, g.with, g.without)}</td></tr>
      ${x.id === "motion" ? lengthRow(x.length, pc) : ""}</tbody></table>

    <div class="row"><button class="btn sm" data-sense-run="${x.id}">Run now</button>
      <button class="btn sm ghost" data-sense-on="${x.id}" data-on="${st.settings && st.settings.on ? 0 : 1}">${st.settings && st.settings.on ? "Turn off" : "Turn on"}</button></div></div>`;
}
document.addEventListener("click", async (e) => {
  const rt = e.target.closest("[data-sense-retry]");
  if (!rt) return;
  e.preventDefault();
  try { const r = await api(SENSE_API[rt.dataset.senseRetry] + "/retry-failed", { method: "POST" }); toast(`${r.cleared} file(s) will be tried again next run`); } catch (err) { toast(err.message, true); }
  openLab();
});
document.addEventListener("click", async (e) => {
  const cl = e.target.closest("[data-sense-clear]");
  if (!cl) return;
  e.preventDefault();
  try { await api(SENSE_API[cl.dataset.senseClear] + "/clear-error", { method: "POST" }); } catch (err) { toast(err.message, true); }
  openLab();
});
document.addEventListener("click", async (e) => {
  const r = e.target.closest("[data-sense-run]"), o = e.target.closest("[data-sense-on]");
  if (!r && !o) return;
  const id = (r || o).dataset.senseRun || (r || o).dataset.senseOn, base = SENSE_API[id];
  try {
    if (r) {
      r.disabled = true;
      const d = await api(base, { method: "POST" });
      toast(d && d.queued ? `Queued — starts after ${d.after}` : "Running in the background — see Activity");
    }
    else await api(base + "/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ on: o.dataset.on === "1" }) });
  } catch (err) { toast(err.message, true); }
  openLab();
});
function labCard(c, run) {
  const pc = (x) => (x == null ? "—" : Math.round(100 * x) + "%");
  const t = c.trial, mine = run && run.status === "running" && (run.progress || {}).cand === c.id;
  const pr = mine ? run.progress || {} : null;
  const row = (name, f) => `<tr><td>${name}</td><td>${f(t.current)}</td><td>${f(t.new)}</td></tr>`;
  const g = (s) => s.grading, m = (s) => s.moments;
  const table = t ? `<table class="htab cmp-t"><thead><tr><th></th><th>${esc(t.against_label || t.against)}</th><th>${esc(c.label)}</th></tr></thead><tbody>
      ${row("Grades right", (s) => (g(s) ? pc(g(s).accuracy) : "—"))}
      ${row("Keeper or reject right", (s) => (g(s) ? pc(g(s).keeper_right) : "—"))}
      ${row("Best tier right <span class='faint small'>(among keepers)</span>", (s) => (g(s) ? pc(g(s).best_tier_right) : "—"))}
      ${row("Sureness <span class='faint small'>(log-loss, lower is better)</span>", (s) => (g(s) ? g(s).log_loss.toFixed(2) : "—"))}
      ${row("Finds your moments <span class='faint small'>(top 3, 15 s)</span>", (s) => (m(s) ? pc(m(s).top3) : "—"))}
      ${row("… spot on <span class='faint small'>(4 s)</span>", (s) => (m(s) ? pc(m(s).tight) : "—"))}
      ${row("… first pick", (s) => (m(s) ? pc(m(s).top1) : "—"))}</tbody></table>
    <p class="small ${t.win ? "lab-win" : ""}">${esc(t.verdict)}</p>
    <p class="faint small">${t.scenes} scenes${t.new.moments ? ` · ${t.new.moments.n} saved moments` : ""}${t.paired ? ` · graded right by only one: ${t.paired.only_candidate} new vs ${t.paired.only_current} current` : ""}
      · tried ${new Date(t.at * 1000).toLocaleDateString()}${c.stale ? " · <b>the active model changed since — run it again</b>" : ""}</p>
    ${t.win && !c.active && !c.stale ? `<p class="small">Switching re-embeds the library with ${esc(c.label)}${t.switch_hours != null ? ` — ${t.switch_hours < 1 ? "<b>under an hour</b>" : `about <b>${Math.round(t.switch_hours)} h</b>`} at the speed measured here` : ""}.
      The sample is already done, and the current cache stays on disk, so switching back is instant.</p>` : ""}` : "";
  const err = c.error && !mine ? `<p class="small lab-err">Last try failed: ${esc(c.error)}</p>` : "";
  return `<div class="card pad lab-card"><h3>${esc(c.label)}${c.active ? ' <span class="q">active</span>' : ""}</h3>
    ${mine ? `<p class="small">${pr.stage === "judging" ? "Judging…" : `Embedding the sample… ${pr.done ?? 0} of ${pr.total ?? "?"}`}</p>
      <div class="lab-prog"><i style="width:${pr.total ? Math.round(100 * (pr.done || 0) / pr.total) : 4}%"></i></div>` : ""}
    ${table || (mine ? "" : '<p class="faint small">Not tried yet.</p>')}${err}
    ${!mine && c.sample && c.sample.done && c.sample.done < c.sample.total
      ? `<p class="small">Sample: <b>${c.sample.done.toLocaleString()} of ${c.sample.total.toLocaleString()}</b> embedded with ${esc(c.label)} — ${t ? "Run again" : "Run trial"} carries on from here.</p>` : ""}
    <div class="row">${c.active ? "" : `<button class="btn sm" data-lab-run="${c.id}" ${run && run.status === "running" ? "disabled" : ""}>${t ? "Run again" : "Run trial"}</button>`}
      ${t && t.win && !c.active && !c.stale ? `<button class="btn sm pri" data-lab-switch="${c.id}">Switch to ${esc(c.label)}</button>` : ""}</div>
    ${!mine && !c.active && c.sample && c.sample.done ? `<button class="btn sm ghost" data-lab-del="${c.id}" data-label="${esc(c.label)}">🗑 Delete trial data</button>` : ""}
    ${c.data_deleted && !(c.sample && c.sample.done) ? '<p class="faint small">Trial data deleted — a re-run starts over.</p>' : ""}
    ${c.licence ? `<p class="faint small">Needs Meta's DINOv3 licence accepted on Hugging Face and the container's <code>HF_TOKEN</code> set.</p>`
      : '<p class="faint small">Open weights — downloaded from Hugging Face on the first run, no token needed.</p>'}</div>`;
}
document.addEventListener("click", async (e) => {
  const del = e.target.closest("[data-lab-del]");
  if (del) {
    const size = del.dataset.size ? ` (${fmtBytes(+del.dataset.size)})` : "";
    if (!confirm(`Delete ${del.dataset.label}'s trial embeddings${size}? Its result stays; running the trial again embeds from scratch.`)) return;
    del.disabled = true;
    try {
      const r = await api(`/api/lab/${del.dataset.labDel}/data`, { method: "DELETE" });
      toast(`Deleted — ${fmtBytes(r.freed_bytes)} freed`);
    } catch (err) { del.disabled = false; toast(err.message, true); }
    openLab();
    return;
  }
  const r = e.target.closest("[data-lab-run]"), s = e.target.closest("[data-lab-switch]");
  if (r) {
    r.disabled = true;
    try {
      const out = await api(`/api/lab/${r.dataset.labRun}/run`, { method: "POST" });
      toast(out.queued ? `Queued — the trial starts as soon as the ${out.after} finishes` : "Trial started — it runs in the background");
    }
    catch (err) { toast(err.message, true); }
    openLab();
  } else if (s) {
    if (!confirm("Switch Peaks to this model? The library is re-embedded in the background; the old cache stays.")) return;
    s.disabled = true;
    try {
      const out = await api(`/api/lab/${s.dataset.labSwitch}/switch`, { method: "POST" });
      toast(out.embed ? "Switched — re-embedding in the background (Activity)" : "Switched — the next embed pass fills it in");
      loadModels();
    } catch (err) { toast(err.message, true); }
    openLab();
  }
});

// --- Library health → the shrink trendline ---------------------------------------------------
async function trendHTML() {
  let t;
  try { t = await api("/api/insights/trend"); } catch { return ""; }
  const rec = t.points.some((p) => p.rec);
  return `<div class="hgrid two">
    <div class="card pad"><h3>Library size <span class="faint small">now ${fmtBytes(t.now.gb * 1e9)} · ${t.now.scenes.toLocaleString()} scenes</span></h3>
      ${lineChart(t.points, { y: "gb", fmtY: (v) => fmtBytes(v * 1e9), dashedUntil: rec ? 1 : null })}
      <h3 style="margin-top:10px">Scenes</h3>${lineChart(t.points, { y: "scenes", fmtY: (v) => Math.round(v).toLocaleString(), dashedUntil: rec ? 1 : null, h: 110 })}
      ${rec ? `<p class="faint small">Dashed: reconstructed from what's here and what you've deleted${t.recorded_since ? ` (recorded daily since ${esc(t.recorded_since)})` : ""}.</p>` : ""}</div>
    <div class="card pad"><h3>Freed per month <span class="faint small">${t.month_freed_gb ? `${fmtBytes(t.month_freed_gb * 1e9)} this month` : ""}</span></h3>
      ${barChart(t.freed.slice(-12), { label: (m) => `${m.month} (${m.scenes})`, value: (m) => m.gb, fmtV: (v) => fmtBytes(v * 1e9) })}</div></div>`;
}

// --- picks while watching: "your kind of moment?" -------------------------------------------
// Peaks' picks are marked on the timeline. While the playhead is inside one pick's window
// the prompt asks about THAT pick — its frame and time shown, the time a link back to it —
// and any seek re-checks at once, so you and Peaks are always judging the same moment.
// On/off is one setting on the server, shared by every player on every device.
const PICK_PRE = 1, PICK_POST = 6;            // the window around a pick, in seconds
let pickPromptsOn = true;
const pickW = new WeakMap();                  // video → {sid, picks:[{t, thumb, done}], chip, track, shown}
function pickPaintToggles() {
  document.body.classList.toggle("picks-off", !pickPromptsOn);
  document.querySelectorAll(".pick-toggle").forEach((b) => {
    b.classList.toggle("on", pickPromptsOn);
    b.textContent = pickPromptsOn ? "◆ Picks" : "◇ Picks";
    b.title = pickPromptsOn ? "Peaks asks about its picks as you reach them — click to stop asking (everywhere)"
      : "Peaks' pick questions are off — click to turn them on (everywhere)";
  });
}
api("/api/prefs/pick-prompts").then((d) => { pickPromptsOn = !!d.on; pickPaintToggles(); }).catch(() => {});
document.addEventListener("click", async (e) => {
  const b = e.target.closest(".pick-toggle"); if (!b) return;
  pickPromptsOn = !pickPromptsOn; pickPaintToggles();
  for (const v of [$("#viewer-v"), $("#rv-v")]) if (v) pickTick(v);
  try {
    await api("/api/prefs/pick-prompts", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ on: pickPromptsOn }) });
  } catch (err) {                                  // didn't save: back to what's really set
    pickPromptsOn = !pickPromptsOn; pickPaintToggles();
    for (const v of [$("#viewer-v"), $("#rv-v")]) if (v) pickTick(v);
    toast(err.message, true);
  }
});
function pickSetup(v, sid, picks, host, track) {
  const st = { sid, chip: null, track, shown: null,
    picks: picks.map((p) => ({ t: +p.t, thumb: p.thumb, done: !!p.answered,
      start: p.start != null ? +p.start : null, end: p.end != null ? +p.end : null })) };
  pickW.set(v, st);
  host.querySelector(".pick-chip")?.remove();
  track.querySelectorAll(".pick-mk").forEach((x) => x.remove());
  const chip = document.createElement("div");
  chip.className = "pick-chip"; chip.hidden = true;
  host.appendChild(chip); st.chip = chip;
  chip.addEventListener("click", (e) => {
    const ans = e.target.closest("[data-pv]");
    if (ans) return pickAnswer(v, +ans.dataset.pv, +chip.dataset.t);
    if (e.target.closest("[data-pjump]")) {                 // back to the moment being asked about
      rv.touched = true;
      const p = st.picks.find((x) => x.t === +chip.dataset.t);
      v.currentTime = Math.max(0, p && p.start != null ? p.start : +chip.dataset.t - PICK_PRE); v.play().catch(() => {});
    }
    if (e.target.closest("[data-psave]")) {                 // keep the span as a saved moment, in and out
      const p = st.picks.find((x) => x.t === +chip.dataset.t);
      if (p) saveMoment(st.sid, p.start, p.end);
    }
  });
  if (!v._pickWired) {                                     // once per player: every seek re-checks
    v._pickWired = true;
    v.addEventListener("seeking", () => pickTick(v));
    v.addEventListener("seeked", () => pickTick(v));
    v.addEventListener("timeupdate", () => pickTick(v));
  }
  const draw = () => {
    const own = track.querySelectorAll(".pk[data-t]");
    const doneAt = (t) => st.picks.some((p) => p.done && Math.abs(p.t - t) < 0.5);
    const dur = v.duration || 0;
    track.querySelectorAll(".pick-span").forEach((x) => x.remove());
    if (dur) for (const p of st.picks) {                    // spans: the whole moment, not just its peak
      if (p.start == null) continue;
      const m = document.createElement("span");
      const a = Math.max(0, p.start) / dur, w = Math.max(0.002, (Math.min(dur, p.end) - Math.max(0, p.start)) / dur);
      m.className = "pick-span" + (p.done ? " done" : "");
      if (own.length) { m.style.left = `calc(16px + (100% - 32px) * ${a.toFixed(4)})`; m.style.width = `calc((100% - 32px) * ${w.toFixed(4)})`; }
      else { m.style.left = (100 * a).toFixed(2) + "%"; m.style.width = (100 * w).toFixed(2) + "%"; }
      m.title = `Peaks pick ${fmt(p.start)}–${fmt(p.end)}`; track.appendChild(m);
    }
    if (own.length) {                                        // each tick is one pick: coloured by identity
      own.forEach((x) => x.classList.toggle("done", x.dataset.pi != null ? !!(st.picks[+x.dataset.pi] || {}).done : doneAt(+x.dataset.t)));
      return;
    }
    if (!dur) return;
    track.querySelectorAll(".pick-mk").forEach((x) => x.remove());
    for (const p of st.picks) {
      const m = document.createElement("span");
      m.className = "pick-mk" + (p.done ? " done" : ""); m.style.left = (100 * p.t / v.duration).toFixed(2) + "%";
      m.title = `Peaks pick ${fmt(p.t)}`; track.appendChild(m);
    }
  };
  st.draw = draw;
  if (v.duration) draw(); else v.addEventListener("loadedmetadata", draw, { once: true });
  pickTick(v);
}
function pickAt(v) {
  const st = pickW.get(v); if (!st) return null;
  const now = v.currentTime;
  return st.picks.find((p) => !p.done && now >= (p.start != null ? p.start : p.t - PICK_PRE)
    && now <= (p.end != null ? p.end : p.t + PICK_POST)) || null;
}
function pickTick(v) {
  const st = pickW.get(v); if (!st || !st.chip) return;
  const p = pickPromptsOn && !v.seeking ? pickAt(v) : null;
  if (!p) { st.chip.hidden = true; st.shown = null; return; }
  if (st.shown !== p) {                                    // a different moment: a different question
    st.shown = p;
    st.chip.dataset.t = p.t;
    st.chip.innerHTML = `${p.thumb ? `<img data-pjump src="${p.thumb}" alt="" title="Watch it again" onerror="this.remove()" />` : ""}
      <span>Peaks pick · <a href="#" data-pjump title="Jump back to this moment">${p.start != null ? `${fmt(p.start)}–${fmt(p.end)}` : fmt(p.t)}</a> · your kind of moment?</span>
      <button data-pv="1" title="Yes (+)">👍</button><button data-pv="0" title="No (−)">👎</button>
      ${p.start != null ? `<button data-psave title="Save this stretch as a moment, with its own in and out points">★</button>` : ""}`;
    st.chip.querySelector("a")?.addEventListener("click", (e) => e.preventDefault());
    st.chip.classList.remove("fresh"); void st.chip.offsetWidth; st.chip.classList.add("fresh");
  }
  st.chip.hidden = false;
}
// --- your concepts in the player: where this scene has them, and teaching one from the frame on screen -----
// One strip each under the video. The frame a mark is saved on is one Peaks looked at (about every 8 s), so
// the box shows that frame, with the ones before and after an arrow away.
let cxlOn = (() => { try { return localStorage.getItem("peaks.cxStrips") !== "0"; } catch { return true; } })();
const CXL_MUCH = 0.4;                          // a look or outfit in this much of the scene: a solid badge, else an outlined one
const CXL_ROWS = 12, CXL_MISS = 10;            // timelines shown at first, and concepts that aren't there: the rest behind a button
const cxlPc = (h) => Math.min(h.best > .5 ? 100 : 49, Math.round(100 * (h.best || 0)));
const CXL_WHY = { low: (h) => `Best frame ${cxlPc(h)}%`, examples: () => "Needs more examples", off: () => "Turned off",
  once: (h) => `One frame, at ${cxlPc(h)}%. One alone needs ${cxPc(h.sure)}%`, short: (h) => `On screen ${Math.max(1, Math.round(h.on))} s, needs ${h.secs} s`,
  aside: () => "The second look set it aside", noclip: (h) => `No CLIP scan of this scene yet, so by shape alone. Best frame ${cxlPc(h)}%` };      // why a concept isn't there
const cxlW = new WeakMap();                    // video → {sid, d, p: asking now, n: tries that failed, t: the next one, bad: gave up}
const CXL_AGAIN = [2000, 4000, 8000, 15000];   // the server didn't answer: how long before each next try
const cxlEl = (v) => $(v.id === "rv-v" ? "#rv-cxl" : "#viewer-cxl");
const cxlCard = (v) => v.id === "rv-v" && rvCard();                       // a card of its own in Review: beside the video, or under it on a phone
const cxlShow = (v) => cxlOn || cxlCard(v);                               // …which always has them
const cxlVideo = () => ($("#viewer").hidden ? ($("#review").classList.contains("active") ? $("#rv-v") : null) : $("#viewer-v"));
function cxlPaintToggle() {
  document.body.classList.toggle("cxl-on", cxlOn);
  document.querySelectorAll(".cxl-toggle").forEach((b) => { b.classList.toggle("on", cxlOn); b.setAttribute("aria-pressed", cxlOn);
    b.title = cxlOn ? "Your concepts are shown under the video. Click to hide them" : "Show where this scene has your concepts"; });
}
cxlPaintToggle();
function cxlGet(v, again = false) {                          // the scene's strips and frame times: asked for till they come
  const st = cxlW.get(v); if (!st) return Promise.reject(new Error("nothing is playing"));
  if (!st.p || again) {
    clearTimeout(st.t);
    const p = st.p = apiSoon(`/api/scene/${encodeURIComponent(st.sid)}/concepts`), mine = () => cxlW.get(v) === st && st.p === p;
    p.then((d) => { if (!mine()) return; st.d = d; st.n = 0; st.bad = false; cxlDraw(v); }, () => {
      if (!mine()) return;
      st.p = null; const wait = CXL_AGAIN[st.n || 0]; st.n = (st.n || 0) + 1;
      if (wait) st.t = setTimeout(() => cxlResume(v, st), wait); else st.bad = true;
      cxlDraw(v);
    });
    if (!st.d) cxlDraw(v);
  }
  return st.p;
}
// the next try, only for the scene on screen: anything else asks again when you're back at it
function cxlResume(v = cxlVideo(), st = v && cxlW.get(v)) {
  if (st && !document.hidden && cxlVideo() === v && cxlW.get(v) === st && !st.d && !st.p && !st.bad && cxlShow(v)) cxlGet(v).catch(() => {});
}
document.addEventListener("visibilitychange", () => cxlResume());
function cxlSetup(v, sid) {
  const was = cxlW.get(v);
  if (was && was.sid === sid) return cxlResume(v);
  if (cxM.v === v) cxmClose(false);
  clearTimeout(was?.t);
  cxlW.set(v, { sid, d: null, p: null }); cxlEl(v).innerHTML = "";
  if (!v._cxlWired) { v._cxlWired = true; v.addEventListener("timeupdate", () => cxlHead(v)); v.addEventListener("loadedmetadata", () => cxlDraw(v)); }
  if (cxlShow(v)) cxlGet(v).catch(() => {});
}
function cxlDraw(v) {
  const el = cxlEl(v), st = cxlW.get(v), d = st?.d; if (!el || !st || !cxlShow(v)) return;
  if (!d) {                                                 // not here yet, and it says so
    const say = st.bad ? `Couldn't load your concepts for this scene. <button class="btn sm" data-cxl-again>Try again</button>` : "Looking for your concepts…";
    if (cxlCard(v)) $("#rv-cx-key").hidden = true;
    if (el.dataset.say !== say || !el.firstChild) { el.dataset.say = say; el.innerHTML = `<div class="cxl-none ${st.bad ? "" : "wait"}" role="status">${say}</div>`; }
    return;
  }
  delete el.dataset.say;
  const side = cxlCard(v), badges = d.badges || [], list = d.strips.map((s, i) => [s, i]);
  if (side) { list.sort((a, b) => !!b[0].best - !!a[0].best); $("#rv-cx-key").hidden = ![...d.strips, ...badges].some((s) => s.best); } else list.splice(5);
  const more = side && !st.all ? list.splice(CXL_ROWS).length : 0;
  const dur = v.duration || (d.times.length ? d.times[d.times.length - 1] + 8 : 0);
  const hidden = side && dur ? d.hidden || [] : [], open = !!el.querySelector(".cxl-hid[open]"), miss = st.miss || CXL_MISS;
  el.innerHTML = ((!d.strips.length && !badges.length) || !dur ? `<div class="cxl-none">${!d.ready ? (side ? "Peaks is still starting. They show in a minute." : "") : !d.times.length ? "Peaks hasn't looked at this scene yet." : `None of your concepts here. ${innerWidth <= 640 ? "Tap + Concept" : "Press C"} to teach one.`}</div>`
    : (badges.length ? `<div class="cxl-bs">${badges.map((b, i) => { const pc = Math.max(1, Math.round(100 * b.share));
      return `<button class="cxl-b ${b.brief ? "brief" : b.share >= CXL_MUCH ? "much" : ""}" data-b="${i}" title="${esc(b.name)}: ${b.brief ? "seen briefly, " : ""}in ${pc}% of the scene${b.best ? ". It turns up more in your Légendaires" : ""}. Click to check it">${b.best ? "<i>★</i> " : ""}${esc(b.name)}</button>`; }).join("")}</div>` : "")
      + `<div class="cxl-rows">` + list.map(([s, i]) => `<div class="cxl-r" data-s="${i}"><button class="cxl-n" title="${esc(s.name)}: go to its strongest moment${side && s.best ? ". It turns up more in your Légendaires" : ""}">${side && s.best ? "<i>★</i> " : ""}${esc(s.name)}</button>
      <div class="cxl-t">${s.spans.map(([a, b, t, p]) => `<i data-at="${a}" style="left:${(100 * a / dur).toFixed(2)}%;width:${(100 * (Math.min(b, dur) - a) / dur).toFixed(2)}%;opacity:${(0.35 + 0.65 * Math.max(0, (p - 0.5) * 2)).toFixed(2)}" title="${esc(s.name)} ${fmt(a)}–${fmt(Math.min(b, dur))}"></i>`).join("")}</div></div>`).join("") + `${list.length ? '<div class="cxl-ph"><i></i></div>' : ""}</div>`)
    + (more && dur ? `<button class="btn sm ghost cxl-more" data-cxl-more>Show ${more} more</button>` : "")
    + (hidden.length ? `<details class="cxl-hid" ${open ? "open" : ""}><summary>${plural(hidden.length, "concept")} not shown</summary>${hidden.slice(0, miss).map((h, i) =>
      `<div>${h.t == null ? `<span>${esc(h.name)}</span>` : `<button data-h="${i}" title="Check its best frame">${esc(h.name)}</button>`}<small>${CXL_WHY[h.why](h)}</small></div>`).join("")}${hidden.length > miss ? `<button class="btn sm ghost cxl-more" data-cxl-miss>Show ${Math.min(CXL_MISS, hidden.length - miss)} more</button>` : ""}</details>` : "");
  cxlHead(v);
}
function cxlHead(v) { const i = cxlShow(v) && cxlEl(v)?.querySelector(".cxl-ph i"); if (i && v.duration) i.style.left = (100 * v.currentTime / v.duration).toFixed(2) + "%"; }
function cxlSee(v) {                                         // on a phone the card is below the video: back up to it
  if (cxlCard(v) && !rvWide()) $("#content").scrollTo({ top: 0, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}
function cxlGo(v, t) { cxlSee(v); rv.touched = true; v.currentTime = Math.max(0, t); if (v.id === "rv-v") rvLanded(v.currentTime); v.play().catch(() => {}); }
document.addEventListener("click", (e) => {
  if (e.target.closest(".cxl-toggle")) {
    cxlOn = !cxlOn; try { localStorage.setItem("peaks.cxStrips", cxlOn ? "1" : "0"); } catch { /* private window */ }
    cxlPaintToggle();
    for (const v of [$("#rv-v"), $("#viewer-v")]) if (cxlOn && cxlW.has(v) && v === cxlVideo()) { cxlGet(v).catch(() => {}); cxlDraw(v); }
    return;
  }
  const redo = e.target.closest("[data-cxl-again]");
  if (redo) { const v = redo.closest("#viewer-cxl") ? $("#viewer-v") : $("#rv-v"), st = cxlW.get(v); if (st) { st.n = 0; st.bad = false; cxlGet(v).catch(() => {}); } return; }
  if (e.target.closest(".cxm-open")) { const v = cxlVideo(); e.target.closest("button").blur(); return cxM.v ? cxmClose() : cxmOpen(v); }
  const rest = e.target.closest("[data-cxl-more], [data-cxl-miss]");
  if (rest) {                                              // the next ones, and the keyboard goes on from there
    const v = rest.closest("#viewer-cxl") ? $("#viewer-v") : $("#rv-v"), st = cxlW.get(v), miss = rest.matches("[data-cxl-miss]"), n = st?.miss || CXL_MISS; if (!st) return;
    if (miss) st.miss = n + CXL_MISS; else st.all = true;
    cxlDraw(v); return cxlEl(v).querySelectorAll(miss ? ".cxl-hid > div" : ".cxl-r")[miss ? n : CXL_ROWS]?.querySelector("button")?.focus({ preventScroll: true });
  }
  const badge = e.target.closest(".cxl-b, .cxl-hid [data-h]");
  if (badge) {                                             // its clearest frame, with the box to say yes or no
    const v = badge.closest("#viewer-cxl") ? $("#viewer-v") : $("#rv-v"), of = cxlW.get(v)?.d, b = badge.dataset.h ? of?.hidden?.[+badge.dataset.h] : of?.badges?.[+badge.dataset.b]; if (!b || cxM.busy) return;
    badge.blur(); cxlSee(v); const play = cxM.v ? cxM.play : !v.paused; if (cxM.v) cxmClose(false);
    v.pause(); rv.touched = true; v.currentTime = b.t; if (v.id === "rv-v") rvLanded(b.t);
    return cxmOpen(v, { t: b.t, name: b.name, play });
  }
  const row = e.target.closest(".cxl-r"); if (!row) return;
  const v = row.closest("#viewer-cxl") ? $("#viewer-v") : $("#rv-v"), s = cxlW.get(v)?.d?.strips[+row.dataset.s]; if (!s) return;
  if (e.target.closest(".cxl-n")) { e.target.blur(); return cxlGo(v, s.spans.reduce((a, b) => (b[3] > a[3] ? b : a))[2]); }
  const span = e.target.closest("[data-at]"), box = row.querySelector(".cxl-t").getBoundingClientRect();
  if (span) cxlGo(v, +span.dataset.at); else if (e.target.closest(".cxl-t") && v.duration) cxlGo(v, v.duration * (e.clientX - box.left) / box.width);
});
document.addEventListener("fullscreenchange", () => {        // full screen shows only the player: the strips ride along over its foot
  const el = $("#rv-cxl"), box = $(".rv-player"), full = !!document.fullscreenElement?.contains(box);
  if (!el || el.classList.contains("over") === full) return;
  el.classList.toggle("over", full); full ? box.append(el) : box.after(el);
});
const cxM = { v: null, el: null, i: 0, at: 0, name: "", last: null, busy: false, play: false };
async function cxmOpen(v, to = null) {                       // `to`: {t, name, play} a frame and the concept to ask about
  const st = v && cxlW.get(v); if (!st) return;
  const at = to ? to.t : v.currentTime, play = to ? to.play : !v.paused; v.pause();
  let d; try { d = st.d || await cxlGet(v); } catch (e) { if (play) v.play().catch(() => {}); return toast(e.message, true); }
  if (cxlW.get(v) !== st || cxM.v) return;                   // you moved on meanwhile
  if (!d.times.length) { st.p = st.d = null; if (play) v.play().catch(() => {}); return toast(d.ready ? "Peaks hasn't looked at this scene yet" : "Peaks is still starting. Try again in a minute", true); }
  const near = d.times.reduce((b, t, i) => (Math.abs(t - at) < Math.abs(d.times[b] - at) ? i : b), 0);
  Object.assign(cxM, { v, i: near, at, play, last: null, busy: false }, to ? { name: to.name } : {});
  const el = cxM.el = document.createElement("div"); el.className = "cxm"; el.setAttribute("role", "dialog"); el.setAttribute("aria-label", "Teach a concept");
  (v.id === "rv-v" ? v.parentElement : $(".viewer-video")).append(el);
  cxmDraw();
}
function cxmClose(play = true) {
  if (!cxM.v) return;
  if (cxP.id === "cxm-name") cxpClose();
  const v = cxM.v; cxM.el.remove(); cxM.v = cxM.el = null;
  if (play && cxM.play) v.play().catch(() => {});
}
const cxmSide = () => cxList.filter((c) => (c.kind || "visual") === "visual" && !!c.vr === !!cxlW.get(cxM.v).d.vr).sort((a, b) => b.last - a.last);
function cxmDraw() {
  const { el, i, name } = cxM, st = cxlW.get(cxM.v), d = st.d, t = d.times[i], all = cxmSide(), box = document.activeElement, typing = box?.id === "cxm-name" && [box.selectionStart, box.selectionEnd];
  const chips = all.slice(0, 6), same = (c) => c.name.toLowerCase() === name.trim().toLowerCase();
  el.innerHTML = `<div class="cxm-pic"><img src="/api/frame?key=${encodeURIComponent(d.key)}&t=${t}&size=960" alt="The frame that will be saved" />
      <button data-m-step="-1" title="The frame before (←)" ${i ? "" : "disabled"}>‹</button><button data-m-step="1" title="The frame after (→)" ${i < d.times.length - 1 ? "" : "disabled"}>›</button></div>
    <div class="cxm-cap"><span>This frame, at ${fmt(t)}</span>${d.vr ? '<span class="cx-vr">VR</span>' : ""}<span class="grow"></span><button class="btn sm ghost" data-m-close title="Close (Esc)">Close</button></div>
    <div class="cxm-names">${chips.map((c) => `<button class="btn sm ${same(c) ? "on" : ""}" data-m-name="${esc(c.name)}">${esc(c.name)}</button>`).join("")}</div>
    ${cxpBox("cxm-name", name, all.length ? "Or type another, or a new one" : "Name what you see")}
    <div class="cxm-ans"><button class="btn pri" data-m-ans="1" title="This frame shows it (Y)">Yes, it is</button><button class="btn" data-m-ans="0" title="This frame doesn't (N)">No, it isn't</button></div>
    <div class="cxm-like"><span>Find more like this</span>${Object.entries(CG_OWN).map(([k, [, one]]) => `<button class="btn sm" data-m-like="${k}" title="Opens Discover with a batch of this ${one} from other scenes">${one[0].toUpperCase()}${one.slice(1)}</button>`).join("")}</div>
    <div class="cxm-said">${cxM.last ? `<span>${esc(cxM.last.text)}</span><button class="btn sm ghost" data-m-undo>Undo</button>` : ""}</div>`;
  if (typing) { const x = $("#cxm-name"); x.focus({ preventScroll: true }); x.setSelectionRange(...typing); }
  if (cxP.id === "cxm-name") cxpDraw();
}
function cxmStep(by) { const n = cxlW.get(cxM.v).d.times.length; cxM.i = Math.max(0, Math.min(n - 1, cxM.i + by)); cxmDraw(); }
async function cxmPost(body) {
  const v = cxM.v, st = cxlW.get(v), el = cxM.el; cxM.busy = true;
  try {
    const o = await api(`/api/scene/${encodeURIComponent(st.sid)}/concept-mark`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    await loadConcepts($("#concepts").classList.contains("active"));
    if (cxlShow(v) && cxlW.get(v) === st) cxlGet(v, true).catch(() => {});       // it learned something: the strips may change
    return o;
  } catch (e) { toast(e.message, true); return null; } finally { if (cxM.el === el) cxM.busy = false; }
}
async function cxmAnswer(label) {
  if (cxM.busy) return;
  const name = cxM.name.trim(), el = cxM.el; if (!name) { toast("Pick a concept or type a name first", true); return $("#cxm-name").focus(); }
  const o = await cxmPost({ name, t: cxlW.get(cxM.v).d.times[cxM.i], label }); if (!o || cxM.el !== el) return;
  cxM.name = o.name; cxM.last = { undo: o.undo, text: `Saved ${label ? "yes" : "no"} for “${o.name}”. It has ${o.yes} yes, ${o.no} no.` };
  document.activeElement?.blur?.(); cxmDraw();
}
async function cxmLike(src) {
  if (cxM.busy) return;
  const st = cxlW.get(cxM.v), t = st.d.times[cxM.i], el = cxM.el; cxM.busy = true;
  const ok = await cgLike(src, st.sid, t, !!st.d.vr, { pic: `/api/frame?key=${encodeURIComponent(st.d.key)}&t=${t}` }); cxM.busy = false;
  if (ok && cxM.el === el) cxmClose(false);
}
async function cxmUndo() {
  if (cxM.busy || !cxM.last) return;
  const el = cxM.el; if (!await cxmPost({ undo: cxM.last.undo }) || cxM.el !== el) return;
  cxM.last = null; toast("Taken back"); cxmDraw();
}
document.addEventListener("input", (e) => {
  if (e.target.id !== "cxm-name") return;
  cxM.name = e.target.value;
  cxM.el.querySelectorAll("[data-m-name]").forEach((b) => b.classList.toggle("on", b.dataset.mName.toLowerCase() === cxM.name.trim().toLowerCase()));
});
document.addEventListener("click", (e) => {
  const on = (s) => e.target.closest(s); if (!cxM.v || !on(".cxm")) return;
  if (on("[data-m-step]")) return cxmStep(+on("[data-m-step]").dataset.mStep);
  if (on("[data-m-name]")) { cxM.name = on("[data-m-name]").dataset.mName; return cxmDraw(); }
  if (on("[data-m-ans]")) return cxmAnswer(+on("[data-m-ans]").dataset.mAns);
  if (on("[data-m-undo]")) return cxmUndo();
  if (on("[data-m-like]")) return cxmLike(on("[data-m-like]").dataset.mLike);
  if (on("[data-m-close]")) return cxmClose();
});
document.addEventListener("keydown", (e) => {                // C opens it; while it's open, its keys come before the player's
  if (e.metaKey || e.ctrlKey || e.altKey || !$("#cmdk").hidden) return;
  const k = e.key.toLowerCase(), eat = () => { e.preventDefault(); e.stopImmediatePropagation(); };
  if (!cxM.v) {
    const v = k === "c" && !e.repeat && !e.target.closest?.("input, select, textarea") && !document.querySelector("dialog[open]") ? cxlVideo() : null;
    if (v) { eat(); cxmOpen(v); }
    return;
  }
  if (cxM.v !== cxlVideo()) return cxmClose(false);
  if (k === "escape") { eat(); return cxmClose(); }
  if (e.target.id === "cxm-name") { if (k === "enter") { eat(); cxmAnswer(1); } else e.stopImmediatePropagation(); return; }
  if (e.target.closest?.("input, select, textarea")) return;
  if (e.repeat && !/arrow/.test(k)) return eat();
  if (k === "y" || k === "n") { eat(); cxmAnswer(k === "y" ? 1 : 0); }
  else if (k === "arrowleft" || k === "arrowright") { eat(); cxmStep(k === "arrowleft" ? -1 : 1); }
  else if (k === "z") { eat(); cxmUndo(); }
  else if (k === "c") { eat(); cxmClose(); }
  else if (/^[0-9]$|^ $|^[tamds]$/.test(k) && !(k === " " && e.target.closest?.("button"))) eat();        // a grade or a skip isn't meant for the scene behind it
}, true);
async function pickAnswer(v, label, t) {
  const st = pickW.get(v); if (!st) return;
  const p = st.picks.find((x) => x.t === t);
  if (!p || pickAt(v) !== p) return toast("You've moved off that moment — it'll ask again when you're on one");
  p.done = true; st.shown = null; st.chip.hidden = true; st.draw();
  const cached = (typeof rvPickCache !== "undefined") && rvPickCache.get(st.sid);
  const mark = (on) => { for (const x of (cached && cached.list) || []) if (Math.abs(+x.t - p.t) < 0.01) x.answered = on; };
  mark(true);                                              // coming back to this scene: still answered
  try {
    const qs = new URLSearchParams(pparam({ t: p.t.toFixed(2), label, scene_id: st.sid, pick: "true" }));
    const c = await api("/api/label?" + qs, { method: "POST" });
    toast(label ? `👍 ${fmt(p.t)} is your kind — noted` : `👎 ${fmt(p.t)} isn't your kind — noted`); updateTasteUI(c);
  } catch (e) { p.done = false; mark(false); st.draw(); toast(e.message, true); }
}
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea, select") || (e.key !== "+" && e.key !== "-" && e.key !== "=")) return;
  for (const v of [$("#viewer-v"), $("#rv-v")]) {
    const st = v && pickW.get(v);
    if (st && st.shown && !st.chip.hidden && !v.closest("[hidden]")) { e.preventDefault(); pickAnswer(v, e.key === "-" ? 0 : 1, st.shown.t); return; }
  }
});
// Library health: the performers and studios you grade best and worst
function whoHealth(w) {
  if (!w) return "";
  const tab = (list, kind) => list.length ? `<table class="htab wtab"><thead><tr><th>${kind === "studio" ? "Studio" : "Performer"}</th><th title="Graded scenes (incl. deleted rejects)">Graded</th><th title="Share not rejected">Kept</th><th>${esc(className("exceptionnelle"))}+</th></tr></thead><tbody>${
    list.map((x) => `<tr class="hlink" data-who-${kind}="${esc(x.name)}" title="Open in Catalogue"><td>${esc(x.name)}<br><span class="wr-${x.tone} small">${esc(x.verdict || "")}</span></td><td>${x.n}</td><td>${esc(x.kept_words || "")}${fig(Math.round(x.keep * 100) + "%")}</td><td>${esc(x.top_words || "")}${fig(Math.round(x.top * 100) + "%")}</td></tr>`).join("")}</tbody></table>`
    : '<p class="faint small">None yet.</p>';
  const block = (d, kind, label) => `<div class="card pad"><h3>${label}</h3>
      <p class="faint small">${d.count.toLocaleString()} with ${w.min_graded}+ graded scenes · ranked against your library average</p>
      <h4>Best</h4>${tab(d.top, kind)}<h4>Worst</h4>${tab(d.bottom, kind)}</div>`;
  return `<div class="hgrid two">${block(w.performers, "performer", "Performers")}${block(w.studios, "studio", "Studios")}</div>
    <p class="faint small">Records are smoothed: a handful of grades counts for little until there are more. Click a row to review them in Catalogue.</p>`;
}
const cap = (t) => (t ? t[0].toUpperCase() + t.slice(1) : t);
function tierChip(t) { return `<span class="tchip tc-${t}">${esc(TIER_NAMES[t] || t)}</span>`; }
document.addEventListener("click", (e) => {
  const c = e.target.closest("[data-who-performer],[data-who-studio]"); if (!c) return;
  openCatWith({ performer: c.dataset.whoPerformer || "", studio: c.dataset.whoStudio || "" });
});
document.addEventListener("click", (e) => {
  const c = e.target.closest("[data-open-view]"); if (!c) return;
  cat.view = c.dataset.openView; cat.tier = ""; cat.isNew = false;
  go("catalogue"); openCatalogue();
});

async function openForYou() {
  await tierReady;
  if (!profilesLoaded) await loadProfiles();
  loadArrivals();            // new scenes that match your concepts
  tdLoad();                  // today's decisions + the to-do board
  await loadForYou(false);   // the small top-moments strip (changes daily)
  loadTasteBands();          // colours the strip's tiles by taste band (cheap)
}

// --- For You: new scenes that match your concepts and recipes ------------------------------
async function loadArrivals(asked = false) {
  const el = $("#fy-new"); clearTimeout(loadArrivals._t);
  let d; try { d = await apiSoon("/api/arrivals"); } catch { return; }
  el.hidden = !d.items.length;
  if (d.items.length) el.innerHTML = `<h2 class="shelf-h">New for your concepts <span class="sub2">${plural(d.scenes, "scene")} from the last ${d.days} days, not graded yet</span></h2>
    <div class="fy-new">${d.items.map((x) => `<button class="fy-n" data-new="${esc(x.kind)}" data-id="${esc(x.id)}" title="Play ${x.n === 1 ? "it" : "them"}, each from its match"><img data-lsrc="${esc(x.thumb)}${x.thumb.includes("?") ? "&size=640" : ""}" alt="" /><b>${esc(x.name)}</b><span>${plural(x.n, "scene")}${x.kind === "recipe" ? " · recipe" : ""}</span></button>`).join("")}</div>`;
  if (d.stale && !asked) api("/api/highlights/warm", { method: "POST" }).catch(() => {});       // something changed: matched again behind, then shown
  if (d.stale) loadArrivals._t = setTimeout(function again() {
    if (!$("#foryou").classList.contains("active")) return;
    document.hidden ? (loadArrivals._t = setTimeout(again, 5000)) : loadArrivals(true);
  }, 5000);
}
// a list Peaks made, played in the big player from each scene's match; Back goes to your highlights
async function hlPlayList(path, btn) {
  if (btn) btn.disabled = true;
  let d; try { d = await apiSoon(path); } catch (e) { return toast(e.message, true); } finally { if (btn) btn.disabled = false; }
  if (hl.source !== "best") { hl.source = "best"; }        // (only for now: what you had chosen is still remembered)
  const trail = [{ items: [], i: 0, label: "Highlights", fresh: true }];
  if (hlShowing()) { hl.stack = trail; Object.assign(rv, { items: d.items, i: 0, label: d.label, source: "highlights", note: "" }); hl.facetsFor = null; hlRender(); return renderReview(); }
  Object.assign(hl, { items: d.items, i: 0, label: d.label, stack: trail, facetsFor: null });
  go("highlights");
}
document.addEventListener("click", (e) => {
  const n = e.target.closest("[data-new]"); if (n) return hlPlayList(`/api/arrivals/play?kind=${n.dataset.new}&id=${encodeURIComponent(n.dataset.id)}`, n);
  const p = e.target.closest("[data-pcx]"); if (p) hlPlayList(`/api/performer/${encodeURIComponent(p.dataset.pid)}/concepts/${encodeURIComponent(p.dataset.pcx)}/play`, p);
});

// --- For You: today's decisions -------------------------------------------------
// One decision at a time from Peaks' suggestions (saves → Légendaire, let-go
// suggestions, new scenes, second opinions…), a fixed mixed set of 20 per day.
// The video autoplays the scene's best moments; 1–4 grade, Enter accepts Peaks'
// pick, S skips, U undoes. Every ~6 answers, a quick "teach Peaks" 👍/👎.
const td = { queue: [], answered: [], job: null, progress: null, sinceTeach: 0, teach: null,
  moments: [], mi: 0, hop: null, loading: false, board: null, labels: {} };
const TD_TEACH_EVERY = 6;
const TD_SHORT = { reject: "Reject", merveilleuse: "Merv.", exceptionnelle: "Except.", legendaire: "Légend." };
// a grade name that fits a phone's four-across row (your own tier names are trimmed)
function shortGrade(g) {
  const n = gradeName(g), s = TD_SHORT[g] || "";
  if (n.length <= 10) return n;
  return s && n.startsWith(s.replace(/\.$/, "")) ? s : n.slice(0, 7) + ".";
}
const TD_QUESTION = {
  saved: "You saved moments here — make it Légendaire?",
  reject: "Let it go?",
  new: "New scene — what tier is it?",
  promote: "Peaks rates it above your grade — promote it?",
  second: "Peaks rates it below your grade — still this tier?",
  anomaly: "5★ with an unusual O-count — which tier is it?",
  trim: "No saved moments — keep it?",
};
async function tdLoad({ more = false, keep = false } = {}) {
  if (td.loading) return;
  td.loading = true;
  try {
    const qs = new URLSearchParams({ n: 4 });
    if (td.job) qs.set("job", td.job);
    if (more) qs.set("more", "true");
    const d = await api("/api/today?" + qs);
    const have = new Set(td.queue.map((x) => x.scene_id));
    td.queue = keep ? td.queue.concat(d.next.filter((x) => !have.has(x.scene_id))) : d.next;
    td.progress = d.progress; td.remaining = d.remaining; td.board = d.board; td.labels = d.labels || {};
    tdWeek(d.week); tdBoard();
    if (!keep) tdShow();
  } catch (e) { $("#td-body").innerHTML = `<p class="dim">${esc(e.message)}</p>`; }
  finally { td.loading = false; }
}
function tdWeek(w) {
  if (!w) return;
  const bits = [`${w.decisions.toLocaleString()} decision${w.decisions === 1 ? "" : "s"}`];
  if (w.promoted) bits.push(`${w.promoted} promoted`);
  if (w.let_go) bits.push(`${w.let_go} let go`);
  if (w.freed) bits.push(`${fmtBytes(w.freed)} freed`);
  $("#td-week").textContent = "This week: " + bits.join(" · ");
}
function tdProgress() {
  const p = td.progress, el = $("#td-prog"), bar = $("#td-bar");
  if (td.job) { el.textContent = `${(td.remaining || 0).toLocaleString()} left in this list`; bar.style.width = "0"; return; }
  if (!p) return;
  el.textContent = p.done >= p.goal ? `${p.done} today — goal met 🎉` : `${p.done} of ${p.goal} today`;
  bar.style.width = Math.min(100, 100 * p.done / Math.max(1, p.goal)) + "%";
}
// something is on in the player itself: the picture behind the page steps back
function tdPicture(on) { document.body.classList.toggle("td-playing", on); $(".td-player")?.classList.toggle("playing", on); }
function tdStopVideo() {
  clearInterval(td.hop); td.hop = null;
  const v = $("#td-video"); v.pause(); v.removeAttribute("src"); v.load();
  v.hidden = true; v.dataset.sid = ""; $("#td-spin").hidden = true;
  tdPicture(false);
}
function tdShow() {
  tdProgress();
  $("#td-job").textContent = td.job ? (td.labels[td.job] || td.job) + " · " : "";
  if (!td.job && td.sinceTeach >= TD_TEACH_EVERY) return tdShowTeach();
  $("#td-teach").hidden = true;
  const x = td.queue[0];
  if (!x) return tdShowDone();
  $("#td-job").textContent = td.job ? `${td.labels[td.job] || td.job} · just this list` : (td.labels[x.job] || x.job);
  const sub = [(x.performers || []).slice(0, 3).join(", "), x.studio, (x.date || "").slice(0, 4)].filter(Boolean).join(" · ");
  const sug = x.suggest || (x.why ? { grade: x.pick, why: x.why, detail: x.detail } : null);
  const why = [
    sug && sug.why ? `<div class="cat-sug">${sug.grade ? `Suggest <b>${esc(gradeName(sug.grade))}</b> — ` : ""}${textNum(sug.why, sug.detail)}</div>` : "",
    x.pred ? `<div class="cat-pred">${predHTML(x.pred)}${keeperHTML(x.pred) ? " · " + keeperHTML(x.pred) : ""}</div>` : "",
    sigLine(x), whoLines(x, 4),
  ].filter(Boolean).join("");
  const cur = x.tier === "rejected" ? "reject" : x.tier;
  $("#td-body").innerHTML = `
    <h2 class="td-title">${tierBadge(x.rating100, x.o_counter, { showUnreviewed: true, vr: x.vr })} ${esc(x.title || "scene " + x.scene_id)}</h2>
    <div class="dim small">${esc(sub)}${x.duration ? " · " + fmt(x.duration) : ""}${x.size ? " · " + fmtBytes(x.size) : ""}</div>
    <div class="td-q">${esc(TD_QUESTION[x.job] || "What tier is it?")}</div>
    <div class="td-why">${why}</div>
    <div class="td-grades">${RV_GRADES.map(([g], k) => `<button data-g="${g}" class="g-${g} ${g === x.pick ? "sug" : ""} ${g === cur ? "cur" : ""}" title="${esc(gradeName(g))} (${k + 1})"><b>${k + 1}</b>${esc(TD_SHORT[g])}</button>`).join("")}<button data-g="${NO_LEARN}" class="g-reject g-nl" title="${esc(NO_LEARN_TIP)}"><b>N</b>Reject, don't learn</button></div>
    <div class="td-actions">
      ${x.pick ? `<button class="btn pri sm" id="td-accept">✓ ${esc(gradeName(x.pick))} <kbd>Enter</kbd></button>` : ""}
      ${TD_KEEPABLE.has(x.job) ? `<button class="btn sm" id="td-keep" title="It's right where it is — don't suggest it again unless something new happens">Keep as ${esc(gradeName(cur))} <kbd>0</kbd></button>` : ""}
      <button class="btn sm ghost" id="td-skip">Skip <kbd>S</kbd></button>
      <button class="btn sm ghost" id="td-undo" ${td.answered.length ? "" : "disabled"}>Undo <kbd>U</kbd></button>
      <button class="btn sm ghost" id="td-open" title="Open in the Review player">Open in Review</button>
    </div>
    <div class="td-keys">1–${GRADES.length} grade · Enter accept · 0 keep as is · S skip · U undo · P / click the still: play peaks · Space pause · M sound · ←/→ moments</div>`;
  $("#td-body").querySelectorAll(".td-grades button").forEach((b) => b.onclick = () => tdAnswer(b.dataset.g));
  if (["promote", "second"].includes(x.job) && x.pred) {
    api(`/api/tiers/explain/${encodeURIComponent(x.scene_id)}`).then((e) => {
      if (!e.ok || td.queue[0] !== x) return;
      const el = document.createElement("div");
      el.className = "cat-sug td-arg";
      el.innerHTML = `Peaks says <b>${esc(e.names[e.verdict] || e.verdict)}</b>${e.honest ? " (without seeing your grade)" : ""} — ${esc(e.summary)}`;
      $("#td-body .td-why")?.prepend(el);
    }).catch(() => {});
  }
  $("#td-accept")?.addEventListener("click", () => tdAnswer(x.pick));
  $("#td-keep")?.addEventListener("click", () => tdAnswer(null, true));
  $("#td-skip").onclick = tdSkip; $("#td-undo").onclick = tdUndo;
  $("#td-open").onclick = () => openCatWith({ q: x.title || "" });
  tdPlay(x);
}
// --- the scene behind the page (Watch) ----------------------------------------------------
// For You: the still already on screen, large, behind the cards; it dims while the video plays.
// Highlights: a soft glow, one tiny frame copied from the player per scene — nothing is
// downloaded for it and nothing is blurred live over a playing video.
function ambShow(view) {
  const a = $("#amb"); if (!a) return;
  a.dataset.view = view; a.hidden = !["foryou", "highlights"].includes(view);
  document.body.classList.toggle("on-amb", !a.hidden);
  ambScroll();
}
function ambStill(img) {
  if (!img || !matchMedia("(min-width: 901px)").matches) return;      // phones keep the still in the player
  const tok = ambStill.tok = (ambStill.tok || 0) + 1, a = $("#amb");
  const put = (pic) => { const el = $("#amb-still"); if (el) el.src = pic.currentSrc || pic.src; ambBlur($("#amb-soft"), pic); a?.classList.add("ready"); };
  const small = () => {
    if (tok !== ambStill.tok) return;
    put(img);
    if (!img.src.includes("/api/frame?")) return;                      // a cover is full size already
    const big = new Image();                                           // the same frame, sharp (kept on disk once made)
    big.onload = () => { if (tok === ambStill.tok) put(big); };
    big.src = img.src + "&size=1280";
  };
  a?.classList.remove("ready");
  if (img.complete && img.naturalWidth) small(); else img.addEventListener("load", small, { once: true });
}
// the blur is painted into a tiny canvas once, and the browser only stretches it — a live
// CSS blur here was redone for every frame of the video and made it stutter
function ambBlur(c, src) {
  if (!c) return;
  const x = c.getContext("2d");
  try { x.filter = "blur(5px) saturate(1.2)"; x.drawImage(src, -6, -4, c.width + 12, c.height + 8); } catch { /* no frame yet */ }
}
function ambScroll() {
  const a = $("#amb"), c = $("#content"); if (!a || !c || a.hidden) return;
  a.style.transform = a.dataset.view === "foryou" ? `translateY(${-c.scrollTop}px)` : "";
}
$("#content")?.addEventListener("scroll", ambScroll, { passive: true });
function ambGlow() {
  const v = $("#rv-v"), c = $("#amb-glow"); if (!v || !c || !v.videoWidth || !hlShowing()) return;
  ambBlur(c, v);
}
for (const ev of ["seeked", "playing"]) $("#rv-v")?.addEventListener(ev, ambGlow);
// a still of the scene first (its best moment); click it — or a moment, or P —
// to play its peak moments, best first, hopping every 12 s (muted until M)
function tdPlay(x) {
  tdStopVideo();
  const ms = (x.moments || []).slice().sort((a, b) => (b.score || 0) - (a.score || 0));
  td.moments = ms.length ? ms.map((m) => m.t) : [0];
  td.streams = ms.map((m) => m.stream);          // each moment's own stream (works when Stash transcodes)
  td.mi = 0;
  td.still = ms[0] && ms[0].thumb ? ms[0].thumb : `/api/scene/${encodeURIComponent(x.scene_id)}/cover`;
  const cover = `/api/scene/${encodeURIComponent(x.scene_id)}/cover`;
  const st = $("#td-still");
  st.hidden = false;
  st.innerHTML = `<img class="td-still-img" src="${td.still}" alt="" onerror="if(!this.dataset.f){this.dataset.f=1;this.src='${cover}'}" />
    <div class="td-play"><span>▶</span>Play its peak moments</div>
    ${ms.length > 1 ? `<div class="td-thumbs">${ms.map((m, i) => `<img data-i="${i}" src="${m.thumb}" title="${fmt(m.t)}" alt="" onerror="this.remove()" />`).join("")}</div>` : ""}`;
  st.onclick = (e) => { const t = e.target.closest(".td-thumbs img"); tdStart(t ? +t.dataset.i : 0); };
  ambStill(st.querySelector(".td-still-img"));
  $("#td-dots").innerHTML = "";
}
function tdStart(i = 0) {
  const x = td.queue[0]; if (!x) return;
  td.mi = Math.max(0, Math.min(i, td.moments.length - 1));
  $("#td-still").hidden = true;
  const v = $("#td-video");
  v.hidden = false; v.poster = td.still || "";
  tdPicture(true);
  v.dataset.vr = x.vr ? "1" : x.vr === false ? "0" : "";
  $("#td-dots").innerHTML = td.moments.length > 1 ? td.moments.map((_, k) => `<i data-i="${k}" class="${k === td.mi ? "on" : ""}"></i>`).join("") : "";
  $("#td-dots").querySelectorAll("i").forEach((d) => d.onclick = () => tdJump(+d.dataset.i - td.mi));
  tdLoadMoment();
  clearInterval(td.hop);
  td.hop = setInterval(() => { if (!v.paused) tdJump(1); }, 12000);
}
// load one moment and play it. Direct play serves the whole file (seek to the
// moment); a transcode serves a stream that starts AT the moment (play from 0) —
// told apart by its length, as the megaboard does.
function tdLoadMoment() {
  const x = td.queue[0]; if (!x) return;
  const v = $("#td-video"), t = td.moments[td.mi] || 0;
  const url = td.streams[td.mi] || x.stream;
  $("#td-spin").hidden = false; $("#td-spin").textContent = "loading…";
  v.onplaying = () => { $("#td-spin").hidden = true; };
  v.onwaiting = () => { $("#td-spin").hidden = false; };
  v.onerror = () => {
    $("#td-spin").hidden = false;
    $("#td-spin").innerHTML = 'Couldn\'t play this here — <a href="#" id="td-openrv">open in Review</a>';
    $("#td-openrv")?.addEventListener("click", (e) => { e.preventDefault(); $("#td-open")?.click(); });
  };
  v.onloadedmetadata = () => {
    const full = x.duration ? v.duration >= 0.9 * x.duration : !isFinite(v.duration) ? false : v.duration > t + 30;
    if (full && t) { try { v.currentTime = t; } catch { /* not seekable: plays from the start */ } }
    v.play().catch(() => {});
  };
  v.preload = "auto";
  v.src = url;
  v.load();
  v.play().catch(() => {});        // the click is the user gesture; loading starts now
  $("#td-dots").querySelectorAll("i").forEach((d, k) => d.classList.toggle("on", k === td.mi));
}
function tdJump(step) {
  if (!td.moments.length) return;
  if ($("#td-video").hidden) return tdStart(Math.max(0, step > 0 ? 0 : td.moments.length - 1));
  td.mi = (td.mi + step + td.moments.length) % td.moments.length;
  tdLoadMoment();
}
const TD_KEEPABLE = new Set(["saved", "reject", "drain", "promote", "second", "trim"]);
async function tdAnswer(grade, keep = false) {
  const x = td.queue[0]; if (!x || (!grade && !keep)) return;
  if (keep && !TD_KEEPABLE.has(x.job)) return;
  if (td.saving) return; td.saving = true;             // a second press while this one saves isn't about the next scene
  try { if (keep) await keepAsIs(x.scene_id, "U"); else await applyGrade(x.scene_id, grade, "U"); }
  catch (e) { return toast(e.message, true); }
  finally { td.saving = false; }
  td.queue = td.queue.filter((q) => q.scene_id !== x.scene_id); td.answered.push(x); td.sinceTeach++;
  if (td.progress && !td.job) td.progress.done++;
  if (td.job) td.remaining = Math.max(0, (td.remaining || 1) - 1);
  api(`/api/today/done?scene_id=${encodeURIComponent(x.scene_id)}`, { method: "POST" }).catch(() => {});
  tdShow();
  if (td.queue.length < 2) tdLoad({ keep: true });
}
async function tdSkip() {
  if (td.saving) return;
  const x = td.queue.shift(); if (!x) return;
  await api(`/api/today/skip?scene_id=${encodeURIComponent(x.scene_id)}`, { method: "POST" }).catch(() => {});
  if (td.queue.length < 2) await tdLoad({ keep: true });
  if (td.queue[0] && td.queue[0].scene_id === x.scene_id && td.queue.length > 1) td.queue.push(td.queue.shift());
  tdShow();
}
async function tdUndo() {
  const x = td.answered.pop(); if (!x) return toast("nothing to undo");
  const fresh = await undoGrade(); if (!fresh) { td.answered.push(x); return; }
  await api(`/api/today/done?scene_id=${encodeURIComponent(x.scene_id)}&undo=true`, { method: "POST" }).catch(() => {});
  td.queue.unshift({ ...x, ...fresh });
  if (td.progress && !td.job) td.progress.done = Math.max(0, td.progress.done - 1);
  td.sinceTeach = Math.max(0, td.sinceTeach - 1);
  tdShow();
}
function tdShowDone() {
  tdStopVideo();
  const p = td.progress || {};
  $("#td-body").innerHTML = td.job
    ? `<div class="td-done"><h2>Nothing left here 🎉</h2><p class="dim">That list is clear.</p>
        <button class="btn pri" id="td-back">← Back to today</button></div>`
    : `<div class="td-done"><h2>Done for today 🎉</h2><p class="dim">${p.done || 0} decisions made. Your library thanks you.</p>
        <button class="btn pri" id="td-more">Keep going →</button></div>`;
  $("#td-back")?.addEventListener("click", () => { td.job = null; td.queue = []; tdLoad(); });
  $("#td-more")?.addEventListener("click", () => tdLoad({ more: true }));
}
// "teach Peaks": the frame the taste model is least sure about
async function tdShowTeach() {
  tdStopVideo();
  $("#td-job").textContent = "Teach Peaks";
  let d; try { d = await api("/api/foryou/next?" + new URLSearchParams(pparam())); } catch { d = null; }
  td.teach = d && d.item;
  if (!td.teach) { td.sinceTeach = 0; return tdShow(); }
  $("#td-still").hidden = true;
  const t = $("#td-teach"); t.hidden = false;
  t.innerHTML = `<img src="${td.teach.thumb}" alt="" />`;
  tdPicture(true);
  $("#td-dots").innerHTML = "";
  $("#td-body").innerHTML = `<div class="td-q">Quick one: is this your kind of moment?</div>
    <div class="td-why"><span>Peaks is least sure about moments like this — one tap teaches it.</span>
      <span class="faint">${esc(td.teach.title || "")} · ${fmt(td.teach.time)}</span></div>
    <div class="td-actions" style="margin-top:14px"><button class="btn pri" id="td-love">👍 Love <kbd>↑</kbd></button>
      <button class="btn" id="td-pass">👎 Pass <kbd>↓</kbd></button><button class="btn ghost" id="td-tskip">Not now</button></div>
    <div class="td-keys">↑ love · ↓ pass · S not now</div>`;
  $("#td-love").onclick = () => tdTeach(1); $("#td-pass").onclick = () => tdTeach(0);
  $("#td-tskip").onclick = () => { td.sinceTeach = 0; tdShow(); };
}
async function tdTeach(label) {
  const h = td.teach; if (!h) return;
  try {
    await api("/api/label?" + new URLSearchParams(pparam({ key: h.key, t: (+h.time).toFixed(2), label,
      ...(h.scene_id ? { scene_id: h.scene_id } : {}) })), { method: "POST" });
    toast(label ? "👍 noted — more like that" : "👎 noted — less like that");
  } catch (e) { toast(e.message, true); }
  td.teach = null; td.sinceTeach = 0; tdShow();
}
// the to-do board: every job with its count; upkeep opens the right screen
function tdBoard() {
  const b = td.board; if (!b) return;
  const j = b.jobs || {}, n = (x) => (x ?? 0).toLocaleString();
  const card = (grp, key, label, count, desc, act) => `<div class="td-card ${td.job === key ? "on" : ""} ${count ? "" : "zero"}" data-act="${act}" data-key="${key}">
      <span class="g">${grp}</span><span class="n">${n(count)}</span><span class="l">${esc(label)}</span><span class="d">${desc}</span></div>`;
  $("#td-board").innerHTML = [
    card("Confirm", "saved", "Saved → Légendaire", j.saved, "you saved moments in these", "job"),
    card("Confirm", "reject", "Suggested to let go", j.reject, "passed over or among your weakest", "job"),
    card("Grade", "new", "New scenes", j.new, `${n(b.likely)} look like keepers`, "job"),
    ...(b.settle != null ? [card("Settle", "settle", "Settle the library", b.settle, "your grades Peaks questions", "view")] : []),
    ...(DRAINING.size ? [card("Second opinion", "drain", `Drain ${[...DRAINING].map((t) => TIER_NAMES[t]).join(" + ")}`, j.drain, "left to re-grade before it retires", "job")] : []),
    card("Second opinion", "promote", "Promotion candidates", j.promote, "Peaks rates them above your grade", "job"),
    card("Second opinion", "second", "Second look", j.second, "Peaks rates them below your grade", "job"),
    card("Second opinion", "anomaly", "Anomalies", j.anomaly, "5★ with an unusual O-count", "job"),
    card("Trim", "trim", "No saved moments", j.trim, "past 30 days, nothing saved", "job"),
    card("Upkeep", "dupes", "Duplicates", b.dupes, b.dupes == null ? "not checked yet — open to scan" : "groups to resolve", "dupes"),
    card("Upkeep", "rejected", "Rejected, awaiting delete", b.rejected.count, b.rejected.bytes ? `free ${fmtBytes(b.rejected.bytes)}` : "nothing to free", "rejected"),
    card("Upkeep", "conflict", "Tag conflicts", b.conflicts, "tier tags your renamer can't act on", "view"),
    card("Upkeep", "quality", "Quality check", b.quality, "below the quality you usually keep", "view"),
    card("Upkeep", "orphans", "Orphans", b.orphans, "no performer yet — Peaks suggests who", "view"),
    ...(b.upgrades != null ? [card("Upkeep", "upgrades", "Upgrades found", b.upgrades, "better copies of your keepers — grab or skip", "upgrades")] : []),
    card("Teach", "teach", "Teach Peaks", 1, "a quick 👍/👎 on what it's unsure of", "teach"),
  ].join("");
}
$("#td-board")?.addEventListener("click", (e) => {
  const c = e.target.closest(".td-card"); if (!c) return;
  const { act, key } = c.dataset;
  if (act === "job") { td.job = td.job === key ? null : key; td.queue = []; tdLoad(); window.scrollTo(0, 0); $("#content")?.scrollTo(0, 0); }
  else if (act === "dupes") go("dupes");
  else if (act === "upgrades") go("upgrades");
  else if (act === "rejected") { cat.view = ""; cat.tier = "rejected"; go("catalogue"); openCatalogue(); }
  else if (act === "view") { cat.view = key; cat.tier = ""; go("catalogue"); openCatalogue(); }
  else if (act === "teach") { td.sinceTeach = TD_TEACH_EVERY; tdShow(); }
});
$("#td-sound")?.addEventListener("click", () => {
  const v = $("#td-video"); v.muted = !v.muted; $("#td-sound").textContent = v.muted ? "🔇" : "🔊";
});
document.addEventListener("keydown", (e) => {
  if (!$("#foryou")?.classList.contains("active") || !$("#viewer").hidden || !$("#cmdk").hidden) return;
  if (e.target.closest("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase(), v = $("#td-video");
  if (e.repeat && !k.startsWith("arrow")) return;      // a key held down answers once
  if (td.teach && !$("#td-teach").hidden) {
    if (k === "arrowup") { e.preventDefault(); tdTeach(1); }
    else if (k === "arrowdown") { e.preventDefault(); tdTeach(0); }
    else if (k === "s") { e.preventDefault(); td.teach = null; td.sinceTeach = 0; tdShow(); }
    return;
  }
  const x = td.queue[0];
  if (gradeKey(k)) { e.preventDefault(); tdAnswer(RV_GRADES[+k - 1][0]); }
  else if (k === "n") { e.preventDefault(); tdAnswer(NO_LEARN); }
  else if (k === "enter" && x && x.pick) { e.preventDefault(); tdAnswer(x.pick); }
  else if (k === "s") { e.preventDefault(); tdSkip(); }
  else if (k === "u") { e.preventDefault(); tdUndo(); }
  else if (k === "0") { e.preventDefault(); tdAnswer(null, true); }
  else if (k === "p") { e.preventDefault(); if (v.hidden) tdStart(0); else { tdStopVideo(); if (td.queue[0]) tdPlay(td.queue[0]); } }
  else if (k === " ") { e.preventDefault(); if (v.hidden) tdStart(0); else if (v.paused) v.play().catch(() => {}); else v.pause(); }
  else if (k === "m") { e.preventDefault(); $("#td-sound").click(); }
  else if (k === "arrowright") { e.preventDefault(); tdJump(1); }
  else if (k === "arrowleft") { e.preventDefault(); tdJump(-1); }
});
$("#btn-foryou-rebuild")?.addEventListener("click", () => {
  loadForYou(true); loadTasteBands(); loadLabelCounts();
  tasteVisualCollapse?.reloadIfOpen(); tasteLabelsCollapse?.reloadIfOpen();
});
$("#foryou-recent")?.addEventListener("change", () => { loadForYou(false); tasteVisualCollapse?.reloadIfOpen(); });
// the For You megaboard pulls its own big, varied pool from /api/foryou/board
// (endless, non-repeating). Carry the shared taste floor (set on the Statistics
// tab or the board itself) so it opens as selective as you set it.
$("#btn-foryou-board")?.addEventListener("click", () => {
  const floor = readFloor();
  window.open("/megaboard/?src=foryou" + (floor ? "&min_score=" + floor : "")
    + (PROFILE.isDefault() ? "" : "&profile=" + encodeURIComponent(PROFILE.name)), "_blank");
});
$("#btn-foryou-radio")?.addEventListener("click", () => startRadio());
$("#wg-radio")?.addEventListener("click", () => startRadio());
$("#btn-del-rejects")?.addEventListener("click", () => openDeleteDialog(null));   // its own preview + confirm

// --- Taste Picker: a random-frame collage you tap to build your taste --------
let pickItems = [], selectedPicks = new Set();
const pickId = (it) => `${it.key}@${it.time}`;

function refreshPickAdd() {
  const btn = $("#btn-pick-add");
  if (!btn) return;
  const n = selectedPicks.size;
  btn.disabled = n === 0;
  btn.textContent = n ? `＋ Add ${n} to my taste` : "＋ Add to my taste";
}

function renderPicks() {
  const grid = $("#pick-grid");
  grid.innerHTML = "";
  pickItems.forEach((it, i) => {
    const id = pickId(it);
    const tile = document.createElement("div");
    tile.className = "pick-tile" + (selectedPicks.has(id) ? " selected" : "");
    tile.innerHTML = `<img data-lsrc="${it.thumb}" alt="" onerror="this.style.opacity=.15" />
      <span class="pick-t">${fmt(it.time)}</span>
      <button class="pick-play" title="Preview">▶</button>`;
    tile.addEventListener("click", (e) => {
      if (e.target.closest(".pick-play")) { openViewer(it); return; }
      if (selectedPicks.has(id)) selectedPicks.delete(id); else selectedPicks.add(id);
      tile.classList.toggle("selected");
      refreshPickAdd();
    });
    grid.appendChild(tile);
  });
}

async function loadPicks() {
  const grid = $("#pick-grid");
  if (!grid) return;
  selectedPicks.clear(); refreshPickAdd();
  grid.innerHTML = `<div class="dim" style="padding:8px">Shuffling frames…</div>`;
  try {
    const d = await api("/api/foryou/sample?count=10");
    pickItems = d.items || [];
    if (!pickItems.length) { grid.innerHTML = `<div class="dim" style="padding:8px">Embed some scenes first, then shuffle.</div>`; return; }
    renderPicks();
  } catch (e) { grid.innerHTML = `<div class="dim" style="padding:8px">${esc(e.message)}</div>`; }
}

async function addPicks() {
  const chosen = pickItems.filter((it) => selectedPicks.has(pickId(it)));
  if (!chosen.length) return;
  const btn = $("#btn-pick-add"); btn.disabled = true;
  try {
    // sequential, not Promise.all: each /api/label reloads+saves the label file,
    // so concurrent posts would clobber each other (lost updates).
    let c = null, trained = false;
    for (const it of chosen) {
      c = await api("/api/label?" + new URLSearchParams(pparam({
        key: it.key, t: (+it.time).toFixed(2), label: 1,
        ...(it.scene_id ? { scene_id: it.scene_id } : {}),
      })), { method: "POST" });
      trained = trained || !!(c && c.autotrain);
    }
    updateTasteUI(c);
    $("#pick-status").textContent = `+${chosen.length} added · ${c.positive}👍` + (trained ? " · training…" : "");
    if (trained) setTimeout(() => { loadForYou(false); loadTasteVisual(); }, 4000);
  } catch (e) { toast(e.message, true); }
  loadPicks();   // fresh collage
}
$("#btn-pick-shuffle")?.addEventListener("click", () => loadPicks());
$("#btn-pick-add")?.addEventListener("click", () => addPicks());

// --- Taste Radio lives in Highlights now (source "Radio" + Auto) ------------------------
function startRadio() {
  hl.source = "radio"; lsSet("peaks.hl.source", "radio");
  hlAutoSet(true);
  hl.items = null; hl.stack = [];
  if (hlShowing()) return hlLoad();
  go("highlights");
}
$("#btn-swipe-yes")?.addEventListener("click", () => swipeRate(1));
$("#btn-swipe-no")?.addEventListener("click", () => swipeRate(0));
$("#btn-swipe-skip")?.addEventListener("click", () => loadNextSwipe());
$("#btn-swipe-train")?.addEventListener("click", async () => {
  const btn = $("#btn-swipe-train"); btn.disabled = true;
  try {
    const s = await api("/api/train?" + new URLSearchParams(pparam()), { method: "POST" });
    toast(trainSummary(s)); loadTasteQuality();
    loadNextSwipe();
  } catch (e) { toast(e.message, true); }
  btn.disabled = false;
});
// delete / undo learned taste
document.querySelectorAll("#taste-manage [data-del]").forEach((b) =>
  b.addEventListener("click", async () => {
    const v = b.dataset.del, isAll = v === "all", purge = b.dataset.purge === "1";
    const msg = purge
      ? "FULL RESET — permanently delete your ENTIRE taste profile (every 👍/👎 rating and the trained model) AND every ⭐ apex marker saved in Stash?\n\nThis deletes your curated favourites from Stash itself and CANNOT be undone."
      : isAll
      ? "Permanently delete your ENTIRE taste profile — every 👍/👎 rating and the trained model?\n\nThis cannot be undone. (Your saved moments in Stash are kept.)"
      : `Delete all ratings from the ${b.textContent.replace("Undo last ", "last ")} and retrain on what's left?`;
    if (!confirm(msg)) return;
    b.disabled = true;
    try {
      const params = pparam(isAll ? (purge ? { purge_apexes: 1 } : {}) : { within_minutes: v });
      const r = await api("/api/taste/delete?" + new URLSearchParams(params), { method: "POST" });
      const tail = r.retrained ? " · retrained" : r.model_deleted ? " · taste model cleared" : "";
      const apexTail = r.apex_error
        ? " · ⚠ apex delete failed"
        : (typeof r.apexes_removed === "number" ? ` · ${r.apexes_removed} apex marker${r.apexes_removed === 1 ? "" : "s"} deleted` : "");
      toast(`Deleted ${r.removed} rating${r.removed === 1 ? "" : "s"}${tail}${apexTail}`, !!r.apex_error);
      $("#taste-manage-status").textContent = `${r.positive}👍 / ${r.negative}👎 left`;
      updateTasteUI({ positive: r.positive, negative: r.negative });
      loadNextSwipe(); loadForYou(true); loadTasteVisual();
    } catch (e) { toast(e.message, true); }
    b.disabled = false;
  })
);
// keyboard shortcuts while the For You tab is the active view
document.addEventListener("keydown", (e) => {
  if (!$("#viewer").hidden) return;                       // viewer owns keys when open
  const teachOpen = $("#taste")?.classList.contains("active") && !$("#swipe-panel").hidden;
  if (!teachOpen) return;                                  // (For You has its own keys now)
  if (!$("#cmdk").hidden || e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  if (e.key === "ArrowRight") { e.preventDefault(); swipeRate(1); }   // → = 👍 love
  else if (e.key === "ArrowLeft") { e.preventDefault(); swipeRate(0); }  // ← = 👎 pass
  else if (e.key === "ArrowDown") { e.preventDefault(); loadNextSwipe(); }
});

// --- Experimental: taste coverage / validation -----------------------------
let expData = null;
function updateExpFloorLabel() {
  const v = +$("#exp-floor").value;
  $("#exp-floor-val").innerHTML = v > 0 ? esc(W.floorWord(v, SCALE && SCALE.moment)) + fig(Math.round(v * 100) + "%") : "off";
}
async function openExperimental() {
  const body = $("#exp-body");
  const f = readFloor();
  if (f != null && isFinite(f)) $("#exp-floor").value = Math.min(Math.max(f, 0), 0.95);
  updateExpFloorLabel();
  body.innerHTML = '<p class="dim">Analyzing your taste coverage…</p>';
  $("#exp-status").textContent = "";
  try {
    SCALE = (await W.tasteScale()) || SCALE;
    expData = await api("/api/experimental/taste" + (PROFILE.isDefault() ? "" : `?profile=${encodeURIComponent(PROFILE.name)}`));
  } catch (e) { body.innerHTML = `<p class="dim">${esc(e.message)}</p>`; return; }
  renderExperimental();
}
function expCoverageAt(floor) {
  if (floor <= 0) return expData.scenes;
  let covered = expData.scenes;
  for (const p of (expData.coverage_curve || [])) if (p.floor <= floor) covered = p.covered;
  return covered;
}
function renderExpHealth() {
  const h = expData.health || {};
  const cards = [
    ["Embedded scenes", h.embedded_scenes ?? "—"],
    ["Library total", h.library_total ?? "—"],
    ["Not yet embedded", h.pending ?? "—"],
    ["Failed scenes", h.failed ?? 0],
    ["Taste examples", h.taste_examples ?? 0],
    ["Ratings 👍 / 👎", `${h.taste_positive ?? "—"} / ${h.taste_negative ?? "—"}`],
    ["Scorer", h.scorer || "—"],
    ["Text search (CLIP)", h.has_clip ? "yes" : "no"],
  ];
  const warn = [
    (h.taste_examples != null && h.taste_examples < 25) ? `⚠ Your taste is built from only ${h.taste_examples} example(s) — it will naturally miss most of the library until you rate more.` : "",
    h.pending ? `⚠ ${h.pending} scene(s) aren't embedded yet, so they can't be scored.` : "",
    h.failed ? `⚠ ${h.failed} scene(s) failed to embed (see Settings → Failed scenes).` : "",
  ].filter(Boolean).join(" ");
  return `<div class="panel"><h3 class="exp-h">Pipeline health</h3>
    <div class="cards">${cards.map(([k, v]) => `<div class="card"><div class="k">${k}</div><div class="v">${esc(String(v))}</div></div>`).join("")}</div>
    ${warn ? `<p class="dim" style="margin-top:8px">${warn}</p>` : ""}</div>`;
}
function renderExperimental() {
  const body = $("#exp-body");
  if (!expData || !expData.ready) {
    body.innerHTML = `<div class="panel"><p class="dim">${esc(expData?.reason || "Not ready.")}</p></div>` + renderExpHealth();
    return;
  }
  const floor = +$("#exp-floor").value;
  const total = expData.scenes || 0;
  const covered = expCoverageAt(floor);
  const uncovered = total - covered;
  const pct = total ? Math.round((uncovered / total) * 100) : 0;
  const floorTxt = floor > 0 ? Math.round(floor * 100) + "%" : "0%";
  const floorWords = W.floorWord(floor, SCALE && SCALE.moment).toLowerCase();
  const headline = floor > 0
    ? `${esc(cap(W.share(total ? covered / total : 0)))} of your scenes <span class="dim">have a moment that's ${esc(floorWords)}${fig(`${covered.toLocaleString()} of ${total.toLocaleString()} · ${100 - pct}% · ≥ ${floorTxt}`)}</span>`
    : `Every scene counts <span class="dim">— raise the taste floor to see how much of your library clears it</span>`;
  const coverage = `<div class="panel">
    <div class="exp-big">${headline}</div>
    <div class="dim">${covered.toLocaleString()} scene(s) are covered by your taste at this floor${fig(`scores span ${Math.round(expData.score_range[0] * 100)}%–${Math.round(expData.score_range[1] * 100)}%`)}.</div></div>`;

  const dist = expData.distribution || [];
  const dmax = Math.max(1, ...dist.map((b) => b.n));
  const histBars = dist.map((b) => {
    const hh = Math.round((b.n / dmax) * 100);
    const bw = W.sceneBand(b.lo, SCALE && SCALE.scene);
    return `<div class="exp-bar ${b.lo >= floor ? "" : "below"}" style="height:${hh}%" title="${bw ? bw[1] + " · " : ""}${Math.round(b.lo * 100)}%+ · ${b.n} scene(s)"></div>`;
  }).join("");
  const histogram = `<div class="panel"><h3 class="exp-h">Per-scene best-score distribution</h3>
    <div class="exp-hist">${histBars}</div><div class="exp-axis"><span>0%</span><span>100%</span></div>
    <p class="dim">Each scene's single best moment. Grey bars (left of the floor) are the uncovered scenes.</p></div>`;

  const curve = expData.coverage_curve || [];
  const curveBars = curve.map((p) => {
    const hh = total ? Math.round((p.covered / total) * 100) : 0;
    return `<div class="exp-bar" style="height:${hh}%" title="floor ${W.floorWord(p.floor, SCALE && SCALE.moment)} (${Math.round(p.floor * 100)}%) · ${W.share(hh / 100)} covered (${p.covered.toLocaleString()} · ${hh}%)"></div>`;
  }).join("");
  const curvePanel = `<div class="panel"><h3 class="exp-h">Coverage vs. floor</h3>
    <div class="exp-hist">${curveBars}</div><div class="exp-axis"><span>floor 5%</span><span>95%</span></div>
    <p class="dim">How much of the library stays covered as the floor rises — the knee is a sensible floor.</p></div>`;

  const de = expData.density || {};
  const density = `<div class="panel"><h3 class="exp-h">Sampling density</h3>
    <p class="dim">Moments sampled per scene — typically ${de.median}${fig(`min ${de.min} · max ${de.max}`)}. ${de.sparse_scenes ? `⚠ ${de.sparse_scenes} scene(s) have fewer than 4 sampled moments (few chances to score — a denser embed interval would help).` : "Every scene has a healthy number of sampled moments."}</p></div>`;

  const w = expData.wall || [];
  const tiles = w.map((it) => `<div class="exp-tile" data-stream="${esc(it.stream || "")}" data-key="${esc(it.key)}" data-t="${it.t}" data-sid="${esc(String(it.scene_id))}">
      <img data-lsrc="${it.thumb}" onerror="this.style.display='none'" />
      <span class="exp-score">${W.sceneHTML(it.score, W.sceneBand(it.score, SCALE && SCALE.scene))}</span></div>`).join("");
  const wall = w.length ? `<div class="panel"><h3 class="exp-h">Least on-taste scenes <span class="dim">(their own best moment)</span></h3>
    <p class="dim">The ${w.length} scenes your taste scores lowest. Do they genuinely look "not you"? If good scenes are here, your taste needs more examples — not a bug. Click a still to play it.</p>
    <div class="exp-wall">${tiles}</div></div>` : "";

  body.innerHTML = coverage + renderExpHealth() + histogram + curvePanel + density + wall;
  body.querySelectorAll(".exp-tile").forEach((el) => el.addEventListener("click", () => {
    const hit = { stream: el.dataset.stream, time: +el.dataset.t, scene_id: el.dataset.sid, key: el.dataset.key, score: 0 };
    if (hit.stream) openViewer(hit);
  }));
}
$("#exp-floor")?.addEventListener("input", () => { updateExpFloorLabel(); if (expData && expData.ready) renderExperimental(); });
$("#exp-floor")?.addEventListener("change", () => writeFloor(+$("#exp-floor").value));
$("#btn-exp-refresh")?.addEventListener("click", () => openExperimental());

// --- Catalogue: grade & filter the library with your tiers -------------------
const CAT_PAGE = 60;
const CAT_CHIPS = ["unreviewed", "anomaly", "exceptionnelle", "legendaire", "merveilleuse", "rejected"];
const cat = { tier: "unreviewed", view: "", items: [], total: 0, counts: {}, views: {}, model: null,
              focus: 0, loaded: false, busy: false, sel: new Set(), anchor: null, bulkBusy: false,
              isNew: false, sortTouched: false, sortDir: "" };
const CAT_VIEWS = [
  ["teach", "Teach Peaks", "Ungraded scenes whose grade would teach Peaks the most — the ones it's torn on, or knows least about (a new studio or performer) — flat and VR taking turns. A few dozen from here sharpen the suggestions more than many in any other order."],
  ["settle", "Settle the library", "Graded scenes only: every grade Peaks' honest verdict disagrees with (surest first — keep yours or re-grade), and the scenes left in a retiring tier to place. Answer in Review."],
  ["likely", "Likely keepers", "Unreviewed scenes that look most like your best tiers"],
  ["quality", "Quality check", "Unreviewed scenes below the quality of everything you've tiered — quick reject candidates"],
  ["drain", "Drain", "Every scene left in a tier being retired, with the tier it looks most like"],
  ["promote", "Promotion candidates", "Exceptionnelle scenes the model rates Légendaire, most likely first"],
  ["second", "Second look", "Légendaire/Exceptionnelle scenes the model rates below their grade"],
  ["anomaly", "Anomaly suggestions", "5★ scenes with an O-count outside your scheme, with a suggested tier"],
  ["conflict", "Tag conflicts", "Scenes carrying two tier tags, or a tier tag that disagrees with their grade — the renamer can't file these. Re-grade to fix."],
  ["saved", "Saved → Légendaire", "Scenes you've saved moments in that aren't Légendaire yet — most saves first. One click grades them all."],
  ["trim", "No saved moments", "Scenes past their grace period with no saved moments, weakest best moment first — trim candidates. Légendaire, Merveilleuse and rejects are left out."],
  ["orphans", "Orphans", "Scenes with no performer (or only junk ones like “upscale”) — keepers first. Peaks suggests who it might be from the scenes you've credited; nothing is written until you click."],
  ["passed", "Passed over", "Scenes the megaboard keeps showing you that you never save, 👍, explore, pin or enlarge — most-shown first. Légendaire, Merveilleuse, rejects and new scenes are left out."],
];
const MODEL_FREE_VIEWS = new Set(["quality", "anomaly", "conflict", "saved", "trim", "passed", "orphans"]);
const className = (c) => TIER_NAMES[c === "reject" ? "rejected" : c] || c;

// --- Catalogue filters: chips under the search box ---------------------------------
// One object holds every filter; the API query, the URL (#/catalogue?…), saved
// views and the chip bar all read and write it through cfParams / cfFromParams.
const CF_EMPTY = () => ({ performers: [], perfMode: "all", studios: [], tags: [], tagsNot: [], vr: "",
  saves: "", organized: "", released: ["", ""], added: ["", ""], length: ["", ""], size: ["", ""],
  minO: "", performer: "", pic: "", picMin: "", concepts: [], conceptsNot: [], conceptMode: "all" });
cat.f = CF_EMPTY();
const CF_TYPES = [
  ["performers", "Performer", "Scenes with a performer — add several for scenes with all of them (or any)"],
  ["studios", "Studio", "From a studio — add several for any of them"],
  ["tags", "Tag", "Scenes with a tag — add several for all of them"],
  ["tagsNot", "Without tag", "Leave out scenes with a tag"],
  ["vr", "VR / flat", "VR scenes (a VR tag, a side-by-side frame or a /vr/ folder), or only flat ones"],
  ["saves", "Saved moments", "Scenes you've saved a moment in — or none yet"],
  ["released", "Released", "Release date between…"],
  ["added", "Added", "Added to Stash between…"],
  ["length", "Length", "Running time in minutes"],
  ["size", "File size", "File size in GB"],
  ["minO", "O-count", "At least this many Os"],
  ["organized", "Organised", "Marked organised in Stash — or not"],
  ["pic", "Picture", "Picture quality: below your line, upscaled, not measured yet, or a minimum score"],
  ["concepts", "Concept", "Scenes that have one of your own concepts: add several for scenes with all of them (or any)"],
  ["conceptsNot", "Without concept", "Leave out scenes that have one of your concepts"],
];
const CF_LISTS = new Set(["performer_ids", "pnames", "studios", "tags", "tags_not", "concepts", "concepts_not"]);
const cfArr = (x) => (x == null || x === "" ? [] : Array.isArray(x) ? x : [x]);
// --- concepts: your own words, learned from a few marks (Concepts) ------------------------
let cxList = [];
const cxTrained = () => cxList.filter((c) => c.trained && !c.off);      // the ones to sort and filter by: not those you turned off
const cxFull = (c) => c.name + (c.vr ? " (VR)" : "");
function cxName(slug) { const c = cxList.find((x) => x.slug === slug); return c ? cxFull(c) : slug; }
async function loadConcepts(render = false) {
  try { cxList = await api("/api/concepts"); } catch { if (!cxList.length && curView === "concepts") setTimeout(() => { if (!cxList.length && curView === "concepts") loadConcepts(render); }, 5000); return; }
  // "Most <concept> first" in the Catalogue's sort
  const sel = $("#cat-sort");
  if (sel) {
    const cur = sel.value;
    sel.querySelectorAll("option[data-cx]").forEach((o) => o.remove());
    for (const c of cxTrained()) sel.insertAdjacentHTML("beforeend", `<option data-cx value="concept:${esc(c.slug)}">Most ${CX_ICON[c.kind] || ""}“${esc(cxFull(c))}”</option>`);
    if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
  }
  const ps = $("#perf-sort");                            // and in the Performers page's
  if (ps) { const cur = ps.value; ps.querySelectorAll("option[data-cx]").forEach((o) => o.remove());
    for (const c of cxList) if (c.trained && !c.off && !c.vr && (c.kind || "visual") === "visual") ps.insertAdjacentHTML("beforeend", `<option data-cx value="cx:${esc(c.slug)}">Most “${esc(c.name)}”</option>`);
    if ([...ps.options].some((o) => o.value === cur)) ps.value = cur; }
  cxBkRoom();
  if (render) renderConcepts();
  fdTop(); fdBar();
}
loadConcepts();
const CX_ICON = { sound: "🔊 ", motion: "〰 " };
// a frame's picture, sharp at the width it's shown
const cxPic = (x, w) => `${x.thumb}&size=${w * Math.min(devicePixelRatio || 1, 3) > 960 ? 1280 : 960}`;
// Frames that fill the space there is, without scrolling: how many across and down.
// `n`: these frames, whatever happens; else between `least` and `most` of them.
const CX_GAP = 12;
function cxFit(W, H, { n = 0, least = 1, most = 24, wide = 0 } = {}) {
  let best = null;
  const want = wide || (innerWidth > 800 ? Math.max(420, W / 4) : W);
  for (let c = 1; c <= 8; c++) for (let r = 1; r <= 8; r++) {
    const k = c * r;
    if (n ? r !== Math.ceil(n / c) || c > n : k < least || k > most) continue;
    const w = Math.floor(Math.min(1200, (W - CX_GAP * (c - 1)) / c, ((H - CX_GAP * (r - 1)) / r) * 16 / 9));
    if (w < 40) continue;
    const s = ((n || k) * w * w) * Math.exp(-0.4 * Math.abs(Math.log(w / want)));      // fill the space, with pictures you can read
    if (!best || s > best.s) best = { s, c, w, n: n || k };
  }
  return best || { c: 2, w: Math.max(120, Math.floor((W - CX_GAP) / 2)), n: n || least };
}
// the room a grid has: the window, less all that's above and below it in its panel
function cxRoom(grid, panel, spare, top = null) {
  const sc = cxScroller(), g = grid.getBoundingClientRect(), p = panel.getBoundingClientRect();
  const above = top ?? g.top - sc.getBoundingClientRect().top + sc.scrollTop;
  return [grid.clientWidth, sc.clientHeight - above - (p.bottom - g.bottom) - spare];
}
function cxLay(grid, f) { grid.classList.add("fit"); grid.style.gridTemplateColumns = `repeat(${f.c}, ${f.w}px)`; }
// flat and VR scenes look nothing alike, so each has its own concepts: the page shows one side at a time
let cxVr = (() => { try { return localStorage.getItem("peaks.cxSide") === "vr"; } catch { return false; } })();
function cxSetSide(vr, load = true) {
  if (vr !== cxVr) {
    cxVr = vr; try { localStorage.setItem("peaks.cxSide", vr ? "vr" : "flat"); } catch { /* private window */ }
    $("#cx-rand").hidden = true; cxR.name = ""; cg.d = null; cg.wall = cg.back = null; cg.round = null; cg.no.clear(); cg.name = "";
    if (load) { renderConcepts(); if (cgOpen()) cgLoad(); }
  }
  document.querySelectorAll("#cx-side [data-side]").forEach((x) => { const on = (x.dataset.side === "vr") === cxVr; x.classList.toggle("on", on); x.setAttribute("aria-pressed", on); });
}
$("#cx-side")?.addEventListener("click", (e) => { const s = e.target.closest("[data-side]"); if (s) cxSetSide(s.dataset.side === "vr"); });
$("#cx-side")?.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); e.target.closest("[data-side]")?.click(); } });
const cxTag = (c) => (c.vr ? ' <span class="cx-vr">VR</span>' : "") + (c.off ? ' <span class="cx-off">Off</span>' : "");
const cxVisual = () => cxList.filter((c) => (c.kind || "visual") === "visual" && !!c.vr === cxVr);   // sound & motion concepts live in their explorers
let cxOrder = (() => { try { return localStorage.getItem("peaks.cxOrder") || "last"; } catch { return "last"; } })();
const CX_BY = {
  last: (a, b) => (b.last || 0) - (a.last || 0),
  need: (a, b) => !!b.off - !!a.off || !!a.done - !!b.done || a.trained - b.trained || (a.accuracy ?? 0) - (b.accuracy ?? 0) || a.yes + a.no - b.yes - b.no,
  az: (a, b) => a.name.localeCompare(b.name),
};
// what kind of thing each one is. Only you say: nothing is guessed from the name
const CX_BK = { looks: ["Looks", "The performer: hair, body, face, piercings, tattoos"], outfit: ["Outfit", "What's worn"], action: ["Action", "Acts, positions and shots"] };
const cxBk = (c) => `<div class="seg cx-bk" role="group" aria-label="What kind of thing ${esc(c.name)} is">${Object.entries(CX_BK).map(([k, [n, t]]) => `<button data-bk="${k}" class="${c.bucket === k ? "on" : ""}" aria-pressed="${c.bucket === k}" title="${t}${c.bucket === k ? ". Click again to clear it" : ""}">${n}</button>`).join("")}</div>`;
const cxBkRoom = () => document.body.classList.toggle("cxl-bk", cxList.some((c) => c.bucket === "looks" || c.bucket === "outfit"));      // a line for badges under the player, once there can be any
let cxBkOnly = "";                                         // the list shows: "" all, a bucket, or "none"
async function cxSetBk(slug, to) {                         // (the last click wins, whatever order the answers come in)
  const c = cxList.find((x) => x.slug === slug); if (!c) return;
  const was = c.bucket, seq = c._bk = (c._bk || 0) + 1; c.bucket = to; cxS.looks.delete(slug); cxBkRoom();
  try { await api(`/api/concepts/${encodeURIComponent(slug)}/bucket`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ bucket: to }) }); }
  catch (e) { if (c._bk === seq) { c.bucket = was; cxBkRoom(); } toast(e.message, true); return false; }
  for (const v of [$("#rv-v"), $("#viewer-v")]) if (v && cxlShow(v) && cxlW.get(v)?.d) cxlGet(v, true).catch(() => {});       // the badges follow
  if (to === "action" || was === "action") loadConcepts(true);       // an action has a time
  return true;
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("#cx-list [data-bk]"); if (!b) return;
  const slug = b.closest("[data-cx]").dataset.cx, c = cxList.find((x) => x.slug === slug); if (!c) return;
  const p = cxSetBk(slug, c.bucket === b.dataset.bk ? null : b.dataset.bk); renderConcepts();
  p.then((ok) => { if (ok === false) renderConcepts(); });
});
// done: you're happy with it as it is. A note to yourself: it can still be taught, and nothing it shows changes
let cxDnOnly = "";                                         // the list shows: "" all, "open" (in progress), "done" or "off"
const cxDn = (c) => { const d = c.done, more = d && (d.relearned ? "Relearned with a new picture model. Worth a quick look" : d.since ? `${plural(d.since, "mark")} since` : "");
  return `<div class="cx-dn"><span>${c.off ? "Off: Peaks doesn't use it until you turn it on." : d ? more || "Nothing more to do" : cxNextUp(c)}</span>${c.trained ? `<button class="btn sm ${d ? "on" : "ghost"}" data-cx-done aria-pressed="${!!d}" aria-label="${esc(c.name)}: done" title="${d ? `Marked done ${new Date(d.at * 1000).toLocaleDateString()}. Click to reopen it` : "You're happy with it as it is. Its slider locks until you reopen it, and you can still teach it"}">${d ? "✓ Done" : "Mark done"}</button>` : ""}${c.trained || c.off ? `<button class="cx-sw" role="switch" data-cx-on aria-checked="${!c.off}" aria-label="Use ${esc(c.name)}" title="${c.off ? "Use it again: player, suggested grades, new scenes, recipes and lists" : "Stop using it while you work on it. You can still teach it, and your marks stay"}"><i></i>${c.off ? "Off" : "On"}</button>` : ""}</div>`; };
// one at a time, in the order you clicked, and only the last click has a say in what's shown
let cxSent = Promise.resolve(); const cxClicks = {};
const cxSay = (slug, what, body) => (cxSent = cxSent.catch(() => {}).then(() => api(`/api/concepts/${encodeURIComponent(slug)}/${what}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })));
document.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-cx-done]"); if (!b) return;
  const slug = b.closest("[data-cx]")?.dataset.cx, c = cxList.find((x) => x.slug === slug); if (!c) return;
  const was = c.done, wasOff = c.off, on = !was, seq = cxClicks[slug] = (cxClicks[slug] || 0) + 1, draw = () => { renderConcepts(); fdTop(); };
  c.done = on ? { at: Date.now() / 1000, since: 0, relearned: false } : null; if (on) c.off = false; draw();
  (b.isConnected ? b : [...document.querySelectorAll(`[data-cx="${CSS.escape(slug)}"] [data-cx-done]`)].find((x) => x.offsetParent))?.focus({ preventScroll: true });
  try { await cxS.saves?.catch(() => {}); await cxSay(slug, "done", { done: on }); if (on && wasOff && cxClicks[slug] === seq) loadConcepts(true); }
  catch (err) { if (cxClicks[slug] === seq) { c.done = was; c.off = wasOff; draw(); } toast(err.message, true); }
});
// off while you work on it: nothing goes by it, and you can still teach it
document.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-cx-on]"); if (!b) return;
  const slug = b.closest("[data-cx]")?.dataset.cx, c = cxList.find((x) => x.slug === slug); if (!c) return;
  const was = [c.off, c.done], on = !!c.off, seq = cxClicks[slug] = (cxClicks[slug] || 0) + 1, held = () => document.activeElement === document.body;
  const draw = () => { renderConcepts(); fdTop(); }, back = () => { if (held()) [...document.querySelectorAll(`[data-cx="${CSS.escape(slug)}"] [data-cx-on]`)].find((x) => x.offsetParent)?.focus({ preventScroll: true }); };
  c.off = !on; if (!on) c.done = null; draw(); back();
  try {
    await cxSay(slug, "on", { on });
    if (cxClicks[slug] === seq) { await loadConcepts(true); back(); }      // the sort menus and new-scene counts go by it too
  } catch (err) { if (cxClicks[slug] === seq) { [c.off, c.done] = was; draw(); } toast(err.message, true); }
});
// flat to VR, or back: a copy to teach, whose first frames are picked by what this one learned
const cxSideName = (vr) => (vr ? "VR" : "Flat"), cxTwin = (c) => cxList.find((x) => (x.kind || "visual") === "visual" && !!x.vr !== !!c.vr && (x.from === c.slug || c.from === x.slug || cxSlug(x.name) === cxSlug(c.name)));
const cxCopyBtn = (c) => { if (!c.trained || (c.kind || "visual") !== "visual") return ""; const t = cxTwin(c), to = cxSideName(!c.vr);
  return `<button class="btn sm ghost" data-cx-copy title="${t ? `Go to the ${to} one` : `Makes a ${to} concept by this name. This one stays as it is, and picks the first frames to ask you about`}">${t ? `In ${to}` : `Copy to ${to}`}</button>`; };
const cxCopy = (slugs, vr) => api("/api/concepts-copy", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ slugs, vr }) });
document.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-cx-copy]"); if (!b) return;
  const c = cxList.find((x) => x.slug === b.closest("[data-cx]")?.dataset.cx); if (!c) return;
  const t = cxTwin(c);
  if (t) { cxSetSide(!!t.vr); $("#cx-find").value = t.name; return renderConcepts(); }
  b.disabled = true;
  try { const [r] = await cxCopy([c.slug], !c.vr); await loadConcepts(true); toast(`“${c.name}” is in ${cxSideName(!c.vr)} now. Say yes or no to a few`); cxTeach(r.to); }
  catch (x) { b.disabled = false; toast(x.message, true); }
});
function cxCopyMany() {
  if ($("#cxcp")) return;
  const vr = !cxVr, to = cxSideName(vr), can = cxVisual().filter((c) => c.trained && !cxTwin(c)).sort(CX_BY.az), dlg = document.createElement("dialog"); if (!can.length) return;
  dlg.id = "cxcp"; dlg.className = "dlg"; dlg.setAttribute("aria-label", `Copy concepts to ${to}`);
  dlg.innerHTML = `<div class="cxk-h"><h2>Copy to ${to}</h2><button class="btn ghost" data-x>Cancel</button></div>
    <p class="dim small">Each gets a ${to} concept of its own. The ${cxSideName(!vr)} one stays as it is, and picks the first frames you're asked about. A copy isn't used for anything until you've said yes to at least 3 and no to at least 3.</p>
    <label class="cxcp-all"><input type="checkbox" data-all /> <b>All ${can.length}</b></label>
    <div class="cxo-l">${can.map((c) => `<label class="cxo-r cxcp-r"><input type="checkbox" value="${esc(c.slug)}" /><span class="cxo-p">${cxStrip({ frames: (c.frames || []).slice(0, 2) })}</span><b>${esc(c.name)}</b></label>`).join("")}</div>
    <div class="row cxcp-f"><button class="btn pri" data-go disabled>Copy</button></div>`;
  document.body.append(dlg);
  const its = [...dlg.querySelectorAll(".cxcp-r input")], all = dlg.querySelector("[data-all]"), go = dlg.querySelector("[data-go]"), on = () => its.filter((x) => x.checked).map((x) => x.value);
  dlg.addEventListener("change", (e) => { if (e.target === all) its.forEach((x) => (x.checked = all.checked)); const k = on().length; all.checked = k === its.length; all.indeterminate = k > 0 && k < its.length; go.disabled = !k; go.textContent = k ? `Copy ${plural(k, "concept")} to ${to}` : "Copy"; });
  dlg.addEventListener("click", async (e) => {
    if (e.target.closest("[data-x]")) return dlg.close();
    if (!e.target.closest("[data-go]")) return;
    go.disabled = true;
    try { const r = await cxCopy(on(), vr); dlg.close(); cxSetSide(vr, false); cxDnOnly = cxBkOnly = ""; $("#cx-find").value = ""; await loadConcepts(true); toast(`${plural(r.length, "concept")} copied. Teach each one a little and it starts counting`); }
    catch (x) { go.disabled = false; toast(x.message, true); }
  });
  dlg.addEventListener("close", () => dlg.remove()); dlg.showModal();
}
$("#cx-copy")?.addEventListener("click", cxCopyMany);
// all the unsorted ones in one list: a click each, or 1, 2, 3 on the keyboard
function cxSortAll() {
  if ($("#cxo")) return;
  const slugs = cxSorted().filter((c) => !c.bucket).map((c) => c.slug), dlg = document.createElement("dialog"); if (!slugs.length) return;
  dlg.id = "cxo"; dlg.className = "dlg"; dlg.setAttribute("aria-label", "Sort your concepts");
  const get = (s) => cxList.find((c) => c.slug === s), rows = slugs.map(get);
  dlg.innerHTML = `<div class="cxk-h"><h2>Sort your concepts</h2><button class="btn ghost" data-x>Done</button></div>
    <p class="dim small"><b>Looks</b>: the performer. <b>Outfit</b>: what's worn. <b>Action</b>: acts, positions and shots.${isPhone() ? "" : " Press 1, 2 or 3 for the lit row; ↑ ↓ to move."}</p>
    <p class="small" id="cxo-n" aria-live="polite"></p>
    <div class="cxo-l">${rows.map((c) => `<div class="cxo-r" data-cxo="${esc(c.slug)}"><span class="cxo-p">${cxStrip({ frames: (c.frames || []).slice(0, 2) })}</span><b>${esc(c.name)}</b><span data-at></span></div>`).join("")}</div>`;
  document.body.append(dlg);
  let at = 0;
  const els = [...dlg.querySelectorAll(".cxo-r")];
  const draw = (i) => { const c = get(slugs[i]); if (c) els[i].querySelector("[data-at]").innerHTML = cxBk(c); };
  const count = () => { const left = slugs.filter((s) => get(s) && !get(s).bucket).length; dlg.querySelector("#cxo-n").textContent = left ? `${left} left` : "All sorted."; dlg.querySelector("[data-x]").classList.toggle("pri", !left); };
  const go = (i) => { at = Math.max(0, Math.min(els.length - 1, i)); els.forEach((x, k) => x.classList.toggle("on", k === at)); els[at].scrollIntoView({ block: "nearest" }); };
  const set = (i, k, next) => { const c = get(slugs[i]); if (!c) return; const p = cxSetBk(c.slug, !next && c.bucket === k ? null : k); draw(i); count(); go(next ? i + 1 : i); p.then((ok) => { if (ok === false) { draw(i); count(); } }); };
  els.forEach((_, i) => draw(i)); count(); dlg.showModal(); go(0); dlg.querySelector(".cxo-l").scrollTop = 0;
  dlg.addEventListener("click", (e) => { if (e.target.closest("[data-x]")) return dlg.close(); const b = e.target.closest("[data-bk]"), r = e.target.closest(".cxo-r"); if (b) { set(els.indexOf(r), b.dataset.bk, false); els[at].querySelector(`[data-bk="${b.dataset.bk}"]`)?.focus({ preventScroll: true }); } else if (r) go(els.indexOf(r)); });
  dlg.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = Object.keys(CX_BK)[+e.key - 1], by = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (!k && !by) return void (e.key !== "Escape" && e.stopPropagation());
    e.preventDefault(); e.stopPropagation(); if (k) { if (!e.repeat) set(at, k, true); } else go(at + by);
  });
  dlg.addEventListener("close", () => { dlg.remove(); renderConcepts(); });
}
$("#cx-kinds")?.addEventListener("click", (e) => { if (e.target.closest("[data-sortall]")) return cxSortAll(); if (e.target.closest("[data-times]")) return cxTimes(); const d = e.target.closest("[data-dn]"); if (d) { cxDnOnly = d.dataset.dn; return renderConcepts(); } const b = e.target.closest("[data-k]"); if (b) { cxBkOnly = b.dataset.k; renderConcepts(); } });
const cxSorted = () => cxVisual().sort(CX_BY[cxOrder] || CX_BY.last);
const cxRel = (r) => `<span class="cx-rel ${r === "taught well" ? "ok" : r === "getting there" || r === "checking" ? "mid" : ""}">${esc(r)}</span>`;
const cxStrip = (c) => (c.frames || []).map((f) => `<img data-lsrc="${f.thumb}&size=640" alt="" />`).join("");
// how often it's right on its surest scenes (and how many those are), against the 85% it needs. Before there's a score: how far off one is
const CX_GOAL = 85, cxPc = (v) => Math.round(v * 100);
const cxMeter = (c) => { const p = c.accuracy == null ? null : cxPc(c.accuracy);
  const say = p != null ? `${p}% right on its ${Number(c.scenes).toLocaleString()} surest scenes` : c.trained ? `Checking: ${c.checks || 0} of ${c.checks_need || 12}` : "Not learning yet";
  return `<span class="cx-bar ${p >= CX_GOAL ? "ok" : ""}" role="img" aria-label="${say}, goal ${CX_GOAL}%"><i style="width:${p || 0}%"></i></span>
    <b title="${p != null ? `How far down its surest scenes Peaks can be trusted. Scenes you've marked count as they are; the rest go by your answers to frames picked at random. As you teach, the number of scenes should grow.` : "A few frames in every set test what it's sure about. Your answers to those make the score."}">${say}</b> <span class="faint">goal ${CX_GOAL}%</span>`; };
// which picture model it goes by (measured on your marks), and whether one hasn't seen much of them
const cxEyes = (c) => (!c.trained || !c.eyes ? "" : `<div class="small faint" title="Peaks tries both on your marks and keeps what works best for this concept">Learns best from: ${{ shape: "shape and position", detail: "colour and detail", both: "shape and colour together" }[c.eyes] || ""}${c.unseen >= 0.2 ? ` · no colour data for ${cxPc(c.unseen)}% of your marks. <a href="#" data-go="activity" title="Embedding → Options → Model: CLIP">Fill it in</a>` : ""}</div>`);
// examples from scenes you've deleted: kept, so they count, or gone before they were
const cxGone = (c) => { const n = (c.gone || 0) - (c.lost || 0), s = [n ? `${n} of your examples ${n > 1 ? "are" : "is"} from scenes you've deleted. ${n > 1 ? "They still count" : "It still counts"}.` : "", c.lost ? `${c.lost}${n ? " more" : " of your examples"} can't be used: deleted before Peaks kept them.` : ""].filter(Boolean).join(" "); return s ? `<div class="small faint">${s}</div>` : ""; };
const cxNextUp = (c) => (/^taught well/.test(c.next || "") ? "Taught well. More marks still help." : `<b>Next:</b> ${esc(c.next || "")}`);
const cxYesBtn = (c) => (c.yes ? `<button class="cx-yb" data-cx-yesses title="See every frame you said yes to, and take some out">${c.yes} yes</button>` : "0 yes");
// on a phone: a row each, the rest of what you can do with it behind ⋯
let cxRowOpen = "";
const cxRow = (c) => { const on = c.slug === cxRowOpen, go = c.trained ? "data-cx-find" : "data-cx-teach"; return `<div class="cx-row ${on ? "on" : ""} ${c.off ? "off" : ""}" data-cx="${esc(c.slug)}">
    <button class="cx-row-p" ${go} aria-label="${c.trained ? "Open" : "Teach"} ${esc(c.name)}">${cxStrip({ frames: (c.frames || []).slice(0, 1) })}</button>
    <button class="cx-row-t" ${go}><b>${esc(c.name)}${cxTag(c)}</b><span>${c.done ? `<span class="cx-tick">✓ Done${c.accuracy != null ? `, ${cxPc(c.accuracy)}%` : ""}</span>` : cxShort(c)}</span><span class="faint">${c.yes} yes, ${c.no} no${c.fix ? ` · ${c.fix} to look over` : ""}</span></button>
    <button class="btn pri" data-cx-teach>Teach</button><button class="btn ghost" data-cx-row aria-expanded="${on}" aria-label="More for ${esc(c.name)}">⋯</button>
    ${on ? `<div class="cx-row-m">${cxGone(c)}${cxDn(c)}${cxBk(c)}${cxTimeRow(c)}${cxStrictRow(c)}<div class="row"><button class="btn" data-cx-yesses>Yes frames</button>${c.trained ? `${c.off ? "" : '<button class="btn" data-cx-cat>Catalogue</button>'}<a class="btn" href="/megaboard/?src=concept&key=${encodeURIComponent(c.slug)}" target="_blank">Megaboard</a>` : ""}${c.new ? `<button class="btn" data-new="concept" data-id="${esc(c.slug)}">Play ${plural(c.new, "new scene")}</button>` : ""}${c.fix ? '<button class="btn" data-cx-check>Look over</button>' : ""}${cxCopyBtn(c).replace("btn sm ghost", "btn")}<button class="btn" data-cx-ren>Rename</button><button class="btn danger" data-cx-del>Forget</button></div></div>` : ""}</div>`; };
$("#cx-list")?.addEventListener("click", (e) => { const b = e.target.closest("[data-cx-row]"); if (b) { const s = b.closest("[data-cx]").dataset.cx; cxRowOpen = cxRowOpen === s ? "" : s; renderConcepts(); } });
function renderConcepts() {
  const box = $("#cx-list"); if (!box) return;
  const all = cxSorted(), q = ($("#cx-find").value || "").trim().toLowerCase(), of = (k) => all.filter((c) => (c.bucket || "none") === k), dn = (cs, k) => cs.filter((c) => !k || (c.off ? "off" : c.done ? "done" : "open") === k);
  if (cxBkOnly && !of(cxBkOnly).length) cxBkOnly = "";      // you sorted the last one: back to all
  if (cxDnOnly && !dn(all, cxDnOnly).length) cxDnOnly = "";
  const inBk = cxBkOnly ? of(cxBkOnly) : all, vis = dn(inBk, cxDnOnly).filter((c) => c.name.toLowerCase().includes(q)), un = of("none").length, tm = cxList.filter((c) => c.untimed).length;
  $("#cx-kinds").hidden = !all.length;
  $("#cx-kinds").innerHTML = `<div class="seg">${[["", "All", all.length], ...Object.entries(CX_BK).map(([k, [n]]) => [k, n, of(k).length]), ["none", "Not sorted", un]].map(([k, n]) => [k, n, dn(k ? of(k) : all, cxDnOnly).length]).map(([k, n, m]) => `<button data-k="${k}" class="${k === cxBkOnly ? "on" : ""}" aria-pressed="${k === cxBkOnly}" ${m || k === cxBkOnly ? "" : "disabled"}>${n} <span class="n">${m}</span></button>`).join("")}</div><div class="seg" role="group" aria-label="How far along">${[["", "All"], ["open", "In progress"], ["done", "Done"], ["off", "Off"]].map(([k, n]) => [k, n, dn(inBk, k).length]).map(([k, n, m]) => `<button data-dn="${k}" class="${k === cxDnOnly ? "on" : ""}" aria-pressed="${k === cxDnOnly}" ${m || k === cxDnOnly ? "" : "disabled"}>${n} <span class="n">${m}</span></button>`).join("")}</div>${un ? `<button class="btn sm pri" data-sortall>Sort ${plural(un, "concept")}</button>` : ""}${tm ? `<button class="btn sm pri" data-times>Check ${plural(tm, "action slider")}</button>` : ""}`;
  $("#cx-tools").hidden = all.length < 2;
  const cp = all.filter((c) => c.trained && !cxTwin(c)).length; $("#cx-copy").hidden = !cp; $("#cx-copy").textContent = `Copy to ${cxSideName(!cxVr)}…`;
  const fix = all.filter((c) => c.fix).length; $("#cx-check").innerHTML = `Check-up${fix ? ` <span class="n">${fix}</span>` : ""}`;
  document.querySelectorAll("#cx-order [data-o]").forEach((x) => x.classList.toggle("on", x.dataset.o === cxOrder));
  if (isPhone() && vis.length) { box.innerHTML = vis.map(cxRow).join(""); return; }
  box.innerHTML = vis.length ? vis.map((c) => `<div class="cx-card ${c.off ? "off" : ""}" data-cx="${esc(c.slug)}">
      <button class="cx-yes" ${c.trained ? "data-cx-find" : "data-cx-teach"} aria-label="${c.trained ? "Open" : "Teach"} ${esc(c.name)}">${cxStrip(c)}<i>No yes frames yet</i></button>
      <div class="cx-body"><b ${c.trained ? "data-cx-find" : "data-cx-teach"}>${esc(c.name)}${cxTag(c)}</b>
        <div class="small">${cxRel(c.reliability)} <span class="faint">· ${cxYesBtn(c)} · ${c.no} no</span></div>
        <div class="cx-meter">${cxMeter(c)}</div><div class="small">${cxDn(c)}</div>${cxEyes(c)}${cxGone(c)}${cxBk(c)}${cxTimeRow(c)}${cxStrictRow(c)}
          ${c.new ? `<button class="btn sm ghost cx-fix" data-new="concept" data-id="${esc(c.slug)}" title="Added in the last two weeks, not graded yet">Play ${plural(c.new, "new scene")}</button>` : ""}${c.fix ? `<button class="btn sm ghost cx-fix" data-cx-check>${plural(c.fix, "thing")} to look over</button>` : ""}
        <div class="cx-acts"><button class="btn sm pri" data-cx-teach>Teach</button>
          ${c.trained ? `<button class="btn sm ghost" data-cx-find title="The moments that show it">Results</button>${c.off ? "" : '<button class="btn sm ghost" data-cx-cat title="The Catalogue, most of this first">Catalogue</button>'}
          <a class="btn sm ghost" href="/megaboard/?src=concept&key=${encodeURIComponent(c.slug)}" target="_blank" title="A megaboard of its strongest moments">Megaboard</a>` : ""}
          ${cxCopyBtn(c)}<span class="grow"></span><button class="btn sm ghost" data-cx-ren title="Give it another name">Rename</button><button class="btn sm ghost" data-cx-del title="Forget this concept and your marks for it" aria-label="Forget ${esc(c.name)}">✕</button></div></div></div>`).join("")
    : `<p class="faint small">${all.length ? (q ? "No concept by that name here." : "None of these. Pick another above.") : cxVr ? "No VR concepts yet. Teach one here, or name a pattern in Discover." : "No concepts yet."}</p>`;
}
document.addEventListener("error", (e) => {              // a yes frame whose scene has gone: the next one takes its place
  if (e.target.tagName === "IMG" && e.target.closest(".cx-yes, .cx-strip, .cxo-p")) e.target.remove();
  if (e.target.tagName === "IMG" && e.target.closest("#fd-got")) e.target.style.visibility = "hidden";
}, true);
$("#cx-find")?.addEventListener("input", renderConcepts);
$("#cx-order")?.addEventListener("click", (e) => {
  const o = e.target.closest("[data-o]"); if (!o) return;
  cxOrder = o.dataset.o; try { localStorage.setItem("peaks.cxOrder", cxOrder); } catch { /* private window */ }
  renderConcepts();
});

// --- naming something: your concepts, each with how it's doing, in a list over the box -------------
const cxShort = (c) => { const r = c.reliability, w = r[0].toUpperCase() + r.slice(1);
  return `<span class="cxp-st ${r === "taught well" ? "ok" : r === "getting there" || r === "checking" ? "mid" : ""}">${esc(w)}${c.accuracy != null ? `, ${cxPc(c.accuracy)}%` : r === "checking" ? `, ${c.checks || 0} of ${c.checks_need || 12}` : ""}</span>`; };
const cxSlug = (s) => s.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 40);      // as the server names them
const cxpSide = (id) => (id === "cxm-name" ? cxmSide() : id === "rcp-add" ? rcpRest() : id === "fd-name" ? fdSide() : cxVisual());      // in the player it's the scene that says Flat or VR
const cxNamed = (name, id) => { const s = cxSlug(name); return s ? cxpSide(id).find((c) => cxSlug(c.name) === s) : null; };
const cxpIs = (name, id) => { const c = cxNamed(name, id); return c ? cxShort(c) : cxSlug(name) ? '<span class="cxp-new">New concept</span>' : ""; };
const cxpBox = (id, name, hint) => `<span class="cxp-w"><input id="${id}" class="cxp-in" value="${esc(name)}" maxlength="60" placeholder="${hint}" autocomplete="off" role="combobox" aria-autocomplete="list" aria-expanded="false" aria-controls="cxp" aria-describedby="${id}-is" /><span class="cxp-is" id="${id}-is">${cxpIs(name, id)}</span></span>`;
const cxP = { id: null, at: -1, rows: [], el: null, typed: false };        // the box it's open for, the highlighted row, and whether to narrow it to what you typed
const cxpIn = () => (cxP.id ? document.getElementById(cxP.id) : null);
function cxpClose() {
  if (!cxP.id) return;
  const i = cxpIn(); i?.setAttribute("aria-expanded", "false"); i?.removeAttribute("aria-activedescendant");
  cxP.id = null; cxP.at = -1; cxP.el.hidden = true;
}
function cxpOpen(input, typed = false) {
  if (!cxP.el) {
    const el = cxP.el = document.createElement("div"); el.id = "cxp"; el.setAttribute("role", "listbox"); el.setAttribute("aria-label", "Your concepts");
    el.addEventListener("mousedown", (e) => { if (e.target.closest("[data-cxp]")) e.preventDefault(); });       // the box keeps the cursor
    el.addEventListener("click", (e) => { const r = e.target.closest("[data-cxp]"); if (r) cxpPick(+r.dataset.cxp); });
  }
  const on = input.closest("dialog") || document.fullscreenElement || document.body; if (cxP.el.parentNode !== on) on.append(cxP.el);
  if (cxP.id !== input.id) { cxP.id = input.id; cxP.at = -1; }
  cxP.typed = typed;
  cxpDraw();
}
function cxpDraw() {
  const i = cxpIn(), el = cxP.el; if (!i || !i.offsetParent) return cxpClose();
  const q = cxP.typed ? i.value.trim().toLowerCase() : "", s = cxP.typed ? cxSlug(i.value) : "", all = cxpSide(i.id).sort(CX_BY.last);
  const maybe = i.id === "cg-name" ? (cg.d?.group?.names || []).map((n) => cxNamed(n)?.slug) : [];
  const rank = (c) => { const n = c.name.toLowerCase(); return !q ? (maybe.includes(c.slug) ? 0 : 1) : n.startsWith(q) ? 0 : n.includes(q) ? 1 : s && c.slug.includes(s) ? 2 : 9; };
  const rows = all.map((c) => [rank(c), c]).filter(([k]) => k < 9).sort((a, b) => a[0] - b[0]).map(([, c]) => c);
  cxP.rows = rows.map((c) => c.name);
  const name = (n) => { const k = q ? n.toLowerCase().indexOf(q) : -1; return k < 0 ? esc(n) : `${esc(n.slice(0, k))}<b>${esc(n.slice(k, k + q.length))}</b>${esc(n.slice(k + q.length))}`; };
  const row = (k, cls, html) => `<div class="cxp-r ${cls}" role="option" id="cxp-${k}" data-cxp="${k}" aria-selected="${k === cxP.at}">${html}</div>`;
  let html = rows.map((c, k) => row(k, "", `<span class="cxp-n">${name(c.name)}${!q && maybe.includes(c.slug) ? '<i>fits this batch</i>' : c.bucket ? `<i>${CX_BK[c.bucket][0]}</i>` : ""}${c.off ? "<i>Off</i>" : ""}</span>${cxShort(c)}<span class="cxp-m">${c.yes} yes · ${c.no} no</span>`)).join("");
  if (s && i.id !== "rcp-add" && !cxNamed(i.value, i.id)) { html += row(rows.length, "new", `<span class="cxp-n">New concept: “${esc(i.value.trim())}”</span>`); cxP.rows.push(i.value.trim()); }
  if (!html) return cxpClose();
  cxP.at = Math.min(cxP.at, cxP.rows.length - 1);
  const top = el.hidden ? 0 : el.scrollTop; el.innerHTML = html; el.hidden = false; el.scrollTop = top;
  i.setAttribute("aria-expanded", "true"); cxpPlace(); cxpMark();
}
function cxpPlace() {                                    // over the box; under it only when there's no room above
  const i = cxpIn(), el = cxP.el; if (!i) return cxpClose();
  const r = i.getBoundingClientRect(), up = r.top - 16, down = innerHeight - r.bottom - 16, over = up >= 220 || up >= down;
  const w = Math.min(innerWidth - 16, Math.max(r.width, innerWidth >= 3000 ? 820 : 620));
  el.style.width = `${w}px`; el.style.left = `${Math.max(8, Math.min(r.left, innerWidth - w - 8))}px`;
  el.style.maxHeight = `${Math.min(over ? up : down, innerHeight * .5)}px`;
  el.style.top = over ? "auto" : `${r.bottom + 6}px`; el.style.bottom = over ? `${innerHeight - r.top + 6}px` : "auto";
  const m = i.closest(".cxm")?.getBoundingClientRect(); if (!m) return;
  if (m.left >= w + 16) {                                // the player's box: beside it, so the frame you're naming stays in view
    el.style.left = `${m.left - w - 8}px`; el.style.top = "auto"; el.style.bottom = `${innerHeight - m.bottom}px`; el.style.maxHeight = `${Math.min(m.bottom - 16, innerHeight * .5)}px`;
  } else el.style.maxHeight = `${Math.min(over ? up : down, 240)}px`;
}
function cxpMark() {
  const i = cxpIn(); cxP.el.querySelectorAll("[data-cxp]").forEach((x, k) => { x.classList.toggle("on", k === cxP.at); x.setAttribute("aria-selected", k === cxP.at); });
  const on = cxP.at >= 0 ? $(`#cxp-${cxP.at}`) : null;
  if (!on) return i.removeAttribute("aria-activedescendant");
  i.setAttribute("aria-activedescendant", on.id);
  const box = cxP.el; if (on.offsetTop < box.scrollTop) box.scrollTop = on.offsetTop; else if (on.offsetTop + on.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = on.offsetTop + on.offsetHeight - box.clientHeight;
}
function cxpPick(k) {                                    // it only fills the box: saving stays yours to press
  const i = cxpIn(); if (!i || cxP.rows[k] == null) return;
  if (i.id === "rcp-add") return rcpAdd(cxP.rows[k]);
  i.value = cxP.rows[k]; i.focus({ preventScroll: true }); i.dispatchEvent(new Event("input", { bubbles: true })); cxpClose();
}
document.addEventListener("input", (e) => {
  if (!e.target.classList?.contains("cxp-in")) return;
  document.getElementById(`${e.target.id}-is`).innerHTML = cxpIs(e.target.value, e.target.id);
  cxP.at = -1; if (cxP.el) cxP.el.scrollTop = 0; cxpOpen(e.target, true);
});
document.addEventListener("click", (e) => { if (e.target.classList?.contains("cxp-in") && !cxP.id) cxpOpen(e.target); });
document.addEventListener("pointerdown", (e) => { if (cxP.id && e.target !== cxpIn() && !e.target.closest?.("#cxp")) cxpClose(); }, true);
document.addEventListener("focusin", (e) => { if (cxP.id && !e.target.classList?.contains("cxp-in")) cxpClose(); });
document.addEventListener("scroll", (e) => { if (cxP.id && e.target !== cxP.el) cxpPlace(); }, true);
addEventListener("resize", () => { if (cxP.id) cxpPlace(); });
addEventListener("hashchange", cxpClose);
window.addEventListener("keydown", (e) => {              // before the page's own keys and the player's: Enter on a row picks it, and doesn't save
  if (!e.target.classList?.contains("cxp-in") || e.isComposing || e.metaKey || e.ctrlKey || e.altKey) return;
  const eat = () => { e.preventDefault(); e.stopImmediatePropagation(); }, by = { ArrowDown: 1, ArrowUp: -1 }[e.key];
  if (by) {
    eat(); if (!cxP.id) cxpOpen(e.target); if (!cxP.id) return;
    const n = cxP.rows.length; cxP.at = cxP.at < 0 ? (by > 0 ? 0 : n - 1) : (cxP.at + by + n) % n; cxpMark();
  } else if (!cxP.id) return;
  else if (e.key === "Escape") { eat(); cxpClose(); }
  else if (e.key === "Enter" && e.target.id === "rcp-add") { eat(); if (cxP.at >= 0 || (e.target.value.trim() && cxP.rows.length)) cxpPick(Math.max(0, cxP.at)); }      // the first that fits
  else if (e.key === "Enter") { if (cxP.at >= 0) { eat(); cxpPick(cxP.at); } else cxpClose(); }
}, true);

// --- teaching one concept: it takes the top of the page until you're done --------------------------
const cxT = { slug: null, items: [], ans: [], at: 0, cols: 1, from: null, shown: new Set(), queue: [], back: 0, gen: 0, saves: Promise.resolve(), timer: 0, soon: 0, ready: 0, cut: new Set() };
const cxOn = () => !!cxT.slug;
const cxScroller = () => { let e = $("#concepts"); while (e && !/auto|scroll/.test(getComputedStyle(e).overflowY)) e = e.parentElement; return e || document.scrollingElement; };
async function cxTeach(slug, home = "") {                  // `home`: where Done goes (a concept's page in Find), else the list
  if (isPhone()) return cxdOpen(slug, "teach", home);
  if (!cxOn()) cxT.home = home;
  if (curView !== "concepts") showView("concepts");
  const box = $("#cx-teach"), sc = cxScroller(), it = cxList.find((c) => c.slug === slug);
  if (it) cxSetSide(!!it.vr);                             // opened from elsewhere: the page follows
  if (!cxOn()) { cxT.back = sc.scrollTop; cxT.queue = cxSorted().map((c) => c.slug); }      // "Next concept" follows the list as you saw it
  if (cxT.slug !== slug) { cxT.shown.clear(); cxT.soon = 0; const c0 = cxList.find((c) => c.slug === slug) || {}; cxT.from = c0.accuracy == null ? null : [c0.accuracy, c0.scenes]; }
  cxT.slug = slug; $("#concepts").classList.add("teaching"); box.hidden = false;
  box.style.setProperty("--cx-pad", getComputedStyle(sc).paddingTop);      // the heading sticks right under the top bar
  sc.scrollTop = 0; document.activeElement?.blur?.();
  await cxMore();
}
const CX_FEW = "That's all there is left to ask about for now, so this set is shorter.", CX_NONE = "Nothing left to ask about right now. The ones it's unsure of are on its page in Find, under “Least sure first”.";
async function cxMore() {
  clearTimeout(cxT.timer);
  const g = ++cxT.gen, slug = cxT.slug;
  cxT.items = []; cxT.ans = []; cxT.at = 0; const draw = cxT.soon || cxDrawNo(); cxT.soon = 0; cxT.ready = 0; cxT.cut.clear();
  cxDraw("Finding frames to ask you about…");
  try {
    const n = cxT.n = cxFit(...cxTeachRoom()).n;          // as many as fit without scrolling
    await cxT.saves;                                     // your last answers count towards what it asks next
    const items = await api(`/api/concepts/${encodeURIComponent(slug)}/teach?n=${n}&fresh=1&draw=${draw}&skip=${cxSkip()}`);
    if (g !== cxT.gen) return;
    cxT.items = items; items.forEach((x) => cxT.shown.add(String(x.scene_id)));
    cxDraw(items.length >= n || !items.length ? (items.length ? "" : CX_NONE) : CX_FEW);
    if (cxScroller().scrollTop > 0) cxScroller().scrollTop = 0;
  } catch (e) { if (g === cxT.gen) cxDraw(e.message); }
}
const cxDrawNo = () => 1 + Math.floor(Math.random() * 2 ** 31), cxSkip = () => [...cxT.shown].slice(-600).join(",");
async function cxAhead() {                               // a third of the way in: the next set's pictures, cut while you answer; near the end, what your answers changed
  const left = cxLeft(), all = cxT.items.length, at = left <= Math.max(2, all / 4) ? 2 : all - left >= all / 3 ? 1 : 0;
  if (!all || at <= cxT.ready) return;
  cxT.ready = at;
  const g = cxT.gen, slug = cxT.slug, n = cxT.n, w = cxT.w; cxT.soon ||= cxDrawNo();
  try {
    await cxT.saves;
    if (g !== cxT.gen) return;
    const next = await api(`/api/concepts/${encodeURIComponent(slug)}/teach?n=${n}&fresh=1&ahead=1&draw=${cxT.soon}&skip=${cxSkip()}`);
    if (cxT.slug === slug) next.map((x) => cxPic(x, w)).filter((u) => !cxT.cut.has(u)).forEach((u) => { cxT.cut.add(u); lanePrefetch(u); });
  } catch { /* only a head start */ }
}
function cxDraw(say = "") {
  const c = cxList.find((x) => x.slug === cxT.slug) || { name: cxT.slug, yes: 0, no: 0, reliability: "" }, strip = cxStrip(c);
  $("#cx-teach").innerHTML = `<div class="cx-top"><div class="cx-top-t"><span class="faint">Is this</span><h2 title="${esc(c.name)}">${esc(c.name)}${cxTag(c)}</h2>${c.slug ? '<button class="btn sm ghost" data-cx-ren title="Give it another name">Rename</button>' : ""}</div>
      <div class="cx-strip" title="Frames you said yes to">${strip}</div>
      <span class="cx-keys faint small" tabindex="0" title="Arrows move, Y or N answers, S is “Can't tell” (again takes it back), M shows more, Esc when done. ${c.yes ? "Frames like the ones you said yes to, and a few that aren't." : c.from ? `A first round: most were picked by the ${cxSideName(!c.vr)} concept, a few are least like it.` : "A first round: some guesses from the name, some at random. Say yes to one and it follows that look."}">Keys</span><button class="btn" data-cx-more title="Other frames (M)">More</button>
      ${cxT.queue.length > 1 ? '<button class="btn" data-cx-next>Next concept</button>' : ""}<button class="btn pri" data-cx-close title="Back to the list (Esc)">Done</button></div>
    <div id="cx-count"></div>
    <div class="cx-grid">${cxT.items.map((x, i) => `<div class="cx-cell" data-i="${i}"><img data-frame="${i}" alt="Frame ${i + 1}" />${likeDot(i)}${x.guess != null ? `<em class="cx-guess">Peaks: ${x.guess >= 0.5 ? `${cxPc(x.guess)}% yes` : `${100 - cxPc(x.guess)}% no`}</em>` : ""}
      <div class="cx-ans"><button data-cx-y>Yes</button><button data-cx-n>No</button><button data-cx-u title="Teaches nothing, and it isn't asked again (S)">Can't tell</button></div></div>`).join("")}</div>
    ${say ? `<p class="dim">${esc(say)}</p>` : ""}`;
  cxPaint();
  const f = cxRefit(); cxT.w = f.w;
  document.querySelectorAll("#cx-teach [data-frame]").forEach((im) => { im.dataset.lsrc = cxPic(cxT.items[+im.dataset.frame], f.w); });
}
const cxTeachRoom = () => { const box = $("#cx-teach"); return cxRoom(box.querySelector(".cx-grid"), box, parseFloat(getComputedStyle(cxScroller()).paddingBottom) + 2); };
function cxRefit() {                                     // the same frames, whatever the window does
  const grid = $("#cx-teach .cx-grid"); if (!cxOn() || !grid || !cxT.items.length || !grid.clientWidth) return { w: 0 };
  const f = cxFit(...cxTeachRoom(), { n: cxT.items.length });
  cxT.cols = f.c; cxLay(grid, f);
  return f;
}
function cxPaint() {
  const c = cxList.find((x) => x.slug === cxT.slug);
  if (c) {
    // (reaching further down is progress, even when it's a few % lower)
    const d = cxT.from == null || c.accuracy == null ? 0 : cxPc(c.accuracy) - cxPc(cxT.from[0]), n = cxT.from == null || c.scenes == null ? 0 : c.scenes - cxT.from[1], h = $("#cx-count").offsetHeight;
    $("#cx-count").innerHTML = `<div class="cx-cl"><div class="cx-meter">${cxMeter(c)}
        <span class="faint">${cxYesBtn(c)}, ${c.no} no marks</span>${n > 0 && cxPc(c.accuracy) >= CX_GOAL ? `<span class="ok">trusted on ${n.toLocaleString()} more scene${n > 1 ? "s" : ""} this session</span>`
        : d ? `<span class="${d > 0 ? "ok" : "faint"}">${d > 0 ? "up" : "down"} ${Math.abs(d)} this session</span>` : ""}</div>
      <div class="cx-meter"><span>${cxNextUp(c)}</span>${cxEyes(c)}</div></div>${cxStrictRow(c)}`;
    if (h && h !== $("#cx-count").offsetHeight) cxRefit();      // the words took another line: make room
  }
  document.querySelectorAll("#cx-teach .cx-cell").forEach((el, i) => {
    el.classList.toggle("yes", cxT.ans[i] === 1); el.classList.toggle("no", cxT.ans[i] === 0); el.classList.toggle("unsaid", cxT.ans[i] === 2); el.classList.toggle("at", i === cxT.at);
    el.querySelector("[data-cx-y]").setAttribute("aria-pressed", cxT.ans[i] === 1); el.querySelector("[data-cx-n]").setAttribute("aria-pressed", cxT.ans[i] === 0); el.querySelector("[data-cx-u]").setAttribute("aria-pressed", cxT.ans[i] === 2);
  });
}
function cxStood(c, r) {                                 // where a concept stands after an answer
  for (const k of ["yes", "no", "next", "accuracy", "scenes", "checks", "reliability", "eyes", "unseen"]) c[k] = r[k];
  if (r.report) { c.trained = !!r.report.trained; cxS.looks.delete(c.slug); }       // what each notch shows is worked out anew
}
// one answer to one frame: 1 yes, 0 no, 2 can't tell, null takes it back (`was` says from what)
const cxSend = (slug, x, v, was) => { const un = v === 2 || (v == null && was === 2);
  return api(`/api/concepts/${encodeURIComponent(slug)}/${un ? "unclear" : "label"}`, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ key: x.key, t: x.t ?? x.time, scene_id: x.scene_id, rank: x.rank ?? null, ...(un ? { on: v === 2 } : { label: v ?? null }) }) }); };
function cxAnswer(i, v) {                                // the same answer again takes it back
  const x = cxT.items[i], slug = cxT.slug; if (!x) return;
  const was = cxT.ans[i], now = was === v ? undefined : v;
  cxT.ans[i] = now; cxT.at = i; clearTimeout(cxT.timer); cxPaint();
  const g = cxT.gen;
  cxT.saves = cxT.saves.then(async () => {               // one at a time, in the order you gave them
    try {
      const r = await cxSend(slug, x, now, was);
      const c = cxList.find((y) => y.slug === slug);
      if (c) {
        cxStood(c, r);
        if (cxT.slug === slug && c.accuracy != null) cxT.from ??= [c.accuracy, c.scenes];       // its first score: what the rest of this session is measured from
      }
    } catch (err) { toast(err.message, true); if (g === cxT.gen && cxT.ans[i] === now) cxT.ans[i] = was; }     // (answered again meanwhile: that one stands)
    if (cxT.slug === slug && $("#cx-count")) cxPaint();
  });
  cxAhead();
  if (cxLeft() === 0) cxT.timer = setTimeout(async () => { await cxT.saves; if (g === cxT.gen && cxOn() && cxLeft() === 0) cxMore(); }, 900);
}
const cxLeft = () => cxT.items.filter((_, i) => cxT.ans[i] === undefined).length;
function cxMove(i) {
  cxT.at = Math.max(0, Math.min(cxT.items.length - 1, i)); cxPaint();
  $(`#cx-teach .cx-cell[data-i="${cxT.at}"]`)?.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}
async function cxNext() {
  const q = cxT.queue.filter((s) => cxList.some((c) => c.slug === s)), n = q[(q.indexOf(cxT.slug) + 1) % q.length];
  const g = ++cxT.gen; clearTimeout(cxT.timer);
  if (n) { await cxT.saves; await loadConcepts(); if (cxOn() && g === cxT.gen) cxTeach(n); }      // unless you pressed Done meanwhile
}
async function cxDone(stay = false) {
  const slug = cxT.slug, home = !stay && cxT.home; cxT.home = "";
  clearTimeout(cxT.timer); cxT.gen++; cxT.slug = null; cxT.shown.clear();
  $("#concepts").classList.remove("teaching"); $("#cx-teach").hidden = true; $("#cx-teach").innerHTML = "";
  if (!cg.round || cg.d) cgRender();                      // it may have changed size while it was out of the way
  cxScroller().scrollTop = cxT.back;
  if (home && cxList.find((c) => c.slug === slug)?.trained) { showView("explore"); await cxT.saves; await loadConcepts(true); return findConcept(slug); }
  await cxT.saves; loadConcepts(true);
}
document.addEventListener("keydown", (e) => {            // (capture: before anything else closes on Esc)
  if (!cxOn() || curView !== "concepts" || !$("#viewer").hidden || !$("#cmdk").hidden || document.querySelector("dialog[open]")) return;
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.closest?.("input, select, textarea")) return;
  const k = e.key.toLowerCase(), step = { arrowright: 1, arrowleft: -1, arrowdown: cxT.cols, arrowup: -cxT.cols }[k];
  if (step) { e.preventDefault(); cxMove(cxT.at + step); }
  else if (e.repeat) return;
  else if (k === "y" || k === "n" || k === "s") {
    e.preventDefault();
    const i = cxT.at; cxAnswer(i, k === "y" ? 1 : k === "n" ? 0 : 2);
    if (cxT.ans[i] !== undefined && i < cxT.items.length - 1) cxMove(i + 1);
  } else if (k === "m") { e.preventDefault(); cxMore(); }
  else if (k === "escape") { e.preventDefault(); cxDone(); }
}, true);
document.addEventListener("click", async (e) => {
  if (e.target.closest("#cx-add")) {
    const v = $("#cx-new").value.trim(); if (!v) return;
    try { const c = await api("/api/concepts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: v, vr: cxVr }) });
      $("#cx-new").value = ""; await loadConcepts(true); cxTeach(c.slug); } catch (err) { toast(err.message, true); }
    return;
  }
  const row = e.target.closest("[data-cx]");
  if (row && e.target.closest("[data-cx-teach]")) return cxTeach(row.dataset.cx);
  if (row && e.target.closest("[data-cx-find]")) return findConcept(row.dataset.cx);
  if (row && e.target.closest("[data-cx-cat]")) {
    cat.view = ""; cat.tier = ""; cat.sortTouched = true; go("catalogue");
    await loadConcepts(); $("#cat-sort").value = "concept:" + row.dataset.cx; openCatalogue(); return;
  }
  if (e.target.closest("#cx-check")) return cxCheckup();
  if (row && e.target.closest("[data-cx-check]")) return cxCheckup(row.dataset.cx);
  if (e.target.closest("[data-cx-yesses]")) return cxYesses(row ? row.dataset.cx : cxT.slug);
  if (e.target.closest("[data-cx-ren]")) return cxRename(row ? row.dataset.cx : cxT.slug);
  if (row && e.target.closest("[data-cx-del]")) {
    if (!confirm(`Forget “${cxName(row.dataset.cx)}” and your marks for it?`)) return;
    try { await api(`/api/concepts/${encodeURIComponent(row.dataset.cx)}`, { method: "DELETE" }); } catch (err) { toast(err.message, true); }
    if (cxT.slug === row.dataset.cx) return cxDone();
    return loadConcepts(true);
  }
  if (e.target.closest("[data-cx-more]")) return cxMore();
  if (e.target.closest("[data-cx-next]")) return cxNext();
  if (e.target.closest("[data-cx-close]")) return cxDone();
  const ans = e.target.closest("[data-cx-y], [data-cx-n], [data-cx-u]");
  if (ans) cxAnswer(+ans.closest(".cx-cell").dataset.i, ans.hasAttribute("data-cx-y") ? 1 : ans.hasAttribute("data-cx-u") ? 2 : 0);
});
$("#cx-new")?.addEventListener("keydown", (e) => { if (e.key === "Enter") $("#cx-add").click(); });

// --- another name for a concept, and its yes frames to look over when it has shifted ---------------
async function cxRename(slug) {
  const c = cxList.find((x) => x.slug === slug); if (!c || $("#cx-ren")) return;
  const dlg = document.createElement("dialog"), off = new Set(); dlg.id = "cx-ren"; dlg.className = "dlg"; dlg.setAttribute("aria-label", `Rename ${c.name}`);
  let frames = [], busy = false;
  dlg.innerHTML = `<form><h2>Rename “${esc(c.name)}”${cxTag(c)}</h2>
      <input id="cx-ren-n" value="${esc(c.name)}" maxlength="60" autocomplete="off" aria-label="New name" aria-describedby="cx-ren-e" /><p id="cx-ren-e" role="alert"></p>
      <div class="cx-ren-f" hidden><p class="small"><b>Has it shifted?</b> These are the frames you said yes to, newest first. Click any that don't fit the new name and they become no's.</p><div class="cx-ren-g"></div></div>
      <div class="row"><button class="btn pri" type="submit">Rename</button><button class="btn ghost" type="button" data-x>Cancel</button><span class="faint small">Everything it learned stays.</span></div></form>`;
  document.body.append(dlg);
  const inp = dlg.querySelector("input"), go = dlg.querySelector("[type=submit]"), err = dlg.querySelector("#cx-ren-e");
  const label = () => { go.textContent = off.size ? `Rename, and ${off.size} to no` : "Rename"; };
  const send = (body) => api(`/api/concepts/${encodeURIComponent(slug)}/rename`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  dlg.addEventListener("close", () => dlg.remove());
  dlg.addEventListener("cancel", (e) => { if (busy) e.preventDefault(); });
  inp.addEventListener("input", () => { err.textContent = ""; });
  dlg.addEventListener("click", (e) => {
    if (e.target.closest("[data-x]") && !busy) return dlg.close();
    const b = e.target.closest("[data-ren]"); if (!b || busy) return;
    const i = +b.dataset.ren; off.has(i) ? off.delete(i) : off.add(i);
    b.classList.toggle("no", off.has(i)); b.setAttribute("aria-pressed", off.has(i)); label();
  });
  dlg.querySelector("form").addEventListener("submit", async (e) => {
    e.preventDefault(); if (busy) return;
    const name = inp.value.trim();
    if (!name) { err.textContent = "Give it a name first."; return inp.focus(); }
    if (name === c.name && !off.size) return dlg.close();
    busy = true; go.disabled = true; if (off.size) go.textContent = "Learning…";
    try {
      const r = await send({ name, no: [...off].map((i) => [frames[i].key, frames[i].t]) });
      dlg.close(); await cxRenamed(slug, r.was, r.name);
      vmenuUndo(r.name === r.was ? `“${r.name}”: ${plural(r.turned, "frame")} switched to no.` : `“${r.was}” is now “${r.name}”${r.turned ? `, ${plural(r.turned, "frame")} switched to no` : ""}.`,
        async () => { await send(r.undo); await cxRenamed(slug, r.name, r.was); });
    } catch (x) { err.textContent = x.message; busy = false; go.disabled = false; label(); inp.focus(); }
  });
  dlg.showModal(); inp.focus(); inp.select();
  try { frames = (await api(`/api/concepts/${encodeURIComponent(slug)}/yes`)).frames; } catch { return; }          // the name can be changed without them
  if (!dlg.open || !frames.length) return;
  dlg.querySelector(".cx-ren-g").innerHTML = frames.map((x, i) => `<button type="button" class="cx-cell cg-cell" data-ren="${i}" aria-pressed="false"><img data-lsrc="${x.thumb}&size=640" alt="Yes frame ${i + 1}" /></button>`).join("");
  dlg.querySelector(".cx-ren-f").hidden = false;
}
async function cxRenamed(slug, was, now) {               // everywhere the old name was still showing, or waiting in a box
  if (cxM.name === was) cxM.name = now; if (cg.name === was) cg.name = now; if (cxR.name === was) cxR.name = now;
  hl.facetCache.clear(); hl.facetsFor = null;
  for (const v of [$("#rv-v"), $("#viewer-v")]) if (v && cxlOn && cxlW.get(v)) cxlGet(v, true).catch(() => {});
  await loadConcepts(true);
  if (!cg.round) await cgLoad(); else if (cg.round.slug === slug) { cg.round.name = now; cgRender(); }
  if (cxT.slug === slug) { const c = cxList.find((x) => x.slug === slug), h = $("#cx-teach .cx-top h2"); if (c && h) { h.title = c.name; h.innerHTML = esc(c.name) + cxTag(c); $("#cx-teach .cx-strip").innerHTML = cxStrip(c); cxPaint(); } }
}

// --- how strict a concept is: where "shows it" starts, everywhere it's used ------------------------------
const cxS = { looks: new Map(), n: {}, saves: null, kept: new Map() };                  // what each notch would show, asked for when you touch a slider
const cxStrictRow = (c) => (!c.trained ? "" : `<div class="cx-str ${c.done ? "lock" : ""}" data-cx-str="${esc(c.slug)}" title="${c.done ? "Click ✓ Done to reopen it and change this. " : ""}Where “shows it” starts: in Find, the megaboard, recipes and the player. What it learned and its score stay the same.">
  <span class="faint">Fewer, surer</span><input type="range" min="-5" max="5" step="1" value="${-(c.strict || 0)}" aria-label="How strict ${esc(c.name)} is${c.done ? ". Locked while it's done" : ""}" ${c.done ? "disabled" : ""} /><span class="faint">More, looser</span>
  <span class="cx-str-n">${c.done ? "Locked while it's Done" : ""}</span><span class="cx-str-f"></span></div>`);
// how long an action has to be on screen before a scene has it
const CX_SECS = [[0, "A moment"], [5, "5 s"], [10, "10 s"], [30, "30 s"], [60, "1 min"]];
const cxTimeRow = (c) => (!c.trained || c.bucket !== "action" ? "" : `<div class="cx-tm ${c.done ? "lock" : ""}" data-cx-tm="${esc(c.slug)}" title="${c.done ? "Click ✓ Done to reopen it and change this. " : ""}A scene has it when it stays on screen this long. A short dip doesn't break it.">
  <span class="faint">On screen for at least</span><div class="seg cx-bk" role="group" aria-label="How long ${esc(c.name)} has to be on screen">${CX_SECS.map(([k, n]) => `<button data-tm="${k}" class="${(c.secs || 0) === k ? "on" : ""}" aria-pressed="${(c.secs || 0) === k}" ${c.done ? "disabled" : ""}>${n}</button>`).join("")}</div></div>`);
function cxTimePaint(c) {
  document.querySelectorAll(`[data-cx-tm="${CSS.escape(c.slug)}"] [data-tm]`).forEach((x) => { const on = +x.dataset.tm === (c.secs || 0); x.classList.toggle("on", on); x.setAttribute("aria-pressed", on); });
}
document.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-tm]"), row = b?.closest("[data-cx-tm]"); if (!row) return;
  const slug = row.dataset.cxTm, c = cxList.find((x) => x.slug === slug), was = c?.secs || 0, to = +b.dataset.tm; if (!c) return;
  const seq = c._tm = (c._tm || 0) + 1; c.secs = to; cxTimePaint(c);
  try { await cxkPost(`/api/concepts/${encodeURIComponent(slug)}/secs`, { value: to }); }
  catch (err) { toast(err.message, true); if (c._tm === seq) { c.secs = was; cxTimePaint(c); loadConcepts(true); } return; }
  if (c._tm !== seq) return;
  c.untimed = false; cxS.looks.delete(slug);
  document.querySelectorAll(`[data-cx-str="${CSS.escape(slug)}"]`).forEach((x) => cxStrictShow(x));
  await cxStrictUsed(slug);
});
// how strict it is changed: what goes by it follows
async function cxStrictUsed(slug, last = () => true) {
  hl.facetCache.clear(); hl.facetsFor = null;
  for (const v of [$("#rv-v"), $("#viewer-v")]) if (v && cxlShow(v) && cxlW.get(v)?.d) cxlGet(v, true).catch(() => {});
  const s = fdStep();                                      // its own page: the results follow
  if (last() && curView === "explore" && s?.kind === "concept" && s.slug === slug && !s.teach) await fdRun(true);
  else if (s?.kind === "concept" && s.slug === slug && !s.teach) s.items = null;
}
const cxStrOf = (slug) => document.querySelector(`[data-cx-str="${CSS.escape(slug)}"]`);
async function cxStrictLook(slug) {
  const hit = cxS.looks.get(slug); if (hit) return hit;
  const ask = (async () => {
    for (let k = 0; k < 40; k++) {
      const d = await apiKeep(`/api/concepts/${encodeURIComponent(slug)}/strict`, () => !!cxStrOf(slug), () => document.querySelectorAll(`[data-cx-str="${CSS.escape(slug)}"] .cx-str-n`).forEach((n) => { n.textContent = BUSY; }));
      if (!d.pending) return d;
      if (d.loading) throw new Error("Peaks is still loading your library's frames");
      await new Promise((ok) => setTimeout(ok, 1000));
    }
    throw new Error("Still working it out. Try again in a minute");
  })();
  cxS.looks.set(slug, ask); ask.catch(() => cxS.looks.delete(slug));
  return ask;
}
async function cxStrictShow(row) {
  const slug = row.dataset.cxStr, n = row.querySelector(".cx-str-n");
  if (!n.textContent) n.textContent = "Counting…";
  let d; try { d = await cxStrictLook(slug); } catch (e) { n.textContent = e.message; return; }
  if (!row.isConnected || row.classList.contains("lock")) return;
  const v = -row.querySelector("input").value, s = d.steps.find((x) => x.v === v), mid = d.steps.find((x) => x.v === 0);
  const top = row.closest(".fd-c"), still = top || row.closest("#cx-count") && innerWidth > 800;      // there it has its own place, so nothing moves
  n.innerHTML = `<b>${plural(s.scenes, "scene")}</b>${v ? ` <span class="faint">(${mid.scenes.toLocaleString()} in the middle)</span>` : ""}${s.edge.length && !still ? '<br><span class="faint">The last ones that still count:</span>' : ""}`;
  if (top) { if (cxS.moving === slug) fdEdge(top, s.edge); return; }
  row.querySelector(".cx-str-f").innerHTML = s.edge.map((f) => `<img data-lsrc="${esc(f.thumb)}&size=480" alt="" />`).join("");
  if (row.closest("#cx-count") && !still) cxRefit();     // while teaching nothing should need scrolling
}
document.addEventListener("input", (e) => { const row = e.target.closest?.("[data-cx-str]"); if (row) { cxS.moving = row.dataset.cxStr; cxStrictShow(row); } });
function cxStrictRest(row) {                             // you've let go: your yes frames come back
  cxS.moving = null;
  const top = row.closest(".fd-c"); if (top?.isConnected && !top.querySelector(".fd-edge").hidden) fdEdge(top, null);
}
document.addEventListener("pointerup", () => {           // back where it started: nothing changed, so nothing is saved
  const row = cxS.moving && document.querySelector(`.fd-c [data-cx-str="${CSS.escape(cxS.moving)}"]`); if (!row) return;
  setTimeout(() => { if (cxS.moving && !cxS.busy) cxStrictRest(row); }, 600);
});
document.addEventListener("pointerdown", (e) => { const row = e.target.closest?.("[data-cx-str]"); if (row && e.target.matches("input")) cxStrictShow(row); });
document.addEventListener("change", async (e) => {
  const row = e.target.closest?.("[data-cx-str]"); if (!row) return;
  const slug = row.dataset.cxStr, value = -e.target.value || 0, c = cxList.find((x) => x.slug === slug);
  const n = (cxS.n[slug] = (cxS.n[slug] || 0) + 1), last = () => cxS.n[slug] === n;
  if (c) { if (!cxS.kept.has(slug)) cxS.kept.set(slug, c.strict || 0); c.strict = value; }      // shown at once; `kept`: what's saved, if it fails
  cxS.busy = (cxS.busy || 0) + 1; cxS.moving = null;     // (moved again meanwhile: "input" says so)
  try {
    await (cxS.saves = (cxS.saves || Promise.resolve()).catch(() => {}).then(() => last() && api(`/api/concepts/${encodeURIComponent(slug)}/strict`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ value }) })));      // one at a time, so the last one wins
    await cxStrictUsed(slug, last);
  } catch (err) { toast(err.message, true); if (c && last()) { c.strict = cxS.kept.get(slug); e.target.value = -c.strict; cxStrictShow(row); loadConcepts(true); } }      // (done on another screen: it locks here too)
  cxS.busy--; if (last()) cxS.kept.delete(slug);
  if (last() && !cxS.moving) cxStrictRest(row);
});

// --- the check-up: marks that don't fit, concepts that are the same thing. It asks; you answer ---------------
const cxkPost = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
async function cxCheckup(only = null) {
  if ($("#cxk")) return;
  const dlg = document.createElement("dialog"); dlg.id = "cxk"; dlg.className = "dlg"; dlg.setAttribute("aria-label", "Check-up");
  dlg.innerHTML = `<div class="cxk-h"><h2>Check-up</h2><button class="btn ghost" data-x>Close</button></div><div class="cxk-b" tabindex="-1"><p class="dim">Looking…</p></div>`;
  document.body.append(dlg); dlg.showModal();
  let d = null, busy = false, timer = 0, dirty = false, asked = false; const off = new Set();
  const box = dlg.querySelector(".cxk-b"), id = (s, m) => `${s}|${m.key}|${m.t}`;
  dlg.addEventListener("close", () => { clearTimeout(timer); dlg.remove(); if (dirty) loadConcepts(true).then(() => { if (cxOn()) cxPaint(); }); });
  dlg.addEventListener("cancel", (e) => { if (busy) e.preventDefault(); });
  const cell = (s, m) => { const now = off.has(id(s, m)) ? 1 - m.label : m.label;
    return `<button class="cx-cell cxk-m ${now ? "yes" : "no"}" data-m="${esc(id(s, m))}" title="Click to switch"><img data-lsrc="${esc(m.thumb)}&size=640" alt="" /><span>${off.has(id(s, m)) ? `Now ${now ? "yes" : "no"}` : `You said ${now ? "yes" : "no"}`}</span></button>`; };
  const pics = (slug) => cxStrip(cxList.find((c) => c.slug === slug) || {});
  const draw = () => {
    const cs = d.concepts.filter((c) => !only || c.slug === only), same = d.same.filter((x) => !only || [x.a.slug, x.b.slug].includes(only)), at = box.scrollTop;
    const part = (c) => `<section data-s="${esc(c.slug)}"><h3>${esc(c.name)}</h3>
      ${c.odd.length || c.pairs.length ? `<p class="small">Click a frame to switch its answer. What you leave is kept, and Peaks won't ask about it again.</p>` : ""}
      ${c.pairs.length ? `<p class="faint small">Almost the same picture, opposite answers:</p><div class="cxk-g">${c.pairs.map((p) => `<div class="cxk-p">${p.map((m) => cell(c.slug, m)).join("")}</div>`).join("")}</div>` : ""}
      ${c.odd.length ? `<p class="faint small">These don't fit the rest of your marks:</p><div class="cxk-g">${c.odd.map((m) => cell(c.slug, m)).join("")}</div>` : ""}
      ${c.odd.length || c.pairs.length ? `<div class="row"><button class="btn pri sm" data-save>${(() => { const n = [...c.odd, ...c.pairs.flat()].filter((m) => off.has(id(c.slug, m))).length; return n ? `Switch ${n}, keep the rest` : "They're all right"; })()}</button></div>` : ""}
      ${c.drift ? `<p class="small"><b>Has it become two things?</b> Your first yes frames and your latest ones look like different things.</p><div class="row"><button class="btn sm" data-look>Look them over</button><button class="btn sm ghost" data-driftok>It's fine</button></div>` : ""}</section>`;
    const over = (x) => { const [k, g] = x.a.yes >= x.b.yes ? [x.a, x.b] : [x.b, x.a];
      return `<section data-a="${esc(k.slug)}" data-b="${esc(g.slug)}"><h3>${esc(k.name)} and ${esc(g.name)}</h3><p class="small">They show the same thing: of the frames that have either, ${cxPc(x.share)}% have both. Merging puts all your marks in one, and your recipes follow.</p>
        <div class="cxk-o">${[k, g].map((y) => `<div><b>${esc(y.name)}</b> <span class="faint small">${plural(y.yes, "yes frame")}</span><div>${pics(y.slug)}</div></div>`).join("")}</div>
        <div class="row"><button class="btn sm pri" data-merge="ab">Merge into ${esc(k.name)}</button><button class="btn sm" data-merge="ba">Merge into ${esc(g.name)}</button><button class="btn sm ghost" data-apart>Keep both</button></div></section>`; };
    const busyNow = d.stale || !d.ready;
    box.innerHTML = (cs.length || same.length ? cs.map(part).join("") + same.map(over).join("")
      : `<p class="dim">${d.loading ? "Peaks is still loading your library's frames. Try again in a minute." : busyNow ? "Going over your marks… This takes a minute or two the first time." : `Nothing to fix${only ? "" : cxVr ? " in your VR concepts" : " in your Flat concepts"}. Your marks agree with each other.`}</p>`)
      + (busyNow && !d.loading && (cs.length || same.length) ? '<p class="faint small">Still going over some of your concepts…</p>' : "");
    box.scrollTop = at;
  };
  const load = async () => {
    clearTimeout(timer);
    let n; try { n = await apiKeep(`/api/concepts-checkup?vr=${cxVr}`, () => dlg.open, () => { if (!d) box.innerHTML = `<p class="dim">${BUSY}</p>`; }); } catch (e) { box.innerHTML = `<p class="dim">${esc(e.message)}</p>`; return; }
    if (!dlg.open) return;
    if (!busy) { d = n; draw(); }                        // (what you switched but didn't save stays switched)
    if ((n.stale || !n.ready) && !n.loading) {
      if (!asked) { asked = true; api("/api/highlights/warm", { method: "POST" }).catch(() => {}); }
      const again = () => { if (dlg.open) document.hidden ? (timer = setTimeout(again, 3000)) : load(); };
      timer = setTimeout(again, 3000);
    }
  };
  const done = async (btn, say, fn, undo) => {           // one answer: saved, gone from the list, and it can be taken back
    if (busy) return; busy = true; btn.disabled = true; const was = btn.textContent; btn.textContent = say;
    try { const r = await fn(); dirty = true; cxS.looks.clear(); busy = false; await loadConcepts(true); await load(); undo(r); }
    catch (e) { toast(e.message, true); btn.disabled = false; btn.textContent = was; }
    busy = false;
  };
  const back = async (path, body) => { await cxkPost(path, body); cxS.looks.clear(); await loadConcepts(true); if (dlg.open) await load(); };
  dlg.addEventListener("click", (e) => {
    if (e.target.closest("[data-x]")) return busy ? undefined : dlg.close();
    if (busy) return;
    const m = e.target.closest("[data-m]");
    if (m) { const k = m.dataset.m; off.has(k) ? off.delete(k) : off.add(k); draw(); box.querySelector(`[data-m="${CSS.escape(k)}"]`)?.focus({ preventScroll: true }); return; }
    const s = e.target.closest("section"), b = e.target.closest("button"); if (!s || !b) return;
    const c = d.concepts.find((x) => x.slug === s.dataset.s), slug = c?.slug;
    if (b.matches("[data-save]")) {
      const all = [...c.odd, ...c.pairs.flat()], sw = all.filter((x) => off.has(id(slug, x))), at = (v) => sw.filter((x) => x.label === v).map((x) => [x.key, x.t]);
      return done(b, sw.length ? "Learning…" : "Saving…", () => cxkPost("/api/concepts-checkup", { slug, no: at(1), yes: at(0), fine: all.filter((x) => !sw.includes(x)).map((x) => [x.key, x.t, x.label]) }),
        (r) => { sw.forEach((x) => off.delete(id(slug, x))); cxkUndo(r.turned ? `${plural(r.turned, "mark")} switched for “${r.name}”.` : `“${r.name}”: kept as they are.`, () => back("/api/concepts-checkup", r.undo)); });
    }
    if (b.matches("[data-look]")) { dlg.close(); return cxRename(slug); }
    if (b.matches("[data-driftok]")) return done(b, "Saving…", () => cxkPost("/api/concepts-checkup", { slug, drift_ok: true }), (r) => cxkUndo(`“${r.name}” is fine as it is.`, () => back("/api/concepts-checkup", r.undo)));
    if (b.matches("[data-apart]")) { const { a, b: g } = s.dataset; return done(b, "Saving…", () => cxkPost("/api/concepts-checkup", { a, b: g }), () => cxkUndo("Kept both.", () => back("/api/concepts-checkup", { a, b: g, same: true }))); }
    if (b.matches("[data-merge]")) {
      const [keep, gone] = b.dataset.merge === "ab" ? [s.dataset.a, s.dataset.b] : [s.dataset.b, s.dataset.a];
      return done(b, "Merging…", () => cxkPost("/api/concepts-merge", { keep, gone }), (r) => cxkUndo(`“${r.gone}” is part of “${r.name}” now.`, () => back("/api/concepts-merge", { undo: r.undo })));
    }
  });
  await loadConcepts(); await load();
}
// --- actions have to stay on screen for a while: what that means for the sliders you've set -----------
async function cxTimes() {
  if ($("#cxk")) return;
  const dlg = document.createElement("dialog"); dlg.id = "cxk"; dlg.className = "dlg"; dlg.setAttribute("aria-label", "Action sliders to check");
  dlg.innerHTML = `<div class="cxk-h"><h2>Action sliders to check</h2><button class="btn ghost" data-x>Close</button></div>
    <p class="dim small">An action now has to stay on screen for a while (10 seconds to start with), so a wrong frame here and there no longer counts, and the slider doesn't have to keep those out. For each one, this is the setting that keeps about as many scenes as count now. Until you choose, two frames are enough.</p><div class="cxk-b" tabindex="-1"><p class="dim">Looking…</p></div>`;
  document.body.append(dlg); dlg.showModal();
  let d = null, busy = false, timer = 0, dirty = false, asked = false; const box = dlg.querySelector(".cxk-b");
  dlg.addEventListener("close", () => { clearTimeout(timer); dlg.remove(); if (dirty) { hl.facetCache.clear(); hl.facetsFor = null; loadConcepts(true); } });
  const n = (x) => plural(x, "scene"), pics = (t, xs) => (xs.length ? `<div><b>${t}</b><div>${xs.map((f) => `<img data-lsrc="${esc(f.thumb)}&size=480" alt="" />`).join("")}</div></div>` : "");
  const one = (x) => { const by = x.strict - x.to, at = `${Math.abs(by)} ${Math.abs(by) === 1 ? "step" : "steps"} toward “${by > 0 ? "More, looser" : "Fewer, surer"}”`;
    return `<section data-s="${esc(x.slug)}"><h3>${esc(x.name)}${x.vr ? ' <span class="cx-vr">VR</span>' : ""}${x.done ? ' <span class="cx-tick small">✓ Done</span>' : ""}</h3>
      <p class="small">Counts now: <b>${n(x.now)}</b>. ${by ? `With ${d.secs} seconds, and the slider ${at}: <b>${n(x.then)}</b>. <span class="faint">With your slider where it is: ${n(x.mine)}.</span>` : `With ${d.secs} seconds, your slider fits where it is: <b>${n(x.then)}</b>.`}</p>
      ${x.join.length || x.drop.length ? `<div class="cxk-o">${pics("Would join", x.join)}${pics("Would drop out", x.drop)}</div>` : ""}
      <div class="row"><button class="btn sm pri" data-use>${by ? "Use it" : "OK"}</button>${by ? '<button class="btn sm ghost" data-keep>Keep mine</button>' : ""}</div></section>`; };
  const load = async () => {
    clearTimeout(timer);
    let r; try { r = await apiKeep("/api/concepts-times", () => dlg.open, () => { if (!d) box.innerHTML = `<p class="dim">${BUSY}</p>`; }); } catch (e) { box.innerHTML = `<p class="dim">${esc(e.message)}</p>`; return; }
    if (!dlg.open) return;
    const at = box.scrollTop, same = d && JSON.stringify(d) === JSON.stringify(r); d = r;
    if (!same) { box.innerHTML = (r.items.map(one).join("") || (r.waiting ? "" : '<p class="dim">All done. You can change the time on each action\'s own page.</p>'))
      + (r.waiting ? `<p class="faint small">Still working out ${plural(r.waiting, r.items.length ? "more" : "action").replace("mores", "more")}…</p>` : ""); box.scrollTop = at; }
    if (r.waiting) {
      if (!asked) { asked = true; api("/api/highlights/warm", { method: "POST" }).catch(() => {}); }
      const again = () => { if (dlg.open) document.hidden || busy ? (timer = setTimeout(again, 3000)) : load(); };
      timer = setTimeout(again, 3000);
    }
  };
  dlg.addEventListener("cancel", (e) => { if (busy) e.preventDefault(); });
  dlg.addEventListener("click", async (e) => {
    if (e.target.closest("[data-x]")) return busy ? undefined : dlg.close();
    const b = e.target.closest("[data-use], [data-keep]"), slug = b?.closest("[data-s]").dataset.s, x = d?.items.find((i) => i.slug === slug); if (!x || busy) return;
    busy = b.disabled = true; const use = b.matches("[data-use]");
    try {
      await cxkPost("/api/concepts-times", { slug, use, to: x.to }); dirty = true; cxS.looks.delete(slug); await load();
      cxkUndo(use && x.to !== x.strict ? `“${x.name}”: slider moved, ${d.secs} seconds on screen.` : `“${x.name}”: your slider, ${d.secs} seconds on screen.`, async () => { await cxkPost("/api/concepts-times", { slug, undo: true }); cxS.looks.delete(slug); await loadConcepts(true); if (dlg.open) await load(); });
    } catch (err) { toast(err.message, true); b.disabled = false; }
    busy = false;
  });
  await load();
}
function cxkUndo(msg, undo, dlg = $("#cxk")) {           // a toast sits under an open box, so it moves into it
  vmenuUndo(msg, undo); const t = $("#toast"); if (!dlg?.open) return;
  const home = t.parentElement; if (home === dlg) return;
  dlg.append(t); dlg.addEventListener("close", () => document.body.append(t), { once: true });
}

// --- every frame you said yes to: take some out, or make them no's -----------------------------------
async function cxYesses(slug) {
  const c = cxList.find((x) => x.slug === slug); if (!c || $("#cxy")) return;
  const dlg = document.createElement("dialog"), off = new Set(), url = `/api/concepts/${encodeURIComponent(slug)}`, id = (x) => `${x.key}|${x.t}`;
  dlg.id = "cxy"; dlg.className = "dlg"; dlg.setAttribute("aria-label", `Yes frames of ${c.name}`);
  dlg.innerHTML = `<div class="cxk-h"><h2></h2><button class="btn ghost" data-x>Close</button></div><p class="small">Click the ones that don't belong, then remove them or switch them to no.</p>
    <div class="cxy-o"><div class="seg" role="group" aria-label="Order"><button data-odd="" class="on" aria-pressed="true">Newest first</button><button data-odd="1" aria-pressed="false" title="The ones least like your other yes frames come first">Oddest first</button></div><span class="small faint" role="status"></span></div>
    <div class="cxk-b" tabindex="-1"><p class="dim">Loading…</p></div>
    <div class="cxy-f"><button class="btn del" data-rm disabled>Remove</button><button class="btn" data-no disabled>Switch to no</button><button class="btn ghost" data-clear hidden>Clear</button><span class="small" role="status"></span></div>`;
  document.body.append(dlg);
  const box = dlg.querySelector(".cxk-b"), [rm, no, clear, say] = ["[data-rm]", "[data-no]", "[data-clear]", ".cxy-f span"].map((s) => dlg.querySelector(s));
  let frames = [], busy = false, least = 3, odd = false, turn = 0;
  const bar = () => {
    const n = off.size, left = frames.length - n;
    dlg.querySelector("h2").innerHTML = `${esc(c.name)}${cxTag(c)} <span class="faint">${plural(frames.length, "yes frame")}</span>`;
    rm.disabled = no.disabled = busy || !n; clear.hidden = !n || busy;
    rm.textContent = n ? `Remove ${n}` : "Remove"; no.textContent = n ? `Switch ${n} to no` : "Switch to no";
    say.textContent = n && c.trained && left < least ? `That leaves ${left} yes. It needs ${least}, so “${c.name}” stops working until you add more.` : n ? "Remove forgets your answer. No teaches Peaks it's wrong." : "";
  };
  const draw = () => { box.innerHTML = frames.length ? `<div class="cxk-g">${frames.map((x, i) => `<button class="cx-cell cxk-m cxy-m" data-y="${i}" aria-pressed="false"><img data-lsrc="${esc(x.thumb)}&size=640" alt="Yes frame ${i + 1}" />${x.fit != null || x.gone ? `<em class="cx-guess">${[x.fit != null ? cxPc(x.fit) + "% like the rest" : "", x.gone ? "Scene deleted" : ""].filter(Boolean).join(" · ")}</em>` : ""}<span>Selected</span></button>`).join("")}</div>` : '<p class="dim">No yes frames left.</p>'; };
  const load = async () => { const g = ++turn, d = await api(url + "/yes" + (odd ? "?odd=true" : "")); if (g !== turn) return; frames = d.frames; least = d.least; const have = new Set(frames.map(id)); for (const k of off) if (!have.has(k)) off.delete(k); };
  const paint = () => { box.querySelectorAll("[data-y]").forEach((b) => { const on = off.has(id(frames[+b.dataset.y])); b.classList.toggle("sel", on); b.setAttribute("aria-pressed", on); }); bar(); };
  const after = async () => {                            // the card, the teaching line and the player follow
    cxS.looks.clear(); hl.facetCache.clear(); hl.facetsFor = null;
    await loadConcepts(true); Object.assign(c, cxList.find((x) => x.slug === slug) || {});
    if (cxOn() && cxT.slug === slug) { const s = $("#cx-teach .cx-strip"); if (s) s.innerHTML = cxStrip(c); cxPaint(); }
    if (dlg.open) { const at = box.scrollTop; await load(); draw(); paint(); box.scrollTop = at; }
  };
  const run = async (btn, path, body, msg, back) => {
    if (busy || !off.size) return; busy = true; bar(); btn.textContent = "Learning…";
    try {
      const r = await cxkPost(url + path, body); off.clear(); busy = false; await after();
      cxkUndo(msg(r), async () => { await cxkPost(url + path, back(r)); await after(); }, dlg);
    } catch (e) { toast(e.message, true); }
    busy = false; bar();
  };
  dlg.addEventListener("close", () => dlg.remove());
  dlg.addEventListener("cancel", (e) => { if (busy) e.preventDefault(); });
  dlg.addEventListener("click", (e) => {
    if (busy) return;
    if (e.target.closest("[data-x]")) return dlg.close();
    const o = e.target.closest("[data-odd]"), said = dlg.querySelector(".cxy-o span");
    if (o) {
      if (odd === !!o.dataset.odd) return;
      odd = !!o.dataset.odd; dlg.querySelectorAll("[data-odd]").forEach((x) => { const on = !!x.dataset.odd === odd; x.classList.toggle("on", on); x.setAttribute("aria-pressed", on); });
      said.textContent = odd ? "Comparing each with the others…" : "";
      return load().then(() => { draw(); paint(); box.scrollTop = 0; said.textContent = !odd ? "" : frames.some((x) => x.fit != null) ? "Odd isn't wrong: a rare look counts too. You decide." : "It takes a few yes and no answers from different scenes to compare them."; }, (err) => { said.textContent = err.message; });
    }
    const b = e.target.closest("[data-y]");
    if (b) { const k = id(frames[+b.dataset.y]); off.has(k) ? off.delete(k) : off.add(k); return paint(); }
    if (e.target.closest("[data-clear]")) { off.clear(); return paint(); }
    const picked = frames.filter((x) => off.has(id(x))).map((x) => [x.key, x.t]);
    if (e.target.closest("[data-rm]")) return run(rm, "/unmark", { frames: picked }, (r) => `${plural(r.changed, "yes frame")} removed from “${r.name}”.`, (r) => ({ undo: r.undo }));
    if (e.target.closest("[data-no]")) return run(no, "/rename", { name: c.name, no: picked }, (r) => `${plural(r.turned, "frame")} switched to no for “${r.name}”.`, (r) => r.undo);
  });
  dlg.showModal(); bar();
  try { await load(); draw(); paint(); } catch (e) { box.innerHTML = `<p class="dim">${esc(e.message)}</p>`; }
}

// --- browse random frames, pick the ones that show something, and name it -----------
document.addEventListener("input", (e) => { if (e.target.id === "cxr-name") cxR.name = e.target.value; });
const cxR = { items: [], sel: new Set(), name: "", rest: false };
async function cxBrowse() {
  const box = $("#cx-rand"); if (!box) return;
  box.hidden = false;
  box.innerHTML = '<p class="dim">Picking random frames from your library…</p>';
  try { cxR.items = await api(`/api/concepts-random?n=24&vr=${cxVr}`); } catch (e) { box.innerHTML = `<p class="dim">${esc(e.message)}</p>`; return; }
  cxR.sel.clear(); cxR.n = 0;
  cxRender();
  box.scrollIntoView({ block: "start" });
}
function cxRfit() {
  const box = $("#cx-rand"), grid = box.querySelector(".cx-grid"); if (!grid?.clientWidth || innerWidth <= 800) return;
  const room = cxRoom(grid, box, 24, grid.offsetTop - box.offsetTop + 8);
  if (!cxR.n) {
    cxR.n = cxFit(...room, { least: 6, most: cxR.items.length }).n; cxR.items = cxR.items.slice(0, cxR.n);
    grid.querySelectorAll(".cx-cell").forEach((c, i) => { if (i >= cxR.n) c.remove(); });
  }
  cxLay(grid, cxFit(...room, { n: cxR.items.length }));
}
new ResizeObserver(() => { clearTimeout(cxT.rs); cxT.rs = setTimeout(() => {      // the window changed: the same frames, refitted
  if (!$("#concepts").classList.contains("active")) return;
  if (cxOn()) cxRefit(); else { cgFit(); if (!$("#cx-rand").hidden) cxRfit(); }
}, 80); }).observe(cxScroller());
function cxRender() {
  const box = $("#cx-rand"); if (!box) return;
  box.innerHTML = `<div class="cx-teach-h"><b>Pick the frames that show something, then name it</b>
      <span class="faint small">Click to pick · ${cxR.sel.size} picked</span><span class="grow"></span>
      <button class="btn sm" data-cxr-more>🎲 New frames</button><button class="btn sm ghost" data-cxr-close>Close</button></div>
    <div class="cx-grid two">${cxR.items.map((x, i) => `<div class="cx-cell cxr ${cxR.sel.has(i) ? "yes" : ""}" data-cxr="${i}"><img data-lsrc="${cxPic(x, 900)}" alt="" />${likeDot(i)}</div>`).join("")}</div>
    <div class="row cxr-bar">${cxpBox("cxr-name", cxR.name, "Name it: new, or one you have")}
      <label class="small"><input type="checkbox" id="cxr-rest" ${cxR.rest ? "checked" : ""} /> the rest are <b>not</b> it</label>
      <button class="btn pri sm" data-cxr-save ${cxR.sel.size ? "" : "disabled"}>Save ${cxR.sel.size || ""} as yes</button></div>`;
  cxRfit();
}
document.addEventListener("click", async (e) => {
  if (e.target.closest("#cx-browse")) return cxBrowse();
  if (e.target.id === "cxr-rest") { cxR.rest = e.target.checked; return; }
  const cell = e.target.closest("[data-cxr]");
  if (cell) {
    const i = +cell.dataset.cxr;
    cxR.sel.has(i) ? cxR.sel.delete(i) : cxR.sel.add(i);
    cxRender();
    return;
  }
  if (e.target.closest("[data-cxr-more]")) return cxBrowse();
  if (e.target.closest("[data-cxr-close]")) { $("#cx-rand").hidden = true; return; }
  if (e.target.closest("[data-cxr-save]")) {
    const name = ($("#cxr-name")?.value || "").trim();
    if (!name) { toast("Give it a name first", true); $("#cxr-name")?.focus(); return; }
    const rest = $("#cxr-rest")?.checked;
    const items = cxR.items.map((x, i) => ({ ...x, label: cxR.sel.has(i) ? 1 : 0 })).filter((x) => x.label || rest);
    try {
      const r = await api("/api/concepts-mark", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, items, vr: cxVr }) });
      toast(`“${r.name}”: ${r.yes} yes · ${r.no} no${r.report && r.report.trained ? " — trained" : ""}`);
      await loadConcepts(true);
      cxBrowse();                                          // a fresh set: keep going, or switch names
    } catch (err) { toast(err.message, true); }
  }
});

// --- Discover: Peaks finds the pattern, you name it ---------------------------------------
const cg = { d: null, no: new Set(), name: "", round: null, busy: false, timer: null };
const cgN = () => (innerWidth > 800 ? 24 : 12);          // asked for; what fits of them is shown
function cgFit() {                                       // Discover: frames, name and buttons on one screen
  if (cg.wall) return cgWallFit();
  const grid = $("#cg .cg-grid"), all = cg.round || cg.d?.group; if (!grid || !all || !grid.clientWidth || innerWidth <= 800) return;
  const room = cxRoom(grid, $("#cg"), 4);
  const bar = $("#cg .cg-bar"); if (bar) bar.style.bottom = `-${getComputedStyle(cxScroller()).paddingBottom}`;     // it sticks to the window's edge, not over the last row
  if (!cg.round && cg.fitFor !== all.id) {               // a new batch: as many as fit. After that, the same ones
    const f = cxFit(...room, { least: Math.min(6, all.items.length), most: all.items.length });
    cg.fitFor = all.id; all.items = all.items.slice(0, f.n); cg.keep = f.n;
    [...grid.children].slice(f.n).forEach((c) => c.remove());
    const b = $("[data-cg-save]"); if (b) b.textContent = cgSaveText();
    cgNth();
  }
  cxLay(grid, cxFit(...room, { n: all.items.length }));
}
function cgNth() {                                       // a frame you pointed at: which ones these are, and if there are more
  const g = cg.d?.group, b = $("#cg [data-cg-more]"), s = $("#cg .cg-nth"); if (!b || !s) return;
  const n = g.items.length, all = g.past + g.ahead;
  b.disabled = g.ahead <= n;
  b.title = b.disabled ? "That's all of them for the frame you picked" : "The next closest scenes, none twice. Saves nothing (M)";
  s.textContent = n < all ? `${g.past + 1} to ${g.past + n} of the ${plural(all, "scene")} closest to the frame you picked` : `The ${plural(all, "scene")} closest to the frame you picked`;
}
const cgSaveText = () => `Save ${cg.d.group.items.length - cg.no.size} as yes${cg.no.size ? `, ${cg.no.size} as no` : ""}`;
const cgOpen = () => curView === "discover";
const cgPost = (act, body = {}) => api(`/api/concept-groups/${act}`, { method: "POST",
  headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...body, bank: cgBank() }) });
const CG_FROM = [["acts", "Positions"], ["wear", "Outfits"], ["body", "Body attributes"], ["all", "All patterns"], ["love", "What I love"], ["moments", "My moments"]];
const CG_OWN = {                                         // these three play the room down: [what they go by, one frame of it]
  acts: ["Peaks takes out what stays the same through each scene, like the room, and groups what changes: position, angle, how close the camera is", "position"],
  wear: ["Peaks groups by the clothes that come off, not by the room", "outfit"],
  body: ["Peaks goes by the performers, across all of their scenes, and groups those who have something in common, like hair, build or skin", "body type"] };
async function cgLike(src, sid, t, vr, { name = "", slug = "", pic = "" } = {}) {      // a frame you point at: a batch of what's like it, in Discover
  try {
    if (cxOn()) await cxT.saves;                         // your answers so far count: those scenes are left out
    await api("/api/concept-groups/like", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scene_id: sid, t, slug, bank: src + (vr ? "vr" : "") }) });
  } catch (e) { toast(e.message, true); return false; }
  cgSrc = src; try { localStorage.setItem("peaks.cgFrom", src); } catch { /* private window */ }
  cg.d = null; cg.wall = null; cg.round = null; cg.no.clear(); cg.name = "";
  if (!$("#viewer").hidden) closeViewer();
  if (cxOn()) cxDone(true);
  $("#cx-rand").hidden = true; cxR.sel.clear(); cxR.name = "";
  cxSetSide(vr, false); cg.want = { bank: cgBank(), name, pic }; go("discover"); cgTop();
  return true;
}
// --- ⋯ on a picture: more like it, by position, outfit or build ----------------------------------
const likeDot = (i) => `<button type="button" class="cx-dot" data-like="${i}" title="Find more like this" aria-label="Find more like frame ${i + 1}" aria-haspopup="menu">⋯</button>`;
function likeOf(b) {                                     // the frame, and the concept you're working on if there is one
  const i = +b.dataset.like, known = (name) => ({ name: name.trim(), slug: cxNamed(name)?.slug || "" });
  if (b.closest("#cx-teach")) return { x: cxT.items[i], slug: cxT.slug, name: cxList.find((c) => c.slug === cxT.slug)?.name || "" };
  if (b.closest("#cx-rand")) return { x: cxR.items[i], ...known(cxR.name) };
  if (cg.wall) return { x: cg.wall.items[i], slug: "", name: "" };
  return cg.round ? { x: cg.round.items[i], slug: cg.round.slug, name: cg.round.name } : { x: cg.d?.group?.items[i], ...known(cg.name) };
}
function menuAt(b, head, rows) {                          // a small menu under a button (or over it), worked by the arrow keys too
  vmenuClose();
  const m = document.createElement("div"); m.id = "vmenu"; m.className = "vmenu likem"; m.setAttribute("role", "menu"); m.setAttribute("aria-label", b.title || "Find more like this");
  m.innerHTML = `<div class="vm-h faint small">${head}</div>${rows}`;
  document.body.append(m);
  const r = b.getBoundingClientRect(), w = m.getBoundingClientRect(), under = r.bottom + 6 + w.height < innerHeight - 8;
  m.style.left = `${Math.max(8, Math.min(r.right - w.width, innerWidth - w.width - 8))}px`;
  m.style.top = `${Math.max(8, under ? r.bottom + 6 : r.top - w.height - 6)}px`;
  m.likeFrom = b; m.likeTop = r.top; m.querySelector("button").focus({ preventScroll: true });
  return m;
}
function likeMenu(b) {
  const { x, slug, name } = likeOf(b); if (!x) return;
  const m = menuAt(b, `Find more like this${name ? `, for “${esc(name)}”` : ""}`, Object.entries(CG_OWN).map(([k, [, one]]) => `<button role="menuitem" data-k="${k}">Same ${one}</button>`).join(""));
  m.onclick = async (e) => {
    const k = e.target.closest("[data-k]"); if (!k || cg.busy) return;
    const wall = m.likeFrom.closest("#cg") && cg.wall;
    vmenuClose(); cg.busy = true;
    try { if (await cgLike(k.dataset.k, x.scene_id, x.t, cxVr, { name, slug, pic: x.thumb }) && wall) { cg.back = wall; x.picked = true; } } finally { cg.busy = false; }
  };
}
document.addEventListener("click", (e) => {              // (capture: a click on ⋯ isn't one on the picture)
  const b = e.target.closest?.("[data-like]"); if (b) { e.preventDefault(); e.stopPropagation(); likeMenu(b); }
}, true);
window.addEventListener("keydown", (e) => {              // while it's open its keys come before the page's
  const m = $("#vmenu.likem"); if (!m || e.metaKey || e.ctrlKey || e.altKey) return;
  const all = [...m.querySelectorAll("button")], at = all.indexOf(document.activeElement), step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
  if (e.key === "Tab") return vmenuClose();
  e.stopImmediatePropagation();
  if (step) { e.preventDefault(); all[(at + step + all.length) % all.length].focus(); }
  else if (e.key === "Escape") { e.preventDefault(); const b = m.likeFrom; vmenuClose(); b.focus({ preventScroll: true }); }
  else if (e.key !== "Enter" && e.key !== " ") e.preventDefault();
}, true);
let cgSrc = (() => { try { const s = localStorage.getItem("peaks.cgFrom") ?? (localStorage.getItem("peaks.cgLove") === "1" ? "love" : ""); return CG_FROM.some(([k]) => k === s) ? s : "all"; } catch { return "all"; } })();
const CG_KIND = { acts: "Same position?", wear: "Same outfit?", body: "Same body attribute?", look: "Same kind of place, light or look?" };     // in All patterns: what to look for
const cgBank = () => cgSrc + (cxVr ? "vr" : "");
function cgFrom(src) {
  if (src === cgSrc || cg.busy) return;
  cgSrc = src; try { localStorage.setItem("peaks.cgFrom", src); } catch { /* private window */ }
  cg.d = null; cg.wall = null; cg.round = null; cg.no.clear(); cg.name = ""; cgLoad();
}
async function cgLoad() {
  clearTimeout(cg.timer);
  if (!cg.d) $("#cg").innerHTML = '<p class="dim">Loading…</p>';
  let d; const bank = cgBank();
  try { d = await api(`/api/concept-groups?n=${cgN()}&bank=${bank}`); if (bank !== cgBank()) return; }
  catch (e) { if (!cg.d) $("#cg").innerHTML = `<p class="dim">${esc(e.message)}</p>`; return; }
  const at = (g) => g && `${g.id} ${g.past}`, same = d.group?.id === cg.d?.group?.id, was = at(cg.d?.group), ran = cg.d?.job?.status === "running";
  cg.d = d;
  if (at(d.group) !== was) { cg.no.clear(); if (!same) cg.name = ""; cg.fitFor = null; }        // (the next ones like it keep the name you typed)
  else if (d.group && cg.fitFor === d.group.id) d.group.items = d.group.items.slice(0, cg.keep);
  const on = d.job?.status === "running", w = cg.want;
  if (w && !on) {                                        // the batch you asked for is here: with its name, if it had one
    if (w.bank === bank && d.group?.like && d.job?.status !== "error") cg.name = w.name;
    if (w.bank === bank || d.job?.bank !== w.bank) cg.want = null;
  }
  if (ran && !on && d.job?.status === "error") toast(String(d.job.error || "").replace(/^\w+Error: /, ""), true);
  if (ran && !on && cg.wall && w?.bank === bank && d.job?.status === "done") toast("Your batch is ready. Click Back to batches to see it");
  if (!cg.round && !cg.wall && !cgSame()) cgRender();
  clearTimeout(cg.timer);                                // one at a time, however many asked
  if (on) cg.timer = setTimeout(cgPoll, 1500);
}
// what's on screen: the same as at the last look? Then only the top line changes, and the pictures stay put
const cgWaits = () => cg.d?.job?.status === "running" && (cg.d.job.bank || "") === cgBank() && cg.want?.bank === cgBank();
const cgKey = () => cgWaits() ? `waiting ${cg.want.pic}` : cg.d?.group ? `${cgBank()} ${cg.d.group.id} ${cg.d.group.again} ${cg.d.group.past}` : "";
function cgTop1(html) {                                  // the top line without what may change under your hands, and what it says
  const x = document.createElement("div"); x.innerHTML = html;
  const s = x.querySelector(".cg-stat"), said = s.textContent; s.textContent = ""; x.querySelector("#cg-try").removeAttribute("value");
  return [x.innerHTML, said];
}
function cgSame() {
  const box = $("#cg"), key = cgKey(), old = box.querySelector(".cx-teach-h"); if (!key || cg.shown !== key || !old) return false;
  const [now, said] = cgTop1(cgHead()), stat = old.querySelector(".cg-stat"); if (cg.head !== now) return false;
  if (stat.textContent !== said) stat.textContent = said;
  return true;
}
function cgPoll() {                                    // only while you're looking at it
  if (!cgOpen()) return;
  if (document.hidden) return document.addEventListener("visibilitychange", cgPoll, { once: true });
  cgLoad();
}
function cgNone(t) {                                   // an empty list says why, in numbers
  const mom = cgSrc === "moments", more = mom ? "saved or liked more" : "graded more";
  if (!t) return "Click Look again: Peaks lists more than it did last time.";
  const all = [[t.named, "you've named"], [t.blacklisted, "you blacklisted"], [t.skipped, "you skipped"]].filter(([n]) => n);
  return `Peaks compared ${mom ? `${plural(t.moments, "moment")} in ${plural(t.scenes, "scene")}` : `${plural(t.scenes, "Légendaire")} with your other graded scenes`}. ${
    !t.found ? (mom ? "No look came back in 5 different scenes yet." : "Nothing is clearly more common in your Légendaires yet.")
      : `It found ${plural(t.found, "look")}: ${all.map(([n, s]) => `${n} ${s}`).join(", ")}.`} Look again after you've ${more}.`;
}
const cgCell = (x, i, cls) => `<div class="cg-w"><button type="button" class="cx-cell cg-cell ${cls}" data-cg="${i}"><img data-lsrc="${cxPic(x, 900)}" alt="Frame ${i + 1}" /></button>${likeDot(i)}</div>`;
// --- the wall: very different pictures; the one you click starts a batch -----------------------------
const cgWallN = () => innerWidth > 800 ? 48 : 12;
async function cgTry(q, skip = 0) {                      // your own words: pictures to look at, nothing saved
  q = q.trim(); if (!q) return $("#cg-try")?.focus();
  const bank = cgBank(), box = $("#cg"), was = cg.wall, mine = {}; cg.q = q; cg.round = null; cg.wall = { items: [], mine };
  box.innerHTML = `<p class="dim">Looking for “${esc(q)}”…</p>`;
  let d = { items: [] }, err = "";
  try { d = await api(`/api/concepts-try?q=${encodeURIComponent(q)}&n=${cgWallN()}&vr=${cxVr}&skip=${skip}`); } catch (e) { err = e.message; }
  if (cg.wall?.mine !== mine || bank !== cgBank()) return;
  if (!d.items.length) {
    toast(err || d.why || (skip ? "That's all of them." : "Nothing found."), !!(err || d.why));
    cg.wall = was?.items.length ? was : null; return cg.wall ? cgRender() : cgLoad();
  }
  cg.back = null; cg.wall = { items: d.items, q, skip, more: d.more, of: d.of }; cgRender(); cgTop();
}
const cgMoreTry = () => cg.wall?.more && cgTry(cg.wall.q, cg.wall.skip + cg.wall.items.length);
const cgTryBox = () => `<form class="cg-try" title="Look at pictures of anything you can describe. Nothing is saved. Put - before a word to steer away from it."><input id="cg-try" value="${esc(cg.q || "")}" placeholder="Type anything to see it" maxlength="200" autocomplete="off" aria-label="Type anything to see pictures of it" /><button class="btn sm">Show me</button></form>`;
async function cgWall() {
  const bank = cgBank(), box = $("#cg"); cg.round = null;
  cg.wall = { items: [] }; box.innerHTML = '<p class="dim">Picking very different pictures…</p>';
  let items = [], err = "";
  try { items = await api(`/api/concepts-wall?n=${cgWallN()}&vr=${cxVr}`); } catch (e) { err = e.message; }
  if (!cg.wall || bank !== cgBank()) return;
  if (!items.length) { cg.wall = null; toast(err || "Peaks is still loading your library's frames. Try again in a minute.", true); return cgLoad(); }
  cg.back = null; cg.wall = { items }; cgRender(); cgTop();
}
function cgWallDraw(box) {
  const w = cg.wall;
  box.innerHTML = `<div class="cx-teach-h"><h3>${w.q ? `“${esc(w.q)}”` : "Wall"}</h3>${cgTryBox()}<span class="faint small">${w.q ? `Nothing is saved. Click a picture to find more like it.${w.of && w.of[0] < w.of[1] ? ` Searched ${w.of[0].toLocaleString()} of ${plural(w.of[1], "scene")}: the ones with CLIP embeds.` : ""}`
      : "Click what catches your eye. Peaks finds more of it, and you name it."}</span><span class="grow"></span>
      ${w.q ? `<button class="btn sm" data-cg-try-more ${w.more ? "" : "disabled"} title="The next best matches (N)">Show more</button>` : ""}<button class="btn sm ${w.q ? "ghost" : ""}" data-cg-wall title="A fresh set of very different pictures${w.q ? "" : " (N)"}">${w.q ? "Wall" : "New wall"}</button><button class="btn sm ghost" data-cg-wall-x>Back to batches</button></div>
    <div class="cx-grid two cg-wall">${cg.wall.items.map((x, i) => `<button type="button" class="cx-cell cg-cell ${x.picked ? "picked" : ""}" data-like="${i}" aria-haspopup="menu" aria-label="Find more like picture ${i + 1}${x.picked ? ", picked already" : ""}"><img data-lsrc="${cxPic(x, 640)}" alt="" /></button>`).join("")}</div>`;
  cgWallFit();
}
function cgWallFit() {
  const box = $("#cg"), grid = box.querySelector(".cg-wall"), w = cg.wall; if (!grid?.clientWidth || innerWidth <= 800) return;
  const room = cxRoom(grid, box, 24, grid.offsetTop - box.offsetTop + 8), wide = Math.max(300, room[0] / 7);
  if (!w.n) {
    w.n = cxFit(...room, { least: Math.min(12, w.items.length), most: w.items.length, wide }).n; w.items = w.items.slice(0, w.n);
    [...grid.children].slice(w.n).forEach((c) => c.remove());
  }
  cxLay(grid, cxFit(...room, { n: w.items.length, wide }));
}
const cgMin = (s) => s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.round(s / 60)} min` : `${Math.floor(s / 3600)} h ${Math.round(s % 3600 / 60)} min`;
// how long the last look took, and on hover where that time went
function cgTook(t) {
  if (!t) return "";
  const steps = (x) => Object.entries(x.steps).sort((a, b) => b[1] - a[1]).map(([k, s]) => `  ${k}: ${cgMin(s)}${k === "reading every frame" ? ` (${cxPc(x.read)}% of it getting the frames)` : ""}`).join("\n");
  const tip = (t.lists || [t]).map((x) => `${x.what ? x.what[0].toUpperCase() + x.what.slice(1) + ", " : ""}${cgMin(x.s)}, on ${plural(x.cores, "core")}\n${steps(x)}`).join("\n");
  return `, <span class="cg-took" title="${esc(tip)}">took ${cgMin(t.s)}</span>`;
}
// after a look: copies and empty pictures are taken out in the background, and Positions sorted by how people are placed
function cgSorting(x) {
  if (!x) return "";
  if (x.bank === "wear" || x.bank === "body") return `, <span class="cg-took" title="Copies of the same picture go to the end of their batch, and batches where hardly anyone shows go to the back. You can go through them meanwhile.">taking out copies${x.total ? ` (${x.done} of ${x.total})` : ""}</span>`;
  return `, <span class="cg-took" title="Peaks is looking at how the people in each batch are placed. Batches where it's the same come first. You can go through them meanwhile.">sorting by position${x.total ? ` (${x.done} of ${x.total})` : ""}</span>`;
}
function cgHead() {
  const d = cg.d;
  const any = d.job?.status === "running", run = any && (d.job.bank || "") === cgBank();
  const find = `<button class="btn sm ${d.at || any ? "ghost" : "pri"}" data-cg-find ${any ? "disabled" : ""}>${run ? "Working…" : any ? "Busy with another list…" : d.at ? "Look again" : "Find patterns"}</button>`;
  const undo = d.undo ? `<button class="btn sm ghost" data-cg-undo>Undo ${esc(d.undo)}</button>` : "";
  return `<div class="cx-teach-h"><h3>Discover</h3>
      <span class="seg cg-from" title="Where the patterns come from">${CG_FROM.map(([k, nm]) => `<button data-cg-from="${k}" class="${k === cgSrc ? "on" : ""}" aria-pressed="${k === cgSrc}">${nm}</button>`).join("")}</span>
      <span class="faint small cg-stat">${run ? esc(d.job.stage || "starting") + "…" + (d.job.started ? ` ${cgMin(Date.now() / 1000 - d.job.started)} so far` : "") : d.at ? `${plural(d.left, "pattern")} to look at${d.read ? `, from all ${d.read.frames.toLocaleString()} ${cxVr ? "VR" : "flat"} moments` : ""}${cgTook(d.took)}${cgSorting(d.sorting)}` : ""}</span>
      <span class="grow"></span>${undo}${cg.back ? `<button class="btn sm" data-cg-back title="The same pictures you picked from">Back to ${cg.back.q ? `“${esc(cg.back.q.length > 24 ? cg.back.q.slice(0, 23) + "…" : cg.back.q)}”` : "the wall"}</button>` : ""}${cgTryBox()}<button class="btn sm ghost" data-cg-wall title="Very different pictures from all over your library: click one to find more like it">${cg.back ? "New wall" : "Wall"}</button>${d.skipped && !run ? `<button class="btn sm ghost" data-cg-unskip title="The old Skip button hid these for good">Bring back ${d.skipped} skipped</button>` : ""}${find}</div>`;
}
function cgRender() {
  const box = $("#cg"), d = cg.d, g = d?.group; if (!box || !d) return;
  if (cg.wall) return cgWallDraw(box);
  const run = d.job?.status === "running" && (d.job.bank || "") === cgBank(), typing = ["cg-name", "cg-try"].includes(document.activeElement?.id) && [document.activeElement.id, document.activeElement.selectionStart, document.activeElement.selectionEnd];
  const undo = d.undo ? `<button class="btn sm ghost" data-cg-undo>Undo ${esc(d.undo)}</button>` : "";
  cg.shown = "";
  if (cg.round) {
    const r = cg.round;
    box.innerHTML = `<div class="cx-teach-h"><h3>Which of these are also “${esc(r.name)}”?</h3>
        <span class="faint small">Click the ones that are. The rest count as no.</span><span class="grow"></span>${undo}</div>
      <div class="cg-grid">${r.items.map((x, i) => cgCell(x, i, r.yes.has(i) ? "yes" : "")).join("")}</div>
      <div class="row cg-bar"><button class="btn pri" data-cg-round>Save: ${r.yes.size} yes, ${r.items.length - r.yes.size} no</button>
        <button class="btn ghost" data-cg-later>Not now</button></div>`;
    cgFit();
    return;
  }
  const why = !run && d.job?.status === "error" && (d.job.bank || "") === cgBank() ? String(d.job.error || "").replace(/^\w+Error: /, "") : "";
  const head = cgHead();
  cg.head = cgTop1(head)[0];
  cg.shown = cgKey();
  if (cgWaits()) {               // not the batch that happened to be next
    box.innerHTML = head + `<div class="cg-want">${cg.want.pic ? `<img data-lsrc="${esc(cg.want.pic)}&size=640" alt="The frame you picked" />` : ""}<p>Looking through every scene for the same ${CG_OWN[cgSrc][1]}${cg.want.name ? `, for “${esc(cg.want.name)}”` : ""}…</p></div>`;
    return;
  }
  if (!g) {
    box.innerHTML = head + `<p class="cap">${why ? esc(why) + "." : cgSrc === "moments" ? (d.at ? cgNone(d.tally)
      : `Peaks looks for what keeps coming back in the ${cxVr ? "VR " : ""}moments you saved or gave a 👍, and you say what it is.`)
      : cgSrc === "love" ? (d.at ? cgNone(d.tally)
      : `Peaks looks for what shows up more in your ${cxVr ? "VR " : ""}Légendaires than in the rest of your graded scenes, and you say what it is.`) : d.at && cgSrc === "body" ? "That's all of them. New ones can turn up as your library grows." : d.at ? "That's all of them. Look again: Peaks reads other frames each time, so different ones can turn up."
      : CG_OWN[cgSrc] ? `${CG_OWN[cgSrc][0]}. It reads every frame of every ${cxVr ? "VR " : "flat "}scene, with your liked and saved moments always in, and you say what each batch is.`
      : `Positions, outfits, body attributes and whole looks, taking turns. It reads every frame of every ${cxVr ? "VR " : "flat "}scene, and you say what each batch is.`}</p>`;
    return;
  }
  box.innerHTML = head + `<div class="cg-ask"><b>${CG_KIND[g.kind] || "What do these have in common?"}</b>
      <span class="faint small">${g.count ? `<b class="cg-share">${g.count}</b> of your ${plural(g.of, "moment")}, in ${plural(g.scenes, "scene")}${g.clear ? ". Clearly more than in the rest of those scenes" : ""}` : g.share ? `In about <b class="cg-share">${cxPc(g.share[0])}%</b> of your ${cgSrc === "moments" ? "moments" : "Légendaires"}, ${cxPc(g.share[1])}% of the rest${cgSrc === "moments" ? " of those scenes" : ""}` : g.like ? `<span class="cg-nth"></span>` : `Seen in ${plural(g.scenes, "scene")}`}${g.why ? ` · ${esc(g.why)}` : ""}${g.again ? " · you passed on this one before" : g.second ? " · you passed on this one before, and its pictures have been sorted since" : ""}. Click any that don't belong.</span></div>
    <div class="cg-grid">${g.items.map((x, i) => cgCell(x, i, cg.no.has(i) ? "no" : "")).join("")}</div>
    <div class="row cg-bar">${cxpBox("cg-name", cg.name, "Name it: new, or one you have")}
      <button class="btn pri" data-cg-save>${cgSaveText()}</button>
      ${g.like ? `<button class="btn" data-cg-more>More like this</button>` : ""}
      <button class="btn" data-cg-later-b title="${g.like ? "On to another pattern, not like this one" : "Show me another pattern"}. This one may come round again (N)">New batch</button>
      <button class="btn danger" data-cg-black title="Never show me this pattern again (B)">Blacklist<span class="wide"> this batch</span></button>
      ${g.names.length ? `<span class="cg-sug"><span class="faint small">Maybe</span>${g.names.map((n) => `<button class="btn sm ghost" data-cg-sug="${esc(n)}">${esc(n)}</button>`).join("")}</span>` : ""}</div>`;
  cgNth(); cgFit();
  if (typing) { const i = document.getElementById(typing[0]); if (i) { i.focus({ preventScroll: true }); i.setSelectionRange(typing[1], typing[2]); } }
  if (cxP.id === "cg-name") cxpDraw();                   // the list was open: still is
}
async function cgDo(fn) {
  if (cg.busy) return;
  cg.busy = true; $("#cg").classList.add("busy");
  try { await fn(); } catch (e) { toast(e.message, true); if (/any more/.test(e.message)) await cgLoad(); }
  finally { cg.busy = false; $("#cg").classList.remove("busy"); }
}
const cgSave = () => cgDo(async () => {
  const g = cg.d?.group, name = ($("#cg-name")?.value || "").trim(); if (!g) return;
  if (!name) { toast("Give it a name first", true); $("#cg-name")?.focus(); return; }
  const r = await cgPost("name", { id: g.id, name, n: g.items.length, shown: g.items.map((x) => [x.key, x.t]), no: [...cg.no].map((i) => [g.items[i].key, g.items[i].t]) });
  toast(`“${r.name}”: ${r.yes} yes · ${r.no} no`);
  cg.round = r.round.length ? { slug: r.slug, name: r.name, items: r.round, yes: new Set() } : null;
  await Promise.all([cgLoad(), loadConcepts(true)]);
  cgRender();
  $("#cg").scrollIntoView({ block: "nearest" });
});
const cgRound = () => cgDo(async () => {
  const r = cg.round;
  const o = await cgPost("round", { slug: r.slug, items: r.items.map((x, i) => ({ key: x.key, t: x.t, scene_id: x.scene_id, label: r.yes.has(i) ? 1 : 0 })) });
  toast(`“${o.name}”: ${o.yes} yes · ${o.no} no${o.report?.trained ? `, ${o.report.reliability}` : ""}`);
  cg.round = null;
  await Promise.all([cgLoad(), loadConcepts(true)]);
});
const cgTop = () => $("#cg").scrollIntoView({ block: "nearest" });
const cgLater = () => cgDo(async () => {
  if (!cg.d?.group) return;
  if (cg.d.left < 2) { toast("That's the only pattern left. Look again to find more."); return; }
  await cgPost("later", { id: cg.d.group.id }); await cgLoad(); cgTop();
});
const cgMore = () => cgDo(async () => {
  const g = cg.d?.group; if (!g?.like) return;
  if (g.ahead <= g.items.length) { toast("That's all of them for the frame you picked."); return; }
  await cgPost("more", { id: g.id, n: g.items.length }); await cgLoad(); cgTop();
});
const cgBlack = () => cgDo(async () => {
  if (!cg.d?.group) return;
  await cgPost("blacklist", { id: cg.d.group.id }); toast("Blacklisted. You won't see that pattern again."); await cgLoad(); cgTop();
});
const cgUnskip = () => cgDo(async () => {
  await cgPost("unskip"); await cgPost("find"); toast("Looking again. The ones you skipped will be back in the list."); await cgLoad();
});
$("#cg")?.addEventListener("input", (e) => { if (e.target.id === "cg-name") cg.name = e.target.value; });
$("#cg")?.addEventListener("click", (e) => {
  const on = (s) => e.target.closest(s), cell = on("[data-cg]");
  if (cell) {
    const i = +cell.dataset.cg, set = cg.round ? cg.round.yes : cg.no;
    set.has(i) ? set.delete(i) : set.add(i);
    cell.classList.toggle(cg.round ? "yes" : "no", set.has(i));      // (only this one: the pictures stay put)
    const b = $(cg.round ? "#cg [data-cg-round]" : "#cg [data-cg-save]");
    if (b) b.textContent = cg.round ? `Save: ${cg.round.yes.size} yes, ${cg.round.items.length - cg.round.yes.size} no` : cgSaveText();
    return;
  }
  if (on("[data-cg-try-more]")) return cgMoreTry();
  if (on("[data-cg-wall]")) return cgWall();
  if (on("[data-cg-wall-x]")) { cg.wall = null; return cgLoad(); }
  if (on("[data-cg-sug]")) { cg.name = on("[data-cg-sug]").dataset.cgSug; cgRender(); $("#cg-name").focus(); return; }
  if (on("[data-cg-from]")) return cgFrom(on("[data-cg-from]").dataset.cgFrom);
  if (on("[data-cg-save]")) return cgSave();
  if (on("[data-cg-round]")) return cgRound();
  if (on("[data-cg-later]")) { cg.round = null; return cgRender(); }
  if (on("[data-cg-later-b]")) return cgLater();
  if (on("[data-cg-more]")) return cgMore();
  if (on("[data-cg-back]")) { cg.round = null; cg.wall = cg.back; cgRender(); return cgTop(); }
  if (on("[data-cg-black]")) return cgBlack();
  if (on("[data-cg-unskip]")) return cgUnskip();
  if (on("[data-cg-find]")) return cgDo(async () => { await cgPost("find"); await cgLoad(); });
  if (on("[data-cg-undo]")) return cgDo(async () => { await cgPost("undo"); cg.round = null; await Promise.all([cgLoad(), loadConcepts(true)]); });
});
$("#cg")?.addEventListener("submit", (e) => { e.preventDefault(); cgTry($("#cg-try").value); });
$("#cg")?.addEventListener("input", (e) => { if (e.target.id === "cg-try") cg.q = e.target.value; });
document.addEventListener("keydown", (e) => {            // Enter saves · N new batch · M more like it · B blacklists
  if (!cgOpen() || cxOn() || !$("#viewer").hidden || !$("#cmdk").hidden || document.querySelector("dialog[open]") || e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  if (e.target.id === "cg-name") { if (e.key === "Enter") { e.preventDefault(); cgSave(); } return; }
  if (e.target.closest("input, select, textarea") || !(cg.round || cg.wall || cg.d?.group) || cg.want && !$("#cg .cg-grid")) return;
  const k = e.key.toLowerCase();
  if (cg.wall) { if (k === "n") { e.preventDefault(); cg.wall.q ? cgMoreTry() : cgWall(); } return; }
  if (k === "enter" && !e.target.closest("button, a, summary")) { e.preventDefault(); cg.round ? cgRound() : cgSave(); }
  else if (k === "n") { e.preventDefault(); if (cg.round) { cg.round = null; cgRender(); } else cgLater(); }
  else if (k === "m" && !cg.round) { e.preventDefault(); cgMore(); }
  else if (k === "b" && !cg.round) { e.preventDefault(); cgBlack(); }
});

function cfParams(f = cat.f) {
  const p = {};
  if (f.performers.length) {
    p.performer_ids = f.performers.map((x) => x.id); p.pnames = f.performers.map((x) => x.name);
    if (f.performers.length > 1 && f.perfMode === "any") p.perf_mode = "any";
  }
  if (f.performer) p.performer = f.performer;
  if (f.studios.length) p.studios = [...f.studios];
  if (f.tags.length) p.tags = [...f.tags];
  if (f.tagsNot.length) p.tags_not = [...f.tagsNot];
  for (const k of ["vr", "saves", "organized"]) if (f[k]) p[k] = f[k];
  const pair = (v, a, b) => { if (v[0] !== "") p[a] = v[0]; if (v[1] !== "") p[b] = v[1]; };
  pair(f.released, "date_from", "date_to"); pair(f.added, "added_from", "added_to");
  pair(f.length, "dur_min", "dur_max"); pair(f.size, "size_min", "size_max");
  if (f.minO !== "") p.min_o = f.minO;
  if (f.pic) p.pic = f.pic;
  if (f.picMin !== "") p.pic_min = f.picMin;
  if (f.concepts.length) { p.concepts = [...f.concepts]; if (f.concepts.length > 1 && f.conceptMode === "any") p.concept_mode = "any"; }
  if (f.conceptsNot.length) p.concepts_not = [...f.conceptsNot];
  return p;
}
function cfFromParams(p) {
  const f = CF_EMPTY(), ids = cfArr(p.performer_ids), names = cfArr(p.pnames);
  f.performers = ids.map((id, i) => ({ id: String(id), name: names[i] || `Performer ${id}` }));
  f.perfMode = p.perf_mode === "any" ? "any" : "all";
  f.performer = p.performer || "";
  f.studios = [...new Set([...cfArr(p.studios), ...cfArr(p.studio)])];
  f.tags = [...new Set([...cfArr(p.tags), ...cfArr(p.tag)])];
  f.tagsNot = cfArr(p.tags_not);
  for (const k of ["vr", "saves", "organized"]) f[k] = p[k] || "";
  const g = (k) => (p[k] == null ? "" : String(p[k]));
  f.released = [g("date_from"), g("date_to")]; f.added = [g("added_from"), g("added_to")];
  f.length = [g("dur_min"), g("dur_max")]; f.size = [g("size_min"), g("size_max")]; f.minO = g("min_o");
  f.pic = p.pic || ""; f.picMin = g("pic_min");
  f.concepts = [...new Set([...cfArr(p.concepts), ...(p.concept_min != null ? cfArr(p.concept) : [])])];     // (one at a time, in older links)
  f.conceptsNot = cfArr(p.concepts_not); f.conceptMode = p.concept_mode === "any" ? "any" : "all";
  return f;
}
function cfCount(f = cat.f) { return Object.keys(cfParams(f)).filter((k) => !["pnames", "perf_mode", "concept_mode"].includes(k)).length; }
// params object ⇄ query string (lists as repeated keys)
function paramsToQS(p) {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(p)) {
    if (v == null || v === "" || v === false) continue;
    if (Array.isArray(v)) v.forEach((x) => qs.append(k, x)); else qs.set(k, v);
  }
  return qs;
}
function qsToParams(str) {
  const qs = new URLSearchParams(str), p = {};
  for (const k of new Set(qs.keys())) p[k] = CF_LISTS.has(k) ? qs.getAll(k) : qs.get(k);
  if (p.new) p.new = p.new === "true";
  return p;
}
// Sort: every key both ways. [natural direction, label descending, label ascending]
const SORT_DIRS = {
  date: ["desc", "Newest first", "Oldest first"], added: ["desc", "Most recently added", "Added longest ago"],
  performer: ["asc", "Z → A", "A → Z"], title: ["asc", "Z → A", "A → Z"],
  tier: ["desc", "Best first", "Worst first"],
  predicted: ["desc", "Highest tier first", "Lowest tier first"], quality: ["desc", "Best first", "Worst first"],
  bitrate: ["desc", "Highest first", "Lowest first"], duration: ["desc", "Longest first", "Shortest first"],
  size: ["desc", "Largest first", "Smallest first"],
  picture: ["desc", "Best picture first", "Worst picture first"],
  vrquality: ["desc", "Meets your bar first", "Below your bar first"],
  concepts: ["desc", "Most first", "Fewest first"],
};
// a suggestion list opens in its own order, a tier list newest-first — until you pick a sort
function catSyncSort() {
  const sel = $("#cat-sort"); if (!sel) return;
  if (!cat.sortTouched) sel.value = cat.view ? "suggested" : "date";
  else if (!cat.view && sel.value === "suggested") sel.value = "date";
  const d = SORT_DIRS[sel.value], btn = $("#cat-dir");
  if (!btn) return;
  btn.hidden = !d;
  if (d) {
    const dir = cat.sortDir || d[0];
    btn.textContent = `${dir === "desc" ? "↓" : "↑"} ${dir === "desc" ? d[1] : d[2]}`;
    btn.title = `Click for ${dir === "desc" ? d[2] : d[1]}`;
  }
}
function catParams(offset, refresh) {
  catSyncSort();
  const qs = new URLSearchParams({ offset, limit: CAT_PAGE, sort: $("#cat-sort").value });
  if (cat.sortDir && SORT_DIRS[$("#cat-sort").value]) qs.set("dir", cat.sortDir);
  for (const [k, v] of paramsToQS(cfParams())) qs.append(k, v);
  if (cat.performerId) qs.set("performer_id", cat.performerId);
  if (cat.view) qs.set("view", cat.view);
  else if (cat.tier) qs.set("tier", cat.tier);
  if (cat.view === "arbiter" && cat.cell) qs.set("cell", cat.cell);
  const sv = $("#cat-sort").value;
  if (sv.startsWith("concept:")) {                // "Most <your concept> first"
    qs.set("sort", "concept");
    qs.set("concept", sv.slice(8));
  }
  if (cat.isNew) qs.set("new", "true");
  const q = $("#cat-q").value.trim(); if (q) qs.set("q", q);
  const res = $("#cat-res").value; if (res) qs.set("res", res);
  const mb = $("#cat-mbps").value; if (mb !== "") qs.set("min_mbps", mb);
  if (refresh) qs.set("refresh", "true");
  return qs.toString();
}
// A scene you grade leaves a list like Unreviewed on the server, so the next page
// starts that many earlier than the count shown here — asked for by position, it
// used to skip them (and the shrunken total read as "no more"). Any overlap from
// counting too many is dropped by id when a page is added.
function catNextOffset() {
  // where the last page ended on the server, minus the scenes graded since then
  const base = cat.base ?? cat.items.length;
  return Math.max(0, base - (cat.gone ? cat.gone.size : 0));
}
function catHasMore() { return (cat.total || 0) > catNextOffset(); }
function catNoteGone(sid) {
  if (cat.items.some((x) => x.scene_id === sid)) (cat.gone || (cat.gone = new Set())).add(sid);
}
async function openCatalogue({ append = false, refresh = false } = {}) {
  // only the latest click is drawn: a new list cancels the one still loading, and
  // a response that isn't the latest is dropped (it used to land under the new chip)
  if (append && cat.busy) return;               // a list is loading — its first page comes first
  if (!append) cat.ctl?.abort();
  const ctl = cat.ctl = new AbortController(), seq = cat.seq = (cat.seq || 0) + 1;
  cat.busy = true;
  const offset = append ? catNextOffset() : 0;
  $("#cat-status").textContent = refresh ? "re-reading grades from Stash…" : "loading…";
  if (!append) $("#cat-list").innerHTML = '<p class="dim">Reading your library…</p>';
  const path = "/api/catalogue?" + catParams(offset, refresh);
  const ahead = cat.ahead; cat.ahead = null;
  if (append && ahead && ahead.path === path && Date.now() - ahead.at < 300000 && seq === cat.seq) {
    catDraw(ahead.d, true, false, false, offset);  // warmed while you were idle: no request, no wait
    cat.busy = false;
    return;
  }
  // busy machine: say so instead of hanging silently
  const slow = setTimeout(() => {
    if (seq === cat.seq && cat.busy) $("#cat-status").textContent = "Peaks is busy with running jobs — still loading…";
  }, 15000);
  // the last answer for this same list draws at once; the fresh one replaces it
  let drewCached = false;
  if (!append && !refresh) {
    try {
      const hit = await swrPeek(path);
      if (hit && seq === cat.seq) { catDraw(hit.data, append, refresh); drewCached = true; $("#cat-status").textContent += " · updating…"; }
    } catch {}
  }
  try {
    const d = await api(path, { signal: ctl.signal });
    if (seq !== cat.seq) return;                // another section was picked meanwhile
    catDraw(d, append, refresh, drewCached, offset);  // after a cached draw: your place and selection stay
  } catch (e) {
    if (seq !== cat.seq || e.name === "AbortError") return;
    $("#cat-list").innerHTML = `<p class="dim">${esc(e.message)}</p>`;
    $("#cat-status").textContent = "";
  } finally {
    clearTimeout(slow);
    if (seq === cat.seq) cat.busy = false;
  }
}
function catDraw(d, append, refresh, keepPlace = false, offset = 0) {
  {
    cat.base = offset + (d.items || []).length; cat.gone = new Set();   // the next page starts here
    TIER_NAMES = { ...TIER_NAMES, ...(d.names || {}) };
    applyTierState(d.tier_state);
    const before = cat.items.length;
    if (append) {
      const have = new Set(cat.items.map((x) => x.scene_id));
      cat.items = cat.items.concat(d.items.filter((x) => !have.has(x.scene_id)));   // an overlap, not twice
    } else cat.items = d.items;
    cat.total = d.total; cat.counts = d.counts; cat.views = d.views || {}; cat.model = d.model; cat.drain = d.drain;
    if (d.vr_model) cat.vrModel = d.vr_model;
    cat.grace = d.grace || cat.grace;
    renderCatViewbar();
    const nb = $("#btn-cat-new"), ing = d.ingest || {};
    if (nb) {
      nb.classList.toggle("on", cat.isNew);
      nb.title = ing.finished ? `Unreviewed scenes from the last ingest (${ing.finished.replace("T", " ").slice(0, 16)})` : "Unreviewed scenes from the last ingest";
    }
    cat.loaded = true;
    if (!append && !keepPlace) { cat.focus = 0; cat.sel.clear(); cat.anchor = null; }
    if (keepPlace) {
      const have = new Set(cat.items.map((x) => x.scene_id));
      [...cat.sel].forEach((id) => { if (!have.has(id)) cat.sel.delete(id); });
      cat.focus = Math.min(cat.focus, Math.max(0, cat.items.length - 1));
    }
    renderCatChips(); renderCatTriage();
    if (append && before && $("#cat-list .cat-card")) {              // the new page only: no rebuild of 35k nodes
      $("#cat-list").insertAdjacentHTML("beforeend", cat.items.slice(before).map((r, k) => catCardHTML(r, before + k)).join(""));
      $("#btn-cat-more").hidden = !catHasMore();
      if (cat.view === "orphans") orphLoadAll();
      argueAutoOpen();
    } else renderCatList();
    renderCatBulk(); renderCatStorage(d.storage);
    renderCatFChips();
    if (!append && !refresh) catSyncUrl();
    $("#cat-status").textContent = `${cat.items.length.toLocaleString()} of ${d.total.toLocaleString()}`
      + (d.concepts_ready === false && (cat.f.concepts.length || cat.f.conceptsNot.length || $("#cat-sort").value === "concepts") ? " · Peaks is still counting the concepts in each scene. Look again in a few minutes." : "");
  }
}
// open the Catalogue on a given list (from a performer, a studio, a statistic…)
function openCatWith(p) { showView("catalogue"); return applyCatParams(p); }
// sidebar counts — library-wide, refreshed after every library change (grades,
// undos, bulk, deletes, duplicates, tag syncs, restores, training, ingest), when a
// background job finishes, and every 30 s (changes from another tab or device).
// Grades made directly in Stash show after Catalogue → ⋯ → Re-read from Stash.
const side = { views: null, model: null, timer: null, pending: false, busy: false, again: false };
function refreshSidebar(delay = 250) {
  clearTimeout(side.timer);
  side.pending = true;
  side.timer = setTimeout(loadSidebar, delay);
}
// another tab or device changed the library: catch up within ~10 s, never
// cutting short a refresh already waiting (your own grade's quiet 10 s)
function refreshSidebarLazy() { if (!side.pending) refreshSidebar(10000); }
async function loadSidebar() {
  side.pending = false;
  if (side.busy) { side.again = true; return; }
  side.busy = true;
  try {
    await swr("/api/catalogue/summary", drawSidebar);
  } catch { /* Stash unreachable — keep the last numbers */ }
  side.busy = false;
  if (side.again) { side.again = false; refreshSidebar(); }
}
function drawSidebar(d) {
  {
    applyTierState(d.tier_state);
    side.views = d.views; side.model = d.model;
    const set = (id, v) => { const el = $(id); if (el) el.textContent = v ? (+v).toLocaleString() : ""; };
    set("#nav-ct-cat", d.total);
    set("#nav-ct-review", d.counts.unreviewed);
    const rj = $("#btn-del-rejects");
    if (rj) { const n = d.counts.rejected || 0; $("#nav-ct-rej").textContent = n ? n.toLocaleString() : ""; rj.classList.toggle("none", !n); }
    set("#tab-ct-review", d.counts.unreviewed);
    if (d.dupes != null) setDupeCount(d.dupes);
    vtBadge(d.vault_new || 0);
    const un = $("#nav-ct-upg"); if (un) { un.hidden = !d.upgrades; un.textContent = d.upgrades || ""; }
    const nb = $("#btn-cat-new");
    if (nb) {
      nb.hidden = !d.new && !cat.isNew;
      nb.innerHTML = `✦ New <span class="n">${(d.new || 0).toLocaleString()}</span>`;
    }
    if (!cat.model) cat.model = d.model;
    renderCatTriage();
  }
}
setInterval(() => { if (!document.hidden && !live.ok) refreshSidebar(0); }, 30000);
// kept for existing callers: counts now come from the library-wide summary
function setNavCounts() { refreshSidebar(); }
function setDupeCount(n) {
  const el = $("#nav-ct-dupes"); if (!el) return;
  el.hidden = !n; el.textContent = n || "";
}
function renderCatChips() {
  const all = Object.values(cat.counts).reduce((a, b) => a + b, 0);
  const chip = (t, label, n) =>
    `<button class="cat-chip ${!cat.view && cat.tier === t ? "on" : ""} ${t ? "tier-" + t : ""}" data-t="${t}">${esc(label)} <span class="n">${(n || 0).toLocaleString()}</span></button>`;
  $("#cat-chips").innerHTML = chip("", "All", all) + CAT_CHIPS.map((t) => chip(t, TIER_NAMES[t], cat.counts[t])).join("");
  // ▶ Board / ⬇ Reel act on one keeper tier (the selected chip)
  const tierOk = !cat.view && ["merveilleuse", "legendaire", "exceptionnelle"].includes(cat.tier);
  const del = $("#btn-cat-delete");
  if (del) {
    const n = cat.counts.rejected || 0;
    del.hidden = cat.view || cat.tier !== "rejected" || !n;
    del.textContent = `🗑 Delete all ${plural(n, "rejected scene")}`;
  }
  for (const [id, verb] of [["#btn-cat-board", "▶ Board"], ["#btn-cat-reel", "⬇ Reel"]]) {
    const b = $(id); if (!b) continue;
    b.disabled = !tierOk;
    b.textContent = tierOk ? `${verb}: ${TIER_NAMES[cat.tier]}` : verb;
  }
  // sorted by a concept: ▶ Board plays that concept's strongest moments
  const cxs = catConceptSort();
  const bb = $("#btn-cat-board");
  if (bb && cxs) { bb.disabled = false; bb.textContent = `▶ Board: “${cxName(cxs)}”`; }
}
function renderCatTriage() {
  const m = side.model || cat.model || {}, rep = m.report;
  const trained = !!m.trained;
  const views = side.views || cat.views || {};
  $("#cat-views").innerHTML = CAT_VIEWS.map(([v, label, tip]) => {
    const needsModel = !MODEL_FREE_VIEWS.has(v) && !trained && v !== "drain";
    return `<button class="cat-chip cat-view ${cat.view === v ? "on" : ""}" data-v="${v}" title="${esc(tip)}${needsModel ? " (train the model first)" : ""}" ${needsModel ? "disabled" : ""}>${esc(label)} <span class="n">${(views[v] || 0).toLocaleString()}</span></button>`;
  }).join("");
  const btn = $("#btn-cat-train");
  btn.textContent = m.training ? "Training…" : trained ? "Retrain" : "Train on my grades";
  btn.disabled = !!m.training;
  let txt = "";
  if (rep && rep.trained) {
    // plain words first ("usually right, almost always within a tier"), the
    // cross-validated figures small beside them
    const pct = (x) => Math.round(x * 100) + "%";
    const pts = (g) => `${g >= 0 ? "+" : ""}${Math.round(g * 100)} pts`;
    const qg = rep.quality_gain || 0;
    txt = `Tier guesses are <b>${W.accuracy(rep.cv.exact)}</b>${fig(pct(rep.cv.exact) + " exact")} and ${W.withinOne(rep.cv.within_one)}${fig(pct(rep.cv.within_one))}` +
      ` · file quality ${qg > 0 ? W.gain(qg) : "no clear help"}${fig(pts(qg))}` + whoGainText(rep) + picGainText(rep) + cxGainText(rep) +
      ` · learned from ${rep.n.toLocaleString()} graded scenes (${esc(rep.trained_at)})` +
      (m.grades_since_train ? ` · ${m.grades_since_train} grades since` : "") +
      (rep.remembered_rejects ? ` · incl. ${plural(rep.remembered_rejects, "deleted reject")} remembered` : "");
    const short = Object.entries(rep.short || {}).map(([c, n]) => `${className(c)} (${n})`);
    if (short.length) txt += ` · too few to learn: ${esc(short.join(", "))}`;
  } else if (rep && !rep.trained) {
    txt = esc(rep.reason);
  } else {
    txt = "Not trained yet — learns your tiers from the scenes you've graded.";
  }
  $("#cat-model").innerHTML = txt;
}
// did the measured picture quality earn its place (tested like performer history)?
function picGainText(rep) {
  if (rep.picture_gain == null) return "";
  const g = rep.picture_gain, sg = `${g >= 0 ? "+" : ""}${Math.round(g * 100)} pts`;
  return rep.use_picture ? ` · picture quality ${W.gain(g)}${fig(sg)}`
    : ` · picture quality not used yet — no clear help${fig(sg)}`;
}
// did your concepts earn their place?
function cxGainText(rep) {
  if (rep.concepts_waiting) return " · your concepts are still being read, so they don't count yet";
  if (rep.concepts_few) return " · your concepts can't help yet: too few graded scenes to test them on";
  if (rep.concepts_gain == null) return "";
  const g = rep.concepts_gain, sg = `${g >= 0 ? "+" : ""}${Math.round(g * 100)} pts`, top = rep.concepts_names || [];
  return rep.use_concepts ? ` · knowing your concepts ${W.gain(g)}${fig(sg)}${top.length ? `, most of all ${esc(top.slice(0, 3).join(", "))}` : ""}`
    : ` · your concepts not used yet — no clear help${fig(sg)}`;
}
// did performer/studio history earn its place in the model (measured, not assumed)?
function whoGainText(rep) {
  if (rep.who_gain == null) return "";
  const g = rep.who_gain, sg = `${g >= 0 ? "+" : ""}${Math.round(g * 100)} pts`;
  let t = rep.use_who ? ` · performer/studio history ${W.gain(g)}${fig(sg)}`
    : ` · performer/studio history not used yet — no clear help${fig(sg)}`;
  const fb = rep.fallback || {};
  if (fb.trained) t += ` · scenes not embedded yet are judged by who's in them (${W.accuracy(fb.cv.exact)}${fig(Math.round(fb.cv.exact * 100) + "% exact")})`;
  return t;
}
function renderCatStorage(st) {
  const el = $("#cat-storage"); if (!el || !st) return;
  const order = ["merveilleuse", "legendaire", "exceptionnelle", "anomaly", "unreviewed", "rejected"].filter(liveTier);
  el.innerHTML = order.filter((t) => st[t] && st[t].bytes).map((t) =>
    `<span class="stor-chip"><span class="tier-dot tier-bg-${t}"></span>${esc(TIER_NAMES[t])} <b>${fmtBytes(st[t].bytes)}</b>${t === "rejected" ? " awaiting delete" : ""}</span>`).join("");
}
// saved views: named filter sets, one click to re-apply
function catCurrentParams() {
  const p = { sort: $("#cat-sort").value, q: $("#cat-q").value.trim(), res: $("#cat-res").value,
    min_mbps: $("#cat-mbps").value };
  if (cat.sortDir) p.dir = cat.sortDir;
  if (cat.view) p.view = cat.view; else if (cat.tier) p.tier = cat.tier;
  if (cat.isNew) p.new = true;
  return { ...p, ...cfParams() };
}
function applyCatParams(p) {
  setDupeMode(false);
  cat.view = p.view || ""; cat.tier = p.view ? "" : (p.tier || ""); cat.isNew = !!p.new;
  cat.sortTouched = !!p.sort; cat.sortDir = p.dir || ""; cat.performerId = p.performer_id || "";
  $("#cat-sort").value = p.sort || (p.view ? "suggested" : "date"); $("#cat-q").value = p.q || "";
  $("#cat-res").value = p.res || ""; $("#cat-mbps").value = p.min_mbps || "";
  cat.f = cfFromParams(p);
  return openCatalogue();
}
let catSaved = [];
async function loadSavedViews() {
  try { catSaved = (await api("/api/catalogue/saved-views")).items; } catch { catSaved = []; }
  renderSavedViews();
}
function renderSavedViews() {
  const box = $("#cat-saved"); if (!box) return;
  box.innerHTML = catSaved.map((v, i) => `<span class="cat-chip saved-view" data-i="${i}" title="${esc(JSON.stringify(v.params))}">★ ${esc(v.name)}<b class="sv-x" title="Delete this saved view">×</b></span>`).join("") +
    `<button id="btn-cat-saveview" class="cat-chip" title="Save the current tier, filters and sort as a named view">＋ Save view</button>`;
}
$("#cat-saved")?.addEventListener("click", async (e) => {
  if (e.target.closest("#btn-cat-saveview")) {
    const name = prompt("Name this view (tier, filters and sort are saved):");
    if (!name || !name.trim()) return;
    try {
      catSaved = (await api("/api/catalogue/saved-views", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, params: catCurrentParams() }) })).items;
      renderSavedViews(); toast(`Saved view “${name.trim()}”`);
    } catch (err) { toast(err.message, true); }
    return;
  }
  const chip = e.target.closest(".saved-view"); if (!chip) return;
  const v = catSaved[+chip.dataset.i];
  if (e.target.closest(".sv-x")) {
    if (!confirm(`Delete the saved view “${v.name}”?`)) return;
    catSaved = (await api("/api/catalogue/saved-views?name=" + encodeURIComponent(v.name), { method: "DELETE" })).items;
    renderSavedViews(); return;
  }
  applyCatParams(v.params);
});
$("#btn-cat-clear")?.addEventListener("click", () => { cat.f = CF_EMPTY(); openCatalogue(); });
// the chips: one per filter value, × removes it, a click edits that filter
function cfChipText(k, i) {
  const f = cat.f, rng = (v, unit, fmt = (x) => x) => v[0] !== "" && v[1] !== "" ? `${fmt(v[0])}–${fmt(v[1])}${unit}`
    : v[0] !== "" ? `≥ ${fmt(v[0])}${unit}` : `≤ ${fmt(v[1])}${unit}`;
  const day = (d) => d.slice(0, 10);
  switch (k) {
    case "performers": return `♀ ${f.performers[i].name}`;
    case "performer": return `♀ ${f.performer}`;
    case "studios": return `🏢 ${f.studios[i]}`;
    case "tags": return `# ${f.tags[i]}`;
    case "tagsNot": return `without # ${f.tagsNot[i]}`;
    case "vr": return f.vr === "vr" ? "VR" : "Flat (not VR)";
    case "saves": return f.saves === "yes" ? "★ Has saved moments" : "No saved moments";
    case "organized": return f.organized === "yes" ? "Organised" : "Not organised";
    case "released": return `Released ${rng(f.released, "", day)}`;
    case "added": return `Added ${rng(f.added, "", day)}`;
    case "length": return `${rng(f.length, " min")}`;
    case "size": return `${rng(f.size, " GB")}`;
    case "minO": return `O ≥ ${f.minO}`;
    case "pic": return { low: "Picture below Good", good: "Picture Good or better", excellent: "Picture Excellent or better",
      noscore: "Picture: no score yet", upscaled: "Upscaled picture", unmeasured: "Picture not measured yet" }[f.pic] || "Picture";
    case "picMin": return `Picture ≥ ${f.picMin}`;
    case "concepts": return `◇ ${cxName(f.concepts[i])}`;
    case "conceptsNot": return `without ◇ ${cxName(f.conceptsNot[i])}`;
  }
  return k;
}
function renderCatFChips() {
  const f = cat.f, out = [];
  const chip = (k, i = "") => `<span class="fchip" data-k="${k}" data-i="${i}" title="Click to change">${esc(cfChipText(k, i))}<b class="fx" title="Remove">×</b></span>`;
  f.performers.forEach((_, i) => out.push(chip("performers", i)));
  if (f.performers.length > 1)
    out.push(`<button class="fchip mode" data-mode title="Scenes with all of them, or with any of them">${f.perfMode === "any" ? "any of them" : "all of them together"} ⇄</button>`);
  if (f.performer) out.push(chip("performer"));
  f.studios.forEach((_, i) => out.push(chip("studios", i)));
  f.tags.forEach((_, i) => out.push(chip("tags", i)));
  f.tagsNot.forEach((_, i) => out.push(chip("tagsNot", i)));
  f.concepts.forEach((_, i) => out.push(chip("concepts", i)));
  if (f.concepts.length > 1)
    out.push(`<button class="fchip mode" data-cxmode title="Scenes with all of these concepts, or with any of them">${f.conceptMode === "any" ? "any of them" : "all of them together"} ⇄</button>`);
  f.conceptsNot.forEach((_, i) => out.push(chip("conceptsNot", i)));
  for (const k of ["vr", "saves", "organized", "minO", "pic", "picMin"]) if (f[k] !== "") out.push(chip(k));
  for (const k of ["released", "added", "length", "size"]) if (f[k][0] !== "" || f[k][1] !== "") out.push(chip(k));
  $("#cat-fchips").innerHTML = out.join("");
  $("#btn-cat-clear").hidden = !out.length;
}
function cfRemove(k, i) {
  const f = cat.f;
  if (Array.isArray(f[k]) && ["performers", "studios", "tags", "tagsNot", "concepts", "conceptsNot"].includes(k)) f[k].splice(+i, 1);
  else if (Array.isArray(f[k])) f[k] = ["", ""];
  else f[k] = "";
  openCatalogue();
}
// the URL follows the list: Back / Forward step through your filters, a view can be bookmarked
function catSyncUrl() {
  if (!$("#catalogue")?.classList.contains("active")) return;
  const p = catCurrentParams();
  if (p.sort === (cat.view ? "suggested" : "date") && !cat.sortTouched) delete p.sort;
  const qs = paramsToQS(p).toString(), hash = "#/catalogue" + (qs ? "?" + qs : "");
  if (location.hash === hash) return;
  const noQ = (h) => h.replace(/([?&])q=[^&]*&?/, "$1");
  if (noQ(location.hash) === noQ(hash)) history.replaceState(null, "", hash);   // typing: one entry
  else history.pushState(null, "", hash);
}
window.addEventListener("popstate", () => {
  const [base, qs] = location.hash.split("?");
  if (base === "#/catalogue" && $("#catalogue")?.classList.contains("active")) applyCatParams(qsToParams(qs || ""));
});
$("#cat-fchips")?.addEventListener("click", (e) => {
  if (e.target.closest("[data-mode]")) { cat.f.perfMode = cat.f.perfMode === "any" ? "all" : "any"; openCatalogue(); return; }
  if (e.target.closest("[data-cxmode]")) { cat.f.conceptMode = cat.f.conceptMode === "any" ? "all" : "any"; openCatalogue(); return; }
  const c = e.target.closest(".fchip"); if (!c) return;
  if (e.target.closest(".fx")) { cfRemove(c.dataset.k, c.dataset.i); return; }
  cfEdit({ performer: "performers", picMin: "pic" }[c.dataset.k] || c.dataset.k, c);
});
$("#btn-cat-addf")?.addEventListener("click", (e) => {
  e.stopPropagation();
  const m = $("#cat-fmenu");
  m.innerHTML = CF_TYPES.map(([k, label, tip]) => `<button data-k="${k}" title="${esc(tip)}">${esc(label)}</button>`).join("");
  m.hidden = !m.hidden;
});
$("#cat-fmenu")?.addEventListener("click", (e) => {
  const b = e.target.closest("[data-k]"); if (!b) return;
  $("#cat-fmenu").hidden = true;
  cfEdit(b.dataset.k, $("#btn-cat-addf"));
});
document.addEventListener("click", (e) => {
  if (!e.target.closest("#cat-fmenu, #btn-cat-addf")) { const m = $("#cat-fmenu"); if (m) m.hidden = true; }
  if (!e.target.closest("#cat-fpop, .fchip, #cat-fmenu")) { const p = $("#cat-fpop"); if (p) p.hidden = true; }
});
// the editor for one kind of filter, opened under its chip (or under ＋ Filter)
const CF_PICK = { performers: "performers", studios: "studios", tags: "tags", tagsNot: "tags" };
function cfEdit(k, anchor) {
  const pop = $("#cat-fpop"), f = cat.f, label = (CF_TYPES.find((t) => t[0] === k) || [k, k])[1];
  const opts = (pairs, cur) => pairs.map(([v, t]) => `<button class="cat-chip ${cur === v ? "on" : ""}" data-set="${v}">${esc(t)}</button>`).join("");
  const range = (v, type, unit, step = "1") => `<div class="row"><input data-a type="${type}" value="${esc(v[0])}" step="${step}" min="0" class="${type === "number" ? "num-sm" : ""}" placeholder="from" />
      <span>–</span><input data-b type="${type}" value="${esc(v[1])}" step="${step}" min="0" class="${type === "number" ? "num-sm" : ""}" placeholder="to" /> ${unit}
      <button class="btn sm pri" data-apply>Apply</button></div>`;
  let body = "";
  if (CF_PICK[k]) body = `<input class="search" data-find placeholder="Type a ${k === "studios" ? "studio" : k === "performers" ? "performer (or alias)" : "tag"}…" autocomplete="off" />
      <div class="fpop-list" data-list></div>`;
  else if (k === "vr") body = opts([["vr", "VR"], ["flat", "Flat"], ["", "Either"]], f.vr);
  else if (k === "saves") body = opts([["yes", "Has saved moments"], ["no", "No saved moments"], ["", "Either"]], f.saves);
  else if (k === "organized") body = opts([["yes", "Organised"], ["no", "Not organised"], ["", "Either"]], f.organized);
  else if (k === "released" || k === "added") body = range(f[k], "date", "");
  else if (k === "length") body = range(f.length, "number", "min", "5");
  else if (k === "size") body = range(f.size, "number", "GB", "0.5");
  else if (k === "pic" || k === "picMin") body = opts([["excellent", "Excellent or better"], ["good", "Good or better"], ["low", "Below Good"],
      ["upscaled", "Upscaled"], ["noscore", "No score yet"], ["unmeasured", "Not measured yet"], ["", "Any"]], f.pic) +
      `<div class="row">or a score of at least <input data-a type="number" min="0" max="100" step="5" class="num-sm" value="${esc(f.picMin)}" /> <button class="btn sm pri" data-apply>Apply</button></div>`;
  else if (k === "minO") body = `<div class="row">at least <input data-a type="number" min="0" step="1" class="num-sm" value="${esc(f.minO)}" /> Os <button class="btn sm pri" data-apply>Apply</button></div>`;
  else if (k === "concepts" || k === "conceptsNot") body = !cxTrained().length ? `<p class="faint small">No concepts taught yet.</p>`
    : `<input class="search" data-cxfind placeholder="Find a concept…" aria-label="Find a concept" autocomplete="off" /><div class="fpop-list fpop-cx" data-list></div>
      <div class="row"><span class="faint small" data-picked></span><span class="grow"></span><button class="btn sm pri" data-close>Done</button></div>`;
  pop.innerHTML = `<div class="fpop-h">${esc(label)}</div>${body}`;
  pop.hidden = false;
  const bar = $("#cat-fbar").getBoundingClientRect(), r = anchor.getBoundingClientRect();
  pop.style.left = Math.max(0, Math.min(r.left - bar.left, bar.width - 300)) + "px";
  pop.style.top = (r.bottom - bar.top + 6) + "px";
  const done = () => { pop.hidden = true; openCatalogue(); };
  pop.querySelectorAll("[data-set]").forEach((b) => b.onclick = () => { f[k] = b.dataset.set; done(); });
  const ap = pop.querySelector("[data-apply]");
  if (ap) {
    const a = pop.querySelector("[data-a]"), b2 = pop.querySelector("[data-b]");
    const go2 = () => {
      if (k === "minO") f.minO = a.value;
      else if (k === "pic") f.picMin = a.value;
      else f[k] = [a.value, b2.value];
      done();
    };
    ap.onclick = go2;
    pop.querySelectorAll("input").forEach((i) => i.onkeydown = (e) => { if (e.key === "Enter") go2(); });
    a.focus();
  }
  const cxf = pop.querySelector("[data-cxfind]");
  if (cxf) {                                             // your concepts, by kind; the list behind it follows each pick
    const list = pop.querySelector("[data-list]"), other = k === "concepts" ? "conceptsNot" : "concepts";
    const draw = () => {
      const q = cxf.value.trim().toLowerCase(), all = cxTrained().filter((c) => cxFull(c).toLowerCase().includes(q)).sort((a, b) => cxFull(a).localeCompare(cxFull(b)));
      const kinds = [...Object.entries(CX_BK).map(([b, [n]]) => [n, all.filter((c) => c.bucket === b)]), ["Not sorted", all.filter((c) => !CX_BK[c.bucket])]].filter((x) => x[1].length);
      list.innerHTML = kinds.map(([n, cs]) => `<div class="fpop-k">${n}</div><div class="fpop-cs">${cs.map((c) => { const on = cat.f[k].includes(c.slug); return `<button class="cat-chip ${on ? "on" : ""}" data-pick="${esc(c.slug)}" aria-pressed="${on}">${esc(cxFull(c))}</button>`; }).join("")}</div>`).join("")
        || '<div class="faint small">No match</div>';
      pop.querySelector("[data-picked]").textContent = cat.f[k].length ? `${cat.f[k].length} picked` : "Pick as many as you like.";
    };
    const pick = (slug) => {
      const f = cat.f, i = f[k].indexOf(slug);
      if (i >= 0) f[k].splice(i, 1); else { f[k].push(slug); f[other] = f[other].filter((x) => x !== slug); }
      const top = list.scrollTop; draw(); list.scrollTop = top;
      openCatalogue();
    };
    list.onclick = (e) => { const b = e.target.closest("[data-pick]"); if (b) { e.stopPropagation(); pick(b.dataset.pick); } };
    cxf.oninput = draw;
    cxf.onkeydown = (e) => { const b = list.querySelector("[data-pick]"); if (e.key === "Enter" && cxf.value.trim() && b) { pick(b.dataset.pick); cxf.value = ""; draw(); } if (e.key === "Escape") pop.hidden = true; };
    pop.querySelector("[data-close]").onclick = () => { pop.hidden = true; };
    draw(); if (innerWidth > 800) cxf.focus();           // (on a phone the keyboard would cover the list)
  }
  const find = pop.querySelector("[data-find]");
  if (find) {
    const list = pop.querySelector("[data-list]");
    let t = null, items = [];
    const pick = (it) => {
      if (k === "performers") { if (!f.performers.some((x) => x.id === it.id)) f.performers.push({ id: it.id, name: it.name }); }
      else if (!f[k].includes(it.name)) f[k].push(it.name);
      done();
    };
    const load = async () => {
      const q = find.value.trim();
      if (!q) { list.innerHTML = '<div class="faint small">Start typing…</div>'; items = []; return; }
      let d; try { d = await api("/api/catalogue/suggest?limit=8&q=" + encodeURIComponent(q)); } catch (e) { list.textContent = e.message; return; }
      items = d[CF_PICK[k]] || [];
      list.innerHTML = items.length ? items.map((it, i) => `<button class="fpop-it" data-i="${i}">${k === "performers" ? perfMiniPic(it) : ""}<span>${esc(it.name)}${it.alias ? ` <span class="faint small">aka ${esc(it.alias)}</span>` : ""}</span><span class="faint small">${it.n}</span></button>`).join("")
        : '<div class="faint small">No match</div>';
      list.querySelectorAll(".fpop-it").forEach((b) => b.onclick = () => pick(items[+b.dataset.i]));
    };
    find.oninput = () => { clearTimeout(t); t = setTimeout(load, 120); };
    find.onkeydown = (e) => { if (e.key === "Enter" && items[0]) pick(items[0]); if (e.key === "Escape") pop.hidden = true; };
    load(); find.focus();
  }
}
function perfMiniPic(p) {
  return p.photo ? `<img class="mini-pic" data-lsrc="/api/performer/${encodeURIComponent(p.id)}/photo?v=${p.photo}" alt="" />`
    : `<span class="mini-pic none">${esc((p.name || "?")[0])}</span>`;
}
// --- the search box: suggestions while you type -----------------------------------------
const csg = { items: [], idx: -1, t: null, seq: 0 };
function sceneHit(x) { return { stream: x.stream, time: 0, scene_id: x.scene_id, key: "", score: 0 }; }
async function loadCatSuggest() {
  const q = $("#cat-q").value.trim(), box = $("#cat-suggest"), seq = ++csg.seq;
  const word = q.split(/\s+/).pop() || "";
  if (q.length < 2 || word.startsWith("-") || q.includes('"')) { box.hidden = true; csg.items = []; return; }
  let d; try { d = await api("/api/catalogue/suggest?limit=5&q=" + encodeURIComponent(q)); } catch { return; }
  if (seq !== csg.seq) return;
  const items = [
    ...d.performers.map((x) => ({ kind: "performers", x, html: `${perfMiniPic(x)}<span>${esc(x.name)}${x.alias ? ` <span class="faint small">aka ${esc(x.alias)}</span>` : ""}</span><span class="faint small">${x.n} scenes</span>` })),
    ...d.studios.map((x) => ({ kind: "studios", x, html: `<span class="sg-ic">🏢</span><span>${esc(x.name)}</span><span class="faint small">${x.n} scenes</span>` })),
    ...d.tags.map((x) => ({ kind: "tags", x, html: `<span class="sg-ic">#</span><span>${esc(x.name)}</span><span class="faint small">${x.n} scenes</span>` })),
    ...d.scenes.map((x) => ({ kind: "scene", x, html: `<span class="sg-ic">▶</span><span>${esc(x.title)} <span class="faint small">${esc([x.studio, (x.performers || []).join(", ")].filter(Boolean).join(" · "))}</span></span>${tierChip(x.tier)}` })),
  ];
  const head = { performers: "Performers — add as a filter", studios: "Studios — add as a filter", tags: "Tags — add as a filter", scene: "Scenes — open" };
  csg.items = items; csg.idx = -1;
  let last = "";
  box.innerHTML = items.map((it, i) => {
    const h = it.kind !== last ? `<div class="sg-h">${head[it.kind]}</div>` : "";
    last = it.kind;
    return `${h}<button class="sg-it" data-i="${i}">${it.html}</button>`;
  }).join("");
  box.hidden = !items.length;
}
function pickCatSuggest(i) {
  const it = csg.items[i]; if (!it) return;
  $("#cat-suggest").hidden = true;
  if (it.kind === "scene") { if (it.x.stream) openViewer(sceneHit(it.x)); return; }
  // the typed name becomes a chip: drop the words that were spelling it
  if (it.kind === "performers") { if (!cat.f.performers.some((p) => p.id === it.x.id)) cat.f.performers.push({ id: it.x.id, name: it.x.name }); }
  else if (!cat.f[it.kind].includes(it.x.name)) cat.f[it.kind].push(it.x.name);
  $("#cat-q").value = "";
  if (!cat.view) cat.tier = "";        // finding: look across every tier (the chips show where they are)
  openCatalogue();
}
$("#cat-q")?.addEventListener("input", () => { clearTimeout(csg.t); csg.t = setTimeout(loadCatSuggest, 250); });
$("#cat-q")?.addEventListener("keydown", (e) => {
  const box = $("#cat-suggest");
  if (box.hidden || !csg.items.length) return;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    const n = csg.items.length;
    csg.idx = e.key === "ArrowDown" ? (csg.idx + 1) % n : (csg.idx <= 0 ? n - 1 : csg.idx - 1);
    box.querySelectorAll(".sg-it").forEach((el, i) => el.classList.toggle("on", i === csg.idx));
  } else if (e.key === "Enter" && csg.idx >= 0) { e.preventDefault(); pickCatSuggest(csg.idx); }
  else if (e.key === "Escape") box.hidden = true;
});
$("#cat-q")?.addEventListener("blur", () => setTimeout(() => { $("#cat-suggest").hidden = true; }, 200));
$("#cat-suggest")?.addEventListener("mousedown", (e) => {
  const b = e.target.closest(".sg-it"); if (!b) return;
  e.preventDefault(); pickCatSuggest(+b.dataset.i);
});
loadSavedViews();
function qualityLine(q) {
  return [q.res, q.mbps != null ? `${q.mbps} Mbps` : null, (q.codec || "").toUpperCase() || null,
          q.fps ? `${Math.round(q.fps)}fps` : null].filter(Boolean).join(" · ") || "quality unknown";
}
// quality as chips: the things you judge a file by, at a glance
function qualityChips(r) {
  const q = r.quality || {};
  const chip = (txt, cls = "") => txt ? `<span class="q ${cls}">${esc(txt)}</span>` : "";
  const hiRes = ["4K", "5K", "6K", "7K", "8K"].includes(q.res), lowRes = q.res === "SD" || q.res === "720p";
  return chip(q.res || "?", hiRes ? "hi" : lowRes ? "warn" : "") +
    chip(q.mbps != null ? `${q.mbps} Mbps` : "", r.flag ? "warn" : (q.mbps >= 30 ? "hi" : "")) +
    chip((q.codec || "").toUpperCase()) + chip(q.fps ? `${Math.round(q.fps)}fps` : "") +
    chip(r.size ? fmtBytes(r.size) : "");
}
// saved moments · the model's best moment · how long it's been in the library
function sigLine(r) {
  const s = r.signals; if (!s) return "";
  const bits = [];
  if (s.saves) bits.push(`<span class="sg-saves" title="Moments you saved in this scene">★ ${s.saves} saved</span>`);
  else bits.push(`<span class="faint" title="You haven't saved a moment in this scene">no saved moments</span>`);
  if (s.best != null) bits.push(`<span>best moment ${bestHTML(s)}</span>`);
  if (s.age_days != null) bits.push(ageHTML(s));
  if (s.passed) bits.push(passedHTML(s));
  if (r.size && cat.view === "trim") bits.push(`<span class="faint">${fmtBytes(r.size)}</span>`);
  return `<div class="cat-sig">${bits.join(" · ")}</div>`;
}
// --- plain words for the model's opinions (static/words.js) ---------------------
// the scene's best moment against every other scene's best: "Good beats 62% of your scenes"
const bestHTML = (s) => W.sceneHTML(s.best, s.band_word && [s.band, s.band_word], s.best_rank ?? null);
// shown a lot on the megaboard, never responded to
function passedHTML(s) {
  return `<span class="sg-passed" title="The megaboard keeps showing it and you never save, 👍, explore, pin or enlarge it">often passed over on the megaboard</span>${fig(`shown ${Math.round(s.showings)}× on ${s.shown_days} days`)}`;
}
function ageHTML(s) {
  const a = W.age(s.age_days); if (!a) return "";
  return s.new ? `<span class="sg-new" title="Inside the grace period — never suggested for trimming (${s.age_days} days)">new · ${a}</span>`
    : `<span class="faint" title="${s.age_days} days">${a}</span>`;
}
// "Probably Légendaire, maybe Exceptionnelle 56%"
function predHTML(p) {
  const ranked = Object.entries(p.probs || {}).sort((a, b) => b[1] - a[1]);
  const second = ranked[1];
  const tc = (c) => `<span class="tc-${c === "reject" ? "rejected" : c}">${esc(className(c))}</span>`;
  const conf = W.confidence(p.conf);
  const lead = conf === "Hard to call" ? `Hard to call — ${tc(p.tier)}` : `${conf} ${tc(p.tier)}`;
  const maybe = second && W.closeRunnerUp(p.conf, second[1]) ? `, maybe ${tc(second[0])}` : "";
  const title = ranked.map(([c, v]) => `${className(c)} ${W.pct(v)}`).join(" · ");
  return `<span title="${esc(title)}">${lead}${maybe}</span>${fig(W.pct(p.conf))}`
    + (p.from === "vr" ? ' <span class="faint small" title="From the VR grade model: your VR grades only">· VR model</span>' : "");
}
function keeperHTML(p) {
  if (!p || p.keeper == null || p.tier === "reject") return "";
  const w = W.keeperWord(p.keeper); if (!w) return "";
  return `<span title="Chance it's not a reject: ${W.pct(p.keeper)}">${w}</span>${fig(W.pct(p.keeper))}`;
}
function textNum(text, detail) { return esc(text) + fig(detail); }
// performer / studio track records: how you've graded who's in this scene
function whoLines(r, max = 3) {
  const ls = ((r.who || {}).lines || []).slice(0, max);
  if (!ls.length) return "";
  return `<div class="cat-whorec">${ls.map((x) => `<span class="wr wr-${x.tone}" title="Your grades for ${x.kind === "studio" ? "this studio" : "this performer"} (Library health lists the best and worst)">${x.kind === "studio" ? "🏢" : "👤"} ${textNum(x.text, x.detail)}</span>`).join("")}</div>`;
}
function ageText(d) {
  if (d < 45) return `${d} days`;
  if (d < 540) return `${Math.round(d / 30)} months`;
  return `${(d / 365).toFixed(1)} years`;
}
// a line under the tier chips for the saves-driven views: what it is + its action
function renderCatViewbar() {
  const bar = $("#cat-viewbar"); if (!bar) return;
  const n = (cat.views || {})[cat.view] || 0;
  if (cat.view === "saved") {
    bar.hidden = false;
    bar.innerHTML = `<span>Scenes with saved moments that aren't Légendaire yet. From now on, saving a moment promotes its scene automatically (Settings → Tiers).</span>
      <button class="btn pri sm" id="btn-saved-all" ${n ? "" : "disabled"}>★ Grade all ${n.toLocaleString()} as ${esc(gradeName("legendaire"))}</button>`;
  } else if (cat.view === "trim") {
    const g = cat.grace || {};
    bar.hidden = false;
    bar.innerHTML = `<span>No saved moments — ones you keep passing over on the megaboard first, then weakest best moment. New scenes (under ${g.days ?? 30} days) are left out${g.new_excluded ? ` — ${g.new_excluded.toLocaleString()} right now` : ""}. Select the ones to let go and press 1 (Reject), then “Delete all rejected” when you're ready.</span>`;
  } else if (cat.view === "passed") {
    bar.hidden = false;
    bar.innerHTML = `<span>The megaboard keeps showing you these and you never save, 👍, explore, pin or enlarge them — most-shown first. Grading a scene starts its record over. Select the ones to let go and press 1 (Reject).</span>`;
  } else if (cat.view === "drain" && DRAINING.size) {
    const name = [...DRAINING].map((t) => TIER_NAMES[t]).join(" + ");
    const groups = Object.entries(cat.drain || {}).filter(([g]) => GRADES.includes(g));
    bar.hidden = false;
    bar.innerHTML = `<div class="drain-rubric"><b>Retiring ${esc(name)}.</b> Peaks no longer learns from what's left in it; each scene shows the tier it looks most like.
        <ul>${["legendaire", "exceptionnelle", "reject"].map((g) => `<li><b>${esc(gradeName(g))}</b> — ${esc(GRADE_HELP[g])}</li>`).join("")}</ul></div>
      <span class="drain-acts">${groups.length ? groups.map(([g, ids]) =>
        `<button class="btn sm ${g === "reject" ? "ghost" : "pri"}" data-drain="${g}">Accept ${ids.length.toLocaleString()} sure → ${esc(gradeName(g))}</button>`).join(" ")
        : '<span class="faint">No suggestions are 80% sure yet — grade a few by hand, then retrain.</span>'}</span>`;
  } else { bar.hidden = true; bar.innerHTML = ""; }
}
// grade a list of scenes in one job, with one Z to undo the batch
async function bulkGradeIds(ids, grade, btn, what) {
  if (!ids.length) return toast("Nothing to grade");
  if (!confirm(`Grade ${plural(ids.length, "scene")}${what ? " " + what : ""} as ${gradeName(grade)}?\n\n` +
    (grade === "reject" ? "They're rated 1★ and queued for deletion (nothing is deleted until you say so)." :
      `Each gets the "${TIER_TAGS[grade] || grade}" tag (other tier tags removed) and is marked organized — your renamer will move the files.`) +
    "\n\nZ undoes the whole batch.")) return;
  if (btn) btn.disabled = true;
  try {
    const job = await api("/api/catalogue/grade-bulk", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scene_ids: ids, grade }),
    });
    const j = await waitJob(job.id, (x) => {
      const p = x.progress || {};
      if (btn) btn.textContent = `Grading ${p.done ?? 0}/${p.total ?? ids.length}…`;
    });
    if (j.status === "error") throw new Error(j.error);
    const r = j.result;
    if (r.previous.length) gradeUndo.push({ bulk: true, items: r.previous, grade });
    toast(`${plural(r.graded, "scene")} → ${gradeName(grade)}${r.failed.length ? ` · ${r.failed.length} failed` : ""} — Z to undo`, !!r.failed.length);
  } catch (e) { toast(e.message, true); }
  openCatalogue();
}
async function gradeAllSaved() {
  let d;
  try { d = await api("/api/catalogue?" + new URLSearchParams({ view: "saved", ids_only: "true", limit: 500 })); }
  catch (e) { return toast(e.message, true); }
  if (!(d.ids || []).length) return toast("Nothing to promote");
  bulkGradeIds(d.ids, "legendaire", $("#btn-saved-all"), "with saved moments");
}
document.addEventListener("click", (e) => {
  if (e.target.closest("#btn-saved-all")) gradeAllSaved();
  const dr = e.target.closest("[data-drain]");
  if (dr) bulkGradeIds((cat.drain || {})[dr.dataset.drain] || [], dr.dataset.drain, dr, "the model is sure about");
});

function catCardHTML(r, i) {
  const who = [r.performers.slice(0, 3).join(", "), r.studio, (r.date || "").slice(0, 4)].filter(Boolean).join(" · ");
  const moments = (r.moments || []).slice(0, 3).map((m, j) =>
    `<img class="cat-m" data-lsrc="${m.thumb}" data-j="${j}" title="${fmt(m.t)}${m.score != null ? " · taste " + Math.round(m.score * 100) + "%" : ""}" />`).join("");
  const cur = r.tier === "rejected" ? "reject" : r.tier;   // highlight the grade it already has
  const p = r.pred;
  const sug = r.suggest ? r.suggest.grade : (p && r.tier === "unreviewed" ? p.tier : null);
  const short = { legendaire: "Lég", exceptionnelle: "Exc", merveilleuse: "Mer", reject: "Rej" };
  const grades = GRADES.map((g, k) => r.vr && !VR_GRADE_OK.has(g) ? "" :
    `<button class="cat-g g-${g} ${g === cur ? "cur" : ""} ${g === sug ? "sug" : ""}" data-g="${g}" title="${esc(gradeName(g))} (key ${k + 1}) — ${esc(GRADE_HELP[g] || "")}"><b>${k + 1}</b><span>${short[g]}</span></button>`).join("")
    + `<button class="cat-g g-reject g-nl ${r.no_learn ? "cur" : ""}" data-g="${NO_LEARN}" title="${esc(NO_LEARN_TIP)}"><b>N</b><span>Rej ⊘</span></button>`;
  const predLine = p
    ? `<div class="cat-pred">${predHTML(p)}` + (keeperHTML(p) ? ` · ${keeperHTML(p)}` : "") +
      (p.from === "who" ? ` <span class="faint" title="Not embedded yet: this guess comes only from how you've graded these performers and this studio">(from performer/studio history — not seen yet)</span>` : "") +
      (p.quick ? ` <span class="faint quick-guess" title="Updated from your latest grades without a full retrain — the next retrain confirms or corrects it">· quick guess</span>` : "") + `</div>`
    : "";
  const flag = (r.flag ? `<div class="cat-flag">⚠ ${textNum(r.flag, r.flag_detail)}</div>` : "") +
    (r.dupe ? `<div class="cat-flag">⧉ Stash thinks this has a duplicate</div>` : "");
  const keepable = r.tier !== "unreviewed" && r.tier !== "anomaly"
    && (r.suggest || ["drain", "promote", "second", "saved", "trim", "passed"].includes(cat.view));
  const suggest = (r.suggest ? `<div class="cat-sug">Suggest <b>${esc(gradeName(r.suggest.grade))}</b> — ${textNum(r.suggest.why, r.suggest.detail)}</div>` : "")
    + (keepable && !r._graded ? `<button class="btn sm ghost cat-keep" data-keep="${esc(r.scene_id)}" title="It's right where it is — don't suggest it again unless something new happens">✓ Keep as is</button>` : "")
    + (["merveilleuse", "exceptionnelle", "legendaire"].includes(r.tier) && !r.vr ? `<button class="btn sm ghost cat-upg" title="Search Prowlarr for a better copy of this scene (nothing downloads until you Grab)">⬆ Better copy?</button>` : "")
    + (p && p.from !== "who" ? `<button class="btn sm ghost" data-why="${esc(r.scene_id)}" title="Why Peaks rates it this way — and, if you graded it, where it disagrees">Why?</button><div class="argue" hidden></div>` : "")
    + `<button class="btn sm ghost" data-timeline="${esc(r.scene_id)}" title="Everything about this scene: what Peaks suggested, what you decided, what changed in Stash — and why">🕘</button>`;
  const sel = cat.sel.has(r.scene_id);
  return `<div class="cat-card ${i === cat.focus ? "focus" : ""} ${r._graded ? "graded" : ""} ${sel ? "sel" : ""}" data-i="${i}">
    <label class="cat-selbox" title="Select (X) · shift-click selects a range"><input type="checkbox" class="cat-sel" ${sel ? "checked" : ""} /></label>
    <div class="cat-coverwrap"><img class="cat-cover" data-lsrc="/api/scene/${encodeURIComponent(r.scene_id)}/cover" onerror="this.style.visibility='hidden'" title="Watch" />
      ${r.duration ? `<span class="dur">${fmt(r.duration)}</span>` : ""}</div>
    <div class="cat-body">
      <div class="cat-title">${tierBadge(r.rating100, r.o_counter, { showUnreviewed: true, vr: r.vr })} <span title="${esc(r.path)}">${esc(r.title)}</span></div>
      <div class="cat-who">${esc(who)}</div>
      ${r.concepts?.length ? `<div class="cat-cx" title="${esc(r.concepts.join(", "))}"><b>◇ ${plural(r.concepts.length, "concept")}</b> ${esc(r.concepts.join(", "))}</div>` : ""}
      <div class="qual">${qualityChips(r)}${r.vr ? "" : picChipHTML(r.picture)}</div>${r.vr ? vrqHTML(r.vrq) : ""}
      ${sigLine(r)}${predLine}${whoLines(r)}${flag}${suggest}${tagLine(r)}
      ${cat.view === "orphans" ? `<div class="orph" data-sid="${esc(r.scene_id)}">${orphHTML(r.scene_id)}</div>` : ""}
      ${cat.view === "teach" && r.teach ? `<div class="teach-why">🎓 ${esc(r.teach.why)}</div>` : ""}
    </div>
    <div class="cat-moments">${moments || '<span class="faint small">moments appear once embedded</span>'}</div>
    <div class="cat-grades"${r.vr ? ' style="--grades:3"' : ""}>${grades}</div>
  </div>`;
}
// the renamer files a scene by its ONE tier tag — surface anything it can't act on
function tagLine(r) {
  const st = r.tag_state; if (!st) return "";
  const names = st.present.map((t) => (TIER_TAGS[t] || t)).join(" + ");
  if (st.conflict) return `<div class="cat-flag">🏷 Tag conflict: ${esc(names)} — ${esc(st.conflict)}. Re-grade to fix.</div>`;
  if (st.needs_sync && !r._graded) {
    const why = [st.present.length ? `tagged ${names}` : "no tier tag", r.organized ? "" : "not organized"].filter(Boolean).join(", ");
    return `<div class="cat-tag dim" title="Settings → Tier tags → Check &amp; sync fixes these in one go">🏷 Not filed for the renamer: ${esc(why)}</div>`;
  }
  return "";
}
function renderCatList() {
  const list = $("#cat-list");
  list.innerHTML = cat.items.length
    ? cat.items.map(catCardHTML).join("")
    : '<p class="dim">Nothing here with these filters.</p>';
  $("#btn-cat-more").hidden = !catHasMore();
  if (cat.view === "orphans") orphLoadAll();
  argueAutoOpen();
}

// --- orphans: who might this be? ----------------------------------------------------
// Suggestions are look-alikes from scenes you've credited — a hint to check against
// the scene shown beside each name, never written without a click.
const orph = { got: {}, done: {}, busy: false };
function orphHTML(sid) {
  const d = orph.got[sid], done = orph.done[sid];
  const added = done ? done.added : [];
  const have = new Set(added.map((a) => String(a.id)));
  const chips = added.length ? `<span class="orph-done">✓ ${added.map((a) => `<span class="orph-added"><b>${esc(a.name)}</b>
      <button class="btn sm ghost" data-orph-rm="${esc(sid)}" data-pid="${esc(a.id)}" title="Take ${esc(a.name)} off this scene">✕</button></span>`).join(" ")}</span>` : "";
  const search = `<span class="orph-search"><input type="search" placeholder="${added.length ? "Add another…" : "Someone else…"}" data-orph-q="${esc(sid)}" autocomplete="off" /><span class="orph-res"></span></span>`;
  if (!d) return `${chips}<span class="faint small">${added.length ? "" : "Who is this? "}looking…</span>`;
  const sugg = d.suggestions.filter((x) => !have.has(String(x.id)));
  const head = added.length ? "" : `<span class="orph-h">Who is this?</span> `;
  if (!sugg.length) return `${chips} ${added.length ? "" : `<span class="faint small">Who is this? ${esc(d.reason || "no look-alikes yet")}</span>`} ${search}`;
  return `${chips} ${head}${sugg.map((x) => `<span class="orph-s s-${x.strength}" title="${x.face ? `her face: ${x.face.faces} matching faces in this scene` : `looks most like ${esc(x.via.title)}`}${x.studio ? " · has scenes at this studio" : ""}">
      <img data-lsrc="${x.via.cover}" alt="" onerror="this.style.visibility='hidden'" />
      <span><b>${esc(x.name)}</b><i>${x.face ? "👤 face · " : ""}${x.strength}${x.studio ? " · same studio" : ""}</i></span>
      <button class="btn sm pri" data-orph-add="${esc(sid)}" data-pid="${esc(x.id)}" data-name="${esc(x.name)}" title="Add ${esc(x.name)} to this scene in Stash">Add</button>
      <button class="btn sm ghost" data-orph-no="${esc(sid)}" data-pid="${esc(x.id)}" title="Not them — don't suggest again for this scene">✕</button></span>`).join("")} ${search}`;
}
// every performer added here, and the scene's list before the first one (each can be taken off again)
function orphNote(sid, r, id, name, created = false) {
  const d = orph.done[sid] || (orph.done[sid] = { base: r.previous, added: [] });
  if (!d.added.some((a) => String(a.id) === String(id))) d.added.push({ id: String(id), name, created });
  const it = cat.items.find((x) => x.scene_id === sid); if (it && r.scene) Object.assign(it, r.scene);
  orphPaint(sid);
  document.querySelector(`.orph[data-sid="${CSS.escape(sid)}"] [data-orph-q]`)?.focus();      // ready for the next name
}
function orphPaint(sid) { const el = document.querySelector(`.orph[data-sid="${CSS.escape(sid)}"]`); if (el) el.innerHTML = orphHTML(sid); }
async function orphLoadAll() {
  if (orph.busy) return;
  orph.busy = true;
  try {
    for (const r of cat.items) {
      if (cat.view !== "orphans") break;
      if (orph.got[r.scene_id]) { orphPaint(r.scene_id); continue; }
      try { orph.got[r.scene_id] = await api(`/api/orphans/${encodeURIComponent(r.scene_id)}/suggest`); }
      catch (e) { orph.got[r.scene_id] = { suggestions: [], reason: e.message }; }
      orphPaint(r.scene_id);
    }
  } finally { orph.busy = false; }
}
async function orphAdd(sid, pid, name) {
  try {
    const r = await api(`/api/scene/${encodeURIComponent(sid)}/performers/add`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ performer_id: pid }) });
    orphNote(sid, r, pid, name);
    toast(`${name} added in Stash`);
  } catch (e) { toast(e.message, true); }
}
// the name typed isn't in Stash: create the performer there, then add (an exact match is reused)
async function orphCreate(sid, name, btn) {
  if (btn) btn.disabled = true;
  try {
    const r = await api(`/api/orphans/${encodeURIComponent(sid)}/create-performer`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) });
    orphNote(sid, r, r.performer.id, r.performer.name, r.created);
    toast(r.created ? `Created ${r.performer.name} in Stash and added to this scene` : `${r.performer.name} was already in Stash — added`);
  } catch (err) { if (btn) btn.disabled = false; toast(err.message, true); }
}
document.addEventListener("click", async (e) => {
  const mk = e.target.closest("[data-orph-create]");
  if (mk) return orphCreate(mk.dataset.orphCreate, mk.dataset.name, mk);
  const add = e.target.closest("[data-orph-add]");
  if (add) return orphAdd(add.dataset.orphAdd, add.dataset.pid, add.dataset.name);
  const no = e.target.closest("[data-orph-no]");
  if (no) {
    const sid = no.dataset.orphNo;
    try { await api(`/api/orphans/${encodeURIComponent(sid)}/not-them`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ performer_id: no.dataset.pid }) }); } catch (err) { return toast(err.message, true); }
    delete orph.got[sid]; orphPaint(sid);
    try { orph.got[sid] = await api(`/api/orphans/${encodeURIComponent(sid)}/suggest`); } catch { orph.got[sid] = { suggestions: [] }; }
    return orphPaint(sid);
  }
  const rm = e.target.closest("[data-orph-rm]");
  if (rm) {                                                  // take one of them off again
    const sid = rm.dataset.orphRm, d = orph.done[sid]; if (!d) return;
    const gone = d.added.find((a) => a.id === rm.dataset.pid); if (!gone) return;
    const keep = d.added.filter((a) => a !== gone);
    try {
      const r = await api(`/api/scene/${encodeURIComponent(sid)}/performers/set`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ performer_ids: [...d.base, ...keep.map((a) => a.id)] }) });
      d.added = keep;
      if (!keep.length) delete orph.done[sid];
      const it = cat.items.find((x) => x.scene_id === sid); if (it && r.scene) Object.assign(it, r.scene);
      orphPaint(sid); toast(gone.created ? `${gone.name} taken off — stays in Stash with no scenes` : `${gone.name} taken off`);
    } catch (err) { toast(err.message, true); }
    return;
  }
  const pick = e.target.closest("[data-orph-pick]");
  if (pick) return orphAdd(pick.dataset.orphPick, pick.dataset.pid, pick.dataset.name);
});
// type-ahead for "someone else"
let orphQT = 0;
document.addEventListener("input", (e) => {
  const inp = e.target.closest("[data-orph-q]"); if (!inp) return;
  clearTimeout(orphQT);
  orphQT = setTimeout(async () => {
    const box = inp.parentElement.querySelector(".orph-res"), q = inp.value.trim();
    if (q.length < 2) { box.innerHTML = ""; return; }
    try {
      const found = await api("/api/performers/search?" + new URLSearchParams({ q }));
      const norm = (x) => x.trim().replace(/\s+/g, " ").toLowerCase();
      const exact = found.some((p) => norm(p.name) === norm(q));
      const name = q.replace(/\s+/g, " ");
      box.innerHTML = found.map((p) => `<button class="btn sm ghost" data-orph-pick="${esc(inp.dataset.orphQ)}" data-pid="${esc(p.id)}" data-name="${esc(p.name)}">+ ${esc(p.name)}</button>`).join("")
        + (exact ? "" : `${found.length ? "" : '<span class="faint small">no performer by that name in Stash</span>'}
          <button class="btn sm pri orph-create" data-orph-create="${esc(inp.dataset.orphQ)}" data-name="${esc(name)}"
            title="Create a new performer named “${esc(name)}” in Stash and add to this scene">＋ Create “${esc(name)}” and add</button>`);
    } catch (err) { box.textContent = err.message; }
  }, 250);
});
function renderCatCard(i) {
  const old = $(`#cat-list .cat-card[data-i="${i}"]`);
  if (old) old.outerHTML = catCardHTML(cat.items[i], i);
}
function focusCat(i, scroll = true) {
  if (!cat.items.length) return;
  const prev = cat.focus;
  cat.focus = Math.max(0, Math.min(cat.items.length - 1, i));
  $(`#cat-list .cat-card[data-i="${prev}"]`)?.classList.remove("focus");
  const el = $(`#cat-list .cat-card[data-i="${cat.focus}"]`);
  el?.classList.add("focus");
  if (scroll) el?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  if (cat.focus >= cat.items.length - 3 && catHasMore()) openCatalogue({ append: true });
}
function catBumpCounts(from, to) {
  if (from === to) return;
  cat.counts[from] = Math.max(0, (cat.counts[from] || 0) - 1);
  cat.counts[to] = (cat.counts[to] || 0) + 1;
  renderCatChips();
}
async function gradeCat(i, grade) {
  const r = cat.items[i]; if (!r) return;
  if (vrGradeRefused(r, grade)) return;
  // shown at once — stays in place (dimmed) so the list doesn't jump and Z still has context;
  // Stash gets it behind the screen, and the card takes Stash's answer when it comes
  const guess = gradeGuess(grade, r.vr);
  catBumpCounts(r.tier, guess.tier);
  cat.items[i] = { ...r, ...guess, _graded: true };
  renderCatCard(i);
  focusCat(i + 1);
  const at = () => cat.items.findIndex((x) => x.scene_id === r.scene_id);     // the list may have changed meanwhile
  try {
    // in Settle (or an Arbiter cell) a grade is your ruling: it won't be asked again
    const fresh = await queueGrade(r.scene_id, grade, "Z", { settle: cat.view === "settle" || cat.view === "arbiter" });
    const j = at(); if (j < 0) return;
    catBumpCounts(cat.items[j].tier, fresh.tier);
    cat.items[j] = { ...cat.items[j], ...fresh, moments: r.moments, stream: r.stream, pred: r.pred, _graded: true };
    renderCatCard(j);
  } catch (e) {
    toast(`Not saved — ${r.title || "scene " + r.scene_id}: ${e.message}`, true);
    const j = at(); if (j < 0) return;
    catBumpCounts(cat.items[j].tier, r.tier);
    cat.items[j] = r;
    renderCatCard(j);
  }
}
async function keepCat(i) {
  const r = cat.items[i]; if (!r) return;
  try {
    const fresh = await keepAsIs(r.scene_id);
    cat.items[i] = { ...r, ...fresh, moments: r.moments, stream: r.stream, pred: r.pred, suggest: null, _graded: true };
    renderCatCard(i);
    focusCat(i + 1);
  } catch (e) { toast(e.message, true); }
}
async function undoCatGrade() {
  await gradesSaved();
  const sid = gradeUndo.length ? gradeUndo[gradeUndo.length - 1].sid : null;
  const fresh = await undoGrade();
  if (!fresh) return;
  if (fresh.bulk) { openCatalogue(); return; }
  const i = cat.items.findIndex((r) => r.scene_id === sid);
  if (i < 0) return;
  catBumpCounts(cat.items[i].tier, fresh.tier);
  cat.items[i] = { ...cat.items[i], ...fresh, _graded: false };
  renderCatCard(i); focusCat(i);
}
// watching a Catalogue scene opens the Review player on this same list (Likely
// keepers, Quality check, a tier…), at that scene — or at the moment clicked
function watchCat(i, j = null) {
  const r = cat.items[i]; if (!r) return;
  const m = j != null ? (r.moments || [])[j] : null;
  rv.startAt = m ? { sid: r.scene_id, t: m.t } : null;
  cat.focus = i;
  rv.fromCatalogue = true;
  go("review");
}
$("#cat-chips")?.addEventListener("click", (e) => {
  const b = e.target.closest(".cat-chip"); if (!b) return;
  setDupeMode(false);
  cat.isNew = false;
  cat.tier = b.dataset.t; cat.view = ""; openCatalogue();
});
$("#cat-views")?.addEventListener("click", (e) => {
  const b = e.target.closest(".cat-view"); if (!b || b.disabled) return;
  showView("catalogue");
  cat.isNew = false;
  cat.view = cat.view === b.dataset.v ? "" : b.dataset.v;
  openCatalogue();
});
function catConceptSort() {
  const v = ($("#cat-sort") || {}).value || "";
  return v.startsWith("concept:") ? v.slice(8) : null;
}
$("#btn-cat-board")?.addEventListener("click", () => {
  const cxs = catConceptSort();
  if (cxs) { window.open("/megaboard/?" + new URLSearchParams({ src: "concept", key: cxs }), "_blank"); return; }
  if (!cat.tier) return;
  window.open("/megaboard/?src=" + encodeURIComponent("tier:" + cat.tier), "_blank");
});
$("#btn-cat-reel")?.addEventListener("click", async () => {
  if (!cat.tier) return;
  const name = TIER_NAMES[cat.tier], count = 300;
  if (!confirm(`Export the best ${count} moments across your ${name} scenes as one video?\n\n` +
    `Moments are picked for variety across scenes, each clip held until the picture changes, ` +
    `and re-encoded to your Export-quality setting — it can take a while. ` +
    `The file appears under Megaboard → Exported videos.`)) return;
  try {
    const j = await api(`/api/catalogue/reel?tiers=${encodeURIComponent(cat.tier)}&count=${count}`, { method: "POST" });
    toast(`Building the ${name} reel… (Megaboard → Exported videos when ready)`);
    if (j && j.id) pollPerformerReel(j.id, name);
  } catch (e) { toast(e.message, true); }
});
$("#btn-cat-train")?.addEventListener("click", async () => {
  const btn = $("#btn-cat-train");
  btn.disabled = true; btn.textContent = "Training…";
  $("#cat-model").textContent = "learning your tiers from every graded scene — this can take a minute on a big library…";
  try {
    const r = await api("/api/catalogue/train", { method: "POST" });
    toast(r.trained ? `Trained on ${r.n} scenes — tier guesses are ${W.accuracy(r.cv.exact)} (${Math.round(r.cv.exact * 100)}% exact)` : r.reason, !r.trained);
  } catch (err) { toast(err.message, true); }
  openCatalogue();
});
$("#cat-list")?.addEventListener("click", (e) => {
  const card = e.target.closest(".cat-card"); if (!card) return;
  const i = +card.dataset.i;
  const ub = e.target.closest(".cat-upg");
  if (ub) { searchUpgrade(cat.items[i], ub); return; }
  if (e.target.closest(".cat-selbox")) {
    e.preventDefault();
    toggleCatSel(i, e.shiftKey);
    return;
  }
  const g = e.target.closest(".cat-g");
  if (g) { focusCat(i, false); gradeCat(i, g.dataset.g); return; }
  if (e.target.closest(".cat-keep")) { focusCat(i, false); keepCat(i); return; }
  const m = e.target.closest(".cat-m");
  if (m) { focusCat(i, false); watchCat(i, +m.dataset.j); return; }
  if (e.target.closest(".cat-cover")) { focusCat(i, false); watchCat(i); return; }
  focusCat(i, false);
});
let catQT;
$("#cat-q")?.addEventListener("input", () => { clearTimeout(catQT); catQT = setTimeout(() => openCatalogue(), 500); });
$("#cat-q")?.addEventListener("keydown", (e) => { if (e.key === "Enter") { clearTimeout(catQT); openCatalogue(); } });
for (const sel of ["#cat-res", "#cat-mbps"]) $(sel)?.addEventListener("change", () => openCatalogue());
$("#cat-sort")?.addEventListener("change", () => {
  cat.sortTouched = true; cat.sortDir = "";          // a new key starts in its natural direction
  openCatalogue();
});
$("#cat-dir")?.addEventListener("click", () => {
  const d = SORT_DIRS[$("#cat-sort").value]; if (!d) return;
  cat.sortTouched = true;
  cat.sortDir = (cat.sortDir || d[0]) === "desc" ? "asc" : "desc";
  openCatalogue();
});
$("#btn-cat-refresh")?.addEventListener("click", () => openCatalogue({ refresh: true }));
$("#btn-cat-more")?.addEventListener("click", () => openCatalogue({ append: true }));
document.addEventListener("keydown", (e) => {
  if (!$("#catalogue")?.classList.contains("active") || !$("#viewer").hidden) return;
  if (e.target.closest("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (gradeKey(k)) { e.preventDefault(); gradeCat(cat.focus, GRADES[+k - 1]); }
  else if (k === "n") { e.preventDefault(); gradeCat(cat.focus, NO_LEARN); }
  else if (k === "j" || k === "arrowdown") { e.preventDefault(); focusCat(cat.focus + 1); }
  else if (k === "k" || k === "arrowup") { e.preventDefault(); focusCat(cat.focus - 1); }
  else if (k === "enter") { e.preventDefault(); watchCat(cat.focus); }
  else if (k === "z") { e.preventDefault(); undoCatGrade(); }
  else if (k === "x") { e.preventDefault(); toggleCatSel(cat.focus, e.shiftKey); }
  else if (k === "escape" && cat.sel.size) { e.preventDefault(); cat.sel.clear(); renderCatList(); renderCatBulk(); }
});

// --- Catalogue: select several scenes and grade them together ------------------
function toggleCatSel(i, range) {
  const r = cat.items[i]; if (!r) return;
  const on = !cat.sel.has(r.scene_id);
  const [a, b] = range && cat.anchor != null ? [Math.min(cat.anchor, i), Math.max(cat.anchor, i)] : [i, i];
  for (let k = a; k <= b; k++) {
    const id = cat.items[k].scene_id;
    if (on) cat.sel.add(id); else cat.sel.delete(id);
    $(`#cat-list .cat-card[data-i="${k}"]`)?.classList.toggle("sel", on);
    const box = $(`#cat-list .cat-card[data-i="${k}"] .cat-sel`); if (box) box.checked = on;
  }
  cat.anchor = i;
  renderCatBulk();
}
function renderCatBulk() {
  const bar = $("#cat-bulk"); if (!bar) return;
  const n = cat.sel.size;
  bar.hidden = n === 0 && !cat.bulkBusy;
  if (cat.bulkBusy) return;
  $("#cat-bulk-n").textContent = plural(n, "scene") + " selected";
  const allRejected = n > 0 && cat.items.filter((r) => cat.sel.has(r.scene_id)).every((r) => r.tier === "rejected");
  const ds = $("#btn-cat-delsel"); if (ds) ds.hidden = !allRejected;
  $("#cat-bulk-grades").innerHTML = GRADES.map((g) =>
    `<button class="cat-g g-${g}" data-g="${g}">${esc(gradeName(g))}</button>`).join("");
}
async function gradeSelected(grade) {
  const ids = cat.items.filter((r) => cat.sel.has(r.scene_id)).map((r) => r.scene_id);
  if (!ids.length || cat.bulkBusy) return;
  const tagged = grade !== "reject";
  const note = tagged
    ? `\n\nEach one gets the "${TIER_TAGS[grade] || grade}" tag (other tier tags removed) and is marked organized — your renamer will move ${ids.length === 1 ? "the file" : "these files"}.`
    : "\n\nOnly the rating changes (1★); tags and organized are left alone.";
  if (!confirm(`Grade ${plural(ids.length, "scene")} as ${gradeName(grade)}?${note}\n\nOne Z undoes the whole batch.`)) return;
  cat.bulkBusy = true;
  $("#cat-bulk-grades").innerHTML = "";
  try {
    const job = await api("/api/catalogue/grade-bulk", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scene_ids: ids, grade }),
    });
    const j = await waitJob(job.id, (x) => {
      const p = x.progress || {};
      $("#cat-bulk-n").textContent = `Grading ${p.done ?? 0}/${p.total ?? ids.length} as ${gradeName(grade)}…`;
    });
    if (j.status === "error") throw new Error(j.error);
    const r = j.result;
    if (r.previous.length) gradeUndo.push({ bulk: true, items: r.previous, grade });
    toast(`${plural(r.graded, "scene")} → ${gradeName(grade)}${r.failed.length ? ` · ${r.failed.length} failed` : ""} — Z to undo`, !!r.failed.length);
  } catch (e) { toast(e.message, true); }
  cat.bulkBusy = false;
  cat.sel.clear();
  openCatalogue();
}
$("#cat-bulk")?.addEventListener("click", (e) => {
  const g = e.target.closest(".cat-g");
  if (g) { gradeSelected(g.dataset.g); return; }
  if (e.target.closest("#btn-cat-selall")) {
    cat.items.forEach((r) => cat.sel.add(r.scene_id));
    renderCatList(); renderCatBulk();
  } else if (e.target.closest("#btn-cat-selnone")) {
    cat.sel.clear(); renderCatList(); renderCatBulk();
  }
});
// --- deleting rejects (files included) — preview, tick, then delete ---------------
// One confirm dialog for every deletion: lists the files; "Delete the video
// files too" starts ticked (like Stash) — unticked removes the scenes from Stash
// but leaves the files on disk. `summary` / `goLabel` may be functions of it.
function showDeleteDialog({ title, summary, note, items, total, goLabel, capable = true, run }) {
  const dlg = $("#del-dlg");
  const val = (x, df) => (typeof x === "function" ? x(df) : x);
  $("#del-title").textContent = title;
  $("#del-note").textContent = note || "";
  $("#del-list").innerHTML = items.map((r) => `<div class="hist-row"><span class="hist-what" title="${esc(r.path || "")}">${esc(r.title || r.path)}</span>
    <span class="dim">${r.size ? fmtBytes(r.size) : ""}</span></div>${(r.more || []).map((p) => `<div class="hist-row"><span class="hist-what dim del-more" title="${esc(p)}">+ ${esc(p)}</span></div>`).join("")}`).join("") +
    (total > items.length ? `<div class="dim">…and ${total - items.length} more</div>` : "");
  const ack = $("#del-ack"), go = $("#btn-del-go"), cancel = $("#btn-del-cancel");
  ack.checked = true; cancel.disabled = false;
  $("#del-status").textContent = capable ? "" : "Your Stash version can't delete scenes from the API — update Stash to use this.";
  ack.disabled = !capable; go.disabled = !capable;
  const sync = () => {
    const df = ack.checked;
    $("#del-summary").innerHTML = val(summary, df);
    go.textContent = val(goLabel, df);
    go.classList.toggle("keep-files", !df);
    $("#del-keep-note").hidden = df;
  };
  sync();
  ack.onchange = sync;
  cancel.onclick = () => dlg.close();
  go.onclick = async () => {
    const deleteFile = ack.checked;
    go.disabled = true; ack.disabled = true; cancel.disabled = true;
    try {
      await run((msg) => { $("#del-status").textContent = msg; }, deleteFile);
      dlg.close();
    } catch (e) { $("#del-status").textContent = e.message; toast(e.message, true); }
    cancel.disabled = false;
  };
  dlg.showModal();
}
async function openDeleteDialog(ids) {
  let d;
  try {
    d = await api("/api/catalogue/delete-preview" + (ids ? "?ids=" + encodeURIComponent(ids.join(",")) : ""));
  } catch (e) { toast(e.message, true); return; }
  if (!d.count) { toast("Nothing rated 1★ to delete"); return; }
  showDeleteDialog({
    title: ids ? "Delete selected rejects" : "Delete all rejected scenes",
    summary: (df) => df
      ? `<b>${plural(d.count, "scene")}</b> · <b>${fmtBytes(d.bytes)}</b> will be deleted from Stash, with their files.${d.files > d.count ? ` <b>Some have more than one file: ${plural(d.files, "file")} in all</b>, listed first.` : ""}`
      : `<b>${plural(d.count, "scene")}</b> will be removed from Stash — the files (${fmtBytes(d.bytes)}) stay on disk.`,
    note: "Each scene is re-checked right before deletion — anything no longer rated 1★ is skipped. " +
      "Every deleted file is recorded in Settings → History. Peaks remembers what the rejects looked like, " +
      "so keeper triage keeps learning from them.",
    items: d.items, total: d.count, capable: d.capable,
    goLabel: (df) => df ? `Delete ${plural(d.files || d.count, "file")}` : `Remove ${plural(d.count, "scene")} from Stash`,
    run: async (status, deleteFile) => {
      const job = await api("/api/catalogue/delete", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scene_ids: d.ids, confirm: true, delete_file: deleteFile }),   // exactly what was previewed
      });
      const j = await waitJob(job.id, (x) => {
        const p = x.progress || {};
        status(`deleting ${p.done ?? 0}/${p.total ?? d.count}…`);
      });
      if (j.status === "error") throw new Error(j.error);
      const r = j.result;
      const extra = [r.refused.length ? `${r.refused.length} skipped (no longer 1★)` : "",
        r.failed.length ? `${r.failed.length} failed` : ""].filter(Boolean).join(" · ");
      toast((r.files_deleted === false
        ? `Removed ${plural(r.deleted, "scene")} from Stash · files kept`
        : `Deleted ${plural(r.deleted, "scene")} · freed ${fmtBytes(r.freed_bytes)}`) + (extra ? " · " + extra : ""), !!r.failed.length);
      cat.sel.clear(); openCatalogue(); loadHistory();
    },
  });
}
// --- duplicates: copies of one video, and cuts or clips of one, told from the footage ------
const dupe = { on: false, data: null };
// duplicates live on their own page now; kept for callers that toggle the old mode
function setDupeMode(on) {
  dupe.on = on;
  if (on) go("dupes");
}
function dupeRecTitle(g) {
  return g.keep_why ? `Why: ${g.keep_why}` : g.keep_by === "picture" ? "Best picture by your learned bar" : "Most pixels, then bitrate, then size";
}
function dupeCopyHTML(r, g) {
  const q = r.quality || {};
  const rec = r.scene_id === g.keep;
  const added = (r.created_at || "").slice(0, 10);
  const measuring = (g.unmeasured || []).includes(r.scene_id);
  return `<div class="dupe-copy ${rec ? "rec" : ""}" data-sid="${esc(r.scene_id)}">
    <div class="dupe-media"><img class="cat-cover" data-lsrc="/api/scene/${encodeURIComponent(r.scene_id)}/cover" onerror="this.style.visibility='hidden'" />
      <button class="dupe-play" title="Play this copy">▶</button></div>
    <div class="dupe-facts">
      <div>${rec ? `<span class="dupe-rec" title="${esc(dupeRecTitle(g))}">★ Recommended${g.keep_by === "picture" ? " — best picture" : g.keep_by === "tie" ? " — pictures tie" : ""}</span> ` : ""}${tierBadge(r.rating100, r.o_counter, { showUnreviewed: true, vr: r.vr })}</div>
      ${rec && g.keep_why ? `<div class="dupe-why dim">${esc(g.keep_why)}</div>` : ""}
      ${(g.picture || {})[r.scene_id] ? `<div>${picChipHTML(g.picture[r.scene_id], { long: true })}</div>` : measuring ? '<div class="faint small">picture not measured yet</div>' : ""}
      <div class="dupe-q"><b>${esc(q.res || "?")}</b>${q.w ? ` <span class="muted">${q.w}×${q.h}</span>` : ""} · <b>${q.mbps != null ? q.mbps + " Mbps" : "? Mbps"}</b> · ${esc((q.codec || "").toUpperCase())} ${q.fps ? Math.round(q.fps) + "fps" : ""}</div>
      <div class="dim">${r.size ? fmtBytes(r.size) : "size ?"} · ${r.duration ? fmt(r.duration) : "?"}${added ? " · added " + esc(added) : ""}</div>
      <div class="dim dupe-path" title="${esc(r.path)}">${esc(r.path)}</div>
      ${(r.more_files || []).map((f) => `<div class="dim dupe-path" title="${esc(f.path)}">+ ${esc(f.path)} (${fmtBytes(f.size)}), goes with it</div>`).join("")}
    </div>
    ${g.shared ? `<div class="dupe-shared">${g.shared[r.scene_id]}% of this one is in the other</div>` : ""}
    <button class="${rec ? "primary" : "ghost"} dupe-keep">${g.action === "delete_all" ? "Keep this (stays rejected)"
      : `Keep this, delete ${g.scenes.length === 2 ? "the other" : "the others"}`}</button>
  </div>`;
}
function renderDupes() {
  const d = dupe.data, box = $("#dupe-list");
  if (!d || !d.groups) { box.innerHTML = ""; return; }
  const same = d.groups.filter((g) => g.kind === "same").length, part = d.groups.filter((g) => g.kind === "part").length;
  setDupeCount(d.groups.length - part);
  $("#btn-dupe-all").hidden = !same;
  $("#dupe-status").textContent = `${plural(d.groups.length - part, "group")} of copies · ${fmtBytes(d.reclaim)} reclaimable` +
    (d.ignored ? ` · ${d.ignored} marked not duplicates` : "") + ` · checked ${d.checked_at}` +
    (d.stale ? " · ⚠ grades may be out of date (Stash unreachable)" : "");
  const card = (g, gi) => `<div class="dupe-group" data-g="${gi}">
      <div class="dupe-head"><b>${esc(g.scenes[0].title)}</b>
        <span class="dim">${g.kind === "part" ? "2 scenes" : `${g.scenes.length} copies · ${fmtBytes(g.reclaim)} to reclaim`}${g.best_grade ? " · graded " + esc(TIER_NAMES[g.best_grade]) : ""}</span>
        <span class="grow"></span>${(g.unmeasured || []).length ? `<button class="ghost dupe-measure" title="Measure the picture of the copies that aren't yet, so the recommendation can go by it">◎ Measure ${plural(g.unmeasured.length, "copy", "copies")}</button>` : ""}
        <button class="ghost dupe-compare" title="Watch the copies side by side, at the same moment">⧉ Compare copies</button>
        <button class="ghost dupe-ignore">Not duplicates</button></div>
      ${g.why ? `<div class="dupe-how${g.kind === "unchecked" ? " unsure" : ""}">${g.kind === "unchecked" ? "<b>Not checked.</b> " : ""}${esc(g.why)}</div>` : ""}
      ${g.action === "delete_all" ? `<div class="dupe-reject"><span>✕ You rejected scene ${esc(g.rejected[0])} — this whole group is a reject. Delete all copies?</span>
        <button class="primary dupe-delall">Delete all copies</button></div>` : ""}
      <div class="dupe-copies">${g.scenes.map((r) => dupeCopyHTML(r, g)).join("")}</div></div>`;
  const list = (part) => d.groups.map((g, gi) => ((g.kind === "part") === part ? card(g, gi) : "")).join("");
  box.innerHTML = dupeTrustHTML(d.trust) + (d.groups.length ? (same + part < d.groups.length || same ? `<div class="dupe-h"><h2>Same video</h2><span class="dim">Nearly all of the footage is the same.</span></div>${list(false)}` : "")
    + (part ? `<div class="dupe-h"><h2>Different length</h2><span class="dim">A trimmed version, or a clip of a longer scene. Peaks doesn't pick one, and nothing here is queued for you.</span></div>${list(true)}` : "")
    : '<p class="dim">No duplicates found.</p>');
}
// how far to believe the search, measured on this library
function dupeTrustHTML(t) {
  if (!t) return "";
  const bits = [`${plural(t.scanned, "scene")} of ${t.scenes} could be checked, ${plural(t.compared, "likely pair")} compared.`];
  if (t.sure) bits.push(`Peaks agrees with Stash on ${t.agreed} of the ${plural(t.sure, "pair")} Stash is sure of.`);
  if (t.chance && t.chance.n) bits.push(`Of ${t.chance.n} pairs that can't match, ${t.chance.wrong || "none"} did.`);
  return `<details class="howto dupe-trust"><summary>How far to trust this search</summary><p>${esc(bits.join(" "))}</p></details>`;
}
async function openDupes() {
  try { const d = await api("/api/duplicates"); if (d.groups) { dupe.data = d; renderDupes(); } } catch {}
  pollDupeQueue();
  if (!dupe.data) $("#dupe-list").innerHTML = '<div class="empty">Press <b>Find duplicates</b>. Peaks compares the footage of your scenes, and nothing is deleted until you say so.</div>';
}
$("#btn-cat-new")?.addEventListener("click", () => {
  showView("catalogue");
  cat.isNew = !cat.isNew;
  if (cat.isNew) { cat.tier = ""; cat.view = ""; }
  openCatalogue();
});
// POST that may come back 409 needs_confirm: ask, then retry with confirm=true
async function postConfirmed(url) {
  const r = await fetch(url, { method: "POST" }); swrForget();
  if (r.status === 409) {
    let d = null;
    try { d = (await r.clone().json()).detail; } catch { /* not json */ }
    if (d && d.needs_confirm) {
      if (!confirm(d.message)) throw new Error("Cancelled");
      return api(url + (url.includes("?") ? "&" : "?") + "confirm=true", { method: "POST" });
    }
  }
  if (r.status === 401) { location.reload(); throw new Error("session expired"); }
  if (!r.ok) {
    let msg = r.status;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return r.json();
}
async function startIngest() {
  try {
    const job = await postConfirmed("/api/ingest");
    tracked.add(job.id);
    const btn = $("#btn-ingest"), statusEl = $("#ingest-status"), logEl = $("#ingest-log"), stop = $("#btn-ingest-stop");
    if (btn) { btn.disabled = true; logEl.hidden = false; wireStop(stop, statusEl, job.id); }
    const cb = $("#btn-cat-ingest"); if (cb) cb.disabled = true;
    const j = await waitJob(job.id, (x) => {
      renderIngestSteps(x);
      const m = (x.log || []).join("\n").match(/scan done: (\d+) new/);
      const rb = $("#btn-ingest-review");
      if (rb && m && +m[1] > 0) { rb.hidden = false; rb.textContent = `▶ Review ${plural(+m[1], "new scene")} now`; }
      const p = x.progress || {}, line = (x.log || []).slice(-1)[0] || "starting…";
      $("#cat-status").textContent = "Ingest: " + line;
      if (statusEl) statusEl.textContent = `${x.status}${p.stage && p.stage !== "done" ? " · " + p.stage : ""} · ${x.elapsed}s`;
      if (logEl) { logEl.textContent = (x.log || []).join("\n"); logEl.scrollTop = logEl.scrollHeight; }
    }, 1500);
    if (btn) { btn.disabled = false; if (stop) stop.hidden = true; }
    if (cb) cb.disabled = false;
    renderIngestSteps(j);
    if (j.status === "error") { toast("Ingest failed: " + j.error, true); $("#cat-status").textContent = ""; return; }
    if (j.status === "cancelled") { toast("Ingest stopped."); return; }
    const r = j.result;
    toast(`Ingest done: ${plural(r.new, "new scene")}${r.duplicates ? ` · ${plural(r.duplicates, "duplicate group")}` : ""}`);
    loadHistory();
    if (r.new) { setDupeMode(false); cat.isNew = true; cat.tier = ""; cat.view = ""; }
    if (cat.loaded || r.new) openCatalogue({ refresh: true });
  } catch (e) { toast(e.message, true); }
}
// the five ingest steps light up from the job's log ("2/5 identify: …", "scan done: …")
const INGEST_STEPS = ["scan", "identify", "auto tag", "embed", "duplicates"];
function renderIngestSteps(job) {
  const box = $("#ingest-steps"); if (!box) return;
  const log = (job.log || []).join("\n");
  let cur = -1;
  INGEST_STEPS.forEach((st, i) => { if (log.includes(`${i + 1}/5 ${st}`)) cur = i; });
  const finished = job.status !== "running";
  box.querySelectorAll(".st").forEach((el, i) => {
    const note = (job.result && job.result.stages || {})[INGEST_STEPS[i]];
    el.classList.toggle("done", i < cur || (finished && job.status === "done" && (i <= cur || !!note)));
    el.classList.toggle("run", !finished && i === cur);
    el.classList.toggle("fail", finished && job.status === "error" && i === cur);
    if (note) el.querySelector("span").textContent = note;
  });
}
$("#btn-ingest")?.addEventListener("click", startIngest);
$("#btn-ingest-review")?.addEventListener("click", () => { rv.forceIngest = true; go("review"); });
$("#btn-top-ingest")?.addEventListener("click", () => {
  if (confirm("Ingest new files?\n\nStash scans the library (phashes on), identifies and auto-tags the new scenes with your saved task defaults, then Peaks embeds them and checks for duplicates.")) {
    go("activity"); startIngest();
  }
});
$("#btn-cat-ingest")?.addEventListener("click", () => {
  if (confirm("Ingest new files?\n\nStash scans the library (phashes on), identifies and auto-tags the new scenes with your saved task defaults, then Peaks embeds them and checks for duplicates.")) startIngest();
});
$("#btn-cat-dupes")?.addEventListener("click", () => go("dupes"));
$("#btn-dupe-scan")?.addEventListener("click", async () => {
  const btn = $("#btn-dupe-scan"); btn.disabled = true;
  try {
    const job = await api("/api/duplicates/scan", { method: "POST" });
    const st = $("#dupe-status"), stop = $("#btn-dupe-stop");
    stop.hidden = false; stop.disabled = false;
    stop.onclick = () => { stop.disabled = true; api(`/api/jobs/${job.id}/cancel`, { method: "POST" }).catch((e) => toast(e.message, true)); };
    st.textContent = "Starting…";
    const j = await waitJob(job.id, (x) => {
      const p = x.progress || {};
      if (p.stage) st.textContent = p.stage[0].toUpperCase() + p.stage.slice(1) + (p.total ? `, ${Math.round(100 * p.done / p.total)}%` : "…");
    }, 1500);
    if (j.status === "error") throw new Error(j.error);
    if (j.status === "cancelled" || j.result?.stopped) { st.textContent = ""; toast("Stopped. What was found before is still here."); }
    const d = await api("/api/duplicates"); if (d.groups) { dupe.data = d; renderDupes(); }
  } catch (e) { $("#dupe-status").textContent = ""; toast(e.message, true); }
  btn.disabled = false; $("#btn-dupe-stop").hidden = true;
});
$("#dupe-list")?.addEventListener("click", async (e) => {
  const gEl = e.target.closest(".dupe-group"); if (!gEl) return;
  const g = dupe.data.groups[+gEl.dataset.g];
  if (e.target.closest(".dupe-ignore")) {
    try {
      await api("/api/duplicates/ignore", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scene_ids: g.scenes.map((r) => r.scene_id) }) });
      dupe.data.groups = dupe.data.groups.filter((x) => x !== g); dupe.data.ignored = (dupe.data.ignored || 0) + 1;
      renderDupes(); toast("Marked as not duplicates — this group won't show again");
    } catch (err) { toast(err.message, true); }
    return;
  }
  if (e.target.closest(".dupe-compare")) { openDupeCompare(g); return; }
  if (e.target.closest(".dupe-measure")) { measureDupeGroup(g, e.target.closest(".dupe-measure")); return; }
  const copy = e.target.closest(".dupe-copy");
  if (e.target.closest(".dupe-play") && copy) { playDupeCopy(copy, g); return; }
  if (e.target.closest(".dupe-keep") && copy) {
    // no dialog, no waiting: the decision is queued and the group leaves the list
    dupeKeep(g, copy.dataset.sid);
  }
  if (e.target.closest(".dupe-delall")) dupeKeep(g, null);           // a scene you rejected: every copy goes
});
// one copy, playing in its own card (a second click on another copy stops this one)
function stopDupeCopies() {
  document.querySelectorAll("#dupe-list .dupe-media video").forEach((v) => {
    v.pause(); v.removeAttribute("src"); v.load(); v.remove();
  });
}
function playDupeCopy(copy, g) {
  stopDupeCopies();
  const r = g.scenes.find((x) => x.scene_id === copy.dataset.sid); if (!r || !r.stream) return;
  const media = copy.querySelector(".dupe-media");
  const v = document.createElement("video");
  v.controls = true; v.playsInline = true; v.className = "dupe-video";
  v.src = sceneStreamUrl(r.stream);
  v.addEventListener("loadedmetadata", () => {
    try { v.currentTime = (v.duration || 0) * 0.2; } catch {}
    // with sound if the browser allows it, else muted (the controls unmute)
    v.play().catch(() => { v.muted = true; v.play().catch(() => {}); });
  }, { once: true });
  media.appendChild(v);
}
async function measureDupeGroup(g, btn) {
  btn.disabled = true; btn.textContent = "Measuring…";
  try {
    const job = await api("/api/duplicates/measure", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scene_ids: g.unmeasured }) });
    const j = await waitJob(job.id, (x) => {
      const p = x.progress || {};
      btn.textContent = `Measuring ${p.done ?? 0}/${p.total ?? g.unmeasured.length}…`;
    }, 1500);
    if (j.status === "error") throw new Error(j.error);
    const d = j.result && j.result.duplicates;
    if (d && d.groups) { dupe.data = d; renderDupes(); }
    toast(`Measured ${plural(j.result.measured, "copy", "copies")}${j.result.failed ? ` · ${j.result.failed} couldn't be read` : ""}`);
  } catch (err) { toast(err.message, true); btn.disabled = false; btn.textContent = "◎ Measure again"; }
}
async function dupeKeep(g, keep) {                 // keep null: delete every copy
  const others = g.scenes.filter((r) => r.scene_id !== keep).map((r) => r.scene_id);
  const df = dupeDeleteFiles();
  const more = df ? g.scenes.filter((r) => r.scene_id !== keep).flatMap((r) => (r.more_files || []).map((f) => f.path)) : [];
  if (more.length && !confirm(`A copy you're deleting has more than one file. These go too:\n\n${more.join("\n")}`)) return;
  const vault = g.scenes.filter((r) => r.scene_id !== keep && r.tier === "merveilleuse");
  if (vault.length && !confirm(`${vault.map((r) => `“${r.title || "Scene " + r.scene_id}”`).join(", ")} ${vault.length > 1 ? "are" : "is"} in the vault (${gradeName("merveilleuse")}).\n\n${df ? "Delete" : "Remove"} ${vault.length > 1 ? "them" : "it"} anyway?${keep ? " The copy you keep takes the grade." : ""}`)) return;
  dupe.data.groups = dupe.data.groups.filter((x) => x !== g);
  dupe.data.reclaim -= g.reclaim;
  renderDupes();
  try {
    const r = await api("/api/duplicates/queue", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ keep, delete: others, delete_file: df, vault_ok: vault.map((r) => r.scene_id) }) });
    renderDupeQueue(r);
    toast(keep ? `Queued: keeping 1, ${df ? "deleting" : "removing"} ${plural(others.length, "copy", "copies")} — Undo in the bar for 5 s`
      : `Queued: ${df ? "deleting" : "removing"} all ${others.length} copies — Undo in the bar for 5 s`);
  } catch (err) {
    toast(err.message, true);
    dupe.data.groups.push(g); dupe.data.groups.sort((x, y) => (x.kind === "part") - (y.kind === "part") || y.reclaim - x.reclaim);
    dupe.data.reclaim += g.reclaim; renderDupes();
  }
}
// --- compare a duplicate group's copies: large, together, at the same moment ---------
// They play the same moment — a 20 s stretch on a loop, kept in step — and you judge the
// picture with your own eyes before keeping one. A copy that starts later (an intro, a clip)
// or runs a little faster has its own time for that moment: g.line, {scene: [rate, seconds]}.
const dcmp = { g: null, t: 0, span: 20, playing: true, hear: null };
function dcmpVideos() { return [...document.querySelectorAll("#dupe-cmp video")]; }
function dcmpAt(sid, t) { const l = (dcmp.g.line || {})[sid]; return l ? t * l[0] + l[1] : t; }
function dcmpSid(v) { return v.closest(".dcmp-side").dataset.sid; }
function dcmpRange() {                              // the stretch every copy has, in the time of the group's line
  let lo = 0, hi = Infinity;
  for (const v of dcmpVideos()) {
    const sid = dcmpSid(v), r = dcmp.g.scenes.find((x) => x.scene_id === sid), d = v.duration > 0 ? v.duration : r?.duration || 0;
    const [k, c] = (dcmp.g.line || {})[sid] || [1, 0];
    lo = Math.max(lo, -c / k); if (d > 0) hi = Math.min(hi, (d - c) / k);
  }
  return hi === Infinity || hi <= lo ? [0, 0] : [lo, hi];
}
function dcmpFrac(f) { const [lo, hi] = dcmpRange(); dcmpSeek(lo + (hi - lo) * f); }
function dcmpSeek(t) {
  const [lo, hi] = dcmpRange(), dur = hi - lo;
  dcmp.span = Math.min(20, dur * 0.9 || 20);
  dcmp.t = Math.max(lo, Math.min(t, Math.max(lo, hi - dcmp.span)));
  for (const v of dcmpVideos()) {
    const go = () => { try { v.currentTime = dcmpAt(dcmpSid(v), dcmp.t); } catch {} if (dcmp.playing) v.play().catch(() => {}); };
    if (v.readyState >= 1) go(); else v.addEventListener("loadedmetadata", go, { once: true });
  }
  const sc = $("#dcmp-scrub"); if (sc && dur) sc.value = Math.round(1000 * (dcmp.t - lo) / dur);
}
function dcmpPlay(on) {
  dcmp.playing = on;
  for (const v of dcmpVideos()) { if (on) v.play().catch(() => {}); else v.pause(); }
  const b = $("#dcmp-play"); if (b) b.textContent = on ? "⏸ Pause all" : "▶ Play all";
}
function dcmpSound() {
  document.querySelectorAll("#dupe-cmp .dcmp-side").forEach((el) => {
    const on = el.dataset.sid === dcmp.hear;
    el.querySelector("video").muted = !on; el.classList.toggle("hearing", on);
  });
}
function closeDupeCompare() {
  const box = $("#dupe-cmp"); if (!box) return;
  for (const v of dcmpVideos()) { try { v.pause(); } catch {} v.removeAttribute("src"); v.load(); }
  box.remove(); dcmp.g = null;
  document.removeEventListener("keydown", dcmpKeys, true);
}
function dcmpKeys(e) {
  if (!dcmp.g || e.target.closest("input, select, textarea")) return;
  const k = e.key.toLowerCase();
  if (k === "escape") { e.preventDefault(); e.stopPropagation(); closeDupeCompare(); }
  else if (k === " ") { e.preventDefault(); e.stopPropagation(); dcmpPlay(!dcmp.playing); }
  else if (k === "n") { e.preventDefault(); e.stopPropagation(); dcmpFrac(0.1 + Math.random() * 0.75); }
}
function openDupeCompare(g) {
  closeDupeCompare();
  stopDupeCopies();                                          // one copy playing in its card stops
  dcmp.g = g; dcmp.playing = true; dcmp.hear = null;
  const side = (r) => {
    const q = r.quality || {}, rec = r.scene_id === g.keep, pic = (g.picture || {})[r.scene_id];
    const facts = [q.res, q.w ? `${q.w}×${q.h}` : null, q.mbps != null ? `${q.mbps} Mbps` : null,
      (q.codec || "").toUpperCase() || null, r.size ? fmtBytes(r.size) : null].filter(Boolean).join(" · ");
    return `<div class="dcmp-side ${rec ? "rec" : ""}" data-sid="${esc(r.scene_id)}">
      <div class="dcmp-vid"><video playsinline muted preload="auto"></video>
        <button class="dcmp-full" title="Fullscreen">⛶</button><button class="dcmp-ear" title="Hear this copy">🔈</button></div>
      <div class="dcmp-meta">${rec ? `<span class="dupe-rec" title="${esc(dupeRecTitle(g))}">★ Recommended</span> ` : ""}<b>${esc(facts || "?")}</b>
        ${pic ? picChipHTML(pic, { long: true }) : '<span class="faint small">picture not measured</span>'}
        <span class="grow"></span><button class="${rec ? "primary" : "ghost"} dcmp-keep">Keep this</button></div>
      <div class="faint small dupe-path" title="${esc(r.path)}">${esc(r.path)}</div>
    </div>`;
  };
  const box = document.createElement("div");
  box.id = "dupe-cmp"; box.className = "dcmp";
  box.innerHTML = `<div class="dcmp-bar"><b>${esc(g.scenes[0].title || "Compare copies")}</b>
      <span class="dim small">${g.kind === "part" ? "2 scenes" : `${g.scenes.length} copies`} · same moment in each${g.keep_why ? " · Peaks: " + esc(g.keep_why) : ""}</span><span class="grow"></span>
      <button class="btn sm" id="dcmp-play">⏸ Pause all</button>
      <button class="btn sm ghost" id="dcmp-spot" title="Another spot (N)">↻ Another spot</button>
      <input type="range" id="dcmp-scrub" min="0" max="1000" value="0" title="Where in the scene" />
      <button class="btn sm ghost" id="dcmp-close" title="Close (Esc)">✕</button></div>
    <div class="dcmp-grid n${Math.min(g.scenes.length, 4)}">${g.scenes.map(side).join("")}</div>`;
  document.body.appendChild(box);
  box.querySelectorAll(".dcmp-side").forEach((el) => {
    const r = g.scenes.find((x) => x.scene_id === el.dataset.sid), v = el.querySelector("video");
    v.src = sceneStreamUrl(r.stream); v.loop = true;
    v.addEventListener("timeupdate", () => {                 // keep every copy on the same stretch
      if (!dcmp.g) return;
      const sid = el.dataset.sid, a = dcmpAt(sid, dcmp.t);
      if (v.currentTime > a + dcmp.span || v.currentTime < a - 1) { try { v.currentTime = a; } catch {} }
      const lead = dcmpVideos()[0];
      if (lead && v !== lead) {
        const s = dcmpSid(lead), want = a + (lead.currentTime - dcmpAt(s, dcmp.t));
        if (Math.abs(v.currentTime - want) > 0.4) { try { v.currentTime = want; } catch {} }
      }
    });
    el.addEventListener("mouseenter", () => { if (dcmp.hear) { dcmp.hear = el.dataset.sid; dcmpSound(); } });
    el.querySelector(".dcmp-ear").onclick = () => { dcmp.hear = el.dataset.sid; dcmpSound(); };
    el.querySelector(".dcmp-full").onclick = () => (v.requestFullscreen || v.webkitEnterFullscreen || (() => {})).call(v);
    el.querySelector(".dcmp-keep").onclick = () => { closeDupeCompare(); dupeKeep(g, el.dataset.sid); };
  });
  $("#dcmp-play").onclick = () => dcmpPlay(!dcmp.playing);
  $("#dcmp-spot").onclick = () => dcmpFrac(0.1 + Math.random() * 0.75);
  $("#dcmp-close").onclick = closeDupeCompare;
  $("#dcmp-scrub").oninput = (e) => dcmpFrac(+e.target.value / 1000);
  document.addEventListener("keydown", dcmpKeys, true);
  dcmpSound();
  dcmpFrac(0.25);
}
// --- the delete queue: decisions go in, a background worker works through them ---
function dupeDeleteFiles() {
  const el = $("#dupe-files"); return el ? el.checked : true;
}
(() => {
  const el = $("#dupe-files"); if (!el) return;
  try { el.checked = localStorage.getItem("peaks_dupe_files") !== "0"; } catch {}
  el.addEventListener("change", () => { try { localStorage.setItem("peaks_dupe_files", el.checked ? "1" : "0"); } catch {} });
})();
let dqTimer = null, dqSeen = 0;
function renderDupeQueue(q) {
  const bar = $("#dupe-queue"); if (!bar || !q) return;
  const busy = q.queued.length + q.running.length;
  const doneNow = q.done.filter((x) => x.finished_at > dqSeen);
  if (!busy && !q.failed.length && !doneNow.length) { bar.hidden = true; clearInterval(dqTimer); dqTimer = null; return; }
  bar.hidden = false;
  const total = busy + doneNow.length;
  const head = busy
    ? (q.paused ? `⏸ Paused · ${plural(q.queued.length, "group")} waiting`
       : !q.running.length ? `🕐 ${plural(q.queued.length, "group")} queued — starting in a moment`
       : `🗑 Deleting ${doneNow.length + 1} of ${total}${q.queued.length ? ` · ${q.queued.length} more queued` : ""}`)
    : `✓ Done · ${plural(doneNow.length, "group")} resolved`;
  const freed = doneNow.reduce((a, x) => a + (+(x.result || {}).freed_bytes || 0), 0);
  const now = Date.now() / 1000;
  const undoable = q.queued.filter((x) => x.not_before > now);
  bar.innerHTML = `<div class="dq-head"><b>${head}</b>${freed ? ` · ${fmtBytes(freed)} freed` : ""}
      ${q.queued_bytes ? ` · ${fmtBytes(q.queued_bytes)} to go` : ""}<span class="grow"></span>
      ${busy ? (q.paused ? `<button class="btn sm" data-dq="resume">Resume</button>` : `<button class="btn sm ghost" data-dq="stop" title="Finish the current group, then pause">Stop</button>`) : ""}
      ${q.queued.length ? `<button class="btn sm ghost" data-dq="clear" title="Drop what hasn't started — those groups come back">Clear queued</button>` : ""}
      ${!busy ? `<button class="btn sm ghost" data-dq="hide">Hide</button>` : ""}</div>
    ${q.running.map((x) => `<div class="dq-row">⏳ ${esc(x.title)}</div>`).join("")}
    ${undoable.map((x) => `<div class="dq-row">🕐 ${esc(x.title)} <button class="btn sm" data-dq-undo="${esc(x.id)}">Undo</button></div>`).join("")}
    ${q.failed.map((x) => `<div class="dq-row bad">⚠ ${esc(x.title)} — ${esc(x.error || "failed")}
      <button class="btn sm" data-dq-retry="${esc(x.id)}">Retry</button><button class="btn sm ghost" data-dq-dismiss="${esc(x.id)}">Dismiss</button></div>`).join("")}`;
  if ((busy || undoable.length) && !dqTimer) dqTimer = setInterval(pollDupeQueue, 2000);
}
async function pollDupeQueue() {
  if (document.hidden) return;                 // a background tab: the queue waits for you
  try {
    const q = await api("/api/duplicates/queue");
    renderDupeQueue(q);
    if (!q.queued.length && !q.running.length) { clearInterval(dqTimer); dqTimer = null; loadHistory(); }
  } catch {}
}
$("#dupe-queue")?.addEventListener("click", async (e) => {
  const b = e.target.closest("button"); if (!b) return;
  try {
    let q;
    if (b.dataset.dq === "hide") { dqSeen = Date.now() / 1000; $("#dupe-queue").hidden = true; return; }
    if (b.dataset.dq) q = await api("/api/duplicates/queue/" + b.dataset.dq, { method: "POST" });
    for (const k of ["undo", "retry", "dismiss"]) {
      const id = b.dataset["dq" + k[0].toUpperCase() + k.slice(1)];
      if (id) q = await api(`/api/duplicates/queue/${encodeURIComponent(id)}/${k}`, { method: "POST" });
    }
    if (b.dataset.dqUndo || b.dataset.dq === "clear") {      // those groups come back
      const d = await api("/api/duplicates"); if (d.groups) { dupe.data = d; renderDupes(); }
    }
    renderDupeQueue(q || await api("/api/duplicates/queue"));
  } catch (err) { toast(err.message, true); }
});
$("#btn-dupe-all")?.addEventListener("click", async () => {
  const gs = (dupe.data?.groups || []).filter((g) => g.kind === "same");      // never a cut, a clip or an unchecked one
  if (!gs.length) return;
  const df = dupeDeleteFiles();
  const bytes = gs.reduce((a, g) => a + g.reclaim, 0);
  const allGo = gs.filter((g) => !g.keep);              // a copy you rejected: every copy in it goes
  const n = gs.reduce((a, g) => a + g.scenes.length - (g.keep ? 1 : 0), 0);
  if (!confirm(`Keep the recommended copy in ${gs.length - allGo.length} group${gs.length - allGo.length === 1 ? "" : "s"} and ${df
    ? `delete ${plural(n, "other copy", "other copies")} with their files (${fmtBytes(bytes)})`
    : `remove ${plural(n, "other copy", "other copies")} from Stash (files stay on disk)`}?`
    + (allGo.length ? `\n\n${plural(allGo.length, "group")} keep NOTHING — you rejected them, so every copy goes:\n` + allGo.slice(0, 8).map((g) => "  · " + (g.scenes[0]?.title || g.scenes[0]?.scene_id)).join("\n") + (allGo.length > 8 ? "\n  …" : "") : "")
    + `\n\nEach kept copy takes its group's highest tier first. Deletions run in the background — you can Stop or Clear the queue any time.`)) return;
  try {
    const r = await api("/api/duplicates/queue/recommended?delete_file=" + df, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirm: true, keys: gs.map((g) => g.scenes.map((s) => s.scene_id).sort().join(",")) }),
    });
    const d = await api("/api/duplicates"); if (d.groups) { dupe.data = d; renderDupes(); }
    renderDupeQueue(r);
    toast(`Queued ${plural(r.added, "group")}${r.skipped ? ` · ${r.skipped} skipped (already queued)` : ""}${r.several_files ? ` · ${r.several_files} left for you: a copy there has more than one file` : ""}${r.vault ? ` · ${r.vault} left for you: a copy to delete is in the vault` : ""}`);
  } catch (err) { toast(err.message, true); }
});
$("#btn-cat-delete")?.addEventListener("click", () => openDeleteDialog(null));
$("#btn-cat-delsel")?.addEventListener("click", () =>
  openDeleteDialog(cat.items.filter((r) => cat.sel.has(r.scene_id)).map((r) => r.scene_id)));
$("#btn-cat-more-menu")?.addEventListener("click", (e) => { e.stopPropagation(); $("#cat-menu").hidden = !$("#cat-menu").hidden; });
document.addEventListener("click", (e) => { if (!e.target.closest(".menu-wrap")) { const m = $("#cat-menu"); if (m) m.hidden = true; } });
$("#btn-cat-review")?.addEventListener("click", () => { rv.fromCatalogue = true; go("review"); });
$("#btn-cat-select")?.addEventListener("click", () => {
  cat.items.forEach((r) => cat.sel.add(r.scene_id));
  renderCatList(); renderCatBulk();
});
// Z also undoes a grade made from the viewer's grade menu
document.addEventListener("keydown", (e) => {
  if ($("#viewer").hidden || e.key.toLowerCase() !== "z" || e.target.closest("input, select, textarea")) return;
  e.preventDefault();
  undoGrade().then((s) => { if (s && currentHit) loadViewerMeta(currentHit.scene_id); });
});

function setActiveView(name) {
  showView(name);
}
const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// hint about CLIP availability for text search + reveal the lock button
(async () => {
  try {
    const caps = await api("/api/capabilities");
    if (!caps.has_clip)
      $("#explore-hint").textContent = "text search needs a CLIP embed pass";
    if (caps.auth) $("#btn-logout").hidden = false;
  } catch {}
})();
$("#btn-logout").addEventListener("click", async () => {
  try { await api("/api/logout", { method: "POST" }); } catch {}
  location.reload();
});

// the connection dot, from one light call — Activity's own data loads when you open it
swr("/api/capabilities", (c, cached) => {
  if (c && c.stash_migration) {               // Stash updated but its database wasn't: say what to do
    $("#conn").textContent = "Stash needs Migrate"; $("#conn-dot")?.classList.add("off");
    $("#conn").title = c.stash_migration; if (!cached) toast(c.stash_migration, true);
    return;
  }
  $("#conn").textContent = "Stash connected"; $("#conn-dot")?.classList.remove("off");
})
  .catch((e) => { $("#conn").textContent = "disconnected"; $("#conn-dot")?.classList.add("off"); toast("Cannot reach backend: " + e.message, true); });


// --- live job tray (sidebar): whatever is running, from any page -------------------
const JOB_LABEL = { embed: "Embedding", ingest: "Ingest", score: "Writing markers", sync: "Syncing",
  fix: "Retrying failed", reel: "Exporting video", playlist: "Building board", library: "Updating Stash",
  dupes: "Finding duplicates", train: "Training taste", "taste-measure": "Measuring taste",
  warmup: "Starting up", backup: "Backing up", restore: "Restoring", "perf-photos": "Performer photos",
  hear: "Hearing", motion: "Motion", zoom: "Moment zoom", lab: "Model trial", picture: "Picture quality",
  "picture-dupes": "Picture: duplicates", upgrades: "Upgrades search", seedbox: "Seedbox",
  discover: "Discover", cxgroups: "Finding patterns", posetest: "Pose test", eyetest: "Eye test", secondlook: "Second look test", closer: "Second look", posecheck: "Sorting positions", "perf-grab": "Her 4K scenes", pickmarkers: "Pick markers", faces: "Faces" };
// one colour per task family — the tray and the Activity log share it
const JOB_FAMILY = { ingest: "ingest", embed: "embed", fix: "embed", warmup: "embed", hear: "hear", motion: "motion",
  zoom: "zoom", lab: "zoom", library: "stash", dupes: "stash", score: "stash", sync: "sync", backup: "sync",
  restore: "sync", train: "taste", "taste-measure": "taste", playlist: "taste", reel: "taste", picture: "picture",
  "picture-dupes": "picture", "perf-photos": "picture", upgrades: "upgrades", seedbox: "upgrades" };
const jobFam = (k) => JOB_FAMILY[k] || "other";
// "1 h 12 m", "4 m 05 s", "38 s"
function dur(s) {
  if (s == null || !isFinite(s)) return "";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
  return h ? `${h} h ${String(m).padStart(2, "0")} m` : m ? `${m} m ${String(x).padStart(2, "0")} s` : `${x} s`;
}
async function pollJobTray() {
  if (!$("#job-tray") || document.hidden) return;
  let running;
  try { running = await api("/api/jobs/running"); } catch { return; }
  drawJobTray(running);
}
function drawJobTray(running) {
  const tray = $("#job-tray"); if (!tray) return;
  const kinds = new Set(running.map((j) => j.kind));
  const LIB = ["library", "ingest", "dupes", "train", "taste-measure", "embed", "fix", "sync", "warmup"];
  const ingestTick = kinds.has("ingest") && Date.now() - (pollJobTray.sideAt || 0) > 30000;
  if ((pollJobTray.prev || []).some((k) => LIB.includes(k) && !kinds.has(k)) || ingestTick) { pollJobTray.sideAt = Date.now(); refreshSidebar(); }
  if ((pollJobTray.prev || []).includes("sync") && !kinds.has("sync") && $("#activity")?.classList.contains("active")) {
    loadCleanup(); loadCopies(); loadRenamerMoves();     // a Sync just finished: show what it tidied
  }
  const pgWho = (running.find((j) => j.kind === "perf-grab") || {}).progress?.who || null;
  if (pollJobTray.pgWho !== undefined && pollJobTray.pgWho !== pgWho && pollJobTray.pgWho) loadNotes();   // one finished
  pollJobTray.pgWho = pgWho;
  pollJobTray.prev = [...kinds]; pollJobTray.names = running.map((j) => JOB_LABEL[j.kind] || j.kind);
  const badge = $("#nav-ct-jobs");
  if (badge) { badge.hidden = !running.length; badge.textContent = running.length || ""; }
  tray.hidden = !running.length;
  tray.innerHTML = running.slice(0, 3).map((j) => {
    const p = j.progress || {}, tm = j.timing || {};
    const pct = tm.pct != null ? Math.round(100 * tm.pct)
      : p.total ? Math.round(100 * (p.done || 0) / p.total) : (typeof p.pct === "number" ? Math.round(100 * p.pct) : null);
    const dec = Object.values(p.decoding || {});
    const decoding = dec.length ? ` · decoding ${dec.length} scene${dec.length > 1 ? "s" : ""}, ${dur(Math.max(0, Date.now() / 1000 - Math.min(...dec)))} in` : "";
    const detail = (p.total ? `${(p.done || 0).toLocaleString()} / ${p.total.toLocaleString()}` : (p.stage || dur(j.elapsed))) + decoding;
    return `<div class="tray-job fam-${jobFam(j.kind)}"><div class="row between"><b>${esc(JOB_LABEL[j.kind] || j.kind)}${p.who ? ` · ${esc(p.who)}` : ""}</b><span class="muted">${pct != null ? pct + "%" : ""}</span></div>
      <div class="muted small">${tm.stopping ? `⏸ ${esc(tm.stage)}…` : esc(detail) + (tm.eta_s != null ? ` · ~${dur(tm.eta_s)} left` : "")}</div><div class="bar"><i style="width:${pct ?? 100}%" class="${pct == null ? "indet" : ""}"></i></div></div>`;
  }).join("");
}
// --- any player: right-click (or long-press) the video → 👍 more like this / 👎 less / ★ save ---
// The moment is read on the SCENE's timeline: the server knows whether Stash played
// the file directly (its clock is the scene's) or transcoded it from start= (its
// clock reads 0 there). Scenes Peaks hasn't processed yet keep the 👍/👎 until they are.
const VMENU_SRC = /\/scene\/(\d+)\/stream(?:\?([^#]*))?/;
function vmenuTarget(e) {
  const v = e.target.closest?.("video") || document.elementsFromPoint(e.clientX, e.clientY).find((el) => el.tagName === "VIDEO");
  if (!v) return null;
  const m = VMENU_SRC.exec(v.currentSrc || v.src || "");
  if (!m) return null;
  const start = +(new URLSearchParams(m[2] || "").get("start") || 0);
  return { v, sid: m[1], start };
}
function vmenuClose() { $("#vmenu")?.remove(); }
async function vmenuOpen(tg, x, y) {
  vmenuClose();
  const { v, sid, start } = tg;
  const clock = v.currentTime || 0;
  const menu = document.createElement("div");
  menu.id = "vmenu"; menu.className = "vmenu";
  menu.innerHTML = `<div class="vm-h faint small">this moment…</div>
    <button data-a="up">👍 More like this</button><button data-a="down">👎 Less like this</button>
    <button data-a="save">★ Save this moment</button><div class="vm-note faint small"></div>`;
  document.body.append(menu);
  const r = menu.getBoundingClientRect();
  menu.style.left = Math.min(x, innerWidth - r.width - 8) + "px";
  menu.style.top = Math.min(y, innerHeight - r.height - 8) + "px";
  let at = null;
  try {
    at = await api(`/api/scene/${encodeURIComponent(sid)}/clock?` + new URLSearchParams({ clock: clock.toFixed(2), start: String(start),
      ...(isFinite(v.duration) ? { vdur: v.duration.toFixed(1) } : {}) }));
  } catch { at = { t: start > 1 && clock < start - 1 ? start + clock : clock, embedded: true }; }
  if (!menu.isConnected) return;
  menu.querySelector(".vm-h").textContent = `this moment · ${fmt(at.t)}`;
  if (!at.embedded) menu.querySelector(".vm-note").textContent = "Peaks hasn't processed this scene yet — a 👍/👎 counts once it has.";
  menu.onclick = async (ev) => {
    const b = ev.target.closest("[data-a]"); if (!b) return;
    vmenuClose();
    if (b.dataset.a === "save") return saveMoment(sid, at.t);
    const label = b.dataset.a === "up" ? 1 : 0;
    const q = pparam({ scene_id: sid, t: at.t.toFixed(2), label });
    try {
      await api((at.embedded ? "/api/label?" : "/api/label/pending?") + new URLSearchParams(q), { method: "POST" });
      vmenuUndo(`${label ? "👍 More like this" : "👎 Less like this"} @ ${fmt(at.t)}${at.embedded ? "" : " — counts once Peaks processes the scene"}`,
        () => api((at.embedded ? "/api/label?" : "/api/label/pending?") + new URLSearchParams(pparam({ scene_id: sid, t: at.t.toFixed(2) })), { method: "DELETE" }));
    } catch (err) { toast(err.message, true); }
  };
}
function vmenuUndo(msg, undo) {
  const t = $("#toast");
  t.className = ""; t.hidden = false; t.textContent = msg + " ";
  const b = document.createElement("button");
  b.className = "btn sm ghost"; b.textContent = "Undo";
  b.onclick = async () => { try { await undo(); toast("Undone"); } catch (err) { toast(err.message, true); } };
  t.append(b);
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), 6000);
}
document.addEventListener("contextmenu", (e) => {
  if (e.shiftKey) return;                              // Shift+right-click: the browser's own menu
  const tg = vmenuTarget(e); if (!tg) return;
  e.preventDefault(); vmenuOpen(tg, e.clientX, e.clientY);
});
let vmenuPress = 0;                                    // touch: a long-press (iOS sends no contextmenu)
document.addEventListener("touchstart", (e) => {
  const p = e.touches[0]; if (!p || e.touches.length > 1) return;
  const tg = vmenuTarget({ target: e.target, clientX: p.clientX, clientY: p.clientY }); if (!tg) return;
  clearTimeout(vmenuPress);
  vmenuPress = setTimeout(() => vmenuOpen(tg, p.clientX, p.clientY), 600);
}, { passive: true });
["touchend", "touchmove", "touchcancel"].forEach((k) => document.addEventListener(k, () => clearTimeout(vmenuPress), { passive: true }));
document.addEventListener("pointerdown", (e) => { if (!e.target.closest("#vmenu")) vmenuClose(); }, true);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") vmenuClose(); });
window.addEventListener("scroll", () => {                // (a scroll that ends just as you tap ⋯ isn't one away from it)
  const m = $("#vmenu"); if (!m || m.likeFrom && Math.abs(m.likeFrom.getBoundingClientRect().top - m.likeTop) < 4) return;
  vmenuClose();
}, true);

// while you're watching (a video playing on a page you can see), say so every 30 s:
// the seedbox pull then eases off the disks the player reads from
setInterval(() => {
  if (document.hidden) return;
  const on = [...document.querySelectorAll("video")].some((v) => !v.paused && !v.ended && v.readyState > 1 && mediaVisible(v));
  if (on) fetch("/api/watching", { method: "POST", keepalive: true }).catch(() => {});
}, 30000);
document.addEventListener("play", (e) => {          // the first play right away, not up to 30 s later
  const v = e.target;
  if (!(v instanceof HTMLVideoElement) || document.hidden || !mediaVisible(v)) return;
  if (Date.now() - (window.__watchSent || 0) > 25000) {
    window.__watchSent = Date.now();
    fetch("/api/watching", { method: "POST", keepalive: true }).catch(() => {});
  }
}, true);

// --- Activity → finished searches: a note per performer search, stacked, with a link to her page ---
async function loadNotes() {
  let d;
  try { d = await api("/api/notes"); } catch { return; }
  const badge = $("#nav-ct-notes");
  if (badge) { badge.hidden = !d.unseen; badge.textContent = d.unseen ? `✓${d.unseen}` : ""; }
  const panel = $("#notes-panel"); if (!panel) return;
  panel.hidden = !d.notes.length;
  const ago = (t) => { const m = Math.round((Date.now() / 1000 - t) / 60); return m < 60 ? `${Math.max(1, m)} min ago` : m < 1440 ? `${Math.round(m / 60)} h ago` : new Date(t * 1000).toLocaleDateString(); };
  const what = (n) => n.error ? `the search failed — ${esc(n.error)}`
    : n.unlinked ? "she isn't linked to StashDB in your Stash, so there was nothing to search"
    : !n.missing ? "you already have every scene of hers StashDB knows 🎉"
    : (n.ready ? `<b>${n.ready}</b> ready to grab in 4K (${pgBytes(n.ready_bytes)})` : "no live 4K copies yet")
      + ` · ${n.missing} scene${n.missing > 1 ? "s" : ""} you don't have`;
  $("#notes-list").innerHTML = d.notes.map((n) => `<div class="note-row${n.seen ? " seen" : ""}" data-note="${esc(n.id)}" data-pid="${esc(n.pid)}">
      <span class="note-ic">${n.error ? "⚠" : "✓"}</span>
      <span class="grow"><b>Her 4K scenes · ${esc(n.name)}</b> <span class="faint small">${ago(n.at)}</span><br><span class="small">${what(n)}</span></span>
      <button class="btn sm${n.seen ? "" : " pri"} note-open">Open her page</button>
      <button class="btn sm ghost note-x" title="Dismiss">✕</button></div>`).join("");
}
$("#notes-list")?.addEventListener("click", async (e) => {
  const row = e.target.closest("[data-note]"); if (!row) return;
  if (e.target.closest(".note-x")) {
    try { await api(`/api/notes/${encodeURIComponent(row.dataset.note)}`, { method: "DELETE" }); } catch (err) { toast(err.message, true); }
    return loadNotes();
  }
  if (e.target.closest(".note-open")) {
    api(`/api/notes/${encodeURIComponent(row.dataset.note)}/seen`, { method: "POST" }).then(loadNotes).catch(() => {});
    await openPerformerDetail(row.dataset.pid);
    for (let i = 0; i < 20 && !$("#pd-grab"); i++) await new Promise((r) => setTimeout(r, 150));
    $("#pd-grab")?.scrollIntoView({ block: "start", behavior: "smooth" });
  }
});
$("#notes-clear")?.addEventListener("click", async () => {
  try { await api("/api/notes", { method: "DELETE" }); } catch (err) { toast(err.message, true); }
  loadNotes();
});
$("#job-tray")?.addEventListener("click", () => { go("activity"); setTimeout(() => $("#actlog")?.scrollIntoView({ block: "start", behavior: "smooth" }), 50); });

// --- Activity → the central log: everything running, how far, how fast, how long left ---
const actlog = { since: 0, lines: [], fin: new Set(), off: new Set(), timer: 0, busy: false };
try { (JSON.parse(localStorage.getItem("peaks.actlog.off") || "[]")).forEach((f) => actlog.off.add(f)); } catch {}
const ACT_FAMS = [["ingest", "Ingest"], ["embed", "Embedding"], ["hear", "Hearing"], ["motion", "Motion"], ["zoom", "Zoom & Lab"],
  ["stash", "Stash & duplicates"], ["sync", "Sync & backup"], ["taste", "Taste"], ["picture", "Picture"],
  ["upgrades", "Upgrades & seedbox"], ["other", "Other"]];
const hhmmss = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
async function pollActlog() {
  clearTimeout(actlog.timer);
  const open = $("#activity")?.classList.contains("active");
  if (!live.ok) actlog.timer = setTimeout(pollActlog, open && !document.hidden ? 2000 : 10000);   // else: the stream says when
  actlog.at = Date.now();
  if (!open || actlog.busy || !$("#actlog")) return;
  actlog.busy = true;
  let d;
  try { d = await api("/api/activity/feed?" + new URLSearchParams({ since: actlog.since })); }
  catch { actlog.busy = false; return; }
  actlog.busy = false;
  for (const x of d.lines) actlog.lines.push({ t: x.t, fam: jobFam(x.kind), kind: x.kind, msg: x.msg });
  if (d.lines.length) actlog.since = d.lines[d.lines.length - 1].t;
  for (const f of d.finished) {                         // a finished job: one summary line, once
    const key = f.id + ":" + f.started; if (actlog.fin.has(key)) continue;
    actlog.fin.add(key);
    const ok = f.status === "done", stop = f.status === "cancelled", pause = f.status === "paused";
    const n = f.total ? ` · ${(f.done ?? 0).toLocaleString()} / ${f.total.toLocaleString()}` : "";
    actlog.lines.push({ t: f.finished || f.started, fam: f.family, kind: f.kind, sum: ok ? "ok" : stop || pause ? "stop" : "bad",
      msg: `${ok ? "✓" : pause ? "⏸" : stop ? "■" : "✗"} ${f.label} ${ok ? "finished" : pause ? `paused for ${f.paused_for}` : stop ? "stopped" : "failed"} after ${dur(f.elapsed_s)}${n}`
        + (pause ? " — picks up again when it's done" : "")
        + (f.result ? ` · ${f.result}` : "") + (f.error ? ` — ${f.error}` : "") });
  }
  actlog.lines.sort((a, b) => a.t - b.t);
  if (actlog.lines.length > 1500) actlog.lines.splice(0, actlog.lines.length - 1500);
  drawActlog(d);
}
function drawActlog(d) {
  const run = $("#actlog-run"); if (!run) return;
  const nw = (d.waiting || []).length;
  $("#actlog-sum").textContent = (d.running.length ? `${plural(d.running.length, "job")} running` : "nothing running right now")
    + (nw ? ` · ${nw} waiting` : "");
  run.innerHTML = d.running.map((j) => {
    const pct = j.pct != null ? Math.round(1000 * j.pct) / 10 : null;
    const items = j.total != null ? `${(j.done ?? 0).toLocaleString()} / ${j.total.toLocaleString()}` : "";
    const speed = j.per_item_s != null ? `${j.per_item_s < 10 ? j.per_item_s.toFixed(1) : Math.round(j.per_item_s)} s each · ${j.rate_per_min}/min` : "";
    if (j.stopping) return `<div class="actlog-job waiting fam-${j.family}">
      <div class="row between"><span><span class="actlog-tag">${esc(j.label)}</span></span>
        <span class="small muted">⏸ ${esc(j.stage)} — stopping now${items ? ` · ${items}` : ""}
          <button class="btn sm ghost" data-actlog-stop="${esc(j.id)}" title="Stop it for good — it won't resume on its own">Stop</button></span></div></div>`;
    return `<div class="actlog-job fam-${j.family}">
      <div class="row between"><span><span class="actlog-tag">${esc(j.label)}</span>${j.stage ? ` <span class="muted small">${esc(j.stage)}</span>` : ""}</span>
        <span class="small">${pct != null ? `<b>${pct}%</b>` : ""}${j.eta_s != null ? ` · <b>~${dur(j.eta_s)} left</b>` : ""}</span></div>
      <div class="bar"><i style="width:${pct ?? 100}%" class="${pct == null ? "indet" : ""}"></i></div>
      <div class="row between small muted"><span>${[items, speed].filter(Boolean).join(" · ")}</span>
        <span>running ${dur(j.elapsed_s)} <button class="btn sm ghost" data-actlog-stop="${esc(j.id)}">Stop</button></span></div></div>`;
  }).join("") + (d.waiting || []).map((w) => `<div class="actlog-job waiting fam-${w.family}">
      <div class="row between"><span><span class="actlog-tag">${esc(w.label)}</span>${w.detail ? ` <span class="muted small">${esc(w.detail)}</span>` : ""}</span>
        <span class="small muted">⏸ waiting — ${w.queued ? "starts" : "resumes"} after ${esc(w.after || "the running job")}
          <button class="btn sm ghost" data-actlog-unwait="${esc(w.kind)}" title="Take it off the list — it won't start on its own">Cancel</button></span></div></div>`).join("")
    || '<p class="faint small">Nothing is running. Scheduled work (embeds, ingest, Hearing, Motion…) shows up here the moment it starts.</p>';
  const chips = $("#actlog-chips");
  const present = new Set([...actlog.lines.map((l) => l.fam), ...d.running.map((j) => j.family)]);
  chips.innerHTML = ACT_FAMS.filter(([f]) => present.has(f)).map(([f, label]) =>
    `<button class="actlog-chip fam-${f} ${actlog.off.has(f) ? "off" : ""}" data-actlog-fam="${f}">${esc(label)}</button>`).join("");
  const box = $("#actlog-stream");
  const atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  box.innerHTML = actlog.lines.filter((l) => !actlog.off.has(l.fam)).slice(-600).map((l) =>
    `<div class="actlog-ln fam-${l.fam}${l.sum ? " sum " + l.sum : ""}"><span class="ts">${hhmmss(l.t)}</span><span class="actlog-tag">${esc(JOB_LABEL[l.kind] || l.kind)}</span><span class="msg">${esc(l.msg)}</span></div>`).join("")
    || '<p class="faint small">No activity in the last 24 hours.</p>';
  if (atEnd) box.scrollTop = box.scrollHeight;          // follow along, unless you've scrolled up to read
}
document.addEventListener("click", async (e) => {
  const c = e.target.closest("[data-actlog-fam]");
  if (c) {
    const f = c.dataset.actlogFam;
    actlog.off.has(f) ? actlog.off.delete(f) : actlog.off.add(f);
    try { localStorage.setItem("peaks.actlog.off", JSON.stringify([...actlog.off])); } catch {}
    actlog.since = actlog.since;                         // no refetch needed: redraw from what we have
    pollActlog();
    return;
  }
  const u = e.target.closest("[data-actlog-unwait]");
  if (u) {
    u.disabled = true;
    try { await api(`/api/jobs/waiting/${encodeURIComponent(u.dataset.actlogUnwait)}`, { method: "DELETE" }); toast("Taken off the list"); pollActlog(); }
    catch (err) { u.disabled = false; toast(err.message, true); }
    return;
  }
  const s = e.target.closest("[data-actlog-stop]");
  if (s) {
    s.disabled = true;
    try { await api(`/api/jobs/${encodeURIComponent(s.dataset.actlogStop)}/cancel`, { method: "POST" }); toast("Stopping…"); }
    catch (err) { s.disabled = false; toast(err.message, true); }
  }
});
pollActlog();
pollJobTray();
loadNotes();
setInterval(() => { if (!live.ok) pollJobTray(); }, 4000);

// --- ⌘K command palette: jump anywhere, run anything, or search ---------------------
const CMDS = [
  ["For You", "page", () => go("foryou")], ["Megaboard", "page", () => go("board")],
  ["Find moments", "page", () => go("explore")], ["My concepts", "page", () => go("concepts")], ["Discover patterns", "page", () => go("discover")], ["Performers", "page", () => go("performers")],
  ["Catalogue", "page", () => go("catalogue")], ["Review queue", "page", () => { rv.fromNav = true; go("review"); }],
  ["Vault", "page", () => go("vault")], ["Performer review", "page", () => go("perfreview")], ["Upgrades", "page", () => go("upgrades")],
  ["Duplicates", "page", () => go("dupes")], ["Insights", "page", () => go("statistics")], ["Lab", "page", () => go("lab")],
  ["Taste — teach", "page", () => go("taste")], ["Activity", "page", () => go("activity")],
  ["Settings", "page", () => go("dashboard")],
  ["Ingest new files", "run", () => { go("activity"); startIngest(); }],
  ["Embed new scenes", "run", () => { go("activity"); $("#btn-embed").click(); }],
  ["Sync with Stash", "run", () => { go("activity"); $("#btn-sync").click(); }],
  ["Find duplicates", "run", () => { go("dupes"); $("#btn-dupe-scan").click(); }],
  ["Train tier model on my grades", "run", () => { go("catalogue"); $("#btn-cat-train").click(); }],
  ["Rebuild For You", "run", () => { go("foryou"); $("#btn-foryou-rebuild").click(); }],
  ["Radio — your taste, hands-free", "run", () => startRadio()],
  ["Highlights", "page", () => go("highlights")],
  ["Auto-play on / off", "run", () => { hlAutoSet(!hlAuto.on); if (!hlShowing()) go("highlights"); }],
  ["Check tier tags…", "run", () => { go("dashboard"); showSettingsSection("tiers"); $("#btn-tag-sync").click(); }],
  ["Back up grades now", "run", () => { go("activity"); $("#btn-backup-now").click(); }],
  ["Delete rejected scenes…", "run", () => openDeleteDialog(null)],
  ...["merveilleuse", "legendaire", "exceptionnelle", "unreviewed", "anomaly", "rejected"].filter(liveTier).map((t) =>
    [`Catalogue: ${t}`, "tier", () => { cat.tier = t; cat.view = ""; cat.isNew = false; go("catalogue"); openCatalogue(); }]),
];
const cmdk = { items: [], idx: 0 };
function openCmdk() {
  $("#cmdk").hidden = false;
  const inp = $("#cmdk-in"); inp.value = ""; renderCmdk(); inp.focus();
}
function closeCmdk() { $("#cmdk").hidden = true; }
const fold = (x) => x.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();   // é → e
function renderCmdk() {
  const q = $("#cmdk-in").value.trim(), ql = fold(q);
  const label = (c) => c[0].replace(/^Catalogue: (\w+)/, (_, t) => "Catalogue: " + (TIER_NAMES[t] || t));
  let items = CMDS.filter((c) => !ql || fold(label(c)).includes(ql))
    .map((c) => ({ text: label(c), kind: c[1], run: c[2] }));
  // the things themselves first: scenes, performers, studios matching what's typed
  const f = q && cmdk.found && cmdk.found.q === q ? cmdk.found.d : null;
  if (f) items = [
    ...f.scenes.map((x) => ({ text: x.title + (x.performers?.length ? ` — ${x.performers.join(", ")}` : ""), kind: "scene", run: () => { if (x.stream) openViewer(sceneHit(x)); } })),
    ...f.performers.map((x) => ({ text: x.name + (x.alias ? ` (aka ${x.alias})` : "") + ` · ${x.n} scenes`, kind: "perf", run: () => openPerformerDetail(x.id) })),
    ...f.studios.map((x) => ({ text: `${x.name} · ${x.n} scenes`, kind: "studio", run: () => openStudioDetail(x.name) })),
    ...items];
  if (q) {
    items.push({ text: `Search moments for “${q}”`, kind: "search", run: () => { go("explore"); $("#q").value = q; $("#btn-text").click(); } });
    items.push({ text: `Find performer “${q}”`, kind: "search", run: () => { go("performers"); $("#perf-search").value = q; $("#btn-perf-search").click(); } });
    items.push({ text: `Filter catalogue by “${q}”`, kind: "search", run: () => { go("catalogue"); $("#cat-q").value = q; openCatalogue(); } });
  }
  cmdk.items = items.slice(0, 16); cmdk.idx = 0;
  const icon = { page: "→", run: "▸", tier: "●", search: "⌕", scene: "▶", perf: "♀", studio: "🏢" };
  const verb = { page: "Go to", run: "Run", tier: "Filter", scene: "Play", perf: "Performer", studio: "Studio" };
  $("#cmdk-list").innerHTML = cmdk.items.map((it, i) =>
    `<div class="cmdk-it ${i === cmdk.idx ? "on" : ""}" data-i="${i}"><span class="ci">${icon[it.kind]}</span>${esc(it.text)}<span class="ck">${verb[it.kind] || "Search"}</span></div>`).join("")
    || '<div class="faint" style="padding:12px">No matches</div>';
}
function runCmdk(i) { const it = cmdk.items[i]; if (!it) return; closeCmdk(); it.run(); }
$("#cmd-open")?.addEventListener("click", openCmdk);
$("#cmdk")?.addEventListener("click", (e) => {
  const it = e.target.closest(".cmdk-it");
  if (it) runCmdk(+it.dataset.i); else if (e.target.id === "cmdk") closeCmdk();
});
$("#cmdk-in")?.addEventListener("input", () => {
  renderCmdk();
  clearTimeout(cmdk.t);
  const q = $("#cmdk-in").value.trim();
  if (q.length < 2) return;
  cmdk.t = setTimeout(async () => {
    try {
      const d = await api("/api/catalogue/suggest?limit=4&q=" + encodeURIComponent(q));
      if ($("#cmdk-in").value.trim() === q) { cmdk.found = { q, d }; renderCmdk(); }
    } catch { /* Stash down: the commands still work */ }
  }, 140);
});
$("#cmdk-in")?.addEventListener("keydown", (e) => {
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    cmdk.idx = (cmdk.idx + (e.key === "ArrowDown" ? 1 : -1) + cmdk.items.length) % Math.max(1, cmdk.items.length);
    document.querySelectorAll(".cmdk-it").forEach((el, i) => el.classList.toggle("on", i === cmdk.idx));
  } else if (e.key === "Enter") { e.preventDefault(); runCmdk(cmdk.idx); }
  else if (e.key === "Escape") closeCmdk();
});
document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); $("#cmdk").hidden ? openCmdk() : closeCmdk(); }
  else if (e.key === "/" && !e.target.closest("input, textarea, select") && $("#cmdk").hidden && $("#viewer").hidden) { e.preventDefault(); openCmdk(); }
});

// --- Review queue: one scene at a time, big player, 1–4 to grade -------------------
const rv = { items: [], i: 0, label: "", fromCatalogue: false, peaks: [], source: "",
  graded: new Set(), live: null, forceIngest: false };
// same order as GRADES: key 1 = Reject … key 4 = Merveilleuse
const RV_GRADES = [
  ["reject", "1★ · queued for deletion"],
  ["exceptionnelle", "5★ · O 17 · tag + organize"], ["legendaire", "5★ · O 18 · tag + organize"],
  ["merveilleuse", "5★ · O 19 · tag + organize"],
];
function catListLabel() {
  if (cat.isNew) return "New from ingest";
  if (cat.view === "arbiter") {
    const [g, v] = (cat.cell || ">").split(">");
    return `Arbiter · you ${className(g)}, Peaks ${className(v)}`;
  }
  if (cat.view === "topshelf") return "Worth another look";
  if (cat.view) return (CAT_VIEWS.find((v) => v[0] === cat.view) || [0, cat.view])[1];
  return cat.tier ? TIER_NAMES[cat.tier] : "All scenes";
}
// new scenes from the running (or last) ingest, in the order they're embedded
async function loadIngestQueue() {
  const d = await api("/api/catalogue?" + new URLSearchParams({ new: "true", tier: "unreviewed", sort: "added", limit: 500 }));
  if (!d.items.length) return false;
  const idn = (x) => +x.scene_id || 0;
  rv.items = d.items.sort((a, b) => idn(a) - idn(b)); rv.i = 0; rv.graded = new Set();   // = embed order
  rv.label = "New from ingest"; rv.source = "ingest";
  return true;
}
async function ingestInfo() {
  try { const d = await api("/api/ingest"); return { ...(d.last || {}), live: !!(d.running || (d.last || {}).running) }; }
  catch { return {}; }
}
// The default queue, best first: the last ingest's new scenes → Likely keepers →
// every unreviewed scene. `exclude` = scenes already handled this session, so a
// finished list never comes straight back. null = truly nothing to review.
async function loadDefaultQueue(exclude = new Set()) {
  const keep = (items) => items.filter((x) => !exclude.has(x.scene_id) && (!x.tier || x.tier === "unreviewed"));
  const sources = [
    [{ new: "true", tier: "unreviewed", sort: "added", limit: 500 }, "New from ingest", "ingest"],
    [{ view: "likely", limit: 200 }, "Likely keepers", "default"],
    [{ tier: "unreviewed", limit: 500, sort: "date" }, TIER_NAMES.unreviewed, "default"],
  ];
  for (const [q, label, source] of sources) {
    let d;
    try { d = await api("/api/catalogue?" + new URLSearchParams(q)); } catch (e) { toast(e.message, true); continue; }
    let items = keep(d.items || []);
    if (!items.length) continue;
    if (source === "ingest") { const idn = (x) => +x.scene_id || 0; items = items.sort((a, b) => idn(a) - idn(b)); }
    return { items, label, source };
  }
  return null;
}
function rvApplyQueue(q) {
  rv.note = "";
  rv.items = q ? q.items : []; rv.i = 0;
  rv.label = q ? q.label : rv.label; rv.source = q ? q.source : rv.source;
  rv.loadedAt = Date.now();
}
// a list you've finished (or that's gone stale) isn't "your queue" any more
function rvNeedsReload() {
  if (rv.source === "highlights") return true;                       // back in Review: your queue, not Highlights
  if (rv.source === "catalogue" && rv.items.length) return false;   // your chosen list: never swapped
  if (!rv.items.length || rv.i >= rv.items.length) return true;
  if (rv.items.every((x) => rv.graded.has(x.scene_id))) return true;
  return rv.source !== "catalogue" && rv.loadedAt && Date.now() - rv.loadedAt > 15 * 60 * 1000;
}
// switch Review to another Catalogue list — only ever because you asked
async function rvOpenCatList(p) {
  cat.view = p.view || ""; cat.tier = p.view ? "" : (p.tier || ""); cat.isNew = false;
  cat.performerId = ""; cat.sortTouched = false; cat.sortDir = "";
  await openCatalogue();
  cat.focus = 0; rv.fromCatalogue = true; rv.graded = new Set();
  go("review");
}
// ran off the end of a list: carry straight on with the next one
async function rvNextQueue() {
  if (rv.rolling) return;
  rv.rolling = true;
  try {
    const done = new Set([...rv.graded, ...rv.items.map((x) => x.scene_id)]);
    const was = rv.label;
    const q = await loadDefaultQueue(done);
    if (q) {
      rvApplyQueue(q);
      rv.note = `moved on — ${was} is done`;             // said in the header, not just a toast
      toast(`${was} is done · now: ${q.label} · ${plural(q.items.length, "scene")}`);
    }
    renderReview();
  } finally { rv.rolling = false; }
}
async function openReview() {
  await tierReady;
  hlLeave();
  const ing = await ingestInfo();
  const force = rv.forceIngest; rv.forceIngest = false;
  const fromNav = rv.fromNav; rv.fromNav = false;
  if (fromNav && !rv.fromCatalogue && rv.source === "catalogue") {
    rv.items = []; rv.prList = null;                // the menu's Review queue: your queue (the Catalogue keeps its list)
  }
  if (rv.fromCatalogue && cat.items.length) {
    rv.items = cat.items.slice(); rv.i = Math.max(0, Math.min(cat.focus, rv.items.length - 1));
    rv.note = "";
    rv.prList = rv.fromPerf || null; rv.fromPerf = null;     // a performer review only when it's her list
    rv.source = "catalogue"; rv.loadedAt = Date.now();
    rv.label = prInPlay() ? `Performer review · ${pr.active.name || "her scenes"}` : catListLabel();
  } else if ((force || (ing.live && rv.source !== "ingest")) && await loadIngestQueue().catch(() => false)) {
    rv.loadedAt = Date.now();                       /* reviewing the ingest's new scenes */
  } else if (rvNeedsReload()) {
    $("#rv-title").textContent = "Loading your queue…";
    rvApplyQueue(await loadDefaultQueue(rv.graded));
  }
  rv.fromCatalogue = false;
  renderReview();
  rvLiveTick(ing);
}
// while an ingest runs, keep the queue's scenes fresh: titles/performers after
// identify + auto tag, moments + the model's opinion once each is embedded
async function rvLiveTick(known) {
  clearTimeout(rv.live);
  const ing = known || await ingestInfo();
  const chip = $("#rv-ingest");
  if (chip) {
    chip.hidden = !ing.live;
    if (ing.live) {
      chip.textContent = `⤓ Ingesting · ${ing.stage || "…"}`;
      chip.title = "New scenes are reviewable now. Titles and performers fill in after identify / auto tag, peaks once each scene is embedded. Click for Activity.";
    }
  }
  if (rv.source === "ingest" && !known) await rvMergeFresh();
  if (ing.live && $("#review")?.classList.contains("active")) rv.live = setTimeout(() => rvLiveTick(), document.hidden ? 30000 : 8000);
  else if (!known && rv.source === "ingest") await rvMergeFresh();     // one last refresh at the end
}
async function rvMergeFresh() {
  let d;
  try { d = await api("/api/catalogue?" + new URLSearchParams({ new: "true", sort: "added", limit: 500 })); } catch { return; }
  const fresh = new Map(d.items.map((x) => [x.scene_id, x]));
  const have = new Set(rv.items.map((x) => x.scene_id));
  rv.items = rv.items.map((x) => {
    const f = fresh.get(x.scene_id);
    if (!f || rv.graded.has(x.scene_id)) return x;
    return { ...x, title: f.title, performers: f.performers, studio: f.studio, tags: f.tags, date: f.date,
      moments: f.moments, pred: f.pred, flag: f.flag, dupe: f.dupe, suggest: f.suggest, path: f.path, quality: f.quality,
      who: f.who, performer_ids: f.performer_ids, signals: f.signals };
  });
  d.items.filter((f) => !have.has(f.scene_id) && f.tier === "unreviewed")
    .sort((a, b) => (+a.scene_id || 0) - (+b.scene_id || 0)).forEach((f) => rv.items.push(f));
  if ($("#review")?.classList.contains("active")) renderReview();
}
function renderReview() {
  if (rv.source === "highlights" && !hlShowing()) hlLeave();      // Review on screen: its own queue, never Highlights'
  const r = rv.items[rv.i];
  if (rv.source === "highlights") { const b = $("#hl-bar"), el = r ? $("#review .hl-stage") : $("#rv-empty"); if (b.nextElementSibling !== el) el.before(b); }      // nothing to play: you can still pick something else
  if (r && r.stub && rv.source === "highlights") {          // its details are still on the way
    $("#rv-title").textContent = "Loading…";
    hlEnsure(rv.i).then(() => { if (rv.items[rv.i] && !rv.items[rv.i].stub) renderReview(); });
    return;
  }
  $("#rv").hidden = !r; $("#rv-empty").hidden = !!r;
  rvPlace();
  const v = $("#rv-v");
  if (!r && rv.source === "catalogue" && rv.items.length && !prInPlay()) {
    v.removeAttribute("src"); v.load();
    const views = cat.views || {}, here = cat.view;
    const next = CAT_VIEWS.filter(([k]) => k !== here && views[k] > 0).slice(0, 3)
      .map(([k, label]) => `<button class="btn" data-rv-list="view:${k}">${esc(label)} (${views[k].toLocaleString()})</button>`);
    const unrev = (cat.counts || {}).unreviewed || 0;
    if (unrev && !(here === "" && cat.tier === "unreviewed")) next.push(`<button class="btn" data-rv-list="tier:unreviewed">${esc(TIER_NAMES.unreviewed)} (${unrev.toLocaleString()})</button>`);
    $("#rv-empty").innerHTML = `<h2>${esc(rv.label)} — done</h2>
      <p class="muted">${plural(rv.items.length, "scene")} in this list · ${rv.graded.size.toLocaleString()} graded here. Nothing switches on its own — pick what's next:</p>
      <div class="pr-actions">${next.join("")}<button class="btn ghost" data-go="catalogue">Back to Catalogue</button></div>`;
    $("#rv-empty").querySelectorAll("[data-rv-list]").forEach((b) => b.onclick = () => {
      const [kind, val] = b.dataset.rvList.split(":");
      rvOpenCatList(kind === "view" ? { view: val } : { tier: val });
    });
    return;
  }
  if (!r && rv.source === "highlights") { v.removeAttribute("src"); v.load(); hlRails(false); return; }
  if (!r) {
    v.removeAttribute("src"); v.load();
    const left = parseInt(($("#nav-ct-review")?.textContent || "0").replace(/\D/g, ""), 10) || 0;
    $("#rv-empty").innerHTML = left
      ? `<h2>That list is done</h2><p class="muted">${plural(left, "unreviewed scene")} still waiting.</p>
         <button class="btn pri" id="rv-reload">Review unreviewed (${left.toLocaleString()})</button>
         <button class="btn" data-go="catalogue">Back to Catalogue</button>`
      : `<h2>Queue done 🎉</h2><p class="muted">Nothing left to review.</p>
         <button class="btn pri" data-go="catalogue">Back to Catalogue</button>`;
    $("#rv-reload")?.addEventListener("click", () => { rv.items = []; openReview(); });
    return;
  }
  $("#rv-title").textContent = r.title;
  rvNavButtons();
  $("#rv-sub").textContent = [r.vr ? "VR · showing the left eye" : "", r.performers.slice(0, 3).join(", "), r.studio, r.date]
    .filter(Boolean).join(" · ");
  if (rvWide()) {                                        // who's in it: each opens their page
    $("#rv-sub").innerHTML = [...r.performers.slice(0, 6).map((n, i) => ((r.performer_ids || [])[i] ? `<button type="button" data-rv-p="${esc(r.performer_ids[i])}">${esc(n)}</button>` : esc(n))),
      r.studio ? `<button type="button" data-rv-st="${esc(r.studio)}">${esc(r.studio)}</button>` : "", esc(r.date || ""), r.vr ? "VR, left eye" : ""].filter(Boolean).join(" · ");
  }
  const fq = r.quality || {};
  $("#rv-title").title = r.title || "";
  $("#rv-file").textContent = [fq.w ? `${fq.w}×${fq.h}` : fq.res, fq.mbps ? `${fq.mbps} Mbps` : "", r.size ? fmtBytes(+r.size) : ""].filter(Boolean).join(" · ");
  const rvBox = $(".rv-player"); if (rvBox) rvBox.dataset.vr = r.vr ? "1" : "0";   // one eye (vreye.js), no re-encode
  // a list's scenes: the ones here plus the ones the server still has past them
  const total = rv.source === "catalogue" ? rv.items.length + Math.max(0, (cat.total || 0) - catNextOffset()) : rv.items.length;
  $("#rv-pos").innerHTML = `<b>${esc(rv.label)}</b> · ${rv.i + 1} of ${total.toLocaleString()}`
    + (rv.note ? ` <span class="rv-note">↪ ${esc(rv.note)}</span>` : "");
  // player: start at the best moment, Peaks' picks marked on the timeline
  // the start is Peaks' best pick from the same list the ticks are drawn from
  const known = rvPickCache.get(r.scene_id);
  let start = rvBestStart(known && known.list ? known.list : (r.moments || []));
  let pinned = false;                                   // a specific moment asked for: never moved
  if (r.hl_start != null && !(rv.startAt && rv.startAt.sid === r.scene_id)) {
    start = +r.hl_start; pinned = true;
    const pos = { items: rv.items, i: rv.i };              // a moment list can come back to the same scene
    if (v.dataset.sid === r.scene_id && !(hl.seen && hl.seen.items === pos.items && hl.seen.i === pos.i)) {
      try { v.currentTime = start; } catch { /* not seekable yet */ } v.play().catch(() => {});
    }
    hl.seen = pos;
  }
  if (rv.startAt && rv.startAt.sid === r.scene_id) {
    start = rv.startAt.t; rv.startAt = null; pinned = true;
    if (v.dataset.sid === r.scene_id) { v.currentTime = start; v.play().catch(() => {}); }
  }
  const fresh = v.dataset.sid !== r.scene_id;
  if (fresh) {
    v.dataset.sid = r.scene_id;
    rv.touched = false;
    rv.start = start;
    v.src = r.stream;
    v.onloadedmetadata = () => { v.currentTime = rv.start; v.play().catch(() => {}); };
  }
  cxlSetup(v, String(r.scene_id));
  // one list drives the ticks, ←/→, the spans and the "your kind of moment?" chip: the
  // scene's picks from the server (spans for a zoomed scene, with what you've answered);
  // the catalogue's frame moments only stand in until they arrive
  const tok = rv.pickTok = (rv.pickTok || 0) + 1;
  rvPicksApply(v, r, known && known.list ? known.list : (r.moments || []));
  rvPicksGet(r.scene_id).then((ps) => {
    if (tok !== rv.pickTok || (rv.items[rv.i] || {}).scene_id !== r.scene_id) return;   // a reply for a scene you left
    if (!ps.length) return;
    rvPicksApply(v, r, ps);
    if (!fresh || pinned || rv.touched) return;          // you've moved the player: stay where you are
    const best = rvBestStart(ps);
    if (Math.abs(best - rv.start) < 0.5) return;
    rv.start = best; rv.m = (rv.best || []).indexOf(best); rvMomentLabel();       // not loaded yet: it simply starts there
    if (v.readyState >= 1 && Math.abs(v.currentTime - best) > 2) { v.currentTime = best; v.play().catch(() => {}); }
  }).catch(() => {});
  const nx = rv.items[rv.i + 1]; if (nx) { rvPicksGet(nx.scene_id).catch(() => {}); critPrefetch(nx.scene_id); }   // the next one, ready
  rvSettleBanner(r);
  rvCritRow(r);
  if (rv.source === "highlights") {
    hlScene(r);
    if (hl.source === "radio" && !hl.stack.length && rv.items.length - rv.i <= 4) hlRadioMore();   // more before it runs out
  }
  // grades: current one outlined, the model's pick highlighted
  const cur = r.tier === "rejected" ? "reject" : r.tier;
  const probs = (r.pred || {}).probs || {};
  const sug = r.suggest ? r.suggest.grade : (r.pred ? r.pred.tier : null);
  if (r.vr) $("#rv-grades").style.setProperty("--grades", 3); else $("#rv-grades").style.removeProperty("--grades");
  $("#rv-grades").innerHTML = RV_GRADES.map(([g, d], k) => r.vr && !VR_GRADE_OK.has(g) ? "" :
    `<button class="g g-${g} ${g === cur ? "cur" : ""} ${g === sug ? "sug" : ""}" data-g="${g}" title="${esc(GRADE_HELP[g] || "")}"><span class="k">${k + 1}</span>
      <span class="n"><span class="nl">${esc(gradeName(g))}</span><span class="ns">${esc(shortGrade(g))}</span></span><span class="d">${r.vr ? (VR_GRADE_DESC[g] || d) : d}</span></button>`).join("")
    + `<button class="g g-reject g-nl ${r.no_learn ? "cur" : ""}" data-g="${NO_LEARN}" title="${esc(NO_LEARN_TIP)}"><span class="k">N</span>
      <span class="n"><span class="nl">Reject, don't learn</span><span class="ns">Rej ⊘</span></span><span class="d">1★ · Peaks learns nothing from it</span></button>`;
  const order = ["legendaire", "exceptionnelle", "reject"];      // Merveilleuse is yours alone: Peaks never guesses it
  $("#rv-probs").innerHTML = r.pred ? order.map((c) => {
    const p = Math.round(100 * (probs[c] || 0)), t = c === "reject" ? "rejected" : c;
    return `<div class="pb" title="${esc(className(c))} ${p}%"><span>${esc(className(c))}</span><div class="b"><i class="tier-bg-${t}" style="width:${p}%"></i></div><span class="muted num">${p}%</span></div>`;
  }).join("") : (r.moments && r.moments.length
    ? '<span class="faint">The tier model isn\'t trained yet — Catalogue → ⋯ → Train.</span>'
    : '<span class="faint">Not embedded yet — the model\'s opinion appears once it is.</span>');
  $("#rv-why").innerHTML = [r.vr ? vrqHTML(r.vrq, true) : "", r.vr && !r.pred ? vrModelLine() : "", r.pred ? `<b class="rv-verdict">${predHTML(r.pred)}</b>` : "", keeperHTML(r.pred),
    r.pred && r.pred.from === "who" ? '<span class="faint">From performer/studio history — not seen yet</span>' : "",
    r.pred && r.pred.quick ? '<span class="faint quick-guess" title="Updated from your latest grades without a full retrain — the next retrain confirms or corrects it">Quick guess — the next retrain confirms it</span>' : "",
    r.flag ? `<span class="warn">⚠ ${textNum(r.flag, r.flag_detail)}</span>` : "",
    r.suggest ? `Suggest <b>${esc(gradeName(r.suggest.grade))}</b> — ${textNum(r.suggest.why, r.suggest.detail)}` : "",
    r.dupe ? "⧉ Stash thinks this has a duplicate" : ""].filter(Boolean).join("<br>") + whoLines(r, 6)
    + (rvKeepable(r) ? `<div><button class="btn sm" id="rv-keep" title="It's right where it is — don't suggest it again unless something new happens">✓ Keep as ${esc(gradeName(cur))} <kbd>0</kbd></button></div>` : "");
  $("#rv-keep")?.addEventListener("click", rvKeep);
  const q = r.quality || {};
  const sg = r.signals;
  $("#rv-facts").innerHTML = (sg ? `<span>Saved</span><span>${sg.saves ? `★ ${sg.saves} moment${sg.saves === 1 ? "" : "s"}` : '<span class="faint">none yet</span>'}</span>
    ${sg.best != null ? `<span>Best moment</span><span>${bestHTML(sg)} <span class="faint">(taste model)</span></span>` : ""}
    ${sg.age_days != null ? `<span>In library</span><span>${ageHTML(sg)}</span>` : ""}
    ${sg.showings ? `<span>Megaboard</span><span>${sg.passed ? `shown often — you never saved or explored it${fig(`${Math.round(sg.showings)}× on ${sg.shown_days} days`)}`
      : `shown${fig(`${Math.round(sg.showings)}× on ${sg.shown_days} day${sg.shown_days === 1 ? "" : "s"}`)}`}</span>` : ""}` : "")
    + `<span>Quality</span><span>${esc(qualityLine(q))}${q.w ? ` <span class="faint">${q.w}×${q.h}</span>` : ""}</span>
    ${r.picture ? `<span>Picture</span><span>${picChipHTML(r.picture, { long: true })}</span>` : ""}
    <span>Size</span><span>${r.size ? fmtBytes(r.size) : "?"} · ${r.duration ? fmt(r.duration) : "?"}</span>
    <span>Grade</span><span>${tierBadge(r.rating100, r.o_counter, { showUnreviewed: true, vr: r.vr })}</span>
    ${r.tags && r.tags.length ? `<span>Tags</span><span>${esc(r.tags.slice(0, 8).join(", "))}</span>` : ""}
    <span>Path</span><span class="faint path" title="${esc(r.path)}">${esc(r.path)}</span>`;
  $("#rv-queue").innerHTML = rv.items.slice(rv.i + 1, rv.i + 7).map((x, k) => `<div class="qi" data-j="${rv.i + 1 + k}">
      <div class="pic"><img data-lsrc="/api/scene/${encodeURIComponent(x.scene_id)}/cover" onerror="this.style.opacity=.1" /></div>
      <div><b>${esc(x.title || "…")}</b><span class="muted">${esc((x.performers || []).slice(0, 2).join(", "))}${x.pred ? " · " + esc(W.confidence(x.pred.conf).toLowerCase()) + " " + esc(className(x.pred.tier)) : ""}</span></div></div>`).join("")
    || '<span class="faint">Last one in this list.</span>';
  rvPocketDraw();
  rvFit();
}
// --- Review on a wide screen: the video as large as it can be, one bar under it, the rest beside it ---------
// The parts are the ones Highlights and phones use; they move into the bar and the panel, and back home.
const rvWide = () => innerWidth > 1100 && !$("#review").classList.contains("hl");
const rvPocket = () => isPhone() && !rvWide() && !$("#review").classList.contains("hl");      // a phone: one screen, like the Vault
const rvCard = () => rvWide() || rvPocket() || (innerWidth <= 640 && !$("#review").classList.contains("hl"));      // the concepts have their own card
const rvHomes = new Map();
function rvPut(slot, els, on) {
  if (!rvHomes.size) for (const s of ["#rv .head", "#rv .rv-ht", "#rv-file", "#rv-pos", "#rv-settle", "#rv-cxl", "#rv-crit", "#rv-grades", "#rv-prev", "#rv-next", "#rv-scrub", "#rv .rv-side"]) { const el = $(s), m = document.createComment(s); el.before(m); rvHomes.set(el, m); }
  const box = $(slot);
  if (on) { const have = [...box.children].filter((x) => els.includes(x)); if (els.some((x, i) => have[i] !== x)) box.append(...els); }
  else for (const el of els) if (el.parentElement === box) rvHomes.get(el).after(el);
}
function rvPlace() {
  const on = rvWide(), pocket = rvPocket(), full = !!document.fullscreenElement, q = (s) => $(s), box = $("#rv");
  box.classList.toggle("wide", on); box.classList.toggle("stack", !on && !pocket); box.classList.toggle("pocket", pocket);
  if (!pocket) rvMoreClose();
  rvPut("#rvp-scrub", [q("#rv-scrub")], pocket); rvPut("#rvp-side", [q("#rv .rv-side")], pocket);
  if (pocket) rvPut("#rvp-settle", [q("#rv-settle")], true); else rvPut("#rvp-settle", [q("#rv-settle")], false);
  rvPut("#rv-tools", [q("#rv .head")], on);
  rvPut("#rv-list", [q("#rv-pos")], on);
  rvPut("#rv-id", [q("#rv .rv-ht")], on);
  if (!pocket) rvPut("#rv-s-settle", [q("#rv-settle")], on);
  const card = rvCard(); box.classList.toggle("cxc", card);
  if (!full) rvPut("#rv-s-cx", [q("#rv-cxl")], card);
  rvPut("#rv-s-crit", [q("#rv-crit")], on || pocket);
  const bar = [q("#rv-prev"), q("#rv-grades"), q("#rv-next"), q("#rv-file")];
  if (on && full) rvPut("#rv-bar", bar.filter((x) => x.classList.contains("rv-nav-b")), false);      // full screen shows only the player: its arrows ride along
  else rvPut("#rv-bar", bar, on);
  if ($("#review").classList.contains("active") && !hlShowing()) $("#side-smart").hidden = (on || pocket) && !box.hidden;      // its lists open from the panel
  const turned = rvPlace.pocket !== undefined && rvPlace.pocket !== pocket;
  rvPlace.was = on; rvPlace.pocket = pocket;
  if (turned) { const r = rv.items[rv.i], v = $("#rv-v"); if (r && !r.stub && v.dataset.sid === String(r.scene_id)) rvPicksApply(v, r, rvPickCache.get(r.scene_id)?.list || r.moments || []); rvPocketDraw(); }
  if (rvPlace.card !== card) { rvPlace.card = card; const v = $("#rv-v"); cxlResume(v); cxlDraw(v); }
  rvFit();
}
// the video takes the room that's left once the bar, down to the grade buttons, is on screen
function rvFit() {
  const box = $("#rv"), pl = $("#rv .rv-player"), gr = $("#rv-grades"); if (!box || !pl || document.fullscreenElement) return;
  const set = (k, v) => { if (v == null) box.style.removeProperty(k); else if (box.style.getPropertyValue(k) !== v) box.style.setProperty(k, v); };
  if ($("#review").classList.contains("hl") || rvPocket() || innerWidth <= 640) return set("--rvh");
  if (!gr.offsetHeight) return;                          // not on screen: it's measured when it is
  const sc = $("#content"), v = sc.getBoundingClientRect(), p = pl.getBoundingClientRect();
  const top = p.top - v.top + sc.scrollTop, below = gr.getBoundingClientRect().bottom - p.bottom;
  const room = Math.max(200, Math.floor(sc.clientHeight - top - below - (rvWide() ? 10 : 14)));
  set("--rvh", room + "px");
  if (!rvWide()) return;
  set("--rvw", Math.floor(Math.min(room * 16 / 9, box.clientWidth - (innerWidth >= 3000 ? 420 : 320) - 14)) + "px");
  set("--rvp", Math.floor(sc.clientHeight - top - 10) + "px");
}
if (window.ResizeObserver) { const ro = new ResizeObserver(() => requestAnimationFrame(() => (rvPlace.was === rvWide() && rvPlace.pocket === rvPocket() && rvPlace.card === rvCard() ? rvFit() : rvPlace()))); for (const s of ["#content", "#warm-banner", "#rv", "#rv .head", "#rv-cxl", "#rv-settle", "#rv-grades"]) { const el = $(s); if (el) ro.observe(el); } }
document.addEventListener("fullscreenchange", () => requestAnimationFrame(rvPlace));
$("#rv-sub")?.addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  if (b.dataset.rvP) openPerformerDetail(b.dataset.rvP); else openStudioDetail(b.dataset.rvSt);
});
// the list's name opens the others: what the Smart views row has elsewhere
function rvListMenu(e) {
  const was = $("#rv-lists"); if (was) return was.remove();
  const btn = e?.currentTarget || $("#rv-list"), at = btn.getBoundingClientRect(), el = document.createElement("div"), views = side.views || cat.views || {}, trained = !!(side.model || cat.model || {}).trained;
  const un = parseInt(($("#nav-ct-review")?.textContent || "0").replace(/\D/g, ""), 10) || (cat.counts || {}).unreviewed || 0;
  el.id = "rv-lists"; el.className = "vmenu"; el.setAttribute("role", "menu");
  const go2 = !rvPocket() ? "" : `<div class="rvl-go">${AREAS.curate.filter((v) => v !== "review").map((v) => `<button role="menuitem" data-rvl-go="${v}">${esc([...$(`.nav[data-view="${v}"]`).childNodes].filter((x) => x.nodeType === 3).map((x) => x.textContent).join("").trim())}</button>`).join("")}</div>`;
  el.innerHTML = go2 + [["tier:unreviewed", TIER_NAMES.unreviewed, "Everything you haven't graded", un, true], ...CAT_VIEWS.map(([k, l, tip]) => ["view:" + k, l, tip, views[k] || 0, trained || MODEL_FREE_VIEWS.has(k) || k === "drain"])]
    .filter((x) => x[0] !== "view:drain" || x[3]).map(([k, l, tip, n, ok]) => `<button role="menuitem" data-l="${k}" title="${esc(tip)}${ok ? "" : " (train the model first)"}" ${n && ok ? "" : "disabled"}><span>${esc(l)}</span><b>${n.toLocaleString()}</b></button>`).join("");
  document.body.append(el);
  el.style.left = Math.max(8, Math.min(at.left, innerWidth - el.offsetWidth - 8)) + "px"; el.style.top = at.bottom + 6 + "px"; el.style.maxHeight = innerHeight - at.bottom - 20 + "px";
  el.querySelector("[data-l]:not(:disabled)")?.focus({ preventScroll: true });
  const close = (back) => { el.remove(); document.removeEventListener("pointerdown", out, true); document.removeEventListener("keydown", key, true); if (back) btn.focus(); };
  const out = (e) => { if (!el.contains(e.target) && !btn.contains(e.target)) close(); };
  const key = (e) => {
    if (!el.isConnected) return close();
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); return close(true); }
    const all = [...el.querySelectorAll("button:not(:disabled)")], i = all.indexOf(document.activeElement);
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); all[(i + (e.key === "ArrowDown" ? 1 : -1) + all.length) % all.length]?.focus(); }
    if (e.key !== "Tab") e.stopPropagation();            // a grade key isn't a grade while this is open
  };
  document.addEventListener("pointerdown", out, true); document.addEventListener("keydown", key, true);
  el.addEventListener("click", (e) => {
    const g = e.target.closest("[data-rvl-go]"); if (g) { close(); return go(g.dataset.rvlGo); }
    const b = e.target.closest("[data-l]"); if (!b) return; close();
    const [kind, val] = b.dataset.l.split(":"); rvOpenCatList(kind === "view" ? { view: val } : { tier: val });
  });
}
$("#rv-list")?.addEventListener("click", rvListMenu);
// a suggestion to answer: the scene has one, or you're working an answerable list
function rvKeepable(r) {
  return !!r && r.tier !== "unreviewed" && r.tier !== "anomaly"
    && (!!r.suggest || (rv.source === "catalogue" && ["drain", "promote", "second", "saved", "trim", "passed"].includes(cat.view)));
}
async function rvKeep() {
  const r = rv.items[rv.i]; if (!rvKeepable(r)) return;
  try {
    const fresh = await keepAsIs(r.scene_id);
    rv.graded.add(r.scene_id);
    rv.items[rv.i] = { ...r, ...fresh, suggest: null, moments: r.moments, stream: r.stream, pred: r.pred };
    const ci = rv.source === "catalogue" ? cat.items.findIndex((x) => x.scene_id === r.scene_id) : -1;
    if (ci >= 0) cat.items[ci] = { ...cat.items[ci], suggest: null, _graded: true };
    else cat.loaded = false;
    rvMove(1);
  } catch (e) { toast(e.message, true); }
}
async function rvGrade(grade) {
  const r = rv.items[rv.i]; if (!r) return;
  if (vrGradeRefused(r, grade)) return;
  // on to the next scene at once; Stash gets the grade behind the screen
  const guess = gradeGuess(grade, r.vr);
  const put = (row, from) => {                // into the player's list and the Catalogue's
    const k = rv.items.findIndex((x) => x.scene_id === r.scene_id);
    if (k >= 0) rv.items[k] = { ...rv.items[k], ...row, moments: r.moments, stream: r.stream, pred: r.pred };
    const ci = rv.source === "catalogue" ? cat.items.findIndex((x) => x.scene_id === r.scene_id) : -1;
    if (ci >= 0) {                      // same list: mark it graded there, keep your place
      catBumpCounts(from ?? cat.items[ci].tier, row.tier);
      cat.items[ci] = { ...cat.items[ci], ...row, _graded: row !== r };
    } else cat.loaded = false;          // the Catalogue re-reads when you go back
  };
  rv.graded.add(r.scene_id);
  put(guess);
  if (rv.source === "highlights") renderReview();       // watching, not a queue: stay on it
  else rvMove(1);
  try {
    // answering a Settle question by grading: your grade is the ruling, not asked again
    rv.saving = (rv.saving || 0) + 1; rvUndoShow();
    const fresh = await queueGrade(r.scene_id, grade, rvPocket() ? "" : "Z", { settle: !!(r.settle && r.settle.kind === "disagree") });
    prNote(r, fresh, grade);
    put(fresh);
  } catch (e) {
    toast(`Not saved — ${r.title || "scene " + r.scene_id}: ${e.message}`, true);
    rv.graded.delete(r.scene_id);
    put(r);
  } finally { rv.saving = Math.max(0, (rv.saving || 1) - 1); rvUndoShow(); }
}
function rvMove(d) {
  const n = rv.i + d;
  if (n < 0) return;
  rv.i = Math.min(n, rv.items.length);
  const morePages = rv.source === "catalogue" && catHasMore();
  if (rv.source === "highlights" && rv.i >= rv.items.length) {        // the end of this list: stay
    rv.i = rv.items.length - 1;
    toast(hl.stack.length ? "End of this list — ← Back, or pick another pivot" : "That's every scene in this list");
    return;
  }
  if (rv.i >= rv.items.length && !morePages) {
    if (rv.source === "catalogue") { rvEndOfList(); return; }              // your list: check, then its done screen
    rvNextQueue(); return;                                                 // the plain queue carries on
  }
  if (rv.i >= rv.items.length) { rvMoreFromCatalogue(); return; }       // past the loaded scenes: the next page first
  renderReview();
  if (morePages && rv.i >= rv.items.length - 3) rvMoreFromCatalogue();
}
// the end of a Catalogue list: before saying "done", read the list once more from the
// top — scenes ingested meanwhile, or any a page missed, carry on the review
async function rvEndOfList() {
  if (rv.endChecking) return;
  rv.endChecking = true;
  let added = 0;
  try {
    const d = await api("/api/catalogue?" + catParams(0));
    const have = new Set(rv.items.map((x) => x.scene_id));
    for (const x of d.items || []) {
      if (!have.has(x.scene_id) && !rv.graded.has(x.scene_id)) { rv.items.push(x); added++; }
    }
    cat.total = d.total; cat.counts = d.counts || cat.counts;
  } catch { /* offline: the done screen as before */ }
  finally { rv.endChecking = false; }
  if (typeof refreshSidebar === "function") refreshSidebar(0);           // the counts, now — not 10 s later
  if (added) { renderReview(); return; }
  if (prInPlay()) { prFinish(); return; }                                 // her scenes are done
  renderReview();
}
async function rvMoreFromCatalogue() {
  if (rv.loadingMore) return;
  rv.loadingMore = true;
  try {
    await openCatalogue({ append: true });
    const have = new Set(rv.items.map((x) => x.scene_id));
    cat.items.forEach((x) => { if (!have.has(x.scene_id)) rv.items.push(x); });
  } finally { rv.loadingMore = false; }
  if (rv.i >= rv.items.length) { rvEndOfList(); return; }    // the page had nothing new: check before "done"
  if (rv.i >= rv.items.length - 1 || !$("#rv").hidden) renderReview();
}
// leave Review: back to the list you came from, on the scene you were at
function rvExit() {
  cxmClose(false);
  $("#rv-v").pause();
  if (rv.source === "highlights") { go("foryou"); return; }
  if (rv.source === "catalogue" && cat.loaded) {
    const cur = rv.items[Math.min(rv.i, rv.items.length - 1)];
    const ci = cur ? cat.items.findIndex((x) => x.scene_id === cur.scene_id) : -1;
    showView("catalogue");
    renderCatChips(); renderCatList();
    if (ci >= 0) focusCat(ci);
  } else go("catalogue");
}
// --- Highlights: your top-graded flat scenes in the big player, with pivots ---------------
// Plays in the Review player (←/→ moments, J/K scenes, 1–4 grade, F, M, right-click 👍),
// fed your Merveilleuse / Légendaire / Exceptionnelle scenes. Down both sides, pivots as pictures, in
// sections you can drag to either side and reorder; the rails resize by their inner edge
// (the player takes the rest) and the cards by the size slider — all remembered here.
// A pivot swaps the list (← Back returns); shift-click narrows the current list instead.
const HL_NAMES = { legendaire: "Légendaire", exceptionnelle: "Exceptionnelle", merveilleuse: "Merveilleuse", both: "All" };
const lsGet = (k, d) => { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } };
const lsSet = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private window */ } };
const hl = { tiers: (() => { try { return localStorage.getItem("peaks.hl.tiers") || "both"; } catch { return "both"; } })(),
  order: lsGet("peaks.hl.order", "mixed"), stack: [], saved: null, facetsFor: null, facetCache: new Map(), seen: null,
  source: ["radio", "recipe"].includes(lsGet("peaks.hl.source", "best")) ? lsGet("peaks.hl.source") : "best", recipe: lsGet("peaks.hl.recipe", null), radioSeen: new Set(), radioBusy: false, thumbs: 0 };
// --- Auto: each scene's best moment for a while, then the next — hands-free ------------------
const HL_AUTO_SECS = 25;
const hlAuto = { on: !!lsGet("peaks.hl.auto", false), sid: null, t0: -1, last: -1 };
function hlAutoSet(on) {
  hlAuto.on = !!on; hlAuto.sid = null; lsSet("peaks.hl.auto", hlAuto.on);
  const b = $("#hl-auto"); if (b) { b.classList.toggle("on", hlAuto.on); b.textContent = hlAuto.on ? "⏸ Auto on" : "▶ Auto"; }
}
function hlAutoTick() {
  if (!hlAuto.on || document.hidden || !hlShowing() || rv.source !== "highlights") return;
  const v = $("#rv-v"), cur = rv.items[rv.i];
  if (!v || !cur || v.paused || !v.duration) return;              // pausing the video pauses Auto
  if (hlAuto.sid !== cur.scene_id) { hlAuto.sid = cur.scene_id; hlAuto.t0 = -1; }
  const t = v.currentTime;
  if (hlAuto.t0 < 0 || t < hlAuto.last - 0.5 || t > hlAuto.last + 3) hlAuto.t0 = t;   // started, or jumped to a moment: count from here
  hlAuto.last = t;
  if (v.ended || t - hlAuto.t0 >= HL_AUTO_SECS) { hlAuto.sid = null; hlAutoNext(); }
}
setInterval(hlAutoTick, 1000);
async function hlAutoNext() {
  if (rv.i < rv.items.length - 1) return rvMove(1);
  if (hl.source === "radio" && !hl.stack.length) { await hlRadioMore(); if (rv.i < rv.items.length - 1) return rvMove(1); }
  if (hl.source === "recipe" && !hl.stack.length) return hlLoadRecipe();                          // played them all: dealt again
  rv.i = 0; renderReview();                                        // the end of the list: round again
}
// Radio: the next batch of your taste across the library, never what's already played
async function hlRadioMore() {
  if (hl.radioBusy || hl.source !== "radio") return;
  hl.radioBusy = true;
  try {
    const ex = [...hl.radioSeen].slice(-1500).join(",");
    const d = await apiSoon("/api/highlights/radio?" + new URLSearchParams(pparam({ exclude: ex, count: 30 })));
    if (rv.source !== "highlights" || hl.source !== "radio" || hl.stack.length) return;
    const add = (d.items || []).filter((x) => !hl.radioSeen.has(x.scene_id));
    if (!add.length) { hl.radioSeen = new Set(rv.items.slice(-5).map((x) => x.scene_id)); return; }   // heard it all: round again
    add.forEach((x) => hl.radioSeen.add(x.scene_id));
    rv.items = rv.items.concat(add);
    if (typeof rvNavButtons === "function") rvNavButtons();
  } catch { /* the next scene asks again */ }
  finally { hl.radioBusy = false; }
}
// 👍/👎 on what's playing: Radio learns as you go (every few, the rest of the list is dealt again)
async function hlThumb(label) {
  const cur = rv.items[rv.i], v = $("#rv-v"); if (!cur || !v) return;
  const t = v.currentTime || 0;
  try {
    await api("/api/label?" + new URLSearchParams(pparam({ scene_id: cur.scene_id, t: t.toFixed(2), label })), { method: "POST" });
    toast(label ? "👍 More like this — noted" : "👎 Less like this — noted");
  } catch (e) {
    try { await api("/api/label/pending?" + new URLSearchParams(pparam({ scene_id: cur.scene_id, t: t.toFixed(2), label })), { method: "POST" });
      toast("Noted — it counts once Peaks has processed this scene"); }
    catch { toast(e.message, true); return; }
  }
  hl.thumbs++;
  if (hl.source === "radio" && !hl.stack.length && hl.thumbs % 6 === 0 && rv.items.length > rv.i + 2) {
    rv.items.slice(rv.i + 1).forEach((x) => hl.radioSeen.delete(x.scene_id));
    rv.items = rv.items.slice(0, rv.i + 1);                       // re-dealt with what you just taught it
    hlRadioMore();
  }
  if (!label) hlAutoNext();
}
const HL_ORDER = { mixed: "mixed", best: "best first", random: "random" };
const hlTierParam = () => hl.tiers === "both" ? "merveilleuse,legendaire,exceptionnelle" : hl.tiers;
// Highlights shares the Review player: it may only touch it while Highlights is on screen
// (an answer that lands after you've moved on is kept for when you come back)
const hlShowing = () => !!$("#review")?.classList.contains("hl");
// the sections, and where they sit unless you've moved them
const HL_SECS = { people: "In this scene", lookalike: "Looks like her", studio: "Studio", grade: "Grade",
  more: "More like this", concept: "Your concepts", tag: "Tags", next: "Up next" };
const HL_KIND_SEC = { performer: "people", her_best: "people", lookalike: "lookalike", studio: "studio",
  moment: "more", look: "more", concept: "concept", tag: "tag" };
const HL_LAYOUT0 = { left: ["people", "lookalike", "studio"], right: ["grade", "more", "concept", "tag", "next"] };
function hlLayout() {
  const l = lsGet("peaks.hl.layout", null);
  const ok = l && Array.isArray(l.left) && Array.isArray(l.right);
  const out = ok ? { ...l } : { ...HL_LAYOUT0 };
  const placed = new Set([...out.left, ...out.right]);
  for (const k of Object.keys(HL_SECS)) if (!placed.has(k)) (HL_LAYOUT0.left.includes(k) ? out.left : out.right).push(k);
  out.left = out.left.filter((k) => HL_SECS[k]); out.right = out.right.filter((k) => HL_SECS[k]);
  const vw = window.innerWidth || 1600;
  out.wl = out.wl || Math.round(Math.min(420, Math.max(220, vw * 0.12)));
  out.wr = out.wr || out.wl;
  out.card = out.card || 220;
  return out;
}
function hlApplySizes() {
  const L = hlLayout(), st = $("#review .hl-stage"); if (!st) return;
  st.style.setProperty("--wl", L.wl + "px"); st.style.setProperty("--wr", L.wr + "px");
  st.style.setProperty("--card", L.card + "px");
  const sl = $("#hl-card"); if (sl) sl.value = L.card;
}
function hlSaveLayout(patch) { lsSet("peaks.hl.layout", { ...hlLayout(), ...patch }); hlApplySizes(); }
// the trail, remembered: the list you're on and the pivots before it (ids only)
function hlSaveTrail() {
  if (rv.source !== "highlights") return;
  const pack = (items, i, label) => ({ label, i, ids: items.slice(0, 2000).map((x) => x.scene_id),
    st: items.slice(0, 2000).map((x) => x.hl_start ?? null) });
  lsSet("peaks.hl.trail", { tiers: hl.tiers, cur: pack(rv.items, rv.i, rv.label),
    stack: hl.stack.slice(-10).map((s) => pack(s.items, s.i, s.label)) });
}
async function hlRestoreTrail() {
  const t = lsGet("peaks.hl.trail", null);
  if (hl.source !== "best") return false;
  if (!t || t.tiers !== hl.tiers || !t.cur || !t.cur.ids || !t.cur.ids.length) return false;
  if (!(t.stack || []).length && hl.order !== "best") return false;   // the plain list: a fresh deal each time
  let d;
  try { d = await api("/api/highlights?" + new URLSearchParams({ tiers: hlTierParam() })); } catch { return false; }
  const by = new Map(d.items.map((x) => [x.scene_id, x]));
  const unpack = (p) => p.ids.map((id, k) => by.has(id) ? { ...by.get(id), hl_start: p.st ? p.st[k] : null } : null).filter(Boolean);
  const cur = unpack(t.cur); if (!cur.length) return false;
  hl.stack = (t.stack || []).map((s) => ({ items: unpack(s), i: Math.min(s.i || 0, Math.max(0, unpack(s).length - 1)), label: s.label }))
    .filter((s) => s.items.length);
  Object.assign(hl, { items: cur, i: Math.min(t.cur.i || 0, cur.length - 1), label: t.cur.label });   // the player takes it if you're still here
  return true;
}
async function openHighlights() {
  await tierReady;
  api("/api/highlights/warm", { method: "POST" }).catch(() => {});      // the slow pivots, worked out behind
  hlBuildRails();
  if (rv.source !== "highlights") {
    hl.saved = { items: rv.items, i: rv.i, label: rv.label, source: rv.source, note: rv.note, loadedAt: rv.loadedAt };
    if (hl.items && hl.items.length) {                 // where you left Highlights
      Object.assign(rv, { items: hl.items, i: hl.i || 0, label: hl.label, source: "highlights", note: "" });
      hlRender(); renderReview(); return;
    }
    if (await hlRestoreTrail()) {
      if (!hlShowing() || rv.source === "highlights") return;          // moved on: kept in hl for your return
      Object.assign(rv, { items: hl.items, i: hl.i || 0, label: hl.label, source: "highlights", note: "" });
      hlRender(); renderReview(); return;
    }
    if (!hlShowing()) return;
    return hlLoad();
  }
  hlRender(); renderReview();
}
function hlLeave() {                                   // back to Review: your queue as it was
  $("#hl-bar") && ($("#hl-bar").hidden = true);
  if (rv.source !== "highlights") { hlRails(false); return; }
  hlSaveTrail();
  Object.assign(hl, { items: rv.items, i: rv.i, label: rv.label });
  $("#hl-bar").hidden = true; hlRails(false); hl.facetsFor = null;
  const s = hl.saved || { items: [], i: 0, label: "", source: "default", note: "" };
  Object.assign(rv, { items: s.items, i: s.i, label: s.label, source: s.source, note: s.note || "", loadedAt: s.loadedAt || 0 });
  $("#review")?.classList.remove("hl");
}
async function hlLoad() {
  if (hl.source === "radio") return hlLoadRadio();
  if (hl.source === "recipe") return hlLoadRecipe();
  $("#rv-title").textContent = "Loading your highlights…";
  let d;
  try { d = await api("/api/highlights?" + new URLSearchParams({ tiers: hlTierParam(), order: hl.order })); }
  catch (e) { toast(e.message, true); return; }
  hl.stack = [];
  const label = `${HL_NAMES[hl.tiers]} · ${HL_ORDER[hl.order]}`;
  if (!hlShowing()) { Object.assign(hl, { items: d.items, i: 0, label }); return; }   // you've moved on: kept for later
  Object.assign(rv, { items: d.items, i: 0, label, source: "highlights", note: "" });
  if (!d.items.length) {
    $("#rv-empty").innerHTML = `<h2>No ${hl.tiers === "both" ? "graded" : esc(HL_NAMES[hl.tiers])} flat scenes yet</h2><p class="muted">Grade some scenes ${hl.tiers === "both" ? `${esc(HL_NAMES.legendaire)} or ${esc(HL_NAMES.exceptionnelle)}` : esc(HL_NAMES[hl.tiers])} and they show up here.</p>`;
  }
  hlRender(); renderReview();
}
async function hlLoadRadio() {
  $("#rv-title").textContent = "Tuning Radio to your taste…";
  hl.radioSeen = new Set(); hl.stack = [];
  let d;
  try { d = await apiSoon("/api/highlights/radio?" + new URLSearchParams(pparam({ count: 30 }))); }
  catch (e) { toast(e.message, true); return; }
  (d.items || []).forEach((x) => hl.radioSeen.add(x.scene_id));
  const label = "📻 Radio · your taste across the library";
  if (!hlShowing()) { Object.assign(hl, { items: d.items, i: 0, label }); return; }
  Object.assign(rv, { items: d.items || [], i: 0, label, source: "highlights", note: "" });
  if (!rv.items.length) $("#rv-empty").innerHTML = `<h2>Radio is quiet</h2><p class="muted">${esc(d.note || "Nothing to play yet.")}</p>`;
  hlRender(); renderReview();
}
// --- Recipes: a mix of your concepts, played like a list ------------------------------------------
let rcpList = [], rcpAsk = 0;
const rcpPaused = (names) => `Paused: “${names.join("”, “")}” ${names.length > 1 ? "are" : "is"} off`;
const rcpNow = () => rcpList.find((r) => r.id === hl.recipe);
const rcpEmpty = (h, p, btn = "") => { $("#rv-empty").innerHTML = `<h2>${h}</h2><p class="muted">${p}</p>${btn ? `<div class="rcp-empty">${btn}</div>` : ""}`; };
const RCP_NEW = '<button class="btn pri" data-rcp-new>New recipe</button>', RCP_EDIT = '<button class="btn pri" data-rcp-edit>Edit recipe</button>';
$("#rv-empty")?.addEventListener("click", (e) => { if (e.target.closest("[data-rcp-new]")) rcpOpen(); else if (e.target.closest("[data-rcp-edit]")) rcpOpen(rcpNow()); });
function rcpBar() {
  const el = $("#rcp-bar"); el.hidden = hl.source !== "recipe"; if (el.hidden) return;
  el.innerHTML = rcpList.map((r) => `<button class="btn sm ${r.id === hl.recipe ? "on" : ""} ${r.missing.length || r.paused.length ? "miss" : ""}" data-rcp="${r.id}" aria-pressed="${r.id === hl.recipe}" title="${esc(r.missing.length ? `“${r.missing.join("”, “")}” was deleted: edit it to play it` : r.paused.length ? rcpPaused(r.paused) : r.id === hl.recipe ? "Deal it again" : `Play ${r.name}`)}">${esc(r.name)}${r.new ? ` <span class="faint" title="New scenes that match, not graded yet">${r.new} new</span>` : ""}</button>`).join("")
    + (rcpNow() ? `<button class="btn sm ghost" data-rcp-edit>Edit</button>${rcpNow().missing.length || rcpNow().paused.length ? "" : `<a class="btn sm ghost" href="/megaboard/?src=recipe&key=${encodeURIComponent(hl.recipe)}" target="_blank" title="Play this recipe on the megaboard">Megaboard</a>`}` : "") + '<button class="btn sm ghost" data-rcp-new>+ New recipe</button>';
}
async function hlLoadRecipe() {
  const g = ++rcpAsk, mine = () => g === rcpAsk && hl.source === "recipe" && hlShowing();
  hl.stack = []; clearTimeout(hlLoadRecipe._t);
  let d = null, label = "Recipes";
  const show = (items, say) => {
    if (g !== rcpAsk || hl.source !== "recipe") return;
    if (!hlShowing()) { Object.assign(hl, { items: items.length ? items : null, i: 0, label }); return; }
    Object.assign(rv, { items, i: 0, label, source: "highlights", note: "" }); hl.facetsFor = null;
    if (say) say(); hlRender(); renderReview();
  };
  try {
    rcpList = await api("/api/recipes");
    if (!rcpNow()) hl.recipe = rcpList[0]?.id || null;
    if (!hl.recipe) return show([], () => rcpEmpty("Mix your concepts", "A recipe plays every scene with a moment that has all of it, from your whole library except rejects. Try a look you love plus a framing you love.", RCP_NEW));
    label = rcpNow().name;
    d = await apiSoon(`/api/recipes/${hl.recipe}/play`);
  } catch (e) { return show([], () => rcpEmpty("Couldn't load your recipes", esc(e.message), '<button class="btn" data-rcp-again>Try again</button>')); }
  if (d.pending) {                                       // a concept is being scored: keep asking while you're here
    show([], () => rcpEmpty(esc(label), esc(d.note)));
    const again = () => { if (!mine()) return; if (document.hidden) hlLoadRecipe._t = setTimeout(again, 1500); else hlLoadRecipe(); };
    hlLoadRecipe._t = setTimeout(again, 1500); return;
  }
  label = `${label} · ${plural(d.moments || 0, "moment")}`;
  show(d.items, d.items.length ? null : () => rcpEmpty(esc(d.recipe.name), esc(d.note), RCP_EDIT));
}
$("#rv-empty")?.addEventListener("click", (e) => { if (e.target.closest("[data-rcp-again]")) hlLoad(); });
// the box you build one in: concepts, each with or without, and what it would play as you go
const rcpB = { id: null, parts: [], named: false, gen: 0, t: 0 };
const rcpRest = () => cxList.filter((c) => (c.kind || "visual") === "visual" && !c.vr && c.trained && !rcpB.parts.some((p) => p.slug === c.slug)).sort((a, b) => b.last - a.last);
const rcpNameOf = (p) => cxList.find((c) => c.slug === p.slug)?.name || p.name;
function rcpSuggest() {
  const w = rcpB.parts.filter((p) => !p.no).map(rcpNameOf), n = rcpB.parts.filter((p) => p.no).map(rcpNameOf);
  return (w.join(" + ") + (n.length ? `, no ${n.join(" or ")}` : "")).slice(0, 60).trim();
}
async function rcpOpen(r = null, parts = null) {
  if ($("#rcp")) return;
  const play = !$("#rv-v").paused; $("#rv-v").pause();
  await loadConcepts();
  if ($("#rcp")) return;
  Object.assign(rcpB, { id: r?.id || null, named: !!r, parts: r ? [...r.with.map((p) => ({ ...p })), ...r.without.map((p) => ({ ...p, no: true }))] : (parts || []).filter((p) => cxList.some((c) => c.slug === p.slug)) });
  const dlg = document.createElement("dialog"); dlg.id = "rcp"; dlg.className = "dlg"; dlg.setAttribute("aria-label", r ? `Edit ${r.name}` : "New recipe");
  dlg.innerHTML = `<form><h2>${r ? "Edit recipe" : "New recipe"}</h2><p class="muted">Plays scenes with a moment that has all of it at once. Click With to switch it to Without.</p>
      <span class="cxp-w"><input id="rcp-add" class="cxp-in" autocomplete="off" maxlength="60" role="combobox" aria-autocomplete="list" aria-expanded="false" aria-controls="cxp" aria-label="Add a concept" /><span class="cxp-is" id="rcp-add-is"></span></span>
      <div class="rcp-parts"></div>
      <div class="rcp-see" aria-live="polite"><div class="rcp-n"></div><p class="rcp-say"></p><div class="rcp-f">${"<span></span>".repeat(6)}</div></div>
      <label class="rcp-name"><span class="small">Name</span><input id="rcp-name" maxlength="60" autocomplete="off" value="${esc(r?.name || "")}" /></label><p id="rcp-e" role="alert"></p>
      <div class="row"><button class="btn pri" type="submit">Save and play</button><button class="btn ghost" type="button" data-x>Cancel</button>${r ? '<button class="btn ghost del" type="button" data-del>Delete recipe</button>' : ""}</div></form>`;
  document.body.append(dlg);
  let saved = false;
  dlg.addEventListener("close", () => { if (cxP.id === "rcp-add") cxpClose(); document.body.append(cxP.el || ""); rcpB.gen++; clearTimeout(rcpB.t); dlg.remove(); if (!saved && play && hlShowing()) $("#rv-v").play().catch(() => {}); });
  dlg.querySelector("#rcp-name").addEventListener("input", (e) => { rcpB.named = !!e.target.value.trim(); $("#rcp-e").textContent = ""; });
  dlg.addEventListener("click", (e) => {
    if (e.target.closest("[data-x]")) return dlg.close();
    if (e.target.closest("[data-del]")) return rcpDelete(r, dlg, () => (saved = true));
    const k = e.target.closest("[data-p]"); if (!k) return;
    const p = rcpB.parts[+k.dataset.p];
    if (k.classList.contains("w")) p.no = !p.no; else rcpB.parts.splice(+k.dataset.p, 1);
    rcpDraw(); (k.classList.contains("w") ? dlg.querySelector(`.w[data-p="${k.dataset.p}"]`) : $("#rcp-add"))?.focus({ preventScroll: true });
  });
  dlg.querySelector("form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const save = dlg.querySelector("[type=submit]"), name = $("#rcp-name").value.trim() || rcpSuggest(); if (save.disabled) return;
    save.disabled = true;
    try {
      const d = await rcpPut({ id: rcpB.id, name, with: rcpB.parts.filter((p) => !p.no).map((p) => p.slug), without: rcpB.parts.filter((p) => p.no).map((p) => p.slug) });
      saved = true; hl.source = "recipe"; hl.recipe = d.id; lsSet("peaks.hl.source", "recipe"); lsSet("peaks.hl.recipe", d.id);
      dlg.close(); if (hlShowing()) hlLoad(); else { hl.items = null; go("highlights"); }
    } catch (x) { $("#rcp-e").textContent = x.message; save.disabled = false; }
  });
  dlg.showModal(); rcpDraw(); $("#rcp-add").focus();
}
const rcpPut = (body) => api("/api/recipes", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
async function rcpDelete(r, dlg, done) {
  try { await api(`/api/recipes/${r.id}`, { method: "DELETE" }); } catch (e) { $("#rcp-e").textContent = e.message; return; }
  done(); dlg.close(); hlLoad();
  vmenuUndo(`“${r.name}” deleted.`, async () => {
    const d = await rcpPut({ name: r.name, with: r.with.filter((p) => !p.missing).map((p) => p.slug), without: r.without.filter((p) => !p.missing).map((p) => p.slug) });
    if (hl.source === "recipe" && hlShowing()) { hl.recipe = d.id; lsSet("peaks.hl.recipe", d.id); hlLoad(); }
  });
}
function rcpAdd(name) {
  const c = rcpRest().find((x) => x.name === name), i = $("#rcp-add"); if (!c || rcpB.parts.length >= 6) return;
  rcpB.parts.push({ slug: c.slug, name: c.name }); i.value = ""; cxpClose(); rcpDraw(); i.focus({ preventScroll: true });
}
function rcpDraw() {
  const box = $("#rcp"), n = rcpB.parts.length, i = $("#rcp-add"), left = rcpRest().length;
  i.disabled = n >= 6 || !left; i.placeholder = n >= 6 ? "That's the most a recipe takes: 6" : left ? "Add a concept…" : n ? "That's all your taught Flat concepts" : "Teach a Flat concept in the Lab first";
  box.querySelector(".rcp-parts").innerHTML = rcpB.parts.map((p, k) => `<div class="rcp-p ${p.no ? "no" : ""} ${p.missing ? "gone" : ""}"><button type="button" class="w" data-p="${k}" title="${p.no ? "Moments without it. Click for with." : "Moments with it. Click for without."}">${p.no ? "Without" : "With"}</button><span>${esc(rcpNameOf(p))}${p.missing ? " (deleted)" : cxList.find((c) => c.slug === p.slug)?.off ? " (off)" : ""}</span><button type="button" class="x" data-p="${k}" aria-label="Remove ${esc(rcpNameOf(p))}">✕</button></div>`).join("");
  if (!rcpB.named) $("#rcp-name").value = rcpSuggest();
  $("#rcp-e").textContent = "";
  box.querySelector("[type=submit]").disabled = !rcpB.parts.some((p) => !p.no) || rcpB.parts.some((p) => p.missing);
  clearTimeout(rcpB.t); const g = ++rcpB.gen; box.querySelector(".rcp-see").classList.add("old");
  rcpB.t = setTimeout(() => rcpLook(g), 200);
}
async function rcpLook(g) {
  const box = $("#rcp"); if (!box || g !== rcpB.gen) return;
  const say = (n, t, frames = []) => {
    box.querySelector(".rcp-see").classList.remove("old"); box.querySelector(".rcp-n").textContent = n; box.querySelector(".rcp-say").innerHTML = t;
    [...box.querySelectorAll(".rcp-f > span")].forEach((s, k) => { const f = frames[k], u = f ? `${f.thumb}&size=640` : ""; if (s.dataset.u === u) return; s.dataset.u = u; s.innerHTML = f ? `<img src="${esc(u)}" alt="${esc(f.title || "A match")}" />` : ""; });
  };
  const w = rcpB.parts.filter((p) => !p.no), n = rcpB.parts.filter((p) => p.no), gone = rcpB.parts.filter((p) => p.missing);
  if (gone.length) return say("One thing first", `${gone.map((p) => `“${esc(p.name)}”`).join(", ")} was deleted. Remove it, or add something else instead.`);
  if (!w.length) return say(n.length ? "Add something to have in it" : "Pick your first concept", n.length ? "A recipe needs at least one With." : "You'll see what it plays right away.");
  let d;
  try { d = await apiSoon("/api/recipes/preview?" + new URLSearchParams({ with: w.map((p) => p.slug).join(","), without: n.map((p) => p.slug).join(",") })); }
  catch (e) { if (g === rcpB.gen && box.isConnected) say("Couldn't check that", esc(e.message)); return; }
  if (g !== rcpB.gen || !box.isConnected) return;
  if (d.pending) {
    say("Working it out…", d.loading ? "Peaks is still loading your library's frames." : "Peaks is going through every frame. This only happens the first time.");
    const again = () => { if (g !== rcpB.gen || !box.isConnected) return; if (document.hidden) rcpB.t = setTimeout(again, 1000); else rcpLook(g); };
    rcpB.t = setTimeout(again, 1000); return;
  }
  if (d.paused?.length) return say("Paused", `${d.paused.map((x) => `“${esc(x)}”`).join(", ")} ${d.paused.length > 1 ? "are" : "is"} off. It plays once you turn ${d.paused.length > 1 ? "them" : "it"} back on in Concepts.`);
  if (d.untaught.length) return say("Not ready yet", `Teach ${d.untaught.map((x) => `“${esc(x)}”`).join(", ")} first: mark a few yes and no.`);
  const weak = rcpB.parts.map((p) => cxList.find((c) => c.slug === p.slug)).filter((c) => c && c.reliability !== "taught well");
  const why = d.scenes < 10 && d.parts.length > 1 ? `${d.parts.map((p) => `${esc(p.name)}: <b>${plural(p.scenes, "scene")}</b>`).join(". ")}. ${d.parts.every((p) => p.with) ? `${d.parts.length === 2 ? "Both" : "All"} at the same moment` : "The whole mix in one moment"}: <b>${d.scenes.toLocaleString()}</b>.` : "";
  const warn = weak.length ? `${weak.map((c) => `“${esc(c.name)}”`).join(", ")} ${weak.length > 1 ? "aren't" : "isn't"} taught well yet, so expect some misses.` : "";
  say(d.scenes ? `${plural(d.scenes, "scene")}, ${plural(d.moments, "moment")}` : "Nothing matches", [why, warn].filter(Boolean).join(" ") || (d.scenes ? "The best matches:" : "Peaks doesn't see it clearly anywhere yet. Teach it some more."), d.frames);
}
function hlRender() {
  const bar = $("#hl-bar"); if (!bar) return;
  bar.hidden = rv.source !== "highlights" || !hlShowing();
  if (bar.hidden) return;
  bar.querySelectorAll("[data-hls]").forEach((b) => b.classList.toggle("on", b.dataset.hls === hl.source));
  bar.classList.toggle("radio", hl.source !== "best"); rcpBar();
  hlAutoSet(hlAuto.on);
  bar.querySelectorAll("[data-hlt]").forEach((b) => b.classList.toggle("on", b.dataset.hlt === hl.tiers));
  bar.querySelectorAll("[data-hlo]").forEach((b) => b.classList.toggle("on", b.dataset.hlo === hl.order));
  $("#hl-back").hidden = !hl.stack.length;
  $("#hl-crumbs").innerHTML = hl.stack.length
    ? hl.stack.map((s, k) => `<a href="#" data-crumb="${k}">${esc(s.label)}</a>`).join(" › ") + ` › <b>${esc(rv.label)}</b>` : "";
  hlSaveTrail();
}
$("#hl-bar")?.addEventListener("click", (e) => {
  const sb = e.target.closest("[data-hls]");
  const rc = e.target.closest("[data-rcp]");
  if (rc) { hl.recipe = rc.dataset.rcp; lsSet("peaks.hl.recipe", hl.recipe); hl.facetsFor = null; return hlLoad(); }      // the one that's on: dealt again
  if (e.target.closest("[data-rcp-new]")) return rcpOpen();
  if (e.target.closest("[data-rcp-edit]")) return rcpOpen(rcpNow());
  if (sb) { if (sb.dataset.hls !== hl.source) { hl.source = sb.dataset.hls; lsSet("peaks.hl.source", hl.source); hl.facetsFor = null; return hlLoad(); } return; }
  if (e.target.closest("#hl-auto")) return hlAutoSet(!hlAuto.on);
  if (e.target.closest("#hl-up")) return hlThumb(1);
  if (e.target.closest("#hl-down")) return hlThumb(0);
  const t = e.target.closest("[data-hlt]");
  if (t) { hl.tiers = t.dataset.hlt; try { localStorage.setItem("peaks.hl.tiers", hl.tiers); } catch {} hl.facetsFor = null; hl.facetCache.clear(); return hlLoad(); }
  const o = e.target.closest("[data-hlo]");
  if (o) { hl.order = o.dataset.hlo; lsSet("peaks.hl.order", hl.order); return hlLoad(); }   // Mixed again: a new mix
  if (e.target.closest("#hl-back")) return hlBack();
  if (e.target.closest("#hl-reset")) { lsSet("peaks.hl.layout", null); hlBuildRails(true); hl.facetsFor = null; return renderReview(); }
  const c = e.target.closest("[data-crumb]");
  if (c) { e.preventDefault(); const k = +c.dataset.crumb; hl.stack.length = k + 1; hlBack(); }
});
$("#hl-card")?.addEventListener("input", (e) => hlSaveLayout({ card: +e.target.value }));
function hlBack() {
  const s = hl.stack.pop(); if (!s) return;
  if (s.fresh) return hlLoad();
  Object.assign(rv, { items: s.items, i: s.i, label: s.label });
  hl.facetsFor = null; hlRender(); renderReview();
}
// --- the rails: sections in your order, on your side ---
function hlRails(on) {
  on = on && hlShowing();
  $("#hl-left").hidden = !on; $("#hl-right").hidden = !on;
  document.querySelectorAll("#review .hl-grip").forEach((g) => (g.hidden = !on));
  const g = $("#rv-grades"); if (!g) return;
  const slot = $("#hl-sec-grade .hl-grid");
  if (on && slot && g.parentElement !== slot) slot.append(g);
  if (!on && g.parentElement && g.parentElement.closest(".hl-sec")) $("#rv-settle").after(g);
}
function hlBuildRails(reset = false) {
  const L = hlLayout();
  for (const [side, keys] of [["left", L.left], ["right", L.right]]) {
    const rail = $(side === "left" ? "#hl-left" : "#hl-right");
    for (const k of keys) {
      let sec = document.getElementById("hl-sec-" + k);
      if (!sec) {
        sec = document.createElement("section");
        sec.className = "hl-sec"; sec.id = "hl-sec-" + k; sec.dataset.sec = k;
        sec.innerHTML = `<h4 class="hl-h" draggable="true" title="Drag to move this section — to the other side too"><span>${esc(HL_SECS[k])}</span><span class="hl-drag">⋮⋮</span></h4><div class="hl-grid g-${k}"></div>`;
      }
      rail.append(sec);
    }
  }
  if (reset) hlRails(rv.source === "highlights");
  hlApplySizes();
}
// drag a section by its heading: drop it in either rail, above or below another
(() => {
  let drag = null;
  document.addEventListener("dragstart", (e) => {
    const h = e.target.closest?.(".hl-sec > .hl-h"); if (!h) return;
    drag = h.parentElement; drag.classList.add("dragging");
    e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", drag.dataset.sec);
  });
  document.addEventListener("dragover", (e) => {
    if (!drag) return;
    const rail = e.target.closest?.("#hl-left, #hl-right"); if (!rail) return;
    e.preventDefault();
    const after = [...rail.querySelectorAll(":scope > .hl-sec:not(.dragging)")].find((s) => {
      const b = s.getBoundingClientRect(); return e.clientY < b.top + b.height / 2;
    });
    if (after) rail.insertBefore(drag, after); else rail.append(drag);
  });
  document.addEventListener("dragend", () => {
    if (!drag) return;
    drag.classList.remove("dragging"); drag = null;
    const ids = (sel) => [...document.querySelectorAll(sel + " > .hl-sec")].map((s) => s.dataset.sec);
    hlSaveLayout({ left: ids("#hl-left"), right: ids("#hl-right") });
  });
})();
// resize a rail by its inner edge: the player takes (or gives) the width
(() => {
  document.addEventListener("pointerdown", (e) => {
    const g = e.target.closest?.("#review .hl-grip"); if (!g) return;
    e.preventDefault(); g.setPointerCapture(e.pointerId);
    const side = g.dataset.side, x0 = e.clientX, L = hlLayout(), w0 = side === "l" ? L.wl : L.wr;
    const move = (ev) => {
      const w = Math.round(Math.min(800, Math.max(140, w0 + (side === "l" ? ev.clientX - x0 : x0 - ev.clientX))));
      $("#review .hl-stage").style.setProperty(side === "l" ? "--wl" : "--wr", w + "px");
      g.dataset.w = w;
    };
    const up = () => {
      g.removeEventListener("pointermove", move); g.removeEventListener("pointerup", up);
      if (g.dataset.w) hlSaveLayout(side === "l" ? { wl: +g.dataset.w } : { wr: +g.dataset.w });
    };
    g.addEventListener("pointermove", move); g.addEventListener("pointerup", up);
  });
  document.addEventListener("dblclick", (e) => {       // double-click an edge: back to the usual width
    const g = e.target.closest?.("#review .hl-grip"); if (!g) return;
    hlSaveLayout(g.dataset.side === "l" ? { wl: 0 } : { wr: 0 });
  });
})();
// a cover Stash was slow to give comes back "not yet": ask again once it's had a moment
function picRetry(im, fallback) {
  if (!im.dataset.r && /\/cover/.test(im.src)) {
    im.dataset.r = "1";
    const src = im.src;
    setTimeout(() => { if (im.isConnected) im.src = src + (src.includes("?") ? "&" : "?") + "r=1"; }, 3000);
    return;
  }
  if (fallback && !im.dataset.f) { im.dataset.f = "1"; im.dataset.r = ""; im.src = fallback; return; }
  im.remove();
}
function hlTile(c, k) {
  const pic = c.thumb ? `<img src="${esc(c.thumb)}" alt="" loading="lazy" onerror="picRetry(this${c.fallback ? `, '${esc(c.fallback)}'` : ""})" />` : "";
  const shape = c.kind === "performer" || c.kind === "lookalike" ? "face" : "wide";
  const tip = `${c.label}${c.n != null ? ` — ${c.n} more` : ""} · shift-click: narrow the list you're on`;
  return `<button class="hl-tile ${shape} k-${c.kind}" data-k="${k}" title="${esc(tip)}"${c.preview ? ` data-preview="${esc(c.preview)}"` : ""}>
      <span class="hl-pic">${pic}</span>
      <span class="hl-cap"><span class="hl-nm">${esc(c.label)}</span>${c.n != null ? `<span class="hl-n">${c.n.toLocaleString()}</span>` : ""}</span></button>`;
}
function hlDropPics(el) {                               // pictures still on the way: cancel them before redrawing
  el.querySelectorAll("img").forEach((im) => { if (!im.complete) im.removeAttribute("src"); });
  el.querySelectorAll("video.hl-prev").forEach((v) => { v.pause(); v.removeAttribute("src"); v.load(); });
}
function hlFill(chips, all, kinds) {                   // each section gets its tiles; empty ones hide
  const by = {};
  for (const c of chips) (by[HL_KIND_SEC[c.kind]] ||= []).push(c);
  for (const k of kinds) {
    const sec = document.getElementById("hl-sec-" + k); if (!sec) continue;
    const list = by[k] || [];
    hlDropPics(sec.querySelector(".hl-grid"));
    sec.querySelector(".hl-grid").innerHTML = list.map((c) => hlTile(c, all.indexOf(c))).join("");
    sec.hidden = !list.length;
  }
}
function hlUpNext() {
  const sec = $("#hl-sec-next"); if (!sec) return;
  const list = rv.items.slice(rv.i + 1, rv.i + 5);
  hlDropPics(sec.querySelector(".hl-grid"));
  sec.querySelector(".hl-grid").innerHTML = list.map((x, k) => `<button class="hl-tile wide" data-j="${rv.i + 1 + k}" title="${esc(x.title || "")}"
      ${x.stream ? `data-preview="${esc(x.stream)}"` : ""}><span class="hl-pic"><img src="/api/scene/${encodeURIComponent(x.scene_id)}/cover" alt="" loading="lazy" onerror="picRetry(this)" /></span>
      <span class="hl-cap"><span class="hl-nm">${esc(x.title || "")}</span></span></button>`).join("");
  sec.hidden = !list.length;
}
// a scene's pivots: the quick ones at once, the slow ones (concepts, body words) as they're ready
function hlFacets(sid, part) {
  const key = `${hlTierParam()}|${sid}|${part}`;
  let p = hl.facetCache.get(key);
  if (!p) {
    p = apiSoon("/api/highlights/facets?" + new URLSearchParams({ scene_id: sid, tiers: hlTierParam(), part, t: String(rv.start || 0) }));
    p.catch(() => hl.facetCache.delete(key));
    hl.facetCache.set(key, p);
    if (hl.facetCache.size > 120) hl.facetCache.delete(hl.facetCache.keys().next().value);
  }
  return p;
}
const HL_QUICK = ["people", "lookalike", "studio", "more", "tag"], HL_SLOW = ["concept"];
// a long list comes as ids: the details of the next scenes are fetched as you get near them
const hlFetching = new WeakMap();                        // list → Set of ids in flight
async function hlEnsure(from) {
  const list = rv.items;
  const want = [];
  for (let k = from; k < Math.min(list.length, from + 60) && want.length < 200; k++) if (list[k].stub) want.push(list[k].scene_id);
  if (!want.length) return;
  const busy = hlFetching.get(list) || new Set(); hlFetching.set(list, busy);
  const ids = [...new Set(want)].filter((id) => !busy.has(id));
  if (!ids.length) { await new Promise((ok) => setTimeout(ok, 400)); return; }
  for (let k = from + 60; k < list.length && ids.length < 200; k++) if (list[k].stub && !busy.has(list[k].scene_id) && !ids.includes(list[k].scene_id)) ids.push(list[k].scene_id);
  ids.forEach((id) => busy.add(id));
  try {
    const d = await apiSoon("/api/highlights/items?ids=" + encodeURIComponent(ids.join(",")));
    const by = new Map(d.items.map((x) => [x.scene_id, x]));
    list.forEach((x, k) => { if (x.stub && by.has(x.scene_id)) list[k] = { ...by.get(x.scene_id), hl_start: x.hl_start, hl_at: x.hl_at }; });
  } catch { /* the next look tries again */ }
  finally { ids.forEach((id) => busy.delete(id)); }
}
async function hlScene(r) {
  if (!hlShowing()) return;
  hlRails(true);
  if (rv.items.slice(rv.i + 1, rv.i + 31).some((x) => x.stub)) hlEnsure(rv.i + 1).then(hlUpNext);
  hlUpNext();
  if (hl.facetsFor === r.scene_id) return;
  hl.facetsFor = r.scene_id;
  const chips = { quick: [], slow: [] };
  const draw = () => {
    const all = [...chips.quick, ...chips.slow];
    hlFill(chips.quick, all, HL_QUICK); hlFill(chips.slow, all, HL_SLOW);
    document.querySelectorAll("#review .hl-tile[data-k]").forEach((t) => { t._chip = all[+t.dataset.k]; });
    hlMomentTile();
    const click = (e) => {
      const j = e.target.closest("[data-j]"); if (j) { rv.i = +j.dataset.j; renderReview(); return; }
      const b = e.target.closest("[data-k]"); if (b) hlPivot(all[+b.dataset.k], r, e.shiftKey);
    };
    $("#hl-left").onclick = click; $("#hl-right").onclick = click;
  };
  HL_QUICK.concat(HL_SLOW).forEach((k) => { const s = document.getElementById("hl-sec-" + k); if (s) s.hidden = true; });
  $("#hl-left").onclick = $("#hl-right").onclick = (e) => {
    const j = e.target.closest("[data-j]"); if (j) { rv.i = +j.dataset.j; renderReview(); }
  };
  const quick = (tries) => hlFacets(r.scene_id, "quick")
    .then((d) => { if (hl.facetsFor === r.scene_id) { chips.quick = d.chips; draw(); } })
    .catch(() => { if (tries > 0 && hl.facetsFor === r.scene_id) setTimeout(() => { if (hl.facetsFor === r.scene_id) quick(tries - 1); }, 3000); });
  quick(3);                                              // "busy" (Peaks is loaded): ask again shortly
  const slow = async (tries) => {
    const key = `${hlTierParam()}|${r.scene_id}|slow`;
    let d;
    try { d = await hlFacets(r.scene_id, "slow"); }
    catch { if (tries > 0) setTimeout(() => { if (hl.facetsFor === r.scene_id) slow(tries - 1); }, 4000); return; }
    if (hl.facetsFor !== r.scene_id) return;
    chips.slow = d.chips; draw();
    if (d.pending && tries > 0 && !document.hidden) {          // still being worked out: ask again shortly
      hl.facetCache.delete(key);
      setTimeout(() => { if (hl.facetsFor === r.scene_id) slow(tries - 1); }, 4000);
    }
  };
  slow(8);
  const nx = rv.items[rv.i + 1];                         // the next scene's, ready before you get there
  if (nx) { hlFacets(nx.scene_id, "quick").catch(() => {}); hlFacets(nx.scene_id, "slow").catch(() => {}); }
}
async function hlPivot(c, r, narrow = false) {
  const v = $("#rv-v");
  const q = { kind: c.kind, tiers: hlTierParam(), scene_id: r.scene_id, ...(c.value != null ? { value: c.value } : {}) };
  if (c.kind === "moment") q.t = hlMomentT(c, v.currentTime || 0).toFixed(2);   // the playhead's nearest frame (start=0: the clock is the scene's)
  const tile = document.querySelector(`#review .hl-tile[data-k]`) && [...document.querySelectorAll("#review .hl-tile[data-k]")].find((t) => t._chip === c);
  tile?.classList.add("busy");
  const slow = setTimeout(() => toast(c.kind === "moment" ? `Finding moments like ${fmt(+q.t || 0)}…` : `Finding “${c.label}”…`), 350);
  let d;
  try { d = await api("/api/highlights/pivot?" + new URLSearchParams(q)); }
  catch (e) { return toast(e.message, true); }
  finally { clearTimeout(slow); tile?.classList.remove("busy"); }
  if (!hlShowing() || rv.source !== "highlights") return;            // you've moved on meanwhile
  let items = d.items, label = c.kind === "moment" ? "Like that moment" : c.label;
  if (narrow) {                                          // shift-click: the list you're on, narrowed by this pivot
    const got = new Map(d.items.map((x) => [x.scene_id, x]));
    items = rv.items.filter((x) => got.has(x.scene_id)).map((x) => ({ ...x, hl_start: got.get(x.scene_id).hl_start ?? x.hl_start }));
    if (r && got.size && !items.some((x) => x.scene_id === r.scene_id) && rv.items.some((x) => x.scene_id === r.scene_id)) { /* this scene isn't in it */ }
    label = `${rv.label} + ${label}`;
  }
  if (!items.length) return toast(narrow ? "Nothing in this list matches that too" : "Nothing in your highlights for that pivot");
  hl.stack.push({ items: rv.items, i: rv.i, label: rv.label });
  if (hl.stack.length > 30) hl.stack.shift();
  Object.assign(rv, { items, i: 0, label });
  hl.facetsFor = null; hlRender(); renderReview();
}
// "More like this moment" follows the playhead: its picture and time are the nearest
// sampled frame to where you are — refreshed on a seek or pause, and every few seconds
// while playing (snapped to frames Peaks already has, so no new decoding)
function hlMomentT(c, t) {
  const step = +c.step || 0, t0 = +c.t0 || 0;
  return step > 0 ? Math.max(t0, t0 + Math.round((t - t0) / step) * step) : t;
}
function hlMomentTile() {
  if (rv.source !== "highlights") return;
  const tile = document.querySelector("#review.hl .hl-tile.k-moment"); if (!tile) return;
  const c = tile._chip; if (!c || !c.frame_key) return;
  const t = hlMomentT(c, $("#rv-v").currentTime || 0);
  if (tile.dataset.t === String(t)) return;
  tile.dataset.t = String(t);
  const img = tile.querySelector("img");
  const src = `/api/frame?key=${encodeURIComponent(c.frame_key)}&t=${t}`;
  if (img) img.src = src; else tile.querySelector(".hl-pic")?.insertAdjacentHTML("afterbegin", `<img src="${src}" alt="" />`);
  const nm = tile.querySelector(".hl-nm"); if (nm) nm.textContent = `More like this moment · ${fmt(t)}`;
}
(() => {
  const v = $("#rv-v"); if (!v) return;
  let last = 0;
  v.addEventListener("seeked", hlMomentTile);
  v.addEventListener("pause", hlMomentTile);
  v.addEventListener("timeupdate", () => { if (Date.now() - last > 6000) { last = Date.now(); hlMomentTile(); } });
})();
document.addEventListener("keydown", (e) => {          // Backspace: back out of a pivot
  if (e.key !== "Backspace" || rv.source !== "highlights" || !$("#review")?.classList.contains("active")) return;
  if (e.target.closest?.("input, textarea, select, [contenteditable]")) return;
  if (hl.stack.length) { e.preventDefault(); hlBack(); }
});
// leaving Highlights: drop its pictures still on the way, so the next page's requests
// aren't queued behind them (a browser opens only a few connections to one server)
function hlCancelPictures() {
  const rails = document.querySelectorAll("#hl-left img, #hl-right img");
  if (!rails.length) return;
  rails.forEach((im) => { if (!im.complete) im.removeAttribute("src"); });
  document.querySelectorAll("#review video.hl-prev").forEach((v) => { v.pause(); v.removeAttribute("src"); v.load(); v.remove(); });
  hl.facetsFor = null;                                    // back on Highlights, the rails are drawn afresh
}
// hover a tile: a few silent seconds of where it leads
(() => {
  let timer = 0, cur = null;
  const stop = () => {
    clearTimeout(timer);
    if (cur) {
      // close its connection to Stash, not just hide it — a removed <video> keeps
      // downloading, and a handful of them used up the browser's connections to
      // Stash, so the main player couldn't load its next video
      cur.querySelectorAll("video.hl-prev").forEach((v) => { v.pause(); v.removeAttribute("src"); v.load(); v.remove(); });
      cur = null;
    }
  };
  document.addEventListener("pointerover", (e) => {
    const t = e.target.closest?.("#review.hl .hl-tile[data-preview]");
    if (t === cur) return;
    stop(); if (!t || e.pointerType === "touch") return;
    cur = t;
    timer = setTimeout(() => {
      const pic = t.querySelector(".hl-pic"); if (!pic || t !== cur) return;
      const v = document.createElement("video");
      v.className = "hl-prev"; v.muted = true; v.playsInline = true; v.loop = true; v.src = t.dataset.preview;
      v.onloadedmetadata = () => { try { v.currentTime = (v.duration || 0) * 0.35; } catch {} v.play().catch(() => {}); };
      pic.append(v);
    }, 350);
  });
  document.addEventListener("pointerout", (e) => {
    if (cur && !cur.contains(e.relatedTarget)) stop();
  });
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
})();
// full screen in Highlights: the player fills the screen, and the rails slide in at its edges
function hlFullscreen() {
  const st = $("#review .hl-stage");
  if (document.fullscreenElement) { document.exitFullscreen().catch(() => {}); return true; }
  if (rv.source !== "highlights" || !st) return false;
  st.requestFullscreen?.().catch(() => {});
  return true;
}
document.addEventListener("mousemove", (e) => {
  const st = document.fullscreenElement;
  if (!st || !st.classList.contains("hl-stage")) return;
  const edge = Math.max(90, innerWidth * 0.06);
  const inL = $("#hl-left").matches(":hover"), inR = $("#hl-right").matches(":hover");
  st.classList.toggle("show-l", e.clientX < edge || inL);
  st.classList.toggle("show-r", e.clientX > innerWidth - edge || inR);
});

// the picks of a scene, fetched once (the next scene's ahead of time); thumbnails preloaded
const rvPickCache = new Map();              // sid -> {p: Promise, list: [...] | null}
function rvPicksGet(sid) {
  let e = rvPickCache.get(sid);
  if (!e) {
    e = { list: null };
    e.p = apiSoon(`/api/scene/${encodeURIComponent(sid)}/picks`).then((ps) => {
      e.list = ps;
      for (const p of [...ps].sort((a, b) => (+b.score || 0) - (+a.score || 0)).slice(0, 3)) if (p.thumb) lanePrefetch(p.thumb);
      return ps;
    }).catch((err) => { rvPickCache.delete(sid); throw err; });
    rvPickCache.set(sid, e);
    if (rvPickCache.size > 40) rvPickCache.delete(rvPickCache.keys().next().value);
  }
  return e.p;
}
function rvPicksApply(v, r, picks) {
  const dur = r.duration || 1;
  if (r.hl_at && rv.source === "highlights") picks = r.hl_at.map((t) => ({ t }));      // a recipe: the moments that match it
  const list = picks.map((p) => ({ ...p, at: p.start != null ? +p.start : +p.t }));   // where ←/→ and a click land
  const was = rv.best?.[rv.m]; rv.best = [...list].sort((a, b) => !!a.answered - !!b.answered || (+b.score || 0) - (+a.score || 0)).map((p) => p.at).filter((t, i, L) => L.indexOf(t) === i);
  const here = rv.touched ? was ?? v.currentTime : rv.start ?? 0; rv.m = rv.best.findIndex((t) => Math.abs(t - here) < 2);
  rv.peaks = [...new Set(list.map((p) => p.at))].sort((a, b) => a - b);
  $("#rv-nopeaks").hidden = rv.peaks.length > 0;
  $("#rv-scrub").innerHTML = `<div class="rv-track"><i id="rv-prog"></i></div>` +
    list.map((p, i) => `<span class="pk${p.answered ? " done" : ""}" style="left:calc(16px + (100% - 32px) * ${(p.t / dur).toFixed(4)})" data-pi="${i}" data-t="${p.t}" data-at="${p.at}" title="${fmt(p.t)}"></span>`).join("");
  for (const x of document.querySelectorAll(".rv-player .pick-chip, #rvp-pick .pick-chip")) x.remove();
  if (list.some((p) => p.score != null)) pickSetup(v, r.scene_id, list, rvPocket() ? $("#rvp-pick") : $("#rv-v").parentElement, $("#rv-scrub"));
  else pickW.delete(v);
  rvMomentLabel();
}
// where a scene starts: its best pick you haven't answered (else its best), at the
// start of the span when it's one — so the first thing you see is a tick, with its question
function rvBestStart(list) {
  if (!list || !list.length) return 0;
  const open = list.filter((p) => !p.answered);
  const best = (open.length ? open : list).reduce((a, b) => ((+b.score || 0) > (+a.score || 0) ? b : a));
  return Math.max(0, best.start != null ? +best.start : +best.t);
}
function rvJump(dir) {
  rv.touched = true;
  const v = $("#rv-v"), t = v.currentTime;
  if (!rv.peaks.length) { v.currentTime = Math.max(0, t + 30 * dir); rvLanded(v.currentTime); return; }   // not embedded yet
  const next = dir > 0 ? rv.peaks.find((p) => p > t + 1) : [...rv.peaks].reverse().find((p) => p < t - 1);
  if (next != null) { v.currentTime = next; rvLanded(next); }
}
// Implicit taste signal: after YOU seek somewhere, watching on for 6 s tells
// Peaks that moment mattered — sent once as a soft "engage" (never a 👍, and
// dropped again if you reject the scene).
const rvEngage = { sid: null, t: null, sent: new Set() };
function rvLanded(t) {
  const r = rv.items[rv.i]; if (!r) return;
  rvEngage.sid = r.scene_id; rvEngage.t = t;
}
function rvEngageTick(v) {
  if (rvEngage.t == null || v.paused || v.dataset.sid !== rvEngage.sid) return;
  const d = v.currentTime - rvEngage.t;
  if (d < 0 || d > 60) { rvEngage.t = null; return; }       // they moved on
  if (d < 6) return;
  const t = rvEngage.t + 1, sig = `${rvEngage.sid}@${Math.round(t / 10)}`;
  rvEngage.t = null;
  if (rvEngage.sent.has(sig)) return;
  rvEngage.sent.add(sig);
  api(`/api/taste/engage?${new URLSearchParams({ scene_id: rvEngage.sid, t: t.toFixed(2) })}`, { method: "POST" }).catch(() => {});
}
$("#rv-grades")?.addEventListener("click", (e) => { const b = e.target.closest("[data-g]"); if (b) rvGrade(b.dataset.g); });
// touch: swipe sideways on a video for the next / previous one, double-tap a half
// to jump 10 s back or on (the taps' own play/pause clicks cancel each other out)
function videoGestures(v, { onSwipe }) {
  if (!v) return;
  let x0 = 0, y0 = 0, t0 = 0, lastTap = 0, lastSide = 0;
  v.addEventListener("touchstart", (e) => {
    const t = e.changedTouches[0]; x0 = t.clientX; y0 = t.clientY; t0 = Date.now();
  }, { passive: true });
  v.addEventListener("touchend", (e) => {
    const t = e.changedTouches[0], dx = t.clientX - x0, dy = t.clientY - y0;
    if (Math.abs(dx) > 60 && Math.abs(dy) < 50 && Date.now() - t0 < 600) { onSwipe(dx < 0 ? 1 : -1); lastTap = 0; return; }
    if (Math.abs(dx) > 12 || Math.abs(dy) > 12) return;
    const r = v.getBoundingClientRect(), side = t.clientX < r.left + r.width / 2 ? -1 : 1, now = Date.now();
    if (now - lastTap < 300 && side === lastSide && v.duration) {
      v.currentTime = Math.max(0, Math.min(v.duration - 0.2, v.currentTime + side * 10));
      toast(side < 0 ? "⟲ 10 s" : "10 s ⟳");
      lastTap = 0;
    } else { lastTap = now; lastSide = side; }
  }, { passive: true });
}
videoGestures($("#rv-v"), { onSwipe: (d) => rvMove(d) });
videoGestures($("#viewer-v"), { onSwipe: (d) => (d > 0 ? nextViewer() : prevViewer()) });
$("#rv-queue")?.addEventListener("click", (e) => { const q = e.target.closest("[data-j]"); if (q) { rv.i = +q.dataset.j; renderReview(); } });
// the whole bottom band of the player — the bar and everything below it — seeks
// (click or drag); only clicks above it play/pause
function rvSeekTo(e) {
  rv.touched = true;
  const v = $("#rv-v"), r = rv.items[rv.i]; if (!r) return;
  const pk = e.type === "pointerdown" ? e.target.closest(".pk") : null;
  const box = $("#rv-scrub .rv-track").getBoundingClientRect();   // the bar itself, not the band's padding
  const frac = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
  v.currentTime = pk ? +(pk.dataset.at ?? pk.dataset.t) : frac * (v.duration || r.duration || 0);
  const bar = $("#rv-prog"); if (bar) bar.style.width = (100 * frac).toFixed(2) + "%";
}
$("#rv-scrub")?.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  const el = $("#rv-scrub");
  el.setPointerCapture(e.pointerId); el.classList.add("drag");
  rvSeekTo(e);
  const move = (ev) => rvSeekTo(ev);
  const up = () => { el.classList.remove("drag"); el.removeEventListener("pointermove", move); el.removeEventListener("pointerup", up);
    rvLanded($("#rv-v").currentTime); };
  el.addEventListener("pointermove", move); el.addEventListener("pointerup", up);
});
$("#rv-scrub")?.addEventListener("click", (e) => e.stopPropagation());
$("#rv-v")?.addEventListener("timeupdate", () => {
  const v = $("#rv-v"), bar = $("#rv-prog");
  if (bar && v.duration) bar.style.width = (100 * v.currentTime / v.duration).toFixed(2) + "%";
  rvEngageTick(v);
});
$("#rv-v")?.addEventListener("click", () => { const v = $("#rv-v"); v.paused ? v.play() : v.pause(); });
// the big arrows on top of the player: previous / next scene, with the scene they lead to
function rvNavButtons() {
  const prev = rv.items[rv.i - 1], next = rv.items[rv.i + 1];
  const p = $("#rv-prev"), n = $("#rv-next"); if (!p || !n) return;
  p.disabled = !prev;
  $("#rv-prev-t").textContent = prev ? (prev.title || "…") : "";
  $("#rv-next-t").textContent = next ? (next.title || "…") : (rv.source === "highlights" ? "end of this list" : "");
  p.title = prev ? `Previous scene (K): ${prev.title || ""}` : "This is the first scene";
  n.title = next ? `Next scene (J): ${next.title || ""}` : "Next scene (J)";
}
$("#rv-prev")?.addEventListener("click", (e) => { e.stopPropagation(); rvMove(-1); });
$("#rv-next")?.addEventListener("click", (e) => { e.stopPropagation(); rvMove(1); });
// volume: a mute button + slider, remembered per browser (starts muted so the
// first scene can autoplay; any change here is a user gesture that unlocks sound)
const rvAudio = (() => {
  try { return JSON.parse(localStorage.getItem("peaks_rv_audio")) || { vol: 0.8, muted: true }; }
  catch { return { vol: 0.8, muted: true }; }
})();
function rvApplyAudio(save = true) {
  const v = $("#rv-v"); if (!v) return;
  v.volume = rvAudio.vol; v.muted = rvAudio.muted || rvAudio.vol === 0;
  const b = $("#rv-mute"); if (b) b.textContent = v.muted ? "🔇" : rvAudio.vol < 0.5 ? "🔉" : "🔊";
  const r = $("#rv-volume"); if (r) r.value = v.muted ? 0 : rvAudio.vol;
  const pm = $("#rvp-mute"), pv = $("#rvp-vol"), x = v.muted ? 0 : rvAudio.vol;
  if (pm) { pm.textContent = v.muted ? "🔇" : x < 0.5 ? "🔉" : "🔊"; pm.setAttribute("aria-pressed", v.muted); pv.value = x; pv.style.setProperty("--at", `${100 * x}%`); }
  if (save) { try { localStorage.setItem("peaks_rv_audio", JSON.stringify(rvAudio)); } catch { /* ignore */ } }
}
// down to nothing is a mute: the button brings back what it was before the drag (`o.vol`)
function audioTo(o, x) {
  x = Math.round(100 * Math.min(1, Math.max(0, x))) / 100;
  o.vol ??= rvAudio.vol; rvAudio.muted = !x; rvAudio.vol = x || o.vol || 0.8; rvApplyAudio();
}
function rvToggleMute() {
  if (rvAudio.muted && rvAudio.vol === 0) rvAudio.vol = 0.8;
  rvAudio.muted = !rvAudio.muted; rvApplyAudio();
}
$("#rv-mute")?.addEventListener("click", rvToggleMute);
$("#rv-volume")?.addEventListener("input", (e) => {
  rvAudio.vol = +e.target.value; rvAudio.muted = rvAudio.vol === 0; rvApplyAudio();
});
rvApplyAudio(false);
$("#rv-exit")?.addEventListener("click", rvExit);
function rvFullscreen() {
  if (hlFullscreen()) return;
  const box = $(".rv-player");
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  else if (box?.requestFullscreen) box.requestFullscreen().catch(() => {}); else $("#rv-v").webkitEnterFullscreen?.();      // (an iPhone only does the video itself)
}
async function rvUndo() {
  await gradesSaved();
  const sid = gradeUndo.length ? gradeUndo[gradeUndo.length - 1].sid : null, fresh = await undoGrade();
  if (!fresh || fresh.bulk) return;
  rv.graded.delete(sid);
  const i = rv.items.findIndex((x) => x.scene_id === sid);
  if (i >= 0) { rv.items[i] = { ...rv.items[i], ...fresh }; rv.i = i; }
  renderReview();
}
// --- Review on a phone: the Vault's player. One screen, the grades under your thumb, the rest behind More ------
function rvMomentLabel() {
  const b = $("#rvp-acts [data-rvp-moment]"); if (!b) return;
  const n = (rv.best || []).length;
  b.innerHTML = n ? `Next moment <small>${rv.m >= 0 ? `${rv.m + 1} of ${n}` : n}</small>` : "On 30 s"; b.disabled = n === 1 && rv.m === 0;
}
function rvMoment() {                                        // best first, then the next best
  const v = $("#rv-v"), L = rv.best || []; if (!L.length) return rvJump(1);
  rv.touched = true; rv.m = (rv.m + 1) % L.length;
  v.currentTime = L[rv.m]; rvLanded(L[rv.m]); v.play().catch(() => {}); rvMomentLabel();
}
function rvUndoShow() { const b = $("#rvp-undo"), u = gradeUndo[gradeUndo.length - 1]; if (b) b.hidden = !(rv.saving || (u?.sid && rv.graded.has(u.sid))); }
function rvPocketDraw() {
  const r = rv.items[rv.i]; if (!r || r.stub || !rvPocket()) return;
  const q = r.quality || {}, pic = r.picture?.score, name = r.title || "Scene " + r.scene_id;
  if (rvPocketDraw.sid !== r.scene_id) { rvPocketDraw.sid = r.scene_id; rv.came = performance.now(); $("#rvp-title").classList.remove("full"); rvMoreClose(); }
  $("#rvp-list b").textContent = rv.label;
  $("#rvp-n").textContent = `${rv.i + 1} of ${(rv.source === "catalogue" ? rv.items.length + Math.max(0, (cat.total || 0) - catNextOffset()) : rv.items.length).toLocaleString()}`;
  const file = [q.res || (q.w ? `${q.w}×${q.h}` : ""), r.size ? fmtBytes(+r.size) : "", r.vr ? "VR, left eye" : `Picture ${pic != null ? Math.round(pic) : "–"}`].filter(Boolean).map((x) => `<b>${esc(x)}</b>`).join("<i>·</i>");
  document.querySelectorAll("#rv .rvp-file").forEach((el) => { el.innerHTML = file; });
  $("#rvp-title").textContent = name;
  $("#rvp-sub").textContent = [r.performers.slice(0, 3).join(", "), r.studio, r.date].filter(Boolean).join(" · ");
  const cur = r.tier === "rejected" ? "reject" : r.tier, sug = r.suggest ? r.suggest.grade : r.pred ? r.pred.tier : null;
  $("#rvp-acts").innerHTML = `<button class="btn wide" data-rvp-moment></button>`
    + RV_GRADES.filter(([g]) => !r.vr || VR_GRADE_OK.has(g)).map(([g]) => `<button class="btn g-${g} ${g === cur ? "cur" : ""} ${g === sug ? "sug" : ""}" data-rvp-g="${g}" ${g === sug ? 'aria-description="Peaks suggests this"' : ""}>${g === "reject" ? "Reject" : esc(gradeName(g))}</button>`).join("")
    + `<button class="btn" data-rvp-skip>Skip</button>` + (rvKeepable(r) ? `<button class="btn" data-rvp-keep>Keep as ${esc(gradeName(cur))}</button>` : "");
  $("#rvp-acts").dataset.n = $("#rvp-acts").children.length - 1;
  $("#rvp-prev").disabled = !rv.i; $("#rvp-nl").classList.toggle("cur", !!r.no_learn);
  $("#rvp-d").textContent = r.duration ? fmt(r.duration) : "";
  rvMomentLabel(); rvUndoShow(); rvPocketPP();
  document.body.style.setProperty("--rvp-top", `${Math.round($("#rv .rv-player").getBoundingClientRect().top + 8)}px`);      // messages go over the video, under the file's line
}
function rvPocketPP() { const v = $("#rv-v"); $("#rvp-pp").hidden = !v.paused; }
for (const ev of ["play", "pause", "loadstart"]) $("#rv-v")?.addEventListener(ev, rvPocketPP);
$("#rv-v")?.addEventListener("timeupdate", () => { if (rvPlace.pocket) $("#rvp-t").textContent = fmt($("#rv-v").currentTime); });
$("#rvp-acts")?.addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  if (b.matches("[data-rvp-moment]")) return rvMoment();
  if (performance.now() - (rv.came || 0) < 400) return;      // a second tap meant for the scene before
  if (b.dataset.rvpG) rvGrade(b.dataset.rvpG); else if (b.matches("[data-rvp-skip]")) rvMove(1); else rvKeep();
});
$("#rvp-back")?.addEventListener("click", rvExit);
$("#rvp-list")?.addEventListener("click", rvListMenu);
$("#rvp-undo")?.addEventListener("click", async () => { const b = $("#rvp-undo"); if (b.disabled) return; b.disabled = true; try { await rvUndo(); } finally { b.disabled = false; rvUndoShow(); } });
$("#rvp-title")?.addEventListener("click", () => $("#rvp-title").classList.toggle("full"));
$("#rvp-full")?.addEventListener("click", rvFullscreen);
$("#rvp-mute")?.addEventListener("click", rvToggleMute);
$("#rvp-vol")?.addEventListener("input", (e) => audioTo(rv, +e.target.value));
$("#rvp-vol")?.addEventListener("change", () => { delete rv.vol; });
// More: a sheet over the page; the video plays on behind it. The phone's back button closes it
function rvMoreOpen() {
  const d = $("#rvp-more"); if (d.open) return;
  d.showModal(); d.scrollTop = 0; d.querySelector("#rvp-close").focus({ preventScroll: true });
  if (!("CloseWatcher" in window)) history.pushState({ rvMore: 1 }, "", location.hash);      // (elsewhere the browser closes it itself)
}
function rvMoreClose(left = false) { const d = $("#rvp-more"); if (!d?.open) return; d.close(); if (!left && history.state?.rvMore) history.back(); }
$("#rvp-open")?.addEventListener("click", rvMoreOpen);
$("#rvp-close")?.addEventListener("click", () => rvMoreClose());
$("#rvp-prev")?.addEventListener("click", () => { rvMoreClose(); rvMove(-1); });
$("#rvp-nl")?.addEventListener("click", () => { rvMoreClose(); rvGrade(NO_LEARN); });
$("#rvp-more")?.addEventListener("cancel", (e) => { if (history.state?.rvMore) { e.preventDefault(); rvMoreClose(); } });
$("#rvp-more")?.addEventListener("click", (e) => {            // outside it, or onto something that opens over the player
  if (e.target === e.currentTarget || e.target.closest(".cxm-open, .cxl-b, .cxl-hid [data-h], .cxl-r, .pick-chip a, .pick-chip img")) rvMoreClose();
}, true);
window.addEventListener("popstate", (e) => { if (!$("#rvp-more")?.open) return; e.stopImmediatePropagation(); $("#rvp-more").close(); });
$("#rv-full")?.addEventListener("click", rvFullscreen);
rvPlace();
document.addEventListener("keydown", (e) => {
  if (!$("#review")?.classList.contains("active") || !$("#viewer").hidden || !$("#cmdk").hidden || document.querySelector("dialog[open]")) return;
  if (e.target.closest("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase(), v = $("#rv-v");
  if (gradeKey(k)) { e.preventDefault(); rvGrade(RV_GRADES[+k - 1][0]); }
  else if (k === "n") { e.preventDefault(); rvGrade(NO_LEARN); }
  else if (k === "0") { e.preventDefault(); rvKeep(); }
  else if (k === "j") { e.preventDefault(); rvMove(1); }
  else if (k === "k") { e.preventDefault(); rvMove(-1); }
  else if (k === "arrowright") { e.preventDefault(); rvJump(1); }
  else if (k === "arrowleft") { e.preventDefault(); rvJump(-1); }
  else if (k === " ") { e.preventDefault(); v.paused ? v.play() : v.pause(); }
  else if (k === "m") { e.preventDefault(); rvToggleMute(); toast(v.muted ? "🔇 muted" : "🔊 sound on"); }
  else if (k === "z") {
    e.preventDefault();
    rvUndo();
  }
  else if (k === "a" && rv.source === "highlights") { e.preventDefault(); hlAutoSet(!hlAuto.on); toast(hlAuto.on ? "▶ Auto on — each scene's best moment, then the next" : "Auto off"); }
  else if (k === "f") { e.preventDefault(); rvFullscreen(); }
  else if (k === "escape") {
    e.preventDefault();
    if (document.fullscreenElement) { document.exitFullscreen().catch(() => {}); return; }
    rvExit();
  }
});

// --- Settings → Ingest: what Stash generates when Peaks scans ---------------------
// Rows in Stash's own order and wording; "animated image previews" is a sub-option
// of previews, and video phashes are locked on (duplicates need them).
const SCAN_ROWS = [
  ["scanGenerateCovers", "Generate scene covers"],
  ["scanGeneratePreviews", "Generate previews"],
  ["scanGenerateImagePreviews", "Generate animated image previews", "sub"],
  ["scanGenerateSprites", "Generate scrubber sprites"],
  ["scanGeneratePhashes", "Generate video perceptual hashes", "lock"],
  ["scanGenerateThumbnails", "Generate thumbnails for images"],
  ["scanGenerateImagePhashes", "Generate image perceptual hashes"],
  ["scanGenerateClipPreviews", "Generate previews for image clips"],
  ["rescan", "Rescan files"],
];
let scanOpts = {};
function renderScanToggles() {
  const box = $("#ingest-scan"); if (!box) return;
  box.innerHTML = SCAN_ROWS.map(([k, label, kind]) => {
    const off = (kind === "sub" && !scanOpts.scanGeneratePreviews) || kind === "lock";
    return `<label class="tog-row ${kind === "sub" ? "sub" : ""} ${off ? "off" : ""}">
      <span>${esc(label)}${kind === "lock" ? ' <span class="faint small">· needed for duplicates</span>' : ""}</span>
      <input type="checkbox" class="switch" data-k="${k}" ${scanOpts[k] ? "checked" : ""} ${off ? "disabled" : ""} /></label>`;
  }).join("");
  const on = SCAN_ROWS.filter(([k]) => scanOpts[k]).map(([, l]) => l.replace(/^Generate /, "").replace("video perceptual hashes", "video phashes"));
  const cap = $('#ingest-steps [data-st="scan"] span');
  if (cap) cap.textContent = on.join(" + ") || "nothing extra";
}
async function loadScanOptions() {
  try { scanOpts = (await api("/api/ingest/scan-options")).options; renderScanToggles(); } catch {}
}
$("#ingest-scan")?.addEventListener("change", (e) => {
  const k = e.target.dataset.k; if (!k) return;
  scanOpts[k] = e.target.checked;
  if (k === "scanGeneratePreviews" && !e.target.checked) scanOpts.scanGenerateImagePreviews = false;
  renderScanToggles();
});
$("#btn-ingest-scan-save")?.addEventListener("click", async () => {
  try {
    scanOpts = (await api("/api/ingest/scan-options", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ options: scanOpts }) })).options;
    renderScanToggles();
    $("#ingest-scan-status").textContent = "saved";
    setTimeout(() => { $("#ingest-scan-status").textContent = ""; }, 1500);
  } catch (e) { toast(e.message, true); }
});
loadScanOptions();

// --- Performer review: pick her, read her repertoire, then her scenes best first --------
const pr = { active: null, brief: null, next: null };      // active: {pid, name, total, changes: {sid: {from, to, size}}}
const PR_TIERS = ["merveilleuse", "legendaire", "exceptionnelle", "anomaly", "unreviewed"];
const PR_COLOR = { legendaire: "var(--leg)", exceptionnelle: "var(--exc)", merveilleuse: "var(--mer)",
  anomaly: "var(--ano)", unreviewed: "var(--unr)", rejected: "var(--rej)" };
const prPhoto = (p) => p.photo ? `<img data-lsrc="/api/performer/${encodeURIComponent(p.id)}/photo?v=${p.photo}" alt="" />`
  : `<div class="pr-photo-ph"></div>`;
function prTierBar(tiers) {
  const n = PR_TIERS.reduce((a, t) => a + (tiers[t] || 0), 0) || 1;
  return `<div class="pr-tiers" title="${esc(PR_TIERS.filter((t) => tiers[t]).map((t) => `${TIER_NAMES[t]} ${tiers[t]}`).join(" · "))}">`
    + PR_TIERS.filter((t) => tiers[t]).map((t) => `<i style="width:${100 * tiers[t] / n}%;background:${PR_COLOR[t]}"></i>`).join("") + "</div>";
}
const prWhen = (d) => d == null ? "never reviewed" : d === 0 ? "reviewed today" : `reviewed ${d < 60 ? d + " days" : Math.round(d / 30) + " months"} ago`;
async function openPerfReview() {
  $("#pr-brief").hidden = true; $("#pr-pick").hidden = false;
  const res = $("#pr-resume");
  if (prInPlay() && rv.i < rv.items.length) {
    res.hidden = false;
    res.innerHTML = `<span>In progress: <b>${esc(pr.active.name)}</b> · ${rv.i + 1} of ${rv.items.length}</span>
      <button class="btn pri sm" id="pr-resume-go">▶ Resume</button><button class="btn sm ghost" id="pr-resume-drop">Drop it</button>`;
    $("#pr-resume-go").onclick = () => go("review");
    $("#pr-resume-drop").onclick = () => { pr.active = null; res.hidden = true; };
  } else res.hidden = true;
  prSearch();
}
async function prSearch() {
  const q = $("#pr-q").value.trim();
  let d;
  try { d = await api("/api/perf-review?" + new URLSearchParams(q ? { q, limit: 80 } : { limit: 80 })); }
  catch (e) { $("#pr-list").innerHTML = `<p class="warn">${esc(e.message)}</p>`; return; }
  $("#pr-list").innerHTML = d.performers.length ? d.performers.map((p) => `<div class="pr-row" data-pid="${esc(p.id)}">
      ${prPhoto(p)}<div class="nm"><b>${esc(p.name)}</b><span>${esc(p.aliases.slice(0, 3).join(", "))}</span></div>
      ${prTierBar(p.tiers)}<span class="dim small">${plural(p.scenes, "scene")} · ${prWhen(p.reviewed_days)}</span></div>`).join("")
    + (d.total > d.performers.length ? `<p class="faint small">…${(d.total - d.performers.length).toLocaleString()} more — keep typing</p>` : "")
    : `<p class="dim">No performer matches “${esc(q)}”.</p>`;
}
$("#pr-q")?.addEventListener("input", () => { clearTimeout(prSearch.t); prSearch.t = setTimeout(prSearch, 180); });
$("#pr-list")?.addEventListener("click", (e) => { const row = e.target.closest("[data-pid]"); if (row) prBrief(row.dataset.pid); });
// the next random pick is fetched while you read this one, so 🎲 shows it at once
// (two GETs; a pick older than two minutes is fetched afresh instead)
function prPrefetch() {
  if (document.hidden) { pr.next = null; return; }
  const cur = pr.brief && pr.brief.id;
  const p = api("/api/perf-review/random" + (cur ? "?exclude=" + encodeURIComponent(cur) : ""))
    .then((x) => api("/api/perf-review/" + encodeURIComponent(x.id)));
  p.catch(() => {});
  pr.next = { p, at: Date.now() };
}
document.addEventListener("visibilitychange", () => { if (document.hidden) pr.next = null; });
async function prRandom() {
  const n = pr.next; pr.next = null;
  if (n && Date.now() - n.at < 120000) {
    try {
      const b = await n.p;
      if (!pr.brief || b.id !== pr.brief.id) { await prBrief(b.id, b); prPrefetch(); return; }
    } catch { /* fetch it now instead */ }
  }
  try {
    const p = await api("/api/perf-review/random" + (pr.brief ? "?exclude=" + encodeURIComponent(pr.brief.id) : ""));
    await prBrief(p.id);
    prPrefetch();
  } catch (e) { toast(e.message, true); }
}
$("#pr-random")?.addEventListener("click", prRandom);
async function prBrief(pid, pre = null) {
  let b = pre;
  if (!b) try { b = await api("/api/perf-review/" + encodeURIComponent(pid)); } catch (e) { return toast(e.message, true); }
  pr.brief = b;
  if (!$("#perfreview").classList.contains("active")) showView("perfreview");
  $("#pr-pick").hidden = true; $("#pr-resume").hidden = true;
  const rp = b.repertoire, rec = b.record, t = b.taste, o = b.open, f = b.footprint, lr = b.last_review;
  const years = rp.first ? (rp.first.slice(0, 4) === (rp.latest || "").slice(0, 4) ? rp.first.slice(0, 4) : `${rp.first.slice(0, 4)}–${(rp.latest || "").slice(0, 4)}`) : "";
  const shape = b.shape.map((x) => `<span>${esc(TIER_NAMES[x.tier] || x.tier)}</span>
      <div class="bar" title="${x.pct}% of her scenes · ${x.lib_pct}% of your library"><i style="width:${x.pct}%;background:${PR_COLOR[x.tier]}"></i><b style="left:${x.lib_pct}%"></b></div>
      <span>${x.n} · ${x.pct}% <span class="faint">vs ${x.lib_pct}%</span></span>`).join("");
  const openBits = [["unreviewed", "unreviewed"], ["promote", "promotion candidates"], ["second", "second-look"],
    ["trim", "trim suggestions"], ["reject", "suggested rejects"]].filter(([k]) => o[k]).map(([k, w]) => `<b>${o[k]}</b> ${w}`);
  $("#pr-brief").hidden = false;
  $("#pr-brief").innerHTML = `
    <div class="pr-brief-head">${prPhoto(b)}<div>
      <h2>${esc(b.name)}${b.fav ? " <span title=\"Favourite in Stash\">★</span>" : ""}</h2>
      <div class="dim">${esc(b.aliases.join(" · "))}</div>
      <div class="pr-big" style="margin-top:8px">${plural(rp.scenes, "scene")} in Peaks</div>
      <div class="dim small">${years ? esc(years) + " · " : ""}${rp.newest_added ? "newest " + esc(rp.newest_added) : ""}${rp.rejected ? ` · ${rp.rejected} rejected set aside` : ""}</div>
    </div></div>
    <div class="pr-grid">
      <div class="panel"><h3>Your verdict so far</h3>${rec ? `<div class="pr-big">${esc(rec.verdict)}</div>
        <div class="dim">you keep ${esc(rec.keep_words || "")} of her scenes · ${esc(rec.top_words || "")} make your top tiers</div>`
        : '<div class="dim">Not enough graded scenes for a verdict yet — this review sets it.</div>'}</div>
      <div class="panel"><h3>Tier shape <span class="faint small">her % · line = your library</span></h3><div class="pr-shape">${shape}</div></div>
      <div class="panel"><h3>Taste</h3>${t.rank ? `<div class="pr-big">${esc(t.rank.word)}</div>` : ""}
        <div class="dim">${plural(t.saves, "saved moment")} across her scenes</div>
        ${t.best ? `<div class="dim small" style="margin-top:6px">Her strongest: <b>${esc(t.best.title || "scene " + t.best.scene_id)}</b> · ${esc(TIER_NAMES[t.best.tier] || t.best.tier)}</div>` : ""}</div>
      <div class="panel"><h3>Open questions</h3>${openBits.length ? `<div>${openBits.join(" · ")}</div>` : '<div class="dim">Nothing pending — every scene is graded and no suggestions are open.</div>'}</div>
      <div class="panel"><h3>Footprint</h3><div class="pr-big">${f.gb.toLocaleString()} GB</div>
        <div class="dim">${f.low_gb ? `${f.low_gb} GB in Unreviewed · ` : ""}4K or better: ${esc(f.hi_res_share)} (${f.hi_res})</div></div>
      <div class="panel"><h3>Last review</h3>${lr ? `<div class="pr-big">${lr.days === 0 ? "today" : lr.days + " days ago"}</div>
        <div class="dim">${lr.seen} seen · ${lr.regraded} re-graded · ${lr.rejected} rejected${lr.times > 1 ? ` · ${lr.times} reviews so far` : ""}</div>`
        : '<div class="dim">First review.</div>'}</div>
      ${rp.studios && rp.studios.length ? `<div class="panel"><h3>Studios</h3><div class="dim">${rp.studios.map((x) => `${esc(x.name)} <b>${x.n}</b>`).join(" · ")}</div></div>` : ""}
    </div>
    <div class="pr-actions">
      <button class="btn pri" id="pr-start">▶ Start review · ${plural(rp.scenes, "scene")}, best first</button>
      <button class="btn" id="pr-board" title="Her best moments on the megaboard">▶ Megaboard</button>
      <button class="btn" id="pr-other">🎲 Someone else</button>
      <button class="btn ghost" id="pr-back">← Back to performers</button></div>`;
  $("#pr-start").onclick = prStart;
  $("#pr-other").onclick = prRandom;
  $("#pr-board").onclick = () => playPerformerBoard(b.id, b.name);
  $("#pr-back").onclick = () => { pr.brief = null; openPerfReview(); };
}
// a performer review is under way only while the Review player is on her list —
// leaving it part-way keeps the Resume offer, but never labels or finishes another list
function prInPlay() { return !!pr.active && rv.source === "catalogue" && rv.prList === pr.active.pid; }
async function prStart() {
  const b = pr.brief; if (!b) return;
  // her scenes, every tier but Rejected, best first — as a Catalogue list the Review player walks
  setDupeMode(false);
  cat.view = ""; cat.isNew = false; cat.performerId = b.id; cat.tier = PR_TIERS.join(",");
  cat.sortTouched = true; cat.sortDir = ""; $("#cat-sort").value = "tier";
  $("#cat-q").value = ""; $("#cat-res").value = ""; $("#cat-mbps").value = "";
  cat.f = CF_EMPTY();
  await openCatalogue();
  if (!cat.items.length) return toast("No scenes to review for " + b.name, true);
  pr.active = { pid: b.id, name: b.name, total: cat.total, changes: {} };
  cat.focus = 0; rv.fromCatalogue = true; rv.fromPerf = b.id; rv.graded = new Set();
  go("review");
}
// what a grade during the review changed (for the summary)
function prNote(r, fresh, grade) {
  if (!prInPlay() || !(r.performer_ids || []).includes(pr.active.pid)) return;
  const prev = pr.active.changes[r.scene_id]?.from ?? r.tier;
  pr.active.changes[r.scene_id] = { from: prev, to: fresh.tier, size: +r.size || 0, reject: grade === "reject" || grade === NO_LEARN };
}
async function prFinish() {
  const a = pr.active; if (!a) return;
  // where each touched scene ended up NOW (an undo puts it back)
  const now = new Map(rv.items.map((x) => [x.scene_id, x.tier]));
  const ch = Object.entries(a.changes).map(([sid, c]) => ({ ...c, to: now.get(sid) ?? c.to }));
  const rejected = ch.filter((c) => c.to === "rejected" && c.from !== "rejected");
  const regraded = ch.filter((c) => c.to !== c.from && c.to !== "rejected");
  const seen = rv.items.length;
  const freed = rejected.reduce((n, c) => n + c.size, 0);
  const summary = { seen, regraded: regraded.length, rejected: rejected.length,
    kept: seen - regraded.length - rejected.length, freed_bytes: freed };
  try { await api(`/api/perf-review/${encodeURIComponent(a.pid)}/done`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(summary) }); } catch {}
  pr.active = null; pr.brief = null; cat.performerId = "";
  rv.i = rv.items.length;
  $("#rv").hidden = true; $("#rv-empty").hidden = false;
  $("#rv-v").removeAttribute("src"); $("#rv-v").load();
  $("#rv-empty").innerHTML = `<h2>${esc(a.name)} — done</h2>
    <p class="pr-sum">${plural(seen, "scene")} reviewed · <b>${summary.regraded}</b> re-graded · <b>${summary.rejected}</b> rejected${freed ? ` (${fmtBytes(freed)} to free)` : ""} · <b>${summary.kept}</b> kept as they were</p>
    <div class="pr-actions"><button class="btn pri" id="pr-next">🎲 Next random performer</button>
      <button class="btn" id="pr-pick-another">Pick another</button>
      <button class="btn ghost" data-go="catalogue">Back to Catalogue</button></div>`;
  $("#pr-next").onclick = async () => { go("perfreview"); await prRandom(); };
  $("#pr-pick-another").onclick = () => go("perfreview");
  loadHistory?.();
}

// --- Seedbox: the seedbox → library pipeline at a glance (read-only) -------------------
const SB_WORD = { green: "GREEN", yellow: "YELLOW", red: "RED" };
let sbTimer = null;
function sbAgo(sec) {
  if (sec == null) return "never";
  const m = Math.round(sec / 60);
  if (m < 1) return "just now";
  if (m < 60) return `${m} min ago`;
  const h = m / 60;
  return h < 48 ? `${h.toFixed(h < 10 ? 1 : 0)} h ago` : `${Math.round(h / 24)} days ago`;
}
function sbWhen(epoch, now) {
  if (!epoch) return '<span class="faint">never</span>';
  return `${esc(new Date(epoch * 1000).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" }))} <span class="faint">· ${sbAgo(now - epoch)}</span>`;
}
const sbNA = (reason) => `<div class="sb-na">Unavailable — ${esc(reason || "unknown reason")}</div>`;
const sbGB = (gb) => gb >= 1000 ? `${(gb / 1000).toFixed(2)} TB` : `${(+gb).toFixed(gb < 10 ? 2 : 1)} GB`;
// what a run accomplished, from runs.log's 4th field
function sbDid(name, n) {
  if (n == null) return `<span class="faint" title="seedbox-${name} doesn't write a count to runs.log's 4th field">count not logged</span>`;
  return `pulled ${plural(n, "file")}`;
}
function sbScript(name, h, now) {
  const state = h.failing ? '<span class="sb-pill red">failing now</span>'
    : h.last_run_ok === false ? '<span class="sb-pill yellow">last run failed</span>'
    : h.last_ok ? '<span class="sb-pill green">ok</span>' : '<span class="sb-pill red">no success yet</span>';
  return `<div class="sb-script"><div class="row between"><b>seedbox-${name}</b>${state}</div>
    <div class="sb-kv"><span>Last run</span><span>${h.last_run ? `${sbWhen(h.last_run, now)} · ${h.last_run_ok ? "" : '<span class="bad">failed</span> · '}${sbDid(name, h.last_run_count)}` : '<span class="faint">never</span>'}</span>
      <span>Last success</span><span>${sbWhen(h.last_ok, now)}</span>
      <span>Last 24 h</span><span>${h.ok_24h} ok${h.failed_24h ? ` · <span class="bad">${h.failed_24h} failed</span>` : " · 0 failed"}${h.count_24h != null ? ` · ${sbDid(name, h.count_24h)}` : ""}</span></div>
    ${h.errors && h.errors.length ? `<div class="dim small" style="margin-top:6px">Latest errors in pull.log</div><pre class="log sb-errors">${esc(h.errors.join("\n"))}</pre>` : ""}</div>`;
}
function renderSeedbox(d) {
  const now = d.now, v = d.verdict;
  $("#sb-verdict").className = `panel sb-verdict ${v.status}`;
  $("#sb-verdict").innerHTML = `<div class="sb-light"></div><div><div class="sb-status">${SB_WORD[v.status]} · ${esc(v.headline)}</div>
    ${v.reasons.length ? `<ul>${v.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : '<div class="dim">Pulls are on schedule, qBittorrent answers, and nothing is stuck.</div>'}</div>`;
  const dot = $("#nav-sb-dot");
  if (dot) { dot.hidden = false; dot.className = `sb-dot ${v.status}`; dot.title = `${SB_WORD[v.status]}: ${v.headline}`; }
  const sc = d.scripts, pool = d.pool, inbox = d.inbox;
  $("#sb-refreshed").textContent = `files read ${new Date(now * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}` +
    (pool.fetched_at ? ` · qBittorrent ${pool.ok ? `${sbAgo(now - pool.fetched_at)} (cached ${Math.round(d.pool_ttl / 60)} min)`
      : `checked ${sbAgo(now - pool.fetched_at)} (retried every minute)`}` : "");
  // script health
  $("#sb-scripts .sb-body").innerHTML = sc.ok
    ? sbScript("pull", sc.pull, now)
      + (sc.malformed ? `<div class="faint small">${plural(sc.malformed, "unreadable line")} in runs.log skipped</div>` : "")
    : sbNA(sc.reason);
  // throughput
  if (sc.ok) {
    const t = sc.throughput, max = Math.max(1, ...t.per_day.map((x) => x.files));
    const ever = Object.entries(sc.ever_pulled || {}).filter(([, n]) => n != null).map(([c, n]) => `${c}: ${n.toLocaleString()}`).join(" · ");
    $("#sb-through .sb-body").innerHTML = `<div class="cards sb-cards">
        <div class="card"><div class="k">Last 24 h</div><div class="v">${plural(t.last_24h, "file")}</div></div>
        <div class="card"><div class="k">Last 7 days</div><div class="v">${plural(t.last_7d, "file")}</div></div></div>
      <div class="sb-chart">${t.per_day.map((x) => `<div class="sb-bar" title="${esc(x.day)}: ${plural(x.files, "file")}">
        <span class="n">${x.files || ""}</span><i style="height:${Math.round(100 * x.files / max)}%"></i><span class="d">${esc(x.day.split(" ")[0])}</span></div>`).join("")}</div>
      ${ever ? `<div class="faint small">All-time pulled (from the .done lists) — ${esc(ever)}</div>` : ""}`;
  } else $("#sb-through .sb-body").innerHTML = sbNA(sc.reason);
  // pool
  if (pool.ok) {
    const cats = Object.entries(pool.by_category).map(([c, b]) =>
      `<span>${esc(c === "1" ? "1 (norating)" : c)}</span><span>${plural(b.count, "torrent")} · ${sbGB(b.gb)}</span>`).join("");
    $("#sb-pool .sb-body").innerHTML = `<div class="cards sb-cards">
        <div class="card"><div class="k">Total</div><div class="v">${sbGB(pool.total.gb)}<span class="faint small"> · ${plural(pool.total.count, "torrent")}</span></div></div>
        <div class="card"><div class="k">Seeding / paused</div><div class="v">${pool.seeding} / ${pool.paused}${pool.other ? `<span class="faint small"> · ${pool.other} other</span>` : ""}</div></div></div>
      <div class="sb-kv">${cats}</div>`;
  } else $("#sb-pool .sb-body").innerHTML = sbNA(pool.reason);
  // inbox
  $("#sb-inbox .sb-body").innerHTML = inbox.ok
    ? `<div class="cards sb-cards"><div class="card"><div class="k">Waiting to be graded</div><div class="v">${plural(inbox.files, "file")} · ${sbGB(inbox.gb)}</div></div></div>
       <div class="faint small"><code>${esc(inbox.path)}</code></div>`
    : sbNA(inbox.reason);
}
async function openSeedbox(refresh) {
  try {
    const d = await api("/api/seedbox" + (refresh ? "/refresh" : ""), refresh ? { method: "POST" } : undefined);
    renderSeedbox(d);
  } catch (e) { $("#sb-verdict").className = "panel sb-verdict red"; $("#sb-verdict").textContent = "Couldn't load: " + e.message; }
  loadSeedJobs();
  loadWhisparrStuck();
  clearInterval(sbTimer);
  sbTimer = setInterval(() => {
    if (document.hidden || !$("#seedbox")?.classList.contains("active")) return;
    openSeedbox();
  }, 60000);
}
$("#btn-sb-refresh")?.addEventListener("click", () => openSeedbox(true));
// the nav dot: one quiet check at start-up (cached server-side, so it's cheap)
setTimeout(() => api("/api/seedbox").then((d) => {
  if (!(d.scripts.ok || d.pool.ok)) return;            // nothing set up yet: no dot
  const dot = $("#nav-sb-dot"); if (!dot) return;
  dot.hidden = false; dot.className = `sb-dot ${d.verdict.status}`; dot.title = `${SB_WORD[d.verdict.status]}: ${d.verdict.headline}`;
}).catch(() => {}), 4000);

// --- folder watch: new downloads ingest themselves --------------------------------
let watchCfg = null;
function watchLine(w) {
  const pulled = w.covered_by_pull || [];
  if (!w.watch_on || !(w.watch_paths.length || pulled.length)) return "";
  const where = w.watch_paths.map((p) => `<code>${esc(p)}</code>`)
    .concat(pulled.map((p) => `<code title="the seedbox pull drops files here, so it's always watched">${esc(p)}</code> <span class="faint">(seedbox pull)</span>`)).join(", ");
  const ago = w.checked ? Math.max(0, Math.round((w.now || Date.now() / 1000) - w.checked)) : null;
  const bits = [`👁 Watching ${where}` + (ago == null ? "" : ` <span class="faint">· checked ${ago < 90 ? ago + " s" : Math.round(ago / 60) + " min"} ago</span>`)];
  if (w.check_error) bits.push(`<span class="bad">⚠ folder check failing: ${esc(w.check_error.error)}</span>`);
  if (w.settling) bits.push(`${plural(w.settling, "new file")} still arriving`);
  else if (w.settled) bits.push(`${plural(w.settled, "new file")} ready — ingesting once the folder is quiet`);
  if (w.last_run) bits.push(`last auto-ingest ${ago(w.last_run.at)}: ${plural(w.last_run.files, "file")}`
    + (w.last_ingest && w.last_ingest.stages?.scan ? ` → ${esc(w.last_ingest.stages.scan)}` : ""));
  else if (w.checked) bits.push("nothing new yet");
  if (w.unreadable?.length) bits.push(`<span class="warn">can't read ${esc(w.unreadable.join(", "))}</span>`);
  if (w.last_error) bits.push(`<span class="bad">last auto-ingest failed: ${esc(w.last_error.error)}`
    + (w.retry_after ? ` · retrying at ${new Date(w.retry_after * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}` : "") + "</span>");
  if (w.embed_owed) bits.push(`${plural(w.embed_owed, "new scene")} waiting to be embedded — next as soon as nothing else runs`);
  let html = bits.join(" · ");
  if (w.ingest_warnings?.length) html += w.ingest_warnings.map((x) => `<div class="warn">⚠ ${esc(x)}</div>`).join("");
  return html;
}
async function loadWatch(fresh) {
  let w;
  try { w = fresh || await api("/api/watch"); } catch { return; }
  const line = $("#watch-line");
  if (line) { const h = watchLine(w); line.innerHTML = h; line.hidden = !h; }
  if (!$("#watch-on")) return;
  if (!watchCfg || fresh) {
    watchCfg = { on: w.watch_on, paths: [...w.watch_paths], settle: w.watch_settle, quiet: w.watch_quiet };
    $("#watch-on").checked = watchCfg.on;
    $("#watch-settle").value = String(watchCfg.settle);
    $("#watch-quiet").value = String(watchCfg.quiet);
  }
  renderWatchPaths();
  $("#watch-warn").innerHTML = (w.warnings || []).map((x) => `⚠ ${esc(x)}`).join("<br>");
}
function renderWatchPaths() {
  const el = $("#watch-paths"); if (!el || !watchCfg) return;
  el.innerHTML = watchCfg.paths.length
    ? watchCfg.paths.map((p, i) => `<div class="watch-path"><code>${esc(p)}</code><button class="btn sm ghost" data-wrm="${i}" title="Stop watching">✕</button></div>`).join("")
    : `<div class="faint small">No folder yet — add the one your downloads land in.</div>`;
  el.querySelectorAll("[data-wrm]").forEach((b) => b.onclick = () => { watchCfg.paths.splice(+b.dataset.wrm, 1); renderWatchPaths(); });
}
async function watchDirs() {
  const v = $("#watch-new").value.trim();
  const under = v.endsWith("/") ? v.replace(/\/+$/, "") || "/" : v.includes("/") ? v.slice(0, v.lastIndexOf("/")) || "/" : "";
  try {
    const d = await api("/api/watch/dirs" + (under ? "?under=" + encodeURIComponent(under) : ""));
    $("#watch-dirs").innerHTML = d.dirs.map((x) => `<option value="${esc(x)}">`).join("");
  } catch {}
}
$("#watch-new")?.addEventListener("focus", watchDirs);
$("#watch-new")?.addEventListener("input", () => { clearTimeout(watchDirs.t); watchDirs.t = setTimeout(watchDirs, 200); });
$("#watch-add")?.addEventListener("click", () => {
  const v = $("#watch-new").value.trim().replace(/\/+$/, "");
  if (!v || !watchCfg) return;
  if (!watchCfg.paths.includes(v)) watchCfg.paths.push(v);
  $("#watch-new").value = ""; renderWatchPaths();
});
$("#watch-save")?.addEventListener("click", async () => {
  if (!watchCfg) return;
  watchCfg.on = $("#watch-on").checked;
  watchCfg.settle = +$("#watch-settle").value; watchCfg.quiet = +$("#watch-quiet").value;
  if (watchCfg.on && !watchCfg.paths.length) { toast("Add the folder to watch first", true); return; }
  try {
    const w = await api("/api/watch", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(watchCfg) });
    loadWatch(w);
    $("#watch-set-status").textContent = w.watch_on ? "saved — watching (files already there count as seen)" : "saved — off";
  } catch (e) { toast(e.message, true); }
});
$("#watch-check")?.addEventListener("click", async () => {
  try {
    const w = await api("/api/watch?action=check", { method: "POST" });
    loadWatch(w);
    $("#watch-set-status").textContent = w.started ? "new files found — ingest started (see Activity)"
      : w.settling ? `${plural(w.settling, "file")} still arriving — it'll ingest once they've settled`
      : w.watch_on ? "nothing new" : "the watch is off";
  } catch (e) { toast(e.message, true); }
});
loadWatch();
setInterval(() => { if (!document.hidden && $("#activity")?.classList.contains("active")) loadWatch(); }, 30000);

// --- "Loading your library…": the embeddings index (~a minute to load) isn't in
// memory yet — say so instead of showing blank cards, and refresh when it's in
let warmTimer = null, warmWasLoading = false;
async function checkWarm(start) {
  if (document.hidden && warmTimer) return;    // a background tab: no 2 s polling
  let w;
  try { w = await api("/api/warm" + (start ? "?start=true" : "")); } catch { return; }
  drawWarm(w);
}
function drawWarm(w) {
  const el = $("#warm-banner"); if (!el) return;
  if (w.loading) {
    const pct = w.pct != null ? Math.round(100 * w.pct)
      : (w.total ? Math.round(100 * (w.done || 0) / w.total) : null);
    const what = w.stage || (w.total ? `Loading embeddings · ${(w.done || 0).toLocaleString()} / ${w.total.toLocaleString()} scenes` : "Loading your library");
    el.innerHTML = `<span class="spin"></span><b>Loading your library</b> · ${esc(what)}${pct != null ? ` · ${pct}%` : ""}
      <span class="faint">— pages fill in on their own when it's ready</span>
      <div class="warm-bar"><i style="width:${pct || 3}%"></i></div>`;
    el.hidden = false;
    warmWasLoading = true;
    if (!warmTimer) warmTimer = setInterval(() => { if (!live.ok) checkWarm(false); }, 2000);
  } else {
    el.hidden = true;
    clearInterval(warmTimer); warmTimer = null;
    if (warmWasLoading) {                       // it just finished: fill the open page
      warmWasLoading = false;
      const v = curView;
      if (v && ["foryou", "board", "explore", "performers", "statistics", "lab", "taste", "concepts", "discover"].includes(v)) go(v);
    }
  }
}
checkWarm(true);
// coming back to a tab after a while: the index may have been dropped meanwhile
document.addEventListener("visibilitychange", () => { if (!document.hidden) checkWarm(true); });

// --- the live stream: one per visible tab ---------------------------------------------
function liveOn(type, fn) {
  live.es.addEventListener(type, (e) => { let d; try { d = JSON.parse(e.data); } catch { return; } fn(d); });
}
function liveConnect() {
  if (live.es || document.hidden || typeof EventSource === "undefined") return;
  const es = live.es = new EventSource("/api/events");
  es.onopen = () => { live.ok = true; live.wait = 1000; };
  es.onerror = () => {
    if (es.readyState !== EventSource.CLOSED) { live.ok = false; return; }     // the browser retries on its own
    live.ok = false; live.es = null;
    clearTimeout(live.retry);                                                  // closed for good: back off and retry
    live.retry = setTimeout(liveConnect, live.wait);
    live.wait = Math.min(30000, live.wait * 2);
  };
  liveOn("jobs", (running) => {
    const had = new Set(live.running || []), now = new Set(running.map((j) => j.id));
    live.running = [...now];
    drawJobTray(running);
    const w = [...live.waiters]; w.forEach((f) => f());
    if ([...had].some((id) => !now.has(id)) || [...now].some((id) => !had.has(id))) actlogKick(0);
    else actlogKick(1000);
  });
  liveOn("hold", (d) => { hold.until = d.held ? Date.now() / 1000 + d.left_s : null; holdDraw(); });
  liveOn("warm", (w) => drawWarm(w));
  liveOn("version", (d) => { if (live.version != null && d.v !== live.version) refreshSidebarLazy(); live.version = d.v; });
  liveOn("lines", () => actlogKick(500));
  liveOn("load", loadGot);
}
// the Activity log follows the stream: refetched when something happened, at most once a second
function actlogKick(min) {
  if (!$("#activity")?.classList.contains("active") || document.hidden) return;
  clearTimeout(actlog.kick);
  actlog.kick = setTimeout(pollActlog, Math.max(0, (actlog.at || 0) + Math.max(min, 1000) - Date.now()));
}
function liveClose() {
  clearTimeout(live.retry);
  if (live.es) { live.es.close(); live.es = null; }
  live.ok = false;
}
document.addEventListener("visibilitychange", () => { document.hidden ? liveClose() : liveConnect(); });

// --- the load meter in the corner: how hard the server is working ---------------------------------
const LD = { d: null, miss: 0, history: [], pop: null, from: null };
const LD_W = { calm: "Calm", busy: "Busy", maxed: "Maxed", gone: "Not answering", none: "Measuring…" };
const LD_ON = { cpu: "CPU", mem: "Memory", gpu: "GPU", pages: "Pages waiting" };
const ldState = () => (LD.miss >= 3 ? "gone" : LD.d ? LD.d.level : "none");
function loadGot(d) {
  LD.miss = 0; if (!d || d.at === LD.d?.at) return;
  LD.d = d; LD.history.push(d); LD.history = LD.history.filter((x) => x.at > d.at - 300);
  loadDraw();
}
function loadDraw() {
  const s = ldState(), d = LD.d, el = $("#load"), dot = $("#load-dot"); if (!el) return;
  const on = s === "gone" || !d || !d.on ? "" : d.on === "pages" ? LD_ON.pages : `${LD_ON[d.on]} ${d.pct}%`;
  el.className = dot.className = ""; el.classList.add("load", `ld-${s}`); dot.classList.add("load-dot", `ld-${s}`);
  el.querySelector("i").style.width = `${s === "gone" || !d ? 0 : Math.max(3, d.pct)}%`;
  el.querySelector(".ld-w").textContent = LD_W[s]; el.querySelector(".ld-on").textContent = on;
  dot.hidden = s === "calm" || s === "none"; dot.setAttribute("aria-label", `Server load: ${LD_W[s]}${on ? `, ${on}` : ""}`); dot.title = `${LD_W[s]}${on ? ` · ${on}` : ""}`;
  if (LD.pop) loadPopDraw();
}
setInterval(() => { if (document.hidden) { LD.miss = 0; return; } if (++LD.miss === 3) loadDraw(); }, 5000);       // 15 s of silence while you're looking
const ldBar = (pct, r) => (pct == null ? "" : `<span class="ld-bar ld-${["calm", "busy", "maxed"][r]}"><i style="width:${Math.max(1, pct)}%"></i></span>`);
function ldRows(d) {
  const r = (v, a, b) => (b && v > b ? 2 : v > a ? 1 : 0), row = (n, v, note, bar = "") => `<div class="ld-r"><span>${n}</span><b>${v}</b>${bar}${note ? `<small>${note}</small>` : ""}</div>`, out = [];
  const other = d.cpu == null ? 0 : d.cpu - d.cpu_own;
  out.push(row("Processor", `${d.cpu ?? d.cpu_own}%`, d.cpu == null ? "What Peaks uses of the whole server" : `Peaks uses ${d.cpu_own}%${other >= 30 && other > d.cpu_own ? ". Most of it is something else on the server" : ""}`, ldBar(d.cpu ?? d.cpu_own, r(d.cpu ?? 0, 70, 92))));
  if (d.mem_gb != null) out.push(row("Memory", d.mem_of ? `${d.mem_gb} of ${d.mem_of} GB` : `${d.mem_gb} GB`, d.mem_of ? "Of the limit Peaks keeps to. It frees some at 90%" : "", ldBar(d.mem, r(d.mem, 80, 90))));
  if (d.gpu != null) out.push(row("Graphics card", `${d.gpu}%`, `${d.gpu_gb}${d.gpu_of ? ` of ${d.gpu_of}` : ""} GB of its memory in use`, ldBar(d.gpu, r(d.gpu, 90))));
  if (d.disk != null) out.push(row("Waiting on disks", `${d.disk}%`, "Time the processor sat idle for a disk"));
  const wait = d.waiting || d.late >= 1, p = d.pages, t = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms} ms`);
  out.push(row("Pages", wait ? "Waiting" : p ? t(p.mid_ms) : "Nothing asked", d.waiting ? `${plural(d.waiting, "request")} waiting in line` : d.late >= 1 ? `Everything paused for ${d.late} s` : p ? `Typical answer in the last minute. The slowest take ${t(p.slow_ms)}` : "No page asked for anything in the last minute"));
  return out.join("");
}
// one line: the processor, which every server can tell. The number under the pointer is said above it
function ldGraph() {
  const xs = LD.history.filter((x) => x.cpu != null); if (xs.length < 3) return '<p class="faint small">The graph fills in as it measures.</p>';
  const end = xs.at(-1).at, X = (x) => 300 - (end - x.at), Y = (x) => 56 - x.cpu * .54; let path = "", was = null;
  for (const x of xs) { path += `${was && x.at - was.at < 15 ? "L" : "M"}${X(x).toFixed(1)} ${Y(x).toFixed(1)}`; was = x; }
  const top = Math.max(...xs.map((x) => x.cpu));
  return `<div class="ld-g"><div class="row between small"><span class="dim">Processor, last 5 minutes</span><span class="ld-at dim">highest ${top}%</span></div>
    <svg viewBox="0 0 300 58" preserveAspectRatio="none" role="img" aria-label="Processor over the last 5 minutes: now ${xs.at(-1).cpu}%, highest ${top}%"><path class="g" d="M0 2H300M0 29H300M0 56H300"/><path class="l" d="${path}"/><path class="x" d=""/></svg>
    <div class="row between small faint"><span>5 min ago</span><span>now</span></div></div>`;
}
function loadPopDraw() {
  const el = LD.pop, s = ldState(), d = LD.d, jobs = pollJobTray.names || [];
  const say = { calm: "Plenty of room.", busy: "Working hard. Pages may be a bit slower.", maxed: d?.on === "pages" ? "Pages are waiting their turn." : "Flat out. Expect slow pages until it eases.", gone: "Peaks hasn't answered for 15 seconds or more. It may be restarting, or stuck on something heavy.", none: "The first reading takes a few seconds." }[s];
  el.querySelector(".ld-h").innerHTML = `<b class="ld-${s}"><i></i>${LD_W[s]}</b><span>${say}</span>`;
  el.querySelector(".ld-rows").innerHTML = d && s !== "gone" ? ldRows(d) : "";
  if (!LD.over) el.querySelector(".ld-graph").innerHTML = d && s !== "gone" ? ldGraph() : "";
  el.querySelector(".ld-jobs").innerHTML = `<span class="dim">Running:</span> ${jobs.length ? jobs.map(esc).join(", ") : "nothing"}`;
  el.querySelector("[data-ld-hold]").textContent = hold.until ? "Resume jobs" : "Pause jobs for an hour";
}
function loadClose(back = false) {
  if (!LD.pop) return;
  LD.pop.remove(); LD.pop = null; LD.over = false; $("#load").setAttribute("aria-expanded", "false"); $("#load-dot").setAttribute("aria-expanded", "false");
  if (back) LD.from?.focus();
}
async function loadOpen(from) {
  if (LD.pop) return loadClose(true);
  const el = LD.pop = document.createElement("div"); LD.from = from; from.setAttribute("aria-expanded", "true");
  el.id = "load-pop"; el.setAttribute("role", "dialog"); el.setAttribute("aria-label", "Server load"); el.tabIndex = -1;
  el.innerHTML = `<div class="ld-h"></div><div class="ld-rows"></div><div class="ld-graph"></div><div class="ld-jobs small"></div>
    <div class="row"><button class="btn sm" data-ld-hold></button><button class="btn sm ghost" data-ld-act>Open Activity</button><span class="grow"></span><button class="btn sm ghost" data-ld-x>Close</button></div>`;
  document.body.append(el); loadPopDraw(); el.focus({ preventScroll: true });
  el.addEventListener("click", async (e) => {
    if (e.target.closest("[data-ld-x]")) return loadClose(true);
    if (e.target.closest("[data-ld-act]")) { loadClose(); return go("activity"); }
    const b = e.target.closest("[data-ld-hold]"); if (b) { b.disabled = true; await holdFlip(); b.disabled = false; if (LD.pop === el) loadPopDraw(); }
  });
  el.addEventListener("pointermove", (e) => {
    const svg = e.target.closest("svg"); if (!svg) { if (LD.over) { LD.over = false; loadPopDraw(); } return; }
    const r = svg.getBoundingClientRect(), xs = LD.history.filter((x) => x.cpu != null), end = LD.over || (LD.over = xs.at(-1).at), at = end - 300 * (1 - (e.clientX - r.left) / r.width);
    const x = xs.reduce((a, b) => (Math.abs(b.at - at) < Math.abs(a.at - at) ? b : a)), px = 300 - (end - x.at);
    svg.querySelector(".x").setAttribute("d", `M${px} 0V58`);
    el.querySelector(".ld-at").textContent = `${x.cpu}% at ${new Date(x.at * 1000).toLocaleTimeString()}`;
  });
  el.addEventListener("pointerleave", () => { if (LD.over) { LD.over = false; loadPopDraw(); } });
  try {
    const d = await api("/api/perf/load"), has = new Set(LD.history.map((x) => x.at));
    LD.history = [...d.history.filter((x) => !has.has(x.at)), ...LD.history].sort((a, b) => a.at - b.at);
    if (LD.pop === el) loadPopDraw();
  } catch { /* the live readings go on */ }
}
document.addEventListener("click", (e) => { const b = e.target.closest("[data-load]"); if (b) loadOpen(b); else if (LD.pop && !e.target.closest("#load-pop") && e.target.isConnected) loadClose(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && LD.pop) { e.stopPropagation(); loadClose(true); } }, true);
liveConnect();

// --- idle warm-up: what you'll open next, fetched while you're away ------------------------------
// After a minute with no input, no request in flight, no job running and no pause,
// one quiet round per page: the Catalogue's next page and its first covers, the next
// Review scenes' covers and best picks, the Performers photos not loaded yet. All of it
// goes through the image lane at the back of the queue (3 at a time), and the first
// key, click, scroll or tap drops whatever hasn't started.
const idle = { at: Date.now(), busy: false, last: {} };
const IDLE_AFTER = 60000, IDLE_EVERY = 300000;
function idleReset() {
  idle.at = Date.now();
  if (imgLane.q.some((j) => j.warm)) imgLane.q = imgLane.q.filter((j) => !j.warm);   // you're back: only what you look at loads
  idle.busy = false;
}
["pointerdown", "keydown", "wheel", "touchstart", "scroll"].forEach((ev) =>
  addEventListener(ev, idleReset, { passive: true, capture: true }));
function idleReady() {
  return !document.hidden && Date.now() - idle.at >= IDLE_AFTER && !INFLIGHT.size && !idle.busy
    && !(live.running || []).length && !(typeof hold !== "undefined" && hold.until);
}
async function idleWarm() {
  if (!idleReady()) return;
  const view = document.querySelector(".view.active")?.id;
  if (!view || Date.now() - (idle.last[view] || 0) < IDLE_EVERY) return;
  idle.last[view] = Date.now();
  idle.busy = true;
  const stamp = idle.at;
  try {
    if (view === "catalogue" && !cat.busy && catHasMore()) {
      const path = "/api/catalogue?" + catParams(catNextOffset());
      const d = await api(path);
      if (idle.at !== stamp) return;               // you came back meanwhile: leave it
      cat.ahead = { path, d, at: Date.now() };
      for (const r of (d.items || []).slice(0, 24)) lanePrefetch(`/api/scene/${encodeURIComponent(r.scene_id)}/cover`, true);
    } else if (view === "review" && rv.items.length) {
      for (const r of rv.items.slice(rv.i + 1, rv.i + 3)) {
        lanePrefetch(`/api/scene/${encodeURIComponent(r.scene_id)}/cover`, true);
        rvPicksGet(r.scene_id).catch(() => {});      // and their best 3 picks' thumbnails
      }
    } else if (view === "performers") {
      for (const im of [...document.querySelectorAll("#performers img[data-lsrc]")].slice(0, 40)) lanePrefetch(im.dataset.lsrc, true);
    }
  } catch { /* a warm-up is extra */ }
  finally { if (idle.at === stamp) setTimeout(() => { idle.busy = false; }, 1000); else idle.busy = false; }
}
setInterval(idleWarm, 5000);
// --- the vault: each performer's scenes for Merveilleuse, best first, blind both ways -----------------------
// The server never says what a nominee is graded now, and what Peaks made of it only once you've answered.
const vt = { d: null, who: null, i: 0, seq: 0, undo: [], show: lsGet("peaks.vtShow") || "todo", sort: ["name", "scenes"].includes(lsGet("peaks.vtSort")) ? lsGet("peaks.vtSort") : "best", flip: lsGet("peaks.vtFlip") || {}, q: "", max: 120, omax: 120, scoring: false };
const vtPost = (what, body, opts = {}) => api(`/api/vault/${what}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), ...opts });
const vtOn = () => curView === "vault" && !!vt.who, vtNow = () => (vt.who ? vt.who.items[vt.i] : null);
const vtClock = (t) => { t = Math.max(0, Math.floor(t || 0)); const m = Math.floor(t / 60) % 60, h = Math.floor(t / 3600); return `${h ? h + ":" + String(m).padStart(2, "0") : m}:${String(t % 60).padStart(2, "0")}`; };
function vtBadge(n) { const el = $("#nav-ct-vault"); if (el) { el.hidden = !n; el.textContent = n || ""; } const t = $("#tab-ct-vault"); if (t) t.textContent = n || ""; }
const VT_FRONT = 120;                                        // this many in front; the next ones come up as you finish them
if (vt.show === "all") vt.show = "todo";
async function vtOpen() {
  if (vt.who) { const it = vtNow(); if (it) vtPlayer(it, $("#vt-v").currentTime); return; }          // back to where you were
  if (vo.on) return voOpen();
  vt.max = vt.omax = VT_FRONT;
  if (!vt.d) $("#vt-home").innerHTML = '<p class="dim">Loading…</p>';
  await vtHome();
}
async function vtHome() {
  try { vt.d = await apiSoon("/api/vault", 30000); vtHomeDraw(); if (vt.d.ready) vtBadge(vt.d.new); }
  catch (e) { if (!vt.d) $("#vt-home").innerHTML = `<p class="dim">${esc(e.message)}</p><button class="btn" onclick="vtHome()">Try again</button>`; else toast(e.message, true); }
}
const vtSizeWords = (s) => plural(s.n, "scene") + (s.bytes ? `, ${fmtBytes(s.bytes)}` : "");
const vtGrew = (s) => (s.grew ? `${s.grew > 0 ? "+" : "−"}${fmtBytes(Math.abs(s.grew))} ${s.since ? "since you started" : "this week"}` : "");
const vtByName = (a, b) => a.name.localeCompare(b.name) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
// what each order is called, and the other way round. Strongest first comes that way from the server, those you've started
// ahead of the rest: they stay ahead when it's turned round, as names stay A to Z among as many scenes
const VT_ORDER = { best: ["Strength", "↓ Strongest first", "↑ Weakest first"], name: ["Name", "↓ A to Z", "↑ Z to A"], scenes: ["Scenes", "↓ Most first", "↑ Fewest first"] };
const vtFlipped = () => !!vt.flip[vt.sort];
function vtBy() {
  const k = vtFlipped() ? -1 : 1;
  return vt.sort === "name" ? (a, b) => k * vtByName(a, b) : vt.sort === "scenes" ? (a, b) => k * (b.scenes - a.scenes) || vtByName(a, b) : null;
}
function vtSorted(L) {
  const by = vtBy(); if (by) return [...L].sort(by);
  return vtFlipped() ? ["going", "fresh", "done"].flatMap((k) => L.filter((p) => p.state === k).reverse()) : L;
}
// who comes after them in the order and tab you chose, from the top again at the end. When the tab runs out: anyone left
function vtFollowing(id) {
  const by = vtBy(), left = vt.d.list.filter((p) => p.counts && p.state !== "done" && p.id !== id), tab = left.filter((p) => (vt.show === "new" ? p.new : p.state === vt.show));
  const L = vtSorted(tab.length ? tab : left), was = by && id && (vt.d.list.find((p) => p.id === id) || (vt.who?.id === id && vt.who.name ? { id, name: vt.who.name, scenes: vt.who.items.length } : null));
  return (was && L.find((p) => by(p, was) > 0)) || L[0] || null;
}
function vtNextUp() {                                        // the big button: back to where you were, or else who's next
  const n = vt.d.next; if (!n || n.here) return n;
  const p = vtFollowing(n.after); return p ? { pid: p.id, name: p.name, again: n.again } : null;
}
const vtTally = (c) => `${c.n.toLocaleString()} checked, ${c.good.toLocaleString()} looked good`;
const vtGoHTML = (n) => (n ? `<button class="btn pri vt-go" data-vt-go><b>${n.again ? "Continue" : "Start"}</b><span>${esc(n.name)}${n.t ? " · " + vtClock(n.t) : ""}</span></button>` : `<div class="vt-go done"><b>All done</b><span>New scenes will show up here</span></div>`);
function vtHomeDraw() {
  const d = vt.d, M = esc(gradeName("merveilleuse")), box = $("#vt-home");
  if (!d.ready) { box.innerHTML = `<div class="head"><h1>Vault</h1></div><p class="dim">Peaks is still working out everyone's best scenes. It does that by itself once your taste scores are ready, usually within a few minutes.</p>`; return; }
  const s = d.size;
  const todo = d.list.filter((p) => p.counts && p.state !== "done").length;
  const sg = d.suggest, words = (b) => Object.entries(d.names).map(([k, w]) => `${esc(w)} ${b[k]}`).join(" · ");
  box.innerHTML = `<div class="vt-top">${vtGoHTML(vtNextUp())}
      <div class="vt-pct"><b>${d.pct}%</b><div><span class="vt-meter" role="progressbar" aria-valuenow="${d.pct}" aria-valuemin="0" aria-valuemax="100"><i style="width:${d.pct}%"></i></span>
        <span>${d.judged.toLocaleString()} of ${plural(d.total, "scene")} judged</span><span>${d.done.toLocaleString()} of ${plural(d.performers, "performer")} done</span></div></div>
      <button class="vt-size" data-vt-size aria-expanded="${!!vt.chart}" title="How it grew"><small>${M}</small><b>${vtSizeWords(s)}</b><span>${s.n ? plural(s.hours < 10 ? s.hours : Math.round(s.hours), "hour") : "Nothing in it yet"}${vtGrew(s) ? " · " + vtGrew(s) : ""}</span></button></div>
    <div id="vt-chart" ${vt.chart ? "" : "hidden"}></div>
    ${d.new ? `<div class="vt-note"><span><b>${plural(d.new, "new scene")}</b> for performers you've started</span><button class="btn pri" data-vt-who="new">Judge new</button></div>` : ""}
    ${d.check && (d.check.left || d.check.n) && !isPhone() ? `<div class="vt-note quiet"><span><b>Desktop check</b> · ${d.check.left ? `${d.check.left.toLocaleString()} to sample from` : "nothing left to sample"}<small>${d.check.n ? vtTally(d.check) : "Do the ones you admitted on your phone look good on a big screen?"}</small></span>${d.check.left ? `<button class="btn" data-vt-check>Check ${Math.min(10, d.check.left)}</button>` : ""}</div>` : ""}
    ${d.out?.n ? `<div class="vt-note quiet"><span><b>${plural(d.out.n, "scene")} you turned down</b>, ${fmtBytes(d.out.bytes)}</span><button class="btn" data-vt-out>Look through them</button></div>` : ""}
    ${sg ? `<div class="vt-note"><span><b>Your answers fit another balance better.</b> It puts a scene you admitted above one you didn't ${Math.round(100 * sg.now)}% of the time, against ${Math.round(100 * sg.was)}% now.<small>${words(sg.balance)}</small></span><button class="btn pri" data-vt-use>Use this</button></div>` : ""}
    ${d.unnamed ? `<div class="vt-note quiet"><span><b>${plural(d.unnamed, "scene")}</b> can't be on anyone's list: no performer is named, or only a tag like “Upscale”</span><button class="btn" data-vt-name>Name them</button></div>` : ""}
    <div class="vt-f"><div class="seg">${[["todo", `To judge <small>${todo.toLocaleString()}</small>`], ["going", "In progress"], ["fresh", "Not started"], ["new", "New"], ["done", "Done"]].map(([k, w]) => `<button class="cat-chip ${vt.show === k ? "on" : ""}" data-vt-show="${k}" aria-pressed="${vt.show === k}">${w}</button>`).join("")}</div>
      <input class="search" id="vt-q" type="search" placeholder="Find a performer" aria-label="Find a performer" value="${esc(vt.q)}">
      <span class="vt-ord"><select id="vt-sort" aria-label="Sort by">${Object.entries(VT_ORDER).map(([k, [w]]) => `<option value="${k}">${w}</option>`).join("")}</select><button class="btn" data-vt-flip title="Turn the order round">${VT_ORDER[vt.sort][vtFlipped() ? 2 : 1]}</button></span>
      <button class="btn" data-vt-scoring aria-expanded="${vt.scoring}">Scoring</button></div>
    <div id="vt-scoring" ${vt.scoring ? "" : "hidden"}></div><div id="vt-people"></div>`;
  $("#vt-sort").value = vt.sort;
  vtPeople(); vtScoring(); if (vt.chart) vtChart();
}
function vtPeople() {
  const d = vt.d, box = $("#vt-people"); if (!box) return;
  const q = vt.q.trim().toLowerCase();
  let L = d.list.filter((p) => (vt.show === "todo" ? q || p.state !== "done" : vt.show === "new" ? p.new : p.state === vt.show) && (!q || p.name.toLowerCase().includes(q)));
  L = vtSorted(L);
  const card = (p) => `<button class="vt-p ${p.state}" data-vt-who="${esc(p.id)}">${p.id === "group" ? `<div class="pf-pic"><span class="pf-initials">3+</span></div>` : perfPicHTML({ id: p.id, name: p.name, photo: p.photo, lib: 1 }, { clip: false })}
      <span class="vt-pt"><b>${esc(p.name)}</b><span>${p.state === "done" ? "Done" : `${p.judged} of ${p.n}`}${p.in ? ` · ${p.in} in the vault` : ""}</span><span class="vt-meter"><i style="width:${p.n ? 100 * p.judged / p.n : 100}%"></i></span></span>${p.new ? `<em>${p.new} new</em>` : ""}</button>`;
  const main = L.filter((p) => p.counts), opt = L.filter((p) => !p.counts);
  const group = d.group && !q && (vt.show === "todo" ? d.group.state !== "done" : vt.show === d.group.state) ? d.group : null;
  const more = (n, what) => (n > 0 ? `<button class="btn" data-vt-more="${what}">Show more (${n.toLocaleString()})</button>` : "");
  const soon = d.waiting && !q && vt.show === "todo" ? `<p class="cap">${plural(d.waiting, "more performer")} will join once their scenes have been scanned.</p>` : "";
  const none = q ? "Nobody by that name." : vt.show !== "todo" ? "Nobody here." : d.waiting ? "Everyone so far is judged." : "Everyone's judged. New scenes will bring people back.";
  box.innerHTML = (main.length ? `<div class="vt-ps">${main.slice(0, vt.max).map(card).join("")}</div>${more(main.length - vt.max, "max")}` : vt.show === "todo" && !q || !opt.length && !group ? `<p class="dim">${none}</p>` : "") + soon
    + (opt.length || group ? `<h3>Optional</h3><p class="cap">These don't count towards the ${"%"}: scenes with three or more performers, and men.</p><div class="vt-ps">${group ? card(group) : ""}${opt.slice(0, vt.omax).map(card).join("")}</div>${more(opt.length - vt.omax, "omax")}` : "");
  laneWatch(box);
}
function vtScoring() {
  const d = vt.d, box = $("#vt-scoring"); if (!box) return;
  const sum = Object.values(d.balance).reduce((a, b) => a + b, 0) || 1;
  box.innerHTML = `<p class="cap">What counts most when Peaks puts everyone's scenes in order. The order of a list you've started doesn't change.</p>${Object.entries(d.names).map(([k, w]) =>
    `<label><span>${esc(w)}</span><input type="range" min="0" max="100" step="5" value="${d.balance[k]}" data-vt-bal="${k}"><output>${Math.round(100 * d.balance[k] / sum)}%</output></label>`).join("")}<button class="btn" data-vt-even>All equal</button>`;
}
function vtReorder() { const b = $("#vt-home .vt-go"); if (b) b.outerHTML = vtGoHTML(vtNextUp()); const f = $("[data-vt-flip]"); if (f) f.textContent = VT_ORDER[vt.sort][vtFlipped() ? 2 : 1]; vtPeople(); }
const vtBalance = () => Object.fromEntries([...document.querySelectorAll("[data-vt-bal]")].map((x) => [x.dataset.vtBal, +x.value]));
async function vtSetBalance(balance) {
  try { vt.d = await vtPost("balance", { balance }); vtHomeDraw(); } catch (e) { toast(e.message, true); vtScoring(); }
}
// how the vault grew: one line, its size on the days it changed
function vtChart() {
  const box = $("#vt-chart"), days = vt.d.days; if (!box) return;
  if (days.length < 2) { box.innerHTML = '<p class="dim">The chart starts once the vault has grown on two different days.</p>'; return; }
  const W = Math.max(300, box.clientWidth), H = 150, L = 64, R = 12, T = 12, B = 24, at = days.map(([k]) => +new Date(k + "T12:00")), top = Math.max(...days.map((x) => x[2])) * 1.08 || 1;
  const x = (t) => L + (W - L - R) * (t - at[0]) / Math.max(1, at.at(-1) - at[0]), y = (b) => H - B - (H - T - B) * b / top;
  const pts = days.map((v, i) => [x(at[i]), y(v[2])]), path = pts.map(([a, b], i) => (i ? `H${a.toFixed(1)}V${b.toFixed(1)}` : `M${a.toFixed(1)} ${b.toFixed(1)}`)).join("");
  const day = (t) => new Date(t).toLocaleDateString(undefined, { day: "numeric", month: "short" });
  box.innerHTML = `<svg width="${W}" height="${H}" role="img" aria-label="Size of the vault over time, now ${esc(vtSizeWords(vt.d.size))}">${[0, 0.5, 1].map((f) => `<line x1="${L}" x2="${W - R}" y1="${y(top * f / 1.08)}" y2="${y(top * f / 1.08)}"/><text x="${L - 8}" y="${y(top * f / 1.08) + 4}" text-anchor="end">${f ? fmtBytes(top * f / 1.08) : "0"}</text>`).join("")}
    <path d="${path}"/><circle cx="${pts.at(-1)[0]}" cy="${pts.at(-1)[1]}" r="4"/><text x="${L}" y="${H - 6}">${day(at[0])}</text><text x="${W - R}" y="${H - 6}" text-anchor="end">${day(at.at(-1))}</text><line class="hv" y1="${T}" y2="${H - B}" visibility="hidden"/></svg><div class="vt-tip" hidden></div>`;
  const svg = box.querySelector("svg"), tip = box.querySelector(".vt-tip"), hv = box.querySelector(".hv");
  svg.onpointermove = (e) => {
    const px = e.clientX - svg.getBoundingClientRect().left, i = pts.reduce((b, p, k) => (Math.abs(p[0] - px) < Math.abs(pts[b][0] - px) ? k : b), 0);
    hv.setAttribute("x1", pts[i][0]); hv.setAttribute("x2", pts[i][0]); hv.setAttribute("visibility", "visible");
    tip.hidden = false; tip.innerHTML = `<b>${fmtBytes(days[i][2])}</b> ${plural(days[i][1], "scene")}<br>${day(at[i])}`; tip.style.left = `${Math.min(W - 130, Math.max(0, pts[i][0] - 60))}px`;
  };
  svg.onpointerleave = () => { tip.hidden = true; hv.setAttribute("visibility", "hidden"); };
}
$("#vt-home")?.addEventListener("click", (e) => {
  const q = (s) => e.target.closest(s);
  if (q("[data-vt-go]")) { const n = vtNextUp(); return n && vtWho(n.pid, n.scene_id, n.t); }
  if (q("[data-vt-who]")) return vtWho(q("[data-vt-who]").dataset.vtWho);
  if (q("[data-vt-check]")) return vtCheck();
  if (q("[data-vt-out]")) return voOpen(true);
  if (q("[data-vt-name]")) return void (location.hash = "#/catalogue?view=orphans");
  if (q("[data-vt-size]")) { vt.chart = !vt.chart; $("#vt-chart").hidden = !vt.chart; q("[data-vt-size]").setAttribute("aria-expanded", vt.chart); if (vt.chart) vtChart(); }
  if (q("[data-vt-use]")) return vtSetBalance(vt.d.suggest.balance);
  if (q("[data-vt-even]")) return vtSetBalance(Object.fromEntries(Object.keys(vt.d.names).map((k) => [k, 25])));
  if (q("[data-vt-flip]")) { vt.flip = { ...vt.flip, [vt.sort]: !vtFlipped() }; lsSet("peaks.vtFlip", vt.flip); return vtReorder(); }
  if (q("[data-vt-more]")) { vt[q("[data-vt-more]").dataset.vtMore] += 240; vtPeople(); }
  if (q("[data-vt-scoring]")) { vt.scoring = !vt.scoring; $("#vt-scoring").hidden = !vt.scoring; q("[data-vt-scoring]").setAttribute("aria-expanded", vt.scoring); }
  const s = q("[data-vt-show]");
  if (s) { vt.show = s.dataset.vtShow; lsSet("peaks.vtShow", vt.show); vt.max = vt.omax = VT_FRONT; document.querySelectorAll("[data-vt-show]").forEach((b) => { const on = b === s; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); }); vtReorder(); }
});
$("#vt-home")?.addEventListener("input", (e) => {
  if (e.target.id === "vt-q") { vt.q = e.target.value; vtPeople(); }
  if (e.target.dataset.vtBal) { const b = vtBalance(), sum = Object.values(b).reduce((x, y) => x + y, 0) || 1; document.querySelectorAll("[data-vt-bal]").forEach((x) => { x.nextElementSibling.textContent = `${Math.round(100 * +x.value / sum)}%`; }); }
});
$("#vt-home")?.addEventListener("change", (e) => {
  if (e.target.id === "vt-sort") { vt.sort = e.target.value; lsSet("peaks.vtSort", vt.sort); vtReorder(); }
  if (e.target.dataset.vtBal) vtSetBalance(vtBalance());
});
// one performer's list. "new": the new scenes of everyone you've started
async function vtWho(pid, sid, t) {
  const seq = ++vt.seq;
  let w;
  try { await gradesSaved(); w = await apiSoon(`/api/vault/${encodeURIComponent(pid)}`, 30000); } catch (e) { return toast(e.message, true); }
  if (seq !== vt.seq) return;
  if (curView !== "vault") showView("vault");
  if (!w.items.length) { toast("Nothing left to judge there"); vt.who = null; vtShow(); return vtHome(); }
  vt.who = w; vt.sum = w.done && !sid;
  const open = w.items.findIndex((x) => !x.say), at = sid ? w.items.findIndex((x) => x.scene_id === String(sid)) : -1;
  vt.i = at >= 0 ? at : Math.max(0, open);
  vtShow(); vtGo(vt.i, at >= 0 ? t : null);
}
// the desktop check: a random ten of what you admitted on your phone, in the same player
const VT_CK = { good: ["Looks good", "It won't come up again"], better: ["Finding a better copy", "It stays in the vault, and leads your Upgrades"], out: ["Taken out of the vault", "Its old grade is back, and it's with the ones you turned down"], skip: ["Skipped", "It can come up another time"] };
const vtCk = () => vt.who?.id === "check";
async function vtCheck() {
  const seq = ++vt.seq; let w;
  try { await gradesSaved(); w = await apiSoon("/api/vault/check?n=10", 30000); } catch (e) { return toast(e.message, true); }
  if (seq !== vt.seq) return;
  if (!w.items.length) { toast("Nothing left to check"); return vt.who ? vtBack() : vtHome(); }
  vt.who = { ...w, undo: [] }; vt.sum = false; vtShow(); vtGo(0);
}
function vtCheckSay(say) {
  const w = vt.who, it = vtNow(), was = it?.say; if (!it || it.busy || (say !== "undo") === !!was) return;
  const now = say === "undo" ? null : say, local = say === "skip" || was === "skip", light = say === "good" || (say === "undo" && was === "good"), id = { pid: it.pid, scene_id: it.scene_id };
  it.say = now; it.busy = !local; if (now) w.undo.push(it.scene_id); else w.undo = w.undo.filter((x) => x !== it.scene_id);
  vtDraw(); if (local) return;
  vtSend(() => (light ? vtPost("good", { ...id, good: !!now }) : vtPost("check", { ...id, say }))).then((r) => { w.check = r.check; w.progress = r.progress; })
    .catch((e) => { it.say = was; w.undo = w.undo.filter((x) => x !== it.scene_id); if (was) w.undo.push(it.scene_id); toast(e.message, true); })
    .finally(() => { it.busy = false; if (vt.who === w) vtDraw(); });
}
function vtCheckSum(w) {
  const n = (k) => w.items.filter((x) => x.say === k).length, L = [["good", "looked good"], ["better", "to find a better copy of"], ["out", "taken out"], ["skip", "skipped"]];
  return `<div class="vt-sum"><b>That's all ${w.items.length}.</b> ${L.filter(([k]) => n(k)).map(([k, x]) => `${n(k)} ${x}`).join(", ")}. <span class="dim">Altogether: ${vtTally(w.check)}.</span></div>`;
}
function vtShow() {
  const on = !!vt.who; if (on) { vo.on = false; $("#vo").hidden = true; } $("#vt-home").hidden = on; $("#vt-play").hidden = !on; $("#vault").classList.toggle("judging", on);
  if (!on) { const v = $("#vt-v"); v.pause(); v.removeAttribute("src"); v.load(); delete v.dataset.sid; }
}
function vtGo(i, t = null) {
  const it = vt.who.items[i]; if (!it) return;
  vt.i = i; vt.full = null; vt.came = performance.now(); vtDraw(); vtPlayer(it, t); vtPlace();
  const nx = vt.who.items.find((x, k) => k > i && !x.say); (nx?.thumbs || []).slice(0, 1).forEach((u) => lanePrefetch(u));
}
function vtPlayer(it, t) {
  const v = $("#vt-v"), start = t ?? it.moments[0] ?? 0;
  if (v.dataset.sid === it.scene_id && v.src) { v.play().catch(() => {}); return; }
  v.dataset.sid = it.scene_id; v.poster = it.thumbs[0] || ""; vt.m = 0;
  v.volume = rvAudio.vol; v.muted = rvAudio.muted || !rvAudio.vol; vtMuted();
  v.src = sceneStreamUrl(it.stream);
  v.onloadedmetadata = () => { v.currentTime = Math.min(start, Math.max(0, (v.duration || 1e9) - 1)); v.play().catch(() => { v.muted = true; vtMuted(); v.play().catch(() => {}); }); vtTicks(); };
  vtTicks(); vtTime(start);
}
const vtLen = () => { const v = $("#vt-v"); return (isFinite(v.duration) && v.duration) || vtNow()?.duration || 0; };
function vtTicks() {
  const it = vtNow(), len = vtLen(); if (!it) return;
  $("#vt-scrub s").innerHTML = len ? it.moments.map((m) => `<u style="left:${(100 * Math.min(1, m / len)).toFixed(2)}%"></u>`).join("") : "";
  $("#vt-d").textContent = len ? vtClock(len) : "";
}
function vtTime(t) {
  const len = vtLen(), p = len ? Math.min(100, 100 * t / len) : 0;
  $("#vt-scrub i").style.width = `${p.toFixed(2)}%`; $("#vt-t").textContent = vtClock(t); $("#vt-scrub").setAttribute("aria-valuenow", Math.round(p)); $("#vt-scrub").setAttribute("aria-valuetext", vtClock(t));
}
function vtMuted() {                                        // the button and the slider say what you hear
  const v = $("#vt-v"), b = $("#vt-mute"), r = $("#vt-vol"), x = v.muted ? 0 : rvAudio.vol;
  b.textContent = v.muted ? "🔇" : x < 0.5 ? "🔉" : "🔊"; b.setAttribute("aria-pressed", v.muted); b.title = v.muted ? "Sound on (M)" : "Mute (M)";
  r.value = x; r.style.setProperty("--at", `${100 * x}%`); r.setAttribute("aria-valuetext", v.muted ? "Muted" : `${Math.round(100 * x)}%`);
}
// the same volume as in Review
function vtVolume(x) {
  const v = $("#vt-v"); audioTo(vt, x); v.volume = rvAudio.vol; v.muted = rvAudio.muted; vtMuted();
}
function vtMute() {
  const v = $("#vt-v"); rvAudio.muted = !v.muted; if (!rvAudio.muted && !rvAudio.vol) rvAudio.vol = 0.8;
  rvApplyAudio(); v.volume = rvAudio.vol; v.muted = rvAudio.muted; vtMuted();
}
$("#vt-vol")?.addEventListener("input", (e) => vtVolume(+e.target.value));
$("#vt-vol")?.addEventListener("change", () => { delete vt.vol; });
{                                                            // an iPhone or iPad: only its own buttons change the volume
  const v = document.createElement("video"), ios = /iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  v.volume = 0.5; if (ios || v.volume !== 0.5) for (const x of ["#vt-vol", "#rvp-vol"]) if ($(x)) $(x).hidden = true;
}
function vtSeek(t) { const v = $("#vt-v"); v.currentTime = Math.max(0, Math.min(t, vtLen() - 0.5)); vtTime(v.currentTime); }
function vtMoment() {                                      // best first, then the next best
  const it = vtNow(); if (!it?.moments.length) return;
  vt.m = ((vt.m || 0) + 1) % it.moments.length;
  vtSeek(it.moments[vt.m]); $("#vt-v").play().catch(() => {}); vtMomentLabel();
}
function vtMomentLabel() { const b = $("[data-vt-moment] small"), it = vtNow(); if (b && it) b.textContent = `${(vt.m || 0) + 1} of ${it.moments.length}`; }
// how good the picture is, out of 100: not what Peaks makes of the scene
const vtPic = (it) => `<b>Picture ${it.pic ?? "–"}</b>`;
function vtDraw() {
  const w = vt.who, it = vtNow(), left = w.items.filter((x) => !x.say).length, n = w.items.length, p = w.progress, k = (x) => `<kbd>${x}</kbd>`;
  const ck = vtCk(), CK = ck && it.say ? VT_CK[it.say] : null;
  $("#vt-who").textContent = w.name; $("#vt-n").textContent = left ? `${n - left} of ${n} ${ck ? "checked" : "judged"}` : "Done";
  $("#vt-all").innerHTML = ck ? `<b>${w.check.left.toLocaleString()}</b> left to sample` : `<b>${p.pct}%</b> overall<span> · ${vtSizeWords(p.size)}</span>`;
  const who = it.performers.join(", "), said = it.say ? (it.say === "yes" ? "In the vault" : "Not this one") : "";
  const s = it.seen, sum = ck ? (left || w.items.some((x) => x.busy) ? "" : vtCheckSum(w)) : vt.sum && !left ? `<div class="vt-sum"><b>${esc(w.name)} is done.</b> ${plural(w.items.filter((x) => x.say === "yes").length, "scene")} admitted.${w.of ? ` Peaks agreed with ${w.agreed} of ${w.of}.` : ""}</div>` : "";
  const file = [it.res ? `<b>${esc(it.res)}</b>` : "", it.size ? esc(fmtBytes(it.size)) : "", vtPic(it)].filter(Boolean).join(" · "), name = it.title || "Scene " + it.scene_id;
  $("#vt-file").innerHTML = file; $("#vt-file").hidden = !file;
  $("#vt-say").innerHTML = `<div class="vt-tl"><b class="${vt.full === it.scene_id ? "full" : ""}" title="${esc(name)}" data-vt-full>${esc(name)}</b><span>${[ck && (it.phone ? "Admitted on your phone" : "Device unknown"), who, it.studio, it.date].filter(Boolean).map(esc).join(" · ")}</span></div>`
    + (CK ? `<div class="vt-seen"><div class="vt-sc"><span>${CK[0]}<small>${it.busy ? "Saving…" : CK[1]}</small></span></div></div>` : it.say ? `<div class="vt-seen">${s ? `<div class="vt-sc"><b>${s.score}</b><span>${said}<small>${s.above ? "Peaks would have admitted it" : "Peaks wouldn't have admitted it"}</small></span></div>
        <div class="vt-bars">${Object.entries(w.names || vt.names).map(([a, x]) => `<div title="${esc(x)}: ${s.parts[a]} out of 100"><span>${esc(x)}</span><span class="vt-meter"><i style="width:${s.parts[a]}%"></i></span></div>`).join("")}</div>
        <p>${s.why.map(esc).join(". ")}.${s.unknown.length ? ` <em>Not measured yet: ${s.unknown.join(", ")}.</em>` : ""}</p>` : `<div class="vt-sc"><span>${said}<small>${it.busy ? "Saving…" : ""}</small></span></div>`}
        ${it.say === "yes" && !it.busy ? `<div class="ts-taps"><span>What tipped it?</span>${Object.entries(TIP).map(([g, x]) => `<button class="ts-tap" data-ts-tap="${g}" data-sid="${esc(it.scene_id)}" aria-pressed="false">${x}</button>`).join("")}</div>` : ""}</div>` : "") + sum;
  // Undo only ever comes up where "Next moment" was: never under the mouse after an answer, "Next scene" or "Finish"
  const more = it.moments.length > 1, mom = `<button class="btn vt-mo" data-vt-moment ${more ? "" : "disabled"}>Next moment ${more ? `<small>${(vt.m || 0) + 1} of ${it.moments.length}</small>` : ""}${k("N")}</button>`;
  $("#vt-acts").classList.toggle("ck", ck);
  if (ck) $("#vt-acts").innerHTML = it.say ? `<button class="btn vt-un" data-vt-undo ${it.busy ? "disabled" : ""}>Undo${k("Z")}</button>${mom}<button class="btn pri vt-wide" data-vt-on>${left ? "Next scene" : w.check.left ? `Another ${Math.min(10, w.check.left)}` : "Finish"}${k("↵")}</button>`
    : `${mom}<button class="btn" data-vt-say="skip">Skip${k("S")}</button><button class="btn" data-vt-say="out">Take it out${k("X")}</button><button class="btn" data-vt-say="better">Find a better copy${k("B")}</button><button class="btn pri" data-vt-say="good">Looks good${k("A")}</button>`;
  else $("#vt-acts").innerHTML = it.say ? `<button class="btn vt-un" data-vt-undo ${it.busy ? "disabled" : ""}>Undo${k("Z")}</button>${mom}<button class="btn pri vt-wide" ${sum ? "data-vt-next" : "data-vt-on"}>${sum ? "Next performer" : left ? "Next scene" : "Finish"}${k("↵")}</button>`
    : `${mom}<button class="btn" data-vt-say="no">Not this one${k("X")}</button><button class="btn" data-vt-say="later">Later${k("L")}</button><button class="btn pri" data-vt-say="yes">Admit${k("A")}</button>`;
  $("#vt-play").classList.toggle("said", !!it.say);
  let line = false;
  if (document.body.classList.contains("phone")) return void ($("#vt-list").innerHTML = "");        // not shown there, and it can be long
  $("#vt-list").innerHTML = w.items.map((x, i) => {
    const cut = w.line && !line && x.seen && x.seen.score < w.line ? (line = true, `<div class="vt-cut">Peaks would have stopped here</div>`) : "";
    return `${cut}<button class="vt-c ${i === vt.i ? "on" : ""} ${ck ? (x.say === "good" ? "yes" : x.say ? "no" : "") : x.say || ""}" data-vt-i="${i}" ${i === vt.i ? 'aria-current="true"' : ""}><span class="vt-im">${x.thumbs[0] ? `<img data-lsrc="${esc(x.thumbs[0])}" alt="" onerror="this.remove()">` : ""}${x.say ? `<em>${ck ? (x.say === "good" ? "✓ " : "") + VT_CK[x.say][0] : x.say === "yes" ? "✓ Admitted" : "Not this one"}</em>` : x.new ? "<em>New</em>" : ""}${x.seen ? `<strong>${x.seen.score}</strong>` : ""}</span><span class="vt-ct">${esc(x.title || "Scene " + x.scene_id)}</span></button>`;
  }).join("");
  laneWatch($("#vt-list"));
  $("#vt-list .on")?.scrollIntoView({ block: "nearest", inline: "nearest" });
}
// answering doesn't wait for Stash: they're saved in order, and the score shows when it's back
function vtSay(say) {
  if (vtCk()) return vtCheckSay(say);
  const w = vt.who, it = vtNow(); if (!it || it.busy || (say !== "undo" && it.say)) return;
  if (say === "later") {
    const i = vt.i, last = w.items.findLastIndex((x) => !x.say);
    vtSend(() => vtPost("later", { pid: it.pid, scene_id: it.scene_id })).catch((e) => toast(e.message, true));
    if (i === last) return toast("That's the last one left here");
    w.items.splice(i, 1); w.items.splice(last, 0, it);
    const nx = w.items.findIndex((x, j) => j >= i && !x.say);
    return vtGo(nx < 0 ? w.items.findIndex((x) => !x.say) : nx);
  }
  const was = { say: it.say, seen: it.seen, busy: false }, light = say === "no" && !vt.undo.some((u) => u.sid === it.scene_id && u.say === "yes");
  Object.assign(it, { say: say === "undo" ? null : say, seen: null, busy: true }); vt.sum = false;
  if (say !== "undo") vt.undo.push({ pid: w.id, sid: it.scene_id, say });
  vtDraw();
  vtSend(() => vtPost(light ? "no" : "answer", { pid: it.pid, scene_id: it.scene_id, say, ...(say === "yes" ? { by: isPhone() ? "phone" : "desk" } : {}) })).then((r) => {
    Object.assign(it, { seen: null }, r.item, { busy: false }); w.progress = r.progress; vtBadge(r.progress.new);
  }).catch((e) => { Object.assign(it, was); if (say !== "undo") vt.undo.pop(); toast(e.message, true); })
    .finally(() => { if (vt.who === w) vtDraw(); });
}
function vtSend(fn) {
  gradeQ.n++; gradeQNote();
  const p = gradeQ.chain.then(fn);
  gradeQ.chain = p.catch(() => {}).finally(() => { gradeQ.n--; gradeQNote(); });
  return p;
}
async function vtUndo() {                                      // this one if it's answered, or else the last one you answered
  let it = vtNow();
  if (vtCk()) {
    if (it && !it.say) { const i = vt.who.items.findIndex((x) => x.scene_id === vt.who.undo.at(-1)); if (i < 0) return toast("Nothing to undo"); vtGo(i); it = vtNow(); }
    if (it?.busy) await gradeQ.chain;
    return vtNow() === it ? vtCheckSay("undo") : undefined;
  }
  if (it && !it.say) {
    const u = vt.undo.at(-1); if (!u) return toast("Nothing to undo");
    if (u.pid !== vt.who.id || !vt.who.items.some((x) => x.scene_id === u.sid)) await vtWho(u.pid, u.sid);
    else vtGo(vt.who.items.findIndex((x) => x.scene_id === u.sid));
    it = vtNow(); if (!it || it.scene_id !== u.sid) return;
  }
  if (it?.busy) await gradeQ.chain;
  vt.undo = vt.undo.filter((u) => u.sid !== it.scene_id);
  if (it?.say) vtSay("undo");
}
function vtNext() {
  const w = vt.who, open = w.items.map((x, i) => [x, i]).filter(([x]) => !x.say).map(([, i]) => i);
  if (open.length) return vtGo(open.find((i) => i > vt.i) ?? open[0]);
  if (vtCk()) return w.items.some((x) => x.busy) ? undefined : w.check.left ? vtCheck() : vtBack();
  if (w.id === "new") return vtBack();
  return vtWho(w.id);                                          // done: its list again, best first
}
async function vtNextWho() { const id = vt.who?.id; await gradesSaved(); try { vt.d = await apiSoon("/api/vault", 30000); } catch (e) { return toast(e.message, true); } const p = vtFollowing(id); if (p) vtWho(p.id); else vtBack(); }
async function vtBack() { vtPlace(true); vt.seq++; vt.who = null; vt.max = vt.omax = VT_FRONT; vtShow(); $("#content").scrollTo(0, 0); await gradesSaved(); vtHome(); }
// where you are, for any device: kept when you move on, pause or leave
function vtPlace(keep = false) {
  const it = vtNow(), v = $("#vt-v"); if (!it || it.say || vtCk()) return;
  const t = v.dataset.sid === it.scene_id && v.readyState >= 1 ? v.currentTime : null, key = `${it.scene_id}@${t === null ? "" : Math.round(t)}`;
  if (vt.placed === key) return;
  vt.placed = key; vtPost("place", { pid: it.pid, scene_id: it.scene_id, t }, { keepalive: keep }).catch(() => {});
}
function vtLeave() { if (vt.who) { vtPlace(true); $("#vt-v").pause(); } }
document.addEventListener("visibilitychange", () => { if (document.hidden && vtOn()) vtPlace(true); });
addEventListener("pagehide", () => { if (vtOn()) vtPlace(true); });
$("#vt-play")?.addEventListener("click", (e) => {
  const q = (s) => e.target.closest(s), v = $("#vt-v");
  if (q("#vt-back")) return vtBack();
  if (q("[data-vt-say]")) return performance.now() - (vt.came || 0) < 400 ? undefined : vtSay(q("[data-vt-say]").dataset.vtSay);
  if (q("[data-vt-undo]")) return vtUndo();
  if (q("[data-vt-on]")) return vtNext();
  if (q("[data-vt-next]")) return vtNextWho();
  if (q("[data-vt-moment]")) return vtMoment();
  if (q("[data-vt-i]")) return vtGo(+q("[data-vt-i]").dataset.vtI);
  if (q("#vt-mute")) return vtMute();
  if (q(".vt-vol")) return;
  if (q("#vt-full")) return vtFull();
  if (q("[data-vt-full]")) { vt.full = q("[data-vt-full]").classList.toggle("full") ? vtNow().scene_id : null; return; }
  if (q(".vt-stage")) return v.paused ? v.play().catch(() => {}) : v.pause();
});
function vtFull() {
  const v = $("#vt-v"), s = $(".vt-stage");
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  else if (s.requestFullscreen) s.requestFullscreen().catch(() => {}); else v.webkitEnterFullscreen?.();       // (an iPhone only does the video itself)
}
{
  const v = $("#vt-v"), bar = $("#vt-scrub"), pp = () => { $("#vt-pp").hidden = !v.paused; };
  v?.addEventListener("timeupdate", () => { if (!vt.drag) vtTime(v.currentTime); });
  v?.addEventListener("play", pp); v?.addEventListener("pause", () => { pp(); if (vtOn()) vtPlace(); });
  const to = (e) => { const r = bar.getBoundingClientRect(); vtSeek(vtLen() * Math.min(1, Math.max(0, (e.clientX - r.left) / r.width))); };
  bar?.addEventListener("pointerdown", (e) => { vt.drag = true; bar.setPointerCapture(e.pointerId); to(e); });
  bar?.addEventListener("pointermove", (e) => { if (vt.drag) to(e); });
  for (const x of ["pointerup", "pointercancel"]) bar?.addEventListener(x, () => { vt.drag = false; });
}
document.addEventListener("keydown", (e) => {
  if (!vtOn() || !$("#viewer").hidden || !$("#cmdk").hidden || document.querySelector("dialog[open]") || e.metaKey || e.ctrlKey || e.altKey || e.target.closest("input:not([type=range]), select, textarea")) return;
  const k = e.key.toLowerCase(), it = vtNow(), v = $("#vt-v"), on = e.target.closest("#vt-play button");
  const ck = vtCk(), f = { a: () => vtSay(ck ? "good" : "yes"), x: () => vtSay(ck ? "out" : "no"), ...(ck ? { b: () => vtSay("better"), s: () => vtSay("skip") } : { l: () => vtSay("later") }), n: vtMoment, z: vtUndo, m: () => $("#vt-mute").click(), escape: () => (document.fullscreenElement ? 0 : vtBack()),
    enter: on ? null : () => { if (it?.say) (vt.sum ? vtNextWho : vtNext)(); }, " ": on ? null : () => (v.paused ? v.play().catch(() => {}) : v.pause()), f: vtFull,
    arrowright: () => vtSeek(v.currentTime + 10), arrowleft: () => vtSeek(v.currentTime - 10), ...($("#vt-vol").hidden ? {} : { arrowup: () => { vtVolume((v.muted ? 0 : rvAudio.vol) + 0.05); delete vt.vol; }, arrowdown: () => { vtVolume((v.muted ? 0 : rvAudio.vol) - 0.05); delete vt.vol; } }), j: () => vtGo(vt.i + 1), k: () => vtGo(vt.i - 1) }[k];
  if (!f || (e.repeat && !k.startsWith("arrow"))) return;
  e.preventDefault(); e.stopImmediatePropagation(); f();
}, true);
// the scenes you turned down: look through them, keep some, delete the rest. Still blind: the server doesn't
// say what any of them is graded. Everything's ticked until you untick it; only what's listed here can go
const vo = { on: false, d: null, items: [], off: new Set(), done: {}, sort: "size", seq: 0, job: null, busy: false };
const voIds = () => (vo.d?.ids || []).filter(([s]) => !vo.done[s]), voOn = () => voIds().filter(([s]) => !vo.off.has(s)), voSum = (L) => L.reduce((a, x) => a + x[2], 0);
const voItem = (sid) => vo.items.find((x) => x.scene_id === sid), voWhat = (it) => [it.res, fmtBytes(it.size), it.duration ? vtClock(it.duration) : "", it.files > 1 ? `${it.files} files` : ""].filter(Boolean).map(esc).concat(vtPic(it)).join(" · ");
async function voOpen(fresh = false) {
  vo.on = true; $("#vt-home").hidden = true; $("#vo").hidden = false;
  if (fresh && !vo.job) { vo.off.clear(); vo.d = null; }
  if (!vo.d) $("#vo").innerHTML = '<p class="dim">Loading…</p>';
  $("#content").scrollTo(0, 0);
  if (!vo.job) await voLoad();
}
async function voLoad() {
  const seq = ++vo.seq;
  try {
    await gradesSaved();
    const d = await apiSoon(`/api/vault/out?sort=${vo.sort}`, 30000);
    if (seq !== vo.seq) return;
    vo.d = d; vo.items = d.items; vo.done = {}; voDraw();
  } catch (e) { if (seq === vo.seq) { if (vo.d) toast(e.message, true); else $("#vo").innerHTML = `<p class="dim">${esc(e.message)}</p><button class="btn" data-vo-back>← Vault</button>`; } }
}
async function voMore() {
  if (vo.busy || !vo.d || vo.items.length >= vo.d.ids.length) return;
  vo.busy = true; const seq = vo.seq;
  try {
    const d = await apiSoon(`/api/vault/out?sort=${vo.sort}&offset=${vo.items.length - Object.values(vo.done).filter((x) => x).length}`, 30000);
    if (seq !== vo.seq) return;
    const known = new Set(vo.d.ids.map(([s]) => s)), have = new Set(vo.items.map((x) => x.scene_id)), more = d.items.filter((x) => known.has(x.scene_id) && !have.has(x.scene_id));
    if (!more.length) return voLoad();                       // the list changed meanwhile
    vo.items.push(...more); $("#vo-list").insertAdjacentHTML("beforeend", more.map(voCard).join("")); laneWatch($("#vo-list")); voBar();
  } catch (e) { toast(e.message, true); } finally { vo.busy = false; }
}
function voCard(it) {
  const s = it.scene_id, on = !vo.off.has(s), gone = vo.done[s], name = it.title || "Scene " + s;
  return `<article class="vo-c ${gone ? "gone" : on ? "on" : ""}" data-vo="${esc(s)}"><button class="vo-im" data-vo-see aria-label="Play ${esc(name)}">${it.thumbs[0] ? `<img data-lsrc="${esc(it.thumbs[0])}" alt="" onerror="this.remove()">` : ""}<i>▶</i></button>
    ${gone ? "" : `<label class="vo-ck"><input type="checkbox" ${on ? "checked" : ""} ${vo.job ? "disabled" : ""} aria-label="Delete ${esc(name)}"></label>`}
    <div class="vo-t"><b title="${esc(name)}">${esc(name)}</b><span>${it.performers.map(esc).join(", ") || "Nobody named"}</span><span>${voWhat(it)}</span></div>
    <div class="vo-b">${gone ? `<em>${gone === "keep" ? "Kept" : "In the vault"}</em><button class="btn sm" data-vo-undo>Undo</button>` : voActs(it)}</div></article>`;
}
const voActs = (it) => `<button class="btn sm" data-vo-keep ${vo.job ? "disabled" : ""}>Keep</button>${it.pid ? `<button class="btn sm" data-vo-in ${vo.job ? "disabled" : ""}>Put it in the vault</button>` : ""}`;
function voDraw() {
  const n = vo.d.ids.length;
  $("#vo").innerHTML = `<div class="vt-h"><button class="btn" data-vo-back>← Vault</button><b>Turned down</b></div>
    ${n ? `<p class="cap">Scenes you answered “Not this one” to. Untick any you want to leave for now. Keep takes a scene off this list for good.</p>
    <div class="vo-bar" id="vo-bar"></div><div class="vo-list" id="vo-list">${vo.items.map(voCard).join("")}</div><div id="vo-end"></div>` : `<p class="dim">Nothing here. Scenes you answer “Not this one” to will show up on this list.</p>`}`;
  voBar(); laneWatch($("#vo"));
  if (n) new IntersectionObserver((e, o) => { if (!$("#vo-end")?.isConnected || vo.d === null) return o.disconnect(); if (e.some((x) => x.isIntersecting)) voMore(); }, { root: $("#content"), rootMargin: "1200px" }).observe($("#vo-end"));
}
function voBar() {
  const box = $("#vo-bar"); if (!box) return;
  const all = voIds(), on = voOn(), p = vo.job?.progress;
  box.innerHTML = vo.job ? `<span><b>Deleting</b> ${p?.total ? `${p.done.toLocaleString()} of ${p.total.toLocaleString()}` : "…"}</span><span class="vt-meter"><i style="width:${p?.total ? 100 * p.done / p.total : 0}%"></i></span><button class="btn" data-vo-stop ${vo.job.stopping ? "disabled" : ""}>${vo.job.stopping ? "Stopping…" : "Stop"}</button>`
    : `<span class="vo-n"><b>${on.length.toLocaleString()}</b> of ${all.length.toLocaleString()} ticked, ${fmtBytes(voSum(on))}</span><button class="btn" data-vo-all="${on.length ? 0 : 1}">${on.length ? "Untick all" : "Tick all"}</button>
      <select id="vo-sort" aria-label="Order"><option value="size">Biggest first</option><option value="performer">By performer</option><option value="when">Latest answer first</option></select>
      <button class="btn danger" data-vo-del ${on.length && vo.d.capable ? "" : "disabled"}>🗑 Delete ${plural(on.length, "scene")}</button>${vo.d.capable ? "" : "<small>This version of Stash can't delete scenes. Update Stash to use this.</small>"}`;
  if ($("#vo-sort")) $("#vo-sort").value = vo.sort;
}
function voRedraw(s) { const el = document.querySelector(`[data-vo="${CSS.escape(s)}"]`), it = voItem(s); if (el && it) { el.outerHTML = voCard(it); laneWatch($("#vo-list")); } voBar(); }
// keep it, or admit it after all: at once on the page, saved in order behind it
function voSet(s, what) {
  const it = voItem(s), was = vo.done[s]; if (!it || vo.job) return;
  if (what) vo.done[s] = what; else delete vo.done[s];
  const send = what === "keep" ? () => vtPost("keep", { scene_id: s }) : what === "in" ? () => vtPost("answer", { pid: it.pid, scene_id: s, say: "yes" })
    : was === "keep" ? () => vtPost("keep", { scene_id: s, keep: false }) : async () => { await vtPost("answer", { pid: it.pid, scene_id: s, say: "undo" }); await vtPost("answer", { pid: it.pid, scene_id: s, say: "no" }); };
  voRedraw(s);
  vtSend(send).catch((e) => { if (was) vo.done[s] = was; else delete vo.done[s]; voRedraw(s); toast(e.message, true); });
}
function voSee(s) {
  const it = voItem(s), dlg = $("#vo-play"); if (!it) return;
  dlg.dataset.sid = s;
  dlg.innerHTML = `<video controls playsinline autoplay preload="auto"></video><div class="vo-m">${it.moments.slice(0, it.thumbs.length).map((t, i) => `<button data-vo-at="${t}" aria-label="Go to ${vtClock(t)}"><img src="${esc(it.thumbs[i])}" alt="" onerror="this.remove()"><span>${vtClock(t)}</span></button>`).join("")}</div>
    <h2 id="vo-pt">${esc(it.title || "Scene " + s)}</h2><p class="dim">${[it.performers.map(esc).join(", "), esc(it.studio), esc(it.date)].filter(Boolean).join(" · ")}<br>${voWhat(it)}</p>
    <div class="row">${vo.done[s] || vo.job ? "" : `<label class="check"><input type="checkbox" data-vo-tick ${vo.off.has(s) ? "" : "checked"}> Delete</label>${voActs(it)}`}<span class="grow"></span><button class="btn pri" data-vo-close>Close</button></div>`;
  const v = dlg.querySelector("video"); v.volume = rvAudio.vol; v.muted = rvAudio.muted || !rvAudio.vol;
  let set = `${v.volume} ${v.muted}`;                       // what we set it to: anything else is you
  v.onvolumechange = () => { if (`${v.volume} ${v.muted}` === set || !v.src) return; set = `${v.volume} ${v.muted}`; rvAudio.muted = v.muted || !v.volume; if (v.volume) rvAudio.vol = v.volume; rvApplyAudio(); };
  v.src = sceneStreamUrl(it.stream); v.onloadedmetadata = () => { v.currentTime = Math.min(it.moments[0] ?? 0, Math.max(0, (v.duration || 1e9) - 1)); v.play().catch(() => { set = `${v.volume} true`; v.muted = true; v.play().catch(() => {}); }); };
  dlg.showModal();
}
function voSure() {
  const on = voOn(), seen = new Set(vo.items.map((x) => x.scene_id)), not = on.filter(([s]) => !seen.has(s)).length, dlg = $("#vo-sure"); if (!on.length) return;
  dlg.innerHTML = `<h2 id="vo-st">Delete ${plural(on.length, "scene")}?</h2><p><b>${fmtBytes(voSum(on))}</b> of video files will be deleted from your disk. This is permanent: Peaks can't bring them back.</p>
    <p>Some of them may be scenes you graded highly.${not ? ` <b>You haven't scrolled down to ${not.toLocaleString()} of them yet.</b>` : ""}</p>
    <div class="row"><button class="btn danger" data-vo-yes>🗑 Delete ${plural(on.length, "scene")}</button><button class="btn" data-vo-no>Cancel</button></div>`;
  dlg.querySelector("[data-vo-yes]").onclick = () => { dlg.close(); voDelete(on.map(([s, f]) => [s, f])); };
  dlg.querySelector("[data-vo-no]").onclick = () => dlg.close();
  dlg.showModal(); dlg.querySelector("[data-vo-no]").focus();
}
async function voDelete(items) {
  if (vo.job) return;
  vo.job = {}; vo.seq++; voDraw();
  try {
    await gradesSaved();
    const job = await api("/api/vault/out/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ items, confirm: true }) });
    vo.job.id = job.id;
    const j = await waitJob(job.id, (x) => { vo.job.progress = x.progress; if (vo.on) voBar(); }), r = j.result;
    if (!r) throw new Error(j.error || "It was stopped");
    const left = r.stayed.reduce((a, [n]) => a + n, 0);
    toast([`Deleted ${plural(r.deleted, "scene")}, ${fmtBytes(r.freed_bytes)} freed`, ...r.stayed.map(([n, w]) => `${n} stayed: ${w}`), r.unsaved ? `${r.unsaved} stayed: what Peaks learned from them couldn't be saved` : "",
      r.failed > r.unsaved ? `${r.failed - r.unsaved} couldn't be deleted by Stash` : "", !left && !r.failed && r.deleted < r.asked ? "Stopped. The rest are still here" : ""].filter(Boolean).join(". "), !!r.failed);
  } catch (e) { toast(e.message, true); }
  vo.job = null;
  if (vo.on) await voLoad(); else vo.d = null;
}
function voBack() { vo.on = false; vo.seq++; $("#vo").hidden = true; $("#vt-home").hidden = false; $("#content").scrollTo(0, 0); gradesSaved().then(vtHome); }
$("#vo")?.addEventListener("click", (e) => {
  const q = (s) => e.target.closest(s), s = q("[data-vo]")?.dataset.vo;
  if (q("[data-vo-back]")) return voBack();
  if (q("[data-vo-see]")) return voSee(s);
  if (q("[data-vo-keep]")) return voSet(s, "keep");
  if (q("[data-vo-in]")) return voSet(s, "in");
  if (q("[data-vo-undo]")) return voSet(s, null);
  if (q("[data-vo-del]")) return voSure();
  if (q("[data-vo-stop]")) { if (vo.job?.id) { vo.job.stopping = true; voBar(); api(`/api/jobs/${vo.job.id}/cancel`, { method: "POST" }).catch((x) => toast(x.message, true)); } return; }
  const all = q("[data-vo-all]");
  if (all) { if (+all.dataset.voAll) vo.off.clear(); else voIds().forEach(([x]) => vo.off.add(x)); vo.items.forEach((x) => { const c = document.querySelector(`[data-vo="${CSS.escape(x.scene_id)}"]`), on = !vo.off.has(x.scene_id); if (c && !vo.done[x.scene_id]) { c.classList.toggle("on", on); c.querySelector(".vo-ck input").checked = on; } }); voBar(); }
});
function voTick(s, on) { if (on) vo.off.delete(s); else vo.off.add(s); const c = document.querySelector(`[data-vo="${CSS.escape(s)}"]`); if (c) { c.classList.toggle("on", on); const b = c.querySelector(".vo-ck input"); if (b) b.checked = on; } voBar(); }
$("#vo")?.addEventListener("change", (e) => {
  if (e.target.id === "vo-sort") { vo.sort = e.target.value; return void voLoad(); }
  if (e.target.closest(".vo-ck")) voTick(e.target.closest("[data-vo]").dataset.vo, e.target.checked);
});
{
  const dlg = $("#vo-play");
  dlg?.addEventListener("click", (e) => {
    const q = (s) => e.target.closest(s), s = dlg.dataset.sid;
    if (e.target === dlg || q("[data-vo-close]")) return dlg.close();
    if (q("[data-vo-at]")) { const v = dlg.querySelector("video"); v.currentTime = +q("[data-vo-at]").dataset.voAt; v.play().catch(() => {}); }
    if (q("[data-vo-keep]")) { dlg.close(); voSet(s, "keep"); }
    if (q("[data-vo-in]")) { dlg.close(); voSet(s, "in"); }
  });
  dlg?.addEventListener("change", (e) => { if (e.target.matches("[data-vo-tick]")) voTick(dlg.dataset.sid, e.target.checked); });
  dlg?.addEventListener("close", () => { const v = dlg.querySelector("video"); if (v) { v.pause(); v.removeAttribute("src"); v.load(); } dlg.innerHTML = ""; });
}
document.addEventListener("click", (e) => { if (e.target.closest("#pd-vault")) { const id = $("#pd-cx")?.dataset.pid; if (id) vtWho(id); } });

// (last, so every page's code is defined before the first route runs)
// land on the page in the URL (#/catalogue …), else For You — the home page
refreshSidebar(0);   // sidebar counts from the start, not only once the Catalogue opens
go((location.hash.match(/^#\/(\w+)/) || [])[1] || "foryou");
window.addEventListener("hashchange", () => {
  const v = (location.hash.match(/^#\/(\w+)/) || [])[1];
  if (v && !$("#" + v)?.classList.contains("active")) go(v);
});


// --- crash forensics: if the previous run ended abruptly, say how -----------------
async function loadCrashReport() {
  const card = $("#crash-card"); if (!card) return;
  let d;
  try { d = await api("/api/crash-report"); } catch { return; }
  const fixes = d.repairs || [];
  card.hidden = !d.abrupt && !fixes.length;
  if (card.hidden) return;
  const fixNote = fixes.map(r => r.kept != null
      ? `Repaired <b>${esc(r.file)}</b> — two saves had overlapped; kept ${r.kept.toLocaleString()} ${r.file.startsWith("labels") ? "ratings" : "entries"} (the last complete save). The damaged copy is <code>${esc(r.damaged_copy)}</code> beside it.`
      : `<b>${esc(r.file)}</b> couldn't be read, so it was set aside as <code>${esc(r.damaged_copy)}</code> and Peaks started fresh for that file.`)
    .map(t => `<p class="cap">🩹 ${t}</p>`).join("");
  if (!d.abrupt) {
    card.innerHTML = `<div class="row between"><h3>Damaged file repaired</h3>
        <button class="btn sm ghost" id="btn-crash-dismiss">Dismiss</button></div>${fixNote}`;
  } else
  card.innerHTML = `${fixNote}<div class="row between"><h3 class="warn">⚠ The previous run ended abruptly</h3>
      <span class="row"><a class="btn sm ghost" href="/api/crashlog" download>⬇ crash.log</a>
      <button class="btn sm ghost" id="btn-crash-dismiss">Dismiss</button></span></div>
    <p class="cap">Started ${esc(d.started || "?")} · last sign of life ${esc(d.ended_after || "?")} · <b>${esc(d.kind)}</b>.
      Run <code>docker inspect -f '{{.State.OOMKilled}} {{.State.ExitCode}}' &lt;peaks&gt;</code> too
      (true / 137 = out of memory · 139 = segfault).</p>
    ${d.trace ? `<pre class="log">${esc(d.trace)}</pre>` : ""}
    ${(d.last_health || []).length ? `<details class="howto"><summary>Last health readings before it stopped</summary>
      <pre class="log">${esc(d.last_health.join("\n"))}</pre></details>` : ""}`;
  $("#btn-crash-dismiss").onclick = async () => {
    try { await api("/api/crash-report/dismiss", { method: "POST" }); } catch {}
    card.hidden = true;
  };
}


// --- Upgrades: better copies of your keepers, found through Prowlarr ---------------
const upg = { data: null, tab: "found", open: new Set() };
async function openUpgrades() {
  $("#upg-status").textContent = "loading…";
  try { await swr("/api/upgrades", (d) => { upg.data = d; renderUpgrades(); }); }
  catch (e) { $("#upg-list").innerHTML = `<p class="dim">${esc(e.message)}</p>`; }
}
function upgSize(b) { return b ? fmtBytes(b) : "size ?"; }
function upgRelHTML(c, r, best) {
  const age = c.age != null ? ` · ${c.age} d old` : "";
  return `<div class="upg-rel ${best ? "best" : ""}">
    <div class="upg-rel-t" title="${esc(c.title)}">${esc(c.title)}</div>
    <div class="small"><b>${c.height ? c.height + "p" : "?"}</b> · ${upgSize(c.size)}${r.size && c.size ? ` <span class="muted">(${(c.size / r.size).toFixed(1)}× yours)</span>` : ""} ·
      <span class="upg-seed" title="seeders / leechers">▲ ${c.seeders} / ▼ ${c.leechers ?? 0}</span> · ${esc(c.indexer || "?")}${age}
      ${c.info_url ? ` · <a href="${esc(c.info_url)}" target="_blank" rel="noopener">details</a>` : ""}</div>
    <button class="${best ? "primary" : "ghost"} sm upg-grab" data-guid="${esc(c.guid)}">⬇ Grab</button>
  </div>`;
}
function upgCardHTML(r) {
  const q = r.quality || {};
  const yours = `<div class="upg-yours">
      <img class="cat-cover" data-lsrc="/api/scene/${encodeURIComponent(r.scene_id)}/cover" onerror="this.style.visibility='hidden'" />
      <div><div><b>${esc(r.title || "Scene " + r.scene_id)}</b> ${tierBadge(r.rating100, r.o_counter, { vr: r.vr })}</div>
        <div class="dim small">${esc(r.studio || "")}${r.date ? " · " + esc(r.date) : ""}</div>
        <div class="small">Yours: <b>${esc(q.res || "?")}</b> · ${q.mbps != null ? q.mbps + " Mbps · " : ""}${upgSize(r.size)}</div>
        ${r.picture ? `<div>${picChipHTML(r.picture, { long: true })}</div>` : ""}
        <div class="upg-why">${(r.reasons || []).map((x) => `<span class="upg-reason">${esc(x)}</span>`).join("")}</div></div></div>`;
  let side = "";
  if (r.state === "found" && r.found.length) {
    const more = r.found.length - 1, open = upg.open.has(r.scene_id);
    side = upgRelHTML(r.found[0], r, true) +
      (more ? (open ? r.found.slice(1).map((c) => upgRelHTML(c, r, false)).join("")
        : `<button class="ghost sm upg-more">+${more} more release${more > 1 ? "s" : ""}</button>`) : "");
  } else if (r.state === "grabbed" || r.state === "stalled") {
    const g = r.grabbed || {};
    side = `<div class="upg-rel"><div class="upg-rel-t" title="${esc(g.title || "")}">${esc(g.title || "")}</div>
      <div class="small">${r.state === "stalled" ? '<b class="warn">Hasn\'t arrived after 14 days</b>' : "Grabbed"} ${g.at ? new Date(g.at * 1000).toLocaleDateString() : ""} · ${g.height ? g.height + "p" : ""} · ${upgSize(g.size)}</div>
      ${r.state === "stalled" ? '<button class="ghost sm upg-retry">↻ Pick another release</button>' : '<div class="faint small">Comes in through the seedbox pull; then Duplicates pairs it with your copy.</div>'}</div>`;
  } else if (r.state === "arrived") {
    side = `<div class="upg-rel"><b>✓ Arrived</b><div class="small dim">The new copy is in your library next to the old one.</div>
      <button class="primary sm" data-go="dupes">⧉ Compare and keep the better copy</button></div>`;
  } else {
    side = `<div class="upg-rel"><div class="small dim">${r.searched_at ? `Searched ${new Date(r.searched_at * 1000).toLocaleDateString()} — nothing healthy and better yet.` : "Not searched yet."}</div>
      <button class="ghost sm upg-search">⌕ Search now</button></div>`;
  }
  return `<div class="upg-card" data-sid="${esc(r.scene_id)}">${yours}<div class="upg-side">${side}</div>
    <div class="upg-acts">${r.state === "arrived" ? "" : `<button class="ghost sm upg-dismiss" title="Leave this scene as it is">Not interested</button>`}
      ${r.studio ? `<button class="ghost sm upg-exclude" title="Some studios' 4K isn't worth it">Never upgrade ${esc(r.studio)}</button>` : ""}</div></div>`;
}
function renderUpgrades() {
  const d = upg.data; if (!d) return;
  for (const t of ["found", "wanted", "grabbed", "arrived"]) { const n = $("#upg-n-" + t); if (n) n.textContent = (d[t] || []).length || ""; }
  document.querySelectorAll("#upg-tabs [data-t]").forEach((b) => b.classList.toggle("on", b.dataset.t === upg.tab));
  if (upg.tab === "discover") return renderDiscover();
  $("#upg-status").textContent = d.configured
    ? (d.settings.auto ? `searching ${d.settings.per_day} a day` : "automatic search off") +
      (d.last_pass ? ` · last search ${new Date(d.last_pass * 1000).toLocaleString()}` : "")
    : "Prowlarr isn't set up yet";
  const list = d[upg.tab] || [];
  const empty = {
    found: d.configured ? "No upgrades found yet. Peaks searches a few Wanted scenes a day — or press <b>Search now</b>."
      : 'Connect Prowlarr first: <button class="btn sm" data-go="dashboard" data-sec="upgrades">⚙ Settings → Upgrades</button>',
    wanted: "Every keeper has a good enough copy. 🎉", grabbed: "Nothing grabbed and on its way.", arrived: "Nothing arrived yet.",
  }[upg.tab];
  $("#upg-list").innerHTML = list.length ? list.map(upgCardHTML).join("") : `<div class="empty">${empty}</div>`;
}
$("#upg-tabs")?.addEventListener("click", (e) => {
  const b = e.target.closest("[data-t]"); if (!b) return;
  upg.tab = b.dataset.t;
  if (upg.tab === "discover") { openDiscover(); document.querySelectorAll("#upg-tabs [data-t]").forEach((x) => x.classList.toggle("on", x === b)); }
  else renderUpgrades();
});
// --- Discover: StashDB scenes from your favourites that you don't have --------------------
const disc = { data: null, open: new Set() };
async function openDiscover() {
  $("#upg-list").innerHTML = '<p class="dim">Loading…</p>';
  try { disc.data = await api("/api/discover"); } catch (e) { $("#upg-list").innerHTML = `<p class="dim">${esc(e.message)}</p>`; return; }
  renderDiscover();
}
function discCardHTML(x) {
  const rel = (x.releases || []);
  const side = x.state === "grabbed" ? `<div class="upg-rel"><b>✓ Grabbed</b><div class="small dim">Comes in through the seedbox pull.</div></div>`
    : rel.length ? upgRelHTML(rel[0], {}, true).replace("upg-grab", "disc-grab") + (rel.length > 1 ? (disc.open.has(x.id)
      ? rel.slice(1).map((c) => upgRelHTML(c, {}, false).replace("upg-grab", "disc-grab")).join("")
      : `<button class="ghost sm disc-more">+${rel.length - 1} more</button>`) : "")
    : `<div class="upg-rel"><div class="small dim">${x.searched_at ? "Prowlarr has nothing healthy for it yet." : "Not looked for yet."}</div>
        <button class="ghost sm disc-find">⌕ Find on Prowlarr</button></div>`;
  return `<div class="upg-card" data-did="${esc(x.id)}">
    <div class="upg-yours">${x.image ? `<img class="cat-cover" loading="lazy" referrerpolicy="no-referrer" src="${esc(x.image)}" onerror="this.style.visibility='hidden'" />` : ""}
      <div><div><b>${esc(x.title || "Untitled")}</b></div>
        <div class="dim small">${esc(x.studio || "")}${x.date ? " · " + esc(x.date) : ""}${x.duration ? " · " + fmt(x.duration) : ""}</div>
        <div class="small">${esc((x.performers || []).join(", "))}</div>
        <div class="upg-why">${(x.because || []).map((b) => `<span class="upg-reason">♥ ${esc(b)}</span>`).join("")}
          ${x.url ? `<a class="small" href="${esc(x.url)}" target="_blank" rel="noopener">studio page</a>` : ""}</div></div></div>
    <div class="upg-side">${side}</div>
    <div class="upg-acts"><button class="ghost sm disc-dismiss" title="Not interested — it won't be shown again">Not interested</button></div></div>`;
}
function renderDiscover() {
  const d = disc.data; if (!d) return;
  const n = $("#upg-n-discover"); if (n) n.textContent = d.total || "";
  const head = `<div class="row between disc-head"><span class="small dim">${d.at ? `Updated ${new Date(d.at * 1000).toLocaleString()} · ${plural(d.total, "scene")} you don't have` : "Not built yet."}
      ${d.favourites ? ` · from ${plural(d.favourites.performers.length, "favourite performer")} and ${plural(d.favourites.studios.length, "studio")}` : ""}</span>
    <button class="btn sm" id="disc-refresh" ${d.running ? "disabled" : ""}>${d.running ? "Refreshing…" : "↻ Refresh from StashDB"}</button></div>
    ${(d.unlinked || []).length ? `<p class="faint small">Not linked to StashDB in your Stash (so skipped): ${esc(d.unlinked.slice(0, 12).join(", "))}${d.unlinked.length > 12 ? "…" : ""} — identify them in Stash to include them.</p>` : ""}
    ${(d.errors || []).length ? `<p class="small warn">${esc(d.errors[0])}${d.errors.length > 1 ? ` (+${d.errors.length - 1} more)` : ""}</p>` : ""}`;
  $("#upg-list").innerHTML = head + ((d.items || []).length ? d.items.map(discCardHTML).join("")
    : `<div class="empty">${d.at ? "Nothing new from your favourites." : "Press <b>Refresh from StashDB</b>: Peaks lists your favourites' scenes you don't have, best fit first."}</div>`);
}
$("#upg-list")?.addEventListener("click", async (e) => {
  if (e.target.closest("#disc-refresh")) {
    try { const j = await api("/api/discover/refresh", { method: "POST" }); toast("Looking on StashDB…");
      await waitJob(j.id, () => {}); } catch (err) { toast(err.message, true); }
    return openDiscover();
  }
  const card = e.target.closest("[data-did]"); if (!card) return;
  const id = card.dataset.did, x = (disc.data.items || []).find((i) => i.id === id); if (!x) return;
  const b = e.target.closest("button"); if (!b) return;
  try {
    if (b.classList.contains("disc-more")) { disc.open.add(id); return renderDiscover(); }
    if (b.classList.contains("disc-find")) {
      b.disabled = true; b.textContent = "Searching…";
      const r = await api(`/api/discover/${encodeURIComponent(id)}/search`, { method: "POST" });
      toast(r.releases.length ? `Found ${plural(r.releases.length, "healthy release")}` : "Nothing healthy on Prowlarr yet");
    } else if (b.classList.contains("disc-grab")) {
      const c = x.releases.find((r) => r.guid === b.dataset.guid);
      if (!confirm(`Grab this release?\n\n${c.title}\n${c.height || "?"}p · ${upgSize(c.size)} · ${c.seeders} seeders · ${c.indexer}\n\nPeaks adds it to your seedbox qBittorrent; the next pull brings it home.`)) return;
      b.disabled = true; b.textContent = "Grabbing…";
      const g = await api(`/api/discover/${encodeURIComponent(id)}/grab`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ guid: c.guid }) });
      toast(`Added to qBittorrent${g.category ? ` (category ${g.category})` : ""}`);
    } else if (b.classList.contains("disc-dismiss")) {
      await api(`/api/discover/${encodeURIComponent(id)}/dismiss`, { method: "POST" });
    }
  } catch (err) { toast(err.message, true); }
  openDiscover();
}, true);
$("#upg-list")?.addEventListener("click", async (e) => {
  const card = e.target.closest(".upg-card"); if (!card) return;
  const sid = card.dataset.sid, all = ["found", "wanted", "grabbed", "arrived"].flatMap((t) => upg.data[t]);
  const r = all.find((x) => x.scene_id === sid); if (!r) return;
  const btn = e.target.closest("button"); if (!btn) return;
  try {
    if (btn.classList.contains("upg-more")) { upg.open.add(sid); renderUpgrades(); return; }
    if (btn.classList.contains("upg-grab")) {
      const c = r.found.find((x) => x.guid === btn.dataset.guid);
      if (!confirm(`Grab this release?\n\n${c.title}\n${c.height || "?"}p · ${upgSize(c.size)} · ${c.seeders} seeders · ${c.indexer}\n\nPeaks adds it to your seedbox qBittorrent; the next pull brings it home.`)) return;
      btn.disabled = true; btn.textContent = "Grabbing…";
      const g = await api("/api/upgrades/grab", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scene_id: sid, guid: c.guid }) });
      toast(`Added to qBittorrent${g.category ? ` (category ${g.category})` : ""} — the next pull brings it home`);
    } else if (btn.classList.contains("upg-search")) {
      btn.disabled = true; btn.textContent = "Searching…";
      const out = await api(`/api/upgrades/search/${encodeURIComponent(sid)}`, { method: "POST" });
      toast(out.found.length ? `Found ${plural(out.found.length, "healthy upgrade")}` : "Nothing healthy and better yet");
      if (out.found.length) upg.tab = "found";
    } else if (btn.classList.contains("upg-dismiss")) {
      await api(`/api/upgrades/dismiss/${encodeURIComponent(sid)}`, { method: "POST" });
    } else if (btn.classList.contains("upg-retry")) {
      await api(`/api/upgrades/retry/${encodeURIComponent(sid)}`, { method: "POST" });
    } else if (btn.classList.contains("upg-exclude")) {
      if (!confirm(`Never look for upgrades of ${r.studio} scenes?\n\n(You can undo this in Settings → Upgrades.)`)) return;
      await api("/api/upgrades/exclude-studio", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ studio: r.studio }) });
      toast(`${r.studio} won't be upgraded`);
    } else return;
  } catch (err) { toast(err.message, true); }
  openUpgrades(); refreshSidebar();
});
$("#btn-upg-run")?.addEventListener("click", async () => {
  const b = $("#btn-upg-run"); b.disabled = true;
  try {
    const job = await api("/api/upgrades/run", { method: "POST" });
    const j = await waitJob(job.id, (x) => {
      const p = x.progress || {};
      $("#upg-status").textContent = `searching ${p.done ?? 0}/${p.total ?? "?"}…`;
    }, 2000);
    if (j.status === "error") throw new Error(j.error);
    toast(`Searched ${plural(j.result.searched, "scene")} · ${plural(j.result.found, "upgrade")} found`);
  } catch (err) { toast(err.message, true); }
  b.disabled = false; openUpgrades(); refreshSidebar();
});
// --- Settings → Upgrades ---
let upgEx = [];
async function loadUpgSettings() {
  let s;
  try { s = await api("/api/upgrades/settings"); } catch { return; }
  $("#upg-url").value = s.url || ""; $("#upg-key").value = s.api_key || "";
  $("#upg-seed").value = s.min_seeders; $("#upg-auto").checked = !!s.auto;
  $("#upg-per").value = s.per_day; $("#upg-days").value = s.research_days;
  upgEx = s.excluded_studios || []; renderUpgEx();
  const qc = $("#upg-qcat");
  if (qc) {
    const opts = [...new Set([...(s.qbt_choices || []), s.qbt_category].filter(Boolean))];
    qc.innerHTML = opts.length ? opts.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("")
      : '<option value="">(set up Seedbox jobs categories first)</option>';
    qc.value = s.qbt_category || s.qbt_effective || "";
  }
}
function renderUpgEx() {
  $("#upg-ex").innerHTML = upgEx.length ? upgEx.map((x, i) => `<span class="cat-chip">${esc(x)} <button class="x" data-i="${i}" title="Remove">✕</button></span>`).join("")
    : '<span class="faint small">None — every studio is searched.</span>';
}
$("#upg-ex")?.addEventListener("click", (e) => {
  const b = e.target.closest("[data-i]"); if (!b) return;
  upgEx.splice(+b.dataset.i, 1); renderUpgEx();
});
$("#upg-ex-btn")?.addEventListener("click", () => {
  const v = $("#upg-ex-add").value.trim(); if (!v) return;
  if (!upgEx.some((x) => x.toLowerCase() === v.toLowerCase())) upgEx.push(v);
  $("#upg-ex-add").value = ""; renderUpgEx();
});
async function saveUpgSettings() {
  return api("/api/upgrades/settings", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url: $("#upg-url").value.trim(), api_key: $("#upg-key").value,
      min_seeders: +$("#upg-seed").value || 5, auto: $("#upg-auto").checked, per_day: +$("#upg-per").value || 40,
      research_days: +$("#upg-days").value || 14, excluded_studios: upgEx,
      qbt_category: $("#upg-qcat") ? $("#upg-qcat").value : undefined }) });
}
$("#upg-save")?.addEventListener("click", async () => {
  try { await saveUpgSettings(); $("#upg-save-status").textContent = "Saved"; loadUpgSettings(); }
  catch (e) { $("#upg-save-status").textContent = e.message; }
});
$("#upg-test")?.addEventListener("click", async () => {
  const out = $("#upg-test-out"); out.textContent = "Testing…";
  try {
    await saveUpgSettings();
    const r = await api("/api/upgrades/test", { method: "POST" });
    out.innerHTML = r.ok
      ? `✓ Connected · ${plural(r.indexers.length, "indexer")}: ${esc(r.indexers.map((i) => i.name + (i.enabled ? "" : " (off)")).join(", ") || "none")}` +
        (r.warnings.length ? `<br>Prowlarr says: ${esc(r.warnings.join(" · "))}` : "")
      : `✗ ${esc(r.error)}`;
    loadUpgSettings();
  } catch (e) { out.textContent = "✗ " + e.message; }
});

// one scene, from its card: search Prowlarr now
async function searchUpgrade(r, btn) {
  if (!r) return;
  btn.disabled = true; btn.textContent = "Searching…";
  try {
    const out = await api(`/api/upgrades/search/${encodeURIComponent(r.scene_id)}`, { method: "POST" });
    if (out.found.length) {
      btn.textContent = `⬆ ${plural(out.found.length, "upgrade")} found`;
      toast(`${plural(out.found.length, "healthy upgrade")} for ${r.title} — see Upgrades`);
      refreshSidebar();
    } else { btn.textContent = "No better copy yet"; }
  } catch (err) { toast(err.message, true); btn.textContent = "⬆ Better copy?"; btn.disabled = false; }
}


// --- the seedbox jobs Peaks runs (pull / purge / report) ----------------------------
const SJ_LABEL = { pull: "Pull new files", purge: "Purge confirmed torrents", report: "Daily report" };
function sjReportHTML(r) {
  if (!r) return '<div class="faint small">No report yet — the first one comes at the report time, or press Run now.</div>';
  const c = r.came_in, gb = (b) => (b / 1e9).toFixed(1) + " GB";
  const cats = Object.entries(c.by_category || {}).map(([k, v]) => `${esc(k)}: ${v.files} (${gb(v.bytes)})`).join(" · ");
  return `<div class="sj-report ${r.ok ? "" : "warn"}">
    <div><b>${r.ok ? "All good" : "Needs attention"}</b> <span class="faint">· ${esc(new Date(r.at * 1000).toLocaleString())}</span></div>
    ${r.issues.length ? `<ul>${r.issues.map((i) => `<li>${esc(i)}</li>`).join("")}</ul>` : ""}
    <div class="sb-kv"><span>Came in (24 h)</span><span><b>${plural(c.files, "file")}</b> · ${gb(c.bytes)}${cats ? ` <span class="faint">(${cats})</span>` : ""}</span>
      <span>In your library</span><span>${c.in_stash} in Stash · ${c.identified} identified · ${c.graded} graded · ${c.unreviewed} unreviewed${c.not_in_stash_yet ? ` · ${c.not_in_stash_yet} not in Stash yet` : ""}</span>
      <span>Pull</span><span>${r.pull.ok} ok · ${r.pull.failed} failed</span>
      <span>Purge</span><span>${r.purge.runs ? (r.purge.mode === "dry run" ? "dry run" : `${plural(r.purge.deleted, "torrent")} deleted · ${gb(r.purge.freed_bytes)} freed`) : "didn't run"}</span></div></div>`;
}
async function loadSeedJobs() {
  const box = $("#sb-jobs .sb-body"); if (!box) return;
  let d;
  try { d = await api("/api/seedjobs"); } catch (e) { box.innerHTML = sbNA(e.message); return; }
  const now = Date.now() / 1000;
  const p = d.purge, lp = d.last_purge;
  const row = (k) => {
    const why = d.ready[k];
    const extra = k === "purge"
      ? ` <span class="sb-pill ${p.dry ? "yellow" : "green"}">${p.dry ? (p.mode === "auto" && p.dry_days_left != null ? `dry run · live in ${p.dry_days_left.toFixed(1)} d` : "dry run") : "live"}</span>` +
        (lp ? ` <span class="faint small">last: ${lp.dry ? "would delete" : "deleted"} ${plural(lp.delete, "torrent")} (${(lp.freed_bytes / 1e9).toFixed(1)} GB) · kept ${lp.kept}</span>` : "")
      : "";
    return `<div class="sj-job"><div><b>${SJ_LABEL[k]}</b>${extra}
        <div class="small dim">${d.settings[k + "_on"] ? (k === "pull" ? `every ${d.settings.pull_every_min} min` : `daily at ${d.settings[k + "_at"]}`) : "off"} · last ${sbWhen(d.last[k], now)}</div>
        ${why && k !== "report" ? `<div class="small warn">${esc(why)}</div>` : ""}</div>
      <button class="btn sm sj-run" data-k="${k}" ${why && k !== "report" ? "disabled" : ""}>▶ Run now</button></div>`;
  };
  const alerts = (d.alerts || []).slice(-4).reverse().map((a) =>
    `<div class="sj-alert ${a.level}">${esc(new Date(a.at * 1000).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" }))} · ${esc(a.text)}</div>`).join("");
  const warn = (d.warnings || []).map((w) => `<div class="sj-alert alert">⚠ ${esc(w)}</div>`).join("") +
    (d.ingest_pending && d.ingest_pending.paths && d.ingest_pending.paths.length
      ? `<div class="sj-alert ok">Waiting to ingest new files in ${esc(d.ingest_pending.paths.join(", "))}</div>` : "");
  sjLast = d;
  box.innerHTML = warn + (!d.settings.cutover ? `<div class="sj-alert warning">Not taken over yet — the Unraid scripts are still in charge. Switch them off, then tick the box in <a href="#" data-go="dashboard" data-sec="seedjobs">Settings → Seedbox jobs</a>.</div>` : "") +
    ["pull", "purge", "report"].map(row).join("") +
    `<h4>Latest report</h4>${sjReportHTML(d.report)}` + (alerts ? `<h4>Recent</h4>${alerts}` : "");
}
// Whisparr's stuck imports — why it sends "needs help importing" (read-only)
async function loadWhisparrStuck(refresh = false) {
  const box = $("#sb-whisparr .sb-body"); if (!box) return;
  let d;
  try { d = await api("/api/whisparr/stuck" + (refresh ? "?refresh=true" : "")); }
  catch (e) { box.innerHTML = sbNA(e.message); return; }
  const gb = (b) => (b / 1e9).toFixed(1) + " GB";
  const clash = d.clash ? `<div class="sj-alert alert">⚠ Peaks' grabs go into qBittorrent category <b>${esc(d.clash)}</b>, which Whisparr also watches —
      so Whisparr finds downloads it never asked for and asks you about them.
      Pick a different category in <a href="#" data-go="dashboard" data-sec="upgrades">Settings → Upgrades</a>.</div>` : "";
  if (!d.total) { box.innerHTML = clash + '<div class="sj-alert ok">Nothing stuck in Whisparr right now.</div>'; return; }
  const peaks = d.peaks ? ` · <b>${d.peaks}</b> of them added by Peaks` : "";
  box.innerHTML = clash + `<p><b>${plural(d.total, "download")}</b> waiting${peaks}.</p>` + d.groups.map((g) => `
    <details class="wh-group"><summary><b>${g.n}</b> · ${esc(g.words)}${g.peaks ? ` <span class="faint small">(${g.peaks} from Peaks)</span>` : ""}</summary>
      <div class="small">${esc(g.todo)}</div>
      <ul class="small dim">${g.items.slice(0, 50).map((it) => `<li>${it.peaks ? "◆ " : ""}${esc(it.title)}${it.size ? ` · ${gb(it.size)}` : ""}
        ${it.message ? `<div class="faint">Whisparr: ${esc(it.message)}</div>` : ""}</li>`).join("")}
        ${g.items.length > 50 ? `<li class="faint">…and ${g.items.length - 50} more</li>` : ""}</ul></details>`).join("")
    + (d.peaks ? '<p class="faint small">◆ = a download Peaks added to qBittorrent.</p>' : "");
}
$("#wh-refresh")?.addEventListener("click", () => loadWhisparrStuck(true));
let sjLast = null;
$("#sb-jobs")?.addEventListener("click", async (e) => {
  const b = e.target.closest(".sj-run"); if (!b) return;
  if (b.dataset.k === "purge" && sjLast && sjLast.purge && !sjLast.purge.dry) {
    const lp = sjLast.last_purge || {};
    const n = lp.delete ?? lp.n;
    if (!confirm(`Run the purge for real now?\n\nIt deletes finished torrents and their files on the seedbox${n != null ? ` (the last run marked ${n})` : ""}. This can't be undone.`)) return;
  }
  b.disabled = true; b.textContent = "Running…";
  try {
    const job = await api(`/api/seedjobs/run/${b.dataset.k}`, { method: "POST" });
    const j = await waitJob(job.id, (x) => {
      const p = x.progress || {};
      b.textContent = p.total ? `${p.done}/${p.total}…` : "Running…";
    }, 1500);
    if (j.status === "error") throw new Error(j.error);
    toast(`${SJ_LABEL[b.dataset.k]}: done`);
  } catch (err) { toast(err.message, true); }
  loadSeedJobs(); openSeedbox();
});
let sjCats = [];
async function loadSjSettings() {
  let d;
  try { d = await api("/api/seedjobs"); } catch { return; }
  const s = d.settings;
  $("#sj-cutover").checked = !!s.cutover; $("#sj-remote").value = s.remote || "";
  $("#sj-pull-on").checked = !!s.pull_on; $("#sj-every").value = s.pull_every_min;
  $("#sj-par").value = s.parallel; $("#sj-streams").value = s.streams;
  $("#sj-purge-on").checked = !!s.purge_on; $("#sj-purge-at").value = s.purge_at; $("#sj-mode").value = s.purge_mode;
  $("#sj-report-on").checked = !!s.report_on; $("#sj-report-at").value = s.report_at;
  sjCats = s.categories || [];
  $("#sj-cats").innerHTML = sjCats.map((c, i) => `<div class="row"><span class="muted">folder</span><b>${esc(c.cat)}</b><span class="muted">→</span>
      <input class="sj-dest" data-i="${i}" value="${esc(c.dest)}" style="min-width:260px" /></div>`).join("");
  $("#sj-cutover-note").textContent = d.foreign_pull
    ? `runs.log shows a pull Peaks didn't make at ${new Date(d.foreign_pull * 1000).toLocaleTimeString()} — switch the Unraid script off first.`
    : s.cutover ? "Peaks is running the jobs." : "Until you tick this, Peaks only watches.";
  $("#sj-mode-note").textContent = d.purge.dry && d.purge.dry_days_left != null && s.purge_mode === "auto"
    ? `Dry run: lists what it would delete. Goes live in ${d.purge.dry_days_left.toFixed(1)} days.`
    : d.purge.dry ? "Dry run: lists what it would delete, deletes nothing." : "Live: deletes torrents confirmed on Jarvis.";
}
$("#sj-save")?.addEventListener("click", async () => {
  if ($("#sj-cutover").checked && !confirm("Peaks will now pull from the seedbox and purge confirmed torrents (dry run first).\n\nAre the Unraid scripts switched off?")) return;
  document.querySelectorAll(".sj-dest").forEach((el) => { sjCats[+el.dataset.i].dest = el.value.trim(); });
  try {
    await api("/api/seedjobs/settings", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cutover: $("#sj-cutover").checked, remote: $("#sj-remote").value.trim(), categories: sjCats,
        pull_on: $("#sj-pull-on").checked, pull_every_min: +$("#sj-every").value || 30, parallel: +$("#sj-par").value || 3,
        streams: +$("#sj-streams").value || 4, purge_on: $("#sj-purge-on").checked, purge_at: $("#sj-purge-at").value || "05:00",
        purge_mode: $("#sj-mode").value, report_on: $("#sj-report-on").checked, report_at: $("#sj-report-at").value || "06:00" }) });
    $("#sj-save-status").textContent = "Saved"; loadSjSettings();
  } catch (e) { $("#sj-save-status").textContent = e.message; }
});

// --- one scene's story: suggestions, your decisions, Stash changes — and why -----------------
const TL_WHO = { you: "You", peaks: "Peaks", stash: "Stash" };
async function openTimeline(sid) {
  let dlg = $("#tl-dlg");
  if (!dlg) {
    dlg = document.createElement("dialog");
    dlg.id = "tl-dlg"; dlg.className = "tl-dlg";
    document.body.appendChild(dlg);
    dlg.addEventListener("click", (e) => { if (e.target === dlg || e.target.closest("[data-tl-close]")) dlg.close(); });
  }
  dlg.innerHTML = '<p class="dim">Loading…</p>';
  if (!dlg.open) dlg.showModal();
  let d; try { d = await api(`/api/scene/${encodeURIComponent(sid)}/story`); }
  catch (e) { dlg.innerHTML = `<p class="dim">${esc(e.message)}</p><button class="btn sm" data-tl-close>Close</button>`; return; }
  const n = d.now || {};
  const now = [
    `Graded <b>${esc(n.tier || "—")}</b>`,
    n.peaks ? `Peaks: <b>${esc(n.peaks.tier)}</b> (${Math.round(100 * n.peaks.conf)}% sure) <span class="faint">— from ${esc(n.peaks.from)}</span>` : "",
    n.settle ? `Settle: ${esc(n.settle)}` : "",
    n.suggests ? `Suggests <b>${esc(n.suggests.grade)}</b> — ${esc(n.suggests.why || "")}${n.suggests.detail ? ` <span class="faint">(${esc(n.suggests.detail)})</span>` : ""}` : "",
    (n.faces || []).length ? `Faces: ${n.faces.map((f) => `${esc(f.name)}${f.credited ? "" : " <i>(not credited)</i>"}`).join(", ")}` : "",
  ].filter(Boolean).map((x) => `<li>${x}</li>`).join("");
  const ev = (d.events || []).map((e) => `<li class="tl-ev tl-${esc(e.who)}">
      <span class="tl-at">${e.at ? new Date(e.at * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "—"}</span>
      <span class="tl-who">${esc(TL_WHO[e.who] || e.who)}</span>
      <span class="tl-txt">${esc(e.text)}${e.why ? `<br><span class="faint small">${esc(e.why)}</span>` : ""}</span></li>`).join("");
  dlg.innerHTML = `<div class="row between"><h3>${esc(d.title)}</h3><button class="btn sm ghost" data-tl-close>✕</button></div>
    <h4>Now</h4><ul class="tl-now">${now}</ul>
    <h4>History</h4>${ev ? `<ul class="tl">${ev}</ul>` : '<p class="faint small">Nothing recorded for this scene yet.</p>'}`;
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-timeline]"); if (!b) return;
  e.preventDefault(); e.stopPropagation();
  openTimeline(b.dataset.timeline);
});

// --- the top bar's ⏸: pause all automatic work for an hour (click again to carry on) ---
const hold = { until: null, tick: 0 };
function holdDraw() {
  const b = $("#btn-hold"); if (!b) return;
  const left = hold.until ? Math.max(0, Math.round(hold.until - Date.now() / 1000)) : 0;
  if (hold.until && left <= 0) { hold.until = null; setTimeout(holdLoad, 1500); }   // over: what it stopped starts again
  const on = !!hold.until;
  b.classList.toggle("held", on);
  b.textContent = on ? `▶ Resume · ${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}` : "⏸ Pause jobs";
  b.title = on ? "Automatic jobs are paused. Anything you start yourself still runs. Click to carry on now"
    : "Pause all automatic jobs for an hour. Anything you start yourself still runs. Click again to carry on";
  clearTimeout(hold.tick);
  if (on) hold.tick = setTimeout(holdDraw, 1000 - (Date.now() % 1000) + 5);
}
async function holdLoad() {
  try {
    const d = await api("/api/hold");
    hold.until = d.held ? Date.now() / 1000 + d.left_s : null;     // the server's count, on this device's clock
  } catch { return; }
  holdDraw();
}
async function holdFlip() {                               // the top bar's button, and the load panel's
  const b = $("#btn-hold"); b.disabled = true;
  try {
    if (hold.until) {
      const r = await api("/api/hold", { method: "DELETE" });
      hold.until = null;
      toast("Carrying on" + (r.started && r.started.length ? ` — ${r.started.join(", ")} started again` : "") + "; paused work resumes in turn");
    } else {
      const r = await api("/api/hold?minutes=60", { method: "POST" });
      hold.until = Date.now() / 1000 + r.left_s;
      toast((r.paused?.length ? `Paused ${r.paused.join(", ")}. ` : "") + (r.kept?.length ? `Still running, because you started it: ${r.kept.join(", ")}. ` : "") + "No automatic jobs for an hour; anything you start still runs");
    }
  } catch (err) { toast(err.message, true); }
  b.disabled = false;
  holdDraw();
  if (typeof pollJobTray === "function") pollJobTray();
}
$("#btn-hold")?.addEventListener("click", holdFlip);
holdLoad();
setInterval(() => { if (!document.hidden && !live.ok) holdLoad(); }, 30000);
