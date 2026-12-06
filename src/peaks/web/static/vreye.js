// VR plays as one eye: a stereo video (two eyes side by side, or stacked) is shown
// as its left (or top) eye only, whole, centred and undistorted — decided by the
// video's own frame size once it loads, so a flat video is never touched.
// Shared by Peaks's pages and the megaboard.
(function () {
  const STATE = new WeakMap();

  // the stereo layout of a frame: "sbs" (left half), "tb" (top half) or null (flat)
  function layout(w, h, hint) {
    if (!w || !h) return null;
    const r = w / h;
    if (r >= 1.95 && r <= 2.05 && (hint || w >= 2880)) return "sbs";     // flat 2:1 exists: only big ones or flagged VR
    if (hint && r >= 3.9 && r <= 4.1) return "sbs";                        // 360 side by side (2 × 2:1)
    if (hint && r >= 0.95 && r <= 1.05) return "tb";                       // 360 stacked (2 × 2:1 → 1:1)
    if (r < 0.95 && hint) return "tb";
    return null;
  }

  function place(v) {
    const st = STATE.get(v); if (!st || !st.mode) return;
    const box = v.parentElement; if (!box) return;
    const W = box.clientWidth, H = box.clientHeight;
    const vw = v.videoWidth, vh = v.videoHeight;
    if (!W || !H || !vw || !vh) return;
    const eyeW = st.mode === "sbs" ? vw / 2 : vw, eyeH = st.mode === "tb" ? vh / 2 : vh;
    const s = st.fill ? Math.max(W / eyeW, H / eyeH) : Math.min(W / eyeW, H / eyeH);   // cover or contain, one eye
    const ew = eyeW * s, eh = eyeH * s;                                     // the eye's size on screen
    const fw = st.mode === "sbs" ? ew * 2 : ew, fh = st.mode === "tb" ? eh * 2 : eh;   // the whole frame's
    Object.assign(v.style, {
      position: "absolute", maxWidth: "none", maxHeight: "none", objectFit: "fill",
      width: fw + "px", height: fh + "px",
      left: (W - ew) / 2 + "px", top: (H - eh) / 2 + "px",
      clipPath: st.mode === "sbs" ? "inset(0 50% 0 0)" : "inset(0 0 50% 0)",
    });
  }

  function reset(v) {
    for (const k of ["position", "maxWidth", "maxHeight", "objectFit", "width", "height", "left", "top", "clipPath"]) v.style[k] = "";
  }

  // vrEye(video, {vr, fill}): vr = what Peaks knows (true / false / undefined); fill = cover the box (tiles)
  function vrEye(v, opts = {}) {
    if (!v) return;
    let st = STATE.get(v);
    if (!st) {
      st = { mode: null, ro: null };
      STATE.set(v, st);
      const check = () => {
        const mode = st.vr === false ? null : layout(v.videoWidth, v.videoHeight, !!st.vr);
        if (mode !== st.mode) {
          st.mode = mode;
          if (!mode) reset(v);
          if (v.parentElement) {
            v.parentElement.classList.toggle("vr-eye", !!mode);
            if (mode && getComputedStyle(v.parentElement).position === "static") v.parentElement.style.position = "relative";
            if (mode) v.parentElement.style.overflow = "hidden";
          }
        }
        place(v);
      };
      st.check = check;
      v.addEventListener("loadedmetadata", check);
      v.addEventListener("resize", check);                                   // a new source with another size
      if (typeof ResizeObserver !== "undefined") {
        st.ro = new ResizeObserver(() => place(v));
        const watch = () => { if (v.parentElement) st.ro.observe(v.parentElement); };
        watch();
        v.addEventListener("loadstart", watch);
      }
      document.addEventListener("fullscreenchange", () => setTimeout(() => place(v), 50));
    }
    if ("vr" in opts) st.vr = opts.vr;
    if ("fill" in opts) st.fill = !!opts.fill;
    if (v.readyState >= 1) st.check();
  }

  // what the page knows: data-vr="1"/"0" on the video or a box around it
  function hintOf(v) {
    const el = v.closest("[data-vr]");
    if (!el) return undefined;
    return el.dataset.vr === "1" ? true : el.dataset.vr === "0" ? false : undefined;
  }
  // every video on the page, now and later: a tile that covers its box (object-fit: cover) stays covered
  function attach(v) {
    if (STATE.has(v)) return;
    const fill = getComputedStyle(v).objectFit === "cover";
    vrEye(v, { vr: hintOf(v), fill });
    v.addEventListener("loadstart", () => { const st = STATE.get(v); if (st) st.vr = hintOf(v); });
  }
  function scan(root) {
    if (root.tagName === "VIDEO") attach(root);
    else if (root.querySelectorAll) root.querySelectorAll("video").forEach(attach);
  }
  function start() {
    scan(document.body);
    new MutationObserver((muts) => {
      for (const m of muts) for (const n of m.addedNodes) if (n.nodeType === 1) scan(n);
    }).observe(document.body, { childList: true, subtree: true });
  }
  if (document.body) start(); else document.addEventListener("DOMContentLoaded", start);

  window.vrEye = vrEye;
  window.vrEyeLayout = layout;
})();
