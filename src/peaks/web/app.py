"""FastAPI app: control panel + explorer.

create_app(cfg) wires a Service (shared core) and a JobManager (background
embed/score) to HTTP routes and serves the static frontend. An optional
scheduler thread runs recurring incremental embeds (e.g. CPU passes for newly
added scenes once the GPU is gone).
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path

from . import loadmeter
from .jobs import JobManager

try:                                   # routes taking the raw request resolve this name
    from starlette.requests import Request
except ImportError:  # pragma: no cover — the web extra isn't installed
    Request = None

# what each background job is called, and its colour family in the Activity log
JOB_LABELS = {"embed": "Embedding", "ingest": "Ingest", "score": "Writing markers", "sync": "Syncing",
              "fix": "Retrying failed", "reel": "Exporting video", "playlist": "Building board",
              "library": "Updating Stash", "dupes": "Finding duplicates", "train": "Training taste",
              "taste-measure": "Measuring taste", "warmup": "Starting up", "backup": "Backing up",
              "restore": "Restoring", "perf-photos": "Performer photos", "hear": "Hearing", "motion": "Motion",
              "zoom": "Moment zoom", "pickmarkers": "Pick markers", "lab": "Model trial", "faces": "Faces", "posetest": "Pose test", "eyetest": "Eye test", "secondlook": "Second look test", "closer": "Second look", "posecheck": "Sorting batches", "discover": "Discover", "cxgroups": "Finding patterns", "perf-grab": "Her 4K scenes", "picture": "Picture quality",
              "picture-dupes": "Picture: duplicates", "upgrades": "Upgrades search", "seedbox": "Seedbox"}
JOB_FAMILY = {"pickmarkers": "stash", "ingest": "ingest", "embed": "embed", "fix": "embed", "warmup": "embed", "hear": "hear",
              "motion": "motion", "zoom": "zoom", "faces": "picture", "discover": "upgrades", "cxgroups": "taste", "perf-grab": "upgrades", "lab": "zoom", "posetest": "zoom", "eyetest": "zoom", "secondlook": "zoom", "closer": "zoom", "posecheck": "taste", "library": "stash", "dupes": "stash",
              "score": "stash", "sync": "sync", "backup": "sync", "restore": "sync", "train": "taste",
              "taste-measure": "taste", "playlist": "taste", "reel": "taste", "picture": "picture",
              "picture-dupes": "picture", "perf-photos": "picture", "upgrades": "upgrades", "seedbox": "upgrades"}
from .service import IndexMemoryError, Service

_log = logging.getLogger("peaks.web")

STATIC_DIR = Path(__file__).parent / "static"

# Self-contained login screen (no /static needed — those assets are gated too),
# served for any unauthenticated non-API request when a password is configured.
_LOGIN_HTML = """<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Peaks — sign in</title><link rel="icon" href="/static/icons/icon-192.png">
<link rel="manifest" href="/manifest.webmanifest"><meta name="theme-color" content="#070709">
<style>
  :root{--bg:#070709;--panel:#131316;--panel2:#1c1c21;--fg:#f6f5f7;--dim:#a3a2ad;
    --line:#26262d;--accent:#ff6f96;--bad:#e0604d}
  *{box-sizing:border-box}html,body{height:100%}
  body{margin:0;background:var(--bg);color:var(--fg);display:flex;align-items:center;
    justify-content:center;font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
  form{background:var(--panel);border:1px solid var(--line);border-radius:14px;
    padding:32px 28px;width:300px;text-align:center}
  .brand{font-weight:700;color:var(--accent);letter-spacing:.5px;font-size:26px}
  .sub{color:var(--dim);margin-bottom:20px;font-size:13px}
  input{width:100%;background:var(--panel2);color:var(--fg);border:1px solid var(--line);
    border-radius:8px;padding:11px 12px;font-size:15px;margin-bottom:12px}
  button{width:100%;background:var(--accent);color:#2a0612;border:none;border-radius:999px;
    padding:11px;font-size:15px;font-weight:600;cursor:pointer}
  button:hover{filter:brightness(1.06)}
  #err{color:var(--bad);font-size:13px;min-height:18px;margin-top:10px}
  label{display:flex;gap:8px;align-items:center;justify-content:center;color:var(--dim);font-size:13px;margin:0 0 14px}
  label input{width:auto;margin:0}
</style></head><body>
<form id="f" autocomplete="on">
  <svg width=64 height=64 viewBox="0 0 64 64" aria-hidden="true"><path d="M8 50 21 29 29 40 42 14 56 50" fill="none" stroke="#ff6f96" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/></svg><div class="brand">Peaks</div><div class="sub">sign in</div>
  <input id="pw" type="password" placeholder="Password" autofocus autocomplete="current-password">
  <label><input id="rm" type="checkbox" checked> Keep me signed in on this device</label>
  <button type="submit">Unlock</button>
  <div id="err"></div>
</form>
<script>
  const f=document.getElementById('f'),pw=document.getElementById('pw'),err=document.getElementById('err');
  f.addEventListener('submit',async e=>{e.preventDefault();err.textContent='';
    try{const r=await fetch('/api/login',{method:'POST',headers:{'content-type':'application/json'},
      body:JSON.stringify({password:pw.value,remember:document.getElementById('rm').checked})});
      if(r.ok){location.reload();}else{err.textContent='Wrong password';pw.value='';pw.focus();}}
    catch{err.textContent='Something went wrong';}});
</script></body></html>"""


def _scene_edit_model():
    """Request body for scene edits (module-level so FastAPI resolves it as a
    body, not a query param)."""
    from pydantic import BaseModel

    class SceneEdit(BaseModel):
        rating100: int | None = None
        organized: bool | None = None
        title: str | None = None
        date: str | None = None
        details: str | None = None

    return SceneEdit


SceneEdit = _scene_edit_model()


def _collection_model():
    from pydantic import BaseModel

    class CollectionIn(BaseModel):
        name: str
        apexes: list = []
        query: str | None = None      # how it was built (for a future refresh)
        params: dict | None = None
        live: bool = False            # re-derive from `source` on every open
        source: dict | None = None    # {kind, …} spec for a live playlist

    return CollectionIn


CollectionIn = _collection_model()


def _models_model():
    from pydantic import BaseModel

    class ModelsIn(BaseModel):
        dino_model: str | None = None
        clip_model: str | None = None
        peak_pool: bool | None = None

    return ModelsIn


ModelsIn = _models_model()


def _export_settings_model():
    from pydantic import BaseModel

    class ExportSettingsIn(BaseModel):
        res: str | None = None
        fps: str | None = None
        codec: str | None = None

    return ExportSettingsIn


ExportSettingsIn = _export_settings_model()


def _clip_settings_model():
    from pydantic import BaseModel

    class ClipSettingsIn(BaseModel):
        similarity: float | None = None

    return ClipSettingsIn


ClipSettingsIn = _clip_settings_model()


def _catalogue_models():
    from pydantic import BaseModel

    class GradeIn(BaseModel):
        scene_id: str
        grade: str
        no_learn: bool = False           # "Reject, don't learn": 1★, left out of everything Peaks learns
        settle: bool = False             # an answer to a Settle question: the grade is your ruling

    class RestoreIn(BaseModel):
        scene_id: str
        rating100: int | None = None
        o_counter: int = 0
        tag_ids: list[str] | None = None
        organized: bool | None = None

    class TierNamesIn(BaseModel):
        names: dict[str, str] = {}

    class ConfirmIn(BaseModel):
        confirm: bool = False

    class BulkGradeIn(BaseModel):
        scene_ids: list[str]
        grade: str

    class BulkRestoreIn(BaseModel):
        items: list[RestoreIn]

    class TierTagsIn(BaseModel):
        tags: dict[str, str] = {}

    class DeleteIn(BaseModel):
        scene_ids: list[str] | None = None      # None = every rejected scene
        confirm: bool = False
        delete_file: bool = True                # False = remove from Stash, keep the file

    class DupeResolveIn(BaseModel):
        keep: str
        delete: list[str]
        confirm: bool = False
        delete_file: bool = True
        vault_ok: list[str] = []

    class DupeQueueIn(BaseModel):
        keep: str | None = None          # None: delete every copy (a scene you rejected)
        delete: list[str]
        delete_file: bool = True
        vault_ok: list[str] = []

    class DupeIgnoreIn(BaseModel):
        scene_ids: list[str]

    class SavedViewIn(BaseModel):
        name: str
        params: dict = {}

    class TasteScoresIn(BaseModel):
        items: list[tuple[str, float]] = []   # (scene_id, seconds)

    class ExposureIn(BaseModel):              # the megaboard's showings / responses
        shows: dict[str, float] = {}
        pos: dict[str, int] = {}
        neg: dict[str, int] = {}

    return (GradeIn, RestoreIn, TierNamesIn, ConfirmIn, BulkGradeIn, BulkRestoreIn,
            TierTagsIn, DeleteIn, DupeResolveIn, DupeIgnoreIn, SavedViewIn, TasteScoresIn, ExposureIn,
            DupeQueueIn)


(GradeIn, RestoreIn, TierNamesIn, ConfirmIn, BulkGradeIn, BulkRestoreIn,
 TierTagsIn, DeleteIn, DupeResolveIn, DupeIgnoreIn, SavedViewIn,
 TasteScoresIn, ExposureIn, DupeQueueIn) = _catalogue_models()


def _login_model():
    from pydantic import BaseModel

    class LoginIn(BaseModel):
        password: str = ""
        remember: bool = False     # keep me signed in on this device (90 days)

    return LoginIn


LoginIn = _login_model()


def _hit_payload(service: Service, hits) -> list[dict]:
    # hide scenes you 1★'d ("mark for deletion") from every feed / board / pivot
    hidden = service.hidden_scene_ids()
    if hidden:
        hits = [h for h in hits if str(h.scene_id) not in hidden]
    meta = service.scene_meta([h.scene_id for h in hits if h.scene_id])
    spans = service.clip_spans([(h.key, h.time) for h in hits])   # each scene read once
    out, junk = [], service._excluded_performers()
    for h, (start, end) in zip(hits, spans):
        m = meta.get(h.scene_id, {}) if h.scene_id else {}
        out.append(
            {
                "scene_id": h.scene_id,
                "key": h.key,
                "time": round(h.time, 2),
                "score": round(h.score, 4),
                "start": start,
                "end": end,
                "duration": round(end - start, 2),
                "thumb": f"/api/frame?key={h.key}&t={h.time:g}",
                "stream": (
                    service.stream_url(h.scene_id, start=h.time) if h.scene_id else None
                ),
                "title": m.get("title", ""),
                "studio": m.get("studio", ""),
                "performers": m.get("performers", []),
                "people": [{"id": str(p["id"]), "name": p.get("name") or ""} for p in m.get("performers_detail") or []
                           if p.get("id") is not None and (p.get("name") or "").strip().lower() not in junk],
                "date": m.get("date", ""),
                "tags": m.get("tags", []),
                "rating100": m.get("rating100"),
                "o_counter": m.get("o_counter", 0),
                "organized": m.get("organized", False),
                "vr": service.is_vr_meta(m) if m else None,      # players show one eye (vreye.js)
            }
        )
    return out


def _hit_light(service: Service, h, span=None) -> dict:
    """A hit with just what the grid/board need — no Stash metadata lookup, so
    an unbounded result set costs no per-scene network calls (`vr` only from
    details already in memory)."""
    start, end = span if span is not None else service.clip_span(h.key, h.time)
    m = getattr(service, "_meta", {}).get(str(h.scene_id)) if h.scene_id else None
    return {
        "scene_id": h.scene_id,
        "key": h.key,
        "time": round(h.time, 2),
        "score": round(h.score, 4),
        "start": start,
        "end": end,
        "duration": round(end - start, 2),
        "thumb": f"/api/frame?key={h.key}&t={h.time:g}",
        "stream": service.stream_url(h.scene_id, start=h.time) if h.scene_id else None,
        "title": "",
        "vr": service.is_vr_meta(m) if m else None,
    }


def _search_payload(service: Service, hits, enrich: int = 300, limit: int | None = None) -> dict:
    """Return the FULL result set, but only fetch Stash metadata for the first
    `enrich` hits (the on-screen preview). The rest stay lightweight so "all
    matches" (no cap) never means thousands of Stash lookups. `limit` sends only
    the best that many (a board plays 16 at once) while `total` still counts all."""
    hits = list(hits)
    total = len(hits)
    if limit is not None:
        hits = hits[:limit]
    items = _hit_payload(service, hits[:enrich]) if enrich else []
    tail = hits[enrich:]
    spans = service.clip_spans([(h.key, h.time) for h in tail])
    items += [_hit_light(service, h, sp) for h, sp in zip(tail, spans)]
    return {"total": total, "items": items}


def _stash_migration() -> str | None:
    """Stash's own words when it last refused for want of a database Migrate (else None)."""
    from ..stash_client import MIGRATION, MIGRATE_MSG

    return MIGRATE_MSG if MIGRATION["at"] is not None else None


def create_app(cfg=None):
    import secrets
    import time as _time

    from fastapi import Body, Cookie, FastAPI, Header, HTTPException, Query, Request
    from fastapi.responses import (
        FileResponse,
        HTMLResponse,
        JSONResponse,
        Response,
    )
    from fastapi.staticfiles import StaticFiles

    service = Service(cfg)
    jobs = JobManager(history_path=service._state_dir() / "job_history.jsonl")
    from . import startup as _startup

    _startup.begin(service._state_dir())               # the start-up timeline (Speed panel)
    service._started_at = _time.time()
    jobs.on_start = lambda job: _startup.note("job", f"{JOB_LABELS.get(job.kind, job.kind)} started")

    def _job_done(job):
        _startup.note("job", f"{JOB_LABELS.get(job.kind, job.kind)} {job.status}",
                      dur=(job.finished or _time.time()) - job.started)
        if job.kind in GPU_JOBS:                     # hand the GPU memory back for whoever's next
            from ..embedding import free_gpu

            free_gpu()
        if getattr(job, "paused_for", None) and job.kind in ("hear", "motion", "zoom"):
            service._retrain_owed = True             # its retrain was skipped: the resumed run does it
        _job_io(service, jobs, job)                  # the weekly health report: hours and disk per job
        if job.kind in ("embed", "ingest", "fix", "train") and job.status == "done":
            service.mark_pick_markers_dirty()        # new embeds or a new taste: the picks may have moved
        if job.kind in ("embed", "ingest", "fix") and job.status == "done":
            try:
                service.apply_pending_labels()        # 👍/👎 given before these scenes had frames
            except Exception:  # noqa: BLE001 — next time
                pass
            try:
                service.highlights_forget()           # new frames: Highlights' kept pivots are re-made
                service.highlights_warm()
            except Exception:  # noqa: BLE001
                pass
        sched = getattr(app.state, "scheduler", None)
        if sched is not None:
            sched.wake("job finished")               # what was waiting for it can start
    jobs.on_finish = _job_done
    app = FastAPI(title="peaks", docs_url="/api/docs")
    from .compress import TextGzip

    from fastapi.responses import JSONResponse as _JSON

    @app.exception_handler(ValueError)
    async def _bad_value(request, exc):           # a bad value someone sent: say so, don't 500
        return _JSON({"detail": str(exc)}, status_code=400)

    from ..stash_client import StashError as _StashError
    from ..stash_client import StashNeedsMigration as _NeedsMigration

    @app.exception_handler(_NeedsMigration)
    async def _stash_migrate(request, exc):       # Stash updated but not migrated: say what to do, not "500"
        return _JSON({"detail": str(exc), "stash_migration": exc.detail}, status_code=503)

    @app.exception_handler(_StashError)
    async def _stash_error(request, exc):         # Stash refused or is unreachable: its reason, not a bare 500
        return _JSON({"detail": f"Stash: {exc}"[:600]}, status_code=503)

    app.add_middleware(TextGzip)                 # JSON/JS/CSS only: video and ranges untouched
    # background jobs share this interpreter; a short switch interval lets a
    # page request take its turn quickly instead of queueing behind them
    sys.setswitchinterval(0.005)

    # crash forensics (diagnostics only): native crash traces, a health
    # heartbeat and a clean-exit marker in crash.log next to settings.json
    from . import forensics

    forensics.enable(service._settings_path().parent)

    # --- page snapshots: costly GETs computed once per data version --------------
    # Any write (POST/PUT/DELETE) bumps the version: the next read recomputes, so
    # you never see a stale grade after your own action. Between writes a snapshot
    # is served at once; past `ttl` it's still served, and refreshed behind it
    # (job progress shows up within a minute without anyone waiting for it).
    _refreshing: set = set()

    def _bump_version():
        service._data_version = service.__dict__.get("_data_version", 0) + 1

    def _snap(key: str, fn, ttl: float = 60.0, stale_for: float = 0.0):
        """A page's whole-library figures, computed once and reused. Older than
        `ttl`: served, and refreshed in the background. With `stale_for`, a write
        since (a grade…) doesn't make you wait either: the last figures (if younger
        than `stale_for` seconds) are served marked `_updating`, and recomputed in
        the background — the page asks again once they land. Only for figures that
        took a second or more: quick ones are just recomputed, exact."""
        import time as _t

        snaps = service.__dict__.setdefault("_snapshots", {})
        ver = service.__dict__.get("_data_version", 0)
        hit = snaps.get(key)

        def _refresh_bg():
            if key in _refreshing:
                return
            _refreshing.add(key)

            def _bg():
                try:
                    v0, t0 = service.__dict__.get("_data_version", 0), _t.monotonic()
                    val = fn()
                    dur = _t.monotonic() - t0
                    service.__dict__.setdefault("_snapshots", {})[key] = (v0, _t.monotonic(), val, dur)
                    if stale_for and dur >= 1.0:
                        _snap_disk_save(key, val)
                except Exception:  # noqa: BLE001 — the old snapshot stays; the next read retries
                    pass
                finally:
                    _refreshing.discard(key)
            threading.Thread(target=_bg, daemon=True, name=f"peaks-snap-{key}").start()

        if hit is None and stale_for:           # after a restart: the figures kept on disk, refreshed behind
            kept = _snap_disk_load(key)
            if kept is not None:
                service.__dict__.setdefault("_snapshots", {})[key] = (-1, _t.monotonic(), kept, 1.0)
                _refresh_bg()
                return {**kept, "_updating": True}
        if hit is not None and hit[0] == ver:
            if _t.monotonic() - hit[1] > ttl:
                _refresh_bg()
            return hit[2]
        slow = len(hit) > 3 and hit[3] >= 1.0 if hit is not None else False   # quick ones are simply recomputed
        if hit is not None and stale_for and slow and _t.monotonic() - hit[1] < stale_for and isinstance(hit[2], dict):
            _refresh_bg()                                  # changed since: the last figures now, fresh ones shortly
            return {**hit[2], "_updating": True}
        t0 = _t.monotonic()
        val = fn()
        dur = _t.monotonic() - t0
        service.__dict__.setdefault("_snapshots", {})[key] = (ver, _t.monotonic(), val, dur)
        if stale_for and dur >= 1.0:
            threading.Thread(target=_snap_disk_save, args=(key, val), daemon=True).start()
        return val

    # the slow pages' last figures, kept on disk so the first visit after a restart is instant
    SNAP_DISK_DAYS = 7

    def _snap_disk_path(key: str):
        return service._state_dir() / "snapshots" / f"{key}.json.gz"

    def _snap_disk_save(key: str, val) -> None:
        import gzip
        import json as _json

        from .. import atomic

        if not isinstance(val, dict):
            return
        p = _snap_disk_path(key)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with atomic.temp_for(p) as tmp, gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as fh:
                _json.dump({"at": _time.time(), "val": val}, fh, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        except (OSError, TypeError, ValueError):
            pass

    def _snap_disk_load(key: str):
        import gzip
        import json as _json

        try:
            with gzip.open(_snap_disk_path(key), "rt", encoding="utf-8") as fh:
                d = _json.load(fh)
        except (OSError, ValueError, EOFError):
            return None
        if _time.time() - float(d.get("at") or 0) > SNAP_DISK_DAYS * 86400 or not isinstance(d.get("val"), dict):
            return None
        return d["val"]

    @app.middleware("http")
    async def _count_requests(request: Request, call_next):
        import time as _time

        p = request.url.path
        if not p.startswith("/api/"):
            return await call_next(request)
        forensics.note_request(p if not p.startswith("/api/scene/") else "/api/scene/…")
        from .. import stashtiming

        waited = stashtiming.request_start()          # how much of this request is waiting on Stash
        t0 = _time.monotonic()
        write = request.method not in ("GET", "HEAD", "OPTIONS") and not _TELEMETRY.match(p)
        if write:
            _bump_version()                       # page snapshots are stale from here on
        resp = await call_next(request)
        if write:
            _bump_version()                       # …and anything computed during the write
        if write or (request.method != "GET" and p.startswith(_WAKES)):
            sched = getattr(app.state, "scheduler", None)
            if sched is not None:
                sched.wake(p)                     # something changed: the scheduler looks once
        secs = _time.monotonic() - t0
        st, sn = stashtiming.request_take(waited)
        resp.headers["Server-Timing"] = f"app;dur={secs * 1000:.0f}" + (f", stash;dur={st * 1000:.0f}" if sn else "")
        if not p.startswith(("/api/jobs", "/api/perf", "/api/events")):
            route = getattr(request.scope.get("route"), "path", None)
            _startup.page(route or p, secs)
            forensics.note_duration(request.method, p, secs, route=route, stash=st, stash_calls=sn)
        return resp

    @app.on_event("startup")
    async def _more_workers():
        """The shared pool every ordinary request runs in: 80, not the default 40, so a
        burst of slow ones (Stash taking its time) can't leave the rest waiting."""
        import anyio

        try:
            lim = anyio.to_thread.current_default_thread_limiter()
            lim.total_tokens = 80
            forensics.watch_pool(lim)
        except Exception:  # noqa: BLE001
            pass
        import asyncio

        async def _beat():                    # the freeze watchdog's heartbeat from the event loop
            while True:
                forensics.loop_beat()
                t = time.monotonic()
                await asyncio.sleep(1.0)
                loadmeter.METER.late(time.monotonic() - t - 1.0)
        app.state._loop_beat = asyncio.get_running_loop().create_task(_beat())
        forensics.start_hang_watch()

    @app.get("/api/perf/load")
    async def perf_load():
        """The load meter's last 5 minutes; the live stream brings each new reading."""
        return {"now": _load_now(), "history": list(loadmeter.METER.history)}

    @app.get("/api/perf/hangs")
    def perf_hangs():
        """Freeze reports (every thread's stack when Peaks stopped answering), newest first."""
        d = forensics.hang_dir()
        return {"reports": forensics.hang_reports(), "dir": str(d) if d else None}

    @app.get("/api/perf/hangs/{name}")
    def perf_hang_file(name: str):
        import re as _re

        d = forensics.hang_dir()
        if not _re.fullmatch(r"hang-\d{8}-\d{6}\.txt", name) or d is None or not (d / name).is_file():
            raise HTTPException(404, "no such report")
        return FileResponse(d / name, media_type="text/plain", filename=name)

    @app.get("/api/perf/workers")
    async def perf_workers():
        """How busy the request workers are right now (Speed panel): the shared pool
        and the picture lanes."""
        import anyio

        lim = anyio.to_thread.current_default_thread_limiter()
        return {"shared": {"busy": int(lim.borrowed_tokens), "of": int(lim.total_tokens)},
                "lanes": {**{k: {"busy": int(v.borrowed_tokens), "of": int(v.total_tokens)} for k, v in _pic_lanes.items()},
                          "covers": {"busy": len(_cover_pool.get("inflight") or {}), "of": 6}}}

    @app.on_event("shutdown")
    def _clean_exit():
        forensics.mark_clean_exit()

    # --- auth (optional password gate over the whole app) -------------------
    _auth_pw = service.cfg.auth.password
    _auth_on = bool(_auth_pw)
    _session_ttl = max(60.0, service.cfg.auth.session_hours * 3600.0)
    _remember_ttl = 90 * 86400.0       # "keep me signed in on this device" (the phone app)
    _revoked: set[str] = set()         # signed out before expiry (until the next restart)
    # Sessions are signed, not stored: "<expiry>.<lifetime>.<nonce>.<hmac>", keyed on
    # the password — a restart (every Docker pull) keeps you signed in, and changing
    # the password signs every device out.
    import hashlib
    import hmac

    _key = hashlib.sha256(b"peaks-session\0" + (_auth_pw or "").encode()).digest()

    def _sign(body: str) -> str:
        return hmac.new(_key, body.encode(), hashlib.sha256).hexdigest()

    def _new_token(ttl: float) -> str:
        body = f"{int(_time.time() + ttl)}.{int(ttl)}.{secrets.token_urlsafe(9)}"
        return f"{body}.{_sign(body)}"

    def _session(token: str | None) -> tuple[bool, float]:
        """(valid, lifetime) — lifetime drives the sliding refresh."""
        try:
            exp, ttl, nonce, sig = (token or "").split(".")
            body = f"{exp}.{ttl}.{nonce}"
            if not hmac.compare_digest(sig.encode(), _sign(body).encode()) or nonce in _revoked:
                return False, 0.0
            return _time.time() < int(exp), float(ttl)
        except ValueError:
            return False, 0.0

    def _set_session(resp, ttl: float) -> None:
        resp.set_cookie("peaks_session", _new_token(ttl), max_age=int(ttl),
                        httponly=True, samesite="lax", path="/")

    def _foreign(request) -> bool:
        """A change asked for by another website open in the same browser. Browsers send
        the asking page's address with every such request; no address: not a web page."""
        if request.method in ("GET", "HEAD", "OPTIONS"):
            return False
        origin = request.headers.get("origin")
        if not origin or request.headers.get("sec-fetch-site") == "same-origin":
            return False
        from urllib.parse import urlsplit

        host = lambda h: (urlsplit(f"//{(h or '').split(',')[0].strip()}").hostname or "").lower()  # noqa: E731
        try:
            asking = (urlsplit(origin).hostname or "").lower()
            mine = {host(request.headers.get("host")), host(request.headers.get("x-forwarded-host"))}
        except ValueError:
            return True
        return not asking or asking not in mine

    # the install bits (app manifest, service worker, icons) hold nothing private,
    # and Chrome fetches the manifest without cookies
    _PUBLIC = ("/manifest.webmanifest", "/sw.js", "/static/icons/")

    @app.middleware("http")
    async def _auth_gate(request: Request, call_next):
        p = request.url.path
        if _foreign(request):
            return JSONResponse({"detail": "refused: another website asked for this change"}, status_code=403)
        if not _auth_on or p == "/api/login" or p.startswith(_PUBLIC):
            return await call_next(request)
        token = request.cookies.get("peaks_session")
        ok, ttl = _session(token)
        if ok:
            resp = await call_next(request)
            if int(token.split(".")[0]) - _time.time() < ttl / 2:      # past halfway: slide it on
                _set_session(resp, ttl)
            return resp
        if p.startswith("/api/"):
            return JSONResponse({"detail": "authentication required"}, status_code=401)
        return HTMLResponse(_LOGIN_HTML, status_code=200)

    @app.middleware("http")
    async def _revalidate_ui(request: Request, call_next):
        """Make the browser revalidate the UI (HTML/JS/CSS) on every load so a
        redeploy is picked up without a manual hard-refresh — the recurring
        "stale app.js" trap. no-cache still allows efficient 304s when unchanged."""
        resp = await call_next(request)
        p = request.url.path
        if p == "/" or p.startswith("/static/") or p.startswith("/megaboard"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    @app.post("/api/login")
    def login(body: LoginIn):
        if not _auth_on:
            return {"ok": True}
        if secrets.compare_digest((body.password or "").encode(), _auth_pw.encode()):
            resp = JSONResponse({"ok": True})
            _set_session(resp, _remember_ttl if body.remember else _session_ttl)
            return resp
        _time.sleep(0.5)  # gentle brute-force damper
        raise HTTPException(401, "wrong password")

    @app.post("/api/logout")
    def logout(peaks_session: str | None = Cookie(default=None)):
        parts = (peaks_session or "").split(".")
        if len(parts) == 4:
            _revoked.add(parts[2])
        resp = JSONResponse({"ok": True})
        resp.delete_cookie("peaks_session", path="/")
        return resp

    # --- meta ---------------------------------------------------------------

    @app.get("/api/stats")
    def stats():
        return service.stats()

    @app.get("/api/statistics")
    def statistics():
        """Everything the Statistics tab renders — build health, the freshness
        timeline, peak leaderboards, and standout scene."""
        return _snap("statistics", service.statistics, stale_for=1800)

    @app.get("/api/stats/board")
    def stats_board(metric: str, id: str | None = None, count: int = 1500):
        """Moments for a Statistics-tab card, so each stat plays on the megaboard
        as its own distinct playlist (src=stat&metric=…)."""
        r = service.stats_board(metric, id=id, count=count)
        return {"performer": r.get("performer"), "items": _hit_payload(service, r.get("hits", []))}

    @app.get("/api/experimental/taste")
    def experimental_taste(profile: str | None = None):
        """Read-only taste-coverage diagnostics for the Experimental tab."""
        return service.taste_validation(profile=profile)

    @app.get("/api/capabilities")
    def capabilities():
        idx = service.index_if_loaded()               # never builds the index inside a status call
        return {
            "indexed_frames": idx.size if idx is not None else 0,
            "index_loaded": idx is not None,
            "has_clip": service.has_clip_index(),
            "embed_running": jobs.running("embed") is not None,
            "score_running": jobs.running("score") is not None,
            "auth": _auth_on,
            "stash_events": service.stash_events_status(),
            "stash_migration": _stash_migration(),
        }

    # --- jobs ---------------------------------------------------------------

    @app.get("/api/defaults")
    def defaults():
        """Current embed/sampling settings, so the Advanced form pre-fills to
        what the container is configured with."""
        s, e, sc = service.cfg.sampling, service.cfg.embedding, service.cfg.scoring
        lib_mode, lib_iv = service._active_sampling()   # the library's SAVED sampling
        return {
            "model": e.model,
            "mode": lib_mode,
            "interval": lib_iv,
            "hwaccel": s.hwaccel,
            "pipeline": s.pipeline,
            "workers": e.workers,
            "timeout": s.scene_timeout,
            "batch_size": e.batch_size,
            "tag": service.cfg.markers.tag_name,
            "high": sc.high,
            "low": sc.low,
            "reduce": sc.reduce,
            "max_duration": sc.max_duration,
            "normalize": sc.normalize,
        }

    @app.post("/api/embed")
    def start_embed(
        limit: int = Query(0),
        model: str | None = None,
        mode: str | None = None,
        interval: float | None = None,
        hwaccel: str | None = None,
        pipeline: str | None = None,
        workers: int | None = None,
        timeout: float | None = None,
        batch_size: int | None = None,
        confirm: bool = False,
    ):
        # Guard: a run at a different mode/interval than the library's saved
        # sampling re-embeds every cached scene at the old settings (days of GPU
        # work). Refuse unless explicitly confirmed; once confirmed, the new
        # sampling becomes the library's saved setting so reloads, the scheduler
        # and Fix all follow it instead of silently reverting.
        save_to = None
        if mode is not None or interval is not None:
            try:
                impact = service.sampling_change_impact(mode, interval)
            except ValueError as exc:
                raise HTTPException(400, str(exc))
            if impact["changes"]:
                if impact["reembed"] > 0 and not confirm:
                    f, t = impact["from"], impact["to"]
                    raise HTTPException(409, {
                        "needs_confirm": True, **impact,
                        "message": (
                            f"This changes the library's sampling from {f['mode']} · "
                            f"{f['interval']:g}s to {t['mode']} · {t['interval']:g}s.\n\n"
                            f"{impact['reembed']:,} of {impact['cached']:,} embedded scenes "
                            f"are at other settings and will be RE-EMBEDDED.\n\n"
                            f"Continue?"
                        ),
                    })
                save_to = impact["to"]   # persisted once the job actually starts
        # sampling knobs actually supplied; absent ones fall back to the library's
        # saved sampling. The active backbone/variant come from the saved models.
        sampling = {
            k: v
            for k, v in dict(
                mode=mode, interval=interval, hwaccel=hwaccel,
                pipeline=pipeline, workers=workers, scene_timeout=timeout,
                batch_size=batch_size,
            ).items()
            if v is not None
        }
        # `model` may be a comma-list ("dino,clip") to queue passes back-to-back
        models = [m.strip() for m in model.split(",") if m.strip()] if model else []
        if len(models) > 1:
            target = lambda j: service.run_embed_multi(j, models=models, limit=limit, **sampling)  # noqa: E731
        else:
            overrides = dict(sampling)
            if models:
                overrides["model"] = models[0]
            target = lambda j: service.run_embed(j, limit=limit, **overrides)  # noqa: E731
        try:
            job = jobs.start("embed", _way_then(jobs, "Embedding", target), args=ASKED,
                             blockers=("ingest", "fix", "restore", "warmup"))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        if save_to is not None:   # confirmed sampling change → the library's new setting
            service.save_sampling_settings(mode=save_to["mode"], interval=save_to["interval"])
        return job.as_dict()

    @app.post("/api/score")
    def start_score(
        tag: str | None = None,
        write: bool = False,
        high: float | None = None,
        low: float | None = None,
        reduce: str | None = None,
        max_duration: float | None = None,
        normalize: str | None = None,
    ):
        try:
            job = jobs.start(
                "score",
                lambda j: service.run_score(
                    j, tag=tag, write=write, high=high, low=low, reduce=reduce,
                    max_duration=max_duration, normalize=normalize,
                ),
            )
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return job.as_dict()

    @app.post("/api/playlist")
    def start_playlist(tag: str | None = None):
        tags = [tag] if tag else None
        try:
            job = jobs.start("playlist", lambda j: service.run_playlist(j, tags=tags))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return job.as_dict()

    @app.post("/api/reel")
    def start_reel(tag: str | None = None, limit: int | None = Query(None)):
        # limit None → default cap (REEL_DEFAULT_CAP); 0 → every saved moment.
        try:
            job = jobs.start("reel", lambda j: service.export_reel(j, tag=tag, limit=limit))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return job.as_dict()

    @app.get("/api/reels")
    def list_reels():
        return {"reels": service.reels()}

    # --- megaboard sources --------------------------------------------------

    @app.get("/api/board/sources")
    def board_sources():
        return service.board_sources()

    @app.get("/api/board/scenes")
    def board_scenes(refresh: bool = False):
        return {"scenes": service.scene_pool(refresh=refresh)}

    @app.get("/api/board/concept")
    def board_concept(key: str, per_scene: int = 3, min_score: float = 0.0, top_k: int = Query(20000, ge=1, le=20000)):
        """A megaboard channel of one concept's moments, strongest first, and how many it has in all."""
        try:
            c, hits, found = service.concept_board(key, top_k=max(1, min(top_k, 20000)), per_scene=per_scene,
                                            min_score=min_score)
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        out = _search_payload(service, hits, enrich=0)
        out.update({"concept": c["name"], "kind": c.get("kind", "visual"), "found": found})
        return out

    @app.get("/api/board/recipe")
    async def board_recipe(request: Request):
        """A megaboard channel of a recipe (`id`), or of a mix that isn't saved (`with`, `without`)."""
        q = request.query_params
        w, n = ([x for x in (q.get(k) or "").split(",") if x] for k in ("with", "without"))

        def run():
            r = _rcp(service.recipe_board, q.get("id") or None, w, n)
            hits = r.pop("hits", [])
            return {**_search_payload(service, hits, enrich=0), **r}
        return await _side("hl-pivot", 4, run)

    @app.get("/api/arrivals")
    async def arrivals():
        """New scenes that match your recipes and concepts, as the background found them."""
        return await _side("hl", 4, service.arrivals)

    @app.get("/api/arrivals/play")
    async def arrivals_play(kind: str, id: str):
        return await _side("hl", 4, _rcp, service.arrivals_play, kind, id)

    @app.get("/api/performer/{pid}/concepts")
    async def performer_concepts(pid: str):
        """What a performer is strongest in, and who has the same mix."""
        return await _side("hl-pivot", 4, service.performer_concepts, pid)

    @app.get("/api/performer/{pid}/concepts/{slug}/play")
    async def performer_concept_play(pid: str, slug: str):
        return await _side("hl-pivot", 4, _rcp, service.performer_concept_play, pid, slug)

    @app.get("/api/performers/by-concept")
    async def performers_by_concept(slug: str):
        return await _side("hl-pivot", 4, service.performers_by_concept, slug)

    @app.get("/api/findings")
    async def findings():
        """What makes a Légendaire: read from what the background worked out."""
        return await _side("hl", 4, service.findings)

    @app.get("/api/vault")
    async def vault():
        """The vault: how far you are, how big it is, and whose scenes there are to judge."""
        return await _side("hl", 4, service.vault)

    @app.get("/api/vault/out")
    async def vault_out(sort: str = "size", offset: int = 0, limit: int = 60):
        """The scenes you turned down: what may be deleted, still blind."""
        return await _side("hl", 4, service.vault_out, sort, offset, limit)

    @app.post("/api/vault/out/delete")
    def vault_out_delete(body: dict = Body(...)):
        """Delete the ones you were shown ([[scene, which file], …]) and confirmed."""
        if body.get("confirm") is not True:
            raise HTTPException(409, "deleting removes the files from disk: confirm first")
        items = body.get("items")
        if not isinstance(items, list) or not items or not all(isinstance(x, list) and len(x) >= 2 for x in items):
            raise HTTPException(400, "send the scenes you were shown")
        caps = service.capabilities()
        if not caps["ops"].get("scenesDestroy"):
            raise HTTPException(501, caps["reason"] or "this Stash version can't delete scenes")
        return _library_job(lambda j: service.vault_out_delete(j, items, confirm=True))

    @app.get("/api/vault/check")
    async def vault_check(n: int = 10):
        """The desktop check: a random few of what you admitted on your phone."""
        return await _side("hl", 4, _rcp, service.vault_check, n)

    @app.get("/api/vault/{pid}")
    async def vault_of(pid: str):
        return await _side("hl", 4, _rcp, service.vault_of, pid)

    @app.post("/api/vault/{what}")
    def vault_do(what: str, body: dict = Body(...)):
        """answer (yes / no / undo) · no (a first one) · later · place · balance · keep (a scene you turned down isn't to be deleted)
        · good (the desktop check: looks good) · check (better / out / undo)."""
        pid, sid = str(body.get("pid") or ""), str(body.get("scene_id") or "")
        do = {"answer": lambda: service.vault_answer(pid, sid, str(body.get("say") or ""), body.get("by")), "no": lambda: service.vault_no(pid, sid),
              "later": lambda: service.vault_later(pid, sid), "keep": lambda: service.vault_keep(sid, body.get("keep") is not False),
              "good": lambda: service.vault_check_good(pid, sid, body.get("good") is not False),
              "check": lambda: service.vault_check_say(pid, sid, None if body.get("say") == "undo" else str(body.get("say") or "")),
              "place": lambda: service.vault_place(pid, sid, body.get("t")), "balance": lambda: service.vault_set_balance(body.get("balance") or {})}.get(what)
        if do is None:
            raise HTTPException(404, "no such thing")
        try:
            return do()
        except (KeyError, IndexError) as exc:
            _log.exception("the vault: %s", what)
            raise HTTPException(500, "Peaks couldn't find something it needed for that. Go back to the Vault and open the scene again.") from exc
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:  # noqa: BLE001 — Stash said no: nothing was kept
            raise HTTPException(502, f"Stash update failed: {exc}")

    @app.get("/api/topshelf")
    async def topshelf():
        """What makes a Merveilleuse: read from what the background worked out."""
        return await _side("hl", 4, service.topshelf)

    @app.post("/api/topshelf/why")
    async def topshelf_why(body: dict = Body(...)):
        what = body.get("what") or []
        if not isinstance(what, list):
            raise HTTPException(400, "what is a list")
        return await _side("hl", 4, _rcp, service.topshelf_why, str(body.get("scene_id") or ""), what)

    @app.post("/api/topshelf/stays")
    async def topshelf_stays(body: dict = Body(...)):
        return await _side("hl", 4, _rcp, service.topshelf_stays, str(body.get("scene_id") or ""), bool(body.get("on", True)))

    @app.get("/api/board/apexes")
    def board_apexes(tag: str | None = None):
        return service.board_apexes(tag)

    @app.post("/api/collection")
    def save_collection(body: CollectionIn):
        if not body.name.strip() or not body.apexes:
            raise HTTPException(400, "need a name and at least one moment")
        return service.save_collection(
            body.name.strip(), body.apexes, query=body.query, params=body.params,
            live=body.live, source=body.source,
        )

    @app.get("/api/collection/derive")
    def derive_collection(name: str):
        """Re-run a live playlist's saved source spec → fresh moments."""
        hits = service.derive_collection(name)
        if hits is None:
            raise HTTPException(404, "not a live playlist")
        return {"items": _hit_payload(service, hits)}

    @app.get("/api/collections")
    def collections():
        return {"collections": service.list_collections()}

    @app.get("/api/collection")
    def get_collection(name: str):
        c = service.load_collection(name)
        if not c:
            raise HTTPException(404, "no such collection")
        return c

    @app.delete("/api/collection")
    def delete_collection(name: str):
        r = service.delete_collection(name)
        if not r["removed"]:
            raise HTTPException(404, "no such collection")
        return r

    @app.post("/api/collection/export")
    def export_collection(name: str, limit: int = Query(200)):
        try:
            job = jobs.start("reel", lambda j: service.export_collection(j, name=name, limit=limit))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return job.as_dict()

    @app.post("/api/collection/rename")
    def rename_collection(body: dict):
        try:
            return service.rename_collection(body.get("name", ""), body.get("new_name", ""))
        except FileNotFoundError:
            raise HTTPException(404, "no such collection")
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/reel/download")
    def download_reel(name: str):
        path = service.reel_path(name)
        if not path:
            raise HTTPException(404, "no such reel")
        return FileResponse(path, media_type="video/mp4", filename=name)

    @app.post("/api/sync")
    def start_sync(prune: bool = True, force: bool = False):
        try:
            job = jobs.start("sync", _way_then(jobs, "Sync", lambda j: service.run_sync(j, prune=prune, force=force)),
                             blockers=("ingest", "embed", "fix", "restore"))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return job.as_dict()

    @app.get("/api/failures")
    def failures():
        from ..failures import failure_log_for

        return {"failures": failure_log_for(service.cfg).entries()}

    @app.post("/api/fix")
    def start_fix(limit: int = Query(0)):
        try:
            job = jobs.start("fix", _way_then(jobs, "Retrying failed", lambda j: service.run_fix(j, limit=limit)), args=ASKED,
                             blockers=("ingest", "embed", "restore", "warmup", "sync"))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return job.as_dict()

    @app.get("/api/jobs")
    def list_jobs():
        return [j.as_dict(log_tail=1) for j in jobs.list()]

    @app.get("/api/activity/feed")
    def activity_feed(since: float = 0.0, hours: float = 24.0):
        """The central Activity log: every running job with its progress, speed
        and time left; recent finished jobs; and all jobs' log lines newer than
        `since`, merged in time order."""
        import time as _t

        lines = []
        running = []
        for j in jobs.list():
            for t, msg in j.lines(since or None):
                lines.append({"t": t, "kind": j.kind, "job": j.id, "msg": msg})
            if j.status == "running":
                running.append({"id": j.id, "kind": j.kind, "label": JOB_LABELS.get(j.kind, j.kind),
                                "family": JOB_FAMILY.get(j.kind, "other"), "started": j.started, **j.timing()})
        lines.sort(key=lambda x: x["t"])
        cut = _t.time() - hours * 3600
        finished = [{**h, "label": JOB_LABELS.get(h["kind"], h["kind"]), "family": JOB_FAMILY.get(h["kind"], "other")}
                    for h in jobs.history() if (h.get("finished") or 0) >= cut][:100]
        from ..embedding import dino_label

        waiting = [{"kind": k, "label": JOB_LABELS.get(k, k), "family": JOB_FAMILY.get(k, "other"),
                    "after": e.get("for"), "since": e.get("at"), "queued": bool(e.get("queued")),
                    "detail": dino_label(e["args"]["cand"]) if k == "lab" and (e.get("args") or {}).get("cand") else None}
                   for k, e in jobs.paused_snapshot().items()]
        return {"now": _t.time(), "running": running, "finished": finished, "waiting": waiting,
                "lines": lines[-400:]}

    @app.get("/api/jobs/running")
    def running_jobs():
        """The job tray's fallback poll (the live stream carries the same list):
        running jobs only, without logs or results."""
        return _running_jobs(jobs)

    @app.get("/api/events")
    async def live_events(request: Request, once: bool = False):
        """One stream per open tab: the job tray, the pause countdown, the
        warm-up banner, "the library changed" and new job log lines, pushed
        when they change — so an idle tab asks the server nothing."""
        import asyncio

        from starlette.responses import StreamingResponse

        feed = LiveFeed(service, jobs)

        import anyio

        busy = {"on": False}

        async def tick(full=False):
            """The feed reads the jobs and the warm-up state — off the event loop, and given
            up on after 2 s (skipped this round) so a busy lock elsewhere never stalls it."""
            if busy["on"]:
                return {}
            busy["on"] = True

            def run():
                try:
                    return feed.tick(full=full)
                finally:
                    busy["on"] = False
            try:
                kw = {"abandon_on_cancel": True}
                with anyio.move_on_after(2.0):
                    try:
                        return await anyio.to_thread.run_sync(run, **kw)
                    except TypeError:                       # an older anyio
                        return await anyio.to_thread.run_sync(run, cancellable=True)
            except Exception:  # noqa: BLE001
                busy["on"] = False
            return {}

        async def gen():
            yield "retry: 3000\n\n"
            for ch, data in (await tick(full=True)).items():
                yield _sse(ch, data)
            if once:
                return
            quiet, load = 0.0, None
            while True:
                await asyncio.sleep(LiveFeed.TICK)
                if await request.is_disconnected():
                    return
                out = await tick()
                now = _load_now()                       # here, not in tick: it must answer when every worker is taken
                if now is not None and now is not load:
                    load = out["load"] = now
                for ch, data in out.items():
                    yield _sse(ch, data)
                quiet = 0.0 if out else quiet + LiveFeed.TICK
                if quiet >= 15.0:
                    quiet = 0.0
                    yield ": ka\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "no such job")
        return job.as_dict()

    def _bg_run(kind: str, target, args: dict | None = None):
        """Start background work you asked for — or, when library work or another
        background job has the GPU, queue it to start the moment the lane is free
        (never two models at once)."""
        import time as _t

        from .jobs import Busy

        args = {"manual": True, **(args or {})}
        jobs.stopped_until.pop(kind, None)              # you asked for it: your earlier Stop is lifted
        busy = [k for k in _others(kind) if jobs.running(k)]
        if not busy:
            try:
                return jobs.start(kind, target, args=args, blockers=_others(kind)).as_dict()
            except Busy as exc:
                busy = [exc.kind]
            except RuntimeError as exc:
                raise HTTPException(409, str(exc))
        after = JOB_LABELS.get(busy[0], busy[0])
        jobs.pause_put(kind, {"for": after, "args": args, "at": _t.time(), "queued": True})
        return {"queued": True, "after": after}

    def _no_switch_while_running():
        """A model switch mid-trial / mid-zoom / mid-senses would mix two models'
        vectors under one name: finish or stop those first."""
        busy = [k for k in ("lab", "posetest", "eyetest", "secondlook", "closer", "posecheck", "zoom", "hear", "motion", "faces", "embed", "fix") if jobs.running(k)]
        if busy:
            raise HTTPException(409, f"{JOB_LABELS.get(busy[0], busy[0])} is running — "
                                     "let it finish (or stop it) before switching models")

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "no such job")
        if getattr(job, "paused_for", None):         # it was pausing for other work: now it's a stop
            job.paused_for = None
            job.log("stopped by you — it won't resume on its own")
        if job.status == "paused":                   # it had already wound down: drop its resume too
            jobs.pause_pop(job.kind)
            job.status = "cancelled"
        job.request_cancel()
        if job.kind in PAUSABLE:
            jobs.stop_by_you(job.kind)               # and the scheduler leaves it alone until tomorrow
        elif (getattr(job, "args", None) or {}).get(CLIP_NEW):
            jobs.stop_by_you(CLIP_NEW)
        return job.as_dict(log_tail=1)

    @app.delete("/api/jobs/waiting/{kind}")
    def cancel_waiting(kind: str):
        """Take waiting work off the list — it won't start on its own."""
        if jobs.pause_pop(kind) is None:
            raise HTTPException(404, "nothing of that kind is waiting")
        if kind in PAUSABLE:
            jobs.stop_by_you(kind)
        return {"ok": True}

    # --- search -------------------------------------------------------------

    @app.get("/api/search/similar")
    def search_similar(
        key: str | None = None, t: float = 0.0, scene_id: str | None = None,
        top_k: int = Query(60, ge=1, le=5000), taste: bool = False, per_scene: int = 3,
        min_score: float = 0.0, enrich: int = Query(300, ge=0, le=5000), whole_peak: bool | None = None,
        limit: int | None = Query(None, ge=1, le=50000), find: bool = False, concept: str = "",
    ):
        """`find`: for the Find page, so only flat scenes for a flat frame (and VR for VR), with what
        you've said for `concept` already."""
        # the megaboard knows scene_id, not the cache key — resolve it so
        # "more like this moment" works from a board tile.
        if key is None and scene_id is not None:
            key = service._key_for_scene(scene_id, service._model_name())
        if key is None:
            return {"total": 0, "items": []}
        tk = None if min_score > 0 else top_k       # min_score → return ALL matches
        hits = service.search_by_frame(
            key, t, top_k=tk, taste=taste,
            per_scene=(per_scene if per_scene > 0 else None),
            min_score=(min_score if min_score > 0 else None),
            whole_peak=whole_peak,
        )
        if find:
            vrs = service._cx_vr_scenes()
            vr = str((service.index().key_meta.get(key) or {}).get("scene_id")) in vrs
            hits = [h for h in hits if (str(h.scene_id) in vrs) == vr]
        out = _search_payload(service, hits, enrich=enrich, limit=limit)
        if find:
            service.find_said(out["items"], concept)
        return out

    @app.get("/api/search/within")
    def search_within(
        key: str, t: float, by: str = "", performer: str = "", order: str = Query("spread", pattern="^(spread|best|all)$"),
        start: int = Query(0, ge=0), concept: str = "",
    ):
        """Frames from the scene this one is in or, with `performer`, from that performer's other scenes. `by`: the
        concept their percentages are for. `concept`: the one whose answers they show. Only reads."""
        try:
            hits, found = service.find_within(key, t, by, performer, order, start)
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        out = _search_payload(service, hits)
        service.find_said(out["items"], concept)
        return {**out, "found": found}

    @app.post("/api/search/picks")
    def search_picks(body: dict = Body(...)):
        """More like the frames you said yes to on the Find page, and less like the no's. Saves nothing."""
        try:
            yes, no = ([(str(k), float(t)) for k, t in (body.get(x) or [])[:400]] for x in ("yes", "no"))
            hits = service.find_by_picks(yes, no, per_scene=max(0, min(50, int(body.get("per_scene", 3)))))
        except (TypeError, ValueError):
            raise HTTPException(400, "yes and no are lists of [key, time]")
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        out = _search_payload(service, hits)
        service.find_said(out["items"], str(body.get("concept") or ""))
        return out

    @app.get("/api/search/text")
    def search_text(
        q: str, top_k: int = Query(60, ge=1, le=20000), taste: bool = False, per_scene: int = 3,
        min_score: float = 0.0, neg_weight: float = 0.5, enrich: int = Query(300, ge=0, le=5000), concept: str = "",
        start: int = Query(0, ge=0), weakest: bool = False, skip: str = "", aside: bool = False,
    ):
        """`concept`: one of yours by its id, whatever's in `q`. For those, `start`: only the next `enrich`
        from there; `weakest`: the least sure that still count, without the scenes in `skip`; `aside`: only what
        the second look set aside."""
        head, _, rest = q.partition(":")
        if not concept and head.strip().lower() in ("sound", "motion") and rest.strip():
            sense, what = head.strip().lower(), rest.strip()
            key = service.sense_concept_key(sense, what)      # one of your named sound / motion concepts
            if key:
                out = _search_payload(service, service.sense_concept_search(key, top_k=top_k), enrich=enrich)
                out["concept"] = what
                out[sense] = what
                return out
            if sense == "sound":                               # else: what it sounds like, in words
                return search_sound(what, top_k=top_k, enrich=enrich)
            raise HTTPException(404, f"no motion concept called “{what}” — save one in Lab → Motion")
        # one of your trained concepts, by name: search with what Peaks learned from you
        slugs = [s for s, nm in service.trained_concepts() if (s == concept if concept else nm.strip().lower() == q.strip().lower())]
        if concept and not slugs:
            raise HTTPException(404, "teach this concept first: mark a few yes and no")
        if slugs:                                  # (flat and VR scenes both, when it's taught for both)
            each = [service.concept_found(s, top_k=top_k, per_scene=per_scene if per_scene > 0 else None, min_score=min_score,
                                          start=start // top_k * top_k, weakest=weakest, skip=skip.split(","), closer="only" if aside else "") for s in slugs]
            hits = sorted(((h, s) for s, (hs, _) in zip(slugs, each) for h in hs), key=lambda x: x[0].score if weakest else -x[0].score)[:top_k]
            if start:
                hits = hits[start % top_k:][:enrich]
            out = _search_payload(service, [h for h, _ in hits], enrich=enrich)
            store = service._cx_store()
            yes = {s: store.labeled_ids(s) for s in slugs}         # (what you said no to isn't in here)
            of = {(h.key, round(h.time, 2)): s for h, s in hits}
            for it in out["items"]:                                # which concept a Yes or No on it teaches
                it["cx"] = s = of[it["key"], it["time"]]
                it["said"] = 1 if (it["key"], it["time"]) in yes[s] else None
                it["side"] = "vr" if service._cx_is_vr(s) else "flat"
            out["found"] = {k: sum(f[k] for _, f in each) for k in ("moments", "scenes", *(("more",) if weakest else ()))}
            if (gone := sum(f.get("aside", 0) for _, f in each)):
                out["found"]["aside"] = gone
            out["found"].update({k: next(f[k] for _, f in each if f.get(k)) for k in ("eased", "why") if any(f.get(k) for _, f in each)})
            out["concept"] = q.strip()
            return out
        if not service.has_clip_index():
            raise HTTPException(
                400, "no CLIP index — run an embed pass with PEAKS_MODEL=clip"
            )
        tk = None if min_score > 0 else top_k       # min_score → return ALL matches
        try:
            hits = service.search_text(
                q, top_k=tk, taste=taste, neg_weight=neg_weight,
                per_scene=(per_scene if per_scene > 0 else None),
                min_score=(min_score if min_score > 0 else None),
            )
        except ImportError as exc:
            raise HTTPException(500, f"CLIP unavailable: {exc}")
        out = _search_payload(service, hits, enrich=enrich)
        service.find_said(out["items"])
        return out

    @app.get("/api/search/sound")
    def search_sound(q: str, top_k: int = Query(60, ge=1, le=5000), enrich: int = Query(300, ge=0, le=5000)):
        if not q:
            raise HTTPException(400, "say what it should sound like")
        try:
            hits = service.sound_search(q, top_k=top_k)
        except Exception as exc:  # noqa: BLE001 — no CLAP model yet
            raise HTTPException(503, f"sound search unavailable: {exc}")
        out = _search_payload(service, hits, enrich=enrich)
        out["sound"] = q
        return out

    # --- hearing: Peaks listens ----------------------------------------------------

    @app.get("/api/hear")
    def hear_get():
        d = service.hear_status()
        j = jobs.running("hear")
        d["running"] = j.as_dict() if j is not None else None
        return d

    @app.post("/api/hear")
    def hear_run():
        return _bg_run("hear", service.run_hear)

    @app.post("/api/hear/clear-error")
    def hear_clear():
        service.sense_clear("hear")
        _hear_next["at"] = 0.0
        return {"ok": True}

    @app.post("/api/hear/retry-failed")
    def hear_retry_failed():
        """Try the files Hearing couldn't read again on the next run."""
        _hear_next["at"] = 0.0
        return service.sense_retry_failed("hear")

    @app.post("/api/hear/settings")
    def hear_settings(body: dict = Body(...)):
        out = service.save_hear_settings(on=body.get("on"), per_run=body.get("per_run"))
        if body.get("on") is False:                  # switched off: the run in progress stops too
            j = jobs.running("hear")
            if j is not None:
                j.paused_for = None
                j.log("switched off — stopping")
                j.request_cancel()
            jobs.pause_pop("hear")
        return out

    # --- the Lab's explorers: more of this / less of this ---------------------------

    def _sense_ok(sense: str):
        if sense not in ("sound", "motion"):
            raise HTTPException(404, "unknown sense")

    @app.get("/api/lab/{sense}/deck")
    def lab_deck(sense: str, mode: str = "discover", n: int = Query(12, ge=1, le=40), concept: str | None = None):
        _sense_ok(sense)
        try:
            return service.sense_deck(sense, mode=mode, n=n, concept=concept)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, str(exc))

    @app.post("/api/lab/{sense}/mark")
    def lab_mark(sense: str, body: dict = Body(...)):
        _sense_ok(sense)
        try:
            return service.sense_mark(sense, str(body["scene_id"]), float(body["t"]), int(body.get("label", 1)),
                                      concept=body.get("concept") or None)
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/lab/{sense}/taste")
    def lab_taste(sense: str):
        _sense_ok(sense)
        return {**service.sense_taste(sense), "concepts": service.sense_concepts(sense)}

    @app.post("/api/lab/{sense}/concepts")
    def lab_concept_save(sense: str, body: dict = Body(...)):
        _sense_ok(sense)
        try:
            return service.sense_concept_save(sense, body.get("name", ""))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    # --- motion: Peaks watches how moments move -------------------------------------

    @app.get("/api/motion")
    def motion_get():
        d = service.motion_status()
        j = jobs.running("motion")
        d["running"] = j.as_dict() if j is not None else None
        return d

    @app.post("/api/motion")
    def motion_run():
        return _bg_run("motion", service.run_motion)

    @app.post("/api/motion/clear-error")
    def motion_clear():
        service.sense_clear("motion")
        _motion_next["at"] = 0.0
        return {"ok": True}

    @app.post("/api/motion/retry-failed")
    def motion_retry_failed():
        """Try the files Motion couldn't read again on the next run."""
        _motion_next["at"] = 0.0
        return service.sense_retry_failed("motion")

    @app.post("/api/motion/span-check")
    def motion_span_check():
        return service.motion_span_check()

    @app.post("/api/motion/settings")
    def motion_settings(body: dict = Body(...)):
        out = service.save_motion_settings(on=body.get("on"), per_run=body.get("per_run"))
        if body.get("on") is False:                  # switched off: the run in progress stops too
            j = jobs.running("motion")
            if j is not None:
                j.paused_for = None
                j.log("switched off — stopping")
                j.request_cancel()
            jobs.pause_pop("motion")
        return out

    # --- taste (explicit thumbs → personalized ranking) ---------------------

    @app.get("/api/labels")
    def labels(profile: str | None = None):
        counts = service.label_counts(profile)
        counts["has_model"] = service.has_taste(profile)
        return counts

    @app.post("/api/label")
    def add_label(
        t: float, label: int, key: str | None = None,
        scene_id: str | None = None, profile: str | None = None, pick: bool = False,
    ):
        # the megaboard rates by scene_id+time (it has no cache key) — resolve it
        # the same way "more like this moment" does.
        if key is None and scene_id is not None:
            key = service._key_for_scene(scene_id, service._model_name())
        if key is None:
            raise HTTPException(400, "need a key or a resolvable scene_id")
        if label not in (0, 1):
            raise HTTPException(400, "label is 1 (👍) or 0 (👎)")
        res = service.add_label(key, t, label, profile=profile, scene_id=scene_id)
        if pick and scene_id is not None:          # an answer on one of Peaks' picks
            service.record_pick_feedback(scene_id, t, label)
        # hands-off training: once enough new ratings pile up, retrain the taste
        # model in the background so "Train now" is optional. One train at a time.
        res["autotrain"] = False
        if service.autotrain_due(profile) and not jobs.held():
            try:
                jobs.start("train", lambda j: service.train_taste(profile=profile, mode="quick"))
                service.reset_labels_since_train()
                res["autotrain"] = True
            except RuntimeError:
                pass  # a train is already running; the next rating retries
        return res

    @app.get("/api/taste/visual")
    def taste_visual(per_mode: int = 6, profile: str | None = None):
        """Your taste as frames (nearest to each taste mode) — the visual
        replacement for the CLIP 'known for' words."""
        return service.taste_visual(per_mode=per_mode, profile=profile)

    @app.get("/api/taste/labels")
    def taste_labels(profile: str | None = None, limit: int | None = None, offset: int = 0):
        """Your taste labels as editable frames (paginated), for the For You editor."""
        return service.list_labels(profile, limit=limit, offset=offset)

    @app.get("/api/scene/{scene_id}/clock")
    async def scene_clock(scene_id: str, clock: float = 0.0, start: float | None = None, vdur: float | None = None):
        """Any player's right-click: where its clock is on the scene's own timeline."""
        return await _side("scene-side", 6, service.scene_clock, scene_id, clock, start=start, vdur=vdur)

    @app.post("/api/label/pending")
    def add_pending_label(scene_id: str, t: float, label: int, profile: str | None = None):
        """A 👍/👎 on a scene Peaks hasn't processed yet — counted once it has."""
        if label not in (0, 1):
            raise HTTPException(400, "label is 1 (👍) or 0 (👎)")
        if service._key_for_scene(scene_id, service._model_name()):
            return {"pending": 0, **service.add_label(service._key_for_scene(scene_id, service._model_name()),
                                                      t, label, profile=profile, scene_id=scene_id)}
        return service.add_pending_label(scene_id, t, label, profile=profile)

    @app.delete("/api/label/pending")
    def remove_pending_label(scene_id: str, t: float, profile: str | None = None):
        return service.remove_pending_label(scene_id, t, profile=profile)

    @app.delete("/api/label")
    def remove_label(t: float, key: str | None = None,
                     scene_id: str | None = None, profile: str | None = None):
        if key is None and scene_id is not None:
            key = service._key_for_scene(scene_id, service._model_name())
        if key is None:
            raise HTTPException(400, "need a key or a resolvable scene_id")
        return service.remove_label(key, t, profile=profile)

    @app.post("/api/taste/delete")
    def delete_taste(
        within_minutes: float | None = None,
        profile: str | None = None,
        purge_apexes: bool = False,
    ):
        """Erase learned taste — all of it (within_minutes omitted/0) or just the
        last N minutes. Retrains from what's left, or drops the model. With
        `purge_apexes` on a full wipe, also deletes the ⭐ apex markers in Stash."""
        return service.delete_taste(
            profile=profile, within_minutes=within_minutes, purge_apexes=purge_apexes
        )

    @app.post("/api/train")
    def train_taste(profile: str | None = None, model: str | None = None):
        """The quick retrain: refit the last-measured model variant (seconds)."""
        try:
            out = service.train_taste(profile=profile, model=model, mode="quick")
            service.reset_labels_since_train()
            return out
        except Exception as exc:  # noqa: BLE001 — surface training issues to the UI
            raise HTTPException(400, str(exc))

    @app.post("/api/taste/measure")
    def taste_measure(profile: str | None = None):
        """The full Train & measure, as a background job (progress in the tray)."""
        try:
            job = jobs.start("taste-measure", lambda j: service.train_taste(
                profile=profile, mode="full", job=j), args=ASKED)
        except RuntimeError:
            raise HTTPException(409, "a measure is already running")
        service.reset_labels_since_train()
        return {"job": job.id}

    @app.get("/api/taste/quality")
    def taste_quality(profile: str | None = None, last: int = 20):
        """The held-out benchmark history — one entry per training."""
        return service.taste_quality(profile=profile, last=last)

    @app.get("/api/taste/saved")
    def taste_saved(profile: str | None = None):
        """Where your saved moments stand (for the Taste card)."""
        try:
            return service.saved_moments_audit(profile)
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, str(exc))

    @app.post("/api/board/exposure")
    def board_exposure(body: ExposureIn):
        """The megaboard's batch of showings (weighted by grid size) and your
        responses per scene — the evidence behind "often passed over"."""
        return service.record_board_exposure(shows=dict(list(body.shows.items())[:2000]),
                                             pos=body.pos, neg=body.neg)

    @app.post("/api/taste/engage")
    def taste_engage(scene_id: str, t: float, kind: str = "dwell"):
        """A soft positive: you sought to `t` in the Review player and stayed."""
        return service.record_engagement(scene_id, t, kind=kind)

    # --- taste profiles (separate 👍/👎, saved moments, model, feed) ---------

    @app.get("/api/profiles")
    def list_profiles():
        """Every taste profile — the default first — for the For You switcher."""
        return {"profiles": service.list_profiles(), "default": service.cfg.markers.tag_name}

    @app.post("/api/profiles")
    def create_profile(name: str):
        try:
            return {"profiles": service.create_profile(name),
                    "default": service.cfg.markers.tag_name}
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.delete("/api/profiles")
    def delete_profile(name: str, purge_apexes: bool = False):
        try:
            return service.delete_profile(name, purge_apexes=purge_apexes)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    # --- "For You": taste-centroid recommendations + active-learning trainer -

    @app.get("/api/foryou")
    def foryou(top_k: int = Query(60, ge=1, le=5000), recent: int = 0, rebuild: bool = False,
               profile: str | None = None, daily: bool = False):
        # daily: a rank-weighted shuffle seeded by today's date — changes every day
        seed = int(__import__("time").strftime("%Y%m%d")) if daily else None
        r = service.recommend(top_k=top_k, recent=recent, rebuild=rebuild, profile=profile,
                              shuffle=True if daily else None, seed=seed)
        return {
            "items": _hit_payload(service, r["hits"]),
            "sources": r["sources"], "total": r["total"], "model": r["model"],
            "reranked": r["reranked"], "diversified": r.get("diversified", False),
        }

    @app.get("/api/foryou/next")
    def foryou_next(profile: str | None = None):
        # deliberately lightweight (no scene_meta fetch) so rapid swiping never
        # blocks on Stash — the viewer loads full metadata on click.
        hit = service.next_uncertain(profile=profile)
        if not hit:
            return {"item": None}
        sid = hit["scene_id"]
        return {"item": {
            "scene_id": sid, "key": hit["key"], "time": hit["time"], "score": 0.0,
            "thumb": f"/api/frame?key={hit['key']}&t={hit['time']:g}",
            "stream": service.stream_url(sid, start=hit["time"]) if sid else None,
            "title": "", "performers": [],
        }}

    @app.get("/api/foryou/sample")
    def foryou_sample(count: int = 10):
        # Taste Picker: a batch of random frames to eyeball and tap. Lightweight
        # (no scene_meta) like /api/foryou/next so the collage loads instantly.
        items = []
        for hit in service.sample_frames(count=count):
            sid = hit["scene_id"]
            items.append({
                "scene_id": sid, "key": hit["key"], "time": hit["time"], "score": 0.0,
                "thumb": f"/api/frame?key={hit['key']}&t={hit['time']:g}",
                "stream": service.stream_url(sid, start=hit["time"]) if sid else None,
            })
        return {"items": items}

    @app.get("/api/taste/scale")
    def taste_scale():
        """Your library's taste cutoffs for the plain-words scale (null until the
        model's scores are ready — the UI then shows plain numbers)."""
        return service.taste_scale()

    @app.get("/api/taste/metrics")
    def taste_metrics(threshold: float | None = None):
        """Taste-score distribution + how many moments/scenes meet your bar
        (a whole-library pass: snapshotted like the summary)."""
        if threshold is None:
            return _snap("taste_metrics", service.taste_metrics, stale_for=1800)
        return service.taste_metrics(threshold=threshold)

    @app.get("/api/foryou/board")
    def foryou_board(count: int = 400, exclude: str = "", min_score: float = 0.0,
                     profile: str | None = None):
        """The endless For You megaboard's supply — one peak per scene across your
        whole vetted library (≥1 moment for every scene), scored by your trained
        model when you have one. `min_score` is an optional tightener (0 = off →
        every scene's peak; raise it → only your strongest). `exclude` marches the
        stream forward. Returns the coverage numbers (`scenes`/`moments` matching at
        this floor, and how the score was computed) so the board can show them."""
        seen = {s for s in exclude.split(",") if s}
        r = service.board_pool(
            count=count, per_scene=4, exclude=seen, min_score=min_score, profile=profile,
        )
        return {
            "items": _hit_payload(service, r["hits"]),
            "scenes": r.get("scenes", 0), "moments": r.get("moments", 0),
            "scored_by": r.get("scored_by"),
        }

    @app.get("/api/board/performer")
    def board_performer(scene_id: str, count: int = 300):
        """Moments from other scenes featuring this scene's lead performer —
        the megaboard's 'more from this actress' pivot."""
        r = service.performer_board(scene_id, count=count)
        return {"performer": r["performer"], "items": _hit_payload(service, r["hits"])}

    @app.get("/api/board/performer_moment")
    def board_performer_moment(scene_id: str, t: float = 0.0, count: int = 300,
                               whole_peak: bool | None = None):
        """Moments across this scene's lead performer, ranked by similarity to THIS
        moment — the megaboard's 'more of this moment, same actress' pivot."""
        r = service.performer_moment_matches(scene_id, t, count=count, whole_peak=whole_peak)
        return {"performer": r["performer"], "items": _hit_payload(service, r["hits"])}

    @app.get("/api/scene/{scene_id}/moments")
    def scene_moments(scene_id: str, count: int = 300):
        """A diverse, time-spread set of moments from ONE scene — the megaboard's
        'more moments in this scene' pivot."""
        r = service.scene_moments(scene_id, count=count)
        return {"items": _hit_payload(service, r["hits"])}

    @app.get("/api/performer/best")
    def performer_best(
        name: str | None = None, id: str | None = None, scene_id: str | None = None,
        count: int = 200, per_scene: int = 6, query: str | None = None,
        min_score: float = 0.0, spread: bool = False,
        enrich: int | None = Query(None, ge=0, le=5000),
    ):
        """A performer's best moments (taste-ranked, or by a focus `query`) — the
        preview you save as a collection. `spread` gives a diverse span of her
        scenes; `min_score` keeps only her moments at/above that taste floor."""
        r = service.performer_best(
            name=name, performer_id=id, scene_id=scene_id,
            count=count, per_scene=per_scene, query=query or None,
            min_score=min_score, spread=spread,
        )
        if enrich is None:
            return {"performer": r["performer"], "items": _hit_payload(service, r["hits"])}
        # a board pivot: full details for the first `enrich`, the rest light
        hidden = service.hidden_scene_ids()
        hits = [h for h in r["hits"] if str(h.scene_id) not in hidden] if hidden else r["hits"]
        return {"performer": r["performer"], "items": _search_payload(service, hits, enrich=enrich)["items"]}

    @app.get("/api/performers")
    def performers(sort: str = "moments", refresh: bool = False):
        try:
            rows = service.performer_stats(rebuild=refresh)
        except Exception as exc:  # noqa: BLE001 — Stash unreachable / timed out
            raise HTTPException(503, f"Couldn't reach Stash to build the performer list: {exc}")
        keyf = {
            "moments": lambda r: r.get("moments", 0),
            "scenes": lambda r: r.get("scenes", 0),
            "taste": lambda r: (r.get("taste_best") or 0),
            "affinity": lambda r: (r.get("affinity") or 0),
            "engagement": lambda r: (r.get("tier_score", 0), r.get("o_counter", 0)),  # tiers, not summed O
        }.get(sort, lambda r: r.get("moments", 0))
        return {"performers": sorted(rows, key=keyf, reverse=True)}

    @app.get("/api/performer/detail")
    def performer_detail(id: str | None = None, name: str | None = None):
        d = service.performer_detail(name=name, performer_id=id)
        d["items"] = _hit_payload(service, d.pop("hits"))
        return d

    @app.get("/api/performers/similar")
    def performers_similar(id: str, k: int = 8):
        return {"similar": service.similar_performers(id, k=k)}

    @app.get("/api/performer/roulette")
    def performer_roulette():
        return service.performer_roulette()

    @app.post("/api/performers/hall-of-fame")
    def hall_of_fame(top_n: int = 10):
        return service.hall_of_fame(top_n=top_n)

    # --- performer review: one performer at a time --------------------------------

    @app.get("/api/perf-review")
    def perf_review_list(q: str | None = None, limit: int = Query(60, ge=1, le=500)):
        try:
            return service.perf_review_list(q=q, limit=limit)
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, f"Couldn't read the library: {exc}")

    @app.get("/api/perf-review/random")
    def perf_review_random(exclude: str | None = None):
        p = service.perf_review_random(exclude=exclude)
        if p is None:
            raise HTTPException(404, "no performer with 3+ scenes to review")
        return p

    @app.get("/api/perf-review/{pid}")
    def perf_review_brief(pid: str):
        try:
            return service.perf_review_brief(pid)
        except LookupError as exc:
            raise HTTPException(404, str(exc))

    @app.post("/api/perf-review/{pid}/done")
    def perf_review_done(pid: str, body: dict | None = None):
        return service.perf_review_done(pid, body or {})

    @app.get("/api/performers/directory")
    def performers_directory(refresh: bool = False, if_none_match: str | None = Header(None)):
        """Every Stash performer + Peaks' figures, for the Performers page (served
        from cache; refreshed in the background). Starts caching pictures in the
        background when many are missing."""
        import hashlib
        import json as _json

        if refresh:                     # ↻: re-read Stash now, rebuild the leaderboard behind
            try:
                service._fetch_stash_performers()
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(503, f"Couldn't read performers from Stash: {exc}")
            threading.Thread(target=lambda: service.performer_stats(rebuild=True),
                             daemon=True, name="peaks-perf-stats").start()
        try:
            d = service.performer_directory()
        except Exception as exc:  # noqa: BLE001 — Stash unreachable and nothing cached
            raise HTTPException(503, f"Couldn't read performers from Stash: {exc}")
        in_lib = sum(1 for p in d["performers"] if p["lib"])
        if d["photos_missing"] and d["photos_missing"] > 0.2 * max(1, in_lib) and not jobs.running("perf-photos") and not jobs.held():
            try:
                jobs.start("perf-photos", service.warm_performer_photos)
            except RuntimeError:
                pass
        ver = (id(d.get("performers")), d.get("stats_ready"), d.get("photos_missing"), len(d.get("performers") or ()))
        memo = service.__dict__.get("_perf_dir_body")
        if memo is None or memo[0] != ver:
            body = _json.dumps(d, separators=(",", ":"))
            memo = service._perf_dir_body = (ver, body, '"' + hashlib.md5(body.encode()).hexdigest() + '"')
        _, body, etag = memo
        if if_none_match == etag:
            return Response(status_code=304, headers={"ETag": etag})
        return Response(content=body, media_type="application/json", headers={"ETag": etag})

    @app.get("/api/performer/{pid}/photo")
    async def performer_photo(pid: str, v: int = 0):
        """Her picture, cached on disk. A missing one answers at once (the page shows a
        cover instead) and is built in the background. The URL's `v` changes with
        the picture, so the browser may keep it for a week."""
        import anyio

        data = await anyio.to_thread.run_sync(service.performer_photo_nowait, pid, limiter=_lane("photos", 4))
        if not data:
            raise HTTPException(404, "no picture yet")
        return Response(content=data, media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=604800"})

    @app.get("/api/performer/{pid}/face-crop")
    def performer_face_crop(pid: str, scene_id: str, t: float):
        """One "her face, alone" option: the frame cropped around her face."""
        data = service.face_crop(pid, scene_id, t)
        if not data:
            raise HTTPException(404, "no single face of her there")
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/performer/{pid}/photo/options")
    def performer_photo_options(pid: str):
        return service.performer_photo_options(pid)

    @app.post("/api/performer/{pid}/photo")
    def performer_photo_choose(pid: str, body: dict | None = None):
        """Use a picture ({kind: stash|cover|frame, scene_id|key,t}); an empty
        body goes back to automatic."""
        try:
            return service.choose_performer_photo(pid, body or None)
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/performer/{pid}/profile")
    def performer_profile(pid: str):
        return service.performer_profile(pid)

    @app.get("/api/performer/{pid}/image")
    def performer_image(pid: str):
        try:
            got = service.client().performer_image(pid)
        except Exception:  # noqa: BLE001
            got = None
        if not got:
            raise HTTPException(404, "no image")
        data, ctype = got
        return Response(content=data, media_type=ctype)

    @app.get("/api/radio")
    def radio(exclude: str = "", count: int = 30, profile: str | None = None):
        """Next batch for Taste Radio: top taste moments minus the scene_ids in
        `exclude` (comma-separated), so the stream never replays what you've seen."""
        seen = {s for s in exclude.split(",") if s}
        # shuffle=True → rank-weighted random order (fresh entropy each fetch), so
        # the stream varies every session instead of replaying the same top-ranked
        # sequence; strong taste matches still stay likely near the front.
        r = service.recommend(top_k=count, exclude=seen, shuffle=True, profile=profile)
        return {"items": _hit_payload(service, r["hits"])}

    @app.get("/api/models")
    def get_models():
        return service.get_models()

    @app.post("/api/models")
    def save_models(body: ModelsIn):
        if body.dino_model and body.dino_model != service.get_models().get("dino_model"):
            _no_switch_while_running()
        try:
            return service.save_models(
                dino_model=body.dino_model, clip_model=body.clip_model,
                peak_pool=body.peak_pool,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/export-settings")
    def get_export_settings():
        return service.get_export_settings()

    @app.post("/api/export-settings")
    def save_export_settings(body: ExportSettingsIn):
        try:
            return service.save_export_settings(res=body.res, fps=body.fps, codec=body.codec)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    # --- catalogue: grade & filter with the user's tiers (5★ + O-count) -----

    @app.get("/api/catalogue")
    def catalogue(
        tier: str | None = None, res: str | None = None, min_mbps: float | None = None,
        q: str | None = None, sort: str | None = None, offset: int = 0,
        limit: int = Query(60, ge=1, le=500), refresh: bool = False,
        view: str | None = None, new: bool = False,
        performer: str | None = None, studio: str | None = None, tag: str | None = None,
        date_from: str | None = None, date_to: str | None = None,
        dur_min: float | None = None, dur_max: float | None = None, ids_only: bool = False,
        dir: str | None = Query(None, pattern="^(asc|desc)$"), performer_id: str | None = None,
        performer_ids: list[str] | None = Query(None), perf_mode: str = Query("all", pattern="^(all|any)$"),
        studios: list[str] | None = Query(None), tags: list[str] | None = Query(None),
        tags_not: list[str] | None = Query(None), vr: str | None = Query(None, pattern="^(vr|flat)$"),
        added_from: str | None = None, added_to: str | None = None,
        saves: str | None = Query(None, pattern="^(yes|no)$"), min_o: int | None = Query(None, ge=0),
        size_min: float | None = Query(None, ge=0), size_max: float | None = Query(None, ge=0),
        organized: str | None = Query(None, pattern="^(yes|no)$"),
        pic: str | None = Query(None, pattern="^(low|good|excellent|noscore|upscaled|unmeasured)$"),
        pic_min: int | None = Query(None, ge=0, le=100), cell: str | None = None,
        concept: str | None = None, concept_min: float | None = Query(None, ge=0, le=1),
        concepts: list[str] | None = Query(None), concepts_not: list[str] | None = Query(None),
        concept_mode: str = Query("all", pattern="^(all|any)$"),
    ):
        try:
            return service.catalogue(concepts=concepts, concepts_not=concepts_not, concept_mode=concept_mode, cell=cell, concept=concept, concept_min=concept_min, tier=tier, res=res, min_mbps=min_mbps, q=q, sort=sort, dir=dir,
                                     performer_id=performer_id, performer_ids=performer_ids,
                                     perf_mode=perf_mode, studios=studios, tags=tags, tags_not=tags_not,
                                     vr=vr, added_from=added_from, added_to=added_to, saves=saves,
                                     min_o=min_o, size_min=size_min, size_max=size_max, organized=organized,
                                     pic=pic, pic_min=pic_min,
                                     offset=max(0, offset), limit=limit, refresh=refresh,
                                     view=view, new=new, performer=performer, studio=studio,
                                     tag=tag, date_from=date_from, date_to=date_to,
                                     dur_min=dur_min, dur_max=dur_max, ids_only=ids_only)
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, f"Stash unreachable: {exc}")

    @app.post("/api/catalogue/grade")
    def catalogue_grade(body: GradeIn):
        try:
            out = service.grade_scene(body.scene_id, body.grade, no_learn=body.no_learn)
            if body.settle:
                r = service.settle_ruling_for(body.scene_id)
                out = {**out, "settled": bool(r), "ruling_prev": (r or {}).get("previous") if isinstance(r, dict) else None}
            return out
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"Stash update failed: {exc}")

    @app.post("/api/catalogue/keep")
    def catalogue_keep(scene_id: str, undo: bool = False):
        """'Keep as is': answer a suggestion at the current tier — nothing is
        written to Stash. `undo` takes the answer back."""
        try:
            return service.undo_keep(scene_id) if undo else service.keep_as_is(scene_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc))

    @app.get("/api/verdicts")
    def verdicts():
        return service.verdict_status()

    @app.post("/api/verdicts/clear")
    def verdicts_clear():
        return service.clear_verdicts()

    @app.post("/api/catalogue/restore")
    def catalogue_restore(body: RestoreIn):
        try:
            return service.restore_scene_grade(body.scene_id, body.rating100, body.o_counter,
                                               tag_ids=body.tag_ids, organized=body.organized)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"Stash update failed: {exc}")

    def _library_job(fn):
        """Library writes run as one 'library' job at a time (sequential Stash
        writes, so the renamer plugin handles one scene at a time)."""
        try:
            return jobs.start("library", fn).as_dict()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    @app.post("/api/catalogue/grade-bulk")
    def catalogue_grade_bulk(body: BulkGradeIn):
        from ..tiers import grades

        if body.grade not in grades():
            raise HTTPException(400, f"unknown grade: {body.grade}")
        if not body.scene_ids:
            raise HTTPException(400, "no scenes selected")
        return _library_job(lambda j: service.grade_bulk(j, body.scene_ids, body.grade))

    @app.post("/api/catalogue/restore-bulk")
    def catalogue_restore_bulk(body: BulkRestoreIn):
        items = [i.model_dump() for i in body.items]
        return _library_job(lambda j: service.restore_bulk(j, items))

    @app.get("/api/catalogue/delete-preview")
    def catalogue_delete_preview(ids: str | None = None):
        try:
            return service.delete_preview([i for i in ids.split(",") if i] if ids else None)
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, str(exc))

    @app.post("/api/catalogue/delete")
    def catalogue_delete(body: DeleteIn):
        """Delete rejected (1★) scenes and their files. Each is re-checked right
        before deletion; anything no longer 1★ is refused."""
        if not body.confirm:
            raise HTTPException(409, "deleting removes the files from disk — preview, then confirm")
        caps = service.capabilities()
        if not caps["ops"].get("scenesDestroy"):
            raise HTTPException(501, caps["reason"] or "this Stash version can't delete scenes")
        ids = body.scene_ids
        if ids is None:          # only what you previewed: never "every 1★ there is right now"
            raise HTTPException(400, "send the scene ids you previewed (delete-preview → ids)")
        if not ids:
            raise HTTPException(400, "no rejected scenes to delete")
        return _library_job(lambda j: service.delete_scenes(j, ids, confirm=True, reason="reject",
                                                            delete_file=body.delete_file))

    # --- browsing: facets, saved views, storage --------------------------------

    @app.get("/api/catalogue/summary")
    def catalogue_summary():
        try:
            return _snap("summary", service.library_summary)
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, str(exc))

    # --- picture quality ----------------------------------------------------------
    @app.get("/api/picture/status")
    def picture_status():
        st = service.picture_status()
        j = jobs.running("picture")
        st["running"] = j.as_dict() if j is not None else None
        return st

    @app.post("/api/picture/backfill")
    def picture_backfill(on: bool = True):
        """Measure the whole library when idle (resumable) — or stop that."""
        st = service.picture_backfill(on)
        if on:
            _start_picture(service, jobs)
        else:
            j = jobs.running("picture")
            if j is not None:
                j.request_cancel()
        return st

    @app.get("/api/picture/pair")
    def picture_pair():
        return {"pair": service.picture_pair()}

    @app.post("/api/picture/answer")
    def picture_answer(body: dict = Body(...)):
        try:
            return service.picture_answer(str(body.get("a")), str(body.get("b")), str(body.get("ans")))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/picture/one")
    def picture_one():
        """The next file to rate on its own (unrated, not VR, least sure first)."""
        return service.picture_one() or {"one": None}

    @app.post("/api/picture/rate")
    def picture_rate(body: dict = Body(...)):
        try:
            return service.picture_rate(str(body.get("key")), int(body.get("band")))
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/picture/still/{safe}/{kind}")
    def picture_still(safe: str, kind: str):
        p = service.picture_still(safe, kind)
        if p is None:
            raise HTTPException(404, "no such still")
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/catalogue/suggest")
    def catalogue_suggest(q: str = "", limit: int = Query(6, ge=1, le=20)):
        """What's typed so far → matching performers (incl. aliases), studios,
        tags and scenes, for the search box and the / palette."""
        try:
            return service.catalogue_suggest(q, limit=limit)
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, f"Stash unreachable: {exc}")

    @app.get("/api/studios")
    def studios(q: str | None = None, sort: str = Query("scenes", pattern="^(scenes|best|name|recent)$")):
        try:
            return service.studios_list(q=q, sort=sort)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"Stash unreachable: {exc}")

    @app.get("/api/studio")
    def studio(name: str):
        """One studio's page (by name: Stash studio names are unique)."""
        try:
            return service.studio_profile(name)
        except LookupError as exc:
            raise HTTPException(404, str(exc))

    @app.get("/api/board/studio")
    def board_studio(name: str, count: int = Query(3000, ge=1, le=10000), per_scene: int = Query(4, ge=1, le=50)):
        """Megaboard source: the best moments of every scene from one studio."""
        try:
            r = service.studio_board(name, count=count, per_scene=per_scene)
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, str(exc))
        return {"items": _hit_payload(service, r["hits"]), "scenes": r["scenes"], "label": r["label"]}

    @app.get("/api/performer/{pid}/costars")
    def performer_costars(pid: str):
        return {"costars": service.performer_costars(pid)}

    @app.get("/api/catalogue/facets")
    def catalogue_facets():
        try:
            return service.catalogue_facets()
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, str(exc))

    @app.get("/api/catalogue/saved-views")
    def saved_views():
        return {"items": service.saved_views()}

    @app.post("/api/catalogue/saved-views")
    def save_view(body: SavedViewIn):
        try:
            return {"items": service.save_view(body.name, body.params)}
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.delete("/api/catalogue/saved-views")
    def delete_view(name: str):
        return {"items": service.delete_view(name)}

    @app.get("/api/storage")
    def storage():
        try:
            return service.storage()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, str(exc))

    # --- ingest: scan → identify → auto tag (Stash) → embed → duplicates --------

    @app.get("/api/hold")
    def hold_get():
        """The top bar's pause: is it on, and how long is left."""
        import time as _t

        left = max(0.0, jobs.hold_until - _t.time())
        return {"held": jobs.held(), "until": jobs.hold_until if left else None, "left_s": round(left)}

    @app.post("/api/hold")
    def hold_on(minutes: float = Query(60, ge=1, le=24 * 60)):
        """Pause all automatic work for `minutes` (1 hour by default); what you ask for still runs."""
        paused = _hold_jobs(service, jobs, minutes)
        kept = [k for k in (*PAUSABLE, *HOLD_STOPS) if k not in paused and jobs.running(k) is not None]
        return {**hold_get(), "paused": [JOB_LABELS.get(k, k) for k in paused],
                "kept": [JOB_LABELS.get(k, k) for k in kept]}

    @app.delete("/api/hold")
    def hold_off():
        """Carry on now: what the pause stopped starts again, the senses resume in order."""
        jobs.unhold()
        started = _restart_held(service, jobs)
        try:
            _resume_paused(service, jobs)
        except Exception:  # noqa: BLE001
            pass
        return {**hold_get(), "started": [JOB_LABELS.get(k, k) for k in started]}

    @app.post("/api/ingest")
    def ingest(confirm: bool = False):
        if jobs.running("embed") is not None and not confirm:
            raise HTTPException(409, {"needs_confirm": True, "message": (
                "An embed pass is running. The ingest's Stash scan will compete with it "
                "for memory (the embed keeps its model and index loaded).\n\n"
                "Start the ingest anyway?")})
        caps = service.capabilities()
        missing = [op for op in ("metadataScan", "findJob") if not caps["ops"].get(op)]
        if missing:
            raise HTTPException(501, caps["reason"] or f"this Stash version lacks {', '.join(missing)}")
        try:
            job = jobs.start("ingest", _way_then(jobs, "Ingest", lambda j: service.run_ingest(
                j, embed_busy=lambda: jobs.running("embed") is not None)), args=ASKED)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return job.as_dict()

    @app.get("/api/warm")
    def warm(start: bool = False):
        """Is the library loaded? Pages show 'Loading your library …' meanwhile.
        `start` kicks the background warm-up if nothing is loading it yet."""
        if start:
            _rewarm(service, jobs)
        st = service.warm_status()
        w = jobs.running("warmup")
        if w is not None and not (st["loaded"] and not st["building"]):   # a stale rebuild beside a live index: no banner
            st.update(building=True, stage=(w.progress or {}).get("stage"), pct=(w.progress or {}).get("pct"))
        st["loading"] = (not st["loaded"]) or st["building"]
        return st

    @app.get("/api/seedbox")
    def seedbox():
        """The seedbox pipeline: verdict, script health, throughput, pool, inbox."""
        return service.seedbox_status()

    @app.post("/api/seedbox/refresh")
    def seedbox_refresh():
        """Re-fetch qBittorrent now (at most every 30 s); files are always fresh."""
        return service.seedbox_status(refresh=True)

    @app.post("/api/watching")
    def watching():
        """A Peaks player is in use (sent every 30 s while one plays): the seedbox pull eases off."""
        return service.note_watching()

    @app.get("/api/watch")
    def watch_status():
        return service.watch_status()

    @app.post("/api/watch")
    def watch_update(body: dict | None = None, action: str = "save"):
        """save ({on, paths, settle, quiet}) · check (look now, skip the quiet wait)."""
        body = body or {}
        if action == "check":
            try:
                job = _watch_go(service, jobs, force=True)
            except RuntimeError as exc:
                raise HTTPException(409, str(exc))
            except Exception as exc:  # noqa: BLE001 — say what broke, don't 500 blind
                service.watch_check_failed(exc)
                raise HTTPException(500, f"folder check failed — {type(exc).__name__}: {exc}")
            return {**service.watch_status(), "started": job.as_dict() if job else None}
        if action != "save":
            raise HTTPException(400, "unknown action")
        paths = body.get("paths")
        if paths is not None and not isinstance(paths, list):
            raise HTTPException(400, "paths must be a list")
        return service.save_watch_settings(on=body.get("on"), paths=paths,
                                           settle=body.get("settle"), quiet=body.get("quiet"))

    @app.get("/api/watch/dirs")
    def watch_dirs(under: str | None = None):
        return service.watch_dirs(under)

    @app.get("/api/ingest/scan-options")
    def ingest_scan_options():
        return {"options": service.ingest_scan_options(),
                "labels": {k: v[0] for k, v in service.INGEST_SCAN_FIELDS.items()}}

    @app.post("/api/ingest/scan-options")
    def save_ingest_scan_options(body: dict):
        return {"options": service.save_ingest_scan(body.get("options") or {})}

    @app.get("/api/ingest")
    def ingest_status():
        running = jobs.running("ingest")
        return {"last": service.last_ingest(), "running": running.as_dict() if running else None}

    # --- duplicates -----------------------------------------------------------

    @app.post("/api/duplicates/scan")
    def duplicates_scan(accuracy: str = "exact", duration_diff: float = -1.0):
        from ..stash_client import StashClient

        if accuracy not in StashClient.DUPLICATE_ACCURACY:
            raise HTTPException(400, f"unknown accuracy: {accuracy}")
        caps = service.capabilities()
        if not caps["ops"].get("findDuplicateScenes"):
            raise HTTPException(501, caps["reason"] or "this Stash version has no duplicate finder")
        try:
            job = jobs.start("dupes", lambda j: service.find_duplicates(
                j, accuracy=accuracy, duration_diff=duration_diff))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return job.as_dict()

    @app.get("/api/duplicates")
    def duplicates():
        return service.refresh_duplicate_picks() or {"groups": None}

    # --- Range: the library as a mountain range, and the pipeline, live --------------

    @app.get("/api/range")
    def range_scenes_route(v: str | None = None):
        from .floor import range_scenes

        return range_scenes(service, v)

    @app.get("/api/floor")
    def floor():
        from .floor import floor_state

        return floor_state(service, jobs)

    @app.get("/api/floor/day")
    def floor_day_route():
        from .floor import floor_day

        return floor_day(service)

    @app.get("/api/floor/replay")
    def floor_replay_route(hours: float = Query(24, ge=1, le=168)):
        from .floor import floor_replay

        return {"events": floor_replay(service, hours)}

    @app.get("/range")
    @app.get("/floor")                              # its old name: bookmarks and spare screens
    def range_page():
        from fastapi.responses import RedirectResponse

        return RedirectResponse("/#/range?kiosk=1")

    # --- seedbox jobs: pull / purge / report, run by Peaks ------------------------

    @app.get("/api/seedjobs")
    def seedjobs_status():
        return service.seedjob_status()

    @app.get("/api/whisparr/stuck")
    def whisparr_stuck(refresh: bool = False):
        """Why Whisparr says it "needs help importing" — read from its queue, never changed."""
        try:
            return service.whisparr_stuck(refresh=refresh)
        except RuntimeError as exc:
            raise HTTPException(503, str(exc))

    @app.post("/api/seedjobs/settings")
    def seedjobs_save(body: dict = Body(...)):
        try:
            return service.save_seedjob_settings(body)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/seedjobs/run/{kind}")
    def seedjobs_run(kind: str):
        if kind not in ("pull", "purge", "report"):
            raise HTTPException(404, "unknown job")
        why = None if kind == "report" else service._sj_ready(service.seedjob_settings(), kind)
        if why:
            raise HTTPException(409, why)
        try:
            return jobs.start(f"seed-{kind}", getattr(service, f"run_seed_{kind}")).as_dict()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    # --- upgrades: better copies of your keepers, through Prowlarr -----------------

    @app.get("/api/upgrades")
    def upgrades_list():
        return service.upgrades()

    @app.get("/api/upgrades/settings")
    def upgrades_settings():
        try:                                   # the categories your seedbox pull brings home
            choices = [c["cat"] for c in service.seedjob_settings()["categories"]]
        except Exception:  # noqa: BLE001
            choices = []
        return {**service.upgrade_settings(), "qbt_choices": choices, "qbt_effective": service._upg_category()}

    @app.post("/api/upgrades/settings")
    def upgrades_save_settings(body: dict = Body(...)):
        try:
            return service.save_upgrade_settings(body)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, f"bad setting: {exc}")

    @app.post("/api/upgrades/test")
    def upgrades_test():
        return service.upgrade_test()

    @app.post("/api/upgrades/search/{scene_id}")
    def upgrades_search(scene_id: str):
        from ..prowlarr import ProwlarrError

        try:
            return service.upgrade_search(scene_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except ProwlarrError as exc:
            raise HTTPException(502, str(exc))

    @app.post("/api/upgrades/grab")
    def upgrades_grab(body: dict = Body(...)):
        from ..prowlarr import ProwlarrError
        from ..seedbox import QbtError

        try:
            return service.upgrade_grab(str(body.get("scene_id") or ""), str(body.get("guid") or ""))
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except (ProwlarrError, QbtError) as exc:
            raise HTTPException(502, str(exc))

    @app.post("/api/upgrades/dismiss/{scene_id}")
    def upgrades_dismiss(scene_id: str):
        return service.upgrade_dismiss(scene_id)

    @app.post("/api/upgrades/retry/{scene_id}")
    def upgrades_retry(scene_id: str):
        return service.upgrade_retry(scene_id)

    @app.post("/api/upgrades/exclude-studio")
    def upgrades_exclude(body: dict = Body(...)):
        studio = str(body.get("studio") or "").strip()
        if not studio:
            raise HTTPException(400, "no studio")
        return service.exclude_upgrade_studio(studio)

    @app.post("/api/upgrades/run")
    def upgrades_run():
        try:
            return jobs.start("upgrades", service.run_upgrade_pass, args=ASKED).as_dict()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    @app.post("/api/duplicates/measure")
    def duplicates_measure(body: dict = Body(...)):
        """Measure a group's copies' picture now, so the recommendation can go by it."""
        ids = [str(s) for s in (body.get("scene_ids") or [])][:20]
        if not ids:
            raise HTTPException(400, "no scenes to measure")
        try:
            job = jobs.start("picture-dupes", lambda j: service.picture_measure_scenes(ids, j))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return job.as_dict()

    @app.post("/api/duplicates/resolve")
    def duplicates_resolve(body: DupeResolveIn):
        if not body.confirm:
            raise HTTPException(409, "deleting removes the files from disk — confirm first")
        if not [d for d in body.delete if d != body.keep]:
            raise HTTPException(400, "nothing to delete")
        caps = service.capabilities()
        if not caps["ops"].get("scenesDestroy"):
            raise HTTPException(501, caps["reason"] or "this Stash version can't delete scenes")
        try:
            service.vault_guard([d for d in body.delete if d != body.keep], body.vault_ok)
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        return _library_job(lambda j: service.resolve_duplicate(j, body.keep, body.delete, confirm=True,
                                                                delete_file=body.delete_file, vault_ok=body.vault_ok))

    # --- duplicates in batches: decisions queue, deletions run in the background ---

    def _dupe_drain():
        return _start_dupe_drain(service, jobs)

    @app.get("/api/duplicates/queue")
    def dupe_queue():
        return service.dupe_queue_status()

    @app.post("/api/duplicates/queue")
    def dupe_queue_add(body: DupeQueueIn):
        caps = service.capabilities()
        if not caps["ops"].get("scenesDestroy"):
            raise HTTPException(501, caps["reason"] or "this Stash version can't delete scenes")
        try:
            item = service.dupe_queue_add(body.keep, body.delete, delete_file=body.delete_file, vault_ok=body.vault_ok)
            if body.keep:                                           # your choice teaches picture quality
                service.picture_note_keep(body.keep, body.delete)
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        _dupe_drain()
        return {"item": item, **service.dupe_queue_status()}

    @app.post("/api/duplicates/queue/recommended")
    def dupe_queue_recommended(delete_file: bool = True, body: dict | None = Body(None)):
        """{keys, confirm}: the recommended keep for the groups you were shown."""
        if (body or {}).get("confirm") is not True:
            raise HTTPException(409, "this deletes the other copies: confirm first")
        caps = service.capabilities()
        if not caps["ops"].get("scenesDestroy"):
            raise HTTPException(501, caps["reason"] or "this Stash version can't delete scenes")
        keys = (body or {}).get("keys")
        out = service.dupe_queue_add_recommended(delete_file=delete_file,
                                                 only=set(keys) if isinstance(keys, list) else None)
        _dupe_drain()
        return out

    @app.post("/api/duplicates/queue/{action}")
    def dupe_queue_all(action: str):
        if action == "clear":
            return service.dupe_queue_clear()
        if action in ("stop", "resume"):
            service.dupe_queue_pause(action == "stop")   # the worker stops after the current group
            if action == "resume":
                _dupe_drain()
            return service.dupe_queue_status()
        raise HTTPException(400, "unknown action")

    @app.post("/api/duplicates/queue/{item_id}/{action}")
    def dupe_queue_item(item_id: str, action: str):
        fn = {"undo": service.dupe_queue_undo, "retry": service.dupe_queue_retry,
              "dismiss": service.dupe_queue_dismiss}.get(action)
        if fn is None:
            raise HTTPException(400, "unknown action")
        try:
            out = fn(item_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        if action == "retry":
            _dupe_drain()
        return out

    @app.post("/api/duplicates/ignore")
    def duplicates_ignore(body: DupeIgnoreIn):
        try:
            return {"ignored": service.ignore_duplicate_group(body.scene_ids)}
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/catalogue/tier-tags")
    def catalogue_tier_tags():
        return service.tier_tag_names()

    @app.post("/api/catalogue/tier-tags")
    def catalogue_save_tier_tags(body: TierTagsIn):
        return service.save_tier_tags(body.tags)

    @app.get("/api/catalogue/tag-sync")
    def catalogue_tag_sync_preview():
        try:
            return service.tag_sync_preview()
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, str(exc))

    @app.post("/api/catalogue/tag-sync")
    def catalogue_tag_sync(body: ConfirmIn):
        if not body.confirm:
            raise HTTPException(409, "syncing tier tags lets the renamer move files — preview, then confirm")
        return _library_job(lambda j: service.tag_sync_apply(j, confirm=True))

    @app.post("/api/catalogue/train")
    def catalogue_train():
        try:
            return service.train_tier_model()
        except ImportError:
            raise HTTPException(501, "keeper triage needs scikit-learn (the [ml] extra)")
        except Exception as exc:  # noqa: BLE001 — Stash unreachable etc.
            raise HTTPException(503, str(exc))

    @app.get("/api/catalogue/names")
    def catalogue_names():
        return service.tier_display_names()

    @app.post("/api/catalogue/names")
    def catalogue_save_names(body: TierNamesIn):
        return service.save_tier_names(body.names)

    @app.get("/api/orphans/{scene_id}/suggest")
    def orphan_suggest(scene_id: str):
        try:
            return service.orphan_suggestions(scene_id)
        except Exception as exc:  # noqa: BLE001 — Stash unreachable etc.
            raise HTTPException(503, str(exc))

    @app.post("/api/scene/{scene_id}/performers/add")
    def scene_add_performer(scene_id: str, body: dict):
        pid = str(body.get("performer_id") or "").strip()
        if not pid:
            raise HTTPException(400, "performer_id is required")
        try:
            return service.add_performer(scene_id, pid)
        except LookupError as exc:
            raise HTTPException(404, str(exc))

    @app.post("/api/scene/{scene_id}/performers/set")
    def scene_set_performers(scene_id: str, body: dict):
        ids = body.get("performer_ids")
        if not isinstance(ids, list):
            raise HTTPException(400, "performer_ids must be a list")
        return service.set_scene_performers(scene_id, ids)

    @app.post("/api/orphans/{scene_id}/create-performer")
    def orphan_create_performer(scene_id: str, body: dict):
        try:
            return service.orphan_create_performer(scene_id, str(body.get("name") or ""))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except Exception as exc:  # noqa: BLE001 — Stash unreachable etc.
            raise HTTPException(503, str(exc))

    @app.post("/api/orphans/{scene_id}/not-them")
    def orphan_not_them(scene_id: str, body: dict):
        return service.orphan_not_them(scene_id, str(body.get("performer_id") or ""))

    @app.get("/api/performers/search")
    def performers_search(q: str = ""):
        q = q.strip()
        if len(q) < 2:
            return []
        try:
            # Stash matches by (Go) regex: escape the metacharacters, ignore case
            pat = "(?i)" + "".join("\\" + c if c in ".^$*+?()[]{}|\\" else c for c in q)
            found = service.client().find_performers(pat, limit=12)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, str(exc))
        return [{"id": str(p.get("id")), "name": p.get("name", "")} for p in found]

    @app.get("/api/tiers/explain/{scene_id}")
    def tiers_explain(scene_id: str):
        try:
            return service.tier_explain(scene_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc))

    @app.get("/api/insights/trend")
    def insights_trend(days: int = Query(365, ge=7, le=3650)):
        try:
            return service.library_trend(days=days)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, str(exc))

    @app.get("/api/insights/moments")
    def insights_moments():
        return _snap("moments", service.moment_insights, stale_for=1800)

    @app.get("/api/scene/{scene_id}/picks")
    async def scene_picks(scene_id: str):
        return await _side("scene-side", 6, _scene_picks, scene_id)

    @app.get("/api/scene/{scene_id}/concepts")
    async def scene_concepts(scene_id: str):
        """Where the scene has your concepts, and its frames' times (peaks.web.concepts). Not in
        the picks' lane: when that one is full of slow asks, this still gets its turn."""
        return await _side("scene-quick", 4, service.scene_concepts, scene_id)

    @app.post("/api/scene/{scene_id}/concept-mark")
    def scene_concept_mark(scene_id: str, body: dict = Body(...)):
        """{name, t, label}: the frame nearest t is (not) that concept. {undo}: take the last one back."""
        try:
            if body.get("undo"):
                return service.scene_concept_undo(scene_id, body["undo"])
            return service.scene_concept_mark(scene_id, str(body.get("name") or ""), float(body["t"]), int(body["label"]))
        except LookupError as exc:
            raise HTTPException(404, str(exc).strip("'\""))
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, str(exc))

    def _scene_picks(scene_id: str):
        done = service.answered_picks(scene_id)
        return [{"t": p["t"], "score": p.get("score"), "thumb": p.get("thumb"),
                 **({"start": p["start"], "end": p["end"], "shape": p.get("shape")} if "start" in p else {}),
                 "answered": _pick_answered(p, done)}
                for p in service.scene_picks(scene_id)]

    def _pick_answered(p: dict, done: list[float]) -> bool:
        """Answered if your earlier 👍/👎 falls inside this pick's span — or within
        6 s of it — so a retrain or a zoom that nudges the pick doesn't ask again."""
        a, b = (p.get("start"), p.get("end")) if p.get("start") is not None else (None, None)
        return any((a is not None and a - 1.0 <= t <= b + 1.0) or abs(p["t"] - t) <= 6.0 for t in done)

    @app.get("/api/moments/zoom")
    def moments_zoom():
        st = service.zoom_status()
        j = jobs.running("zoom")
        st["running"] = j.as_dict() if j is not None else None
        return st

    @app.post("/api/moments/zoom")
    def moments_zoom_run():
        return _bg_run("zoom", service.run_zoom)

    # --- discover: StashDB scenes you'd like but don't have -------------------------------

    @app.get("/api/discover")
    def discover_get():
        d = service.discover()
        j = jobs.running("discover")
        d["running"] = j.as_dict() if j is not None else None
        return d

    @app.post("/api/discover/refresh")
    def discover_refresh():
        try:
            return jobs.start("discover", service.run_discover, args=ASKED).as_dict()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    @app.post("/api/discover/settings")
    def discover_settings_save(body: dict = Body(...)):
        return service.save_discover_settings(body)

    @app.post("/api/discover/{box_id}/search")
    def discover_search(box_id: str):
        try:
            return service.discover_search(box_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except Exception as exc:  # noqa: BLE001 — Prowlarr unreachable etc.
            raise HTTPException(502, str(exc))

    @app.post("/api/discover/{box_id}/grab")
    def discover_grab(box_id: str, body: dict = Body(...)):
        try:
            return service.discover_grab(box_id, str(body.get("guid") or ""))
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, str(exc))

    @app.post("/api/discover/{box_id}/dismiss")
    def discover_dismiss(box_id: str, undo: bool = False):
        return service.discover_dismiss(box_id, undo=undo)

    # --- her missing scenes in 4K (performer page): find, then grab on a confirmed click ---------

    @app.get("/api/performer/{pid}/grab")
    def perf_grab_get(pid: str):
        d = service.perf_grab(pid)
        j = jobs.running("perf-grab")
        d["running"] = j.as_dict() if j is not None else None
        q = service.perf_grab_queue()
        d["queue"] = [x["pid"] for x in q]
        return d

    @app.post("/api/performer/{pid}/grab/find")
    def perf_grab_find(pid: str):
        """Search for her — now, or after the searches already in line (each one
        leaves a note in Activity when it finishes)."""
        j = jobs.running("perf-grab")
        r = service.perf_grab_enqueue(pid, running_pid=(j.args.get("pid") if j is not None else None))
        if r["start"]:
            _kick_perf_grab(service, jobs)
        return {"position": r["position"], "queued": r["queued"]}

    @app.delete("/api/performer/{pid}/grab/find")
    def perf_grab_unqueue(pid: str):
        return service.perf_grab_unqueue(pid)

    # --- Highlights: your top-graded flat scenes, big, with pivots (read-only) -------------------

    @app.get("/api/highlights")
    def highlights(tiers: str | None = None, shuffle: bool = False, seed: int | None = None,
                   order: str = Query("mixed", pattern="^(mixed|best|random)$")):
        try:
            return service.highlights(tiers=tiers, shuffle=shuffle, seed=seed, order=order)
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, f"Couldn't read your library: {exc}")

    @app.get("/api/highlights/radio")
    async def highlights_radio(exclude: str = "", count: int = 30, profile: str | None = None):
        """Highlights' Radio source: the next batch of your taste across the library,
        minus the scenes already played (comma-separated `exclude`)."""
        seen = [x for x in exclude.split(",") if x][:5000]
        return await _side("hl", 4, service.highlights_radio, seen, count=count, profile=profile)

    # Recipes: a mix of concepts, played as a Highlights source (peaks.web.recipes)
    @app.get("/api/recipes")
    def recipes():
        return service.recipes()

    def _rcp(fn, *args, **kw):
        try:
            return fn(*args, **kw)
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/recipes/preview")
    async def recipe_preview(request: Request):
        q = request.query_params
        w, n = ([x for x in (q.get(k) or "").split(",") if x] for k in ("with", "without"))
        return await _side("hl", 4, _rcp, service.recipe_preview, w, n)

    @app.get("/api/recipes/{rid}/play")
    async def recipe_play(rid: str, seed: int | None = None):
        return await _side("hl", 4, _rcp, service.recipe_play, rid, seed=seed)

    @app.post("/api/recipes")
    def recipe_save(body: dict = Body(...)):
        """{name, with: [concept ids], without: […], id?}: a new recipe, or the one with that id."""
        lists = [body.get(k) or [] for k in ("with", "without")]
        if not all(isinstance(x, list) for x in lists):
            raise HTTPException(400, "with and without are lists of concepts")
        return _rcp(service.recipe_save, str(body.get("name") or ""), *lists, rid=body.get("id") or None)

    @app.delete("/api/recipes/{rid}")
    def recipe_delete(rid: str):
        return _rcp(service.recipe_delete, rid)

    @app.get("/api/highlights/items")
    async def highlights_items(ids: str):
        """The next batch of a Highlights list's scenes, with their details."""
        return await _side("hl", 4, service.highlights_details, [i for i in ids.split(",") if i][:200])

    @app.get("/api/highlights/facets")
    async def highlights_facets(scene_id: str, t: float | None = None, tiers: str | None = None,
                                part: str = Query("all", pattern="^(all|quick|slow)$")):
        def run():
            try:
                return service.highlights_facets(scene_id, t=t, tiers=tiers, part=part)
            except LookupError as exc:
                raise HTTPException(404, str(exc))
        return await _side("hl", 4, run)

    @app.post("/api/highlights/warm")
    def highlights_warm():
        """Opening Highlights: work out the slow pivots behind the scenes (kept on disk)."""
        return service.highlights_warm()

    @app.get("/api/highlights/pivot")
    async def highlights_pivot(kind: str, value: str | None = None, scene_id: str | None = None,
                               t: float | None = None, tiers: str | None = None):
        def run():
            try:
                return service.highlights_pivot(kind, value=value, scene_id=scene_id, t=t, tiers=tiers)
            except LookupError as exc:
                raise HTTPException(409, str(exc))
            except ValueError as exc:
                raise HTTPException(400, str(exc))
        return await _side("hl-pivot", 4, run)

    @app.get("/api/notes")
    def notes_list():
        return service.notes()

    @app.post("/api/notes/{note_id}/seen")
    def notes_seen(note_id: str):
        return service.note_seen(note_id)

    @app.delete("/api/notes/{note_id}")
    def notes_dismiss(note_id: str):
        return service.note_dismiss(note_id)

    @app.delete("/api/notes")
    def notes_dismiss_all():
        return service.note_dismiss(None)

    @app.post("/api/performer/{pid}/grab")
    def perf_grab_go(pid: str, body: dict = Body(...)):
        ids = body.get("ids")
        if not isinstance(ids, list) or not ids or body.get("confirm") is not True:
            raise HTTPException(400, "pick the scenes to grab and confirm")
        try:
            return service.perf_grab_go(pid, [str(i) for i in ids])
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:  # noqa: BLE001 — Prowlarr / qBittorrent unreachable
            raise HTTPException(502, str(exc))

    # --- faces: who is in a scene ------------------------------------------------------

    @app.get("/api/faces")
    def faces_get():
        d = service.faces_status()
        j = jobs.running("faces")
        d["running"] = j.as_dict() if j is not None else None
        return d

    @app.post("/api/faces")
    def faces_run(all: bool = False):
        if all:                                      # every scene not looked at yet, in one run
            return _bg_run("faces", lambda job: service.run_faces(job, limit=ALL_SCENES), args={"limit": ALL_SCENES})
        return _bg_run("faces", service.run_faces)

    @app.post("/api/faces/settings")
    def faces_settings_save(body: dict = Body(...)):
        out = service.save_faces_settings(on=body.get("on"), per_run=body.get("per_run"))
        if out["on"] is False:
            j = jobs.running("faces")
            if j is not None:
                j.paused_for = None
                j.request_cancel()
            jobs.pause_pop("faces")
        return out

    @app.post("/api/faces/clear-error")
    def faces_clear():
        service.sense_clear("faces")
        _faces_next["at"] = 0.0
        return {"ok": True}

    @app.get("/api/scene/{scene_id}/faces")
    def scene_faces(scene_id: str):
        return service.face_matches(scene_id)

    @app.get("/api/performer/{pid}/uncredited")
    def performer_uncredited(pid: str):
        return service.face_uncredited(pid)

    @app.get("/api/headset")
    def headset_get():
        return service.headset_settings()

    @app.post("/api/headset")
    def headset_set(body: dict = Body(...)):
        import threading

        out = service.save_headset(on=body.get("on"), verdicts=body.get("verdicts"))

        def _sync():
            try:
                service.sync_headset(force=True)
            except Exception:  # noqa: BLE001 — the next check tries again
                pass
        threading.Thread(target=_sync, daemon=True, name="peaks-headset").start()   # now, not at the next check
        return out

    @app.get("/api/teach-tag")
    def teach_tag_get():
        return service.teach_tag_settings()

    @app.post("/api/teach-tag")
    def teach_tag_set(body: dict = Body(...)):
        import threading

        out = service.save_teach_tag(body.get("on"))

        def _sync():
            try:
                service.sync_teach_tag()
            except Exception:  # noqa: BLE001 — the next check tries again
                pass
        threading.Thread(target=_sync, daemon=True, name="peaks-teach-tag").start()   # now, not at the next check
        return out

    @app.get("/api/pick-markers")
    def pick_markers_get():
        return service.pick_markers_settings()

    @app.post("/api/pick-markers")
    def pick_markers_set(body: dict = Body(...)):
        out = service.save_pick_markers(body.get("on"))
        sched = getattr(app.state, "scheduler", None)
        if sched is not None:
            sched.wake("pick markers")                 # write (or remove) them now, not at the next event
        return out

    @app.post("/api/pick-markers/remove")
    def pick_markers_remove():
        service.save_pick_markers(False)
        try:
            return jobs.start("pickmarkers", service.remove_pick_markers).as_dict(log_tail=1)
        except RuntimeError:
            raise HTTPException(409, "the pick markers job is running — try again when it's done")

    @app.post("/api/zoom/settings")
    def zoom_settings_save(body: dict = Body(...)):
        out = service.save_zoom_settings(on=body.get("on"), per_run=body.get("per_run"))
        if out["on"] is False:                       # switched off: the run in progress stops too
            j = jobs.running("zoom")
            if j is not None:
                j.paused_for = None
                j.request_cancel()
            jobs.pause_pop("zoom")
        return out

    @app.post("/api/moments/train")
    def moments_train():
        try:
            return service.train_moment_model()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, str(exc))

    # --- the Lab: a new model has to win on your library first ---------------------

    def _lab_busy():
        j = jobs.running("lab")
        running = (getattr(j, "args", None) or {}).get("cand") if j is not None else None
        queued = ((jobs.paused_snapshot().get("lab") or {}).get("args") or {}).get("cand")
        return running, queued

    @app.get("/api/lab/data")
    def lab_data():
        """Trial embeddings on disk, per candidate model."""
        running, queued = _lab_busy()
        return service.lab_trial_data(running=running, queued=queued)

    @app.delete("/api/lab/{cand}/data")
    def lab_delete_data(cand: str):
        running, queued = _lab_busy()
        try:
            return service.lab_delete_data(cand, running=running, queued=queued)
        except KeyError:
            raise HTTPException(404, f"unknown candidate: {cand}")
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.get("/api/lab")
    def lab_get():
        d = dict(_snap("lab", service.lab, stale_for=1800))
        j = jobs.running("lab")
        d["running"] = j.as_dict() if j is not None else None
        return d

    @app.post("/api/lab/{cand}/run")
    def lab_run(cand: str):
        from .lab import CANDIDATES

        if cand not in CANDIDATES:
            raise HTTPException(404, f"unknown candidate: {cand}")
        queued = ((jobs.paused_snapshot().get("lab") or {}).get("args") or {}).get("cand")
        if queued and queued != cand:
            raise HTTPException(409, "another trial is already waiting its turn — cancel it first")
        return _bg_run("lab", lambda job: service.run_lab(cand, job=job), args={"cand": cand})

    # --- the pose test: one run, one answer (peaks.web.posetrial) ----------------------

    @app.get("/api/pose-test")
    def pose_test():
        j, waits = jobs.running("posetest"), jobs.paused_snapshot().get("posetest")
        return {**service.pose_trial(), "running": j.as_dict() if j is not None else None,
                "waiting": {"after": waits.get("for")} if waits and j is None else None}

    @app.post("/api/pose-test/run")
    def pose_test_run():
        if service.pose_trial()["batches"] is not None:
            raise HTTPException(409, "the pose test is done — delete its data to run it again")
        return _bg_run("posetest", service.run_pose_trial)

    @app.post("/api/pose-test/mark")
    def pose_test_mark(body: dict = Body(...)):
        try:
            return service.pose_trial_mark(str(body.get("id")), body.get("ok"))
        except KeyError:
            raise HTTPException(404, "that batch is gone — reload the page")
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/pose-test/show")
    def pose_test_show():
        try:
            return service.pose_trial_show()
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.delete("/api/pose-test")
    def pose_test_delete():
        if jobs.running("posetest"):
            raise HTTPException(409, "the pose test is running — stop it first")
        jobs.pause_pop("posetest")
        return service.pose_trial_delete()

    # --- the eye test: which picture model learns your concepts best (peaks.web.eyetest) ----

    @app.get("/api/eye-test")
    def eye_test():
        j, waits = jobs.running("eyetest"), jobs.paused_snapshot().get("eyetest")
        return {**service.eye_test(), "running": j.as_dict() if j is not None else None,
                "waiting": {"after": waits.get("for")} if waits and j is None else None}

    @app.post("/api/eye-test/run")
    def eye_test_run():
        if service.eye_test()["result"] is not None:
            raise HTTPException(409, "the eye test is done — delete its data to run it again")
        return _bg_run("eyetest", service.run_eye_test)

    @app.delete("/api/eye-test")
    def eye_test_delete():
        if jobs.running("eyetest"):
            raise HTTPException(409, "the eye test is running — stop it first")
        jobs.pause_pop("eyetest")
        return service.eye_test_delete()

    # --- the second look: does a closer look at a find sort the wrong ones out? (peaks.web.secondlook) ----

    @app.get("/api/second-look")
    def second_look():
        j, waits = jobs.running("secondlook"), jobs.paused_snapshot().get("secondlook")
        return {**service.second_look(), "running": j.as_dict() if j is not None else None,
                "waiting": {"after": waits.get("for")} if waits and j is None else None}

    @app.post("/api/second-look/run")
    def second_look_run():
        if service.second_look()["result"] is not None:
            raise HTTPException(409, "the second look test is done — delete its data to run it again")
        return _bg_run("secondlook", service.run_second_look)

    @app.delete("/api/second-look")
    def second_look_delete():
        if jobs.running("secondlook"):
            raise HTTPException(409, "the second look test is running — stop it first")
        jobs.pause_pop("secondlook")
        return service.second_look_delete()

    @app.post("/api/lab/{cand}/switch")
    def lab_switch(cand: str):
        _no_switch_while_running()
        try:
            out = service.lab_switch(cand)
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        try:                                        # fill the new model's cache now (the sample is already in)
            out["embed"] = jobs.start("embed", _way_then(jobs, "Embedding", lambda job: service.run_embed(job)), args=ASKED,
                                      blockers=("ingest", "fix", "restore", "warmup")).as_dict()
        except RuntimeError:
            out["embed"] = None                     # one's running — the next pass picks it up
        return out

    # --- concepts: Peaks learns your words ------------------------------------------

    @app.get("/api/concepts")
    def concepts_list():
        return service.concepts()

    @app.post("/api/concepts")
    def concepts_create(body: dict = Body(...)):
        try:
            return service.concept_create(str(body.get("name") or ""), vr=bool(body.get("vr")))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/concepts-copy")
    def concepts_copy(body: dict = Body(...)):
        """Flat concepts to VR, or VR ones to flat: `slugs`, and `vr`: which side they go to."""
        slugs = body.get("slugs")
        if not isinstance(slugs, list) or not slugs:
            raise HTTPException(400, "which concepts?")
        try:
            return service.concepts_copy([str(s) for s in slugs], bool(body.get("vr")))
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.delete("/api/concepts/{name}")
    def concepts_delete(name: str):
        try:
            return service.concept_delete(name)
        except LookupError as exc:
            raise HTTPException(404, str(exc))

    @app.get("/api/concepts/{name}/yes")
    def concepts_yes(name: str, odd: bool = False):
        """`odd`: the ones least like the others first."""
        try:
            return service.concept_yes_frames(name, odd)
        except LookupError as exc:
            raise HTTPException(404, str(exc))

    @app.post("/api/concepts/{name}/unmark")
    def concepts_unmark(name: str, body: dict = Body(...)):
        """{frames: [[key, t], …]}: forget these yes marks. {undo}: put them back."""
        try:
            return service.concept_unmark(name, body.get("frames") or [], undo=body.get("undo"))
        except LookupError as exc:
            raise HTTPException(404 if not isinstance(exc, KeyError) else 400, str(exc))
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/concepts/{name}/rename")
    def concepts_rename(name: str, body: dict = Body(...)):
        """{name, no: [[key, t], …], yes: […]}: another name, and marks to switch with it."""
        try:
            return service.concept_rename(name, str(body.get("name") or ""), no=body.get("no") or [], yes=body.get("yes") or [])
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/concepts/{name}/strict")
    async def concepts_strict_look(name: str):
        """What each notch of its strictness would show."""
        return await _side("hl-pivot", 4, _rcp, service.concept_strict_look, name)

    @app.post("/api/concepts/{name}/strict")
    def concepts_strict(name: str, body: dict = Body(...)):
        return _rcp(service.concept_strict, name, body.get("value") or 0)

    @app.post("/api/concepts/{name}/secs")
    def concepts_secs(name: str, body: dict = Body(...)):
        """{value: 0 | 5 | 10 | 30 | 60}: how long an action has to be on screen."""
        try:
            value = int(body.get("value"))
        except (TypeError, ValueError):
            raise HTTPException(400, "pick one of the times")
        return _rcp(service.concept_secs, name, value)

    @app.get("/api/concepts-times")
    def concepts_times():
        """What to set each action's slider to, now that it has to last a while: as the background worked it out."""
        return service.concept_times()

    @app.post("/api/concepts-times")
    def concepts_times_answer(body: dict = Body(...)):
        """{slug, use, to}: go by what was suggested, or keep yours. {slug, undo: true}: as it was."""
        slug = str(body.get("slug") or "")
        if body.get("undo"):
            return _rcp(service.concept_time_undo, slug)
        return _rcp(service.concept_time_answer, slug, bool(body.get("use")), body.get("to"))

    @app.post("/api/concepts/{name}/bucket")
    def concepts_bucket(name: str, body: dict = Body(...)):
        """{bucket: looks | outfit | action | null}: what kind of thing it is."""
        return _rcp(service.concept_bucket, name, body.get("bucket"))

    @app.post("/api/concepts/{name}/done")
    def concepts_done(name: str, body: dict = Body(...)):
        """{done: true | false}: you're happy with it as it is."""
        return _rcp(service.concept_done, name, bool(body.get("done")))

    @app.post("/api/concepts/{name}/on")
    def concepts_on(name: str, body: dict = Body(...)):
        """{on: true | false}: whether Peaks goes by it. Off, it can still be taught."""
        if not isinstance(body.get("on"), bool):
            raise HTTPException(400, "on is true or false")
        return _rcp(service.concept_on, name, body["on"])

    @app.get("/api/concepts-checkup")
    async def concepts_checkup(vr: bool = False):
        """Marks to look over and concepts that show the same thing, as the background found them."""
        return await _side("hl", 4, service.concepts_checkup, vr)

    @app.post("/api/concepts-checkup")
    def concepts_checkup_answer(body: dict = Body(...)):
        """{slug, no, yes, fine, drift_ok}: your answers. {a, b, same}: both are wanted."""
        if body.get("a"):
            return _rcp(service.concepts_apart, str(body["a"]), str(body.get("b") or ""), bool(body.get("same")))
        return _rcp(service.concept_checkup_answer, str(body.get("slug") or ""), body.get("no") or [], body.get("yes") or [],
                    body.get("fine") or [], body.get("drift_ok"), body.get("unfine") or [])

    @app.post("/api/concepts-merge")
    def concepts_merge(body: dict = Body(...)):
        """{keep, gone}: two concepts into one. {undo}: apart again."""
        if body.get("undo"):
            return _rcp(service.concept_unmerge, str(body["undo"]))
        return _rcp(service.concept_merge, str(body.get("keep") or ""), str(body.get("gone") or ""))

    @app.get("/api/concepts-try")
    async def concepts_try(q: str, n: int = 48, vr: bool = False, skip: int = Query(0, ge=0, le=2000)):
        """Frames for words you type, just to look at. Saves nothing."""
        return await _side("hl", 4, _rcp, service.concept_try, q, max(1, min(n, 96)), vr, skip)

    @app.get("/api/concepts-random")
    def concepts_random(n: int = 24, vr: bool = False):
        return service.concept_random_frames(max(1, min(n, 96)), vr=vr)

    @app.get("/api/concepts-wall")
    def concepts_wall(n: int = Query(48, ge=6, le=96), vr: bool = False):
        """Very different frames, one a scene; a third of them like no batch."""
        return service.concept_wall(n, vr=vr)

    @app.post("/api/concepts-mark")
    def concepts_mark(body: dict = Body(...)):
        """{name or slug, items: [{key, t, scene_id, label}]}: name some frames — a new
        concept or one you have — in one go. label: 1, 0, or null to take it back."""
        items = body.get("items") or []
        if not isinstance(items, list) or not items:
            raise HTTPException(400, "pick at least one frame")
        try:
            return service.concept_label_many(str(body.get("name") or ""), items, vr=bool(body.get("vr")), slug=str(body.get("slug") or ""))
        except (ValueError, LookupError) as exc:
            raise HTTPException(400, str(exc))

    # Discover: groups of look-alike frames to name (peaks.web.cxgroups). `bank`: "" flat scenes, "vr" VR, "love" / "lovevr" from your Légendaires, "moments" / "momentsvr" from your moments
    def _bank(v) -> str:
        try:
            return service._cg_bank(v)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/concept-groups")
    def concept_groups(n: int = Query(24, ge=6, le=96), bank: str = ""):
        out = service.concept_groups(n, bank=_bank(bank))
        job = next((j for j in jobs.list() if j.kind == "cxgroups"), None)
        out["job"] = None if job is None else {"status": job.status, "stage": (job.progress or {}).get("stage"),
                                               "error": job.error, "started": job.started,
                                               "bank": (job.args or {}).get("bank", "")}
        j = jobs.running("posecheck")
        out["sorting"] = {k: (j.progress or {}).get(k) for k in ("stage", "bank", "done", "total", "eta_s")} if j is not None and bank in (((j.progress or {}).get("bank") or bank), "all") and not bank.endswith("vr") else None
        return out

    def check_bodies(j, first):
        """New batches: copies and empty pictures out of the way, and Positions sorted by how the people are placed, on its own time."""
        import time as _t

        old = jobs.running("posecheck")                # still on the batches that were there before
        if old is not None:
            old.request_cancel()
            t0 = _t.time()
            while old.status == "running" and _t.time() - t0 < 60:
                _t.sleep(0.1)
        try:
            _bg_run("posecheck", lambda job: service.run_body_check(job, first=first))
        except HTTPException as exc:                   # the batches are there either way
            j.log(f"the batches aren't sorted: {exc.detail}")

    @app.post("/api/concept-groups/find")
    def concept_groups_find(body: dict = Body(default={})):
        bank = _bank(body.get("bank"))

        def busy():
            k = next((k for k in LIBRARY_WORK if jobs.running(k)), None)
            return JOB_LABELS.get(k, k) if k else None

        def find(j):
            out = service.run_concept_groups(j, wait_on=busy, bank=bank)
            if bank in ("acts", "wear", "body", "all") and not j.cancelled:
                check_bodies(j, "acts" if bank == "all" else bank)
            return out

        try:
            return jobs.start("cxgroups", find, args={"bank": bank}).as_dict(log_tail=1)
        except RuntimeError as exc:
            raise HTTPException(409, "Discover is still searching. Try again when it's done" if jobs.running("cxgroups") else str(exc))

    @app.post("/api/concept-groups/like")
    def concept_groups_like(body: dict = Body(...)):
        """{scene_id, t, bank, slug?}: a batch of what's like that frame, first in Positions, Outfits
        or Bodies; without the scenes already marked for the concept `slug`."""
        bank = _bank(body.get("bank"))
        try:
            like = (str(body["scene_id"]), float(body["t"]))
            return jobs.start("cxgroups", lambda j: service.run_concept_groups(j, bank=bank, like=like, skip=str(body.get("slug") or "")), args={"bank": bank}).as_dict(log_tail=1)
        except RuntimeError as exc:
            raise HTTPException(409, "Discover is still searching. Try again when it's done" if jobs.running("cxgroups") else str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(400, f"which frame? ({exc})")

    @app.post("/api/concept-groups/{act}")
    def concept_groups_act(act: str, body: dict = Body(default={})):
        """name {id, name, no: [[key, t]], n, shown: [[key, t]]} · round {slug, items} · later {id} · more {id, n} · blacklist {id} · unskip · undo, all with `bank`"""
        bank = _bank(body.get("bank"))
        try:
            if act == "name":
                return service.concept_group_name(str(body.get("id")), str(body.get("name") or ""),
                                                  no=body.get("no") or [], n=max(6, min(int(body.get("n") or 24), 96)), bank=bank,
                                                  shown=body.get("shown") or None)
            if act == "round":
                items = body.get("items")
                if not isinstance(items, list) or not items:
                    raise ValueError("no frames to mark")
                return service.concept_group_round(str(body.get("slug")), items, bank=bank)
            if act == "later":
                return service.concept_group_later(str(body.get("id")), bank=bank)
            if act == "more":
                return service.concept_group_more(str(body.get("id")), n=max(1, min(int(body.get("n") or 24), 96)), bank=bank)
            if act == "blacklist":
                return service.concept_group_blacklist(str(body.get("id")), bank=bank)
            if act == "unskip":
                return service.concept_group_unskip(bank=bank)
            if act == "undo":
                return service.concept_group_undo(bank=bank)
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, str(exc))
        raise HTTPException(404, "no such step")

    @app.get("/api/concepts/{name}/teach")
    def concepts_teach(name: str, n: int = Query(12, ge=1, le=48), skip: str = "", draw: int | None = Query(None, ge=0), ahead: bool = False,
                       cards: bool = False):
        """`cards`: with what a card in Find shows (title, performers, grade, …)."""
        try:
            got = service.concept_candidates(name, n=n, skip=[s for s in skip.split(",") if s][:600], draw=draw, ahead=ahead)
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        if not cards or not got:
            return got
        from ..search import Hit

        hits = [Hit(scene_id=x["scene_id"], key=x["key"], time=x["t"], score=x["guess"] or 0.0) for x in got]
        full = {(h["key"], h["time"]): h for h in _hit_payload(service, hits)}
        slug = service._cx_slug_of(name)
        side = "vr" if service._cx_is_vr(slug) else "flat"
        return [{**x, **(full.get((x["key"], x["t"])) or _hit_light(service, h)), "cx": slug, "said": None, "side": side} for x, h in zip(got, hits)]

    @app.post("/api/concepts/{name}/unclear")
    def concepts_unclear(name: str, body: dict = Body(...)):
        """You can't tell whether a frame shows it: no mark, and it isn't asked again."""
        try:
            return service.concept_unclear(name, str(body["key"]), float(body["t"]), bool(body.get("on", True)),
                                           rank=None if body.get("rank") is None else max(0, int(body["rank"])))
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(400, f"bad request: {exc}")

    @app.post("/api/concepts/{name}/label")
    def concepts_label(name: str, body: dict = Body(...)):
        try:
            return service.concept_label(name, str(body["key"]), float(body["t"]),
                                         None if body["label"] is None else int(body["label"]), scene_id=body.get("scene_id"), rank=None if body.get("rank") is None else max(0, int(body["rank"])))
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(400, f"bad mark: {exc}")

    @app.get("/api/concepts/{name}/closer")
    def concepts_closer(name: str):
        """What the second look does for this concept (peaks.web.closer). Reads what was decided, no more."""
        try:
            out = service.concept_closer(name)
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        j = jobs.running("closer")
        return {**out, "running": (j.progress or {}).get("stage") if j is not None else None}

    @app.post("/api/concepts/{name}/closer")
    def concepts_closer_set(name: str, body: dict = Body(...)):
        try:
            return service.concept_closer_set(name, bool(body.get("on")))
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/concepts/{name}/search")
    def concepts_search(name: str, top_k: int = Query(60, ge=1, le=5000), per_scene: int = 3, enrich: int = Query(300, ge=0, le=5000)):
        try:
            hits = service.concept_search(name, top_k=top_k, per_scene=per_scene if per_scene > 0 else None)
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        return _search_payload(service, hits, enrich=enrich)

    @app.get("/api/prefs/pick-prompts")
    def get_pick_prompts():
        return {"on": service.pick_prompts_on()}

    @app.post("/api/prefs/pick-prompts")
    def set_pick_prompts(body: dict):
        from .inputs import as_bool

        return {"on": service.set_pick_prompts(as_bool(body.get("on", True), "on"))}

    # --- settling the library: the questions left -----------------------------------

    @app.get("/api/settle")
    def settle_get():
        return service.settle_state()

    @app.post("/api/settle/rule/{scene_id}")
    def settle_rule(scene_id: str):
        try:
            return service.settle_rule(scene_id)
        except KeyError:
            raise HTTPException(404, "no such scene")

    @app.delete("/api/settle/rule/{scene_id}")
    def settle_unrule(scene_id: str, body: dict | None = Body(None)):
        restore = (body or {}).get("restore")
        return service.settle_unrule(scene_id, restore=restore if isinstance(restore, dict) else None)

    @app.get("/api/insights/arbiter")
    def insights_arbiter():
        try:
            return _snap("arbiter", service.arbiter_summary, stale_for=1800)
        except Exception as exc:  # noqa: BLE001 — Stash unreachable etc.
            raise HTTPException(503, str(exc))

    @app.get("/api/tiers/state")
    def tiers_state():
        return service.tier_state()

    @app.post("/api/tiers/state")
    def tiers_set_state(body: dict):
        return service.set_tier_state(retired=body.get("retired"), draining=body.get("draining"))

    # --- library safety net: capabilities, action log, grade backups --------

    @app.get("/api/stash/capabilities")
    def stash_capabilities(refresh: bool = False):
        return service.capabilities(refresh=refresh)

    # --- your criteria: why a grade is what it is --------------------------------------

    @app.get("/api/criteria")
    def criteria_summary():
        return service.criteria_summary()

    @app.get("/api/scene/{scene_id}/criteria")
    async def scene_criteria(scene_id: str):
        return await _side("scene-quick", 4, service.criteria_for_scene, scene_id)

    @app.post("/api/scene/{scene_id}/criteria")
    def scene_criteria_set(scene_id: str, body: dict = Body(...)):
        from .inputs import as_int

        out = service.set_scene_criterion(scene_id, str(body.get("aspect") or ""), as_int(body.get("value", 0), "value", -1, 1))
        service.note_reason()                      # counts toward the next retrain, like a grade
        return {**out, **{k: v for k, v in service.criteria_for_scene(scene_id).items() if k == "read"}}

    @app.get("/api/performers/criteria")
    def performers_criteria_all():
        """Every performer's face / body rating (for the Rate performers grid)."""
        return {pid: {k: e[k] for k in ("face", "body", "action") if k in e} for pid, e in service.performer_criteria().items()}

    @app.get("/api/performer/{pid}/criteria")
    def performer_criteria_get(pid: str):
        e = service.performer_criteria().get(str(pid)) or {}
        return {"id": str(pid), "ratings": {k: e[k] for k in ("face", "body", "action") if k in e}}

    @app.post("/api/performer/{pid}/criteria")
    def performer_criteria_set(pid: str, body: dict = Body(...)):
        v = body.get("value")
        from .inputs import as_int

        return service.set_performer_criterion(pid, str(body.get("aspect") or ""),
                                               None if v is None else as_int(v, "value", -1, 2))

    @app.get("/api/scene/{scene_id}/story")
    def scene_story(scene_id: str):
        try:
            return service.scene_story(scene_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc))

    @app.get("/api/history")
    def history(limit: int = Query(200, ge=1, le=5000)):
        return {"items": service.history(limit)}

    @app.get("/api/history/download")
    def history_download():
        from starlette.responses import StreamingResponse

        log = service.action_log()
        if not log.tail(1):
            raise HTTPException(404, "nothing logged yet")
        return StreamingResponse(log.lines(), media_type="application/x-ndjson",
                                 headers={"Content-Disposition": 'attachment; filename="peaks-actions.jsonl"'})

    @app.get("/api/backups")
    def backups():
        return {"items": service.list_grade_backups()}

    @app.post("/api/backups")
    def backup_now():
        try:
            return service.backup_grades()
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, str(exc))

    @app.get("/api/backups/{name}/preview")
    def backup_preview(name: str):
        try:
            return service.backup_restore_preview(name)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, str(exc))

    @app.post("/api/backups/{name}/restore")
    def backup_restore(name: str, body: ConfirmIn):
        if not body.confirm:
            raise HTTPException(409, "restoring changes grades in Stash — preview, then confirm")
        try:
            service.backup_restore_preview(name)          # validates the name up front
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except LookupError as exc:
            raise HTTPException(404, str(exc))
        return _library_job(lambda j: service.backup_restore_apply(j, name, confirm=True))

    _pic_lanes: dict = {}

    def _lane(name: str, n: int):
        """Pictures get their own few workers, so a burst of them (a page of tiles, a
        slow Stash) can never take the ones every other page needs."""
        import anyio

        lim = _pic_lanes.get(name)
        if lim is None:
            lim = _pic_lanes[name] = anyio.CapacityLimiter(n)
        return lim

    SIDE_WAIT = 2.0

    async def _side(lane: str, n: int, fn, *args, **kw):
        """Run a player side-request (picks, criteria, facets, pivots…) in its own lane of
        `n` workers. They're asked for again and again as you move between scenes; on a busy
        machine (an Embed running) they once took every worker, and every page hung. When
        the lane stays full for SIDE_WAIT seconds this answers 503 "busy" — the page tries
        again later — instead of holding a browser connection."""
        import functools

        import anyio

        lim = _lane(lane, n)
        got = False
        with anyio.move_on_after(SIDE_WAIT):
            await lim.acquire()
            got = True
        if not got:
            raise HTTPException(503, "busy — try again shortly", headers={"Retry-After": "3"})
        try:
            return await anyio.to_thread.run_sync(functools.partial(fn, *args, **kw),
                                                  limiter=_lane("side-threads", 24))
        finally:
            lim.release()

    _cover_pool: dict = {}
    COVER_WAIT = 2.0

    @app.get("/api/scene/{scene_id}/cover")
    async def scene_cover(scene_id: str, size: int = Query(480, ge=0, le=1920)):
        """The scene's cover, small (kept on the SSD after the first ask); size=0: as Stash
        has it. A cover Stash is slow to give answers "not yet" after COVER_WAIT seconds and
        keeps coming in behind (the page asks again shortly): a browser has only a few
        connections to Peaks, and a held one makes every other page wait behind it."""
        import asyncio
        from concurrent.futures import ThreadPoolExecutor

        pool = _cover_pool.get("pool")
        if pool is None:
            pool = _cover_pool["pool"] = ThreadPoolExecutor(6, thread_name_prefix="peaks-cover")
        inflight = _cover_pool.setdefault("inflight", {})
        key = (str(scene_id), int(size))
        fut = inflight.get(key)
        if fut is None:
            fut = inflight[key] = pool.submit(service.scene_cover_small, scene_id, size)
            fut.add_done_callback(lambda _f, k=key: inflight.pop(k, None))
        try:
            got = await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(fut)), COVER_WAIT)
        except asyncio.TimeoutError:
            raise HTTPException(503, "cover on its way", headers={"Retry-After": "3"})
        except Exception:  # noqa: BLE001
            got = None
        if not got:
            raise HTTPException(404, "no cover")
        data, ctype = got
        return Response(content=data, media_type=ctype,
                        headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/clip-settings")
    def get_clip_settings():
        return service.get_clip_settings()

    @app.post("/api/clip-settings")
    def save_clip_settings(body: ClipSettingsIn):
        try:
            return service.save_clip_settings(similarity=body.similarity)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/board/tiers")
    def board_tiers(ids: str = ""):
        """{scene_id: tier} for the megaboard's tile badges (from the cached catalogue)."""
        want = {i for i in ids.split(",") if i}
        try:
            rows = service._catalogue_all()
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, str(exc))
        return {"tiers": {r["scene_id"]: r["tier"] for r in rows if r["scene_id"] in want}}

    @app.post("/api/taste/scores")
    def taste_scores(body: TasteScoresIn):
        """Your taste score for each (scene_id, seconds) — the same scores For You
        ranks by, so the megaboard's taste floor means the same on every channel."""
        return service.taste_scores_for(body.items[:20000])

    @app.get("/api/board/tier")
    def board_tier(tiers: str, count: int = Query(3000, ge=1, le=10000),
                   per_scene: int = Query(4, ge=1, le=50)):
        """Megaboard source: the best moments of every scene in the chosen tiers
        (comma-separated keys, e.g. 'exceptionnelle,legendaire'), 'unreviewed'
        for the scenes you haven't graded yet, or 'unsaved' for the scenes with
        no saved moment yet."""
        try:
            r = service.tier_board(tiers, count=count, per_scene=per_scene)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, str(exc))
        return {"items": _hit_payload(service, r["hits"]), "scenes": r["scenes"], "label": r["label"]}

    @app.post("/api/catalogue/reel")
    def catalogue_reel(tiers: str, count: int = Query(300, ge=1, le=2000)):
        try:
            service.tier_label(tiers)            # validate before starting a job
            job = jobs.start("reel", lambda j: service.export_tiers(j, tiers=tiers, count=count))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return job.as_dict()

    @app.post("/api/performer/reel")
    def performer_reel(id: str | None = None, name: str | None = None, count: int = Query(300)):
        try:
            job = jobs.start(
                "reel",
                lambda j: service.export_performer(j, performer_id=id, name=name, count=count),
            )
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))
        return job.as_dict()

    @app.get("/api/timeline")
    def timeline(
        key: str,
        model: str | None = None,
        q: str | None = None,
        ref_key: str | None = None,
        ref_t: float | None = None,
    ):
        return service.scene_timeline(
            key, model=model, text=q, ref_key=ref_key, ref_t=ref_t
        )

    # --- scene metadata (two-way sync with Stash) ---------------------------

    @app.get("/api/scene/{scene_id}")
    def get_scene(scene_id: str):
        return service.scene_meta([scene_id]).get(scene_id, {})

    @app.patch("/api/scene/{scene_id}")
    def edit_scene(scene_id: str, body: SceneEdit):
        fields = body.model_dump(exclude_none=True)
        if not fields:
            raise HTTPException(400, "no fields to update")
        try:
            return service.update_scene(scene_id, **fields)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"Stash update failed: {exc}")

    @app.post("/api/scene/{scene_id}/apex")
    def save_apex(scene_id: str, t: float, end: float | None = None, tag: str | None = None):
        try:
            marker = service.create_apex(scene_id, t, end=end, tag=tag)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"Stash marker create failed: {exc}")
        previous = None
        try:   # saving a moment makes the scene Légendaire (setting; promotable tiers only)
            service._promote_prev = None
            promoted = service.promote_on_save(scene_id, tag=tag)
            if promoted and (service._promote_prev or (None,))[0] == str(scene_id):
                previous = service._promote_prev[1]
        except Exception:  # noqa: BLE001 — the save itself succeeded
            promoted = None
        return {"marker": marker, "promoted_from": promoted, "previous": previous}

    @app.get("/api/library/health")
    def library_health():
        try:
            return service.library_health()
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, str(exc))

    @app.get("/api/library/curation")
    def curation_settings():
        return service.curation_settings()

    @app.post("/api/library/curation")
    def save_curation_settings(auto_legendaire_on_save: bool | None = None, follow_renamer: bool | None = None,
                               today_goal: int | None = None):
        return service.save_curation_settings(auto_legendaire_on_save, follow_renamer, today_goal)

    @app.get("/api/today")
    def today(job: str | None = None, more: bool = False, n: int = Query(3, ge=1, le=10)):
        """For You: the next decisions (today's mixed set, or one job's stream),
        progress, the task board and this week's tally."""
        try:
            return service.curation_today(job=job, more=more, n=n)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, str(exc))

    @app.post("/api/today/done")
    def today_done(scene_id: str, undo: bool = False):
        return service.today_mark(scene_id, undo=undo)

    @app.post("/api/today/skip")
    def today_skip(scene_id: str):
        return service.today_mark(scene_id, skip=True)

    @app.get("/api/backup")
    def backup_status():
        return service.backup_status()

    @app.post("/api/backup")
    def backup_settings_or_run(run: bool = False, backup_on: bool | None = None, backup_day: int | None = None,
                               backup_hour: int | None = None, backup_minute: int | None = None,
                               backup_keep: int | None = None):
        """Save the schedule, or (run=true) take a snapshot now as a job."""
        if run:
            try:
                return jobs.start("backup", service.run_backup, blockers=("restore",)).as_dict()
            except RuntimeError as exc:
                raise HTTPException(409, str(exc))
        return service.save_backup_settings(backup_on=backup_on, backup_day=backup_day, backup_hour=backup_hour,
                                            backup_minute=backup_minute, backup_keep=backup_keep)

    @app.get("/api/backup/{name}/preview")
    def backup_snapshot_preview(name: str):
        try:
            return service.backup_restore_snapshot_preview(name)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(404, str(exc))

    @app.post("/api/backup/{name}/restore")
    def backup_snapshot_restore(name: str, confirm: bool = False, grades: bool = False):
        try:
            service.backup_restore_snapshot_preview(name)          # exists?
            return jobs.start("restore", _way_then(jobs, "Restore", lambda j: service.backup_restore(
                j, name, confirm=confirm, grades=grades)),
                alone_but=PAUSABLE).as_dict()
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(404, str(exc))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    @app.get("/api/backup/{name}/download")
    def backup_snapshot_download(name: str):
        from fastapi.responses import FileResponse

        try:
            path = service.export_small_backup(name)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(404, str(exc))
        return FileResponse(path, media_type="application/gzip", filename=path.name)

    @app.post("/api/backup/upload")
    def backup_upload(data: bytes = Body(..., media_type="application/gzip")):
        try:
            return service.import_small_backup(data)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    @app.post("/api/failures/reconcile")
    def failures_reconcile():
        """Drop failure-log entries that can't matter any more (deleted, replaced, gone…)."""
        return service.reconcile_failures()

    @app.get("/api/library/cleanup")
    def library_cleanup_status():
        return service.cleanup_status()

    @app.post("/api/library/cleanup")
    def library_cleanup(action: str = "preview"):
        """preview · approve (enable automatic cleanup on Sync, and run it now) ·
        run (delete now if approved, else preview) · on / off (the Sync step)."""
        if action == "approve":
            service.save_cleanup_settings(approved=True, on=True)
            service.cleanup_library_root(apply=True)
        elif action == "run":
            service.cleanup_library_root(apply=service.cleanup_settings()["approved"])
        elif action in ("on", "off"):
            service.save_cleanup_settings(on=action == "on")
        elif action == "preview":
            service.cleanup_library_root(apply=False)
        else:
            raise HTTPException(400, "unknown action")
        return service.cleanup_status()

    @app.get("/api/library/copies")
    def file_copies_status():
        return service.copies_status()

    @app.post("/api/library/copies")
    def file_copies(action: str = "preview"):
        """Same-file copies: preview · approve (and remove now, then on every
        Sync / Ingest) · run · on / off."""
        try:
            if action == "approve":
                service.save_copies_settings(approved=True, on=True)
                service.remove_file_copies(apply=True)
            elif action == "vault":                       # the ones it left alone, after you confirmed them by name
                service.remove_file_copies(apply=True, vault_ok=True)
            elif action == "run":
                service.remove_file_copies(apply=service.copies_settings()["approved"])
            elif action in ("on", "off"):
                service.save_copies_settings(on=action == "on")
            elif action == "preview":
                service.remove_file_copies(apply=False)
            else:
                raise HTTPException(400, "unknown action")
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 — Stash unreachable
            raise HTTPException(503, str(exc))
        return service.copies_status()

    @app.get("/api/library/moves")
    def renamer_moves():
        """Files your renamer moved after a tier change, followed automatically."""
        return service.renamer_follow_status()

    @app.get("/api/scene/{scene_id}/apex")
    def check_apex(scene_id: str, t: float, tag: str | None = None,
                   tol: float = Query(2.0, ge=0, le=180)):
        """Is there a saved moment within `tol` s of `t` (the board passes the
        clip's span)? Powers the board's Save/Unsave toggle."""
        m = service.find_apex(scene_id, t, tag=tag, tol=tol)
        return {"is_apex": bool(m), "marker_id": (m or {}).get("marker_id"),
                "seconds": (m or {}).get("seconds")}

    @app.delete("/api/scene/{scene_id}/apex")
    def remove_apex(scene_id: str, t: float, tag: str | None = None,
                    marker_id: str | None = None):
        """Delete the saved moment nearest `t` — or exactly `marker_id` (the one
        the Save/Unsave check found), when given."""
        try:
            return service.remove_apex(scene_id, t, tag=tag, marker_id=marker_id)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"Stash marker delete failed: {exc}")

    @app.post("/api/scene/{scene_id}/o")
    def add_o(scene_id: str):
        try:
            return {"o_counter": service.add_o(scene_id)}
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"Stash update failed: {exc}")

    @app.delete("/api/scene/{scene_id}/o")
    def remove_o(scene_id: str):
        try:
            return {"o_counter": service.remove_o(scene_id)}
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"Stash update failed: {exc}")

    # --- thumbnails ---------------------------------------------------------

    _FRAME_HEADERS = {"Cache-Control": "private, max-age=604800"}   # same key + time = same picture
    _frame_gate: dict = {}
    _frame_failed: set = set()                      # say why once per file, not on every request

    def _frame_decode(key: str, t: float, size: int) -> bytes:
        path = service.path_for_key(key)
        if not path or not Path(path).exists():
            still = service.concept_still(key, t)                    # a frame you marked, of a scene that's gone
            if still:
                return still
        if not path:
            raise HTTPException(404, "unknown scene key")
        if not Path(path).exists():          # renamed/moved (e.g. by the renamer after a grade)
            path = service.refresh_path(key) or path
        try:
            try:
                data = service.frame_quick(key, path, t, size) or service.frame_jpeg(path, t, size=size)
            except Exception as exc:  # noqa: BLE001
                if t < 1.0 or "no frame decoded" not in str(exc):
                    raise
                data = service.frame_jpeg(path, t - 1.0, size=size)   # past the last frame: a second earlier
        except Exception as exc:  # noqa: BLE001
            healed = service.refresh_path(key)   # moved between the check and the decode
            if not healed or healed == path:
                if key not in _frame_failed:
                    _frame_failed.add(key)
                    _log.warning("thumbnail failed for %s @ %ss: %s", path, t, exc)
                raise HTTPException(500, f"could not decode frame: {exc}")
            try:
                data = service.frame_jpeg(healed, t, size=size)
            except Exception as exc2:  # noqa: BLE001
                raise HTTPException(500, f"could not decode frame: {exc2}")
        service.frame_store(key, t, size, data)
        return data

    async def frame(request: Request, key: str, t: float, size: int = 320):
        """A thumbnail: from the disk cache, else decoded — at most a few at once,
        in their own lane, so a page of thumbnails (or several, after quick
        clicks around the Catalogue) can't hold up the requests behind it."""
        import anyio

        size = max(32, min(int(size), 1920))
        hit = await anyio.to_thread.run_sync(service.frame_cached, key, t, size)
        if hit:
            return Response(content=hit, media_type="image/jpeg", headers=_FRAME_HEADERS)
        gate = _frame_gate.get("lim")
        if gate is None:
            gate = _frame_gate["lim"] = anyio.CapacityLimiter(_FRAME_DECODES)
        async with gate:
            if await request.is_disconnected():          # the page moved on: skip the decode
                return Response(status_code=499)
            data = await anyio.to_thread.run_sync(_frame_decode, key, t, size)
        return Response(content=data, media_type="image/jpeg", headers=_FRAME_HEADERS)

    frame.__annotations__["request"] = Request      # (string annotations can't see this local import)
    app.get("/api/frame")(frame)

    # --- frontend -----------------------------------------------------------

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # the standalone megaboard (its playlist.json is generated by `peaks
    # playlist`); mount it if its directory exists.
    import os as _os

    board_dir = Path(_os.environ.get("PEAKS_WEBAPP_DIR", "webapp"))
    if board_dir.is_dir():
        app.mount("/megaboard", StaticFiles(directory=board_dir, html=True), name="board")

    @app.get("/")
    def index():
        page = STATIC_DIR / "index.html"
        if page.exists():
            return FileResponse(page)
        return JSONResponse({"peaks": "running", "ui": "not built"})

    # --- the phone app: Chrome's "Install app" reads these ------------------------
    @app.get("/manifest.webmanifest")
    def manifest():
        icon = "/static/icons/"
        return JSONResponse({
            "name": "Peaks", "short_name": "Peaks", "id": "/", "start_url": "/", "scope": "/",
            "display": "standalone", "orientation": "any",
            "background_color": "#070709", "theme_color": "#070709",
            "description": "Your Stash library: review, watch, find.",
            "icons": [
                {"src": icon + "icon-192.png", "sizes": "192x192", "type": "image/png"},
                {"src": icon + "icon-512.png", "sizes": "512x512", "type": "image/png"},
                {"src": icon + "maskable-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
            ],
            "shortcuts": [
                {"name": "Review queue", "url": "/#/review"},
                {"name": "Megaboard", "url": "/megaboard/"},
                {"name": "Catalogue", "url": "/#/catalogue"},
            ],
        }, media_type="application/manifest+json")

    @app.get("/sw.js")
    def service_worker():
        """Served from the root so it can look after the whole app (scope "/")."""
        return FileResponse(STATIC_DIR / "sw.js", media_type="text/javascript",
                            headers={"Cache-Control": "no-cache"})

    @app.get("/api/memory")
    def memory():
        """RSS vs the watchdog's soft limit (for diagnosing OOMs)."""
        return service.memory_status()

    @app.get("/api/perf/report")
    def perf_report():
        """The week in one page: the nightly report (built now if there's none yet)."""
        rep = service.store().map_get("health_report", "week")
        return rep if rep else _health_report(service)

    @app.get("/api/perf/startup")
    def perf_startup():
        """The start-up timeline: this start (recording for its first minutes) and the last few."""
        from . import startup

        return {"current": startup.current(), "previous": startup.history(),
                "quiet": _quiet_status(service, jobs)}

    @app.get("/api/perf")
    def perf(minutes: float = 30):
        """The Speed panel: per-route timings, recent memory purges, what's running."""
        import time as _t

        from . import memwatch

        since = _t.time() - minutes * 60 if minutes > 0 else None
        import os as _os

        from .. import stashtiming

        try:
            load = _os.getloadavg()[0]
        except (OSError, AttributeError):
            load = None
        return {"routes": forensics.perf_summary(since),
                "stash": stashtiming.summary(),
                "load": {"one_min": round(load, 2) if load is not None else None, "cores": _os.cpu_count()},
                "purges": [p for p in memwatch.PURGES if since is None or p["t"] >= since][::-1],
                "memory": service.memory_status(),
                "running": [j.kind for j in jobs.list() if j.status == "running"]}

    @app.post("/api/memory/shed")
    def memory_shed(drop_indexes: bool = True):
        """Manually shed caches (and idle indexes) and trim — the watchdog's action."""
        return service.shed_memory(drop_indexes=drop_indexes)

    # --- scheduler (recurring incremental embeds) ---------------------------

    @app.get("/api/schedule")
    def get_schedule():
        """Recurring-embed settings + how much of the library is embedded."""
        return {**service.schedule_settings(), **service.embed_status(), "clip_owed": len(service.clip_followup())}

    @app.post("/api/schedule")
    def set_schedule(
        embed_hours: float | None = None,
        sync: bool | None = None,
        prune: bool | None = None,
        clip_new: bool | None = None,
    ):
        out = service.save_schedule(embed_hours=embed_hours, sync=sync, prune=prune, clip_new=clip_new)
        if clip_new:
            jobs.stopped_until.pop(CLIP_NEW, None)       # saved again: a stop from earlier today is over
        return out

    import os as _os

    try:                    # a restart mid-pull: hand what had already landed to the next ingest
        service.resume_seed_landings()
    except Exception:  # noqa: BLE001 — never in the way of starting up
        pass

    if _os.environ.get("PEAKS_SCHEDULER", "1").strip().lower() not in ("0", "false", "no", "off"):
        _start_scheduler(app, service, jobs)  # always on; it reads the interval live
        if __import__("os").environ.get("PEAKS_STASH_EVENTS", "1") != "0":
            try:                                  # Stash tells us when a scan adds scenes (no-op without websockets)
                import websockets  # noqa: F401

                service.start_stash_events()
            except ImportError:
                pass

    @app.on_event("shutdown")
    def _stop_scheduler():
        stop = getattr(app.state, "_scheduler_stop", None)
        if stop is not None:
            stop.set()

    _start_memwatch(app, service, jobs)
    forensics.set_index_probe(service.index_health)
    forensics.set_gpu_lease(service.gpu)
    _start_heartbeat(app, jobs)

    @app.exception_handler(IndexMemoryError)
    def _no_room(request, exc):
        """No index yet and no memory for one: say so instead of crashing."""
        from fastapi.responses import JSONResponse

        return JSONResponse({"detail": str(exc)}, status_code=503)
    _start_warmup(service, jobs)

    @app.get("/api/crash-report")
    def crash_report():
        """How the previous run ended, if it didn't shut down cleanly."""
        from .. import atomic

        return {**(forensics.report() or {"abrupt": False}),
                "log": bool(forensics.log_path() and forensics.log_path().exists()),
                "repairs": atomic.repairs()}

    @app.post("/api/crash-report/dismiss")
    def crash_report_dismiss():
        from .. import atomic

        forensics._state["report"] = None
        atomic.clear_repairs()
        return {"ok": True}

    @app.get("/api/crashlog")
    def crashlog():
        path = forensics.log_path()
        if not path or not path.exists():
            raise HTTPException(404, "no crash log yet")
        return FileResponse(path, media_type="text/plain", filename="peaks-crash.log")

    app.state.service = service
    app.state.jobs = jobs
    return app


_HEARTBEAT: dict = {}


def _running_jobs(jobs: JobManager) -> list[dict]:
    import time as _t

    return [{"id": j.id, "kind": j.kind, "status": j.status, "started": j.started, "elapsed": round(_t.time() - j.started),
             "progress": j.progress, "timing": j.timing(), "paused_for": getattr(j, "paused_for", None)}
            for j in jobs.list() if j.status == "running"]


def _sse(event: str, data) -> str:
    import json as _json

    return f"event: {event}\ndata: {_json.dumps(data, separators=(',', ':'), default=str)}\n\n"


def _load_now() -> dict | None:
    """The load meter's reading, with how many page requests are waiting for a worker. On the event loop."""
    import anyio

    try:
        waiting = anyio.to_thread.current_default_thread_limiter().statistics().tasks_waiting
    except Exception:  # noqa: BLE001
        waiting = 0
    return loadmeter.METER.read(waiting)


class LiveFeed:
    """What /api/events pushes, read from memory only (no disk, no Stash):
    `tick()` returns the channels that changed since the last tick.

    jobs     the running jobs (as /api/jobs/running), at most once a second
    hold     {held, until} — the client counts the seconds down itself
    warm     the "Loading your library" banner state, at most every 2 s while loading
    load     how hard the server is working (loadmeter; added by the stream itself), every 3 s
    version  the server's data version: the library changed (refresh the counts)
    lines    new job log lines [{t, kind, job, msg}]"""

    TICK = 0.5
    JOBS_EVERY = 1.0
    WARM_EVERY = 2.0

    def __init__(self, service: Service, jobs: JobManager):
        import time as _t

        self.service, self.jobs = service, jobs
        self.prev: dict = {}
        self.sent_at: dict = {}
        self.lines_t = _t.time()

    def state(self) -> dict:
        import json as _json
        import time as _t

        running = _running_jobs(self.jobs)
        held = self.jobs.held()
        st = self.service.warm_status()
        w = self.jobs.running("warmup")
        building = bool(st.get("building"))
        stage = pct = None
        if w is not None and not (st["loaded"] and not building):
            building, stage, pct = True, (w.progress or {}).get("stage"), (w.progress or {}).get("pct")
        warm = {"loading": (not st["loaded"]) or building, "stage": stage, "pct": pct,
                "done": st.get("done"), "total": st.get("total")}
        sig = _json.dumps([{k: v for k, v in j.items() if k != "elapsed"} for j in running],
                          sort_keys=True, default=str)
        return {"jobs": (sig, running),
                "hold": ((held, self.jobs.hold_until if held else None), {"held": held, "until": self.jobs.hold_until if held else None,
                                "left_s": round(max(0.0, self.jobs.hold_until - _t.time())) if held else 0}),
                "warm": (_json.dumps(warm, sort_keys=True, default=str), warm),
                "version": (self.service.__dict__.get("_data_version", 0),
                            {"v": self.service.__dict__.get("_data_version", 0)})}

    def _new_lines(self) -> list[dict]:
        since, out = self.lines_t, []
        for j in self.jobs.list():
            if j.status != "running" and (getattr(j, "finished", None) or 0) < since - 1.0:
                continue                                  # long finished: nothing new to read
            for t, msg in j.lines(since):
                out.append({"t": t, "kind": j.kind, "job": j.id, "msg": msg})
        if out:
            out.sort(key=lambda x: x["t"])
            self.lines_t = out[-1]["t"]
        return out[-400:]

    def tick(self, full: bool = False, now: float | None = None) -> dict:
        import time as _t

        now = _t.monotonic() if now is None else now
        cur, out = self.state(), {}
        for ch, (sig, data) in cur.items():
            if not full and ch in self.prev and self.prev[ch] == sig:
                continue
            gap = {"jobs": self.JOBS_EVERY, "warm": self.WARM_EVERY}.get(ch, 0.0)
            if not full and gap and now - self.sent_at.get(ch, -1e9) < gap:
                if ch == "jobs" or (ch == "warm" and data.get("loading")):
                    continue                              # sent again on a later tick
            self.prev[ch], self.sent_at[ch] = sig, now
            out[ch] = data
        if not full:
            lines = self._new_lines()
            if lines:
                out["lines"] = lines
        return out


def _start_warmup(service: Service, jobs: JobManager) -> None:
    """Load the library into memory right after the container starts (a job, so
    the tray shows it), instead of making the first page visit wait for it.
    PEAKS_WARM_ON_START=0 turns it off."""
    import os

    if os.environ.get("PEAKS_WARM_ON_START", "1").strip().lower() in ("0", "false", "no", "off"):
        return

    def later():
        import time as _t

        _t.sleep(3)              # let the server finish starting first
        try:
            jobs.start("warmup", service.warm_up)
        except RuntimeError:
            pass

    threading.Thread(target=later, daemon=True, name="peaks-warmup").start()


def _start_heartbeat(app, jobs) -> None:
    """One [health] line every PEAKS_HEALTH_SEC seconds (default 30, 0 = off);
    once per process, however many apps are created."""
    import os

    from . import forensics

    try:
        every = float(os.environ.get("PEAKS_HEALTH_SEC", "30"))
    except ValueError:
        every = 30.0
    if every <= 0 or _HEARTBEAT:
        return
    _HEARTBEAT["stop"] = forensics.start_heartbeat(jobs, every=every)


def _start_memwatch(app, service: Service, jobs: JobManager | None = None) -> None:
    """Watch RSS against a soft limit (auto from the cgroup, or PEAKS_MEM_LIMIT_MB)
    and shed caches/idle indexes when it's exceeded, before the OOM killer fires."""
    from . import memwatch

    limit = memwatch.soft_limit_bytes()
    interval = memwatch.check_seconds()
    if not limit or interval <= 0:
        return  # no detectable limit (or disabled) → nothing to police against

    stop = threading.Event()
    policy = memwatch.PurgePolicy(limit)
    guard = memwatch.Runaway(policy.soft)

    def _loop():
        while not stop.wait(min(interval, 5.0) if guard.watching else interval):
            try:
                watch_once(service, policy)
            except Exception:  # noqa: BLE001 — a watchdog must never crash the app
                pass
            try:
                runaway_once(service, jobs, guard)
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=_loop, daemon=True, name="peaks-memwatch").start()
    app.state._memwatch_stop = stop


def watch_once(service: Service, policy) -> dict | None:
    """One watchdog check: the policy says whether (and how hard) to purge;
    a soft purge keeps the page path warm, the hard limit sheds everything."""
    from . import memwatch

    level = policy.decide(memwatch.rss_bytes())
    if level is None:
        return None
    r = service.shed_memory(drop_indexes=True, keep_hot=(level == "soft"))
    dropped = list(r.get("dropped_indexes") or [])
    dropped = (["idle indexes: " + ", ".join(dropped)] if dropped else []) + \
        (["metadata, board & taste scores, page snapshots"] if level == "hard" else [])
    return policy.record(level, r.get("before", 0), r.get("after", 0), dropped)


RUNAWAY_FOR = "memory running out"


def runaway_once(service: Service, jobs: JobManager | None, guard, exit_fn=None) -> list[str]:
    """One look for a runaway (see memwatch.Runaway): write down where every thread is,
    pause the background jobs, and as the last resort exit so the container restarts —
    never let memory grow until the whole server runs out."""
    from . import forensics, memwatch

    rss = memwatch.rss_bytes()
    acts = guard.step(rss)
    if "report" in acts:
        running = ", ".join(sorted(jobs.running_kinds())) if jobs is not None else "?"
        forensics._dump(f"memory still {rss / 1073741824:.1f} GB after a purge (line "
                        f"{guard.line / 1073741824:.1f} GB) · jobs: {running or '-'}")
    if "pause-jobs" in acts and jobs is not None:
        paused = _hold_jobs(service, jobs, minutes=30, why=RUNAWAY_FOR)
        forensics._write(f"{forensics._stamp()} [memory] paused for 30 min: {', '.join(paused) or 'nothing was running'}")
    if "exit" in acts:
        forensics._write(f"{forensics._stamp()} [memory] still climbing ({rss / 1073741824:.1f} GB) with the jobs "
                         "paused — Peaks is restarting itself before the server runs out of memory")
        (exit_fn or _exit_now)()
    return acts


def _exit_now() -> None:
    import os
    import signal

    try:
        os.kill(os.getpid(), signal.SIGTERM)       # a normal shutdown first…
    except OSError:
        pass

    def hard():
        import time as _t

        _t.sleep(20)
        os._exit(70)                                # …and out regardless if that hangs
    threading.Thread(target=hard, daemon=True, name="peaks-exit").start()


def _start_dupe_drain(service: Service, jobs: JobManager):
    """Run the duplicate delete queue as THE library job, if there's work and
    no library job is running (one Stash write stream at a time)."""
    if not service.dupe_queue_pending() or jobs.running("library") is not None:
        return None
    try:
        return jobs.start("library", service.drain_dupe_queue)
    except RuntimeError:
        return None


# the folder watch waits for these: an embed holds the model + index in memory,
# and Stash's scan / generate shouldn't compete with it
def _scheduled_embed_pass(service: Service, job) -> dict:
    """The recurring pass: the main model only (CLIP is a manual choice, or
    `clip_followup` for new scenes — never a surprise library-wide backfill), then a sync."""
    s = service.schedule_settings()
    stats = service.run_embed(job)
    if s.get("sync"):
        job.log("--- reconciling cache with Stash (sync) ---")
        stats["sync"] = service.run_sync(job, prune=s.get("prune", False))
    return stats


CLIP_NEW = "clip_new"      # the CLIP scan of new scenes: an embed job, but stopping it holds only that


def _scheduled_embeds(service: Service, jobs: JobManager, state: dict, secs: float, run) -> str | None:
    """One heavy job at a time: an embed never starts during an ingest (or
    another embed). Embeds an ingest had to leave go first; the recurring pass
    waits — and starts the minute the ingest ends — rather than being skipped."""
    import time as _t

    if any(jobs.running(k) is not None for k in ("embed", "ingest", "warmup", "fix", "sync", "backup", "restore")):
        return None                                # warm-up first: never two big loads at once
    try:
        if service.embed_followup():
            jobs.start("embed", _way_then(jobs, "Embedding", service.run_embed_followup))
            return "followup"
        if service.clip_followup_due() and not jobs.stopped_by_you(CLIP_NEW):
            jobs.start("embed", _way_then(jobs, "Embedding", service.run_clip_followup), args={CLIP_NEW: True})
            return "clip"
        if secs and secs > 0 and (_t.time() - state["last"]) >= secs:
            jobs.start("embed", _way_then(jobs, "Embedding", run))
            state["last"] = _t.time()
            return "scheduled"
    except RuntimeError:
        pass                                       # a run is already going
    return None


# --- heavy jobs take turns -------------------------------------------------------------
# Library work (an ingest, an embed pass) goes first: background work that can carry on
# later — a Lab trial, Hearing, Motion, the zoom, picture — is asked to stop (each stops
# between scenes and resumes from its cache), and is started again once the library
# work is done.
ASKED = {"manual": True}    # a job you started yourself: "Pause jobs" leaves it alone
PAUSABLE = ("lab", "posecheck", "posetest", "eyetest", "secondlook", "hear", "motion", "zoom", "picture", "faces", "closer")
GPU_JOBS = ("embed", "ingest", "fix", "lab", "posecheck", "posetest", "eyetest", "secondlook", "hear", "motion", "zoom", "faces", "closer")
LIBRARY_WORK = ("ingest", "embed", "fix", "warmup", "sync", "backup", "restore")
WAY_WAIT_S = 180.0
ALL_SCENES = 1_000_000      # "Run all": more than any library has          # how long heavy work waits for paused jobs to actually stop


def _make_way(jobs: JobManager, for_what: str, keep_asked: bool = False) -> list[str]:
    import time as _t

    paused = []
    for k in PAUSABLE:
        j = jobs.running(k)
        if j is None or j.cancelled or (keep_asked and _asked(j)):
            continue
        j.paused_for = for_what
        j.log(f"paused for {for_what} — resumes automatically when it's done")
        jobs.pause_put(k, {"for": for_what, "args": dict(getattr(j, "args", None) or {}), "at": _t.time()})
        j.request_cancel()
        paused.append(k)
    return paused


def _way_then(jobs: JobManager, for_what: str, target):
    """`target`, run as heavy work: first it asks background jobs to pause, then
    waits (up to WAY_WAIT_S) until they've really stopped — so two models never
    share the GPU while one winds down. Done inside the job, so a start that
    fails never pauses anything."""
    import time as _t

    def run(job):
        stopping = [j for k in PAUSABLE if (j := jobs.running(k)) is not None and not j.cancelled]
        _make_way(jobs, for_what)
        if stopping:
            names = ", ".join(JOB_LABELS.get(j.kind, j.kind) for j in stopping)
            job.log(f"waiting for {names} to pause")
            t0 = _t.time()
            while (any(j.status == "running" for j in stopping) and _t.time() - t0 < WAY_WAIT_S
                   and not job.cancelled):
                job.progress = {"stage": f"waiting for {names} to pause"}
                _t.sleep(0.25)
        return target(job)
    run.__wrapped__ = target
    return run


def _others(kind: str) -> tuple[str, ...]:
    """Everything `kind` must not run beside: library work and the other background jobs."""
    return tuple(k for k in (*LIBRARY_WORK, *PAUSABLE) if k != kind)


_BG_TARGETS = {"hear": lambda s: s.run_hear, "motion": lambda s: s.run_motion,
               "zoom": lambda s: s.run_zoom, "picture": lambda s: s.run_picture, "faces": lambda s: s.run_faces, "posetest": lambda s: s.run_pose_trial, "eyetest": lambda s: s.run_eye_test, "secondlook": lambda s: s.run_second_look, "closer": lambda s: s.run_closer, "posecheck": lambda s: s.run_body_check}


# background work shares one lane — never two at once; what waits goes in this order
RESUME_ORDER = ("lab", "posecheck", "posetest", "eyetest", "secondlook", "zoom", "hear", "motion", "faces", "closer", "picture")


def _bg_turn_taken(jobs: JobManager, kind: str) -> bool:
    """True when `kind` must not start now: another background job is running, or
    paused work that goes before it is still waiting its turn."""
    if any(jobs.running(k) for k in PAUSABLE if k != kind):
        return True
    rank = RESUME_ORDER.index(kind) if kind in RESUME_ORDER else len(RESUME_ORDER)
    waiting = jobs.paused_snapshot()
    return any(k in waiting for k in RESUME_ORDER[:rank])


def _resume_paused(service: Service, jobs: JobManager) -> list[str]:
    """Start again — one at a time — what made way or was queued, once no library
    work and no other background job is running. A waiting entry leaves the list
    only once its job has actually started (or turned out not to be due), so
    nothing behind it can jump the queue meanwhile."""
    waiting = jobs.paused_snapshot()
    if jobs.held():                                 # paused by you: only what you asked for goes
        waiting = {} if jobs.held_strict() else {
            k: e for k, e in waiting.items() if (e.get("args") or {}).get("manual")}
    if not waiting or any(jobs.running(k) for k in (*LIBRARY_WORK, *PAUSABLE)):
        return []
    timers = {"hear": _hear_next, "motion": _motion_next, "zoom": _zoom_next, "faces": _faces_next, "closer": _closer_next}
    for k in [k for k in RESUME_ORDER if k in waiting][:1]:
        e = waiting[k]
        args = e.get("args") or {}
        if k == "lab" or args.get("manual"):            # a trial, or something you asked for: start it now
            if k == "lab" and not args.get("cand"):
                jobs.pause_pop(k)
                return []
            target = ((lambda job, c=args["cand"]: service.run_lab(c, job=job)) if k == "lab"
                      else _BG_TARGETS[k](service))
            if args.get("limit") and k != "lab":          # e.g. Faces "Run all": the same size when it resumes
                target = (lambda job, t=target, n=int(args["limit"]): t(job, limit=n))
            try:
                jobs.start(k, target, args=args, blockers=_others(k))
            except RuntimeError:
                return []
            jobs.pause_pop(k)
            return [k]
        if k in timers:                                 # its own starter starts it (it checks it's still on)
            if not e.get("resuming"):
                timers[k]["at"] = 0.0
                jobs.pause_put(k, {**e, "resuming": True})
            return [k]
        jobs.pause_pop(k)                               # picture: its starter runs right after, this tick
        return [k]
    return []


def _env_int(name: str, default: int) -> int:
    import os

    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


# thumbnails decoded at once (each is an ffmpeg seek into a video file)
_FRAME_DECODES = _env_int("PEAKS_FRAME_DECODES", 3)
_WARM_WAIT_FOR = ("warmup", "ingest", "embed", "fix", "sync", "backup", "restore", "library")
_PICTURE_WAIT_FOR = ("warmup", "ingest", "embed", "fix", "sync", "backup", "restore", "library", "picture")


def _start_picture(service: Service, jobs: JobManager):
    """Measure picture quality — new files from the last ingest, plus the library
    if you switched that on — when nothing heavy is running."""
    if (jobs.stopped_by_you("picture") or any(jobs.running(k) for k in _PICTURE_WAIT_FOR)
            or _bg_turn_taken(jobs, "picture") or not service.picture_due()):
        return None
    try:
        j = jobs.start("picture", service.run_picture, blockers=_others("picture"))
    except RuntimeError:
        return None
    jobs.pause_pop("picture")
    return j


def _start_pick_markers(service: Service, jobs: JobManager):
    """Keep the "Peaks pick" markers in Stash in step with the picks — when the
    setting is on and something changed, and nothing heavy is running."""
    if (jobs.stopped_by_you("pickmarkers") or jobs.running("pickmarkers")
            or any(jobs.running(k) for k in _PICTURE_WAIT_FOR) or not service.pick_markers_due()):
        return None
    try:
        return jobs.start("pickmarkers", service.run_pick_markers)
    except RuntimeError:
        return None


_ZOOM_WAIT_FOR = (*_PICTURE_WAIT_FOR, "zoom")
_zoom_next = {"at": 0.0}


def _start_zoom(service: Service, jobs: JobManager):
    """Zoom into candidate moments when nothing heavier runs. Checked at most every
    10 minutes, and only with the index already in memory (never loads it just to look)."""
    import time as _t

    if _t.time() < _zoom_next["at"]:
        _zoom_next["missed"] = True               # asked too soon: the scheduler comes back then
        return None
    _zoom_next["missed"] = False
    if (_t.time() < _zoom_next["at"] or jobs.stopped_by_you("zoom")
            or any(jobs.running(k) for k in (*_ZOOM_WAIT_FOR, "hear", "lab", "motion"))
            or _bg_turn_taken(jobs, "zoom")):
        return None
    if not service.index_loaded():                 # (cheap) — and no 10-minute wait for it
        return None
    _zoom_next["at"] = _t.time() + 600
    if not service.zoom_due():
        jobs.pause_pop("zoom")                     # nothing to do (or switched off): don't hold the queue
        return None
    if getattr(service, "_zoom_error", None):      # the last run failed on every file: an hour's back-off
        _zoom_next["at"] = _t.time() + 3600
        _zoom_next["missed"] = True
    try:
        j = jobs.start("zoom", service.run_zoom, blockers=_others("zoom"))
    except RuntimeError:
        return None
    jobs.pause_pop("zoom")
    return j


_HEAR_WAIT_FOR = (*_ZOOM_WAIT_FOR, "hear", "lab", "motion")
_hear_next = {"at": 0.0}


def _start_hear(service: Service, jobs: JobManager):
    """Listen to scenes when nothing heavier runs. Checked at most every 10 minutes,
    only with the index already in memory, and backs off for an hour after a failure
    (no model, no network) so it doesn't retry in a loop."""
    import time as _t

    if _t.time() < _hear_next["at"]:
        _hear_next["missed"] = True               # asked too soon: the scheduler comes back then
        return None
    _hear_next["missed"] = False
    if (_t.time() < _hear_next["at"] or jobs.stopped_by_you("hear") or any(jobs.running(k) for k in _HEAR_WAIT_FOR)
            or _bg_turn_taken(jobs, "hear")):
        return None
    if not service.index_loaded():
        return None
    _hear_next["at"] = _t.time() + 600
    if not service.hear_due():
        jobs.pause_pop("hear")
        return None
    if getattr(service, "_hear_error", None):
        _hear_next["at"] = _t.time() + 3600
        _hear_next["missed"] = True           # retry after the back-off
    try:
        j = jobs.start("hear", service.run_hear, blockers=_others("hear"))
    except RuntimeError:
        return None
    jobs.pause_pop("hear")
    return j


_MOTION_WAIT_FOR = (*_HEAR_WAIT_FOR, "motion")
_motion_next = {"at": 0.0}


def _start_motion(service: Service, jobs: JobManager):
    """Watch zoomed moments move when nothing else runs (zoom and hearing first).
    Checked at most every 10 minutes; backs off an hour after a failure."""
    import time as _t

    if _t.time() < _motion_next["at"]:
        _motion_next["missed"] = True               # asked too soon: the scheduler comes back then
        return None
    _motion_next["missed"] = False
    if (_t.time() < _motion_next["at"] or jobs.stopped_by_you("motion")
            or any(jobs.running(k) for k in _MOTION_WAIT_FOR) or _bg_turn_taken(jobs, "motion")):
        return None
    if not service.index_loaded():
        return None
    _motion_next["at"] = _t.time() + 600
    if not service.motion_due():
        jobs.pause_pop("motion")
        return None
    if getattr(service, "_motion_error", None):
        _motion_next["at"] = _t.time() + 3600
        _motion_next["missed"] = True           # retry after the back-off
    try:
        j = jobs.start("motion", service.run_motion, blockers=_others("motion"))
    except RuntimeError:
        return None
    jobs.pause_pop("motion")
    return j


_FACES_WAIT_FOR = (*_MOTION_WAIT_FOR, "faces")
_faces_next = {"at": 0.0}


def _start_faces(service: Service, jobs: JobManager):
    """Look for faces in scenes when nothing else runs. Checked at most every 10
    minutes; backs off an hour after a failure."""
    import time as _t

    if _t.time() < _faces_next["at"]:
        _faces_next["missed"] = True               # asked too soon: the scheduler comes back then
        return None
    _faces_next["missed"] = False
    if (_t.time() < _faces_next["at"] or jobs.stopped_by_you("faces")
            or any(jobs.running(k) for k in _FACES_WAIT_FOR) or _bg_turn_taken(jobs, "faces")):
        return None
    if not service.index_loaded():
        return None
    _faces_next["at"] = _t.time() + 600
    if not service.faces_due():
        jobs.pause_pop("faces")
        return None
    if getattr(service, "_faces_error", None):
        _faces_next["at"] = _t.time() + 3600
        _faces_next["missed"] = True           # retry after the back-off
    try:
        j = jobs.start("faces", service.run_faces, blockers=_others("faces"))
    except RuntimeError:
        return None
    jobs.pause_pop("faces")
    return j


_CLOSER_WAIT_FOR = (*_FACES_WAIT_FOR, "closer")
_closer_next = {"at": 0.0}


def _start_closer(service: Service, jobs: JobManager):
    """Look closely at the finds of the concepts it helps, when nothing else runs. Checked at
    most every 10 minutes; backs off an hour after a failure."""
    import time as _t

    if _t.time() < _closer_next["at"]:
        _closer_next["missed"] = True               # asked too soon: the scheduler comes back then
        return None
    _closer_next["missed"] = False
    if (jobs.stopped_by_you("closer") or any(jobs.running(k) for k in _CLOSER_WAIT_FOR) or _bg_turn_taken(jobs, "closer")
            or not service.index_loaded()):
        return None
    _closer_next["at"] = _t.time() + 600
    if not service.closer_due():
        jobs.pause_pop("closer")
        if service.closer_after:                    # you were teaching just now: once you've been done a while
            _closer_next.update(at=service.closer_after, missed=True)
        return None
    if getattr(service, "_cl_error", None):
        _closer_next["at"] = _t.time() + 3600
        _closer_next["missed"] = True           # retry after the back-off
    try:
        j = jobs.start("closer", service.run_closer, blockers=_others("closer"))
    except RuntimeError:
        return None
    jobs.pause_pop("closer")
    return j



def _rewarm(service: Service, jobs: JobManager):
    """The main index got dropped (an embed added scenes, an ingest freed memory
    for Stash, a delete…): reload it in the background now, so whoever opens
    Peaks next doesn't wait a minute on blank cards. Waits for heavy jobs, except
    that a library that isn't loaded at all doesn't wait hours for an embed to end;
    honours PEAKS_WARM_ON_START=0."""
    import os

    if os.environ.get("PEAKS_WARM_ON_START", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    import time as _t

    cold = not service.index_loaded()
    if service.warm_status()["building"] or any(jobs.running(k) for k in _WARM_WAIT_FOR if not (cold and k in ("embed", "fix"))):
        return None
    if cold and _t.monotonic() - service.__dict__.get("_warm_no_room", float("-inf")) < 600:
        return None                                # there was no memory for it a moment ago
    if not cold:
        if service.index_state() != "stale":
            return None
        try:   # deletes since the last build: one rebuild now that nothing heavy runs
            return jobs.start("warmup", service.rebuild_stale_index)
        except RuntimeError:
            return None
    try:
        return jobs.start("warmup", service.warm_up)
    except RuntimeError:
        return None


_WATCH_WAIT_FOR = ("ingest", "embed", "fix", "warmup", "sync", "backup", "restore")


def _watch_go(service: Service, jobs: JobManager, force: bool = False):
    """One folder-watch look; starts the Ingest when files are ready and nothing
    it should wait for is running. Returns the started job, or None."""
    go = service.watch_tick(force=force)       # always look, so settling keeps counting
    if not go or any(jobs.running(k) for k in _WATCH_WAIT_FOR):
        return None
    if not service.capabilities()["ops"].get("metadataScan"):
        return None
    files = go["files"]

    def _ingest(j):
        try:
            out = service.run_ingest(j, embed_busy=lambda: jobs.running("embed") is not None,
                                     paths=go["paths"], trigger="watch")
        except InterruptedError:
            raise                                  # you stopped it: no automatic retry
        except Exception as exc:
            service.watch_failed(files, str(exc))  # back in the queue; retried in 10 min
            raise
        service.watch_succeeded()
        return out

    try:
        job = jobs.start("ingest", _way_then(jobs, "Ingest", _ingest), args=ASKED if force else None)
    except RuntimeError:
        return None                                # one started meanwhile: the next look goes
    service.watch_started(files)
    return job


def _seed_ingest_go(service: Service, jobs: JobManager):
    """The seedbox pull brought files in: one Ingest that scans exactly the
    folders they landed in (norating, #VR…), when nothing it waits for runs.
    A failure puts the folders back, retried in 10 minutes."""
    if not service.seed_ingest_waiting() or any(jobs.running(k) for k in _WATCH_WAIT_FOR):
        return None
    if not service.capabilities()["ops"].get("metadataScan"):
        return None
    pending = service.take_seed_ingest()
    if not pending:
        return None

    def _ingest(j):
        try:
            return service.run_ingest(j, embed_busy=lambda: jobs.running("embed") is not None,
                                      paths=pending["paths"], trigger="pull")
        except InterruptedError:
            raise
        except Exception:
            service.requeue_seed_ingest(pending)
            raise

    try:
        return jobs.start("ingest", _way_then(jobs, "Ingest", _ingest))
    except RuntimeError:
        service.requeue_seed_ingest(pending)
        return None


def _start_scheduler(app, service: Service, jobs: JobManager):
    """Recurring incremental-embed scheduler. Always running; it polls the
    settings each minute and reads the interval/enabled state live, so the
    Dashboard toggle takes effect without a container restart (interval 0 = off)."""
    from .scheduler import Scheduler

    state = {"last": 0.0}

    def _embed_then_sync(job):
        return _scheduled_embed_pass(service, job)

    sched = Scheduler(_scheduler_steps(service, jobs, state, _embed_then_sync))
    app.state.scheduler = sched
    service._on_change = sched.wake               # the index / the scene list changed
    sched.start()
    app.state._scheduler_stop = sched
    _resume_perf_grab(service, jobs)              # performers still in line from before a restart


def _resume_perf_grab(service: Service, jobs: JobManager) -> None:
    """Performers still waiting for a search (after a restart or a pause): carry on."""
    try:
        q = service.perf_grab_queue()
        if q and jobs.running("perf-grab") is None:
            if service.perf_grab_enqueue(q[0]["pid"])["start"]:
                _kick_perf_grab(service, jobs)
    except Exception:  # noqa: BLE001 — the next Find starts it
        pass


def _kick_perf_grab(service: Service, jobs: JobManager) -> None:
    """Start the job that works through the performer-search line. If the last one
    is still winding down, try again for a minute, then leave it to the next Find."""
    def start() -> bool:
        try:
            jobs.start("perf-grab", lambda job: service.run_perf_grab_queue(job=job), args={"pid": None, "manual": True})
            return True
        except RuntimeError:
            return False
    if start():
        return

    def later():
        import time as _t

        for _ in range(30):
            _t.sleep(2)
            if start():
                return
        service._pg_drain_failed()
    threading.Thread(target=later, daemon=True, name="peaks-perf-grab-kick").start()


# --- "Pause jobs for an hour" (the top bar's ⏸) ----------------------------------------------
HOLD_FOR = "your 1-hour pause"
HOLD_STOPS = ("ingest", "embed", "fix", "taste-measure", "upgrades", "discover", "perf-grab")   # stopped; the first three start again after
HOLD_RESTART = ("ingest", "embed", "fix")


def _asked(job) -> bool:
    """You started it yourself (not the scheduler)."""
    return bool((getattr(job, "args", None) or {}).get("manual"))


def _hold_jobs(service: Service, jobs: JobManager, minutes: float = 60, why: str = HOLD_FOR) -> list[str]:
    """Pause all automatic work for `minutes`. What you asked for yourself carries on,
    and can still be started (the memory guard's pause stops that too). The senses wait on the usual waiting
    list (and resume in order afterwards); Ingest / Embed / Fix and the other heavy
    passes stop and the library ones start again when the pause ends. What you
    started that changes Stash or files mid-way (bulk grades, deletes, restore,
    sync, seedbox transfers) finishes. Returns what it paused."""
    strict = why != HOLD_FOR
    jobs.hold(minutes * 60, strict=strict)
    paused = _make_way(jobs, why, keep_asked=not strict)
    for k in HOLD_STOPS:
        j = jobs.running(k)
        if j is None or j.cancelled or (_asked(j) and not strict):
            continue
        j.paused_for = why
        j.log(f"paused for {why} — {'starts again' if k in HOLD_RESTART else 'runs again on schedule'} when it ends")
        j.request_cancel()
        if k in HOLD_RESTART and k not in jobs.held_restart:
            jobs.held_restart.append(k)
        paused.append(k)
    return paused


def _restart_held(service: Service, jobs: JobManager) -> list[str]:
    """After the pause: what it stopped starts again — an Ingest (it embeds its new
    files), else an Embed, else a Fix. The waiting senses then resume in order."""
    todo, jobs.held_restart = list(jobs.held_restart), []
    started = []
    _resume_perf_grab(service, jobs)              # performer searches pick up where the pause left them
    if "ingest" in todo:
        try:
            jobs.start("ingest", _way_then(jobs, "Ingest", lambda j: service.run_ingest(
                j, embed_busy=lambda: jobs.running("embed") is not None)))
            started.append("ingest")
        except RuntimeError:
            jobs.held_restart.append("ingest")        # something's still winding down: next tick
        return started
    for k, target in (("embed", service.run_embed), ("fix", service.run_fix)):
        if k in todo:
            try:
                jobs.start(k, _way_then(jobs, JOB_LABELS.get(k, k), target))
                started.append(k)
            except RuntimeError:
                jobs.held_restart.append(k)
            break
    return started


def _hold_tick(service: Service, jobs: JobManager) -> bool:
    """True while paused (the tick starts nothing but what you asked for). Once it's over, what the pause
    stopped is started again — then the tick carries on as usual."""
    if jobs.held():
        if not jobs.held_strict():                # what you asked for still takes its turn
            for go in (_start_dupe_drain, _resume_paused):
                try:
                    go(service, jobs)
                except Exception:  # noqa: BLE001 — whatever happens here, the pause holds
                    pass
        return True
    if jobs.held_restart and not any(jobs.running(k) for k in HOLD_RESTART):
        _restart_held(service, jobs)
    return False


# writes that change nothing a page snapshot shows — the megaboard's exposure pings,
# watching a scene, 👍/👎 labels, the pause button, picture answers, job controls:
# they never invalidate the summary / statistics / lab snapshots (the sidebar used
# to recompute the whole library every 30 s while the megaboard was open)
import re as _re

# telemetry writes that still matter to the scheduler (the pause, the folder watch,
# the seedbox jobs, stopping a job)
_WAKES = ("/api/hold", "/api/watch", "/api/seedjob", "/api/jobs/")
_TELEMETRY = _re.compile(r"^/api/(watching$|highlights/warm|topshelf/|vault/(no|later|more|place|balance|keep|good)$|recipes|concepts/[^/]+/(strict|secs)$|concepts-times$|board/exposure|taste/engage|hold|watch|jobs/|picture/(answer|rate)|floor|"
                         r"seedjobs?|prefs/|labels$|memory/|criteria$|scene/[^/]+/criteria|performer/[^/]+/criteria|"
                         r"moments/(check|feedback)|pick/|search/picks$)")


def _scheduler_once(service: Service, jobs: JobManager, state: dict, _embed_then_sync) -> None:
    """Every step an event runs, once, in order. While you've paused jobs (the top
    bar's ⏸), nothing starts on its own; when the pause ends, what it stopped
    starts again first."""
    for st in _scheduler_steps(service, jobs, state, _embed_then_sync):
        if not st.on_event:
            continue
        try:
            out = st.fn()
        except Exception:  # noqa: BLE001 — never let the scheduler die
            out = None
        if st.stops_rest and out:
            return


def _job_io(service: Service, jobs: JobManager, job) -> None:
    """One finished job's hours and disk (process-wide /proc/self/io, so a job that
    ran beside another shares the bill: marked `overlapped`)."""
    import time as _t

    from ..health import io_delta, proc_io

    try:
        d = io_delta(getattr(job, "_io0", None), proc_io()) or {}
        others = set(getattr(job, "_others0", []) or []) | {k for k in jobs.running_kinds() if k != job.kind}
        service.store().log_append("jobs_io", {
            "kind": job.kind, "at": job.finished or _t.time(), "started": job.started,
            "elapsed_s": round((job.finished or _t.time()) - job.started, 1),
            "read": d.get("read"), "write": d.get("write"), "overlapped": bool(others)}, at=job.finished or _t.time())
    except Exception:  # noqa: BLE001 — bookkeeping never fails a job
        pass


def _health_sample(service: Service, jobs: JobManager, state: dict) -> None:
    """Every 5 minutes: routes, Stash, GPU, disk since the last sample."""
    import time as _t

    from .. import health, stashtiming
    from . import floor, forensics

    now = _t.time()
    since = state.get("at") or now - 300
    if not jobs.running_kinds() and not forensics.perf_summary(since):
        # nothing happened: a quiet sample from memory alone (an idle server touches nothing)
        state["at"] = now
        service.store().log_append(health.SAMPLES, {"at": now, "since": since, "quiet": True, "gpu": {"util": 0}}, at=now)
        return
    io = health.proc_io()
    row = health.sample(since, forensics.perf_summary(since), stashtiming.summary(), floor.gpu_load(),
                        health.io_delta(state.get("io"), io), jobs.running_kinds(), now=now)
    state.update(at=now, io=io)
    service.store().log_append(health.SAMPLES, row, at=now)


def _health_report(service: Service) -> dict:
    """The last 7 days, saved for the Speed panel; older samples are dropped."""
    import time as _t

    from .. import health

    st, now = service.store(), _t.time()
    rep = health.build_report(st.log_since(health.SAMPLES, now - health.WEEK), st.log_since(health.JOBS, now - health.WEEK),
                              st.log_since(health.GAINS, now - 60 * 86400), now=now)
    st.map_set("health_report", "week", rep)
    for name in (health.SAMPLES, health.JOBS):
        st.log_prune(name, now - health.KEEP_DAYS * 86400)
    return rep


def _next_local(now: float, hour: int, minute: int = 0) -> float:
    import time as _t

    lt = _t.localtime(now)
    at = _t.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, hour, minute, 0, 0, 0, -1))
    return at if at > now else at + 86400


# --- quiet start: the first minutes after the container starts belong to the pages ---------
# The heavy background passes (decoding videos, reading the whole library) wait until the
# library is loaded and PEAKS_QUIET_START_MIN minutes (default 5; 0 = off) have passed, and
# then start one at a time, a minute apart — instead of all at once on the first tick.
QUIET_HEAVY = ("measure", "backup", "dupe-drain", "watch", "embeds", "resume", "picture", "pick-markers",
               "zoom", "hear", "motion", "faces", "closer", "seed-ingest", "upgrades")
QUIET_GAP = 60.0


def _quiet_minutes() -> float:
    import os

    try:
        return max(0.0, float(os.environ.get("PEAKS_QUIET_START_MIN", "5")))
    except ValueError:
        return 5.0


def _quiet_state(service: Service) -> dict:
    return service.__dict__.setdefault("_quiet", {"held": [], "last_start": 0.0, "released": False})


def _quiet_left(service: Service, jobs: JobManager) -> float:
    """Seconds of quiet start left (0 = over): the minutes since start, and the warm-up done."""
    import time as _t

    mins = _quiet_minutes()
    if not mins:
        return 0.0
    left = service.__dict__.get("_started_at", 0.0) + mins * 60 - _t.time()
    if jobs.running("warmup") is not None:
        left = max(left, 30.0)                      # still loading the library: ask again shortly
    return max(0.0, left)


def _quiet_status(service: Service, jobs: JobManager) -> dict:
    q = _quiet_state(service)
    return {"minutes": _quiet_minutes(), "left": round(_quiet_left(service, jobs)), "held": list(q["held"])}


def _quiet_gate(service: Service, jobs: JobManager, name: str, fn):
    from . import startup

    def run():
        import time as _t

        q = _quiet_state(service)
        if _quiet_left(service, jobs) > 0:
            if name not in q["held"]:
                q["held"].append(name)
                startup.note("hold", f"{name} waits for the quiet start")
            return None
        if _t.time() - q["last_start"] < QUIET_GAP and not q["released"]:
            if name not in q["held"]:
                q["held"].append(name)              # its turn comes with the next minute
            return None                             # one heavy start a minute, right after the quiet start
        before = set(jobs.running_kinds())
        out = fn()
        if set(jobs.running_kinds()) - before:
            if not q["released"]:
                startup.note("release", f"{name} started after the quiet start")
            q["last_start"] = _t.time()
        if name in q["held"]:
            q["held"].remove(name)
        if not q["held"] and _quiet_left(service, jobs) <= 0 and _t.time() - service.__dict__.get("_started_at", 0) > 3600:
            q["released"] = True                    # long since started: no more spacing
        return out
    return run


def _quiet_tick(service: Service, jobs: JobManager) -> None:
    """The quiet start's clock: when it ends (and a minute after each heavy start) the
    scheduler looks again, so held jobs start one by one."""
    q = _quiet_state(service)
    if q["held"] and _quiet_left(service, jobs) <= 0:
        wake = service.__dict__.get("_on_change")
        if callable(wake):
            wake("quiet start: next job")


def _quiet_deadline(service: Service, jobs: JobManager, now: float) -> float | None:
    q = _quiet_state(service)
    left = _quiet_left(service, jobs)
    if left > 0:
        return now + left
    if q["held"]:
        return max(now, q["last_start"] + QUIET_GAP)
    return None


def _scheduler_steps(service: Service, jobs: JobManager, state: dict, _embed_then_sync) -> list:
    """The scheduler's steps, in the order they're asked. Each `fn` is what the
    minute tick used to do; each deadline says when the clock alone could make
    it due — read from memory, so a sleeping scheduler touches nothing."""
    from .scheduler import Step

    def secs():
        try:
            return float(service.schedule_settings().get("embed_seconds", 0.0))
        except Exception:  # noqa: BLE001
            return 0.0

    def measure():
        busy = any(jobs.running(k) for k in ("embed", "ingest", "taste-measure", "train"))
        if not busy and service.measure_due():
            jobs.start("taste-measure", lambda j: service.train_taste(mode="full", job=j))

    def measure_next(now):
        h = int(service.cfg.modeling.taste_measure_hour)
        return None if h < 0 else _next_local(now, h)

    def backup():
        busy = any(jobs.running(k) for k in ("embed", "ingest", "backup", "restore"))
        if not busy and service.backup_due():
            jobs.start("backup", service.run_backup)

    def watch():
        try:
            _watch_go(service, jobs)
        except Exception as exc:  # noqa: BLE001 — never kill the loop, but say so
            service.watch_check_failed(exc)

    def watch_on():                               # a filesystem poll by design, only while it's on
        try:
            cfg = service.watch_settings()
            return bool(cfg["watch_on"] and service._watch_roots(cfg))
        except Exception:  # noqa: BLE001
            return False

    def embeds_next(now):
        s, again = secs(), service.__dict__.get("_clip_retry", 0.0)
        due = [t for t in (state["last"] + s if s > 0 else 0.0, again if again > now else 0.0) if t]
        return min(due) if due else None

    def sense_next(timer):
        return lambda now: timer["at"] if timer.get("missed") else None

    def seed_ingest_next(now):
        try:
            p = service._sj_load().get("ingest_pending") or {}
        except Exception:  # noqa: BLE001
            return None
        if not p.get("paths"):
            return None
        return float(p.get("retry_after") or 0) or None

    def seedjob(kind):
        def run():
            if not jobs.running(f"seed-{kind}") and service.seedjob_due(kind):
                jobs.start(f"seed-{kind}", getattr(service, f"run_seed_{kind}"))
        return run

    def seedjob_next(kind):
        return lambda now: service.seedjob_next(kind, now)

    def upgrades():
        if not any(jobs.running(k) for k in ("ingest", "upgrades", "restore")) and service.upgrade_due():
            jobs.start("upgrades", service.run_upgrade_pass)

    def text_next(now):
        d = service.__dict__
        if d.get("_clip") is None and d.get("_clap_text") is None:
            return None
        return d.get("_text_models_at", 0.0) + 600

    def library_check():                          # Stash's changes, every 5 minutes: one light query when idle
        from ..stash_client import MIGRATION

        if MIGRATION["at"] is not None:               # Stash needs Migrate: one light look, nothing more
            try:
                service.client().scene_count()
            except Exception:  # noqa: BLE001 — still not migrated (or down): wait for the next check
                return
        service._catalogue_all()

    health_state: dict = {}                       # the last health sample's time and disk counters

    def daily_grades():                           # the day's grade backup (was riding on the catalogue refresh)
        rows = (service.__dict__.get("_cat_cache") or (0, None))[1]
        if rows:
            service._maybe_daily_backup(rows)

    steps = [
        Step("hold", lambda: _hold_tick(service, jobs), lambda now: jobs.hold_until if jobs.held() else None,
             stops_rest=True),
        Step("measure", measure, measure_next),
        Step("backup", backup, lambda now: service.backup_next(now)),
        Step("dupe-drain", lambda: _start_dupe_drain(service, jobs)),
        Step("watch", watch, every=60, active=watch_on),
        Step("embeds", lambda: _scheduled_embeds(service, jobs, state, secs(), _embed_then_sync), embeds_next),
        Step("resume", lambda: _resume_paused(service, jobs)),
        Step("picture", lambda: _start_picture(service, jobs)),
        Step("pick-markers", lambda: _start_pick_markers(service, jobs)),
        Step("zoom", lambda: _start_zoom(service, jobs), sense_next(_zoom_next)),
        Step("hear", lambda: _start_hear(service, jobs), sense_next(_hear_next)),
        Step("motion", lambda: _start_motion(service, jobs), sense_next(_motion_next)),
        Step("faces", lambda: _start_faces(service, jobs), sense_next(_faces_next)),
        Step("closer", lambda: _start_closer(service, jobs), sense_next(_closer_next)),
        Step("seed-ingest", lambda: _seed_ingest_go(service, jobs), seed_ingest_next),
        *[Step(f"seed-{k}", seedjob(k), seedjob_next(k)) for k in ("pull", "purge", "report")],
        Step("upgrades", upgrades, lambda now: service.upgrade_next()),
        Step("rewarm", lambda: _rewarm(service, jobs)),
        Step("text-models", lambda: service.unload_idle_text_models(), text_next),
        Step("library", library_check, every=300, on_event=False),   # headset grades arrive within 5 minutes
        Step("daily-grades", daily_grades, lambda now: _next_local(now, 0, 5), on_event=False),
        Step("health-sample", lambda: _health_sample(service, jobs, health_state), every=300, on_event=False),
        Step("health-report", lambda: _health_report(service), lambda now: _next_local(now, 3, 40), on_event=False),
        Step("quiet-start", lambda: _quiet_tick(service, jobs), lambda now: _quiet_deadline(service, jobs, now)),
    ]
    for st in steps:                         # the heavy ones wait out the quiet start, then go one at a time
        if st.name in QUIET_HEAVY:
            st.fn = _quiet_gate(service, jobs, st.name, st.fn)
    return steps
