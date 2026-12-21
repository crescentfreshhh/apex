"""Crash forensics: make an unexplained container restart explain itself.

Diagnostics only — nothing here changes behaviour.

- faulthandler: a native crash (segfault/abort in libav, CUDA, torch…) writes
  every thread's Python stack to `crash.log` (next to settings.json).
- heartbeat: every 30 s one `[health]` line — memory vs limit, ffmpeg/child
  processes, threads, GPU memory + decoder load, running jobs, busiest routes —
  to stderr and `crash.log`, so the last lines before a death show what climbed.
- clean-exit marker on shutdown; on the next start, a log that doesn't end with
  it means the previous run died abruptly, and that report is surfaced.
"""

from __future__ import annotations

import faulthandler
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path

CLEAN = "[clean-exit]"
KEEP_LINES = 2000
_state: dict = {"fh": None, "path": None, "report": None, "routes": Counter(),
                "lock": threading.Lock(), "gpu": True, "busy": Counter()}


def _stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _write(line: str, echo: bool = True) -> None:
    if echo:
        print(line, file=sys.stderr, flush=True)
    fh = _state["fh"]
    if fh is None:
        return
    with _state["lock"]:
        try:
            fh.write(line + "\n")
            fh.flush()
        except (OSError, ValueError):
            pass


# lines written from inside a request (the event loop) go through this queue to one
# writer thread: a slow disk or a backed-up docker log pipe must never stall the loop
_outq: "queue.Queue[str] | None" = None
_tlock = threading.Lock()          # the per-route timings — never held across any I/O


def _write_later(line: str) -> None:
    global _outq
    import queue

    if _outq is None:
        _outq = queue.Queue(maxsize=5000)

        def drain():
            while True:
                ln = _outq.get()
                try:
                    _write(ln)
                except Exception:  # noqa: BLE001 — logging never takes anything down
                    pass
        threading.Thread(target=drain, daemon=True, name="peaks-log-writer").start()
    try:
        _outq.put_nowait(line)
    except Exception:  # noqa: BLE001 — full: drop the line rather than wait
        pass


def _trim(path: Path) -> None:
    """Keep crash.log to its last KEEP_LINES lines."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return
    if len(lines) > KEEP_LINES:
        path.write_text("\n".join(lines[-KEEP_LINES:]) + "\n")


def previous_run_report(path: Path) -> dict | None:
    """If the log's last run didn't end with the clean-exit marker, describe
    how it ended: when, the last heartbeats, and any native crash trace."""
    try:
        lines = [ln for ln in path.read_text(errors="replace").splitlines() if ln.strip()]
    except OSError:
        return None
    if not lines or lines[-1].split(" ", 1)[-1].startswith(CLEAN):
        return None
    starts = [i for i, ln in enumerate(lines) if "[start]" in ln]
    run = lines[starts[-1]:] if starts else lines
    health = [ln for ln in run if "[health]" in ln]
    trace_at = next((i for i, ln in enumerate(run) if "Fatal Python error" in ln), None)
    trace = "\n".join(run[trace_at:trace_at + 60]) if trace_at is not None else ""
    last = health[-1] if health else run[-1]
    return {"abrupt": True, "ended_after": last[:19], "started": run[0][:19],
            "last_health": health[-20:], "trace": trace,
            "kind": "native crash (see trace)" if trace else "killed without a trace (OOM or external kill likely)"}


def enable(log_dir: Path) -> dict | None:
    """Start forensics once per process. Returns the previous run's report."""
    if _state["fh"] is not None:
        return _state["report"]
    path = Path(log_dir) / "crash.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        report = previous_run_report(path) if path.exists() else None
        _trim(path)
        fh = open(path, "a", buffering=1, encoding="utf-8")  # noqa: SIM115 — lives for the process
    except OSError:
        return None
    _state.update(fh=fh, path=path, report=report)
    faulthandler.enable(file=fh, all_threads=True)
    try:
        from importlib.metadata import version
        ver = version("peaks")
    except Exception:  # noqa: BLE001
        ver = "?"
    _write(f"{_stamp()} [start] peaks {ver} pid={os.getpid()} — crash traces + health → {path}")
    if report:
        _write(f"{_stamp()} [previous-run] ended abruptly after {report['ended_after']} — {report['kind']}")
        if report["last_health"]:
            _write(f"{_stamp()} [previous-run] last health: {report['last_health'][-1]}")
    return report


def mark_clean_exit() -> None:
    _write(f"{_stamp()} {CLEAN}", echo=False)


def note_request(path: str) -> None:
    _state["routes"][path] += 1


SLOW_SEC = 3.0


def note_duration(method: str, path: str, secs: float, route: str | None = None,
                  stash: float = 0.0, stash_calls: int = 0) -> None:
    """Log any request slower than SLOW_SEC — so 'the board hangs for 20 s'
    shows up in docker logs / crash.log as the exact route and time, and how much
    of it was waiting on Stash — and keep the last few hundred timings per route
    for the Speed panel."""
    if secs >= SLOW_SEC:
        part = f" (Stash {stash:.1f}s over {stash_calls} call{'s' if stash_calls != 1 else ''})" if stash_calls else ""
        _write_later(f"{_stamp()} [slow] {secs:.1f}s {method} {path}{part}")
    key = f"{method} {route or path}"
    with _tlock:
        q = _timings.get(key)
        if q is None:
            q = _timings[key] = deque(maxlen=TIMING_KEEP)
        q.append((time.time(), secs, stash))


TIMING_KEEP = 200
_timings: dict = {}


def perf_summary(since: float | None = None) -> list[dict]:
    """Per route: count, median, 95th percentile, max and the last time (ms),
    slowest first — over the kept timings (newer than `since`, if given)."""
    with _tlock:
        items = [(k, [x for x in q if since is None or x[0] >= since]) for k, q in _timings.items()]
    out = []
    for k, xs in items:
        if not xs:
            continue
        ds = [x[1] for x in xs]
        s = sorted(ds)
        pct = lambda f: s[min(len(s) - 1, int(f * len(s)))]   # noqa: E731
        total = sum(ds)
        waited = sum(x[2] if len(x) > 2 else 0.0 for x in xs)
        out.append({"route": k, "n": len(s), "p50_ms": round(pct(0.5) * 1000), "p95_ms": round(pct(0.95) * 1000),
                    "max_ms": round(s[-1] * 1000), "last_ms": round(ds[-1] * 1000),
                    "stash_share": round(waited / total, 2) if total > 0 and waited > 0 else 0.0})
    return sorted(out, key=lambda r: -r["p95_ms"])


class busy:
    """`with forensics.busy("tier-train"):` — heavy in-process work (not a
    job) that the heartbeat should name, so a crash log shows what ran."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        with _tlock:
            _state["busy"][self.name] += 1
        return self

    def __exit__(self, *exc):
        with _tlock:
            _state["busy"][self.name] -= 1
            if _state["busy"][self.name] <= 0:
                del _state["busy"][self.name]
        return False


# --- the heartbeat -------------------------------------------------------------------

def _descendants(pid: int) -> list[tuple[int, str]]:
    """(pid, command name) of every descendant process, from /proc."""
    parent: dict[int, int] = {}
    name: dict[int, str] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                stat = f.read()
        except OSError:
            continue
        m = re.match(r"(\d+) \((.*)\) \S (\d+)", stat)
        if m:
            parent[int(m.group(1))] = int(m.group(3))
            name[int(m.group(1))] = m.group(2)
    out, frontier = [], [pid]
    while frontier:
        p = frontier.pop()
        for c, pp in parent.items():
            if pp == p:
                out.append((c, name.get(c, "?")))
                frontier.append(c)
    return out


def _gpu() -> str | None:
    if not _state["gpu"]:
        return None
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.decoder",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4)
        used, total, dec = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        return f"gpu={float(used) / 1024:.1f}/{float(total) / 1024:.0f}G dec={dec}%"
    except FileNotFoundError:
        _state["gpu"] = False            # no nvidia-smi here: stop asking
        return None
    except Exception:  # noqa: BLE001
        return "gpu=?"


def set_index_probe(fn) -> None:
    """The service's `index_health` — the health line shows the index state."""
    _state["index"] = fn


def set_gpu_lease(lease) -> None:
    """The GPU lease (peaks.gpu) — the health line says who holds the card."""
    _state["lease"] = lease


def health_line(jobs=None) -> str:
    from . import memwatch

    rss = memwatch.rss_bytes()
    limit = memwatch.soft_limit_bytes()
    kids = _descendants(os.getpid())
    ffmpeg = sum(1 for _, n in kids if "ffmpeg" in n or "ffprobe" in n)
    parts = [f"rss={rss / 1073741824:.1f}G" + (f"/{limit / 1073741824:.1f}G limit" if limit else ""),
             f"ffmpeg={ffmpeg}", f"children={len(kids)}", f"threads={threading.active_count()}"]
    g = _gpu()
    if g:
        parts.append(g)
    lease = _state.get("lease")
    if lease is not None:
        try:
            h = lease.holder()
            res = lease.residents()
            if h or res:
                parts.append("lease=" + (h["kind"] if h else "-") + (f"+{','.join(res)}" if res else ""))
        except Exception:  # noqa: BLE001
            pass
    if jobs is not None:
        running = sorted({j.kind for j in jobs.list() if j.status == "running"})
        parts.append("jobs=" + (",".join(running) or "-"))
    probe = _state.get("index")
    if probe:
        try:
            parts.append("index=" + probe())
        except Exception:  # noqa: BLE001
            pass
    work = sorted(k for k, n in _state["busy"].items() if n > 0)
    if work:
        parts.append("work=" + ",".join(work))
    routes, _state["routes"] = _state["routes"], Counter()
    if routes:
        parts.append("req=" + ",".join(f"{r}×{n}" for r, n in routes.most_common(3)))
    return f"{_stamp()} [health] " + " · ".join(parts)


def start_heartbeat(jobs=None, every: float = 30.0) -> threading.Event:
    stop = threading.Event()

    def _loop():
        beats = 0
        while not stop.wait(every):
            try:
                _write(health_line(jobs))
                beats += 1
                if beats % 200 == 0 and _state["path"]:
                    with _state["lock"]:
                        _trim(_state["path"])
            except Exception:  # noqa: BLE001 — a watchdog must never crash the app
                pass

    threading.Thread(target=_loop, daemon=True, name="peaks-health").start()
    return stop


def report() -> dict | None:
    return _state["report"]


def log_path() -> Path | None:
    return _state["path"]


# --- freeze watchdog: when Peaks stops answering, write down where every thread is ---
# The web server answers everything from one event loop and runs ordinary requests in a
# pool of workers. A loop that stops ticking, or a pool that stays full, means pages
# hang; then every thread's stack goes to a hang report beside crash.log (and a line in
# crash.log), so after the restart it can be read on the Speed panel / downloaded.

_hang: dict = {"beat": time.monotonic(), "limiter": None, "full_since": None, "last_dump": 0.0, "dir": None}
HANG_LOOP_SEC = 10.0          # the event loop hasn't ticked for this long
HANG_POOL_SEC = 20.0          # every worker busy for this long
HANG_KEEP = 5


HANG_HARD_SEC = 30.0          # past this, the low-level dump (works even if Python itself is stuck)


def loop_beat() -> None:
    _hang["beat"] = time.monotonic()
    fh = _state.get("fh")
    if fh is not None:
        try:   # re-armed every beat: fires only if the loop stops beating for HANG_HARD_SEC
            faulthandler.dump_traceback_later(HANG_HARD_SEC, repeat=False, file=fh, exit=False)
        except (OSError, ValueError, RuntimeError):
            pass


def watch_pool(limiter) -> None:
    _hang["limiter"] = limiter


def hang_dir() -> Path | None:
    p = _state.get("path")
    return (Path(p).parent / "hangs") if p else None


def _dump(reason: str) -> str | None:
    import traceback

    d = hang_dir()
    if d is None:
        return None
    lines = [f"{_stamp()} Peaks stopped answering: {reason}", ""]
    lim = _hang.get("limiter")
    if lim is not None:
        try:
            lines.append(f"request workers: {int(lim.borrowed_tokens)} of {int(lim.total_tokens)} busy")
        except Exception:  # noqa: BLE001
            pass
    names = {t.ident: t.name for t in threading.enumerate()}
    for ident, frame in sys._current_frames().items():
        lines += ["", f"--- thread {names.get(ident, ident)} ---"]
        lines += [l.rstrip() for l in traceback.format_stack(frame)]
    try:
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"hang-{time.strftime('%Y%m%d-%H%M%S')}.txt"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        for old in sorted(d.glob("hang-*.txt"))[:-HANG_KEEP]:
            old.unlink(missing_ok=True)
    except OSError:
        return None
    _write(f"{_stamp()} [hang] {reason} — every thread's stack saved to {p.name} (in {d})")
    for line in compact_stacks():                 # …and the gist in crash.log itself, the file
        _write(f"  {line}", echo=False)           # that's always there to send
    return p.name


def compact_stacks(limit: int = 120) -> list[str]:
    """Every thread's stack, short: only Peaks' own frames (plus where it's waiting),
    threads with the same stack counted together, the most common first."""
    import traceback
    from collections import Counter as _C

    names = {t.ident: t.name for t in threading.enumerate()}
    groups: _C = _C()
    who: dict = {}
    for ident, frame in sys._current_frames().items():
        fs = traceback.extract_stack(frame)
        mine = [f for f in fs if "/peaks/" in f.filename.replace("\\", "/")]
        keep = (mine[-6:] + ([fs[-1]] if fs and (not mine or fs[-1] is not mine[-1]) else [])) if fs else []
        key = tuple(f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno} {f.name}" for f in keep)
        groups[key] += 1
        who.setdefault(key, names.get(ident, str(ident)))
    out: list[str] = []
    for key, n in groups.most_common():
        out.append(f"×{n} thread{'s' if n > 1 else ''} (e.g. {who[key]}):")
        out += [f"    {k}" for k in key]
        if len(out) >= limit:
            out.append("…")
            break
    return out


def check_hang(now: float | None = None) -> str | None:
    """One look (the watchdog thread calls this every 2 s). Returns the report's name if
    it wrote one. At most one report per two minutes."""
    now = time.monotonic() if now is None else now
    reason = None
    if now - _hang["beat"] > HANG_LOOP_SEC:
        reason = f"the event loop hasn't moved for {now - _hang['beat']:.0f} s (every page waits on it)"
    lim = _hang.get("limiter")
    if lim is not None:
        try:
            full = lim.borrowed_tokens >= lim.total_tokens
        except Exception:  # noqa: BLE001
            full = False
        if full:
            _hang["full_since"] = _hang["full_since"] or now
            if now - _hang["full_since"] > HANG_POOL_SEC and reason is None:
                reason = f"every request worker has been busy for {now - _hang['full_since']:.0f} s"
        else:
            _hang["full_since"] = None
    if reason is None or now - _hang["last_dump"] < 120:
        return None
    _hang["last_dump"] = now
    return _dump(reason)


def start_hang_watch() -> None:
    if _hang.get("thread"):
        return

    def run():
        while True:
            time.sleep(2.0)
            try:
                check_hang()
            except Exception:  # noqa: BLE001 — a watchdog never dies
                pass
    t = threading.Thread(target=run, daemon=True, name="peaks-hang-watch")
    _hang["thread"] = t
    t.start()


def hang_reports() -> list[dict]:
    d = hang_dir()
    if d is None or not d.exists():
        return []
    out = []
    for p in sorted(d.glob("hang-*.txt"), reverse=True):
        try:
            first = p.read_text(encoding="utf-8").splitlines()[0]
        except (OSError, IndexError):
            first = ""
        out.append({"name": p.name, "at": p.stat().st_mtime, "what": first})
    return out
