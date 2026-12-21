"""The start-up timeline: what Peaks did in its first minutes after the container
started — the warm-up's stages, every job that started or finished, the heavy
jobs the quiet start held back (and when it let them go), and every page that
took a second or more. Kept in memory while it's recording, then saved beside
settings.json (the last few start-ups), for the Speed panel.

Diagnostics only: nothing here decides anything.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

WINDOW = 15 * 60          # seconds recorded after each start
KEEP = 3                  # start-ups kept on disk
MAX_EVENTS = 500
SLOW_REQUEST = 1.0

_lock = threading.Lock()
_state: dict = {"t0": time.time(), "events": [], "saved": False, "dir": None}


def begin(state_dir: Path | None) -> None:
    """The container started (create_app): a fresh timeline."""
    with _lock:
        _state.update(t0=time.time(), events=[], saved=False, dir=Path(state_dir) if state_dir else None)
        old = _state.get("timer")
        if old is not None:
            old.cancel()
        t = threading.Timer(WINDOW + 5, _save_once)       # the window's over: keep it for the Speed panel
        t.daemon = True
        _state["timer"] = t
    t.start()


def since_start() -> float:
    return time.time() - _state["t0"]


def recording() -> bool:
    return since_start() < WINDOW


def note(kind: str, text: str, dur: float | None = None) -> None:
    """One thing that happened: kind is stage / job / hold / release / page."""
    t = since_start()
    if t >= WINDOW:
        _save_once()
        return
    with _lock:
        if len(_state["events"]) < MAX_EVENTS:
            _state["events"].append({"t": round(t, 1), "kind": kind, "text": text,
                                     **({"dur": round(dur, 1)} if dur is not None else {})})


def page(path: str, secs: float) -> None:
    if secs >= SLOW_REQUEST and recording():
        note("page", path, secs)


def current() -> dict:
    with _lock:
        return {"started": _state["t0"], "recording": recording(), "window": WINDOW,
                "events": list(_state["events"])}


def _path() -> Path | None:
    d = _state.get("dir")
    return d / "startup_timeline.json" if d else None


def _save_once() -> None:
    with _lock:
        if _state["saved"]:
            return
        _state["saved"] = True
    save()


def save() -> None:
    p = _path()
    if p is None:
        return
    try:
        old = json.loads(p.read_text())
    except (OSError, ValueError):
        old = []
    cur = current()
    runs = [r for r in old if r.get("started") != cur["started"]] + [{**cur, "recording": False}]
    try:
        from .. import atomic

        atomic.write_json(p, runs[-KEEP:])
    except Exception:  # noqa: BLE001 — diagnostics never get in the way
        pass


def history() -> list[dict]:
    """Earlier start-ups (saved), newest last — the current one is `current()`."""
    p = _path()
    try:
        runs = json.loads(p.read_text()) if p else []
    except (OSError, ValueError):
        runs = []
    return [r for r in runs if r.get("started") != _state["t0"]]
