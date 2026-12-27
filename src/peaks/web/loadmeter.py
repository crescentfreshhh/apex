"""The load meter in the corner: how hard the server is working, and on what.

Read only while a Peaks tab is open and visible (the live stream asks), at most once every
few seconds however many tabs there are. Nothing is written, and a reading this server can't
give is simply left out. `read` runs on the event loop, so it still answers when every page
request is waiting its turn: it only opens small /proc and cgroup files."""

from __future__ import annotations

import os
import shutil
import threading
import time
from collections import deque

EVERY = 3.0                    # seconds between readings
GPU_EVERY = 10.0               # the graphics card's: it takes a command
KEEP = 300.0                   # seconds of history
STALE = 15.0                   # nobody looked for this long: start over
SMOOTH = 3                     # readings the processor's figure is averaged over
PAGES_OVER = 60.0              # seconds of page requests "right now" goes by
UP, DOWN = 10.0, 20.0          # how long it has to stay higher, or lower, before the word changes
LATE = 1.0                     # seconds the event loop may be late: over that, everything waits
LEVELS = ("calm", "busy", "maxed")
AT = {"cpu": (70, 92), "mem": (80, 90), "gpu": (90, None)}      # % that make it busy, maxed. The card is meant to run flat out


def rank(key: str, pct: float) -> int:
    busy, maxed = AT[key]
    return 2 if maxed is not None and pct > maxed else 1 if pct > busy else 0


def strain(d: dict) -> tuple[int, str | None, float]:
    """(how bad 0…2, which part, its %) of the part under the most strain."""
    if d.get("waiting") or (d.get("late") or 0) >= LATE:
        return 2, "pages", 100
    got = [(rank(k, d[k]), d[k], k) for k in AT if d.get(k) is not None]
    if not got:
        return 0, None, 0
    r, pct, k = max(got)
    return r, k, pct


class Level:
    """The word shown. Up to where the readings stayed for the last 10 seconds, down to where they
    stayed for the last 20, so it doesn't flicker."""

    def __init__(self):
        self.now = None
        self.seen: list[tuple[float, int]] = []

    def step(self, r: int, t: float) -> int:
        self.seen.append((t, r))
        if self.now is None:
            self.now = r
        for secs, far, up in ((UP, min, True), (DOWN, max, False)):
            old = [i for i, (at, _) in enumerate(self.seen) if at <= t - secs]
            if old:                                    # it goes back far enough to tell
                to = far(x for _, x in self.seen[old[-1]:])
                if (to > self.now) if up else (to < self.now):
                    self.now = to
                if not up:
                    del self.seen[:old[-1]]
        return self.now


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def server_ticks() -> tuple[int, int, int] | None:
    """(all, not busy, waiting on a disk) of the whole server's processor, since it started."""
    try:
        x = [int(v) for v in _read("/proc/stat").split("\n", 1)[0].split()[1:9]]
        return sum(x), x[3] + x[4], x[4]
    except (AttributeError, ValueError, IndexError):
        return None


def own_seconds() -> float:
    """Processor seconds used by Peaks and what it runs (its container; else this process)."""
    for line in (_read("/sys/fs/cgroup/cpu.stat") or "").splitlines():
        k, _, v = line.partition(" ")
        if k == "usage_usec" and v.isdigit():
            return int(v) / 1e6
    v = (_read("/sys/fs/cgroup/cpuacct/cpuacct.usage") or "").strip()
    return int(v) / 1e9 if v.isdigit() else sum(os.times()[:4])


def pages(since: float) -> dict | None:
    """How page requests went since then: how many, the middle one and the slow end (ms)."""
    from . import forensics

    xs = []
    with forensics._tlock:
        for q in forensics._timings.values():
            for t, secs, *_ in reversed(q):         # newest first
                if t < since:
                    break
                xs.append(secs)
    if not xs:
        return None
    xs.sort()
    return {"n": len(xs), "mid_ms": round(xs[len(xs) // 2] * 1000), "slow_ms": round(xs[min(len(xs) - 1, int(.95 * len(xs)))] * 1000)}


class LoadMeter:
    def __init__(self):
        self._late = 0.0
        self._gpu_busy = False
        self._smi = None
        self._reset()

    def _reset(self) -> None:
        self.last, self.at, self.was = None, 0.0, None
        self.history: deque = deque(maxlen=int(KEEP / EVERY))
        self.raws: deque = deque(maxlen=SMOOTH)
        self.level = Level()
        self.gpu, self.gpu_at = None, 0.0

    def late(self, secs: float) -> None:
        """The event loop's heartbeat came this much late."""
        self._late = max(self._late, secs)

    def read(self, waiting: int = 0) -> dict | None:
        """The latest reading, taken now if the last is a few seconds old. None before there's one."""
        t = time.monotonic()
        if self.at and t - self.at < EVERY:
            return self.last
        if t - self.at > STALE:
            self._reset()
            self._late = 0.0
        self.at = t
        self._ask_gpu(t)
        now, cores = (server_ticks(), own_seconds(), t), os.cpu_count() or 1
        was, self.was = self.was, now
        if was is None:                             # a share of time takes two looks
            return None
        self.last = d = self._figures(was, now, cores, int(waiting))
        r, on, pct = strain(d)
        d["level"], d["on"], d["pct"] = LEVELS[self.level.step(r, t)], on, round(pct)
        self.history.append({"at": d["at"], **{k: d[k] for k in ("cpu", "mem", "gpu") if k in d}, "level": d["level"]})
        return d

    def _figures(self, was, now, cores: int, waiting: int) -> dict:
        from . import memwatch

        d: dict = {"at": round(time.time(), 1), "waiting": waiting, "late": round(self._late, 1)}
        self._late = 0.0
        d["cpu_own"] = round(min(100.0, max(0.0, 100 * (now[1] - was[1]) / ((now[2] - was[2]) * cores))))
        if was[0] and now[0] and now[0][0] > was[0][0]:
            total = now[0][0] - was[0][0]
            raw = min(100.0, max(0.0, 100 * (1 - (now[0][1] - was[0][1]) / total)))
            self.raws.append(raw)
            d["cpu"] = round(sum(self.raws) / len(self.raws))
            d["disk"] = round(min(100.0, max(0.0, 100 * (now[0][2] - was[0][2]) / total)))
        limit = memwatch.soft_limit_bytes()
        used = memwatch.rss_bytes()
        if used:
            d["mem_gb"] = round(used / 2**30, 1)
            if limit:
                d["mem"], d["mem_of"] = round(100 * used / limit), round(limit / 2**30, 1)
        if self.gpu:
            d["gpu"] = self.gpu["util"]
            d["gpu_gb"] = round(self.gpu["mem_mb"] / 1024, 1)
            if self.gpu.get("total_mb"):
                d["gpu_of"] = round(self.gpu["total_mb"] / 1024, 1)
        if p := pages(time.time() - PAGES_OVER):
            d["pages"] = p
        return d

    def _ask_gpu(self, t: float) -> None:
        """In its own thread: the command can take a second, and nothing waits for it."""
        if self._smi is None:
            self._smi = bool(shutil.which("nvidia-smi"))
        if not self._smi or self._gpu_busy or (self.gpu_at and t - self.gpu_at < GPU_EVERY):
            return
        self._gpu_busy, self.gpu_at = True, t

        def run():
            from .floor import gpu_load

            try:
                self.gpu = gpu_load()
            finally:
                self._gpu_busy = False
        threading.Thread(target=run, daemon=True, name="peaks-load-gpu").start()


METER = LoadMeter()
