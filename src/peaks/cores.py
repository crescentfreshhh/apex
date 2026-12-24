"""The CPU cores, shared: big sums over the library split into blocks and spread out.

numpy's own threads stay off in the image (OPENBLAS_NUM_THREADS=1): their pool running
beside the web server's threads crashed Peaks while grading. Here Peaks' own threads each do
a whole block with a single-threaded numpy, which lets the others run meanwhile.

One pool for everything, so several jobs at once don't add up to hundreds of threads: every
core the container may use but two. Blocks for a page go ahead of a job's, and while you're
watching, jobs keep to half. (PEAKS_CORES sets how many.)
"""

from __future__ import annotations

import heapq
import itertools
import math
import os
import threading
from collections import deque

FREE = 2                   # left for the web pages and Stash
_JOBS = ("job-", "peaks-")     # how the threads of jobs and background work are called


def allowed() -> int:
    """How many cores this process may use: pinned (CPU pinning), or capped (a CPU limit)."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    try:
        most, per = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if most != "max":
            n = min(n, max(1, math.ceil(int(most) / int(per))))
    except (OSError, ValueError):
        pass
    return max(1, n)


def count() -> int:
    """How many workers there are."""
    try:
        n = int(os.environ.get("PEAKS_CORES") or 0)
    except ValueError:
        n = 0
    return n if n > 0 else max(1, allowed() - FREE)


class _Task:
    __slots__ = ("fn", "x", "done", "out", "err", "dropped")

    def __init__(self, fn, x):
        self.fn, self.x, self.done, self.out, self.err, self.dropped = fn, x, threading.Event(), None, None, False

    def run(self) -> None:
        if not self.dropped:
            try:
                self.out = self.fn(self.x)
            except BaseException as exc:  # noqa: BLE001 — raised again where it was asked for
                self.err = exc
        self.fn = self.x = None
        self.done.set()


class _Pool:
    def __init__(self, n: int):
        self.n, self.line, self.nth, self.cv = n, [], itertools.count(), threading.Condition()
        for i in range(n):
            threading.Thread(target=self._work, daemon=True, name=f"cores-{i}").start()

    def _work(self) -> None:
        while True:
            with self.cv:
                while not self.line:
                    self.cv.wait()
                task = heapq.heappop(self.line)[2]
            task.run()
            del task                                    # its result isn't held while waiting for the next

    def add(self, task: _Task, first: bool) -> None:
        with self.cv:
            heapq.heappush(self.line, (0 if first else 1, next(self.nth), task))
            self.cv.notify()


_pool: _Pool | None = None
_lock = threading.Lock()


def _get(n: int) -> _Pool:
    global _pool
    with _lock:
        if _pool is None or _pool.n != n:              # (another size: only in tests; the old one idles)
            _pool = _Pool(n)
        return _pool


def each(fn, items, most: int = 0):
    """fn(x) for every x, on the workers, handed back in order. At most a few more than
    there are workers are started or waiting to be handed back, so memory stays bounded.
    `most`: use no more workers than this. Stopping early drops what hasn't started."""
    from .sampling import _watching

    n, name = count(), threading.current_thread().name
    if n == 1 or most == 1 or name.startswith("cores-"):       # (a block that splits its own work does it itself: it can't wait for the others)
        for x in items:
            yield fn(x)
        return
    pool, job, line, items = _get(n), name.startswith(_JOBS), deque(), iter(items)
    more = True
    try:
        while more or line:
            wide = max(1, n // 2) if job and _watching() else n
            wide = min(wide, most) if most else wide
            while more and len(line) < wide + min(2, wide):
                try:
                    task = _Task(fn, next(items))
                except StopIteration:
                    more = False
                    break
                line.append(task)
                pool.add(task, first=not job)
            if line:
                task = line.popleft()
                task.done.wait()
                if task.err is not None:
                    raise task.err
                out, task = task.out, None
                yield out
                out = None
    finally:
        for task in line:                              # stopped, or one failed: none is left running behind your back
            task.dropped = True
        for task in line:
            task.done.wait()


def split(n: int, step: int) -> list[slice]:
    return [slice(i, min(n, i + step)) for i in range(0, n, step)]
