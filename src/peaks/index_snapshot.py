"""A saved copy of the built search index, so (re)loading it takes seconds.

Building the index from the cache means opening every per-scene `.npz` (twice:
count, then load) and converting float16 → float32 → bfloat16 — about a minute
for a 2 s-sampled library, paid at every start and every time an ingest frees
memory for Stash. Almost nothing changes between two loads, so after a build
the finished matrix is written once as:

    <cache>/_index/<model>/matrix-<gen>.npy   rows in their final dtype
    <cache>/_index/<model>/times-<gen>.npy
    <cache>/_index/<model>/manifest.json      per scene: file size + mtime, row range,
                                              scene id, path; dtype, dim, generation

Loading compares the scene files' size+mtime with the manifest:
- nothing changed → the matrix is memory-mapped: usable at once, and after an
  ingest freed memory the pages are usually still in the OS file cache;
- a few scenes added / changed / removed → only those files are read, and their
  rows are added at the end of the matrix file (`grow`). The rows of a scene that's
  gone stay behind, unused: `Rows` skips them. Once GAPS of the file is unused it's
  written anew;
- no snapshot / dtype or dim mismatch / anything odd → None (full build).

Files carry a generation number so a rewrite never overwrites a matrix that's
still mapped, and rows that a manifest counts are never changed; the manifest is
written last (it's the commit marker) and older generations are removed afterwards.
A file that has grown has no "total" in its manifest: a Peaks from before that
builds its own rather than misread it. PEAKS_INDEX_SNAPSHOT=0 turns it all off.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def enabled() -> bool:
    return os.environ.get("PEAKS_INDEX_SNAPSHOT", "1").strip().lower() not in ("0", "false", "no", "off")


def snap_dir(cache, model: str) -> Path:
    return Path(cache.root) / "_index" / model


def _lock(d: Path) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(str(d), threading.Lock())


def file_stats(cache, model: str, keys: list[str]) -> dict[str, list[int]]:
    """{key: [size, mtime_ns]} for the scene files that exist."""
    out = {}
    for k in keys:
        try:
            st = os.stat(cache._file(k, model))
        except OSError:
            continue
        out[k] = [int(st.st_size), int(st.st_mtime_ns)]
    return out


class Rows:
    """The rows of a mapped matrix that are in use, as if the others weren't there: `runs`
    are the stretches of the file that count, in order. Reads like an array; never written."""

    ndim = 2

    def __init__(self, matrix, runs: list[tuple[int, int]]):
        self._m, self._mmap = matrix, getattr(matrix, "_mmap", None)
        a, b = np.array(runs, np.int64).reshape(-1, 2).T
        self._to = np.cumsum(b - a)                    # where each stretch ends, among the rows in use…
        self._by = a - (self._to - (b - a))            # …and how far on it is in the file
        self.shape, self.dtype, self.itemsize = (int(self._to[-1]), matrix.shape[1]), matrix.dtype, matrix.itemsize

    def __len__(self) -> int:
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self[:], dtype=dtype)

    def __getitem__(self, at):
        if isinstance(at, slice):
            a, b, step = at.indices(len(self))
            if step != 1:
                return self[np.arange(a, b, step)]
            if b <= a:
                return self._m[:0]
            i, j = np.searchsorted(self._to, (a, b - 1), "right")
            if i == j:
                return self._m[a + self._by[i]:b + self._by[i]]
            ends = np.minimum(self._to[i:j + 1], b)
            return np.concatenate([self._m[x + o:y + o] for x, y, o in zip(np.r_[a, ends[:-1]], ends, self._by[i:j + 1])])
        at = np.asarray(at)
        if at.dtype == bool:
            if at.shape != (len(self),):
                raise IndexError("one yes or no a row")
            at = np.flatnonzero(at)
        elif at.size and (int(at.min()) < -len(self) or int(at.max()) >= len(self)):
            raise IndexError("no such row")
        at = np.where(at < 0, at + len(self), at).astype(np.int64)
        return self._m[at + self._by[np.searchsorted(self._to, at, "right")]]


def in_use(matrix, spans: list[tuple[int, int]]):
    """(just these rows of the file, where each span is then). `spans`: in the file's order, apart."""
    runs, at, pos = [], [], 0
    for a, b in spans:
        if runs and runs[-1][1] == a:
            runs[-1] = (runs[-1][0], b)
        else:
            runs.append((a, b))
        at.append((pos, pos + b - a))
        pos += b - a
    if len(runs) <= 1:                                  # no gaps: the map itself
        a, b = runs[0] if runs else (0, 0)
        return matrix[a:b], at
    return Rows(matrix, runs), at


def _map(path: Path, rows: int | None = None):
    """The matrix file, mapped: its first `rows` rows, which may be more than its header says."""
    with open(path, "rb") as fh:
        version = np.lib.format.read_magic(fh)
        shape, _, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(fh)
        offset = fh.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(shape[0] if rows is None else rows, shape[1]))


def read(cache, model: str) -> dict | None:
    """The saved snapshot (matrix memory-mapped), or None. Its times, and the rows in its
    manifest, go by the file: in one that has grown, not all of them are in use."""
    d = snap_dir(cache, model)
    try:
        man = json.loads((d / "manifest.json").read_text())
        gen, filled = man["gen"], man.get("filled")
        if isinstance(filled, int):
            matrix, times = _map(d / f"matrix-{man['matrix']}.npy", filled), np.load(d / f"times-{gen}.npy")
            if times.shape[0] != filled or any(b > filled for _, b in (x["rows"] for x in man["scenes"].values())):
                return None
            return {"man": man, "matrix": matrix, "times": times}
        try:
            matrix = np.load(d / f"matrix-{gen}.npy", mmap_mode="r")
        except (ValueError, OSError):          # a filesystem without mmap: read it whole
            matrix = np.load(d / f"matrix-{gen}.npy")
        times = np.load(d / f"times-{gen}.npy")
    except (OSError, ValueError, KeyError, TypeError):
        return None
    total = man.get("total")
    if not isinstance(total, int) or matrix.shape[0] < total or times.shape[0] != total:
        return None
    if matrix.shape[0] > total:                # built a little big (the library shrank mid-build)
        matrix = matrix[:total]
    return {"man": man, "matrix": matrix, "times": times}


_FLUSH_EVERY = 256 << 20


def _save_flushed(path: Path, arr: np.ndarray) -> None:
    """np.save, in chunks that are forced to disk and dropped from the page
    cache as they go: a ~10 GB snapshot never sits in memory unwritten, where
    it would count against the container's limit."""
    arr = np.ascontiguousarray(arr)
    flat = arr.reshape(-1).view(np.uint8) if arr.size else np.empty(0, np.uint8)
    with open(path, "wb") as fh:
        np.lib.format.write_array_header_1_0(fh, np.lib.format.header_data_from_array_1_0(arr))
        fd = fh.fileno()
        start = fh.tell()
        for off in range(0, flat.size, _FLUSH_EVERY):
            fh.write(memoryview(flat[off:off + _FLUSH_EVERY]))
            fh.flush()
            os.fsync(fd)
            if hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        assert fh.tell() == start + flat.size


def _commit(d: Path, man: dict) -> None:
    """Readers go by this manifest from here on; the files it doesn't use are removed (a
    mapped one stays valid)."""
    tmp = d / "manifest.json.tmp"
    with open(tmp, "w") as fh:
        fh.write(json.dumps(man))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, d / "manifest.json")
    keep = {f"matrix-{man.get('matrix', man['gen'])}.npy", f"times-{man['gen']}.npy"}
    for f in d.iterdir():
        if f.suffix in (".npy", ".tmp") and f.name not in keep:
            try:
                f.unlink()
            except OSError:
                pass


GAPS = 0.10                 # this share of the file unused: it's written anew


def tidy_due(s: dict, old: list) -> bool:
    """Is so much of the file unused that it's time to write it anew, and is there room to?"""
    import shutil

    filled, live = s["matrix"].shape[0], sum(b - a for _, a, b in old)
    if filled - live <= GAPS * filled:
        return False
    try:
        return shutil.disk_usage(Path(s["matrix"].filename).parent).free > 1.1 * live * s["matrix"].shape[1] * s["matrix"].itemsize
    except (OSError, TypeError):
        return True


def grow(cache, model: str, s: dict, old: list, fresh, stats: dict[str, list[int]], bf16_for) -> dict | None:
    """Bring the snapshot `s` (as `read`) up to date without writing what it has again: the
    scenes `old` ([(key, a, b)], by row) stay, and those of `fresh` ((key, times, rows as they're
    stored, meta), one at a time) are added at the end. → {"matrix", "times", "order": [(key, a, b,
    meta)], "missed": how many of `fresh` there was no room for on the disk}, rows by the file.

    None where it can't: another build saved meanwhile (`s` isn't the latest any more), a scene
    of another shape, the number format has to change, or what's written doesn't read back."""
    man, d, was = s["man"], snap_dir(cache, model), s["matrix"]
    name, filled, dim, row_bytes = Path(was.filename), was.shape[0], was.shape[1], was.shape[1] * was.itemsize
    with _lock(d):
        try:
            if json.loads((d / "manifest.json").read_text())["gen"] != man["gen"]:
                return None
        except (OSError, ValueError, KeyError):
            return None
        new, times, see, pos, missed, ok = [], [s["times"][:filled]], [], filled, 0, False
        fd = os.open(name, os.O_RDWR | getattr(os, "O_BINARY", 0))
        size, since = os.fstat(fd).st_size, 0
        try:
            for key, tt, rows, meta in fresh:
                if missed:
                    missed += 1
                    continue
                if rows.shape[1] != dim or rows.dtype != was.dtype:
                    return None
                n = rows.shape[0]
                try:                                # (whatever's past the rows that count is a leftover)
                    left, at = memoryview(np.ascontiguousarray(rows)).cast("B"), was.offset + pos * row_bytes
                    while left:
                        put = os.pwrite(fd, left, at)
                        left, at = left[put:], at + put
                    since += n * row_bytes
                    if since >= _FLUSH_EVERY:
                        os.fsync(fd)
                        since = 0
                except OSError:                     # no room: go on with what fits
                    missed += 1
                    continue
                see += [(pos, rows[0].copy()), (pos + n - 1, rows[-1].copy())]
                new.append((key, pos, pos + n, meta))
                times.append(np.asarray(tt, np.float32))
                pos += n
            live = sum(b - a for _, a, b, *_ in [*old, *new])
            if not live or bf16_for(live) != man["bf16"]:
                return None
            try:
                os.fsync(fd)
            except OSError:                         # …nothing did, for all we know
                missed, new, times, see, pos = missed + len(new), [], times[:1], [], filled
            matrix = _map(name, pos)
            if any(not np.array_equal(matrix[i], x) for i, x in see):
                return None
            times = np.concatenate(times)
            order = [(k, a, b, man["scenes"][k]) for k, a, b in old] + new
            out = {"matrix": matrix, "times": times, "order": order, "missed": missed}
            if missed and not new:                  # nothing to add: as it was, less what's gone
                return out
            gen = max(int(time.time() * 1000), int(man["gen"], 16) + 1)
            tt = d / f"times-{gen:x}.npy.tmp"
            try:
                _save_flushed(tt, times)
                os.replace(tt, d / f"times-{gen:x}.npy")
                _commit(d, {"gen": f"{gen:x}", "matrix": man.get("matrix", man["gen"]), "model": model, "filled": pos,
                            "live": live, "dim": dim, "bf16": man["bf16"], "written": time.time(),
                            "scenes": {k: {"st": stats[k], "rows": [int(a), int(b)], "scene_id": m.get("scene_id"), "path": m.get("path")}
                                       for k, a, b, m in order}})
            except OSError:                         # it isn't kept: then those rows mustn't be in use, or the next build writes over them
                for f in (tt, d / f"times-{gen:x}.npy"):
                    f.unlink(missing_ok=True)
                keep = len(old)
                return {"matrix": _map(name, filled), "times": times[:filled], "order": order[:keep], "missed": missed + len(new)}
            ok = True
            return out
        finally:
            if not ok:
                try:
                    os.ftruncate(fd, size)
                except OSError:
                    pass
            os.close(fd)


def write(index, cache, model: str, stats: dict[str, list[int]]) -> bool:
    """Save `index` (a built SearchIndex) as the snapshot. Safe to call from a
    background thread; a concurrent write for the same model is skipped."""
    d = snap_dir(cache, model)
    lk = _lock(d)
    if not lk.acquire(blocking=False):
        return False
    try:
        d.mkdir(parents=True, exist_ok=True)
        gen = f"{int(time.time() * 1000):x}"
        scenes = {}
        for key, (a, b) in index._key_rows.items():
            if key not in stats:
                continue
            m = index.key_meta.get(key) or {}
            scenes[key] = {"st": stats[key], "rows": [int(a), int(b)],
                           "scene_id": m.get("scene_id"), "path": m.get("path")}
        man = {"gen": gen, "model": model, "total": int(index.size), "dim": int(index.dim),
               "bf16": bool(index._bf16), "scenes": scenes, "written": time.time()}
        for name, arr in (("matrix", index.matrix), ("times", index.times)):
            tmp = d / f"{name}-{gen}.npy.tmp"
            _save_flushed(tmp, np.asarray(arr))
            os.replace(tmp, d / f"{name}-{gen}.npy")
        _commit(d, man)
        return True
    except Exception:  # noqa: BLE001 — a snapshot is an optimisation, never an error
        return False
    finally:
        lk.release()


def _drop_pages(arr) -> None:
    """Write a writable map's dirty pages to disk and let them go from memory
    (they're re-read from the file when touched)."""
    import mmap

    try:
        arr.flush()
    except (AttributeError, OSError, ValueError):
        pass
    mm = getattr(arr, "_mmap", None)
    if mm is not None and hasattr(mm, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
        try:
            mm.madvise(mmap.MADV_DONTNEED)
        except (OSError, ValueError):
            pass


class Writer:
    """Builds the index matrix straight into its snapshot file on disk (the
    cache SSD), so a build or a patch never holds the matrix in process memory:
    rows are written through a map, flushed and dropped as they go, and the
    finished file is then mapped read-only — the kernel keeps its pages cached
    while RAM is free and drops them when it isn't.

    `Writer.open(...)` returns None where that isn't possible (snapshots off, a
    filesystem without mmap); callers then build in memory as before."""

    def __init__(self, d: Path, total: int, dim: int, bf16: bool):
        self.d, self.bf16 = d, bf16
        self.lock = _lock(d)
        self.lock.acquire()
        try:
            self.gen = f"{int(time.time() * 1000):x}"
            self.tmp = d / f"matrix-{self.gen}.npy.tmp"
            self.matrix = np.lib.format.open_memmap(self.tmp, mode="w+", dtype=np.uint16 if bf16 else np.float32,
                                                    shape=(max(1, int(total)), int(dim)))
        except BaseException:
            self.lock.release()
            raise
        self.since = 0
        self.closed = False

    @classmethod
    def open(cls, cache, model: str, total: int, dim: int, bf16: bool) -> "Writer | None":
        if not enabled() or total <= 0 or dim <= 0:
            return None
        d = snap_dir(cache, model)
        try:
            d.mkdir(parents=True, exist_ok=True)
            return cls(d, total, dim, bf16)
        except (OSError, ValueError):
            return None

    def wrote(self, nbytes: int) -> None:
        self.since += int(nbytes)
        if self.since >= _FLUSH_EVERY:
            _drop_pages(self.matrix)
            self.since = 0

    def commit(self, index, stats: dict[str, list[int]], used: int):
        """Finish: times + manifest written, older generations removed; returns
        the matrix mapped read-only (`used` rows)."""
        try:
            _drop_pages(self.matrix)
            del self.matrix
            name = self.d / f"matrix-{self.gen}.npy"
            os.replace(self.tmp, name)
            tt = self.d / f"times-{self.gen}.npy.tmp"
            _save_flushed(tt, np.asarray(index.times[:used], dtype=np.float32))
            os.replace(tt, self.d / f"times-{self.gen}.npy")
            scenes = {}
            for key, (a, b) in index._key_rows.items():
                if key not in stats:
                    continue
                m = index.key_meta.get(key) or {}
                scenes[key] = {"st": stats[key], "rows": [int(a), int(b)],
                               "scene_id": m.get("scene_id"), "path": m.get("path")}
            man = {"gen": self.gen, "model": self.d.name, "total": int(used), "dim": int(index.dim),
                   "bf16": bool(self.bf16), "scenes": scenes, "written": time.time()}
            _commit(self.d, man)
            mapped = np.load(name, mmap_mode="r")
            return mapped[:used] if mapped.shape[0] > used else mapped
        finally:
            self.closed = True
            self.lock.release()

    def abort(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            del self.matrix
        except AttributeError:
            pass
        try:
            self.tmp.unlink()
        except OSError:
            pass
        self.lock.release()


def write_behind(index, cache, model: str, stats: dict[str, list[int]]) -> None:
    threading.Thread(target=write, args=(index, cache, model, stats), daemon=True,
                     name="peaks-index-snapshot").start()
