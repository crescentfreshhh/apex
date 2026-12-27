"""In-memory nearest-neighbour search over the embedding cache.

The cache is a per-scene set of L2-normalized frame vectors. This module
stacks them into one matrix so any query vector (a frame you pick, an uploaded
image, or a CLIP text prompt) can be matched against every moment in the
library by cosine similarity — the engine behind "find more like this" and
text search.

Brute-force numpy is plenty for libraries up to a few million frames (a query
is one matmul, single-digit milliseconds). A faiss backend can slot in later
behind the same interface if the library outgrows RAM.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np

from . import cores
from .cache import EmbeddingCache

import itertools as _it

_GEN = _it.count(1)          # every index build gets its own number (id() can be reused after a rebuild)

# In-RAM storage for the stacked matrix.
#
# A 2s-sampled library is millions of frames: DINOv2-L at ~4M frames is ~16 GB
# as float32 — too much for a 24 GB container once torch/CLIP/etc. are resident.
# Large indexes are therefore stored as **bfloat16** (2 bytes/value, stored as the
# upper 16 bits of each float32 in a uint16 array): half the RAM, and on measured
# data the cosine error is ≤3e-4 with 99.9% top-1000 overlap vs float32.
# bfloat16 (not float16) because numpy widens it to float32 with a cheap
# bit-placement copy (~2.5x faster than numpy's float16 cast on the same box).
# Search on a bf16 index is still slower than a single float32 BLAS matvec
# (conversion-bound), so small indexes stay float32.
#
# PEAKS_INDEX_DTYPE = auto (default) | float32 | bfloat16
#   auto → float32 unless the float32 matrix would exceed PEAKS_INDEX_F32_MAX_MB
#          (default 6144), then bfloat16.
# All math goes through `dot` / `apply` / `rows` / `take` / `vector_at`, which
# hand back float32 in bounded chunks — never touch `matrix` numerically.
_CHUNK = 4096  # rows per float32 working chunk (16 MB at 1024-dim), one for each worker (peaks.cores)
_LITTLE = sys.byteorder == "little"


_RELEASE_EVERY = 512 << 20


def _release_mapped(arr) -> None:
    """Drop a read-only memory-mapped array's resident pages (they're re-read
    from the file if touched again). No-op for an ordinary array."""
    import mmap

    mm = getattr(arr, "_mmap", None)
    if mm is None or not hasattr(mm, "madvise") or not hasattr(mmap, "MADV_DONTNEED"):
        return
    try:
        mm.madvise(mmap.MADV_DONTNEED)
    except (OSError, ValueError):
        pass


def _index_dtype_for(total: int, dim: int) -> str:
    want = os.environ.get("PEAKS_INDEX_DTYPE", "auto").lower()
    if want in ("float32", "f32"):
        return "float32"
    if want in ("bfloat16", "bf16", "float16", "f16", "half"):
        return "bfloat16"
    try:
        cap_mb = float(os.environ.get("PEAKS_INDEX_F32_MAX_MB", "6144"))
    except ValueError:
        cap_mb = 6144.0
    return "bfloat16" if total * dim * 4 > cap_mb * 1024 * 1024 else "float32"


def _f32_to_bf16(a: np.ndarray) -> np.ndarray:
    """float32 → bfloat16 bits (uint16), round-to-nearest-even."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _bf16_into_f32(bits: np.ndarray, buf: np.ndarray) -> np.ndarray:
    """Widen bf16 bits (n, d) into the float32 buffer `buf` (≥ n rows, low halves
    zero) and return the float32 view of the first n rows."""
    n = bits.shape[0]
    b = buf[:n]
    if _LITTLE:   # write each bf16 into the HIGH half of its float32 slot
        b.view(np.uint16).reshape(n, bits.shape[1], 2)[..., 1] = bits
    else:
        b.view(np.uint32)[...] = bits.astype(np.uint32) << 16
    return b


@dataclass
class Hit:
    scene_id: str | None
    key: str
    time: float
    score: float


class SearchIndex:
    def __init__(self, cache: EmbeddingCache, model_name: str):
        self.gen = next(_GEN)
        self.cache = cache
        self.model_name = model_name
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.keys: list[str] = []
        self.scene_ids: list[str | None] = []
        self.times: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._key_rows: dict[str, tuple[int, int]] = {}  # key -> (start, end)
        self.key_meta: dict[str, dict] = {}  # key -> {scene_id, path}
        self._bf16 = False  # storage: bfloat16 bits (uint16) vs float32
        self.scene_st: dict[str, list[int]] = {}   # key -> the frame file's [size, mtime], when known: which scenes changed
        self.missed = 0                      # scenes left out: there was no room on the disk
        self._sid_key: tuple | None = None   # (len(key_meta), {scene_id: key}) — built once, not per call

    @property
    def sid_key(self) -> dict[str, str]:
        """scene_id → cache key, built once per index build (about fifteen call
        sites used to rebuild this 6k-entry dict on every request)."""
        c = self._sid_key
        if c is None or c[0] != len(self.key_meta):
            d: dict[str, str] = {}
            for k, m in self.key_meta.items():
                sid = (m or {}).get("scene_id")
                if sid is not None:
                    d.setdefault(str(sid), k)
            c = self._sid_key = (len(self.key_meta), d)
        return c[1]

    @property
    def size(self) -> int:
        return self.matrix.shape[0]

    @property
    def dim(self) -> int:
        return self.matrix.shape[1] if self.matrix.ndim == 2 else 0

    # --- dtype-safe access ---------------------------------------------------
    # `matrix` is raw storage: float32, or bfloat16 bits in a uint16 array (see
    # module docstring). Never do math on it directly — use these, which always
    # return float32.

    @property
    def storage(self) -> str:
        return "bfloat16" if self._bf16 else "float32"

    def _f32(self, block: np.ndarray) -> np.ndarray:
        if not self._bf16:
            return np.asarray(block, dtype=np.float32)
        buf = np.zeros(block.shape, dtype=np.float32)
        return _bf16_into_f32(block, buf)

    def rows(self, start: int, end: int) -> np.ndarray:
        """float32 rows [start, end) — for per-scene blocks."""
        return self._f32(self.matrix[start:end])

    def take(self, idx) -> np.ndarray:
        """float32 copy of the given row indices."""
        return self._f32(self.matrix[idx])

    def apply(self, fn, chunk: int = _CHUNK) -> np.ndarray:
        """Apply row-wise `fn` to the whole matrix in bounded float32 chunks and
        concatenate the results along axis 0. A float32 index is passed
        as it is (no copy); a bf16 index is widened chunk by chunk into a
        buffer each, so no whole-matrix float32/float64 copy ever exists."""
        n = self.size
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        if n <= 2 * chunk and not self._bf16:
            return np.asarray(fn(self.matrix[:]))

        def one(s: slice):
            if not self._bf16:
                return np.array(fn(self.matrix[s]))
            return np.array(fn(_bf16_into_f32(self.matrix[s], np.zeros((s.stop - s.start, self.dim), dtype=np.float32))))
        # numpy lets other threads run meanwhile, so one query doesn't pin a core for seconds
        return np.concatenate(list(cores.each(one, cores.split(n, chunk), most=1 if n <= 2 * chunk else 0)), axis=0)

    def dot(self, q: np.ndarray) -> np.ndarray:
        """`matrix @ q` as float32 (q: (d,) → (n,), or (d,k) → (n,k))."""
        q = np.asarray(q, dtype=np.float32)
        return self.apply(lambda b: b @ q).astype(np.float32, copy=False)

    def build(self, keys: list[str] | None = None, on_progress=None) -> "SearchIndex":
        """The index for these keys — from the saved snapshot when it's current
        (seconds), patched with just the scenes that changed, or built from the
        cache and then snapshotted (see `index_snapshot`)."""
        from . import index_snapshot as snap

        self.gen = next(_GEN)                     # rebuilt in place: caches keyed on it start over

        keys = keys if keys is not None else self.cache.keys(self.model_name)
        if not snap.enabled():
            return self._build_full(keys, on_progress)
        stats: dict = {}
        try:
            stats = snap.file_stats(self.cache, self.model_name, keys)
            if self._from_snapshot(keys, stats, on_progress):
                self.scene_st = stats
                return self
        except Exception:  # noqa: BLE001 — any doubt: the full build below
            self.__init__(self.cache, self.model_name)
        self._build_full(keys, on_progress, stats=stats)
        self.scene_st = stats
        if self.size and not self.on_disk:
            snap.write_behind(self, self.cache, self.model_name, stats)
        return self

    @property
    def on_disk(self) -> bool:
        """The matrix is a map of its file on the cache SSD (not process memory)."""
        return isinstance(self.matrix, np.memmap) or getattr(self.matrix, "_mmap", None) is not None

    def _writer(self, total: int, dim: int, bf16: bool, stats: dict | None):
        if stats is None:
            return None
        from . import index_snapshot as snap

        return snap.Writer.open(self.cache, self.model_name, total, dim, bf16)

    def _finish(self, w, stats: dict, used: int) -> None:
        """Commit a disk-built matrix and switch to its read-only map."""
        try:
            self.matrix = w.commit(self, stats, used)
        except Exception:  # noqa: BLE001 — keep the (disk-backed) rows we built; no snapshot this time
            w.abort()

    def _adopt(self, matrix, times, order: list[tuple[str, int, int, dict]], bf16: bool) -> None:
        """Take a finished matrix + per-scene row ranges (in row order)."""
        self.matrix, self.times, self._bf16 = matrix, times, bf16
        self._key_rows, self.key_meta = {}, {}
        all_keys: list[str] = []
        all_scenes: list[str | None] = []
        for key, a, b, meta in order:
            self._key_rows[key] = (a, b)
            self.key_meta[key] = {"scene_id": meta.get("scene_id"), "path": meta.get("path")}
            all_keys.extend([key] * (b - a))
            all_scenes.extend([meta.get("scene_id")] * (b - a))
        self.keys, self.scene_ids = all_keys, all_scenes

    def _adopt_file(self, matrix, times, order: list[tuple[str, int, int, dict]], bf16: bool) -> None:
        """The same, from rows of the snapshot's file, where not all of them are in use."""
        from . import index_snapshot as snap

        view, at = snap.in_use(matrix, [(a, b) for _, a, b, _ in order])
        if len(times) != len(view):
            times = np.concatenate([times[a:b] for _, a, b, _ in order])
        self._adopt(view, times, [(k, *ab, m) for (k, _, _, m), ab in zip(order, at)], bf16)

    def _stored(self, keys: list[str], bf16: bool, on_progress=None):
        """(key, times, rows as the index stores them, meta) of these scenes' files, one at a time."""
        for i, key in enumerate(keys):
            if on_progress and i % 50 == 0:
                on_progress(i, len(keys))
            try:
                times, vecs, meta = self.cache.load(key, self.model_name)
            except Exception:  # noqa: BLE001 — an unreadable one is left out
                continue
            if vecs.shape[0]:
                yield key, times, _f32_to_bf16(vecs) if bf16 else np.asarray(vecs, np.float32), meta

    def _from_snapshot(self, keys: list[str], stats: dict, on_progress=None, again: bool = True) -> bool:
        from . import index_snapshot as snap

        s = snap.read(self.cache, self.model_name)
        if s is None:
            return False
        man, scenes = s["man"], s["man"]["scenes"]       # its rows go by the file: not all of them may be in use
        wanted = [k for k in keys if k in stats]
        same = [k for k in wanted if k in scenes and scenes[k]["st"] == stats[k]]
        same_set = set(same)
        fresh = [k for k in wanted if k not in same_set]
        old = sorted(((k, *scenes[k]["rows"]) for k in same), key=lambda x: x[1])
        if not fresh and len(same) == len(scenes):              # nothing changed: map it
            self._adopt_file(s["matrix"], s["times"], [(k, a, b, scenes[k]) for k, a, b in old], man["bf16"])
            return True
        if old and isinstance(s["matrix"], np.memmap) and not snap.tidy_due(s, old):
            got = snap.grow(self.cache, self.model_name, s, old, self._stored(fresh, man["bf16"], on_progress), stats,
                            lambda n: _index_dtype_for(n, man["dim"]) == "bfloat16")
            if got is not None:
                self._adopt_file(got["matrix"], got["times"], got["order"], man["bf16"])
                self.missed = got["missed"]
                return True
            if again:                                           # another build saved first: from what it saved
                return self._from_snapshot(keys, stats, on_progress, again=False)
        # a good part of the file isn't in use any more (or it can't grow): written anew
        loaded = []
        for i, key in enumerate(fresh):
            if on_progress and i % 50 == 0:
                on_progress(i, len(fresh))
            try:
                times, vecs, meta = self.cache.load(key, self.model_name)
            except Exception:  # noqa: BLE001
                continue
            if vecs.shape[0]:
                if vecs.shape[1] != man["dim"]:
                    return False
                loaded.append((key, times, vecs, meta))
        total = sum(b - a for _, a, b in old) + sum(v.shape[0] for _, _, v, _ in loaded)
        if total == 0:
            return False
        bf16 = _index_dtype_for(total, man["dim"]) == "bfloat16"
        if bf16 != man["bf16"]:
            return False                                          # crossed the size line: rebuild
        w = self._writer(total, man["dim"], bf16, stats)        # the new generation, on the SSD
        try:
            matrix = w.matrix if w else np.empty((total, man["dim"]), dtype=np.uint16 if bf16 else np.float32)
            times_all = np.empty((total,), dtype=np.float32)
            order, pos = [], 0
            src, row_bytes, since = s["matrix"], matrix.itemsize * man["dim"], 0
            for key, a, b in old:
                n = b - a
                matrix[pos:pos + n] = src[a:b]
                times_all[pos:pos + n] = s["times"][a:b]
                order.append((key, pos, pos + n, scenes[key]))
                pos += n
                since += n * row_bytes
                if w:
                    w.wrote(n * row_bytes)
                if since >= _RELEASE_EVERY:               # done with those snapshot pages: let them go,
                    _release_mapped(src)                  # so the copy never holds two whole matrices
                    since = 0
            _release_mapped(src)
            for key, times, vecs, meta in loaded:
                n = vecs.shape[0]
                matrix[pos:pos + n] = _f32_to_bf16(vecs) if bf16 else vecs
                times_all[pos:pos + n] = times.astype(np.float32)
                order.append((key, pos, pos + n, meta))
                pos += n
            self._adopt(matrix, times_all, order, bf16)
        except BaseException:
            if w:
                w.abort()
            raise
        if w:
            self._finish(w, stats, total)
        else:
            snap.write_behind(self, self.cache, self.model_name, stats)
        return True

    def _build_full(self, keys: list[str] | None = None, on_progress=None, stats: dict | None = None) -> "SearchIndex":
        """Load every cached scene for this model into one matrix.

        Vectors are L2-normalized at write time, so cosine similarity is just a
        dot product. Stored float32, or bfloat16 for large indexes (see
        `_index_dtype_for`); use `dot`/`apply`/`rows` for math — always float32.

        The matrix is **preallocated** from a cheap first pass (frame counts via
        `peek_count`, no vectors) and filled in place, so building a
        whole-library index needs one copy of the data — not the ~2x transient a
        per-scene `mats` list plus `np.concatenate` would hold. For a large
        library (millions of frames) that halves the peak RAM of a rebuild.
        """
        keys = keys if keys is not None else self.cache.keys(self.model_name)

        # pass 1: cheap frame counts (reads only the tiny `times` arrays) to
        # size the matrix without a transient second copy.
        kept: list[str] = []
        counts: list[int] = []
        for key in keys:
            try:
                n = self.cache.peek_count(key, self.model_name)
            except Exception:
                continue
            if n > 0:
                kept.append(key)
                counts.append(n)

        total = sum(counts)
        if total == 0:
            self.matrix = np.zeros((0, 0), dtype=np.float32)
            self.times = np.zeros((0,), dtype=np.float32)
            self.keys = []
            self.scene_ids = []
            return self

        # dim from the first kept scene, then fill the preallocated matrix.
        _, first_vecs, _ = self.cache.load(kept[0], self.model_name)
        dim = int(first_vecs.shape[1])
        self._bf16 = _index_dtype_for(total, dim) == "bfloat16"
        w = self._writer(total, dim, self._bf16, stats)       # straight onto the SSD, when it can
        matrix = w.matrix if w else np.empty((total, dim), dtype=np.uint16 if self._bf16 else np.float32)
        try:
            row_bytes = matrix.itemsize * dim
            times_all = np.empty((total,), dtype=np.float32)
            all_keys: list[str] = []
            all_scenes: list[str | None] = []
            pos = 0
            for done, key in enumerate(kept):
                if on_progress and done % 100 == 0:
                    on_progress(done, len(kept))
                try:
                    times, vecs, meta = self.cache.load(key, self.model_name)
                except Exception:
                    continue
                n = vecs.shape[0]
                if n == 0:
                    continue
                if pos + n > total:  # count grew between passes (mid-embed write)
                    n = total - pos
                    vecs, times = vecs[:n], times[:n]
                matrix[pos : pos + n] = _f32_to_bf16(vecs) if self._bf16 else vecs
                times_all[pos : pos + n] = times.astype(np.float32)
                if w:
                    w.wrote(n * row_bytes)
                self._key_rows[key] = (pos, pos + n)
                all_keys.extend([key] * n)
                sid = meta.get("scene_id")
                all_scenes.extend([sid] * n)
                self.key_meta[key] = {"scene_id": sid, "path": meta.get("path")}
                pos += n
                if pos >= total:
                    break
        except BaseException:
            if w:
                w.abort()
            raise

        # trim if the live cache shrank between passes (any count drift)
        self.matrix = matrix[:pos]
        self.times = times_all[:pos]
        self.keys = all_keys
        self.scene_ids = all_scenes
        if w:
            if pos:
                self._finish(w, stats, pos)
            else:
                w.abort()
                self.matrix = np.zeros((0, dim), dtype=np.uint16 if self._bf16 else np.float32)
        return self

    # --- querying ------------------------------------------------------------

    def search(
        self,
        query: np.ndarray,
        top_k: int | None = 60,
        *,
        per_scene: int | None = None,
        exclude_key: str | None = None,
        min_score: float | None = None,
    ) -> list[Hit]:
        """Moments most similar to `query` (a 1D vector or (1,d)).

        `top_k` caps how many hits come back; pass `None` for *unbounded* (every
        qualifying moment). `min_score` returns **all** frames whose cosine is at
        least that — the "match strength" floor for Explore — instead of a fixed
        top slice. `per_scene` caps how many hits any single scene contributes, so
        results span the library instead of clustering in one video. `exclude_key`
        drops a scene from the results (e.g. the one you searched *from*).
        """
        if self.size == 0:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        n = np.linalg.norm(q)
        if n > 0:
            q = q / n
        scores = self.dot(q)  # cosine (rows are unit vectors); chunked float32

        if min_score is not None:
            # every qualifying frame, ordered best-first (all scores already computed);
            # a low floor can match hundreds of thousands of frames — only the best
            # `per_scene` of each scene (or 50k overall) become Hit objects
            idx = np.where(scores >= min_score)[0]
            idx = idx[np.argsort(-scores[idx])]
            cap = (per_scene or 20) * max(1, len(self._key_rows))
            idx = idx[:min(len(idx), max(cap, 2000), 50000)]
        else:
            # bounded top-k: partition a generous pool, then order just that slice
            pool = min(self.size, max((top_k or 60) * 8, (top_k or 60) + 50))
            idx = np.argpartition(-scores, pool - 1)[:pool]
            idx = idx[np.argsort(-scores[idx])]

        hits: list[Hit] = []
        per_scene_counts: dict[str | None, int] = {}
        for i in idx:
            key = self.keys[i]
            if exclude_key is not None and key == exclude_key:
                continue
            sid = self.scene_ids[i]
            if per_scene is not None:
                c = per_scene_counts.get(sid, 0)
                if c >= per_scene:
                    continue
                per_scene_counts[sid] = c + 1
            hits.append(Hit(scene_id=sid, key=key, time=float(self.times[i]), score=float(scores[i])))
            if top_k is not None and len(hits) >= top_k:
                break
        return hits

    def vector_at(self, key: str, time: float) -> np.ndarray | None:
        """The stored vector for the frame nearest `time` in scene `key`."""
        rows = self._key_rows.get(key)
        if rows is None:
            return None
        start, end = rows
        seg_times = self.times[start:end]
        if seg_times.size == 0:
            return None
        i = start + int(np.argmin(np.abs(seg_times - time)))
        return self.rows(i, i + 1)[0]

    def vector_around(self, key: str, time: float, window: float) -> np.ndarray | None:
        """A 'peak-level' vector for the moment at (key, time): the *mean* of the
        frames within ±`window` seconds, re-normalized to unit length — so a peak
        is matched by its whole gist, not one (possibly fluky) midpoint frame.
        Always includes the nearest frame, so a sparse/edge moment still returns a
        vector; `window`<=0 or a single frame degrades to `vector_at`."""
        rows = self._key_rows.get(key)
        if rows is None:
            return None
        start, end = rows
        seg_times = self.times[start:end]
        if seg_times.size == 0:
            return None
        if window <= 0:
            return self.vector_at(key, time)
        mask = np.abs(seg_times - time) <= window
        if not mask.any():  # window fell between samples → nearest frame
            mask[int(np.argmin(np.abs(seg_times - time)))] = True
        block = self.rows(start, end)[mask]
        v = block.mean(axis=0).astype(np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def clip_span(
        self, key: str, time: float, *,
        similarity: float = 0.5, min_dur: float = 3.0, max_dur: float = 30.0,
        interval: float = 2.0,
    ) -> tuple[float, float]:
        """Smart clip bounds for the moment at (key, time): start AT the moment and
        grow the end forward while each following sampled frame still resembles the
        moment (cosine to the anchor frame ≥ `similarity`), stopping at the first
        drastically-different frame (a shot change / drift). The length is clamped
        to [`min_dur`, `max_dur`]. The tail added after the last similar frame is
        that scene's OWN sampling step (median gap of its timestamps), so a 2s scene
        gets a 2s tail even in a library half-converted from 8s; `interval` is only
        the fallback for single-frame scenes. Falls back to a fixed
        min(max_dur, 20)s clip when the scene isn't embedded or `similarity`<=0.
        Returns (start, end) seconds; start is the moment itself so the stream
        offset is unchanged."""
        fixed = min(max_dur, 20.0) if max_dur else 20.0
        rows = self._key_rows.get(key)
        if similarity <= 0 or rows is None:
            return (round(float(time), 3), round(float(time) + fixed, 3))
        start_i, end_i = rows
        seg_times = self.times[start_i:end_i]
        n = int(seg_times.size)
        if n == 0:
            return (round(float(time), 3), round(float(time) + fixed, 3))
        step = float(np.median(np.diff(seg_times))) if n > 1 else float(interval)
        if not step > 0:
            step = float(interval)
        block = self.rows(start_i, end_i)          # float32; unit rows → dot = cosine
        ai = int(np.argmin(np.abs(seg_times - time)))
        sims = block @ block[ai]                  # cosine of every frame to the anchor
        j = ai
        while j + 1 < n and float(sims[j + 1]) >= similarity:
            j += 1
        end = float(seg_times[j]) + step           # cover the last similar frame
        dur = end - float(time)
        dur = max(min_dur, min(dur, max_dur)) if max_dur else max(min_dur, dur)
        return (round(float(time), 3), round(float(time) + dur, 3))

    def clip_spans(
        self, pairs, *, similarity: float = 0.5, min_dur: float = 3.0,
        max_dur: float = 30.0, interval: float = 2.0,
    ) -> list[tuple[float, float]]:
        """`clip_span` for many (key, time) moments at once, same answers: each
        scene's frames are widened and scored ONCE for all its moments (a pivot of
        thousands of moments re-read every scene thousands of times)."""
        pairs = list(pairs)
        out: list = [None] * len(pairs)
        fixed = min(max_dur, 20.0) if max_dur else 20.0
        by_key: dict[str, list[int]] = {}
        for i, (key, time) in enumerate(pairs):
            rows = self._key_rows.get(key)
            if similarity <= 0 or rows is None or rows[1] <= rows[0]:
                out[i] = (round(float(time), 3), round(float(time) + fixed, 3))
            else:
                by_key.setdefault(key, []).append(i)
        for key, ids in by_key.items():
            start_i, end_i = self._key_rows[key]
            seg_times = self.times[start_i:end_i]
            n = int(seg_times.size)
            step = float(np.median(np.diff(seg_times))) if n > 1 else float(interval)
            if not step > 0:
                step = float(interval)
            block = self.rows(start_i, end_i)
            ts = np.array([float(pairs[i][1]) for i in ids], dtype=np.float64)
            anchors = np.abs(seg_times[None, :] - ts.astype(seg_times.dtype)[:, None]).argmin(axis=1)   # as clip_span does
            sims = block[np.unique(anchors)] @ block.T if len(ids) > 1 else None
            uniq = {int(a): r for r, a in enumerate(np.unique(anchors))} if sims is not None else None
            ok = None
            for i, t, ai in zip(ids, ts, anchors):
                ai = int(ai)
                row = sims[uniq[ai]] if sims is not None else block @ block[ai]
                ok = row[ai + 1:] >= similarity
                j = ai + (int(ok.argmin()) if not ok.all() else int(ok.size))
                end = float(seg_times[j]) + step
                dur = end - float(t)
                dur = max(min_dur, min(dur, max_dur)) if max_dur else max(min_dur, dur)
                out[i] = (round(float(t), 3), round(float(t) + dur, 3))
        return out

    def search_by_frame(
        self, key: str, time: float, top_k: int | None = 60, *,
        per_scene: int | None = 3, min_score: float | None = None,
    ) -> list[Hit]:
        """Find moments like the frame at (key, time). Excludes its own scene."""
        v = self.vector_at(key, time)
        if v is None:
            return []
        return self.search(
            v, top_k=top_k, per_scene=per_scene, exclude_key=key, min_score=min_score
        )
