"""On-disk embedding cache — the thing that makes the GPU pass a one-time cost.

Layout:  <root>/<model_name>/<key>.npz
Each .npz holds:
    times : (n,) float32   sample timestamps in seconds
    vecs  : (n, d) float32  L2-normalized frame embeddings
    meta  : 0-d json string  (source path, interval, model, dim, ...)

`key` should be a stable file fingerprint (Stash exposes one via
VideoFile.fingerprints) so renaming/moving a file still hits cache. We fall
back to a hash of the path when no fingerprint is available.

`has()` is what makes the embedding pass resumable: skip any scene already
cached, so it can run in bursts and only embed newly-added videos.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def path_key(path: str) -> str:
    """Fallback cache key derived from the file path."""
    return "path-" + hashlib.sha1(path.encode("utf-8")).hexdigest()[:16]


# (root, model) -> {key: (mtime, signature)} — memo for `signatures()`, shared
# across the short-lived EmbeddingCache instances the web service creates, so a
# status poll only re-reads the meta of files that changed since last time.
_SIG_MEMO: dict[tuple[str, str], dict[str, tuple[float, float | None]]] = {}


class EmbeddingCache:
    def __init__(self, root: Path | str, dtype: str = "float16"):
        """`dtype` is the on-disk storage type. float16 halves disk usage for
        a relative error ~1e-3 — irrelevant to cosine similarity or the
        classifier. `load` always returns float32 regardless of what was
        stored, so old float32 caches remain readable."""
        self.root = Path(root)
        self.dtype = np.dtype(dtype)

    def _file(self, key: str, model_name: str) -> Path:
        return self.root / model_name / f"{key}.npz"

    def has(self, key: str, model_name: str, *, interval: float | None = None) -> bool:
        """True if `key` is cached — and, when `interval` is given, was built
        at that sampling interval. A mismatch (or missing meta) returns False
        so the caller re-embeds instead of trusting stale-density samples."""
        f = self._file(key, model_name)
        if not f.exists():
            return False
        if interval is None:
            return True
        try:
            meta = self.peek_meta(key, model_name)  # meta only — never the vectors
        except Exception:
            return False  # unreadable cache entry: treat as absent
        cached = meta.get("interval")
        return cached is not None and abs(float(cached) - interval) < 1e-6

    def peek_meta(self, key: str, model_name: str) -> dict:
        """An entry's meta dict WITHOUT loading its vectors (npz members load
        lazily). Resuming an embed checks every scene's signature; reading the
        full vectors for that read the whole multi-GB cache off disk."""
        with np.load(self._file(key, model_name), allow_pickle=False) as data:
            return json.loads(str(data["meta"]))

    def signatures(self, model_name: str) -> dict[str, float | None]:
        """`{key: sampling signature}` for every cached scene of a model (None
        when the entry has no/unreadable meta). Memoized by file mtime, so
        repeated calls (status polls) only re-read entries rewritten since."""
        model_dir = self.root / model_name
        if not model_dir.exists():
            return {}
        memo = _SIG_MEMO.setdefault((str(self.root), model_name), {})
        seen: set[str] = set()
        out: dict[str, float | None] = {}
        for p in model_dir.glob("*.npz"):
            key = p.stem
            seen.add(key)
            try:
                mt = p.stat().st_mtime
            except OSError:
                continue
            hit = memo.get(key)
            if hit is not None and hit[0] == mt:
                out[key] = hit[1]
                continue
            try:
                v = self.peek_meta(key, model_name).get("interval")
                sig = float(v) if v is not None else None
            except Exception:  # noqa: BLE001 — unreadable/mid-write entry
                sig = None
            memo[key] = (mt, sig)
            out[key] = sig
        for gone in set(memo) - seen:          # deleted entries
            memo.pop(gone, None)
        return out

    def save(
        self,
        key: str,
        model_name: str,
        times: np.ndarray,
        vecs: np.ndarray,
        meta: dict | None = None,
    ) -> Path:
        times = np.asarray(times, dtype=np.float32)
        vecs = np.asarray(vecs, dtype=self.dtype)
        if times.shape[0] != vecs.shape[0]:
            raise ValueError("times and vecs must have matching first dimension")
        dest = self._file(key, model_name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # its own temp file, then swapped in. Pass an open handle so numpy
        # doesn't "helpfully" append .npz to the temp filename.
        from . import atomic

        with atomic.temp_for(dest) as tmp, open(tmp, "wb") as fh:
            np.savez(
                fh,
                times=times,
                vecs=vecs,
                meta=np.array(json.dumps(meta or {})),
            )
        return dest

    def load(self, key: str, model_name: str) -> tuple[np.ndarray, np.ndarray, dict]:
        with np.load(self._file(key, model_name), allow_pickle=False) as data:
            times = data["times"]
            vecs = data["vecs"].astype(np.float32)  # regardless of storage dtype
            meta = json.loads(str(data["meta"]))
        return times, vecs, meta

    def load_near(self, key: str, model_name: str, at) -> tuple[np.ndarray, np.ndarray]:
        """(times, vectors) of the frame nearest each time in `at`, reading only those rows
        of the file: a whole scene is a megabyte or so, one frame a couple of kilobytes."""
        import zipfile

        with open(self._file(key, model_name), "rb") as fh:
            with zipfile.ZipFile(fh) as z:
                with z.open("times.npy") as f:
                    times = np.lib.format.read_array(f, allow_pickle=False)
                part = z.getinfo("vecs.npy")
            if not len(times):
                return times, np.zeros((0, 0), np.float32)
            rows = [int(np.argmin(np.abs(times - t))) for t in at]
            if part.compress_type == zipfile.ZIP_STORED:
                fh.seek(part.header_offset + 26)       # past the member's own header: its name and extra field
                name, extra = (int.from_bytes(fh.read(2), "little") for _ in range(2))
                fh.seek(name + extra, 1)
                v = np.lib.format.read_magic(fh)
                shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(fh)
                if len(shape) == 2 and not fortran and not dtype.hasobject:
                    start, width = fh.tell(), shape[1] * dtype.itemsize
                    out = np.empty((len(rows), shape[1]), np.float32)
                    for i, r in enumerate(rows):
                        fh.seek(start + r * width)
                        out[i] = np.frombuffer(fh.read(width), dtype)
                    return times[rows], out
        return times[rows], self.load(key, model_name)[1][rows]

    def peek_count(self, key: str, model_name: str) -> int:
        """Frame count for an entry without loading its (large) vectors — reads
        only the small `times` array. Lets the search index size its matrix up
        front and fill it in place, instead of stacking per-scene arrays and
        paying a transient second full copy at np.concatenate time."""
        with np.load(self._file(key, model_name), allow_pickle=False) as data:
            return int(data["times"].shape[0])

    def keys(self, model_name: str) -> list[str]:
        model_dir = self.root / model_name
        if not model_dir.exists():
            return []
        return sorted(p.stem for p in model_dir.glob("*.npz"))

    def mtimes(self, model_name: str) -> dict[str, float]:
        """`{key: last-modified unix time}` for every cached scene — i.e. when
        Peaks last wrote that scene's embedding into the build. The Statistics
        tab uses this as the "analyzed at" signal to show the pipeline keeps
        picking up newly-added scenes over time."""
        model_dir = self.root / model_name
        if not model_dir.exists():
            return {}
        out: dict[str, float] = {}
        for p in model_dir.glob("*.npz"):
            try:
                out[p.stem] = p.stat().st_mtime
            except OSError:
                continue
        return out

    def models(self) -> list[str]:
        """Names of every model that has a cache directory (dinov2, clip, ...)."""
        if not self.root.exists():
            return []
        # "_index" (the search-index snapshots) and other "_" folders aren't models
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and not p.name.startswith("_"))

    def delete(self, key: str, model_name: str) -> bool:
        """Remove a cached scene entry. Returns True if a file was deleted.
        Used by the sync/prune pass when a scene leaves the library."""
        f = self._file(key, model_name)
        if f.exists():
            f.unlink()
            return True
        return False


class CacheWithKept(EmbeddingCache):
    """The cache, with a few kept frames of scenes that were deleted: a scene that isn't there any
    more is read from those. Lists (`keys`, `models`) are only of what's there."""

    def __init__(self, root: Path | str, kept: Path | str):
        super().__init__(root)
        self.kept = EmbeddingCache(kept)

    def here(self, key: str, model_name: str) -> bool:
        return super().has(key, model_name)

    def has(self, key: str, model_name: str, *, interval: float | None = None) -> bool:
        return super().has(key, model_name, interval=interval) or (interval is None and self.kept.has(key, model_name))

    def load(self, key: str, model_name: str) -> tuple[np.ndarray, np.ndarray, dict]:
        return super().load(key, model_name) if self.here(key, model_name) else self.kept.load(key, model_name)
