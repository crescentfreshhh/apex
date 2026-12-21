"""A small, in-memory sketch of the index for quick "more like this" searches.

The index is millions of frames, kept as a file on the SSD (memory-mapped). A
search that scores every frame reads gigabytes each time — seconds, and more
while jobs use the disk. The sketch keeps every `stride`-th frame, projected to
`dim` dimensions and stored as int8 (with a scale per row): a few percent of the
index, in memory. A search scores the sketch (milliseconds), keeps the best
scenes, then re-checks them exactly on the real frames — but only a short window
around each scene's best sketch frame, so the disk reads stay tiny.

Built in the background from the loaded index; kept beside the index snapshot so
a restart doesn't rebuild it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

STRIDE = 4                 # one sketch row per this many frames
DIM = 256                  # projected size
CANDIDATES = 200           # scenes re-checked exactly
WINDOW = 2 * STRIDE        # frames each side of the best sketch frame, re-checked exactly
_CHUNK = 65536


def _projection(d: int, dim: int = DIM, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((d, dim)).astype(np.float32) / np.sqrt(dim)).astype(np.float32)


class Sketch:
    def __init__(self, rows: np.ndarray, vecs: np.ndarray, scale: np.ndarray, proj: np.ndarray, sig: str):
        self.rows, self.vecs, self.scale, self.proj, self.sig = rows, vecs, scale, proj, sig

    @property
    def nbytes(self) -> int:
        return int(self.rows.nbytes + self.vecs.nbytes + self.scale.nbytes + self.proj.nbytes)

    # --- making it ---------------------------------------------------------------------

    @classmethod
    def build(cls, idx, sig: str, stride: int = STRIDE, dim: int = DIM, stop=None) -> "Sketch | None":
        """One pass over the index (in chunks, so memory stays small)."""
        if idx.size == 0:
            return None
        rows = []
        for a, b in sorted(idx._key_rows.values()):
            if b > a:
                rows.append(np.arange(a, b, stride, dtype=np.int64))
        rows = np.concatenate(rows) if rows else np.zeros((0,), np.int64)
        proj = _projection(idx.dim, dim)
        vecs = np.empty((len(rows), dim), dtype=np.int8)
        scale = np.empty((len(rows),), dtype=np.float16)
        for s in range(0, len(rows), _CHUNK):
            if stop is not None and stop():
                return None
            take = rows[s:s + _CHUNK]
            p = idx.take(take) @ proj                                 # float32 (n, dim)
            m = np.maximum(np.abs(p).max(axis=1), 1e-6)
            vecs[s:s + len(take)] = np.clip(np.rint(p / m[:, None] * 127), -127, 127).astype(np.int8)
            scale[s:s + len(take)] = (m / 127).astype(np.float16)
        return cls(rows, vecs, scale, proj, sig)

    # --- keeping it --------------------------------------------------------------------

    def save(self, path: Path) -> None:
        from . import atomic

        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic.temp_for(path) as tmp:
            with open(tmp, "wb") as fh:
                np.savez(fh, rows=self.rows, vecs=self.vecs, scale=self.scale, proj=self.proj, sig=np.array(self.sig))

    @classmethod
    def load(cls, path: Path, sig: str) -> "Sketch | None":
        try:
            with np.load(path) as z:
                if str(z["sig"]) != sig:
                    return None
                return cls(z["rows"], z["vecs"], z["scale"], z["proj"], sig)
        except (OSError, ValueError, KeyError):
            return None

    # --- searching ---------------------------------------------------------------------

    def _layout(self, idx):
        """Per scene (span of index rows): its key, scene id and its sketch rows — once per index."""
        cache = getattr(self, "_lay", None)
        if cache is not None and cache[0] is idx and cache[1] == getattr(idx, "gen", 0):
            return cache[2]
        spans = sorted((a, b, k) for k, (a, b) in idx._key_rows.items() if b > a)
        starts = np.array([a for a, _, _ in spans], dtype=np.int64)
        sids = [str((idx.key_meta.get(k) or {}).get("scene_id")) for _, _, k in spans]
        which = np.searchsorted(starts, self.rows, side="right") - 1      # each sketch row's span
        lay = {"spans": spans, "sids": sids, "which": which}
        self._lay = (idx, getattr(idx, "gen", 0), lay)
        return lay

    def best_per_scene(self, idx, q: np.ndarray, scene_ids, top: int = 40,
                       candidates: int = CANDIDATES) -> list[tuple[str, float, float]]:
        """[(scene_id, score, time)] — the best moment of each of `scene_ids`, best
        first, `top` of them: the sketch narrows it down, the real frames decide."""
        want = {str(s) for s in scene_ids}
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        q = q / (np.linalg.norm(q) or 1.0)
        lay = self._layout(idx)
        qp = q @ self.proj
        approx = np.empty((len(self.rows),), dtype=np.float32)
        buf = np.empty((min(_CHUNK, len(self.rows)), self.vecs.shape[1]), dtype=np.float32)
        for s in range(0, len(self.rows), _CHUNK):          # in chunks: no whole float copy per search
            n = min(_CHUNK, len(self.rows) - s)
            np.copyto(buf[:n], self.vecs[s:s + n], casting="unsafe")
            approx[s:s + n] = buf[:n] @ qp
        approx *= self.scale.astype(np.float32)
        which = lay["which"]
        ok = np.fromiter((sid in want for sid in lay["sids"]), bool, count=len(lay["sids"]))
        keep = ok[which]
        if not keep.any():
            return []
        rr = np.flatnonzero(keep)
        o = np.lexsort((-approx[rr], which[rr]))                    # by span, best first within it
        rr = rr[o]
        first = np.r_[True, which[rr][1:] != which[rr][:-1]]
        best_rows = rr[first]                                        # each wanted scene's best sketch row
        pick = best_rows[np.argsort(-approx[best_rows])[:candidates]]
        out = []
        for r in pick:
            a, b, key = lay["spans"][int(which[r])]
            c = int(self.rows[r])
            lo, hi = max(a, c - WINDOW), min(b, c + WINDOW + 1)
            sc = idx.rows(lo, hi) @ q                                  # the real frames, a short stretch
            j = int(np.argmax(sc))
            out.append((lay["sids"][int(which[r])], float(sc[j]), float(idx.times[lo + j])))
        out.sort(key=lambda x: -x[1])
        return out[:top]


def index_sig(idx, model: str, manifest: Path | None = None) -> str:
    """What a sketch was made from: the model, the index's size and scenes, and the
    saved snapshot it was loaded from (when there is one)."""
    h = hashlib.sha1(repr((model, idx.size, idx.dim, len(idx._key_rows))).encode())
    if manifest is not None:
        try:
            st = manifest.stat()
            h.update(repr((st.st_size, st.st_mtime_ns)).encode())
        except OSError:
            pass
    return h.hexdigest()[:16]
