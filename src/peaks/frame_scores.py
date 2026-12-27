"""Every concept's score for every frame, kept on the cache SSD.

Scoring a concept reads every frame of the library (gigabytes). What comes out is small (4 bytes a
frame) and stays true until the concept is taught again or a scene's frames change, so it's kept, scene
by scene:

    <cache>/_index/<model>/concepts/<concept>-<gen>.f32   the scores, one scene after another
    <cache>/_index/<model>/concepts/<concept>.npz         what the concept had learned, and per scene: where its
                                                          scores are, the frame files they were made from (size +
                                                          mtime, for both picture models), and how much it shows

A new or changed scene's scores go at the end, so it costs a few KB; scenes that are gone leave a gap, and
the file is written anew once a quarter of it is gaps. The scores are on disk before the .npz that points at
them (written in one step): a crash in between leaves what was there. Anything odd (cut short,
unreadable) reads as "nothing kept", and the scores are made again. It's all rebuildable, so it isn't backed up.
"""

from __future__ import annotations

import os
import threading
import time
import zipfile
from pathlib import Path

import numpy as np

GAPS = 0.25                    # more than this share of a file unused: written anew
NO_FILE = (-1, -1)             # the second model has no frames for this scene


class Kept:
    """One concept's file, as its .npz describes it."""

    def __init__(self, sig: str, gen: str, keys: list[str], start: np.ndarray, count: np.ndarray, stamp: np.ndarray, top: np.ndarray, used: int):
        self.sig, self.gen, self.keys, self.start, self.count = sig, gen, keys, start, count
        self.stamp, self.top, self.used = stamp, top, used
        self.at = {k: i for i, k in enumerate(keys)}


class Scenes:
    """The library as it's loaded: its scenes in row order, and the frame files they come from."""

    def __init__(self, idx, clip=None):
        rows = sorted((a, b, k) for k, (a, b) in idx._key_rows.items() if b > a)
        st, st2 = getattr(idx, "scene_st", None) or {}, (getattr(clip, "scene_st", None) or {}) if clip is not None else {}
        self.keys = [k for _, _, k in rows]
        self.a, self.b = np.array([r[0] for r in rows], np.int64), np.array([r[1] for r in rows], np.int64)
        self.size = int(idx.size)
        self.known = bool(rows) and all(k in st for k in self.keys) and (clip is None or bool(st2))      # can it tell which scenes changed?
        self.main = np.array([st.get(k, (0, 0)) for k in self.keys], np.int64).reshape(-1, 2)
        self.second = None if clip is None else np.array([st2.get(k, NO_FILE) for k in self.keys], np.int64).reshape(-1, 2)

    def stamp(self, both: bool) -> np.ndarray:
        """What each scene's scores are made from. `both`: by a concept that goes by both models."""
        return np.concatenate([self.main, self.second if both and self.second is not None else np.zeros_like(self.main)], axis=1)


def top_of(p: np.ndarray) -> float:
    """How strongly a scene shows it: the average of its strongest tenth of frames."""
    n = max(1, len(p) // 10)
    return float(np.sort(np.partition(p, len(p) - n)[-n:])[::-1].mean())


class FrameScores:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._lk = threading.Lock()
        self._mem: dict[str, tuple] = {}

    # --- reading ---------------------------------------------------------------------------

    def _map(self, slug: str) -> Path:
        return self.root / f"{slug}.npz"

    def _data(self, slug: str, gen: str) -> Path:
        return self.root / f"{slug}-{gen}.f32"

    def kept(self, slug: str, sig: str) -> Kept | None:
        """What's kept for this concept, when it's from what it has learned now."""
        try:
            st = self._map(slug).stat()
            stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
            hit = self._mem.get(slug)
            if hit is None or hit[0] != stamp:
                with np.load(self._map(slug)) as z:
                    k = Kept(str(z["sig"]), str(z["gen"]), [str(x) for x in z["keys"]], z["start"], z["count"], z["stamp"], z["top"], int(z["used"]))
                if not len(k.keys) == len(k.start) == len(k.count) == len(k.stamp) == len(k.top) or (len(k.keys) and int((k.start + k.count).max()) > k.used):
                    return None
                hit = self._mem[slug] = (stamp, k)
            k = hit[1]
            if k.sig != sig or self._data(slug, k.gen).stat().st_size < k.used * 4:
                return None
            return k
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return None

    @staticmethod
    def match(k: Kept | None, sc: Scenes, both: bool) -> np.ndarray:
        """For every scene: its place in `k`, or -1 when its scores have to be made. Without the second model's
        frames in memory (`sc.second`), what was made with them still stands."""
        if k is None or not sc.known:
            return np.full(len(sc.keys), -1, np.int64)
        at = np.array([k.at.get(x, -1) for x in sc.keys], np.int64)
        if not len(k.keys):
            return at
        want, use = sc.stamp(both), 2 if both and sc.second is None else 4
        ok = (at >= 0) & (k.count[at] == sc.b - sc.a) & (k.stamp[at][:, :use] == want[:, :use]).all(axis=1)
        return np.where(ok, at, -1)

    def current(self, k: Kept | None, sc: Scenes, both: bool) -> bool:
        """Nothing to score for it, and its file isn't mostly gaps."""
        return k is not None and bool((self.match(k, sc, both) >= 0).all()) and int((sc.b - sc.a).sum()) >= (1 - GAPS) * k.used

    def read(self, slug: str, k: Kept, sc: Scenes, at: np.ndarray) -> np.ndarray | None:
        """The scores in the library's order; 0 for the scenes that aren't kept."""
        try:
            data = np.fromfile(self._data(slug, k.gen), dtype=np.float32, count=k.used)
        except OSError:
            return None
        if len(data) < k.used:
            return None
        if (at >= 0).all() and sc.size <= k.used and (k.start[at] == sc.a).all() and int((sc.b - sc.a).sum()) == sc.size:
            return data[:sc.size] if sc.size == k.used else data[:sc.size].copy()
        out = np.zeros(sc.size, np.float32)
        for a, b, s in zip(sc.a[at >= 0].tolist(), sc.b[at >= 0].tolist(), k.start[at[at >= 0]].tolist()):
            out[a:b] = data[s:s + b - a]
        return out

    # --- keeping -----------------------------------------------------------------------------

    def save(self, slug: str, sig: str, sc: Scenes, both: bool, p: np.ndarray, tops: np.ndarray | None = None) -> bool:
        """Keep these scores (→ was there anything to write?). Raises OSError when the disk won't have it: what
        was kept stays. Only from the background, never a page."""
        if not sc.known or (both and sc.second is None) or len(p) != sc.size:
            return False
        with self._lk:
            k = self.kept(slug, sig)
            at = self.match(k, sc, both)
            new = np.flatnonzero(at < 0)
            n, stamp = sc.b - sc.a, sc.stamp(both)
            adds = int(n[new].sum())
            if k is not None and not len(new) and int(n.sum()) >= (1 - GAPS) * k.used:
                return False
            top = np.array([k.top[i] if i >= 0 else tops[j] if tops is not None else top_of(p[a:b])
                            for j, (i, a, b) in enumerate(zip(at.tolist(), sc.a.tolist(), sc.b.tolist()))], np.float64)
            self.root.mkdir(parents=True, exist_ok=True)
            if k is not None and int(n.sum()) >= (1 - GAPS) * (k.used + adds):          # at the end of what's there
                start, pos = k.start[at].copy(), k.used
                with open(self._data(slug, k.gen), "r+b") as fh:
                    fh.truncate(k.used * 4)                                            # (what a crash left behind)
                    fh.seek(k.used * 4)
                    for j in new.tolist():
                        fh.write(np.ascontiguousarray(p[sc.a[j]:sc.b[j]], np.float32).tobytes())
                        start[j] = pos
                        pos += int(n[j])
                    fh.flush()
                    os.fsync(fh.fileno())
                # scenes that aren't in the library just now stay known, in case they come back
                have = set(sc.keys)
                gone = np.array([i for i, x in enumerate(k.keys) if x not in have], np.int64)
                self._point(slug, sig, k.gen, sc.keys + [k.keys[i] for i in gone], np.r_[start, k.start[gone]], np.r_[n, k.count[gone]],
                            np.concatenate([stamp, k.stamp[gone]]), np.r_[top, k.top[gone]], pos)
                return True
            gen = f"{time.time_ns():x}"
            f = self._data(slug, gen)
            try:
                with open(f, "wb") as fh:
                    for a, b in zip(sc.a.tolist(), sc.b.tolist()):
                        fh.write(np.ascontiguousarray(p[a:b], np.float32).tobytes())
                    fh.flush()
                    os.fsync(fh.fileno())
                self._point(slug, sig, gen, sc.keys, np.r_[0, np.cumsum(n)[:-1]], n, stamp, top, int(n.sum()))
            except BaseException:
                f.unlink(missing_ok=True)
                raise
            self._sweep(slug, gen)
            return True

    def _point(self, slug, sig, gen, keys, start, count, stamp, top, used) -> None:
        from . import atomic

        with atomic.temp_for(self._map(slug)) as tmp, open(tmp, "wb") as fh:
            np.savez(fh, sig=np.array(sig), gen=np.array(gen), keys=np.array(keys, dtype=str), start=start, count=count, stamp=stamp, top=top,
                     used=np.array(used))
            fh.flush()
            os.fsync(fh.fileno())

    def _sweep(self, slug: str, keep: str | None) -> None:
        """This concept's files from before."""
        for f in self.root.glob("*.f32") if self.root.is_dir() else ():
            name, _, gen = f.stem.rpartition("-")
            if name == slug and gen != keep:
                f.unlink(missing_ok=True)

    def forget(self, slug: str) -> None:
        with self._lk:
            self._mem.pop(slug, None)
            self._map(slug).unlink(missing_ok=True)
            self._sweep(slug, None)

    def tidy(self, slugs) -> None:
        """Concepts that are gone."""
        if self.root.is_dir():
            have = {f.stem for f in self.root.glob("*.npz")} | {f.stem.rpartition("-")[0] for f in self.root.glob("*.f32")}
            for slug in have - set(slugs):
                self.forget(slug)
