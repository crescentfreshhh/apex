"""Your examples outlive their scenes.

A concept learns from what the frames you marked look like to the picture models, and that goes
when a scene does. So it's kept apart for every frame you've marked: when a scene is deleted, by
Peaks or not, its examples still count.

State: state/concept_frames.npz ((file, time) → what each picture model makes of it; beside the
other settings, so it's in the backups) · state/concept_stills/<file>/<time>.jpg (what the marked
frames of a deleted scene looked like, for you).
"""

from __future__ import annotations

import json
import shutil
import threading
import zipfile
from pathlib import Path

import numpy as np

CLOSE = 4.0             # seconds: the text-search model's frame of the same moment
STILL = 640             # how wide a kept picture is
MOST = 60               # pictures kept of one scene


def _at(key, t) -> tuple[str, float]:
    return str(key), round(float(t), 2)


def _safe(key: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(key))[:120] or "_"


class ConceptKeepMixin:
    def _ck_lock(self) -> threading.RLock:
        return self.__dict__.setdefault("_ck_lk", threading.RLock())

    def _ck_path(self) -> Path:
        return self._state_dir() / "concept_frames.npz"

    def _ck_read(self) -> dict:
        """{"of": {model: ({frame: row}, vectors)}, "gone": files whose scene was deleted, "none": looked for everywhere}."""
        p = self._ck_path()
        try:
            st = p.stat()
        except OSError:
            return {"of": {}, "gone": set(), "none": set()}
        sig, hit = (st.st_mtime_ns, st.st_size), self.__dict__.get("_ck_mem")
        if hit and hit[0] == sig:
            return hit[1]
        with np.load(p, allow_pickle=False) as z:
            d = json.loads(str(z["what"]))
            out = {"of": {m: ({(k, t): i for i, (k, t) in enumerate(at)}, z[f"v{n}"]) for n, (m, at) in enumerate(d["of"])},
                   "gone": set(d["gone"]), "none": {(m, k, t) for m, k, t in d["none"]}}
        self._ck_mem = (sig, out)
        return out

    def _ck_write(self, d: dict) -> None:
        from .. import atomic

        p, of = self._ck_path(), list(d["of"].items())
        what = {"of": [[m, sorted(at, key=at.get)] for m, (at, _) in of], "gone": sorted(d["gone"]), "none": sorted(d["none"])}
        p.parent.mkdir(parents=True, exist_ok=True)
        with atomic.temp_for(p, ".npz") as tmp, open(tmp, "wb") as fh:
            np.savez(fh, what=np.array(json.dumps(what)), **{f"v{n}": v for n, (_, (_, v)) in enumerate(of)})
        self.__dict__.pop("_ck_mem", None)

    def _ck_vector(self, model: str | None, key: str, t: float) -> np.ndarray | None:
        """What a marked frame looked like to `model`, for when its scene can't be asked."""
        try:
            at, V = self._ck_read()["of"].get(model or "", ({}, None))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            return None
        i = at.get(_at(key, t))
        return None if i is None else np.asarray(V[i], np.float32)

    # --- keeping them -------------------------------------------------------------------------

    def concept_frames_keep(self, only: set[str] | None = None, going: bool = False) -> dict:
        """Put aside what's missing for every frame you've marked, and drop what isn't marked any more
        (→ {"added", "back": found in a backup}). `only`: just these files, about to go; `going`: they're gone."""
        from ..cache import EmbeddingCache

        marks: dict[str, set[float]] = {}
        for x in self._cx_store():
            marks.setdefault(str(x.key), set()).add(round(float(x.time), 2))
        cache, main, clip = EmbeddingCache(self.cfg.embedding.cache_dir), self._model_name(), self._cx_clip_name()
        models, idx = [m for m in cache.models() if not m.startswith("_") and "@" not in m], self._hl_loaded(main)
        with self._ck_lock():
            try:
                was = self._ck_read()
            except (OSError, ValueError, KeyError, zipfile.BadZipFile):       # damaged: made again from what there is
                was = {"of": {}, "gone": set(), "none": set()}
            look = [k for k in marks if only is None or k in only]
            alive = {k for k in look if not models or any(cache._file(k, m).exists() for m in models)}
            gone = (was["gone"] - (alive - (only if going else set()))) | (set(look) if going else {k for k in look if k not in alive})
            of, none, added, back, snaps = {}, set(was["none"]), 0, 0, None
            for m in dict.fromkeys(x for x in (main, clip) if x):
                have, V = was["of"].get(m, ({}, None))
                new: dict[tuple, np.ndarray] = {}
                for k in look:
                    ts = [t for t in sorted(marks[k]) if (k, t) not in have and (m, k, t) not in none]
                    if not ts:
                        continue
                    got = self._ck_near(cache, k, m, ts)
                    if got is None and m == main and idx is not None and k in idx._key_rows:
                        got = [idx.vector_at(k, t) for t in ts]
                    if got is None and k not in alive and only is None:       # deleted before this was kept: a backup may have it
                        snaps = self._ck_snaps() if snaps is None else snaps
                        got = next((g for s in snaps if (g := self._ck_near(EmbeddingCache(s), k, m, ts)) is not None), None)
                        back += len(ts) if got is not None and m == main else 0
                        if got is None and snaps:
                            none |= {(m, k, t) for t in ts}
                    new.update({(k, t): np.asarray(v, np.float16) for t, v in zip(ts, got or ()) if v is not None})
                if new:
                    added += len(new)
                    W = np.stack(list(new.values()))
                    have, V = {**have, **{a: len(have) + i for i, a in enumerate(new)}}, W if V is None or not len(V) else np.concatenate([V, W])
                if V is not None:
                    of[m] = (have, V)
            of.update({m: x for m, x in was["of"].items() if m not in of})     # (another model's, from before)
            dropped = 0
            if only is None:
                gone &= set(marks)
                none = {(m, k, t) for m, k, t in none if t in marks.get(k, ()) and k in gone}
                for m, (have, V) in list(of.items()):
                    stay = [a for a in have if a[1] in marks.get(a[0], ())]
                    if len(stay) < len(have):
                        dropped += len(have) - len(stay)
                        of[m] = ({a: i for i, a in enumerate(stay)}, V[[have[a] for a in stay]])
            for k in gone - was["gone"]:
                self._ck_thumbs(k, marks.get(k, ()))
            if added or dropped or gone != was["gone"] or none != was["none"]:
                self._ck_write({"of": of, "gone": gone, "none": none})
            if only is None and dropped:
                self._ck_tidy(marks)
        if back:
            self._ck_learn_again({k for k in gone})
        return {"added": added, "back": back}

    def _ck_try(self, **k) -> None:
        """The same, where it mustn't stop anything else."""
        import logging

        try:
            self.concept_frames_keep(**k)
        except Exception:  # noqa: BLE001 — the next pass does it
            logging.getLogger("peaks.web").exception("keeping the concepts' examples")

    @staticmethod
    def _ck_near(cache, key: str, model: str, ts: list) -> list | None:
        """The frames nearest these times in a scene's own file; None when it hasn't got one."""
        try:
            times, vecs = cache.load_near(key, model, ts)
        except Exception:  # noqa: BLE001 — no such file, or it's being written
            return None
        return [v if abs(float(a) - t) <= CLOSE else None for a, v, t in zip(times, vecs, ts)] if len(times) else None

    def _ck_snaps(self) -> list[Path]:
        try:
            root = self.backup_root()
            return [p for s in self.list_snapshots() if (p := root / s["name"] / "embeddings").is_dir()]
        except Exception:  # noqa: BLE001 — the share isn't there: another time
            return []

    def _ck_learn_again(self, keys: set[str]) -> None:
        """Concepts that were taught without examples that are back: once more, with them. Not one you've marked as done."""
        with self._cx_lock():
            reg, mine = self._cx_reg(), {}
            for x in self._cx_store():
                n = mine.setdefault(x.profile, [0, False])
                n[0] += 1
                n[1] |= x.key in keys
            for slug, (n, has) in mine.items():
                rep = (reg.get(slug) or {}).get("report") or {}
                if has and slug in reg and not reg[slug].get("done") and rep and int(rep.get("yes") or 0) + int(rep.get("no") or 0) < n:
                    reg[slug]["relearn"] = True
            self._cx_save_reg(reg)

    # --- their pictures -----------------------------------------------------------------------

    def _ck_still(self, key: str, t: float) -> Path:
        return self._state_dir() / "concept_stills" / _safe(key) / f"{round(float(t), 2):g}.jpg"

    def concept_still(self, key: str, t: float) -> bytes | None:
        try:
            return self._ck_still(key, t).read_bytes() or None
        except OSError:
            return None

    def _ck_thumbs(self, key: str, ts) -> None:
        """Gone without a word: the pictures of it that were still around."""
        from .. import atomic

        for t in ts:
            if not self._ck_still(key, t).exists():
                data = next((d for n in (STILL, 320) if (d := self.frame_cached(key, t, n))), None)
                if data:
                    atomic.write_bytes(self._ck_still(key, t), data, fsync=False)

    def concept_frames_before_delete(self, rows: list[dict]) -> int:
        """These scenes are about to be deleted: keep what their marked frames look like, to the models and to you."""
        from .. import atomic
        from ..cache import path_key

        idx, paths = self._hl_loaded(self._model_name()), {}
        for r in rows:
            for k in (r.get("fingerprint"), path_key(r.get("path") or r["scene_id"]), idx.sid_key.get(str(r["scene_id"])) if idx is not None else None):
                if k:
                    paths[str(k)] = r.get("path")
        marks: dict[str, set[float]] = {}
        for x in self._cx_store():
            if str(x.key) in paths:
                marks.setdefault(str(x.key), set()).add(round(float(x.time), 2))
        if not marks:
            return 0
        self.concept_frames_keep(only=set(marks))
        n = 0
        for k, ts in marks.items():
            for t in sorted(ts)[:MOST]:
                p = self._ck_still(k, t)
                if p.exists():
                    continue
                try:
                    data = self.frame_cached(k, t, STILL) or self.frame_quick(k, paths[k], t, STILL) or self.frame_jpeg(paths[k], t, size=STILL)
                    atomic.write_bytes(p, data, fsync=False)
                    n += 1
                except Exception:  # noqa: BLE001 — a picture is extra: the example counts without it
                    continue
        return n

    def _ck_tidy(self, marks: dict[str, set[float]]) -> None:
        """Pictures of frames that aren't marked any more."""
        root = self._state_dir() / "concept_stills"
        want = {_safe(k): {f"{t:g}.jpg" for t in ts} for k, ts in marks.items()}
        for d in root.iterdir() if root.is_dir() else ():
            if d.name not in want:
                shutil.rmtree(d, ignore_errors=True)
                continue
            for f in d.glob("*.jpg"):
                if f.name not in want[d.name]:
                    f.unlink(missing_ok=True)

    # --- what the page says ---------------------------------------------------------------------

    def _ck_gone(self) -> tuple[set[str], set]:
        """(files whose scene was deleted, the frames of theirs that can still be learned from)."""
        try:
            d = self._ck_read()
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            return set(), set()
        return d["gone"], set(d["of"].get(self._model_name(), ({}, None))[0])
