"""How much each scene shows of each of your concepts, for the suggested grades (peaks.concept_grade).

The table (state/concept_grades.npz) is worked out behind the scenes, after the concepts
themselves (`highlights_warm`); a page only reads it. Flat scenes only: VR has a grade model
of its own. Frames within 2 s of one you marked don't count, or the scenes you taught a
concept from would look richer in it than any new scene can.

A deleted reject has no frames left, so before it goes the numbers of up to KEEP of its frames
are put aside (models/reject_frames/…, no pictures). Concepts can then learn from it like from
any other scene, the ones you make later included.

Each concept has two numbers a scene: its strongest tenth of frames (`A`) and all of them (`B`).
The second is offered for the ones you've sorted as looks or outfits.
"""

from __future__ import annotations

import zipfile

import numpy as np

from ..concept_grade import WHOLE
from .cxcheckup import shown
from .recipes import NEAR

KEEP = 100                 # frames of a reject
MOST = 1000                # rejects kept: the latest (about 0.4 MB each)
MOST_GRADED = 3000         # and graded scenes you turned down for the vault
GONE = "gone:"             # a deleted reject's row, by its file's fingerprint


def strongest(p: np.ndarray, skip: np.ndarray | None = None) -> float:
    """How much a scene shows of a concept: the average of its strongest tenth of frames."""
    if skip is not None and skip.any():
        p = p[~skip]
    if not len(p):
        return np.nan
    n = max(1, len(p) // 10)
    return float(np.partition(p, len(p) - n)[-n:].mean())


def both(p: np.ndarray, skip: np.ndarray | None = None) -> tuple[float, float]:
    """`strongest`, and how much the whole scene shows it: the average of all its frames."""
    if skip is not None and skip.any():
        p = p[~skip]
    return strongest(p), float(p.mean()) if len(p) else np.nan


class ConceptGradeMixin:
    def _cxg_path(self):
        return self._state_dir() / "concept_grades.npz"

    def _cxg_stamp(self):
        try:
            st = self._cxg_path().stat()
            return st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def _cxg_table(self) -> dict | None:
        """{"slugs", "sigs", "rows": {scene: row}, "A", "B": scene × concept (nan: not known)}, read again only when it changed."""
        sig = self._cxg_stamp()
        if sig is None:
            return None
        hit = self.__dict__.get("_cxg_mem")
        if hit is None or hit[0] != sig:
            try:
                with np.load(self._cxg_path()) as z:
                    d = {"slugs": [str(x) for x in z["slugs"]], "sigs": [str(x) for x in z["sigs"]], "model": str(z["model"]),
                         "scenes": [str(x) for x in z["scenes"]], "st": z["st"] if "st" in z.files else None, "A": z["A"], "B": z["B"] if "B" in z.files else None, "rows": {str(x): i for i, x in enumerate(z["scenes"])}}
            except (OSError, ValueError, KeyError, zipfile.BadZipFile):
                d = None
            hit = self._cxg_mem = (sig, d)
        d = hit[1]
        return d if d is not None and d["model"] == self._model_name() else None

    def _cxg_ver(self, model):
        """Suggestions made with an older table, or before you turned one of its concepts on or off,
        are made again; None when they don't use one."""
        got = getattr(model, "concepts", None)
        if not got:
            return None
        off = self._cx_off()
        off = sorted(off & {s.removesuffix(WHOLE) for s in got["step"].slugs}) if off else []
        return (*(self._cxg_stamp() or ()), *off) if off else self._cxg_stamp()

    def _cxg_rows(self, slugs: list[str], scenes: list, every: bool = False) -> np.ndarray:
        """Scene × `slugs` (+ WHOLE: of the whole scene) for these scenes; nan where it isn't known, and
        for a concept you turned off (unless `every`)."""
        out, t = np.full((len(scenes), len(slugs)), np.nan, np.float32), self._cxg_table()
        if t is not None:
            off = set() if every else self._cx_off()
            col, r = {s: i for i, s in enumerate(t["slugs"]) if s not in off}, np.array([t["rows"].get(str(s), -1) for s in scenes], int)
            for whole in (False, True):
                T = t["B" if whole else "A"]
                js = [j for j, s in enumerate(slugs) if s.endswith(WHOLE) == whole and s.removesuffix(WHOLE) in col]
                if js and T is not None and len(T):
                    out[:, js] = np.where(r[:, None] >= 0, T[np.ix_(r, [col[slugs[j].removesuffix(WHOLE)] for j in js])], np.nan)
        return out

    def _cxg_concepts(self) -> list[str]:
        """The ones that can count: flat, seen (not heard), and taught enough. One that's off is kept up
        to date too, so turning it on takes effect at once."""
        return [c["slug"] for c in self._visual_concepts() if not c["vr"] and c["trained"] and c["reliability"] != "needs more examples"]

    # --- made behind the scenes ------------------------------------------------------------

    def concept_grades_run(self) -> bool:
        """Bring the table up to date (→ did it change?). Only from frames already in memory; a
        concept that hasn't changed is only worked out for scenes that are new or changed."""
        from .. import atomic

        idx = self._hl_loaded(self._model_name())
        if idx is None or not idx.size:
            return False
        was, reg, store = self._cxg_table(), self._cx_reg(), self._cx_store()
        cs = self._cxg_concepts()
        side = self._cx_side(idx, False)
        keys = [(k, a, b) for k, (a, b) in sorted(idx._key_rows.items(), key=lambda kv: kv[1]) if b > a and side[a] and (idx.key_meta.get(k) or {}).get("scene_id") is not None]
        gone = self._cxg_kept()
        scenes = [str(idx.key_meta[k]["scene_id"]) for k, _, _ in keys] + [GONE + fp for fp in gone]
        A, B, sigs, todo = *(np.full((len(scenes), len(cs)), np.nan, np.float32) for _ in "AB"), [], []
        old = {} if was is None else {s: i for i, s in enumerate(was["slugs"])}
        row = np.array([-1 if was is None else was["rows"].get(s, -1) for s in scenes], int)
        n = len(keys)
        st, by_shape, by_both = self._cx_made_from(idx, [k for k, _, _ in keys], None if was is None else was["st"], row[:n])
        st = np.concatenate([st, np.zeros((len(gone), 4), np.int64)])          # (a deleted reject's frames never change)
        there = row[n:] >= 0
        for j, slug in enumerate(cs):
            can = self._hl_concept_sig(slug) is not None
            marks = sorted((x.key, round(float(x.time), 2)) for x in store.for_profile(slug))
            sig = self._hl_hash(self._cx_learned_sig(slug), self._cx_strict(slug, reg), marks) if can else None
            i = old.get(slug)
            if i is not None and (not can or (was["B"] is not None and was["sigs"][i] == sig)):      # the same, or can't be scored just now
                A[:, j], B[:, j] = self._cxg_rows([slug, slug + WHOLE], scenes, every=True).T
                new = ~np.r_[by_shape if self._cx_more(slug) is None else by_both, there] if can else np.zeros(len(scenes), bool)
                sigs.append(was["sigs"][i] if can or (by_both.all() and there.all()) else "")
            else:
                sigs.append(sig or "")
                new = np.full(len(scenes), can)
            if new.any():
                todo.append((j, new))
        if was is not None and not todo and was["scenes"] == scenes and was["slugs"] == cs:
            return False
        for j, new in todo:
            if not new[:n].any():
                continue
            p, near = self._fnd_probs(cs[j]), {}
            for x in store.for_profile(cs[j]):
                near.setdefault(x.key, []).append(float(x.time))
            for i in np.flatnonzero(new[:n]).tolist():
                k, a, b = keys[i]
                skip = None if k not in near else (np.abs(np.asarray(idx.times[a:b], np.float64)[:, None] - np.array(near[k])) <= NEAR).any(axis=1)
                A[i, j], B[i, j] = both(p[a:b], skip)
        for which in {tuple(new[n:].tolist()) for _, new in todo}:             # (concepts with the same ones to do, together)
            js, at = [j for j, new in todo if tuple(new[n:].tolist()) == which], np.flatnonzero(which)
            if len(at):
                A2, B2 = (np.full((len(at), len(cs)), np.nan, np.float32) for _ in "AB")
                self._cxg_gone({fp: f for x, (fp, f) in zip(which, gone.items()) if x}, [cs[j] for j in js], js, A2, B2, store, reg)
                A[np.ix_(n + at, js)], B[np.ix_(n + at, js)] = A2[:, js], B2[:, js]
        p = self._cxg_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with atomic.temp_for(p) as tmp, open(tmp, "wb") as fh:
            np.savez(fh, slugs=np.array(cs, dtype=str), sigs=np.array(sigs, dtype=str), scenes=np.array(scenes, dtype=str), model=np.array(self._model_name()), st=st, A=A, B=B)
        rep = self._tier_model_state()["report"] or {}
        if cs and all(sigs) and "concepts" not in rep:       # the first time they can count: no need to wait for more grades
            self._retrain_soon()
        return True

    # --- rejects that are gone ---------------------------------------------------------------

    def _cxg_keep_dir(self, graded: bool = False):
        from pathlib import Path

        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in self._model_name())
        return Path(self.cfg.modeling.dir) / ("graded_frames" if graded else "reject_frames") / safe

    def _cxg_kept(self) -> dict:
        """{fingerprint: file} of the rejects (and graded scenes) put aside that aren't in the library any more and
        that Peaks may learn from; the latest."""
        live, no = {str(r.get("fingerprint")) for r in self._catalogue_all()}, self._no_learn_fps()
        out = {}
        for graded, most in ((False, MOST), (True, MOST_GRADED)):
            d = self._cxg_keep_dir(graded)
            its = [p for p in d.glob("*.npz") if p.stem not in live and p.stem not in no] if d.is_dir() else []
            out.update({p.stem: p for p in sorted(its, key=lambda p: (-p.stat().st_mtime_ns, p.stem))[:most]})
        return out

    def _cxg_keep_rejects(self, rejects: list[dict], graded: bool = False) -> int:
        """About to be deleted: put aside what these rejects' frames look like to both picture
        models. Not done any earlier: while a scene is in the library its frames can be read."""
        from .. import atomic
        from ..tier_model import train_class

        idx, d, n = self._hl_loaded(self._model_name()), self._cxg_keep_dir(graded), 0
        if idx is None:
            return 0
        have, clip = {p.stem for p in d.glob("*.npz")} if d.is_dir() else set(), self._cx_clip_name()
        for r in rejects:
            if (r.get("tier") == "rejected") == graded or (graded and not train_class(r["tier"])) or not r.get("fingerprint") or r.get("no_learn") or r.get("vr"):
                continue
            fp, key = str(r["fingerprint"]), idx.sid_key.get(str(r["scene_id"]))
            a, b = idx._key_rows.get(key, (0, 0))
            if fp in have or b <= a or not fp.replace("-", "").replace("_", "").isalnum():
                continue
            at = np.unique(np.linspace(a, b - 1, min(KEEP, b - a)).round().astype(int))
            t = np.asarray(idx.times[at], np.float64)
            D = self._cx_clip_vectors(clip, [(key, float(x)) for x in t]) if clip else [None] * len(t)
            dim = next((len(v) for v in D if v is not None), 0)
            Y = np.stack([np.full(dim, np.nan, np.float16) if v is None else np.asarray(v, np.float16) for v in D]) if dim else np.zeros((len(t), 0), np.float16)
            d.mkdir(parents=True, exist_ok=True)
            with atomic.temp_for(d / f"{fp}.npz") as tmp, open(tmp, "wb") as fh:
                np.savez(fh, X=idx.take(at).astype(np.float16), Y=Y, t=t, key=np.array(key), clip=np.array(clip or ""))
            n += 1
        if n:
            for p in sorted(d.glob("*.npz"), key=lambda p: -p.stat().st_mtime_ns)[MOST_GRADED if graded else MOST:]:
                p.unlink(missing_ok=True)
        return n

    def _cxg_gone(self, gone: dict, slugs: list[str], cols: list[int], A: np.ndarray, B: np.ndarray, store, reg) -> None:
        """The same for deleted rejects, from the frames put aside, into `A` and `B`."""
        if not gone or not slugs:
            return
        its = [(j, self._cx_strict(s, reg), self._cx_probe(s), self._cx_more(s), store.for_profile(s)) for s, j in zip(slugs, cols)]
        for i, f in enumerate(gone.values()):
            try:
                with np.load(f) as z:
                    X, Y, t, key, clip = z["X"].astype(np.float32), z["Y"].astype(np.float32), z["t"], str(z["key"]), str(z["clip"])
            except (OSError, ValueError, KeyError, zipfile.BadZipFile):
                continue
            seen = np.isfinite(Y).all(axis=1) if Y.shape[1] and clip == self._cx_clip_name() else np.zeros(len(X), bool)
            for j, strict, probe, more, marks in its:
                if probe is None:
                    continue
                s = X @ probe[0] + probe[1]
                if more is not None:
                    s[seen] = X[seen] @ more["ws"] + (Y[seen] @ more["wd"] if seen.any() else 0.0) + more["b"]
                near = [float(x.time) for x in marks if x.key == key]
                A[i, j], B[i, j] = both(shown(1.0 / (1.0 + np.exp(-s)), strict), (np.abs(t[:, None] - np.array(near)) <= NEAR).any(axis=1) if near else None)

    # --- learned with the grades, and counted in ------------------------------------------------

    def _cxg_learn(self, P: np.ndarray, y: list[str], who: list, scenes: list, classes: list[str]) -> tuple[dict | None, dict]:
        """What each concept is worth, from the graded scenes (→ see `concept_grade.prove`; "at":
        which rows it used). `P`: verdicts that never saw the grade, `scenes`: ids, or GONE + fingerprint."""
        from ..concept_grade import prove
        from .concepts import OF_MOST

        t = self._cxg_table()
        off = self._cx_off()
        slugs = [s for s in t["slugs"] if s not in off] if t is not None else []
        if not slugs:
            return None, {"concepts_waiting": bool(set(self._cxg_concepts()) - off)}
        reg = self._cx_reg()
        cols = slugs + [s + WHOLE for s in slugs if t["B"] is not None and (reg.get(s) or {}).get("bucket") in OF_MOST]
        A = self._cxg_rows(cols, scenes)
        at = np.flatnonzero(np.isfinite(A).any(axis=1))
        many: dict[str, int] = {}
        for i in at:
            for p in (who[i] or {}).get("performers") or []:
                many[p] = many.get(p, 0) + 1
        voice = [max((who[i] or {}).get("performers") or [], key=lambda p: (many[p], p), default=f"scene {scenes[i]}") for i in at]
        got, rep = prove(P[at], A[at], [y[i] for i in at], np.array(voice, dtype=str), cols, classes)
        return (None if got is None else {**got, "at": at}), {**rep, "concepts": len(slugs)}

    def _cxg_apply(self, model, sids: list, P: np.ndarray) -> np.ndarray:
        """The grade model's probabilities, with your concepts counted in when they've earned it."""
        got = getattr(model, "concepts", None)
        if not got or not len(sids):
            return P
        return got["step"].apply(P, self._cxg_rows(got["step"].slugs, sids))

    def _cxg_explain(self, sid: str, a: str, b: str, ex: dict, honest: bool = True) -> dict:
        """The breakdown of a verdict, with what your concepts add to it."""
        got = getattr(self._tier_model_state()["model"], "concepts", None)
        if not got:
            return ex
        step = got["folds"][got["fold_of"][sid]] if honest and sid in got["fold_of"] else got["step"]
        h = dict(zip(step.classes, step.heights()))
        d = h.get(a, np.nan) - h.get(b, np.nan)
        A = self._cxg_rows(step.slugs, [sid])
        if not np.isfinite(d) or not np.isfinite(A).any():
            return ex
        parts, reg = {}, self._cx_reg()
        for s, x in zip(step.slugs, step.parts(A)[0] * d):
            parts[s.removesuffix(WHOLE)] = parts.get(s.removesuffix(WHOLE), 0.0) + float(x)
        top = [s for s in sorted(parts, key=lambda s: -abs(parts[s]))[:4] if abs(parts[s]) >= 0.01]
        g = {"group": "concepts", "push": round(sum(parts.values()), 4),
             "features": [{"name": (reg.get(s) or {}).get("name", s), "push": round(parts[s], 4)} for s in top]}
        return {**ex, "gap": round(ex["gap"] + g["push"], 4), "groups": [*ex["groups"], g]}
