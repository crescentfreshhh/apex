"""The second look, at work: for the concepts it helps, the best finds are looked at closely,
and the ones that don't hold up are set aside.

What it learns is what the test measured (`secondlook.Study`, `secondlook.closer`), from the
same marks. A concept uses it only when it did better on scenes held back while learning, and
that's asked again when its marks have changed by a fifth. Every other concept stays as it is.

What's set aside is left out where a concept's finds are listed (`concept_found`), and can be
looked through there. An answer of yours always wins. Teaching, the least sure, recipes and
suggested grades never go by it.

Kept (state/closer): what was decided (state.json) and, for a concept that uses it, each frame's
squares (maps/<concept>/), shrunk; so more teaching only learns again, and reads no video twice.
Pages only read what was decided."""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..atomic import edit_lock, write_json
from ..gpu import gpu_owned
from . import eyetest
from . import secondlook as sl
from .cxrule import VERSION as RULE

EYE = "v3"                 # the model that looks: it did better than the library's own
GROWN = 0.2                # marks changed by this share: ask again whether it helps
QUIET = 300.0              # seconds after your last answer, so it doesn't learn after every one
CHECK = 60.0               # after new scenes: how long the look at what they changed gets, before it's asked again
PER = 3                    # moments a scene, as they're listed


def grown(was, now) -> bool:
    return abs(sum(now) - sum(was)) >= GROWN * max(1, sum(was))


def _at(key, t) -> tuple[str, float]:
    return str(key), round(float(t), 2)


class CloserMixin:
    closer_after = 0.0         # when to look again at a concept you were teaching just now (0: none)

    # --- what's kept ---------------------------------------------------------------------

    def _cl_dir(self):
        return self._state_dir() / "closer"

    def _cl_state(self) -> dict:
        """{"model", "clip", "concepts": {slug: …}}, read again only when it changed. Not to be changed."""
        p = self._cl_dir() / "state.json"
        try:
            st = p.stat()
        except OSError:
            return {}
        sig, hit = (st.st_mtime_ns, st.st_size, st.st_ino), self.__dict__.get("_cl_mem")
        if hit is None or hit[0] != sig:
            try:
                d = json.loads(p.read_text())
            except (OSError, ValueError):
                d = {}
            hit = self._cl_mem = (sig, d if isinstance(d, dict) else {})
        return hit[1]

    def _cl_edit(self, fn) -> None:
        p = self._cl_dir() / "state.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        with edit_lock(p):
            d = json.loads(json.dumps(self._cl_state()))
            fn(d)
            write_json(p, d)

    def _cl_set(self, slug: str, **its) -> None:
        if slug in self._cx_reg():                     # (deleted meanwhile: nothing comes back)
            self._cl_edit(lambda d: d.setdefault("concepts", {}).setdefault(slug, {}).update(its))

    def _cl_recs(self) -> dict:
        """What was decided, by the models in use now."""
        d = self._cl_state()
        same = d.get("model") == self._model_name() and d.get("clip") == self._cx_clip_name()
        return (d.get("concepts") or {}) if same else {}

    def _cl_forget(self, slug: str) -> None:
        """This concept is gone."""
        if slug in (self._cl_state().get("concepts") or {}):
            self._cl_edit(lambda d: d["concepts"].pop(slug, None))
        shutil.rmtree(self._cl_dir() / "maps" / slug, ignore_errors=True)

    # --- the lists -------------------------------------------------------------------------

    def _cl_aside(self, slug: str, store=None) -> set:
        """{(key, time)} set aside for this concept, without what you've answered since."""
        rec = self._cl_recs().get(slug) or {}
        if self._cx_is_vr(slug) or rec.get("off") or not rec.get("helps") or not rec.get("aside"):
            return set()
        store = self._cx_store() if store is None else store
        if grown(rec["marks"], store.counts(slug)):    # too much was taught since: not to be trusted until it's looked again
            return set()
        return {_at(k, t) for k, t in rec["aside"]} - {_at(m.key, m.time) for m in store.for_profile(slug)}

    def _cl_rows(self, idx, frames) -> np.ndarray:
        """Where these frames are in the index (those that are)."""
        out = []
        for k, t in frames:
            a, b = idx._key_rows.get(k, (0, 0))
            if b > a:
                i = a + int(np.argmin(np.abs(np.asarray(idx.times[a:b], np.float32) - t)))
                if abs(float(idx.times[i]) - t) < 0.02:
                    out.append(i)
        return np.array(sorted(out), np.int64)

    # --- one concept's line ----------------------------------------------------------------

    def concept_closer(self, name_or_slug: str) -> dict:
        """{"state": "on" | "off" | "no" (it doesn't help) | "waiting" | "few" (not for this one), …}."""
        slug = self._cx_slug_of(name_or_slug)
        store = self._cx_store()
        n = store.counts(slug)
        if self._cx_is_vr(slug) or min(n) < sl.LEAST:
            return {"slug": slug, "state": "few"}
        rec = self._cl_recs().get(slug) or self._cl_tested(slug, n) or {}
        out = {"slug": slug, "error": self.__dict__.get("_cl_error")}
        if rec.get("off"):
            return {**out, "state": "off"}
        if "helps" not in rec or grown(rec["marks"], n) or (rec["helps"] and "aside" not in rec):
            return {**out, "state": "waiting"}
        if not rec["helps"]:
            return {**out, "state": "no"}
        return {**out, "state": "on", "checked": rec["checked"], "aside": len(self._cl_aside(slug, store)), "at": rec.get("at")}

    def concept_closer_set(self, name_or_slug: str, on: bool) -> dict:
        slug = self._cx_slug_of(name_or_slug)
        if self._cx_is_vr(slug):
            raise ValueError("the second look is for flat concepts")
        self._cl_fit()
        self._cl_set(slug, off=not on)
        self._cx_warm_soon()
        if not on:                                     # what was decided stays, for when you turn it on again
            shutil.rmtree(self._cl_dir() / "maps" / slug, ignore_errors=True)
        return self.concept_closer(slug)

    # --- what there is to do -----------------------------------------------------------------

    def _cl_fit(self) -> None:
        """Another model: what was decided and kept with the last one means nothing now."""
        d, now = self._cl_state(), {"model": self._model_name(), "clip": self._cx_clip_name()}
        if any(d.get(k, "") != v for k, v in now.items()):
            if d:
                shutil.rmtree(self._cl_dir() / "maps", ignore_errors=True)
            offs = {s: {"off": True} for s, r in (d.get("concepts") or {}).items() if r.get("off")}
            self._cl_edit(lambda x: (x.clear(), x.update(now, concepts=offs)))

    def _cl_tested(self, slug: str, n) -> dict | None:
        """The test's own answer for this concept, when it said no and that still stands."""
        d = self._sl_state()
        if (d.get("model"), d.get("clip")) != (self._model_name(), self._cx_clip_name()):
            return None
        c = next((c for c in (d.get("result") or {}).get("concepts") or [] if c["slug"] == slug), None)
        if c is None or (c.get("used") or {}).get(EYE) is not False:
            return None
        plan = next((p for p in d.get("concepts") or [] if p["slug"] == slug), None)
        was = [sum(plan["y"]), len(plan["y"]) - sum(plan["y"])] if plan else [c["yes"], c["no"]]
        return None if grown(was, [min(x, eyetest.MOST) for x in n]) else {"helps": False, "marks": list(n)}

    def _cl_sig(self, slug: str, marks) -> str:
        """What a verdict was made from, but for the library (`_cl_lib`): the marks and how strict it is."""
        return self._hl_hash(self._cl_msig(marks), self._cx_strict(slug), RULE, self._cx_secs(slug))

    def _cl_lib(self) -> str | None:
        """…and which frames there were to find."""
        return self._hl_frames_sig(self._model_name())

    def _cl_msig(self, marks) -> str:
        return self._hl_hash(sorted((*_at(m.key, m.time), int(m.label)) for m in marks))

    def _cl_todo(self) -> list[tuple[str, str]]:
        """[(concept, "ask" whether it helps | "again": it does, but there's something new)], in order."""
        todo, _, self.closer_after = self._cl_ahead()
        return todo

    def _cl_ahead(self) -> tuple[list, list, float]:
        """(what there is to do; the concepts `closer_check` has to go through first: only the library
        changed, so there's nothing to do unless that's among their best finds; when to look again at
        one you were teaching just now, 0: none)."""
        unchecked, after = [], 0.0
        if self._hl_loaded(self._model_name()) is None:
            return [], [], after
        store, recs, reg, now, out = self._cx_store(), self._cl_recs(), self._cx_reg(), time.time(), []
        gain = {c["slug"]: c["right"].get(EYE, 0) - c["today"] for c in (self._sl_state().get("result") or {}).get("concepts") or []
                if (c.get("used") or {}).get(EYE)}
        lib = self._cl_lib()
        for slug in reg:
            marks = [] if self._cx_is_vr(slug) else store.for_profile(slug)      # VR frames aren't what it was tested on
            n = [sum(int(m.label) == x for m in marks) for x in (1, 0)]
            rec = recs.get(slug) or self._cl_tested(slug, n) or {}
            if min(n) < sl.LEAST or rec.get("off") or self._cx_probe(slug) is None:
                continue
            ask = "helps" not in rec or grown(rec["marks"], n)
            if not ask:
                if not rec["helps"]:
                    continue
                # (a verdict from before the library was kept apart: the check says whether it still stands)
                same = rec.get("sig") == self._cl_sig(slug, marks) or ("lib" not in rec and rec.get("msig") == self._cl_msig(marks))
                if same and rec.get("lib") == lib:
                    continue
                if same and rec.get("new") != lib:
                    unchecked.append(slug)
                    continue
            quiet = max(float(m.ts or 0) for m in marks) + QUIET
            if now < quiet:
                after = min(after or quiet, quiet)
                continue
            if ask:
                out.append((0 if rec.get("helps") else 1, -gain.get(slug, 0.0), slug, "ask"))
            else:
                out.append((0, -gain.get(slug, 0.0), slug, "again"))
        return [(slug, what) for *_, slug, what in sorted(out)], unchecked, after

    def closer_due(self) -> bool:
        """Is there anything for the job? When new scenes have to be checked first, that starts by
        itself, and the scheduler asks again a little later (`closer_after`)."""
        todo, unchecked, self.closer_after = self._cl_ahead()
        if todo:
            return True
        if unchecked:
            self.closer_after = min(self.closer_after or float("inf"), time.time() + CHECK)
            lk = self.__dict__.setdefault("_cl_check_lk", threading.Lock())
            if not lk.locked():
                threading.Thread(target=self.closer_check, daemon=True, name="peaks-closer-check").start()
        return False

    def closer_check(self) -> int:
        """Only the library changed: are a concept's best finds still the ones that were looked at?
        Then its verdict stands; else it's for the job (→ how many are). No model, no video."""
        lk = self.__dict__.setdefault("_cl_check_lk", threading.Lock())
        if not lk.acquire(blocking=False):
            return 0
        try:
            new = 0
            for slug in self._cl_ahead()[1]:
                lib, marks, rec = self._cl_lib(), self._cx_store().for_profile(slug), self._cl_recs().get(slug) or {}
                if lib is None or rec.get("msig") != self._cl_msig(marks):
                    continue
                sig = self._cl_sig(slug, marks)
                try:
                    stands = self._cl_scored(slug) and rec.get("finds") == self._cl_fsig(self._cl_finds(slug))
                except Exception:  # noqa: BLE001 — can't tell: the job finds out
                    stands = False
                self._cl_set(slug, **({"sig": sig, "lib": lib} if stands else {"new": lib}))
                new += not stands
            return new
        finally:
            lk.release()

    def _cl_scored(self, slug: str) -> bool:
        """Can its finds be told by everything it learned from, without loading anything?"""
        idx = self._hl_loaded(self._model_name())
        return self._cx_more(slug) is None or self._cx_clip(load=False) is not None or (
            idx is not None and self._cx_kept_probs(slug, idx) is not None)

    # --- the job ---------------------------------------------------------------------------------

    @gpu_owned("closer", "Second look")
    def run_closer(self, job=None) -> dict:
        self._cl_error = None
        try:
            return self._cl_run(job)
        except Exception as exc:  # noqa: BLE001 — said on the concept's page too
            self._cl_error = str(exc)[:300]
            raise
        finally:
            self.__dict__.pop("_cl_eye", None)
            self._ey_free()
            self._cx_warm_soon()                       # what was set aside doesn't count any more, in the Catalogue either

    def _cl_run(self, job) -> dict:
        from .. import sampling

        log = job.log if job is not None else print
        stopped = lambda: job is not None and job.cancelled  # noqa: E731

        def stage(**p):
            if job is not None:
                job.progress = p

        def wait(**p):
            while sampling._watching() and not stopped():
                stage(**{**p, "stage": "paused while you watch"})
                time.sleep(1.0)
            return stopped()
        self._cl_fit()
        kept = {d.name for d in (self._cl_dir() / "maps").glob("*/")} | set(self._cl_state().get("concepts") or {})
        for slug in kept:                               # concepts that are gone, or VR
            if slug not in self._cx_reg() or self._cx_is_vr(slug):
                self._cl_forget(slug)
        todo, out = self._cl_todo(), {"looked": 0, "helps": 0, "aside": 0}
        paths = {str(r["scene_id"]): r["path"] for r in self._catalogue_all() if r.get("path")}
        for slug, what in todo:
            name = (self._cx_reg().get(slug) or {}).get("name") or slug
            got = self._cl_one(slug, what, name, paths, wait, stage, stopped, log)
            if got is None:
                if stopped():
                    return {**out, "stopped": True}
                continue                                # deleted or turned off meanwhile
            out["looked"] += 1
            out["helps"] += got["helps"]
            out["aside"] += len(got.get("aside") or ())
            log(f"{name}: {got['checked']} finds looked at, {len(got['aside'])} set aside" if got["helps"] else f"{name}: a second look doesn't help, so it isn't used")
        return out

    def _cl_marks(self, marks) -> list:
        """At most MOST of each, and mostly the same ones as there come to be more."""
        out = []
        for v in (1, 0):
            its = sorted((m for m in marks if int(m.label) == v), key=lambda m: hashlib.sha1(repr(_at(m.key, m.time)).encode()).digest())
            out += its[:eyetest.MOST]
        return out

    def _cl_one(self, slug, what, name, paths, wait, stage, stopped, log) -> dict | None:
        idx = self._hl_loaded(self._model_name())
        marks = self._cx_store().for_profile(slug)
        n = [sum(int(m.label) == x for m in marks) for x in (1, 0)]
        sig, lib, msig, was = self._cl_sig(slug, marks), self._cl_lib(), self._cl_msig(marks), self._cl_recs().get(slug) or {}
        if what == "again" and was.get("msig") == msig and was.get("finds") == self._cl_fsig(finds := self._cl_finds(slug)):
            self._cl_set(slug, sig=sig, lib=lib)       # new scenes, but none among its best
            return {**was, "sig": sig, "lib": lib}
        here = lambda: (r := self._cx_reg().get(slug)) is not None and not (self._cl_recs().get(slug) or {}).get("off")  # noqa: E731
        look = lambda frames, doing: self._cl_look(slug, frames, paths, wait, stage, lambda: stopped() or not here(), log, f"{name}: {doing}", idx)  # noqa: E731

        def no(why=None):
            shutil.rmtree(self._cl_dir() / "maps" / slug, ignore_errors=True)
            rec = {"helps": False, "marks": n, "sig": sig, "lib": lib, "msig": msig, "aside": [], "checked": 0, "why": why, "at": time.time()}
            self._cl_set(slug, **rec)
            return rec
        its = [(*_at(m.key, m.time), str(m.scene_id or (idx.key_meta.get(m.key) or {}).get("scene_id")), int(m.label)) for m in self._cl_marks(marks) if m.key in idx._key_rows]
        if not look([x[:3] for x in its], "learning where to look"):
            return None
        stage(stage=f"{name}: learning where to look")
        M = [self._cl_map(slug, *x[:2]) for x in its]
        S = [idx.vector_at(*x[:2]) for x in its]
        D = self._cx_clip_vectors(self._cx_clip_name(), [x[:2] for x in its]) if self._cx_clip_name() else [None] * len(its)
        y, on = np.array([x[3] for x in its]), np.array([len(m) > 0 and s is not None for m, s in zip(M, S)], bool)
        both = on & np.array([d is not None for d in D], bool)
        clip = all((y[both] == v).sum() >= sl.LEAST for v in (0, 1))          # as it's learned: by both models where it can be
        r = np.flatnonzero(both if clip else on)
        g = np.array([its[i][2] for i in r])
        if any((y[r] == v).sum() < sl.LEAST * 0.8 or len(set(g[y[r] == v])) < eyetest.SCENES for v in (0, 1)):
            return no("too few of its frames could be read")
        study = sl.Study(np.stack([S[i] for i in r]).astype(np.float32), np.stack([D[i] for i in r]).astype(np.float32) if clip else None, y[r], g)
        got = sl.closer(study, [M[i].astype(np.float32) for i in r], sl.HELPS if what == "ask" else sl.HELPS / 2)       # (one that uses it isn't dropped for a hair, but it still has to help)
        del M
        if got is None:
            return no()
        if not here() or stopped():
            return None
        self._cl_set(slug, helps=True, marks=n)
        finds = self._cl_finds(slug)
        if not look([(*_at(h.key, h.time), str(h.scene_id)) for h in finds], "looking at its best finds"):
            return None
        aside, seen = self._cl_sort(slug, finds, study, clip, got, idx)
        rec = {"helps": True, "marks": n, "sig": sig, "lib": lib, "msig": msig, "finds": self._cl_fsig(finds), "aside": aside, "checked": seen, "why": None, "at": time.time()}
        if not here():
            return None
        self._cl_set(slug, **rec)
        keep = {self._cl_file(slug, *_at(h.key, h.time)).name for h in finds} | {self._cl_file(slug, *x[:2]).name for x in its}
        for f in (self._cl_dir() / "maps" / slug).glob("*.npy"):              # off the list now; or unreadable: tried again next time
            if f.name not in keep or f.stat().st_size < 1000:
                f.unlink(missing_ok=True)
        return rec

    def _cl_finds(self, slug: str) -> list:
        """What's listed first: every scene's best before anyone's second."""
        clip = self._cx_clip_name()
        if not self._cl_scored(slug):
            self._cx_load_clip(clip)                   # it goes by both models, as on its page
        return self.concept_found(slug, top_k=sl.FINDS, per_scene=PER, closer="no")[0]

    def _cl_fsig(self, finds) -> str:
        return self._hl_hash(sorted(_at(h.key, h.time) for h in finds))

    def _cl_sort(self, slug, finds, study, clip, got, idx) -> tuple[list, int]:
        """(the finds that don't hold up, how many were looked at)."""
        says, cut = got
        name, yes, aside, seen = self._cx_clip_name(), self._cx_store().labeled_ids(slug), [], 0
        for j in range(0, len(finds), sl.CHUNK):
            its = [_at(h.key, h.time) for h in finds[j:j + sl.CHUNK]]
            M = [self._cl_map(slug, *x) for x in its]
            S = [idx.vector_at(*x) for x in its]
            D = self._cx_clip_vectors(name, its) if clip else [0] * len(its)
            on = [i for i in range(len(its)) if len(M[i]) and S[i] is not None and D[i] is not None]
            if not on:
                continue
            p = study.says(np.stack([S[i] for i in on]).astype(np.float32), np.stack([D[i] for i in on]).astype(np.float32) if clip else None)
            v = says(p, [M[i].astype(np.float32) for i in on])
            seen += len(on)                            # (a looser setting lists more than this was measured on: those stay)
            aside += [list(its[i]) for i, a, b in zip(on, p, v) if a > 0 and b < cut and its[i] not in yes]
        return aside, seen

    # --- the frames' squares ---------------------------------------------------------------------

    def _cl_file(self, slug: str, key: str, t: float):
        return self._cl_dir() / "maps" / slug / (hashlib.sha1(f"{key}|{t:.2f}".encode()).hexdigest()[:20] + ".npy")

    def _cl_map(self, slug: str, key: str, t: float) -> np.ndarray:
        try:
            return np.load(self._cl_file(slug, key, t))
        except (OSError, ValueError, EOFError):
            return np.zeros((0, sl.DIM), np.float16)

    def _cl_look(self, slug, frames, paths, wait, stage, stopped, log, doing: str, idx) -> bool:
        """Every one of these frames' squares, read off the videos where they aren't kept yet.
        False when it was stopped. A frame that can't be read is kept as nothing."""
        from .hear import SenseRun

        todo = [x for x in dict.fromkeys(frames) if not self._cl_file(slug, *x[:2]).exists()]
        if not todo:
            return not stopped()
        eye = self.__dict__.get("_cl_eye")
        if eye is None:
            stage(stage="getting the model ready")
            eye = self._cl_eye = {"m": self._ey_model(EYE), "size": [sl.BATCH]}
        run, t0, paused = SenseRun(), time.time(), 0.0
        (self._cl_dir() / "maps" / slug).mkdir(parents=True, exist_ok=True)

        def grab(x):
            try:
                return self._ey_frame(paths[x[2]], x[1]).convert("RGB")
            except Exception as exc:  # noqa: BLE001 — one bad video doesn't end it
                return exc

        def see(ims):
            return self._sl_see(eye["m"], EYE, ims, eye["size"], [])
        with ThreadPoolExecutor(eyetest.GRABS) as pool:
            mu, W = self._cl_by(idx, paths, pool, grab, see, wait, stage)
            if mu is None:
                return False
            for j in range(0, len(todo), sl.BATCH):
                w0 = time.time()
                if wait(done=j, total=len(todo)) or stopped():
                    return False
                paused += time.time() - w0
                some = todo[j:j + sl.BATCH]
                ims = list(pool.map(grab, some))
                for x, im in zip(some, ims):
                    if not isinstance(im, Exception):
                        run.ok()
                    elif run.fail(x[2], im):
                        raise RuntimeError(run.stopped) from im
                on = [i for i, im in enumerate(ims) if not isinstance(im, Exception)]
                maps = dict(zip(on, see([ims[i] for i in on]))) if on else {}
                for i, x in enumerate(some):
                    f = self._cl_file(slug, *x[:2])
                    tmp = f.with_suffix(".tmp")
                    with open(tmp, "wb") as fh:
                        np.save(fh, sl.shrink(maps[i], mu, W) if i in maps else np.zeros((0, W.shape[1]), np.float16))
                    tmp.replace(f)
                done = j + len(some)
                stage(stage=doing, done=done, total=len(todo), eta_s=round((time.time() - t0 - paused) / done * (len(todo) - done)))
        if run.failed:
            log(f"{doing}: {run.failed} frames couldn't be read — {'; '.join(run.errors)}")
        return True

    def _cl_by(self, idx, paths, pool, grab, see, wait, stage) -> tuple:
        """How squares are shrunk: settled once, from moments nobody marked."""
        f = self._cl_dir() / "maps" / "by.npz"
        if not f.exists():
            some, its = [], self._sl_ordinary(idx, paths)
            for j in range(0, len(its), sl.BATCH):
                if wait(done=j, total=len(its)):
                    return None, None
                stage(stage="getting to know your library", done=j, total=len(its))
                ims = [im for im in pool.map(grab, its[j:j + sl.BATCH]) if not isinstance(im, Exception)]
                some += [M.astype(np.float16) for M in see(ims)] if ims else []
            mu, W = sl.shrinker(some)
            self._sl_save(f, mu=mu, W=W)
        with np.load(f) as z:
            return z["mu"], z["W"]
