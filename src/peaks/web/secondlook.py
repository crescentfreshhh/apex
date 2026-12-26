"""The second look, put to the test: would looking closely at what a concept finds sort the
wrong finds out? One run, one answer, on the yes and no marks there already are.

Peaks keeps one summary of a frame, and a small detail gets lost in it. The model also sees
every little square of the frame (`Embedder.embed_map`), which takes hundreds of times the
space, so that can't be kept for a whole library. It could be looked at for a concept's best
finds, though. Here every concept with enough marks learns which squares give it away
(`look_for`: nobody says where to look), the answer's blended with today's score, and that's
compared with today alone on scenes neither has learned from.

A concept only uses it when it helped on scenes held back while learning; whether that choice
was right is again measured on others. It lives in its own folder (state/secondlook) and
changes no concept, mark, score or frame of the library.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import cores
from ..atomic import edit_lock, write_json
from ..gpu import gpu_owned
from . import eyetest
from .concepts import learn, learn_both
from .lab import sign_test_p

LEAST = 60                 # yes and no marks each before a concept takes part
FEWEST = 5                 # concepts: fewer can't tell luck from better
RANDOM = 300               # moments nobody marked: what squares are usually like, to shrink them by
DIM = 128                  # numbers kept of a square
CHUNK, BATCH = 64, 8       # frames saved at a time, and looked at at a time
LOOKS = {"dino": 364, "v3": 416}       # each model, and the short side it's shown: 26 squares either way
WIN, SURE = 0.03, 0.05     # what it takes: this much more often right, this unlikely to be luck,
KEPT, REMOVED = 0.95, 0.25             # …this many of the right finds still there, this many of the wrong ones gone,
FINE, HARM = 0.85, 0.03                # …and no concept that's fine today clearly worse
HELPS = 0.02               # a concept uses it when it's this much better while learning
LOSE = 0.01                # of the right finds, the share the cut may cost while learning
SQUARES, TURNS, HOLD = 3, 8, 0.3       # a frame goes by this many squares; how it learns which
FINDS = 500                # a concept's best finds, for the estimate


# --- where to look -----------------------------------------------------------------------------

def balanced(right: np.ndarray, y: np.ndarray) -> float:
    return float((right[y == 1].mean() + right[y == 0].mean()) / 2)


def look_for(maps: list, y: np.ndarray):
    """Learn which squares give a concept away → fn(maps) = how sure, frame by frame.

    A frame goes by its few squares that look most like it. Which those are depends on what's
    been learned, and the other way round: so it starts from the whole frame, and takes turns."""
    from sklearn.linear_model import LogisticRegression

    def few(ms, w):
        out = np.empty((len(ms), len(w)), np.float32)
        for i, m in enumerate(ms):
            n = min(SQUARES, len(m))
            out[i] = m[np.argpartition(m @ w, -n)[-n:]].mean(axis=0)
        return out

    def fit(X):
        c = LogisticRegression(C=HOLD, class_weight="balanced", max_iter=2000).fit(X * 3, y)
        return (c.coef_[0] * 3).astype(np.float32), float(c.intercept_[0])
    w, b = fit(np.stack([m.mean(axis=0) for m in maps]) * 3)
    for _ in range(TURNS):
        w, b = fit(few(maps, w))
    return lambda ms: few(ms, w) @ w + b


def today(Xs, Xd, y, groups, eyes: str | None = None):
    """What the concept learns today → (fn(rows of Xs, of Xd), which models it goes by)."""
    if Xd is not None:
        m = learn_both(Xs, Xd, y, groups) if eyes is None else learn_both(Xs, Xd, y, groups, eyes, len(y))
        if m["eyes"] != "shape":
            return (lambda s, d: s @ m["ws"] + d @ m["wd"] + m["b"]), m["eyes"]
    w, b = learn(Xs, y)
    return (lambda s, d: s @ w + b), "shape"


class Blend:
    """Today's score and the second look's, weighed on frames neither had learned from."""

    def __init__(self, a, b, y):
        self.at = [(float(v.mean()), float(v.std()) or 1.0) for v in (a, b)]
        Z = self._z(a, b)
        w, self.b = learn(Z, y)
        self.w = np.maximum(w, 0.0)                      # neither ever counts backwards
        if (w < 0).any():
            self.b = learn((Z @ self.w)[:, None], y)[1] if self.w.any() else 0.0

    def _z(self, a, b):
        return np.stack([(v - m) / s for v, (m, s) in zip((a, b), self.at)], axis=1)

    def __call__(self, a, b):
        return self._z(a, b) @ self.w + self.b


class Study:
    """What a concept learns from these marks today (`says`), and how each of them scored with a
    version that hadn't seen its scene: that's what a closer look has to beat."""

    def __init__(self, Xs, Xd, y, groups):
        pick = lambda i: None if Xd is None else Xd[i]  # noqa: E731
        self.y, (self.says, eyes) = y, today(Xs, Xd, y, groups)
        self.inner, z, ok = eyetest.folds(y, groups), np.zeros(len(y)), np.zeros(len(y), bool)
        for a, b in self.inner:
            z[b], ok[b] = today(Xs[a], pick(a), y[a], groups[a], eyes)[0](Xs[b], pick(b)), True
        self.k = np.flatnonzero(ok)
        self.z = z


def closer(study: Study, maps: list, helps: float = HELPS):
    """(fn(today's scores, maps) → the blended score, the cut below which a find is set aside),
    or None when looking closely doesn't help this concept."""
    y, k, q = study.y, study.k, np.zeros(len(study.y))
    if not len(k):
        return None
    for a, b in study.inner:
        q[b] = look_for([maps[i] for i in a], y[a])([maps[i] for i in b])
    z, q, y = study.z[k], q[k], y[k]
    blend = Blend(z, q, y)
    s = blend(z, q)
    if balanced((s > 0) == (y == 1), y) - balanced((z > 0) == (y == 1), y) < helps:
        return None
    look, good = look_for(maps, study.y), s[(y == 1) & (z > 0)]
    return lambda p, ms: blend(p, look(ms)), float(np.quantile(good, LOSE)) if len(good) else -np.inf


def one_concept(Xs, Xd, maps: dict, y, groups, stopped=lambda: False) -> dict | None:
    """A concept judged with every option: {"today": which marks it gets right, "found": which it
    says yes to, options: {o: {"hit", "keep", "used"}}}. `maps`: {option: each mark's map}."""
    out = {"today": np.zeros(len(y), bool), "found": np.zeros(len(y), bool),
           "options": {o: {"hit": np.zeros(len(y), bool), "keep": np.ones(len(y), bool), "used": 0} for o in maps}}
    fs, seen = eyetest.folds(y, groups), np.zeros(len(y), bool)
    for tr, te in fs:
        seen[te] = True
        study = Study(Xs[tr], None if Xd is None else Xd[tr], y[tr], groups[tr])
        p = study.says(Xs[te], None if Xd is None else Xd[te])
        out["today"][te], out["found"][te] = (p > 0) == (y[te] == 1), p > 0
        for o, M in maps.items():
            if stopped():
                return None
            got, better = out["options"][o], closer(study, [M[i] for i in tr])
            if better is None:
                got["hit"][te] = out["today"][te]
                continue
            v = better[0](p, [M[i] for i in te])
            got["hit"][te], got["keep"][te] = (v > 0) == (y[te] == 1), v >= better[1]
            got["used"] += 1
    if not seen.all() or not fs:
        raise ValueError("its marks are from too few scenes")
    for got in out["options"].values():
        got["used"] = got["used"] * 2 > len(fs)
    return out


def shrinker(some: list) -> tuple[np.ndarray, np.ndarray]:
    """How to shrink a square to DIM numbers, from maps of ordinary moments."""
    rng, X = np.random.default_rng(2), []
    for M in some:
        M = M.reshape(-1, M.shape[-1])
        X.append(M[rng.choice(len(M), min(64, len(M)), replace=False)])
    if not X:
        raise RuntimeError("none of the frames could be read")
    X = np.concatenate(X).astype(np.float32)
    mu = X.mean(axis=0)
    return mu, np.linalg.eigh((X - mu).T @ (X - mu))[1][:, ::-1][:, :DIM].astype(np.float32)


def shrink(M: np.ndarray, mu: np.ndarray, W: np.ndarray) -> np.ndarray:
    v = (M.reshape(-1, M.shape[-1]) - mu) @ W
    return (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)).astype(np.float16)


def judge(rows: list[dict], cost: dict) -> dict:
    """What the concepts say. `rows`: `one_concept`'s answers with "y", "scene" and "name";
    `cost`: {option: seconds a find}."""
    opts = list(rows[0]["options"]) if rows else []
    was = [balanced(r["today"], r["y"]) for r in rows]
    out = {"today": float(np.mean(was)) if rows else 0.0, "options": {}, "best": None, "few": len(rows) < FEWEST}
    if not opts:
        return out
    now = {o: [balanced(r["options"][o]["hit"], r["y"]) for r in rows] for o in opts}
    chance = eyetest.luck([{"right": {"today": 0, **dict.fromkeys(opts, 0)}, "y": r["y"], "scene": r["scene"],
                            "hit": {"today": r["today"], **{o: r["options"][o]["hit"] for o in opts}}} for r in rows])
    for o in opts:
        d = np.array(now[o]) - was
        up, down = int((d > 1e-9).sum()), int((d < -1e-9).sum())
        good, bad, kept, gone, hurt = 0, 0, 0, 0, []
        for r, a, b in zip(rows, was, now[o]):
            g, w, keep = r["found"] & (r["y"] == 1), r["found"] & (r["y"] == 0), r["options"][o]["keep"]
            good, bad, kept, gone = good + int(g.sum()), bad + int(w.sum()), kept + int((g & keep).sum()), gone + int((w & ~keep).sum())
            h = r["options"][o]["hit"]
            if a >= FINE and a - b > HARM and sign_test_p(int((r["today"] & ~h).sum()), int((h & ~r["today"]).sum())) < SURE:
                hurt.append(r["name"])
        t = {"right": float(np.mean(now[o])), "gain": float(d.mean()), "better": up, "worse": down, "luck": float(chance[o]),
             "kept": kept / good if good else None, "removed": gone / bad if bad else None, "used": sum(r["options"][o]["used"] for r in rows)}
        t["seconds"], why = t["used"] * FINDS * cost.get(o, 0.0), []
        if t["gain"] < WIN:
            why.append(f"{100 * t['gain']:+.1f} points better, and it takes {100 * WIN:.0f}")
        elif t["luck"] >= SURE or sign_test_p(up, down) >= SURE:
            why.append("it could still be luck")
        if (t["kept"] or 0) < KEPT:
            why.append(f"it would lose {100 * (1 - (t['kept'] or 0)):.0f}% of the right finds")
        if (t["removed"] or 0) < REMOVED:
            why.append(f"it would take out only {100 * (t['removed'] or 0):.0f}% of the wrong ones")
        if hurt:
            why.append(f"it made {', '.join(hurt[:3])} clearly worse")
        t["why"], out["options"][o] = why, t
    won = [o for o in opts if not out["options"][o]["why"]] if not out["few"] else []
    top = max((out["options"][o]["right"] for o in won), default=0.0)
    out["best"] = min((o for o in won if out["options"][o]["right"] >= top - eyetest.CLOSE), key=lambda o: cost.get(o, 0.0), default=None)
    return out


class SecondLookMixin:
    # --- what's kept ---------------------------------------------------------------------

    def _sl_dir(self):
        return self._state_dir() / "secondlook"

    def _sl_state(self) -> dict:
        try:
            d = json.loads((self._sl_dir() / "test.json").read_text())
        except (OSError, ValueError):
            d = {}
        return d if isinstance(d, dict) else {}

    def _sl_edit(self, fn) -> dict:
        p = self._sl_dir() / "test.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        with edit_lock(p):
            d = self._sl_state()
            fn(d)
            write_json(p, d)
        return d

    def _sl_marks(self) -> list[dict]:
        """The concepts that take part: flat, with enough of both."""
        return [c for c in self._ey_marks() if not c["vr"] and min(sum(int(m.label) == v for m in c["marks"]) for v in (0, 1)) >= LEAST]

    # --- the page --------------------------------------------------------------------------

    def second_look(self) -> dict:
        d = self._sl_state()
        out = {"started": bool(d.get("frames")), "error": d.get("error"), "result": d.get("result")}
        if not d.get("result"):
            cx = self._sl_marks()
            n = len({(m.key, round(float(m.time), 2)) for c in cx for m in c["marks"]})
            out.update(concepts=len(cx), marks=n, least=LEAST, fewest=FEWEST, gb=round((n + RANDOM) * (26 * 46 * DIM * 2 * len(LOOKS) + 2e5) / 1e9, 1))
        return out

    def second_look_delete(self) -> dict:
        shutil.rmtree(self._sl_dir(), ignore_errors=True)
        return {"deleted": True}

    # --- the job --------------------------------------------------------------------------

    @gpu_owned("secondlook", "Second look test")
    def run_second_look(self, job=None) -> dict:
        try:
            return self._sl_run(job)
        except Exception as exc:  # noqa: BLE001 — said on the card too
            said = str(exc)
            self._sl_edit(lambda d: d.__setitem__("error", said))
            raise

    def _sl_plan(self, idx) -> dict:
        """Which frames, for which concepts: settled once, so marks you make meanwhile don't move it."""
        paths = {str(r["scene_id"]): r["path"] for r in self._catalogue_all() if r.get("path")}
        frames, at, cx = [], {}, []
        for c in self._sl_marks():
            rows, y = [], []
            for m in c["marks"]:
                s = str(m.scene_id or idx.key_meta.get(m.key, {}).get("scene_id"))
                if m.key not in idx._key_rows or s not in paths:
                    continue
                f = (m.key, round(float(m.time), 2))
                if f not in at:
                    at[f] = len(frames)
                    frames.append([f[0], f[1], s])
                rows.append(at[f])
                y.append(int(m.label))
            cx.append({"slug": c["slug"], "name": c["name"], "rows": rows, "y": y})
        if not cx:
            raise RuntimeError(f"this needs flat concepts with at least {LEAST} yes and {LEAST} no marks each. Teach one a little further first")
        n = len(frames)
        frames += [list(f) for f in self._sl_ordinary(idx, paths) if f[:2] not in at]          # never one you marked
        return {"frames": frames, "marked": n, "concepts": cx, "paths": {s: paths[s] for s in {f[2] for f in frames}}, "model": self._model_name(), "clip": self._cx_clip_name()}

    def _sl_ordinary(self, idx, paths) -> list[tuple]:
        """Moments at random, each from another flat scene: [(key, time, scene)]."""
        side, rng, out = self._cx_side(idx, False), np.random.default_rng(1), []
        pool = [(k, a, b) for k, (a, b) in idx._key_rows.items() if b > a and side[a] and str((idx.key_meta.get(k) or {}).get("scene_id")) in paths]
        for i in rng.permutation(len(pool))[:RANDOM]:
            k, a, b = pool[i]
            out.append((k, round(float(idx.times[rng.integers(a, b)]), 2), str(idx.key_meta[k]["scene_id"])))
        return out

    def _sl_run(self, job) -> dict:
        from .. import sampling

        log = job.log if job is not None else print
        stopped = lambda: job is not None and job.cancelled  # noqa: E731

        def stage(**p):
            if job is not None:
                job.progress = p

        def wait(**p):
            while sampling._watching() and not stopped():
                stage(stage="paused while you watch", **p)
                time.sleep(1.0)
            return stopped()
        d, at = self._sl_state(), self._sl_dir()
        if d.get("result"):
            raise RuntimeError("the second look test is done — delete its data to run it again")
        idx = self._hl_loaded(self._model_name())
        if idx is None or idx.size == 0:
            raise RuntimeError("Peaks is still loading your library's frames — try again in a few minutes")
        if not self._model_name().startswith("dinov2"):
            raise RuntimeError("this test looks closer with DINOv2, and your library isn't on it")
        plan = d if d.get("frames") else self._sl_plan(idx)
        if plan["model"] != self._model_name() or plan["clip"] != self._cx_clip_name():
            raise RuntimeError("a picture model was switched since the test began — delete its data and start again")
        self._sl_edit(lambda s: (s.update(plan), s.pop("error", None)))
        for x in ("frames", "maps"):
            (at / x).mkdir(parents=True, exist_ok=True)
        n = len(plan["frames"])
        parts = [range(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]
        have = lambda which, p: (at / "maps" / f"{which}-{p[0]}.npz").exists()  # noqa: E731
        pic = lambda i: at / "frames" / f"{i}.jpg"  # noqa: E731
        if any(not have(w, p) for w in LOOKS for p in parts):
            t0, todo = time.time(), sum(not pic(i).exists() for i in range(n))
            if self._ey_read(plan, pic, wait, stage, log, "second look test"):
                return {"stopped": True}
            if todo:
                each = (time.time() - t0) / todo
                self._sl_edit(lambda s: s.setdefault("cost", {}).setdefault("read", each))
        skipped = dict(d.get("skipped") or {})
        for which in LOOKS:
            todo = [p for p in parts if not have(which, p)]
            if todo:
                stage(stage="getting a model ready", model=which)
                try:
                    got = self._sl_look(which, todo, plan, pic, wait, stage, stopped, len(parts), idx)
                except Exception as exc:  # noqa: BLE001
                    if which == "dino":
                        raise
                    skipped[which] = str(exc)[:400]    # a newcomer that can't be had doesn't end the test
                    log(f"second look test: without {which} — {exc}")
                    continue
                if got:
                    return {"stopped": True}
            skipped.pop(which, None)
        self._sl_edit(lambda s: s.update(skipped=skipped))
        res = self._sl_answer(plan, parts, skipped, stage, stopped, idx)
        if res is None:
            return {"stopped": True}
        self._sl_edit(lambda s: s.update(result=res))
        for x in ("frames", "maps"):                   # looked at: not needed any more
            shutil.rmtree(at / x, ignore_errors=True)
        return {"concepts": len(res["concepts"]), "best": res["best"]}

    def _sl_look(self, which, todo, plan, pic, wait, stage, stopped, total, idx) -> bool:
        """One model's maps of the frames, shrunk and saved as it goes. True when it was stopped."""
        from PIL import Image

        def load(i):
            if not pic(i).exists():
                return None
            with Image.open(pic(i)) as im:
                return im.convert("RGB")

        m, spent, at, size = self._ey_model(which), [], self._sl_dir() / "maps", [BATCH]
        see = lambda ims: self._sl_see(m, which, ims, size, spent)  # noqa: E731
        try:
            with ThreadPoolExecutor(eyetest.GRABS) as pool:
                if which == "dino":
                    self._sl_same(m, plan, [(i, im) for i, im in enumerate(pool.map(load, range(min(plan["marked"], 48)))) if im is not None], idx)
                f = at / f"{which}-by.npz"
                if not f.exists():                     # what squares are usually like: from moments nobody marked
                    some, its = [], list(range(plan["marked"], len(plan["frames"]))) or list(range(plan["marked"]))
                    for j in range(0, len(its), CHUNK):
                        if wait(model=which, done=0, total=total):
                            return True
                        some += [M.astype(np.float16) for M in see([im for im in pool.map(load, its[j:j + CHUNK]) if im is not None])]
                    mu, W = shrinker(some)
                    del some
                    self._sl_save(f, mu=mu, W=W)
                with np.load(f) as z:
                    mu, W = z["mu"], z["W"]
                for j, p in enumerate(todo):
                    if wait(model=which, done=total - len(todo) + j, total=total):
                        return True
                    ims = list(pool.map(load, p))
                    on = [i for i, im in enumerate(ims) if im is not None]
                    got: dict = {}
                    for k in range(0, len(on), BATCH):
                        for i, M in zip(on[k:k + BATCH], see([ims[i] for i in on[k:k + BATCH]])):
                            got[i] = shrink(M, mu, W)
                        stage(stage="looking", model=which, done=total - len(todo) + j + (k + BATCH) / max(1, len(on) + BATCH), total=total)
                        if k + BATCH < len(on) and stopped():
                            return True
                    none = np.zeros((0, W.shape[1]), np.float16)
                    self._sl_save(at / f"{which}-{p[0]}.npz", n=np.array([len(got.get(i, none)) for i in range(len(p))]),
                                  M=np.concatenate([got.get(i, none) for i in range(len(p))]))
        finally:
            del m
            self._ey_free()
            if spent:
                self._sl_edit(lambda s: s.setdefault("cost", {}).__setitem__(which, float(np.median(spent[1:] or spent))))
        return False

    def _sl_see(self, m, which: str, ims: list, size: list, spent: list) -> list:
        """The maps of these frames, `size[0]` at a time: fewer when they don't fit the card."""
        out: list = []
        while len(out) < len(ims):
            try:
                t0, some = time.time(), ims[len(out):len(out) + size[0]]
                out += m.embed_map(some, LOOKS[which])
                spent.append((time.time() - t0) / len(some))
            except RuntimeError as exc:
                if "out of memory" not in str(exc) or size[0] == 1:
                    raise
                size[0] = max(1, size[0] // 2)
                self._ey_free()
        return out

    @staticmethod
    def _sl_save(f, **its) -> None:
        tmp = f.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, **its)
        tmp.replace(f)

    def _sl_same(self, m, plan, its, idx) -> None:
        """These must be the frames the library saw, or nothing measured on them would hold."""
        near = []
        for (i, _), v in zip(its, m.embed_images([im for _, im in its]) if its else ()):
            was = idx.vector_at(*plan["frames"][i][:2])
            if was is not None:
                near.append(float(v @ was))
        if not near or np.median(near) < eyetest.SAME:
            raise RuntimeError(f"the frames the test read don't match the library's ({np.median(near) if near else 0:.2f} alike, {eyetest.SAME} needed), "
                               "so it stopped: its answer wouldn't mean anything")

    def _sl_answer(self, plan, parts, skipped, stage, stopped, idx) -> dict | None:
        at, opts = self._sl_dir() / "maps", [w for w in LOOKS if w not in skipped]
        n = plan["marked"]
        ok, of = np.ones(n, bool), {}                  # where each frame's squares are
        for w in opts:
            of[w] = []
            for p in parts:
                with np.load(at / f"{w}-{p[0]}.npz") as z:
                    e = np.cumsum(np.r_[0, z["n"]])
                of[w] += [(p[0], int(a), int(b)) for a, b in zip(e, e[1:])]
            ok &= np.array([b > a for _, a, b in of[w][:n]])
        frames = [(k, float(t)) for k, t, _ in plan["frames"][:n]]
        S = [idx.vector_at(k, t) for k, t in frames]
        ok &= np.array([v is not None for v in S])
        D = self._cx_clip_vectors(plan["clip"], frames) if plan["clip"] else [None] * n
        gate, done, lk, total = threading.BoundedSemaphore(4), [0], threading.Lock(), len(plan["concepts"])     # (their maps are big: a few in memory at a time)
        stage(stage="comparing", done=0, total=total)

        def one(c):
            r, y = np.array(c["rows"], int), np.array(c["y"], int)
            r, y = r[ok[r]], y[ok[r]]
            both = np.array([D[i] is not None for i in r], bool)
            if all((y[both] == v).sum() >= LEAST for v in (0, 1)):         # as it's learned: by both models where it can be
                r, y = r[both], y[both]
                Xd = np.stack([D[i] for i in r]).astype(np.float32)
            else:
                Xd = None
            g = np.array([plan["frames"][i][2] for i in r])
            if any((y == v).sum() < LEAST * 0.8 or len(set(g[y == v])) < eyetest.SCENES for v in (0, 1)):
                return "few"                           # too many of its frames couldn't be read
            with gate:
                if stopped():
                    return None
                maps = {}
                for w in opts:
                    maps[w] = [None] * len(r)
                    for p0 in {of[w][i][0] for i in r}:
                        with np.load(at / f"{w}-{p0}.npz") as z:
                            M = z["M"]
                        for j, i in enumerate(r):
                            if of[w][i][0] == p0:
                                maps[w][j] = M[of[w][i][1]:of[w][i][2]].astype(np.float32)
                got = one_concept(np.stack([S[i] for i in r]).astype(np.float32), Xd, maps, y, g, stopped)
            with lk:
                done[0] += 1
                stage(stage="comparing", done=done[0], total=total)
            return got and {**got, "slug": c["slug"], "name": c["name"], "y": y, "scene": g}
        rows = list(cores.each(one, plan["concepts"], most=4))
        if stopped() or any(r is None for r in rows):
            return None
        rows = [r for r in rows if r != "few"]
        if not rows:
            raise RuntimeError("too many of the marked frames couldn't be read to compare anything")
        spent = self._sl_state().get("cost") or {}
        out = judge(rows, {o: spent.get("read", 0.0) + spent.get(o, 0.0) for o in opts})
        return {**out, "skipped": skipped, "bad": int((~ok).sum()), "at": time.time(),
                "concepts": [{"slug": r["slug"], "name": r["name"], "yes": int(r["y"].sum()), "no": int((r["y"] == 0).sum()), "today": balanced(r["today"], r["y"]),
                              "right": {o: balanced(r["options"][o]["hit"], r["y"]) for o in opts}, "used": {o: bool(r["options"][o]["used"]) for o in opts}} for r in rows]}
