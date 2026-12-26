"""The eye test: which picture model learns *your* concepts best? One run, one answer.

Peaks' main picture model is shown the middle square of a frame, under half of a widescreen
one, while you judge the whole frame. Newer models exist too. This replays the yes and no
marks you already have: every option looks at exactly the same frames, learns your concepts
the way concepts are learned (`concepts.learn`, `learn_both`), and is scored on scenes it
didn't learn from. It says what a switch would bring before 5 million moments are redone.

It lives in its own folder (state/eyetest: the frames while it runs, each model's view of
them, and the plan with its answer). Nothing else in Peaks reads any of it, and it changes
no concept, mark, score or frame of the library.
"""

from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import cores
from ..atomic import edit_lock, write_json
from ..gpu import gpu_owned
from .concepts import learn, learn_both
from .lab import sign_test_p

LEAST = 12                 # yes and no marks each before a concept takes part…
SCENES = 5                 # …from at least this many scenes each: one to hold back every time
MOST = 150                 # of each, at random: a concept with a thousand marks doesn't need them all
RANDOM, RANDOM_VR = 2000, 500      # moments nobody marked, one a scene where there are enough
ENDS = 0.02                # first / last share of a scene: titles
WIDTH = 960                # frames are read this wide
GRABS = 4                  # frames read at once
CHUNK, BATCH = 128, 16     # frames saved at a time, and looked at at a time
FOLDS = 5
SAME = 0.9                 # the test's view of a frame against the library's: less alike than this isn't the same frame
FEWEST = 5                 # flat concepts: fewer can't tell luck from better
WIN, SURE, ABOVE = 0.03, 0.05, 0.01        # what a win takes: this much better, this unlikely to be luck (all options together), no more than this much worse at finding
CLOSE = 0.01               # winners this near the best count as good: the quickest of them

# what's looked at: which model, and how. Models are loaded once each, in this order.
LOOKS = {"shape": ("dino", None), "shape_whole": ("dino", 252), "shape_sharp": ("dino", 364),
         "detail": ("clip", None), "detail_whole": ("clip", 224), "v3": ("v3", 416), "radio": ("radio", 416)}
# what's compared: the model for shape, and the one for colour and detail beside it
OPTIONS = {"today": ("shape", "detail"), "whole": ("shape_whole", "detail_whole"),
           "sharp": ("shape_sharp", None), "sharp+": ("shape_sharp", "detail_whole"),
           "v3": ("v3", None), "v3+": ("v3", "detail_whole"),
           "radio": ("radio", None), "radio+": ("radio", "detail_whole")}


def pick_marks(labels: list, rng) -> list | None:
    """The marks a concept takes part with, at most MOST of each; None when there are too
    few, or they're from too few scenes to hold some back."""
    out = []
    for v in (1, 0):
        its = sorted((x for x in labels if int(x.label) == v), key=lambda x: (x.key, x.time))
        if len(its) < LEAST or len({str(x.scene_id or x.key) for x in its}) < SCENES:
            return None
        out += its if len(its) <= MOST else [its[i] for i in sorted(rng.choice(len(its), MOST, replace=False))]
    return out


def folds(y: np.ndarray, groups: np.ndarray) -> list:
    """[(learn from, hold back)]: every mark is held back once, and a scene never sits on both sides."""
    from sklearn.model_selection import StratifiedGroupKFold

    return [(tr, te) for tr, te in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=0).split(np.zeros(len(y)), y, groups)
            if len(set(y[tr])) == 2 and len(te)]


def score(Xs, Xd, y, groups, Rs, Rd) -> tuple[float, float, np.ndarray]:
    """(how often it's right on marks from scenes it didn't learn from, yes and no counting
    the same; how far up the random moments its held-back yes frames come: 1 is above all; which marks it got right)."""
    said, above = np.zeros(len(y)), []
    for tr, te in folds(y, groups):
        w, b = learn(Xs[tr], y[tr])
        p, r = Xs[te] @ w + b, Rs @ w + b
        if Xd is not None:
            m = learn_both(Xs[tr], Xd[tr], y[tr], groups[tr])
            if m["eyes"] != "shape":                   # else it goes by what's above
                p, r = Xs[te] @ m["ws"] + Xd[te] @ m["wd"] + m["b"], Rs @ m["ws"] + Rd @ m["wd"] + m["b"]
        said[te] = p
        yes = p[y[te] == 1]
        if len(yes) and len(r):
            above += list(np.searchsorted(np.sort(r), yes) / len(r))
    hit = (said > 0) == (y == 1)
    return float((hit[y == 1].mean() + hit[y == 0].mean()) / 2), float(np.mean(above)) if above else 0.0, hit


def luck(rows: list[dict]) -> dict[str, float]:
    """{option: how often chance alone would put any of them as far ahead of today}. All of a
    concept's marks rise and fall together, and so do a scene's in every concept: so whole
    concepts' differences, then whole scenes', are flipped at random, for all options at once
    (they're held against the same today). The more doubtful of the two answers counts."""
    opts = [o for o in rows[0]["right"] if o != "today"]
    ways: list[dict] = [{}, {}]
    for i, r in enumerate(rows):
        y = r["y"]
        part = np.stack([(r["hit"][o].astype(float) - r["hit"]["today"]) / np.where(y == 1, (y == 1).sum(), (y == 0).sum()) for o in opts], axis=1)
        for g, x in zip(r["scene"], part):
            for by, at in zip(ways, (i, g)):
                by[at] = by.get(at, 0.0) + x
    out = np.zeros(len(opts))
    for by in ways:
        D = np.stack(list(by.values()))
        n = len(D)
        flips = (np.arange(2 ** n)[:, None] >> np.arange(n) & 1) if n <= 14 else np.random.default_rng(0).integers(0, 2, (20000, n))
        most = np.concatenate([((flips * 2 - 1) @ D).max(axis=1), [np.inf] * (n > 14)])      # (at random: today's own case counts too)
        out = np.maximum(out, [(most >= x - 1e-9).mean() if x > 0 else 1.0 for x in D.sum(axis=0)])
    return dict(zip(opts, out.tolist()))


def judge(rows: list[dict], cost: dict) -> dict:
    """What the flat concepts say of each option against today. `rows`: [{"right": {option:
    share}, "above": {…}, "hit": {option: which marks}, "y", "scene"}], `cost`: seconds a frame."""
    out, chance = {}, luck(rows) if rows and len(rows[0]["right"]) > 1 else {}
    for o in rows[0]["right"] if rows else ():
        d = np.array([r["right"][o] - r["right"]["today"] for r in rows])
        a = float(np.mean([r["above"][o] for r in rows]))
        up, down = int((d > 1e-9).sum()), int((d < -1e-9).sum())
        t = {"right": float(np.mean([r["right"][o] for r in rows])), "above": a, "gain": float(d.mean()), "better": up, "worse": down}
        if o != "today":
            t["luck"] = chance[o]
            t["win"] = bool(len(rows) >= FEWEST and t["gain"] >= WIN and t["luck"] < SURE and sign_test_p(up, down) < SURE
                            and a >= float(np.mean([r["above"]["today"] for r in rows])) - ABOVE)
        out[o] = t
    won = [o for o, t in out.items() if t.get("win")]
    top = max((out[o]["right"] for o in won), default=0.0)
    return {"options": out, "best": min((o for o in won if out[o]["right"] >= top - CLOSE), key=lambda o: cost.get(o, 0.0), default=None),
            "few": len(rows) < FEWEST}


class EyeTestMixin:
    # --- what's kept ---------------------------------------------------------------------

    def _ey_dir(self):
        return self._state_dir() / "eyetest"

    def _ey_state(self) -> dict:
        try:
            d = json.loads((self._ey_dir() / "test.json").read_text())
        except (OSError, ValueError):
            d = {}
        return d if isinstance(d, dict) else {}

    def _ey_edit(self, fn) -> dict:
        p = self._ey_dir() / "test.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        with edit_lock(p):
            d = self._ey_state()
            fn(d)
            write_json(p, d)
        return d

    def _ey_marks(self) -> list[dict]:
        """The concepts that take part: [{slug, name, vr, marks}]."""
        store, out = self._cx_store(), []
        for slug, v in sorted(self._cx_reg().items()):
            its = pick_marks(store.for_profile(slug), np.random.default_rng(0))
            if its:
                out.append({"slug": slug, "name": v.get("name") or slug, "vr": self._cx_is_vr(slug), "marks": its})
        return out

    # --- the page --------------------------------------------------------------------------

    def eye_test(self) -> dict:
        d = self._ey_state()
        out = {"started": bool(d.get("frames")), "error": d.get("error"), "result": d.get("result")}
        if not d.get("result"):
            cx = self._ey_marks()
            out.update(concepts=sum(not c["vr"] for c in cx), vr=sum(c["vr"] for c in cx), taught=len(self._cx_reg()), least=LEAST,
                       marks=len({(m.key, round(float(m.time), 2)) for c in cx for m in c["marks"]}), random=RANDOM, fewest=FEWEST)
        return out

    def eye_test_delete(self) -> dict:
        """Everything the test saved, and the one model only it uses."""
        shutil.rmtree(self._ey_dir(), ignore_errors=True)
        try:
            from huggingface_hub import constants

            from ..embedding import RADIO_REPO

            shutil.rmtree(f"{constants.HF_HUB_CACHE}/models--{RADIO_REPO.replace('/', '--')}", ignore_errors=True)
        except ImportError:                            # nothing could have been fetched either
            pass
        return {"deleted": True}

    # --- the job --------------------------------------------------------------------------

    def _ey_model(self, which: str):
        from ..embedding import RadioEmbedder, make_dino

        if which in ("dino", "clip"):                  # the library's own
            return self._embedder(which)
        dev = self.cfg.embedding.device or None
        return self.gpu.guard(make_dino("dinov3_vitl16", device=dev) if which == "v3" else RadioEmbedder(device=dev))

    def _ey_frame(self, path: str, t: float):
        """The frame you were shown, whole (a VR one: the view of one eye, as everywhere)."""
        from ..sampling import FrameSampler

        s = FrameSampler(hwaccel=None)
        s.vr_test = self.is_vr_path
        return s.grab_frame(path, t, width=WIDTH)

    @gpu_owned("eyetest", "Eye test")
    def run_eye_test(self, job=None) -> dict:
        try:
            return self._ey_run(job)
        except Exception as exc:  # noqa: BLE001 — said on the card too
            said = str(exc)
            self._ey_edit(lambda d: d.__setitem__("error", said))
            raise

    def _ey_plan(self, idx) -> dict:
        """Which frames, for which concepts: settled once, so marks you make meanwhile don't move it."""
        paths = {str(r["scene_id"]): r["path"] for r in self._catalogue_all() if r.get("path")}
        frames, at, cx = [], {}, []

        def add(key, t, sid):
            f = (key, round(float(t), 2))
            if f not in at:
                at[f] = len(frames)
                frames.append([key, f[1], str(sid)])
            return at[f]
        for c in self._ey_marks():
            its = [(m, str(m.scene_id or idx.key_meta.get(m.key, {}).get("scene_id"))) for m in c["marks"] if m.key in idx._key_rows]
            its = [(m, s) for m, s in its if s in paths]
            cx.append({k: c[k] for k in ("slug", "name", "vr")} | {"rows": [add(m.key, m.time, s) for m, s in its], "y": [int(m.label) for m, _ in its]})
        if not cx:
            raise RuntimeError(f"this needs concepts with at least {LEAST} yes and {LEAST} no marks from {SCENES} scenes each. Teach one a little further first")
        rng, extra = np.random.default_rng(1), {}
        for vr, n in ((False, RANDOM), (True, RANDOM_VR)):
            rows = []
            if any(c["vr"] is vr for c in cx):
                side = self._cx_side(idx, vr)
                pool = [(k, a, b) for k, (a, b) in idx._key_rows.items() if b > a and side[a] and str((idx.key_meta.get(k) or {}).get("scene_id")) in paths]
                pool = [pool[i] for i in rng.permutation(len(pool))]
                for turn in range(n):                  # a moment of every scene before a second one of any
                    if len(rows) >= n or not pool or turn >= 20:
                        break
                    for k, a, b in pool[:n - len(rows)]:
                        t = idx.times[a:b]
                        on = np.flatnonzero((t >= ENDS * t[-1]) & (t <= (1 - ENDS) * t[-1]))
                        rows.append(add(k, t[rng.choice(on) if len(on) else 0], idx.key_meta[k]["scene_id"]))
            extra["vr" if vr else "flat"] = sorted(set(rows))
        return {"frames": frames, "concepts": cx, "random": extra, "paths": {s: paths[s] for s in {f[2] for f in frames}},
                "library": int(idx.size), "model": self._model_name(), "clip": self._cx_clip_name()}

    def _ey_run(self, job) -> dict:
        from .. import sampling

        log = job.log if job is not None else print
        stopped = lambda: job is not None and job.cancelled  # noqa: E731

        def stage(**p):
            if job is not None:
                job.progress = p
        d, at = self._ey_state(), self._ey_dir()
        if d.get("result"):
            raise RuntimeError("the eye test is done — delete its data to run it again")
        idx = self._hl_loaded(self._model_name())
        if idx is None or idx.size == 0:
            raise RuntimeError("Peaks is still loading your library's frames — try again in a few minutes")
        if not self._model_name().startswith("dinov2"):
            raise RuntimeError("this test compares other models with DINOv2, and your library isn't on it")
        plan = d if d.get("frames") else self._ey_plan(idx)
        if plan["model"] != self._model_name() or plan["clip"] != self._cx_clip_name():
            raise RuntimeError("a picture model was switched since the test began — delete its data and start again")
        self._ey_edit(lambda s: (s.update(plan), s.pop("error", None)))
        (at / "frames").mkdir(parents=True, exist_ok=True)
        (at / "seen").mkdir(exist_ok=True)
        n = len(plan["frames"])
        parts = [range(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]
        have = lambda look, p: (at / "seen" / f"{look}-{p[0]}.npy").exists()  # noqa: E731
        looks = [k for k, (m, _) in LOOKS.items() if plan["clip"] or not k.startswith("detail")]

        def wait(**p):
            while sampling._watching() and not stopped():
                stage(stage="paused while you watch", **p)
                time.sleep(1.0)
            return stopped()

        # 1. the frames, read once for every model
        pic = lambda i: at / "frames" / f"{i}.jpg"  # noqa: E731
        if any(not have(k, p) for k in looks for p in parts):
            if self._ey_read(plan, pic, wait, stage, log, "eye test"):
                return {"stopped": True}
        # 2. every model looks at them
        skipped = dict(d.get("skipped") or {})
        for which in dict.fromkeys(LOOKS[k][0] for k in looks):
            its = [k for k in looks if LOOKS[k][0] == which]
            todo = [(k, p) for k in its for p in parts if not have(k, p)]
            if which == "dino" and not todo:
                self._ey_same(idx, plan, parts)
            if not todo:
                skipped.pop(which, None)
                continue
            stage(stage="getting a model ready", model=which)
            try:
                got = self._ey_look(which, todo, pic, wait, stage, stopped, len(its) * len(parts))
            except Exception as exc:  # noqa: BLE001
                if which in ("dino", "clip"):
                    raise
                skipped[which] = str(exc)[:400]        # a newcomer that can't be had doesn't end the test
                log(f"eye test: without {which} — {exc}")
                continue
            if got:
                return {"stopped": True}
            skipped.pop(which, None)
            if which == "dino":
                self._ey_same(idx, plan, parts)
        self._ey_edit(lambda s: s.update(skipped=skipped))
        # 3. the answer
        res = self._ey_answer(plan, parts, skipped, stage, stopped)
        if res is None:
            return {"stopped": True}
        self._ey_edit(lambda s: s.update(result=res))
        shutil.rmtree(at / "frames", ignore_errors=True)       # looked at: not needed any more
        return {"concepts": len(plan["concepts"]), "best": res["best"]}

    def _ey_read(self, plan, pic, wait, stage, log, name: str) -> bool:
        """Read the plan's frames off the videos, those not there yet. True when it was stopped."""
        from .hear import SenseRun

        n = len(plan["frames"])
        todo, run, t0, paused = [i for i in range(n) if not pic(i).exists()], SenseRun(), time.time(), 0.0

        def grab(i):
            key, t, sid = plan["frames"][i]
            try:
                img = self._ey_frame(plan["paths"][sid], t)
                tmp = pic(i).with_suffix(".tmp")
                img.convert("RGB").save(tmp, "JPEG", quality=95)
                tmp.replace(pic(i))
            except Exception as exc:  # noqa: BLE001 — one bad video doesn't end the test
                return exc
        with ThreadPoolExecutor(GRABS) as pool:
            for j in range(0, len(todo), GRABS):
                w0 = time.time()
                if wait(done=n - len(todo) + j, total=n):
                    return True
                paused += time.time() - w0
                for i, exc in zip(todo[j:j + GRABS], pool.map(grab, todo[j:j + GRABS])):
                    if exc is None:
                        run.ok()
                    elif run.fail(plan["frames"][i][2], exc):
                        raise RuntimeError(run.stopped) from exc
                done = min(len(todo), j + GRABS)
                stage(stage="reading the frames", done=n - len(todo) + done, total=n, eta_s=round((time.time() - t0 - paused) / done * (len(todo) - done)))
        if run.failed:
            log(f"{name}: {run.failed} frames couldn't be read — {'; '.join(run.errors)}")
        return False

    def _ey_look(self, which, todo, pic, wait, stage, stopped, total) -> bool:
        """One model's view of the frames, saved as it goes. True when it was stopped."""
        from PIL import Image

        def load(i):
            if not pic(i).exists():
                return None
            with Image.open(pic(i)) as im:
                return im.convert("RGB")
        m, size, spent = self._ey_model(which), BATCH, {}
        try:
            with ThreadPoolExecutor(GRABS) as pool:
                for j, (look, p) in enumerate(todo):
                    if wait(model=which, done=total - len(todo) + j, total=total):
                        return True
                    ims = list(pool.map(load, p))
                    on, out, k = [i for i, im in enumerate(ims) if im is not None], np.full((len(p), m.dim), np.nan, np.float32), 0
                    while k < len(on):
                        some, short, t0 = on[k:k + size], LOOKS[look][1], time.time()
                        try:
                            batch = [ims[i] for i in some]
                            out[some] = m.embed_images(batch) if short is None else m.embed_whole(batch, short)
                        except RuntimeError as exc:    # a big frame on a small card: fewer at a time
                            if "out of memory" not in str(exc) or size == 1:
                                raise
                            size = max(1, size // 2)
                            self._ey_free()
                            continue
                        spent.setdefault(look, []).append(((time.time() - t0) / len(some), len(some)))
                        k += size
                        stage(stage="looking", model=which, done=total - len(todo) + j + k / max(1, len(on)), total=total)
                        if k < len(on) and stopped():
                            return True
                    f = self._ey_dir() / "seen" / f"{look}-{p[0]}.npy"
                    tmp = f.with_suffix(".tmp")
                    with open(tmp, "wb") as fh:
                        np.save(fh, out)
                    tmp.replace(f)
        finally:
            del m
            self._ey_free()
            # the usual speed: the first batch of a model is slower, and one hiccup isn't its pace
            its = {k: float(np.median([s for s, _ in v[1:] or v])) for k, v in spent.items()}
            self._ey_edit(lambda s: s.setdefault("cost", {}).update(its))
        return False

    @staticmethod
    def _ey_free() -> None:
        from ..embedding import free_gpu

        free_gpu()

    def _ey_seen(self, look, parts) -> np.ndarray:
        return np.concatenate([np.load(self._ey_dir() / "seen" / f"{look}-{p[0]}.npy") for p in parts])

    def _ey_same(self, idx, plan, parts) -> None:
        """Today's model, given the test's frames, must see what it saw in the library. Else
        these aren't the same frames, and nothing measured on them would hold."""
        V, near = self._ey_seen("shape", parts), []
        for i in np.linspace(0, len(V) - 1, min(len(V), 400)).astype(int):
            key, t, _ = plan["frames"][i]
            v = idx.vector_at(key, t)
            if v is not None and np.isfinite(V[i, 0]):
                near.append(float(V[i] @ v))
        if not near or np.median(near) < SAME:
            raise RuntimeError(f"the frames the test read don't match the library's ({np.median(near) if near else 0:.2f} alike, {SAME} needed), "
                               "so it stopped: its answer wouldn't mean anything")
        self._ey_edit(lambda s: s.__setitem__("same", round(float(np.median(near)), 3)))

    def _ey_answer(self, plan, parts, skipped, stage, stopped) -> dict | None:
        opts = {o: v for o, v in OPTIONS.items() if all(k is None or LOOKS[k][0] not in skipped for k in v)}
        if not plan["clip"]:                           # no second model on this library: the main ones alone
            opts = {o: (s, None) for o, (s, _) in opts.items() if not o.endswith("+")}
        V = {k: self._ey_seen(k, parts) for k in dict.fromkeys(k for v in opts.values() for k in v if k)}
        ok = np.all([np.isfinite(v[:, 0]) for v in V.values()], axis=0)
        # how strictly a concept learns goes by how far apart a model's frames are: the ones that
        # stand in for today's main model are evened out to it, so none is held tighter than it is
        apart = lambda A: float(np.sqrt(((A - A.mean(axis=0)) ** 2).sum(axis=1).mean()))  # noqa: E731
        base = apart(V["shape"][ok])
        for k in V:
            if k != "shape" and not k.startswith("detail"):
                V[k] = V[k] * (base / max(apart(V[k][ok]), 1e-6))
        rows, jobs = [], []
        for c in plan["concepts"]:
            r, y = np.array(c["rows"], int), np.array(c["y"], int)
            r, y = r[ok[r]], y[ok[r]]
            g = np.array([plan["frames"][i][2] for i in r])
            if any((y == v).sum() < LEAST or len(set(g[y == v])) < SCENES for v in (0, 1)):
                continue                               # too many of its frames couldn't be read
            own = set(g)
            R = np.array([i for i in plan["random"]["vr" if c["vr"] else "flat"] if ok[i] and plan["frames"][i][2] not in own], int)
            rows.append({k: c[k] for k in ("slug", "name", "vr")} | {"yes": int(y.sum()), "no": int((y == 0).sum()), "right": {}, "above": {}, "hit": {}, "y": y, "scene": g})
            jobs += [(rows[-1], o, r, y, g, R) for o in opts]
        if not rows:
            raise RuntimeError("too many of the marked frames couldn't be read to compare anything")

        def one(j):
            if stopped():
                return None
            row, o, r, y, g, R = j
            s, d = (V[k] if k else None for k in opts[o])
            return score(s[r], None if d is None else d[r], y, g, s[R], None if d is None else d[R])
        stage(stage="comparing", done=0, total=len(jobs))
        for i, (j, got) in enumerate(zip(jobs, cores.each(one, jobs))):
            if got is None:
                return None
            j[0]["right"][j[1]], j[0]["above"][j[1]], j[0]["hit"][j[1]] = got
            stage(stage="comparing", done=i + 1, total=len(jobs))
        if stopped():
            return None
        spent = self._ey_state().get("cost") or {}
        cost = {o: sum(spent.get(k, 0.0) for k in v if k) for o, v in opts.items()}
        flat, vr = [r for r in rows if not r["vr"]], [r for r in rows if r["vr"]]
        out = judge(flat, cost)
        for o, t in out["options"].items():            # what a switch would take: the model's own time, and memory (2 bytes a number)
            t.update(hours=cost[o] * plan["library"] / 3600, gb=sum(V[k].shape[1] for k in opts[o] if k) * 2 * plan["library"] / 2 ** 30)
        return {**out, "vr": judge(vr, cost)["options"] if vr else {}, "concepts": [{k: v for k, v in r.items() if k not in ("hit", "y", "scene")} for r in rows], "skipped": skipped,
                "frames": int(ok.sum()), "bad": int((~ok).sum()), "library": plan["library"], "same": self._ey_state().get("same"), "at": time.time()}
