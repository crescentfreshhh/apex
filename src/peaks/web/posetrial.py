"""The pose test: do batches made from how people are placed beat today's Positions
batches on *this* library? Asked once, by you, before anything bigger is built.

It takes 300 flat scenes and 24 frames of each — moments Peaks already has, so both
ways see exactly the same frames — finds everyone's joints in them (peaks.pose), and
makes ten batches of six each way under the same rules: no performer, scene or kind
of place twice in a batch, unusual positions first. You judge them without being told
which way made them; then it says. Nothing else in Peaks reads any of this.
"""

from __future__ import annotations

import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import cores
from ..atomic import edit_lock, write_json
from ..gpu import gpu_owned
from .cxgroups import IDENTICAL

POSE_NS = "rtmo@pose"
SCENES, FRAMES = 300, 24
LEAST = 60                 # fewer scenes than this say nothing
EACH, SIZE = 10, 6         # batches a way, frames a batch
ENDS = 0.02                # first / last share of a scene: titles
WIDTH = 960                # frames are read this wide
GRABS = 4                  # frames read at once
THREADS = 4                # processor cores for the model when there's no graphics card for it
PLACES = 0.05              # the most alike this share of scene pairs count as the same kind of place
USUAL = 100                # how common a frame is: how close its nearest this many are
NEAR = 400                 # candidates looked at for a batch, nearest first
REPEAT = 0.9               # a batch this alike to an earlier one, next to how alike it is itself, is the same one
WAYS = ("today", "pose")


def pick_scenes(rows: list[dict], who: dict[str, set], n: int = SCENES, seed: int = 0) -> list[str]:
    """`n` scenes at random, the performers taking turns: nobody gets a third scene
    while somebody else could still have a second."""
    order = [rows[i] for i in np.random.default_rng(seed).permutation(len(rows))]
    out, had, left = [], {}, order
    while left and len(out) < n:
        turn = min(max((had.get(p, 0) for p in who[str(r["scene_id"])]), default=0) for r in left)
        rest = []
        for r in left:
            sid = str(r["scene_id"])
            if len(out) < n and max((had.get(p, 0) for p in who[sid]), default=0) <= turn:
                out.append(sid)
                for p in who[sid]:
                    had[p] = had.get(p, 0) + 1
            else:
                rest.append(r)
        left = rest
    return out


def make_batches(S: np.ndarray, scene: np.ndarray, apart: np.ndarray, n: int = EACH, size: int = SIZE) -> list[list[int]]:
    """The strongest groups of `size` frames: alike to each other, and unlike most others.
    `S`: how alike each two frames are (changed here). `scene`: whose frame. `apart`:
    which scenes may share a batch. A scene is used once in all of them."""
    N = len(S)
    if N < size:
        return []
    ok = apart[scene]
    for s in cores.split(N, 256):
        S[s][~ok[s][:, scene]] = -np.inf
    k = min(USUAL, N - 1)

    def usual(s):
        z = np.partition(S[s], N - k, axis=1)[:, N - k:]
        on = np.isfinite(z)
        return np.where(on, z, 0).sum(axis=1) / np.maximum(on.sum(axis=1), 1)
    common = np.concatenate(list(cores.each(usual, cores.split(N, 256))))

    def groups(s):
        out = []
        for i in range(s.start, s.stop):
            line = S[i] - 0.5 * common
            near = np.argpartition(-line, min(NEAR, N - 1))[:NEAR]
            g = [i]
            for j in near[np.argsort(-line[near])]:
                if S[i, j] <= 0:                       # nothing in common (or not allowed together)
                    continue
                if np.isfinite(S[g, j]).all():
                    g.append(int(j))
                    if len(g) == size:
                        break
            if len(g) == size:
                part = S[np.ix_(g, g)]
                on = ~np.eye(size, dtype=bool)
                out.append((float(part[on].mean() - common[g].mean()), g))
        return out
    found = sorted((x for part in cores.each(groups, cores.split(N, 128)) for x in part), key=lambda x: -x[0])
    out, used = [], set()
    on = ~np.eye(size, dtype=bool)
    for _, g in found:
        its = {int(scene[i]) for i in g}
        if its & used:
            continue
        mine = float(S[np.ix_(g, g)][on].mean())
        between = [S[np.ix_(g, h)] for h in out]
        if any((c := b[np.isfinite(b)]).size and float(c.mean()) >= REPEAT * mine for b in between):
            continue                                   # the same position again: something else instead
        used |= its
        out.append(g)
        if len(out) == n:
            break
    return out


class PoseTrialMixin:
    # --- what's kept ---------------------------------------------------------------------

    def _pt_path(self):
        return self._state_dir() / "pose_trial.json"

    def _pt_state(self) -> dict:
        try:
            d = json.loads(self._pt_path().read_text())
        except (OSError, ValueError):
            d = {}
        return d if isinstance(d, dict) else {}

    def _pt_edit(self, fn) -> dict:
        p = self._pt_path()
        with edit_lock(p):
            d = self._pt_state()
            fn(d)
            p.parent.mkdir(parents=True, exist_ok=True)
            write_json(p, d)
        return d

    def _pt_who(self, sid: str, row: dict) -> set:
        """Everyone in the scene, the men aside: two scenes that share anyone share a performer."""
        men = {str(p.get("id")) for p in (self._meta.get(sid) or {}).get("performers_detail") or [] if p.get("gender") == "MALE"}
        return {str(p) for p in row.get("performer_ids") or []} - men

    # --- the page --------------------------------------------------------------------------

    def pose_trial(self) -> dict:
        """What the page shows. Which way made a batch stays out of it until you've
        judged them all or asked to be shown."""
        d = self._pt_state()
        marks, batches = d.get("marks") or {}, d.get("batches")
        out = {"scenes": SCENES, "frames": FRAMES, "started": bool(d.get("scenes")), "error": d.get("error"), "batches": None}
        if batches is None:
            return out
        told = bool(d.get("shown")) or all(b["id"] in marks for b in batches)
        out.update(told=told, batches=[{"id": b["id"], "mark": marks.get(b["id"]), "items": self._cg_frames(b["items"]),
                                        **({"way": b["way"]} if told else {})} for b in batches])
        if told:
            say = {}
            for w in WAYS:
                its = [marks.get(b["id"]) for b in batches if b["way"] == w]
                say[w] = {"batches": len(its), "good": sum(m is True for m in its), "judged": sum(m is not None for m in its)}
            a, b = say["today"], say["pose"]
            full = a["judged"] == a["batches"] and b["judged"] == b["batches"]
            out.update(score=say, facts=d.get("facts"),
                       verdict=None if not full else "better" if b["good"] >= 6 and b["good"] >= a["good"] + 3 else "unproven")
        return out

    def pose_trial_mark(self, bid: str, ok) -> dict:
        if ok not in (True, False, None):
            raise ValueError("ok must be true, false or null")

        def change(d):
            if not any(b["id"] == bid for b in d.get("batches") or []):
                raise KeyError(bid)
            m = d.setdefault("marks", {})
            m.pop(bid, None) if ok is None else m.__setitem__(bid, ok)
        self._pt_edit(change)
        return self.pose_trial()

    def pose_trial_show(self) -> dict:
        def change(d):
            if not d.get("batches"):
                raise ValueError("there's nothing to show yet")
            d["shown"] = True
        self._pt_edit(change)
        return self.pose_trial()

    def pose_trial_delete(self) -> dict:
        """Everything the test saved: the joints, the batches, your answers, and the model unless
        Positions uses it."""
        from ..pose import model_path

        cache = self._face_cache()
        gone = sum(cache.delete(k, POSE_NS) for k in cache.keys(POSE_NS))
        for p in (self._pt_path(), *([] if self._bc_path().exists() else [model_path()])):       # (Positions sorts its batches with it)
            p.unlink(missing_ok=True)
        for folder in (cache.root / POSE_NS, model_path().parent):
            try:
                folder.rmdir()                         # only when it's empty
            except OSError:
                pass
        return {"scenes": gone}

    # --- the job --------------------------------------------------------------------------

    def _pt_finder(self, log):
        from ..pose import PoseFinder

        return self.gpu.guard(PoseFinder(log=log, threads=min(THREADS, cores.count())))

    def _pt_frame(self, path: str, t: float):
        from ..sampling import FrameSampler

        return FrameSampler(hwaccel=None).grab_frame(path, t, width=WIDTH)

    def _pt_pool(self, idx) -> dict:
        return {s: r for s, r in self._cg_side(idx, False).items() if r.get("tier") != "rejected" and r.get("path")}

    @staticmethod
    def _pt_rows(idx, key: str) -> np.ndarray:
        """The scene's frames the test looks at, spread evenly: rows of the index."""
        a, b = idx._key_rows[key]
        t = idx.times[a:b]
        on = a + np.flatnonzero((t >= ENDS * t[-1]) & (t <= (1 - ENDS) * t[-1])) if b > a else np.zeros(0, np.int64)
        return on if len(on) <= FRAMES else on[np.linspace(0, len(on) - 1, FRAMES).round().astype(int)]

    def _pt_look(self, sid: str, path: str, key: str, times, finder, pool) -> int:
        """Finds who's in each of the scene's frames and keeps the joints. How many show enough."""
        from ..pose import main_people

        def grab(t):
            try:
                return self._pt_frame(path, float(t))
            except Exception as exc:  # noqa: BLE001 — one bad seek: the other frames still count
                return exc
        keep, seen, bad = np.zeros((len(times), 2, 17, 3), np.float32), 0, None
        for i, img in enumerate(pool.map(grab, times)):
            if isinstance(img, Exception):
                bad = img
                keep[i, 0, 0, 0] = np.nan              # couldn't be read, which isn't "nobody there"
                continue
            boxes, joints = finder.people(img)
            p = main_people(boxes, joints, img.size)
            if len(p):
                p = p / np.array([img.width, img.width, 1], np.float32)
                keep[i, :len(p)] = p
                seen += 1
        if bad is not None and np.isnan(keep[:, 0, 0, 0]).all():
            raise bad
        self._face_cache().save(key, POSE_NS, times, keep.reshape(len(times), -1), meta={"scene_id": sid, "seen": seen})
        return seen

    @gpu_owned("posetest", "Pose test")
    def run_pose_trial(self, job=None) -> dict:
        try:
            out = self._pt_run(job)
        except Exception as exc:  # noqa: BLE001 — said on the card too
            said = str(exc)
            self._pt_edit(lambda d: d.__setitem__("error", said))
            raise
        return out

    def _pt_run(self, job) -> dict:
        from .. import sampling
        from .hear import SenseRun

        log = job.log if job is not None else print
        stopped = lambda: job is not None and job.cancelled  # noqa: E731

        def stage(**p):
            if job is not None:
                job.progress = p
        if self._pt_state().get("batches"):
            raise RuntimeError("the pose test is done — delete its data to run it again")
        idx = self._hl_loaded(self._model_name())
        if idx is None or idx.size == 0:
            raise RuntimeError("Peaks is still loading your library's frames — try again in a few minutes")
        pool = self._pt_pool(idx)
        who = {s: self._pt_who(s, r) for s, r in pool.items()}
        d = self._pt_state()
        picked = [s for s in d.get("scenes") or [] if s in pool]
        if len(picked) < LEAST:
            picked = pick_scenes(list(pool.values()), who, SCENES)
            if len(picked) < LEAST:
                raise RuntimeError(f"this needs at least {LEAST} flat scenes that Peaks has looked at, and there are {len(picked)}")
        self._pt_edit(lambda d: (d.update(scenes=picked), d.pop("error", None)))
        cache, run = self._face_cache(), SenseRun()
        # its own list of frames, saved with the joints: carries on with the same ones
        todo = [s for s in picked if not cache.has(idx.sid_key[s], POSE_NS)]
        if todo:
            stage(stage="getting the pose model ready")
            finder = self._pt_finder(log)
            log(f"pose test: using the {'graphics card' if finder.device == 'cuda' else 'processor'}")
            self._pt_edit(lambda d: d.__setitem__("device", finder.device))
            spent, done = 0.0, 0
            with ThreadPoolExecutor(GRABS) as grabs:
                for i, s in enumerate(todo):
                    while sampling._watching() and not stopped():
                        stage(stage="paused while you watch", total=len(picked), done=len(picked) - len(todo) + i)
                        time.sleep(1.0)
                    if stopped():
                        break
                    t0 = time.time()
                    key = idx.sid_key[s]
                    try:
                        self._pt_look(s, pool[s]["path"], key, idx.times[self._pt_rows(idx, key)], finder, grabs)
                        done += 1
                        run.ok()
                    except Exception as exc:  # noqa: BLE001 — one bad video doesn't end the test
                        log(f"scene {s}: {exc}")
                        if run.fail(s, exc):
                            raise RuntimeError(run.stopped) from exc
                    spent += time.time() - t0
                    stage(stage="looking at your scenes", total=len(picked), done=len(picked) - len(todo) + i + 1, eta_s=round(spent / (i + 1) * (len(todo) - i - 1)))
            self._pt_edit(lambda d: d.update(spent=d.get("spent", 0) + spent, looked=d.get("looked", 0) + done, bad=run.failed))
            del finder
        if stopped():
            return {"stopped": True}
        stage(stage="making the batches")
        return self._pt_batches(idx, picked, who, pool, stopped)

    def _pt_batches(self, idx, picked, who, pool, stopped) -> dict:
        from ..pose import Poses, alike

        sk = self._hl_sketch(self._model_name(), build=False) or self._hl_sketch_build(self._model_name(), wait=True)
        if sk is None:
            raise RuntimeError("your library's frames changed while Peaks was reading them — try again")
        lay, cache = sk._layout(idx), self._face_cache()
        spans, of = lay["spans"], {k: i for i, (_, _, k) in enumerate(lay["spans"])}
        rows, which, people, tried = [], [], [], 0
        used = [s for s in picked if idx.sid_key.get(s) in of and cache.has(idx.sid_key[s], POSE_NS)]
        for s in used:
            key = idx.sid_key[s]
            times, v, _ = cache.load(key, POSE_NS)
            a, b = idx._key_rows[key]
            at = a + np.clip(np.searchsorted(idx.times[a:b], times - 1e-3), 0, b - a - 1)
            for r, p in zip(at, v.reshape(len(v), 2, 17, 3)):
                if np.isnan(p).any():
                    continue
                tried += 1
                p = p[(p[:, :, 2] > 0).any(axis=1)]
                if len(p):
                    rows.append(int(r))
                    which.append(of[key])
                    people.append(p)
        if len(set(which)) < LEAST // 2:
            raise RuntimeError(f"only {len(set(which))} scenes show people clearly enough to compare")
        rows, which = np.array(rows, np.int64), np.array(which, np.int64)
        scenes = np.unique(which)
        raw = idx.take(rows) @ sk.proj
        raw = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-9)
        X, keep, _, _, plain = self._cg_apart(idx, sk, raw, which, scenes, spans, None)
        raw, rows, scene = raw[keep], rows[keep], np.searchsorted(scenes, which[keep])
        P = Poses([people[i] for i in keep])
        # who and where may be in a batch together: the same rules for both ways
        sids = [str(lay["sids"][w]) for w in scenes]
        place = plain[scenes] - plain[scenes].mean(axis=0)
        place = place / np.maximum(np.linalg.norm(place, axis=1, keepdims=True), 1e-9)
        same = place @ place.T
        apart = same < np.quantile(same[np.triu_indices(len(same), 1)], 1 - PLACES)
        for i, a in enumerate(sids):
            for j in range(i):
                if who[a] & who[sids[j]]:
                    apart[i, j] = apart[j, i] = False
        np.fill_diagonal(apart, False)
        batches, n = [], len(rows)
        for way in WAYS:
            if stopped():
                return {"stopped": True}
            S = np.empty((n, n), np.float32)
            at = np.arange(n)

            def fill(s, way=way, S=S):
                S[s] = X[s] @ X.T if way == "today" else alike(P, at[s])
                S[s][raw[s] @ raw.T >= IDENTICAL] = -np.inf      # the same picture twice, from two copies of a scene
            for two in (False, True):
                P.ways(two)                            # worked out once, not by every worker
            for _ in cores.each(fill, cores.split(n, 64)):
                if stopped():
                    return {"stopped": True}
            for g in make_batches(S, scene, apart):
                batches.append({"id": secrets.token_hex(4), "way": way, "items": [
                    [spans[scenes[scene[i]]][2], round(float(idx.times[rows[i]]), 2), sids[scene[i]]] for i in g]})
            del S
        if not all(any(b["way"] == w for b in batches) for w in WAYS):
            raise RuntimeError("too few frames were alike to make batches of")
        secrets.SystemRandom().shuffle(batches)
        d = self._pt_state()
        looked, spent = max(1, d.get("looked", 0)), d.get("spent", 0.0)
        facts = {"scenes": len(used), "tried": tried, "used": n, "unclear": tried - len(people), "two": int(P.two.sum()), "bad": d.get("bad", 0),
                 "spent": round(spent), "device": d.get("device"), "library": len(pool), "library_s": round(spent / looked * len(pool))}
        self._pt_edit(lambda d: d.update(batches=batches, marks={}, facts=facts, shown=False))
        return {"batches": len(batches), "scenes": len(used)}
