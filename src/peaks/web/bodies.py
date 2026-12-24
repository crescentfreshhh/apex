"""The body check: which of the Positions batches really show one position?

Positions groups frames by look, and a prop, a robe or a title card is a look too. So
once the batches are made, the people in the first pictures of each are found
(peaks.pose), and the batches where the bodies are placed alike come first. Those where
everyone does something else, or where there's nobody, go behind. It makes no batches of
its own and drops none; it only sorts. Flat scenes only: in VR frames bodies are bent.

A quick look at a few pictures of every batch, then more of the better half, then every
picture of the best ones. Those are tidied too: the position most of them share comes
first and the strays go to the end, and they're judged by the whole of them, since a
dozen that agree can be picked out of any crowd. What was found in a picture is kept,
so stopping loses nothing and the next check is shorter.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..gpu import gpu_owned

BANK = "acts"
FEW, MORE = 6, 12          # pictures looked at in every batch, and in the better half
BEST = 100                 # batches whose every picture is looked at
CORE = 12                  # the pictures of a batch that agree most say what its position is
STRAY = 0.7                # a picture this much as like them as they are to each other still belongs
CLOSE = 0.2                # how much a picture's look (its place in the batch) counts next to its position
LEAST = 4                  # fewer that could be read say nothing
SHOWN = 0.5                # people show clearly in fewer than this share of them: hardly anyone there
PLACE = 0.3                # how much the places being alike counts against a batch, next to the bodies
EVERY = 40                 # batches between two sortings, so the front gets better while it's still going
NOBODY = "hardly anyone shows clearly"


def bodies_alike(people: list[np.ndarray]) -> tuple[float, float]:
    """(how alike the people in these pictures are placed, 0 to 1; the share with anyone in them)."""
    from ..pose import Poses, alike

    there = [p for p in people if len(p)]
    n = len(people)
    if len(there) < 2:
        return 0.0, len(there) / max(n, 1)
    S = np.clip(alike(Poses(there), np.arange(len(there))), 0, 1)
    np.fill_diagonal(S, 0)
    return float(S.sum() / (n * (n - 1))), len(there) / n      # a picture with nobody is like none


def tidy(people: list[np.ndarray], casts: list, spots: list) -> list[int]:
    """The pictures of a batch, those in the position most of them share first, performers and
    places taking turns among them; the strays behind."""
    from ..pose import Poses, alike
    from .cxgroups import take_turns

    n, on = len(people), [i for i, p in enumerate(people) if len(p)]
    if len(on) < CORE:
        return list(range(n))
    S = np.zeros((n, n), np.float32)
    S[np.ix_(on, on)] = np.clip(alike(Poses([people[i] for i in on]), np.arange(len(on))), 0, 1)
    np.fill_diagonal(S, 0)
    near = np.argsort(-S, axis=1)[:, :CORE - 1]
    a = int(np.take_along_axis(S, near, 1).mean(axis=1).argmax())
    core = np.r_[a, near[a]]
    for _ in range(3):
        fit = S[:, core].sum(axis=1) / (CORE - np.isin(np.arange(n), core))
        core = np.argsort(-fit, kind="stable")[:CORE]
    order = np.argsort(-(fit - CLOSE * np.arange(n) / n), kind="stable")
    good = fit >= STRAY * np.median(fit[core])
    first, rest = [int(i) for i in order if good[i]], [int(i) for i in order if not good[i]]
    at = np.array([spots[i] for i in first])
    return [first[i] for i in take_turns([casts[i] for i in first], at[:, None] == at[None])] + rest


def in_order(groups: list[dict]) -> list[dict]:
    """Batches you asked for stay first, then the best checked ones. One that's not checked yet
    is taken for a middling one; passed on and doubtful ones stay behind."""
    ok = [g for g in groups if g.get("bodies") is not None and not g.get("why")]
    if len(ok) < 2:
        return groups

    def scaled(k):
        v = np.array([g.get(k) or 0.0 for g in ok])
        mid, wide = float(np.median(v)), max(float(v.std()), 1e-6)
        return lambda g: 0.0 if g.get(k) is None else (g[k] - mid) / wide
    # by the whole of a batch it's always less alike than by its first few: on one scale
    both = [g["bodies"] / g["few"] for g in ok if g.get("few")]
    less = max(float(np.median(both)), 1e-3) if both else 1.0
    ok = [{**g, "fair": g["bodies"] / (less if g.get("few") is not None else 1.0)} for g in ok]
    fair, place = scaled("fair"), scaled("place")

    def body(g):
        return 0.0 if g.get("bodies") is None else fair({"fair": g["bodies"] / (less if g.get("few") is not None else 1.0)})

    def key(g):
        first = bool(g.get("like")) and not g.get("again")
        return (not first, bool(g.get("again")), bool(g.get("why")), 0.0 if first or g.get("again") else PLACE * place(g) - body(g))
    return sorted(groups, key=key)                     # (equal ones keep their places)


class BodyCheckMixin:
    def _bc_path(self):
        return self._state_dir() / "pose_frames.npz"

    def _bc_load(self) -> dict:
        try:
            with np.load(self._bc_path(), allow_pickle=False) as z:
                return dict(zip(z["at"].tolist(), z["joints"].astype(np.float32)))
        except (OSError, ValueError, KeyError):
            return {}

    def _bc_save(self, seen: dict) -> None:
        p = self._bc_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        part = p.with_suffix(".part")
        with open(part, "wb") as fh:
            np.savez_compressed(fh, at=np.array(list(seen), str), joints=np.array(list(seen.values()), np.float16).reshape(-1, 2, 17, 3))
        part.replace(p)

    def body_check_left(self) -> int:
        """Batches in Positions that haven't been looked at. Read-only."""
        with self._cg_lock():
            return sum(g.get("bodies") is None for g in self._cg_state(BANK)["groups"])

    @gpu_owned("posecheck", "Sorting positions")
    def run_body_check(self, job=None) -> dict:
        from .. import sampling
        from .hear import SenseRun

        log = job.log if job is not None else print
        stopped = lambda: job is not None and job.cancelled  # noqa: E731

        def stage(**p):
            if job is not None:
                job.progress = p
        with self._cg_lock():
            if not self._cg_state(BANK)["groups"]:
                return {"checked": 0}
        idx = self._hl_loaded(self._model_name())
        if idx is None or idx.size == 0:
            raise RuntimeError("Peaks is still loading your library's frames — try again in a few minutes")
        side = self._cg_side(idx, False)
        paths = {s: r["path"] for s, r in side.items() if r.get("path")}
        who = lambda x: self._cg_who(str(x[2]), side) if str(x[2]) in side else (f"scene {x[2]}",)  # noqa: E731
        seen, run, finder, checked, fresh = self._bc_load(), SenseRun(), None, 0, 0
        keep_of = ("id", "items", "bodies", "looked", "spots", "like")
        name = lambda x: f"{x[0]}@{float(x[1]):.2f}"  # noqa: E731

        def grab(x):
            try:
                return self._pt_frame(paths[str(x[2])], float(x[1]))
            except Exception as exc:  # noqa: BLE001 — one bad picture: the others still count
                return exc

        def look(xs, grabs):
            nonlocal finder, fresh
            from ..pose import main_people

            todo = [x for x in xs if name(x) not in seen]
            if not todo:
                return
            if finder is None:
                stage(stage="getting the pose model ready")
                finder = self._pt_finder(log)
                log(f"using the {'graphics card' if finder.device == 'cuda' else 'processor'}")
            for x, img in zip(todo, grabs.map(grab, todo)):
                keep = np.zeros((2, 17, 3), np.float32)
                if isinstance(img, Exception):
                    if run.fail(str(x[2]), img) and not fresh:      # nothing at all could be read
                        raise RuntimeError(run.stopped) from img
                    continue                           # tried again next time
                boxes, joints = finder.people(img)
                p = main_people(boxes, joints, img.size)
                if len(p):
                    keep[:len(p)] = p / np.array([img.width, img.width, 1], np.float32)
                seen[name(x)] = keep
                fresh += 1
                run.ok()

        def folk(x):
            k = seen[name(x)]
            return k[(k[:, :, 2] > 0).any(axis=1)]

        def judge(xs):
            its = [folk(x) for x in xs if name(x) in seen]
            return bodies_alike(its) if len(its) >= LEAST else None

        def sort(marks):
            with self._cg_lock():
                st = self._cg_state(BANK)
                for g in st["groups"]:
                    if g["id"] not in marks:
                        continue
                    n, got, order = marks[g["id"]]
                    if order is not None and [x[:2] for x in g["items"]] != [x[:2] for x in order[0]]:
                        continue                       # not the pictures that were looked at
                    if order is not None and got is not None:
                        g["few"] = g["bodies"]
                        g["items"], g["spots"] = [order[0][i] for i in order[1]], [order[2][i] for i in order[1]]
                    g["looked"], g["bodies"] = n, 0.0 if got is None else round(got[0], 4)     # (none could be read: not something to show first)
                    if got is not None and got[1] < SHOWN and not g.get("why"):
                        g["why"] = NOBODY
                st["groups"] = in_order(st["groups"])
                self._cg_save(BANK)
            if fresh:
                self._bc_save(seen)

        try:
            with ThreadPoolExecutor(4) as grabs:
                steps = ((FEW, "a quick look at every batch"), (MORE, "a closer look at the better half"), (None, "tidying the best batches"))
                for n, what in steps:
                    with self._cg_lock():
                        line = [{k: g.get(k) for k in keep_of} for g in self._cg_state(BANK)["groups"]
                                if n == FEW or not (g.get("why") or g.get("again") or (g.get("like") and n is None))]
                    if n != FEW:                       # (they're in order by now)
                        line = line[:(len(line) + 1) // 2 if n else BEST]
                    todo = [g for g in line if (g["looked"] or 0) < min(n or len(g["items"]), len(g["items"]))]
                    marks: dict = {}
                    t0 = time.time()
                    idle = 0.0
                    for i, g in enumerate(todo):
                        while sampling._watching() and not stopped():
                            stage(stage="paused while you watch", done=i, total=len(todo))
                            time.sleep(1.0)
                            idle += 1.0
                        if stopped():
                            break
                        xs = g["items"][:n]
                        look(xs, grabs)
                        order = None
                        if n is None:
                            on = [k for k, x in enumerate(xs) if name(x) in seen]
                            line_up = tidy([folk(xs[k]) for k in on], [who(xs[k]) for k in on], [(g["spots"] or range(len(xs)))[k] for k in on])
                            order = (xs, [on[k] for k in line_up] + [k for k in range(len(xs)) if name(xs[k]) not in seen], g["spots"] or list(range(len(xs))))
                        marks[g["id"]] = (len(xs), judge(xs), order)
                        checked += 1
                        stage(stage=what, done=i + 1, total=len(todo), eta_s=round((time.time() - t0 - idle) / (i + 1) * (len(todo) - i - 1)))
                        if len(marks) >= (EVERY if n else EVERY // 4):
                            sort(marks)
                            marks = {}
                    sort(marks)
                    if stopped():
                        break
        finally:
            del finder
        if not stopped():                              # only what the batches there now show
            with self._cg_lock():
                here = {name(x) for g in self._cg_state(BANK)["groups"] for x in g["items"]}
            self._bc_save({k: v for k, v in seen.items() if k in here})
        return {"checked": checked, "pictures": fresh}
