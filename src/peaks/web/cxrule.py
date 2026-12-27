"""When a scene has a concept: the one rule everything goes by.

A look or an outfit is there or it isn't: two frames that pass the concept's strictness, anywhere in
the scene, or one that's very sure. So is a concept that isn't sorted yet. An action has to stay on
screen for a while (`secs`, yours to change), and a short dip doesn't break it. A frame you marked
"no" doesn't count, nor does what the second look set aside.

Actions from before that time existed go by the first rule until you've answered for each: with the
time on top, a slider that was set strict would show too little. What to set it to is worked out
behind the scenes (`concept_times_run`), and only you move it.
"""

from __future__ import annotations

import time

import numpy as np

VERSION = 1
SECS, NEW_SECS = (0, 5, 10, 30, 60), 10        # how long an action can be asked to last (0: a moment, as a look); and what it starts with
SURE = 0.8                     # one frame is enough when it's this sure
DIP = 0.15                     # a gap this much of the time asked for doesn't break a stretch (nor does one frame)
SHOW_EACH = 4                  # scenes shown that would join, and that would drop out


def stretches(t: np.ndarray, scene: np.ndarray, step: np.ndarray, secs: float) -> tuple[np.ndarray, np.ndarray]:
    """Frames that show it, in order → (where each stretch starts among them, how many seconds each lasts)."""
    if not len(t):
        return np.zeros(0, np.int64), np.zeros(0)
    gap = np.diff(t)
    new = (scene[1:] != scene[:-1]) | (gap > np.maximum(2.25 * step[1:], 1.25 * step[1:] + DIP * secs))
    a = np.r_[0, np.flatnonzero(new) + 1]
    b = np.r_[a[1:], len(t)] - 1
    return a, t[b] - t[a] + step[a]


def counts(q: np.ndarray, t: np.ndarray, scene: np.ndarray, step: np.ndarray, secs: float) -> np.ndarray:
    """Of the frames that pass (`q`: how surely), scene by scene and in order: those of a scene that has it."""
    if not len(q):
        return np.zeros(0, bool)
    if secs:
        a, lasts = stretches(t, scene, step, secs)
        n = np.diff(np.r_[a, len(q)])
        good = (lasts >= secs - np.minimum(0.05 * secs, 0.25 * step[a])) & ((n > 1) | (np.maximum.reduceat(q, a) >= SURE))
    else:
        a = np.r_[0, np.flatnonzero(scene[1:] != scene[:-1]) + 1]
        n = np.diff(np.r_[a, len(q)])
        good = (n > 1) | (np.maximum.reduceat(q, a) >= SURE)
    return np.repeat(good, n)


def scene_of(rows: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Which scene each of these frames is from (`a`: where each scene starts): frames in order, so by where the scenes cut them."""
    at = np.searchsorted(rows, a)
    return np.repeat(np.arange(len(a)), np.diff(np.r_[at, len(rows)]))


def without(q: np.ndarray, t: np.ndarray, aside: np.ndarray, gap: float, per: int) -> np.ndarray:
    """One scene's frames without those set aside and what's beside them. The second look goes by the
    `per` moments a scene is listed with: when it set all of them aside, nothing is left."""
    left, ok = np.ones(len(q), bool), False
    for _ in range(per):
        if not left.any():
            break
        k = int(np.argmax(np.where(left, q, -1.0)))
        ok |= not aside[k]
        left &= np.abs(t - t[k]) >= gap
    if not ok:
        return np.zeros(len(q), bool)
    keep = ~aside
    for k in np.flatnonzero(aside):
        keep &= (np.abs(t - t[k]) >= gap) | (q > q[k])
    return keep


def apart_by(first: float, last: float, per: int) -> float:
    """How far apart a scene's listed moments are."""
    return float(np.clip((last - first) / (4 * max(1, per)), 10.0, 120.0))


class RuleMixin:
    # --- how long ------------------------------------------------------------------------------

    def _cx_secs(self, slug: str, reg: dict | None = None) -> int:
        """How long this has to be on screen; 0: a moment will do."""
        v = (self._cx_reg() if reg is None else reg).get(slug) or {}
        return int(v.get("secs") or 0) if v.get("bucket") == "action" else 0

    def concept_secs(self, name_or_slug: str, value: int) -> dict:
        """How long an action has to be on screen before a scene has it."""
        value = int(value)
        if value not in SECS:
            raise ValueError("pick one of the times")
        with self._cx_lock():
            slug, reg = self._cx_slug_of(name_or_slug), self._cx_reg()
            v = reg[slug]
            if v.get("bucket") != "action":
                raise ValueError("only an action has a time: a look or an outfit is there or it isn't")
            if self._cx_done(v, []) and v.get("secs") != value:
                raise ValueError(f"“{v.get('name', slug)}” is done: reopen it to change how long it has to last")
            v["secs"] = value
            v.pop("secs_was", None)
            self._cx_save_reg(reg)
        self._cx_warm_soon()
        return {"slug": slug, "secs": value}

    # --- the rule, on the library's frames -------------------------------------------------------

    def _cx_rule_sig(self, slug: str, store=None, reg: dict | None = None) -> str:
        """What decides which frames count, besides what it learned."""
        store = self._cx_store() if store is None else store
        reg = self._cx_reg() if reg is None else reg
        no = sorted((x.key, round(float(x.time), 2)) for x in store.for_profile(slug) if int(x.label) == 0)
        return self._hl_hash(VERSION, self._cx_strict(slug, reg), self._cx_secs(slug, reg), no, sorted(self._cl_aside(slug, store)))

    def _cx_places(self, idx) -> dict:
        """Every scene's place in the index: where it starts, its first and last time, and how far apart its frames are."""
        gen, hit = getattr(idx, "gen", id(idx)), self.__dict__.get("_cxr_places")
        if hit is None or hit["gen"] != gen or hit["size"] != idx.size:
            at = sorted((a, b, k) for k, (a, b) in idx._key_rows.items() if b > a)
            a, b = np.array([x[0] for x in at], np.int64), np.array([x[1] for x in at], np.int64)
            times = np.asarray(idx.times, np.float32)
            first, last = (times[a], times[b - 1]) if len(at) else (np.zeros(0), np.zeros(0))
            step = np.where(b - a > 1, (last - first) / np.maximum(1, b - a - 1), 8.0)
            hit = self._cxr_places = {"gen": gen, "size": idx.size, "a": a, "b": b, "keys": [x[2] for x in at], "times": times,
                                      "first": first, "last": last, "step": step}
        return hit

    def _cx_counts(self, idx, rows: np.ndarray, q: np.ndarray, secs: int, aside: np.ndarray | None = None) -> np.ndarray:
        """Which of these frames count (`q`: how surely each shows it, 0 where it can't). Scenes come whole, or
        without frames that don't show it. `aside`: the frames the second look set aside."""
        from .closer import PER

        out = np.zeros(len(rows), bool)
        on = np.flatnonzero(q > 0.5)
        g = self._cx_places(idx)
        if not len(on) or not len(g["a"]):
            return out
        if (np.diff(rows[on]) < 0).any():                            # scenes in another order than the library's
            on = on[np.argsort(rows[on], kind="stable")]
        r, p = rows[on], q[on]
        t, scene = g["times"][r], scene_of(r, g["a"])
        step = g["step"][scene]
        ok = counts(p, t, scene, step, secs)
        if aside is not None and len(aside) and (gone := np.isin(r, aside) & ok).any():
            for s in np.unique(scene[gone]):
                x, y = np.searchsorted(scene, (s, s + 1))       # its frames, side by side
                i = x + np.flatnonzero(ok[x:y])
                i = i[without(p[i], t[i], gone[i], apart_by(g["first"][s], g["last"][s], PER), PER)]
                ok[x:y] = False
                ok[i] = counts(p[i], t[i], scene[i], step[i], secs)
        out[on[ok]] = True
        return out

    def _cx_rows(self, slug: str, idx, p: np.ndarray, usable: np.ndarray, strict: int | None = None, secs: int | None = None,
                 aside: np.ndarray | None = None) -> np.ndarray:
        """The frames that count, of the whole library. `p`: its score for every frame, before strictness."""
        from .cxcheckup import shown

        strict = self._cx_strict(slug) if strict is None else strict
        secs = self._cx_secs(slug) if secs is None else secs
        k = float(np.exp(0.5 * strict))
        rows = np.flatnonzero((p > 0.99 * k / (1 + k)) & usable)
        return rows[self._cx_counts(idx, rows, shown(p[rows], strict), secs, aside)]

    def _cx_scenes_of(self, idx, rows: np.ndarray) -> np.ndarray:
        """Which scenes these frames are from, as places in the index."""
        return np.unique(np.searchsorted(self._cx_places(idx)["a"], rows, "right") - 1) if len(rows) else np.zeros(0, np.int64)

    # --- actions from before they had a time -------------------------------------------------------

    def _tm_path(self):
        return self._state_dir() / "concept_times.json"

    def _tm_open(self, reg: dict) -> list[str]:
        """The actions you haven't answered for."""
        return [s for s, v in reg.items() if v.get("bucket") == "action" and "secs" not in v and not v.get("off") and (v.get("report") or {}).get("trained")]

    def concept_times_run(self) -> bool:
        """For each of those: the strictness that, with the time asked for, keeps about as many scenes
        as count now. Only suggested. Only from frames already in memory (→ did anything change?)."""
        from .. import atomic
        from .cxcheckup import STRICT, shown

        idx, reg = self._hl_loaded(self._model_name()), self._cx_reg()
        todo = self._tm_open(reg)
        old = atomic.read_json(self._tm_path(), default={}) if self._tm_path().exists() else {}
        if idx is None or not idx.size or (not todo and not old):
            return False
        store, out = self._cx_store(), {}
        g = self._cx_places(idx)

        def some(places, best, rows, q):
            """The surest few of these scenes, each by its strongest frame."""
            res = []
            for s in sorted(places.tolist(), key=lambda s: -best[s])[:SHOW_EACH]:
                i = np.flatnonzero((rows >= g["a"][s]) & (rows < g["b"][s]))
                r = int(rows[i[int(np.argmax(q[i]))]])
                t = round(float(idx.times[r]), 2)
                res.append({"key": g["keys"][s], "t": t, "thumb": f"/api/frame?key={g['keys'][s]}&t={t:g}"})
            return res

        for slug in todo:
            sig = self._hl_concept_sig(slug)
            if sig is None:                                 # can't be scored just now: what was known stays
                if slug in old:
                    out[slug] = old[slug]
                continue
            strict = self._cx_strict(slug, reg)
            sig = self._hl_hash(sig, self._cx_rule_sig(slug, store, reg), NEW_SECS)
            if (old.get(slug) or {}).get("sig") == sig:
                out[slug] = old[slug]
                continue
            p, usable, aside = self._fnd_raw(slug), self._cx_usable(slug, idx), self._cl_rows(idx, self._cl_aside(slug, store))
            now = self._cx_scenes_of(idx, self._cx_rows(slug, idx, p, usable, strict, 0, aside))
            at = {v: self._cx_scenes_of(idx, self._cx_rows(slug, idx, p, usable, v, NEW_SECS, aside)) for v in range(-STRICT, STRICT + 1)}
            to = min(at, key=lambda v: (abs(len(at[v]) - len(now)), abs(v - strict)))
            best = np.maximum.reduceat(np.where(usable, p, 0.0), g["a"])
            rows = np.flatnonzero(usable & (shown(p, min(to, strict)) > 0.5))
            q = p[rows]
            out[slug] = {"sig": sig, "strict": strict, "to": to, "now": len(now), "then": len(at[to]), "mine": len(at[strict]),
                         "join": some(np.setdiff1d(at[to], now), best, rows, q), "drop": some(np.setdiff1d(now, at[to]), best, rows, q)}
        if out == old:
            return False
        self._tm_path().parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(self._tm_path(), out)
        return True

    def concept_times(self) -> dict:
        """The suggestions still to answer. A page's read: it works nothing out."""
        from .. import atomic

        reg = self._cx_reg()
        todo = self._tm_open(reg)
        d = atomic.read_json_cached(self._tm_path(), default={}) if todo else {}
        ready = [s for s in todo if s in d and d[s]["strict"] == self._cx_strict(s, reg)]       # (moved since: worked out again)
        return {"secs": NEW_SECS, "waiting": len(todo) - len(ready),
                "items": [{"slug": s, "name": reg[s].get("name", s), "vr": self._cx_is_vr(s), "done": bool(reg[s].get("done")),
                           **{k: v for k, v in d[s].items() if k != "sig"}} for s in ready]}

    def concept_time_answer(self, name_or_slug: str, use: bool, to: int | None = None) -> dict:
        """It has a time from now on: with the strictness that was suggested (`to`, as you saw it), or with yours.
        A concept that's done stays done."""
        from .cxcheckup import STRICT

        with self._cx_lock():
            slug, reg = self._cx_slug_of(name_or_slug), self._cx_reg()
            v = reg[slug]
            if v.get("bucket") != "action" or "secs" in v:
                raise ValueError("this one has its time already")
            was = self._cx_strict(slug, reg)
            if use:
                if to is None:
                    raise ValueError("nothing was suggested for it")
                to = max(-STRICT, min(STRICT, int(to)))
                v.pop("strict", None)
                if to:
                    v["strict"] = to
            v.update(secs=NEW_SECS, secs_was=was)
            self._cx_save_reg(reg)
        self._cx_warm_soon()
        return {"slug": slug, "strict": self._cx_strict(slug, reg), "secs": NEW_SECS, "at": time.time()}

    def concept_time_undo(self, name_or_slug: str) -> dict:
        """As it was before you answered."""
        with self._cx_lock():
            slug, reg = self._cx_slug_of(name_or_slug), self._cx_reg()
            v = reg[slug]
            if "secs_was" not in v:
                raise ValueError("it was changed since, so this can't be undone")
            v.pop("strict", None)
            if was := v.pop("secs_was"):
                v["strict"] = was
            v.pop("secs", None)
            self._cx_save_reg(reg)
        self._cx_warm_soon()
        return {"slug": slug, "strict": self._cx_strict(slug, reg), "secs": None}
