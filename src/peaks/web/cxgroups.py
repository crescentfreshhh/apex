"""Discover: Peaks finds the pattern, you name it.

Instead of hunting for frames that show a concept, you're handed groups of
frames that look alike — one frame a scene, from many scenes — and say what
they are. A name saves the group as marks for that concept (peaks.web.concepts);
nothing is marked, and no concept is made, until you save.

The frames come from the Légendaire and Exceptionnelle scenes, sampled
evenly from the in-memory sketch (peaks.sketch): no decoding, no GPU, and the
index is never loaded for it. Grouping runs as a background job you start; a
page only reads what it kept.

Flat and VR scenes are looked through apart, each with its own list.

"What I love" starts from your Légendaires and keeps the patterns clearly more
common there than in the rest of your graded scenes: a pattern found in one half
of the scenes is counted in the other half. "My moments" lists every look that
keeps coming back in the moments you saved or gave a 👍; the ones clearly more
common there than in the rest of the same scenes come first.

Those three go by a frame's whole look, and the room is most of that. Three more
play it down. "Positions" takes out what stays the same through a scene, so what
changes in it is left. "Outfits" goes by what comes off as a scene goes on
(peaks.web.cxworn). "Bodies" goes by the performers, whatever the room or the outfit
(peaks.web.cxtraits); a scene can be in several of its batches. No list of words is behind any of them.
Those three and "All patterns" go by every scene you have, graded or not: the groups
are learned from a sample that always has your liked and saved moments in it, and then
every frame of every scene is read to fill them. Each of the three remembers what you
named in its own terms. A frame you point at can start a batch in any of them.

State: state/concept_groups.json (and _vr, _love, _moments …) — the groups still to look at, what you named
or blacklisted (recognised by likeness, so it stays gone after a refresh), what
you passed on for now (back of the line), and the last step for Undo.
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
import time

import numpy as np

from .. import cores
from .cxtraits import TraitsMixin
from .cxworn import WornMixin

SAMPLE = 60_000            # frames looked at, spread evenly over the scenes
GROUPS, SCENES_PER_LOOK = (400, 1500), 6     # whole looks: at most this many groups, in a small library and in a big one; one for every this many scenes in between …
LOOK_SAME = 0.75           # two of them this alike are one
FRAMES_PER_GROUP = 40      # … and about this many frames in each when the library is small
MIN_SCENES = 12            # a pattern shows up in at least this many scenes
LATER = 400                # batches you passed on that stay at the back after looking again
KEEP_FRAMES = 96           # frames kept per group (one a scene)
KEEP_LIKE = 480            # …for a frame you pointed at: enough to go on through, a screen at a time
SHOW = 24
ROUND_EDGE, ROUND_FAR = 8, 4   # the short round after naming: borderline frames, then clearly different ones
SAME = 0.85                # two groups this alike are the same pattern
MOSTLY = 0.6               # "mostly" one performer / studio / the ends of scenes
COMMON = 0.3               # …unless that performer or studio is this much of the pool anyway
IDENTICAL = 0.97           # frames this alike across scenes are blanks and title cards, not a pattern
OWN = {"acts": (100, 1000), "wear": (100, 250), "body": (0, 0)}        # lists with a view of their own, and at most this many groups in each: in a small library, in a big one
SCENES_PER_MORE = {"acts": 10, "wear": 25}      # …one for every this many scenes in between (measured: beyond these it's mostly repeats and muddle)
OWN_SAME = {"acts": 0.75, "wear": 0.72, "body": 0.55}     # two groups this alike there are the same pattern: they sit closer than whole looks do
BANKS = ("", "vr", "love", "lovevr", "moments", "momentsvr", *(b + v for b in OWN for v in ("", "vr")), "all", "allvr")     # patterns in flat scenes and in VR ones; the same, from your Légendaires; from your moments; four lists taking turns
KIND = {"acts": "action", "wear": "outfit", "body": "looks"}       # what a new concept named there is (`concept_bucket`)
MIX = {"acts": "positions", "wear": "outfits", "": "whole looks", "body": "body attributes"}       # … these
LOVE_MIN = 40              # "What I love" needs this many Légendaires, and as many others to compare with
LOVE_REST = 1200           # …of which it reads at most this many
LOVE_SURE, LOVE_MORE = 3.0, 1.3     # more common in your Légendaires beyond luck (standard errors), and by this much
MOMENTS_MIN, MOMENTS_IN = 40, 20    # "My moments" needs this many, in this many scenes
MOMENT_SCENES = 5          # a look is listed when your moments show it in at least this many scenes
MOMENTS_MOST = 6000        # more moments than this: an even draw of them
MOMENT_SAME = 4.0          # seconds: a save and a 👍 this close are one moment
MOMENT_FRAME = 8.0         # …and the frame that stands for a moment is at most this far from it
MOMENT_STRAY = 0.6         # a moment that fits its look less than this, next to the others in it, isn't one of them
MOMENT_AWAY, MOMENT_REST = 30.0, 40    # its scene's other frames: this far from any moment, at most this many
MOMENT_ALIKE = (0.9, 0.8, 0.7, 0.6, 0.5)     # how far apart moments of one look may be, from loose to strict …
MOMENT_SPLIT = 0.6         # … going stricter while that separates looks that are less alike than this
COVERED = 0.7              # this share already shows a concept you taught
OPENING, OPENS = 30.0, 0.05     # Positions: the first half minute too, or this share of a short scene
ENDS = 0.02                # first / last share of a scene
STILL = 0.4                # Positions: a scene that changes less than this, next to the usual one, says nothing
SCENES_PER_GROUP = 25      # Outfits, Bodies: they last, so scenes count there and not frames
SAMPLE_ALL = 160_000       # frames the groups are learned from when it's every scene; then every frame is read
FITS = 0.8                 # a frame this much as like its group as the clearest ones are belongs in it; less, and it's just nearest
CLEAREST, SHARPEN = 16, 3  # Positions, Outfits, Bodies: a group goes by what this many of its clearest scenes share, found again this many times
AT_ONCE = 2048             # frames a worker reads at a time (whole scenes)
TURNS = 4 * 24             # this many of a batch take turns: every performer once before anyone twice …
TURN_FROM = 120            # … each the next best that fits, among this many
PLACES_FROM = 600          # … judged by this many scenes
PLACES = 0.05              # Positions, Outfits: the most alike this share of scenes count as the same kind of place
SCENES_AT_ONCE = 32        # …or scenes, where it goes scene by scene
WALL_FROM, WALL_TRIES = 600, 40    # the wall: one frame from each of this many scenes; each picture is the best of this many
WAIT_FOR = ("ingest", "embed", "fix", "warmup", "sync", "backup", "restore")


def _unit(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)


def _room(M: np.ndarray) -> np.ndarray:
    """What a scene looks like throughout, from its frames in order. A plain average is mostly
    whatever fills most of the scene, a long position included: its two most different halves
    count the same instead, however long each is. A few odd frames, like a title, aren't a half."""
    n, least = len(M), max(2, len(M) // 10)
    if n < 8:
        return M.mean(axis=0)
    P = np.concatenate([M[:1], M, M[-1:]])
    a, b, c = P[:-2], P[1:-1], P[2:]
    R = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))      # the median of each three in a row
    R = R - R.mean(axis=0)
    v = R[int(np.argmax((R * R).sum(axis=1)))]
    for _ in range(8):                                 # the direction it varies along most
        v = _unit((R @ v) @ R)
    on = R @ v > 0
    for _ in range(6):
        if not least <= on.sum() <= n - least:
            return M.mean(axis=0)
        new = R @ (R[on].mean(axis=0) - R[~on].mean(axis=0)) > ((R[on].mean(axis=0) ** 2).sum() - (R[~on].mean(axis=0) ** 2).sum()) / 2
        if (new == on).all():
            break
        on = new
    if not least <= on.sum() <= n - least:
        return M.mean(axis=0)
    return (M[on].mean(axis=0) + M[~on].mean(axis=0)) / 2


def take_turns(casts: list, places: np.ndarray | None = None, page: int = SHOW) -> np.ndarray:
    """An order for a batch, clearest first in: nobody again while somebody new is left, then no
    place that's already on the page. `casts`: who's in each; `places`: which are alike (n × n).
    Nothing is dropped, repeats only come later."""
    n = len(casts)
    ids: dict = {}
    of = [[ids.setdefault(p, len(ids)) for p in c] for c in casts]
    B = np.zeros((n, max(1, len(ids))), np.float32)
    for i, c in enumerate(of):
        B[i, c] = 1
    shares = B @ B.T > 0
    left, out, had, near = np.arange(n), [], np.zeros(n, np.int64), np.zeros(n, np.int64)
    while len(left) and len(out) < TURNS:
        c = left[:TURN_FROM]
        k = int(np.argmin(had[c] * 2 + (near[c] > 0)))          # the first of the best, so clearest first
        i = int(c[k])
        left = np.delete(left, k)
        out.append(i)
        had += shares[i]
        if places is not None:
            near += places[i]
            if len(out) >= page:
                near -= places[out[-page]]
    return np.concatenate([np.array(out, np.int64), left])


class ConceptGroupsMixin(TraitsMixin, WornMixin):
    # --- what's kept ---------------------------------------------------------------------

    def _cg_lock(self) -> threading.RLock:
        return self.__dict__.setdefault("_cg_lk", threading.RLock())

    def _cg_path(self, bank: str = ""):
        return self._state_dir() / ("concept_groups" + (f"_{bank}" if bank else "") + ".json")

    def _cg_state(self, bank: str = "") -> dict:
        """What's kept for one bank of patterns: "" flat scenes, "vr" VR scenes."""
        kept = self.__dict__.setdefault("_cg_d", {})
        d = kept.get(bank)
        if d is None:
            try:
                d = json.loads(self._cg_path(bank).read_text())
            except (OSError, ValueError):
                d = {}
            if not isinstance(d, dict):
                d = {}
            for k, v in (("groups", []), ("seen", []), ("later", []), ("mean", None), ("at", None), ("last", None)):
                d.setdefault(k, v)
            if bank in ("body", "bodyvr") and d.get("sees") != 2:      # those went by a list of words: only what you named stays
                d.update(groups=[], later=[], at=None, last=None, read=None, sees=2, seen=[s for s in d["seen"] if s.get("slug")])
            kept[bank] = d
        return d

    @staticmethod
    def _cg_bank(bank) -> str:
        bank = str(bank or "")
        if bank not in BANKS:
            raise ValueError("no such list of patterns")
        return bank

    def _cg_save(self, bank: str = "") -> None:
        from .. import atomic

        p = self._cg_path(bank)
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(p, self._cg_state(bank))

    # --- finding the groups (a job) --------------------------------------------------------

    def run_concept_groups(self, job=None, wait_on=None, bank: str = "", like=None, skip: str = "") -> dict:
        """Group the pool's frames by look. `wait_on()` names the library work that's
        running, if any: this waits its turn. `like` (scene id, time): one batch only, of
        what's like that frame, put first in the list (Positions, Outfits and Bodies), without
        the scenes you've already marked for the concept `skip`."""
        if bank.startswith("all"):
            return self._cg_run_mix(job, wait_on, bank)

        took, now, self._cg_io = {}, ["", time.perf_counter()], []

        def stage(s):
            if job is not None:
                job.progress = {"stage": s}
            name = "waiting" if s.startswith("waiting for") else re.sub(r", \d+%$", "", s)
            if name != now[0]:                         # how long each step takes: shown when it's done
                t = time.perf_counter()
                took[now[0]] = took.get(now[0], 0.0) + t - now[1]
                now[:] = name, t

        def stopped():
            return job is not None and job.cancelled

        while wait_on is not None and (busy := wait_on()):
            if stopped():
                return {"groups": 0}
            stage(f"waiting for {busy} to finish")
            time.sleep(1.0)
        stage("gathering frames")
        model = self._model_name()
        idx = self._hl_loaded(model)
        if idx is None or idx.size == 0:
            raise RuntimeError("Peaks is still loading your library's frames — try again in a few minutes")
        sk = self._hl_sketch(model, build=False) or self._hl_sketch_build(model, wait=True)
        if sk is None:
            raise RuntimeError("your library's frames changed while Peaks was reading them — try again")
        vr = bank.endswith("vr")
        love, moments = bank.startswith("love"), bank.startswith("moments")
        own = bank.removesuffix("vr") if bank.removesuffix("vr") in OWN else None
        if like is not None and own is None:
            raise ValueError("a frame can only start a batch in Positions, Outfits or Bodies")
        state = self._cg_state(bank)
        turn = 0 if love or moments else int(state.get("turn", 0))       # another draw of frames, and another start, each time
        mine = self._cg_moments_pool(idx, vr) if moments else None
        every = not love and not moments
        pool = self._cg_love_pool(idx, vr) if love else {} if moments else self._cg_side(idx, vr)
        if like is not None and str(like[0]) not in idx.sid_key:
            raise RuntimeError("Peaks hasn't looked at that scene yet")
        rows, which, spans, sids = self._cg_sample(idx, sk, pool, turn, SAMPLE_ALL if every else SAMPLE)
        if not love and not moments and len({int(w) for w in which}) < MIN_SCENES:
            raise RuntimeError(f"this needs at least {MIN_SCENES} {'VR' if vr else 'flat'} scenes that Peaks has looked at")
        raw = _unit(sk.vecs[rows].astype(np.float32))
        at = sk.rows[rows]                             # the frames, as rows of the index
        kind = np.zeros(len(at), np.int8)              # 0 the usual sample; else see _cg_moments
        if moments:                                    # exact frames, which the sketch mostly skips, seen its way
            pool = {**pool, **mine["pool"]}
            starts = np.array([a for a, _, _ in spans])
            order = np.argsort(starts)
            which = np.concatenate([which, order[np.searchsorted(starts[order], mine["rows"], side="right") - 1]])
            raw = np.concatenate([raw, *(_unit(idx.take(mine["rows"][i:i + 8192]) @ sk.proj) for i in range(0, len(mine["rows"]), 8192))])
            at, kind = np.concatenate([at, mine["rows"]]), np.concatenate([kind, mine["kind"]])
        if every:                                      # your liked and saved moments are always among them
            stage("adding your liked and saved moments")
            of = {k: i for i, (_, _, k) in enumerate(spans)}
            extra = np.array([(f, of[idx.sid_key[s]]) for s, fs in self._cg_liked(idx, vr)[1].items() if idx.sid_key[s] in of for f in fs], np.int64).reshape(-1, 2)
            for i in range(0, len(extra), 8192):
                raw = np.concatenate([raw, _unit(idx.take(extra[i:i + 8192, 0]) @ sk.proj)])
            at, uniq = np.unique(np.concatenate([at, extra[:, 0]]), return_index=True)
            raw, which = raw[uniq], np.concatenate([which, extra[:, 1]])[uniq]
        mean = raw.mean(axis=0)
        everyone = np.array([i for i, s in enumerate(sids) if s in pool], np.int64)      # every scene, not just the sampled ones
        q = None                                       # own lists: the frame you pointed at
        whom = None                                    # Bodies: whose scene each is, two a performer at most
        view = None                                    # (index, how its frames are seen here)
        if own == "acts":
            stage("taking out each scene's own look")
            X, keep, q, view, plain = self._cg_apart(idx, sk, raw, which, everyone, spans, like)
            raw, at, which = raw[keep], at[keep], which[keep]
            self._cg_acts_before(state, _unit(raw - plain[which]), X, which)
            mean = np.zeros_like(mean)
        elif own == "body":
            got = self._cg_people(idx, everyone, spans, pool, sids, stopped, stage)
            if got is None:
                return {"groups": 0}
            X, at, which, whom, traits, even = got
            if not state.get("even"):                  # what you named or blacklisted, and passed on, before the traits were on equal footing
                with self._cg_lock():
                    for s in [*state["seen"], *state["later"], *state["groups"]]:
                        if len(s["centre"]) == len(even):
                            s["centre"] = [round(float(x), 5) for x in _unit(np.asarray(s["centre"], np.float32) @ even)]
                    state["even"] = True
            self._cg_by_marks(state, X, which, spans)
            if like is not None:
                q = _unit(X[int(np.flatnonzero(which == next(i for i, s in enumerate(spans) if s[2] == idx.sid_key[str(like[0])]))[0])])
            raw = np.concatenate([_unit(idx.take(at[i:i + 8192]) @ sk.proj) for i in range(0, len(at), 8192)])
            mean = np.zeros(X.shape[1], np.float32)
        elif own == "wear":
            got = self._cg_worn(idx, sk, everyone, spans, stopped, stage)
            if got is None:
                return {"groups": 0}
            if like is None:
                self._cg_by_marks(state, got[0], got[2], spans)
            X, at, which = got
            if like is not None:
                its = np.flatnonzero(which == next(i for i, s in enumerate(spans) if s[2] == idx.sid_key[str(like[0])]))
                if not len(its):
                    raise RuntimeError("that scene is too short to tell its outfit")
                q = X[its[0]]
            raw = np.concatenate([_unit(idx.take(at[i:i + 8192]) @ sk.proj) for i in range(0, len(at), 8192)]) if len(at) else raw[:0]
            mean = np.zeros(X.shape[1], np.float32)
        else:
            X = _unit(raw - mean)                      # what sets a frame apart, not what every frame shares
            if every:
                view = (idx, lambda M, w, mean=mean: _unit(_unit(M @ sk.proj) - mean))
        if stopped():
            return {"groups": 0}
        if own and len(np.unique(which)) < MIN_SCENES:
            raise RuntimeError(f"this needs at least {MIN_SCENES} {'VR' if vr else 'flat'} scenes to compare")
        if like is not None and skip:
            done = {str(x.scene_id or (idx.key_meta.get(x.key) or {}).get("scene_id")) for x in self._cx_store().for_profile(skip)}
            fresh = np.fromiter((s not in done for s in sids), bool, count=len(sids))
            keep = fresh[which]
            X, raw, at, which = X[keep], raw[keep], at[keep], which[keep]
            whom = None if whom is None else whom[keep]
            everyone = everyone[fresh[everyone]]
        if stopped():
            return {"groups": 0}
        stage("grouping look-alikes")
        t = idx.times[at].astype(np.float32)

        def opening(last):                             # where a title can still be
            return np.maximum(ENDS * last, np.minimum(OPENING, OPENS * last)) if own == "acts" else ENDS * last
        last = np.array([float(idx.times[b - 1]) for _, b, _ in spans], dtype=np.float32)[which]
        ends = (t < opening(last)) | (t > (1 - ENDS) * last)
        rng = np.random.default_rng(0)
        if like is not None:
            for _ in range(2):                         # what the first matches share says it better than one frame does
                order = np.argsort(-(X @ q))
                first = order[np.sort(np.unique(which[order], return_index=True)[1])]
                q = _unit(q + _unit(X[first[:16]].mean(axis=0)))
            order = np.argsort(-(X @ q))
            first = order[np.sort(np.unique(which[order], return_index=True)[1])]
            groups = [(first[:KEEP_LIKE * (1 if whom is None else 4)], {"like": own, "c": q})]
        elif own == "body":
            groups = traits
        elif own:
            most = int(np.clip(len(everyone) // SCENES_PER_MORE[own], *OWN[own]))
            groups = [(m, {}) for m in self._cg_apart_groups(
                X, which, min(most, len(X) // (FRAMES_PER_GROUP if own == "acts" else SCENES_PER_GROUP)), turn, OWN_SAME[own], self._train_lock)]
        elif love:
            groups = self._cg_love(X, which, sids, pool)
        elif moments:
            groups = self._cg_moments(X, which, kind)
        else:
            most = int(np.clip(len(everyone) // SCENES_PER_LOOK, *GROUPS))
            groups = [(m, {}) for m in self._cg_apart_groups(X, which, min(most, len(X) // FRAMES_PER_GROUP), turn, LOOK_SAME, self._train_lock)]

        if view is not None:
            groups = [(m, x) for m, x in groups if len(m)]
            C = np.stack([x["c"] if "c" in x else _unit(X[m].mean(axis=0)) for m, x in groups])
            got = self._cg_every_frame(view, C, everyone, spans, stopped, stage, fit=0.0 if like is not None else FITS,
                                       most=KEEP_FRAMES if like is None else KEEP_LIKE)
            if got is None:
                return {"groups": 0}
            rows2, w2, g2, n2 = got
            X = np.concatenate([X, *(view[1](view[0].take(rows2[i:i + 8192]), w2[i:i + 8192]) for i in range(0, len(rows2), 8192))])
            main = rows2
            raw = np.concatenate([raw, *(_unit(idx.take(main[i:i + 8192]) @ sk.proj) for i in range(0, len(main), 8192))])
            old = len(at)
            at, which = np.concatenate([at, main]), np.concatenate([which, w2])
            t = idx.times[at]
            last = np.array([float(idx.times[b - 1]) for _, b, _ in spans], dtype=np.float32)[which]
            ends = (t < opening(last)) | (t > (1 - ENDS) * last)
            new = [old + np.flatnonzero(g2 == g) for g in range(len(groups))]
            groups = [(new[g][:KEEP_LIKE] if like is not None else np.concatenate([m, new[g]]), {**x, "n": int(n2[g])})
                      for g, (m, x) in enumerate(groups)]

        def item(i):
            return [spans[which[i]][2], round(float(t[i]), 2), sids[which[i]]]

        casts, looks = {}, {}

        def cast(w):
            if w not in casts:
                casts[w] = self._cg_who(sids[w], pool)
            return casts[w]

        lay = sk._layout(idx)

        def look(w):                                   # what a scene looks like, on average
            if w not in looks:
                a, b = np.searchsorted(lay["which"], [w, w + 1])
                looks[w] = _unit(sk.vecs[a:b].astype(np.float32) if b > a else idx.rows(*spans[w][:2]) @ sk.proj).mean(axis=0)
            return looks[w]
        apart = None
        if own in ("acts", "wear"):
            some = np.stack([look(int(w)) for w in rng.permutation(everyone)[:PLACES_FROM]])
            usual = some.mean(axis=0)
            some = _unit(some - usual)
            alike = float(np.quantile((some @ some.T)[np.triu_indices(len(some), 1)], 1 - PLACES)) if len(some) > 2 else 1.0

            def apart(best):
                P = _unit(np.stack([look(int(which[i])) for i in best]) - usual)
                return P @ P.T

        def in_turns(best):
            """The same frames, performers and places taking turns."""
            if love or moments or len(best) < 3:
                return best
            return [best[i] for i in take_turns([cast(int(which[i])) for i in best], apart(best) > alike if apart else None)]

        def one_per_scene(order, n, skip=()):
            out, seen, hers = [], set(skip), {}
            for i in order:
                w = int(which[i])
                if w in seen:
                    continue
                if whom is not None:
                    if any(hers.get(p, 0) >= 2 for p in cast(w)):
                        continue
                    for p in cast(w):
                        hers[p] = hers.get(p, 0) + 1
                seen.add(w)
                out.append(int(i))
                if len(out) >= n:
                    break
            return out

        with self._cg_lock():
            # what you named or blacklisted on any list of this side that sees frames the same way
            had = [s for b in BANKS if (b == bank if own else b.endswith("vr") == vr and b.removesuffix("vr") not in OWN)
                   for s in self._cg_state(b)["seen"]]
            had = [s for s in had if len(s["centre"]) == len(mean)]
        gone = _unit(np.asarray([s["centre"] for s in had], np.float32) - mean) if had and like is None else None
        tally = {"stamp": "", "scenes": 0, "found": 0, "named": 0, "blacklisted": 0, "skipped": 0}

        def drop(s):
            tally["named" if s.get("slug") else "blacklisted" if s.get("black") else "skipped"] += 1

        few = MOMENT_SCENES if moments else MIN_SCENES
        stamp, found = format(time.time_ns() // 1000, "x"), []
        tally["stamp"] = stamp
        for g, (mem, more) in enumerate(groups):
            more = dict(more)
            many = more.pop("n", None)
            c = more.pop("c", None)
            if stopped():
                return {"groups": 0}
            if len(mem) < few:
                continue
            centre = q if like is not None else c if c is not None else _unit(X[mem].mean(axis=0))
            sim = X @ centre
            order = mem[np.argsort(-sim[mem])]
            best = in_turns(one_per_scene(order, KEEP_FRAMES if like is None else KEEP_LIKE))
            if len(best) < few:
                continue
            tally["found"] += 1
            if gone is not None and float((near_to := gone @ (_unit(X[mem].mean(axis=0) - mean) if own and c is None else centre)).max()) >= OWN_SAME.get(own, SAME):
                drop(had[int(near_to.argmax())])          # you named or blacklisted this one before
                continue
            show = best[:SHOW]
            inside = np.zeros(len(X), bool)
            inside[mem] = True
            close = np.argsort(-sim)[: len(mem) + 600]
            shown = {int(which[i]) for i in show}
            outside = one_per_scene([i for i in close if not inside[i]], ROUND_EDGE, shown)
            fringe = one_per_scene(order[::-1], ROUND_EDGE, shown | {int(which[i]) for i in outside})
            far = one_per_scene(rng.permutation(np.flatnonzero(sim < np.median(sim)))[:200], ROUND_FAR * 3, shown)
            mix = [x for pair in zip(outside, fringe) for x in pair]
            mix += [x for x in outside + fringe if x not in mix]
            why = self._cg_doubt(show, sids, which, pool, ends, raw)
            if more.get("disliked"):
                why = "just as common where you gave a 👎"
            if own == "acts":
                near = apart(best)
                spots = np.arange(len(best))           # the same number: the same kind of place
                for i in range(len(best)):
                    if spots[i] == i:
                        spots[(near[i] > alike) & (spots == np.arange(len(best))) & (np.arange(len(best)) > i)] = i
                more.update(place=round(float((near.sum() - len(best)) / (len(best) * (len(best) - 1))), 4), spots=spots.tolist())
            found.append({"id": f"{stamp}-{g}", "scenes": len(best) if like is not None else many or len({int(w) for w in which[mem]}),
                          "items": [item(i) for i in best], "edge": [item(i) for i in mix], "far": [item(i) for i in far],
                          "centre": [round(float(x), 5) for x in (raw[mem].mean(axis=0) if not own else centre)],
                          "why": why if like is None else None,
                          "tight": float(sim[show].mean()), "names": [], **more})
            if job is not None and g % 20 == 0:
                job.progress = {"stage": "grouping look-alikes", "done": g, "total": len(groups)}
        stage("checking them against your concepts")
        if like is None:
            self._cg_covered(found, vr, stopped, stage)
            if stopped():
                return {"groups": 0}
        if like is not None:
            if not found:
                raise RuntimeError("Peaks found too few scenes like that frame" + (" that you haven't marked yet" if skip else ""))
            with self._cg_lock():
                state["groups"].insert(0, {**found[0], "again": False})
                state["last"] = None
                self._cg_save(bank)
            return {"groups": 1, "frames": len(X), "scenes": found[0]["scenes"]}
        with self._cg_lock():
            tidied = [g["centre"] for g in state["groups"] if g.get("again") and g.get("few") is not None]      # (passed on before that was kept)
            for s in state["later"]:
                if s["centre"] in tidied:
                    s["tidy"] = True
            passed = state["later"][:]
        for f in found:
            f["again"] = self._cg_is_seen(f["centre"], passed, mean, OWN_SAME.get(own, SAME))
            if f["again"] and own:           # you passed on it tidied: no second chance
                f["had"] = self._cg_is_seen(f["centre"], [s for s in passed if s.get("tidy")], mean, OWN_SAME[own])
        # new ones first, then those you passed on; the clearest patterns in the most scenes
        # first, the doubtful ones behind them, and what a concept already covers at the back
        def order_of(x):
            how = (-(x["share"][0] - x["share"][1]),) if love else (-x["clear"], -x["scenes"]) if moments \
                else (x["place"],) if own == "acts" else (-x["tight"] * np.log(x["scenes"]),)
            return (x["again"], bool(x.get("covered")) and (love or moments), bool(x["why"]), *how)

        found.sort(key=order_of)
        if own:                                        # each as unlike the ones before it as can be: the variety comes early
            n = next((i for i, f in enumerate(found) if f["again"] or f["why"]), len(found))
            if n > 2:
                C = _unit(np.asarray([f["centre"] for f in found[:n]], np.float32) - mean)
                near, left, line = np.zeros(n), list(range(n)), []
                while left:
                    i = max(left, key=lambda j: 1 - j / n - near[j])
                    left.remove(i)
                    line.append(found[i])
                    near = np.maximum(near, C @ C[i])
                found[:n] = line
        with self._cg_lock():
            # named or blacklisted while this ran: still gone
            seen_now = state["seen"][:]
            fresh = []
            for f in found:
                s = next((s for s in seen_now if self._cg_is_seen(f["centre"], [s], mean, OWN_SAME.get(own, SAME))), None)
                drop(s) if s else fresh.append(f)
            at1 = kind == 1 if moments else np.array([pool[sids[w]].get("tier") == "legendaire" for w in which], bool)
            tally["scenes"] = len({int(w) for w in which[at1]})
            if moments:
                tally["moments"] = int(at1.sum())
            mine = [g for g in state["groups"] if g.get("like") and not g.get("again")]      # batches you asked for stay first
            x = view[0] if view is not None else idx
            read = [x._key_rows.get(spans[w][2], (0, 0)) for w in everyone] if every else []
            stage("")
            io = np.array(self._cg_io or [(0.0, 1.0)]).sum(axis=0)
            state["took"] = {"s": round(sum(took.values()), 1), "steps": {k: round(v, 1) for k, v in took.items() if k and v >= 0.1},
                             "read": round(float(io[0] / max(io[1], 1e-9)), 2), "cores": cores.count()}      # read: this share of the reading steps was getting the frames
            state["read"] = {"frames": int(sum(b - a for a, b in read)), "scenes": sum(b > a for a, b in read)} if every else None
            state.update(groups=mine + fresh, turn=turn + 1, tally=tally if love or moments else None, mean=[round(float(x), 5) for x in mean], at=time.time(), last=None)
            self._cg_save(bank)
        return {"groups": len(fresh), "frames": len(X), "scenes": len({int(w) for w in which})}

    def _cg_side(self, idx, vr: bool) -> dict:
        """{scene id: row} of every scene on this side that Peaks has looked at, graded or not."""
        return {str(x["scene_id"]): x for x in self._catalogue_all()
                if bool(x.get("vr")) == vr and str(x["scene_id"]) in idx.sid_key}

    def _cg_walk(self, x, scenes, spans, stopped, see):
        """see(rows, frames, whose) over every frame `x` has of these scenes, whole scenes at a
        time, spread over the cores and handed back in order: (what it gave, how many scenes so far)."""
        def parts():
            part, n = [], 0
            for k, w in enumerate(scenes):
                a, b = x._key_rows.get(spans[w][2], (0, 0))
                if b > a:
                    part.append((a, b, int(w)))
                    n += b - a
                if part and n >= AT_ONCE:
                    yield part, k + 1
                    part, n = [], 0
            if part:
                yield part, len(scenes)

        def one(p):
            part, done = p
            t0 = time.perf_counter()
            M = np.concatenate([x.rows(a, b) for a, b, _ in part])
            t1 = time.perf_counter()
            out = see(np.concatenate([np.arange(a, b) for a, b, _ in part]), M, np.concatenate([np.full(b - a, w) for a, b, w in part]))
            self.__dict__.setdefault("_cg_io", []).append((t1 - t0, time.perf_counter() - t0))
            return out, done
        for got in cores.each(one, parts()):
            if stopped():
                return
            yield got

    @staticmethod
    def _cg_scenes(fn, n, stopped, stage=None):
        """fn(k) for scene 0 to n - 1, spread over the cores: a list in order, or None if stopped."""
        out = []
        for part in cores.each(lambda s: [fn(k) for k in range(s.start, s.stop)], cores.split(n, SCENES_AT_ONCE)):
            if stopped():
                return None
            out += part
            if stage is not None:
                stage(len(out) / n)
        return out

    def _cg_every_frame(self, view, C, scenes, spans, stopped, stage, fit: float = 0.0, most: int = KEEP_FRAMES):
        """Puts every frame with the group it's most like. For each group the best frame of
        each of its best scenes (their rows, whose, which group), and how many scenes have one.
        `fit`: only those at least this much as like it as its clearest dozen are."""
        x, see = view
        kept, most, T = [], most + ROUND_EDGE, C.T

        def best(rows, M, w):
            sim = see(M, w) @ T
            g = sim.argmax(axis=1)
            s = sim[np.arange(len(g)), g]
            o = np.lexsort((-s, w, g))
            o = o[np.r_[True, (np.diff(g[o]) != 0) | (np.diff(w[o]) != 0)]]
            o = o[s[o] > 1e-6]                         # nothing of its own to go by
            return rows[o], w[o], g[o], s[o]
        for got, done in self._cg_walk(x, scenes, spans, stopped, best):
            kept.append(got)
            stage(f"reading every frame, {100 * done // len(scenes)}%")
        if stopped():
            return None
        rows, w, g, s = (np.concatenate(z) if kept else np.zeros(0, np.int64) for z in (zip(*kept) if kept else [()] * 4))
        n = np.bincount(g, minlength=len(C))
        o = np.lexsort((-s, g))
        start = np.r_[0, np.cumsum(n)[:-1]]
        keep = np.arange(len(o)) - np.repeat(start, n) < most
        if fit:
            clear = np.array([s[o[a:a + min(k, 12)]].mean() if k else 0.0 for a, k in zip(start, n)])
            fits = s[o] >= fit * clear[g[o]]
            n, keep = np.bincount(g[o][fits], minlength=len(C)), keep & fits
        o = o[keep]
        return rows[o], w[o], g[o], n

    @staticmethod
    def _cg_apart(idx, sk, raw, which, scenes, spans, like):
        """Frames without what their scene looks like throughout: (them, which of the sample
        they are, the frame you pointed at seen the same way, how to see any other frame so,
        each scene's plain average)."""
        lay = sk._layout(idx)
        ok = np.zeros(len(spans), bool)
        ok[scenes] = True
        first, end = (np.searchsorted(lay["which"], scenes, side=s) for s in ("left", "right"))
        mean, undress = np.zeros((len(ok), sk.vecs.shape[1]), np.float32), np.zeros(sk.vecs.shape[1])
        plain = np.zeros_like(mean)

        def scene(k):
            w, a, b = scenes[k], first[k], end[k]
            M = _unit(sk.vecs[a:b].astype(np.float32) if b > a else idx.rows(*spans[w][:2]) @ sk.proj)      # (else too short for the sketch)
            return _room(M), M.mean(axis=0), M[:max(1, len(M) // 8)].mean(axis=0) - M[-max(1, len(M) * 2 // 5):].mean(axis=0)
        for w, (room, avg, less) in zip(scenes, ConceptGroupsMixin._cg_scenes(scene, len(scenes), lambda: False)):
            mean[w], plain[w] = room, avg
            undress += less
        undress = _unit(undress.astype(np.float32))    # which way every scene goes as the clothes come off: not a position

        def off(R):
            return R - (R @ undress)[:, None] * undress
        R = off(raw - mean[which])
        much = np.linalg.norm(R, axis=1)
        n = np.bincount(which, minlength=len(ok))
        per = np.bincount(which, much, len(ok)) / np.maximum(n, 1)
        still = (n > 0) & (per < STILL * np.median(per[n > 0]))
        keep = np.flatnonzero(~still[which] & (much > 1e-3))
        q = None
        if like is not None:
            a, b, _ = spans[its := next(i for i, s in enumerate(spans) if s[2] == idx.sid_key[str(like[0])])]
            j = a + int(np.argmin(np.abs(idx.times[a:b] - float(like[1]))))
            q = _unit(off(_unit(idx.take(np.array([j])) @ sk.proj) - mean[its])[0])

        def see(M, w):
            return _unit(off(_unit(M @ sk.proj) - mean[w])) * ~still[w][:, None]
        return _unit(R[keep]), keep, q, (idx, see), plain

    def _cg_acts_before(self, state, was, X, which) -> None:
        """Positions kept from when a scene's plain average was taken out (`was`: the sample seen
        that way), as they're seen now, so the ones you named or blacklisted stay gone."""
        with self._cg_lock():
            if state.get("sees") == 2:
                return
            for s in [*state["seen"], *state["later"], *state["groups"]]:
                if len(s["centre"]) != X.shape[1]:
                    continue
                order = np.argsort(-(was @ _unit(np.asarray(s["centre"], np.float32))))[:4000]
                first = order[np.sort(np.unique(which[order], return_index=True)[1])][:CLEAREST]
                s["centre"] = [round(float(x), 5) for x in _unit(X[first].mean(axis=0))]
            state["sees"] = 2

    def _cg_by_marks(self, state, X, which, spans) -> None:
        """Outfits and attributes you named when those lists went by words, as they're seen now, so
        they stay gone: what the scenes you said yes to for that concept share."""
        old = [s for s in state["seen"] if s.get("slug") and len(s["centre"]) != X.shape[1]]
        for s in old:
            keys = {x.key for x in self._cx_store().for_profile(s["slug"]) if x.label}
            its = X[[i for i, w in enumerate(which) if spans[w][2] in keys]]
            if len(its):
                with self._cg_lock():
                    s["centre"] = [round(float(x), 5) for x in _unit(its.mean(axis=0))]

    @staticmethod
    def _cg_apart_groups(X, which, k: int, seed: int, alike: float, alone=contextlib.nullcontext()) -> list:
        """Many small groups, each sharpened to what its clearest scenes share; ones that turn
        out alike are one. Without that a high `k` mostly gives muddled groups.
        `alone`: held while a model is fitted, one at a time in all of Peaks."""
        from sklearn.cluster import MiniBatchKMeans

        k = max(3, k)
        with alone:
            lab = MiniBatchKMeans(k, batch_size=4096, n_init=3, max_iter=60, random_state=seed).fit_predict(X)
        parts = sorted((m for g in range(k) if len(m := np.flatnonzero(lab == g))), key=len, reverse=True)
        C, mid = _unit(np.stack([X[m].mean(axis=0) for m in parts])), X.mean(axis=0)
        cut = np.flatnonzero(np.r_[True, np.diff(which) != 0])      # the frames are in scene order: where each scene starts
        end, n = np.r_[cut[1:], len(which)], min(CLEAREST, len(cut))

        def sharper(C):
            def some(part):
                sim, out = X @ C[part].T, np.empty_like(C[part])
                best = np.maximum.reduceat(sim, cut, axis=0)
                for j in range(sim.shape[1]):
                    at = np.argpartition(-best[:, j], n - 1)[:n]    # the best frame of each of the n best scenes
                    out[j] = _unit(X[[cut[a] + int(np.argmax(sim[cut[a]:end[a], j])) for a in at]].mean(axis=0))
                return out
            return some
        for _ in range(SHARPEN):
            C = np.concatenate(list(cores.each(sharper(C), cores.split(len(C), 16))))
        keep: list = []
        A = _unit(C - mid)
        for i in range(len(C)):
            if not keep or float((A[keep] @ A[i]).max()) < alike:
                keep.append(i)
        K = C[keep].T
        near, sure = (np.concatenate(z) for z in zip(*cores.each(lambda s: (lambda sim: (sim.argmax(axis=1), sim.max(axis=1)))(X[s] @ K), cores.split(len(X), AT_ONCE))))
        groups = [np.flatnonzero(near == g) for g in range(len(keep))]
        return [m[sure[m] >= np.median(sure[m])] for m in groups if len(m)]      # the clearer half stands for it

    def _cg_love_pool(self, idx, vr: bool) -> dict:
        """{scene id: row} of your Légendaires and the other graded scenes."""
        rows = {str(x["scene_id"]): x for x in self._catalogue_all()
                if bool(x.get("vr")) == vr and str(x["scene_id"]) in idx.sid_key}
        best = [s for s, x in rows.items() if x.get("tier") == "legendaire"]
        rest = [s for s, x in rows.items() if x.get("tier") in ("exceptionnelle", "merveilleuse", "rejected")]
        kind = "VR " if vr else ""
        if len(best) < LOVE_MIN:
            raise RuntimeError(f"Not enough yet: this needs {LOVE_MIN} {kind}Légendaires that Peaks has looked at, and you have {len(best)}")
        if len(rest) < LOVE_MIN:
            raise RuntimeError(f"Not enough yet: this needs {LOVE_MIN} other graded {kind}scenes to compare your Légendaires with, and you have {len(rest)}")
        rest = np.random.default_rng(0).permutation(rest)[:LOVE_REST]
        return {s: rows[s] for s in [*best, *map(str, rest)]}

    def _cg_moments_pool(self, idx, vr: bool) -> dict:
        """The frames of the moments you saved or gave a 👍 (kind 1), other frames of the
        same scenes (2) and the moments you gave a 👎 (3), as rows of the index; and those
        scenes' catalogue rows."""
        rows, got, down, liked, frames = self._cg_liked(idx, vr)
        n = sum(len(f) for f in got.values())
        if n < MOMENTS_MIN or len(got) < MOMENTS_IN:
            what = "VR " if vr else ""
            raise RuntimeError(f"Not enough yet: this needs {MOMENTS_MIN} saved or liked moments in {MOMENTS_IN} {what}scenes that Peaks has "
                               f"looked at, and you have {n} in {len(got)}")
        if n > MOMENTS_MOST:
            keep = set(np.random.default_rng(0).permutation([i for f in got.values() for i in f])[:MOMENTS_MOST].tolist())
            got = {s: f for s, w in got.items() if (f := [i for i in w if i in keep])}
        at, kind = [], []
        for s, f in got.items():
            a, b = idx._key_rows[idx.sid_key[s]]
            tt = idx.times[a:b]
            away = np.flatnonzero(np.abs(tt[:, None] - np.asarray(liked[s], np.float32)[None]).min(axis=1) >= MOMENT_AWAY)
            if len(away) > MOMENT_REST:
                away = away[np.linspace(0, len(away) - 1, MOMENT_REST).round().astype(int)]
            at += f + [a + int(i) for i in away]
            kind += [1] * len(f) + [2] * len(away)
        for s, w in down.items():
            f = [i for i in frames(s, w) if i not in got.get(s, ())] if s in rows else []
            at += f
            kind += [3] * len(f)
        return {"rows": np.asarray(at, np.int64), "kind": np.asarray(kind, np.int8),
                "pool": {s: rows[s] for s in {*got, *(s for s in down if s in rows)}}}

    def _cg_liked(self, idx, vr: bool):
        """(this side's rows, {scene: its saved and 👍 moments' frames}, {scene: its 👎
        times}, {scene: its saved and 👍 times}, how to find a moment's frame). Lingering on a moment isn't an answer:
        not counted."""
        profile = self.cfg.markers.tag_name
        rows = self._cg_side(idx, vr)
        liked: dict[str, list] = {}
        down: dict[str, list] = {}
        try:
            for m in self._saved_markers(profile):
                liked.setdefault(str(m.get("scene_id")), []).append(float(m.get("seconds") or 0.0))
        except Exception:  # noqa: BLE001 — Stash can't say: your 👍s alone
            pass
        for lab in self._label_store().for_profile(profile):
            if lab.source == "explicit" and lab.key in idx.key_meta:
                sid = str(idx.key_meta[lab.key].get("scene_id"))
                (liked if lab.label == 1 else down).setdefault(sid, []).append(float(lab.time))

        def frames(sid, when) -> list:
            """The frame nearest each moment; ones close together count once."""
            a, b = idx._key_rows[idx.sid_key[sid]]
            out, last = [], None
            for w in sorted(when):
                if b <= a or (last is not None and w - last <= MOMENT_SAME):
                    continue
                k = int(np.argmin(np.abs(idx.times[a:b] - w)))
                if abs(float(idx.times[a + k]) - w) <= MOMENT_FRAME:
                    last = w
                    if a + k not in out:
                        out.append(a + k)
            return out

        return rows, {s: f for s, w in liked.items() if s in rows and (f := frames(s, w))}, down, liked, frames

    @staticmethod
    def _cg_moments(X, which, kind) -> list:
        """[(the moments that show one look, {"count", "of", "clear", "disliked"})] for every
        look in MOMENT_SCENES scenes or more. `clear`: how much more common it is at your
        moments than in the rest of those scenes, when that's beyond luck, else 0."""
        from scipy.cluster.hierarchy import fcluster, linkage

        fav = np.flatnonzero(kind == 1)
        M = X[fav].astype(np.float64)
        if len(fav) < 2:
            return []
        tree = linkage(M, "average", metric="cosine")
        cuts = [fcluster(tree, d, "distance") for d in MOMENT_ALIKE]

        def looks(m, level) -> list:
            """The looks inside these moments: one, or the several that a stricter cut tells apart."""
            for lv in range(level, len(cuts)):
                parts = [p for g in np.unique(cuts[lv][m]) if len(np.unique(which[fav[p := m[cuts[lv][m] == g]]])) >= MOMENT_SCENES]
                if len(parts) > 1:
                    C = _unit(np.stack([M[p].sum(axis=0) for p in parts]))
                    if float((C @ C.T).min()) < MOMENT_SPLIT:
                        return [x for p in parts for x in looks(p, lv + 1)]
            return [m]

        def per_scene(hit, k, side):
            """{scene: the share of its frames of this kind that show it}, on one side"""
            i = np.flatnonzero((kind == k) & side)
            s, inv = np.unique(which[i], return_inverse=True)
            return s, np.bincount(inv, hit[i], len(s)) / np.maximum(1, np.bincount(inv, minlength=len(s)))

        def compare(m) -> tuple[float, bool]:
            """Learned from the moments in one half of the scenes, counted in the other half, both ways."""
            a, b, d = [], [], []
            for h in (0, 1):
                here, own = half[which] == h, m[half[which[m]] == h]
                if len(own) < 3:
                    continue
                whole = X[own].sum(axis=0)
                sim = X @ _unit(whole)
                fair = sim.copy()                      # its own moments are judged against the others in it
                fair[own] = (_unit(whole - X[own]) * X[own]).sum(axis=1)
                mine, rest = fair[here & (kind == 1)], fair[here & (kind == 2)]
                # where it ends: what tells moments from the rest best
                edge = max(np.quantile(fair[own], np.linspace(0.02, 0.98, 25)), key=lambda e: (mine >= e).mean() - (rest >= e).mean())
                hit = (sim >= edge).astype(float)
                s1, x = per_scene(hit, 1, ~here)
                s2, y = per_scene(hit, 2, ~here)
                both = np.intersect1d(s1, s2)
                a.append(x[np.searchsorted(s1, both)])
                b.append(y[np.searchsorted(s2, both)])
                d.append(per_scene(hit, 3, half[which] != h)[1])
            if not a:
                return 0.0, False
            a, b, d = np.concatenate(a), np.concatenate(b), np.concatenate(d)
            gain = a - b
            sure = (len(gain) >= 3 and (gain > 0).sum() >= 3 and a.mean() >= LOVE_MORE * b.mean()
                    and gain.mean() >= LOVE_SURE * max(float(gain.std(ddof=1)), 1e-6) / np.sqrt(len(gain)))
            return float(gain.mean()) if sure else 0.0, len(d) >= 10 and float(d.mean()) * LOVE_MORE >= float(a.mean()) > 0

        scenes = np.unique(which)
        half = np.zeros(int(which.max()) + 1, int)
        half[scenes] = np.random.default_rng(1).permutation(len(scenes)) % 2
        out = []
        for g in np.unique(cuts[0]):
            for m in looks(np.flatnonzero(cuts[0] == g), 1):
                whole = M[m].sum(axis=0)
                own = (_unit(whole - M[m]) * M[m]).sum(axis=1)
                m = fav[m[own >= MOMENT_STRAY * np.median(own)]]
                if len(np.unique(which[m])) < MOMENT_SCENES:
                    continue
                clear, disliked = compare(m)
                out.append((m, {"count": len(m), "of": len(fav), "clear": round(clear, 4), "disliked": disliked}))
        return out

    def _cg_love(self, X, which, sids, pool) -> list:
        """[(the frames of a pattern among your Légendaires, [its share of your Légendaires,
        its share of the rest])]: only patterns clearly more common in your Légendaires."""
        from sklearn.cluster import MiniBatchKMeans

        at = np.flatnonzero(np.r_[True, np.diff(which) != 0])       # the frames are in scene order: where each scene starts
        scene = np.repeat(np.arange(len(at)), np.diff(np.r_[at, len(which)]))
        ids = [str(sids[which[i]]) for i in at]
        tier = [pool[s].get("tier") for s in ids]
        best = np.array([x == "legendaire" for x in tier])
        rest = np.array([x in ("exceptionnelle", "merveilleuse", "rejected") for x in tier])
        fav = best[scene]
        half = np.random.default_rng(1).permutation(len(ids)) % 2
        kept: list = []
        for h in (0, 1):
            mine = np.flatnonzero(fav & (half[scene] == h))
            other = best & (half != h)
            k = int(np.clip(len(mine) // FRAMES_PER_GROUP, 2, GROUPS[0] // 2))
            if len(mine) < k or not other.any():
                continue
            with self._train_lock:
                km = MiniBatchKMeans(k, batch_size=4096, n_init=3, max_iter=60, random_state=0).fit(X[mine])
            for g in range(k):
                m = mine[km.labels_ == g]
                if not len(m):
                    continue
                c = _unit(X[m].mean(axis=0))
                sim = X @ c
                edge = float(np.quantile(sim[m], 0.25))
                has = np.maximum.reduceat(sim, at) >= edge
                a, b, na, nb = has[other].mean(), has[rest].mean(), other.sum(), rest.sum()
                al = (has[other].sum() + has[rest].sum()) / (na + nb)
                sure = (a - b) / max(1e-9, np.sqrt(al * (1 - al) * (1 / na + 1 / nb)))
                if sure >= LOVE_SURE and a >= LOVE_MORE * b:
                    kept.append((float(a - b), c, np.flatnonzero(fav & (sim >= edge)), [round(float(a), 3), round(float(b), 3)]))
        out: list = []
        for gain, c, mem, share in sorted(kept, key=lambda x: -x[0]):       # both halves find the same ones: once each
            if not any(float(c @ o[0]) >= SAME for o in out):
                out.append((c, mem, share))
        return [(mem, {"share": share}) for _, mem, share in out]

    @staticmethod
    def _cg_sample(idx, sk, pool, turn: int = 0, most: int = SAMPLE):
        """Sketch rows spread evenly over the pool's scenes: (sketch rows, each one's
        span, the spans, the spans' scene ids)."""
        lay = sk._layout(idx)
        spans, sids, which = lay["spans"], lay["sids"], lay["which"]
        ok = np.fromiter((s in pool for s in sids), bool, count=len(sids))
        rr = np.flatnonzero(ok[which])
        n = len(np.unique(which[rr])) or 1
        per = max(1, most // n)
        cut = np.flatnonzero(np.diff(which[rr])) + 1
        take = []
        for seg in np.split(rr, cut):
            if len(seg) > per:
                spread = np.linspace(0, len(seg) - 1, per).round() if not turn else (np.arange(per) + turn * 0.618 % 1) * len(seg) / per
                seg = seg[spread.astype(int)]
            take.append(seg)
        rows = np.concatenate(take) if take else np.zeros((0,), np.int64)
        return rows, which[rows], spans, sids

    @staticmethod
    def _cg_doubt(show, sids, which, pool, ends, raw) -> str | None:
        """Why a group goes to the back of the line (None = it doesn't)."""
        c = _unit(raw[show].mean(axis=0))
        if float((raw[show] @ c).mean()) >= IDENTICAL:
            return "nearly identical frames"
        if float(ends[show].mean()) > MOSTLY:
            return "mostly the start or end of scenes"
        rows = [pool[sids[which[i]]] for i in show]
        for what, of in (("performer", lambda r: r.get("performer_ids") or []),
                         ("studio", lambda r: [r["studio"]] if r.get("studio") else [])):
            n: dict = {}
            for r in rows:
                for x in set(of(r)):
                    n[x] = n.get(x, 0) + 1
            if not n:
                continue
            top = max(n, key=n.get)
            if n[top] > MOSTLY * len(rows):
                if sum(top in of(r) for r in pool.values()) < COMMON * len(pool):
                    return f"mostly one {what}"
        return None

    def _cg_covered(self, found: list[dict], vr: bool, stopped=lambda: False, stage=lambda s: None) -> None:
        taught = self.trained_concepts(vr=vr)
        heads = [[(k, t) for k, t, _ in f["items"][:8]] for f in found]
        seen: dict = {}
        if any(self._cx_more(slug) is not None for slug, _ in taught):
            # the text-search model's view of those pictures is in a file per scene, unless it's in memory:
            # each file once, several at a time (one by one it's thousands of files, read again and again)
            clip, by = self._cx_clip_name(), {}
            for at in dict.fromkeys(x for h in heads for x in h):
                by.setdefault(at[0], []).append(at)
            for n, (at, got) in enumerate(cores.each(lambda at: (at, self._cx_clip_vectors(clip, at)), by.values())):
                if stopped():
                    return
                seen.update(zip(at, got))
                stage(f"checking them against your concepts, {100 * (n + 1) // len(by)}%")
        for f, at in zip(found, heads):
            if stopped():
                return
            for slug, nm in taught:
                p = self._cx_says(slug, at, seen)
                if len(p) and float((p > 0.5).mean()) >= COVERED:
                    f["why"], f["covered"] = f"looks like “{nm}”, which you already have", True
                    f["names"] = [nm]
                    break

    # --- one group at a time -------------------------------------------------------------------

    @staticmethod
    def _cg_is_seen(centre, seen: list[dict], mean, alike: float = SAME) -> bool:
        c = np.asarray(centre, np.float32)
        S = [s["centre"] for s in seen if len(s["centre"]) == len(c)]
        if not S:
            return False
        m = np.asarray(mean, np.float32)
        return float((_unit(np.asarray(S, np.float32) - m) @ _unit(c - m)).max()) >= alike

    @staticmethod
    def _cg_frames(items) -> list[dict]:
        return [{"key": k, "t": t, "scene_id": sid, "thumb": f"/api/frame?key={k}&t={t:g}"} for k, t, sid in items]

    def _cg_own(self, items, bank: str) -> list:
        """The frames still on this side: a scene may have been tagged VR since."""
        vr, vrs = bank.endswith("vr"), self._cx_vr_scenes()
        return [x for x in items if (str(x[2]) in vrs) == vr]

    def concept_groups(self, n: int = SHOW, bank: str = "") -> dict:
        """The next group to look at. Read-only."""
        if bank.startswith("all"):
            return self._cg_mix(n, bank)
        with self._cg_lock():
            st = self._cg_state(bank)
            out = {"at": st["at"], "left": len(st["groups"]), "group": None, "read": st.get("read"), "took": st.get("took"),
                   "undo": (st["last"] or {}).get("label"),
                   "skipped": sum(self._cg_old_skip(s) for s in st["seen"]), "tally": None}
            if t := st.get("tally"):                   # with what you named or blacklisted since it looked
                now = [s for s in st["seen"] if str(s.get("id", "")).startswith(t["stamp"] + "-")]
                out["tally"] = {**{k: v for k, v in t.items() if k != "stamp"},
                                "named": t["named"] + sum(bool(s.get("slug")) for s in now),
                                "blacklisted": t["blacklisted"] + sum(bool(s.get("black")) for s in now)}
            if st["groups"]:
                g = st["groups"][0]
                out["group"] = {"id": g["id"], "scenes": g["scenes"], "why": g["why"], "names": [n for n in g["names"] if self._cx_find(n, bank.endswith("vr"))][:5],        # yours, no others
                               
                                "again": bool(g.get("again")), "second": bool(g.get("second")) and not g.get("again"), "like": g.get("like"), "share": g.get("share"),
                                "count": g.get("count"), "of": g.get("of"), "clear": bool(g.get("clear")),
                                "items": self._cg_frames(self._cg_own(g["items"], bank)[:n]),
                                # one you pointed at goes on: how many scenes are left, these too, and how many you've been through
                                "ahead": len(self._cg_own(g["items"], bank)) if g.get("like") else None,
                                "past": sum(map(len, g.get("past") or []))}
            return out

    # --- your own words, to look at -------------------------------------------------------------------

    def concept_try(self, words: str, n: int = 48, vr: bool = False, skip: int = 0) -> dict:
        """The best frame of each scene for what you typed ("-word" steers away), one a scene, rejects left
        out, from the `skip`th on. Read-only: no concept, no mark. `why` when it can't yet."""
        words = " ".join(str(words or "").split())[:200]
        if not words:
            raise ValueError("type what you want to see")
        name = self._cx_clip_name()
        clip = self._cx_clip() if name else None           # (starts loading if it isn't there)
        if clip is None:
            return {"items": [], "more": False, "of": None, "why": "Typed searches need scenes with CLIP embeds, and those aren't loaded. "
                    "Try again in a few minutes. If it still says this, there are none, or there's no memory left for them."}
        side = self._cg_side(clip, vr)
        pool = [s for s, x in side.items() if x.get("tier") != "rejected"]
        q, top = self._clip_query_vector(words, template=True), min(skip + n + 1, 2000)
        sk = self._hl_sketch(name)
        if sk is not None:
            got = [(s, t) for s, _, t in sk.best_per_scene(clip, q, pool, top=top, candidates=max(200, 2 * top))]
        else:
            got = [(h.scene_id, h.time) for h in self._ranked_moments_for_scenes(pool, q, per_scene=1, model=name)[:top]]
        rows = [(clip.sid_key[str(s)], round(float(t), 2), str(s)) for s, t in got[skip:skip + n]]
        main = self._hl_loaded(self._model_name())
        return {"items": self._cg_frames(rows), "more": len(got) > skip + n, "why": None,
                "of": [len(pool), len(pool) if main is None else sum(x.get("tier") != "rejected" for x in self._cg_side(main, vr).values())]}

    # --- the wall ---------------------------------------------------------------------------------

    def concept_wall(self, n: int = 48, vr: bool = False) -> list[dict]:
        """Frames as different from each other as can be, one a scene, rejects left out: a
        third of them (`odd`) like no position or whole look that has a batch. Read-only."""
        model = self._model_name()
        idx = self._hl_loaded(model)
        sk = self._hl_sketch(model, build=False) if idx is not None and idx.size else None
        if sk is None:
            return []
        lay = sk._layout(idx)
        pool = {s for s, x in self._cg_side(idx, vr).items() if x.get("tier") != "rejected"}
        rng = np.random.default_rng()
        here = np.array([i for i, s in enumerate(lay["sids"]) if s in pool], np.int64)
        got, looks, moves = [], [], []
        for w in rng.permutation(here)[:max(WALL_FROM, 8 * n)]:
            a, b = np.searchsorted(lay["which"], [w, w + 1])
            r = sk.rows[a:b]
            t = idx.times[r]
            ok = np.flatnonzero((t > 0.05 * t[-1]) & (t < 0.95 * t[-1])) if b > a else []      # not a title
            if not len(ok):
                continue
            M = _unit(sk.vecs[a:b].astype(np.float32))
            i = int(rng.choice(ok))
            got.append(int(r[i]))
            looks.append(M[i])
            moves.append(M[i] - _room(M))
        if not got:
            return []
        X, R = np.stack(looks), _unit(np.stack(moves))
        mean = X.mean(axis=0)
        X = _unit(X - mean)
        near = np.zeros(len(X), np.float32)            # how like a batch it is
        side = "vr" if vr else ""
        with self._cg_lock():
            has = [[g["centre"] for k in ("groups", "seen") for g in self._cg_state(b + side)[k] if len(g["centre"]) == X.shape[1]] for b in ("acts", "")]
        for Z, C, m in ((R, has[0], 0.0), (X, has[1], mean)):
            if C:
                s = (Z @ _unit(np.asarray(C, np.float32) - m).T).max(axis=1)
                near += (s - s.mean()) / (s.std() + 1e-6)
        order = np.argsort(near, kind="stable")
        odd = set(order[len(order) // 50:max(n, len(order) // 4)].tolist()) if any(has) else set()       # (the very oddest are blanks)
        left = [rng.permutation([i for i in range(len(X)) if (i in odd) == o]).tolist() for o in (False, True)]
        line: list = []
        close = np.full(len(X), -1.0, np.float32)
        while len(line) < n and any(left):
            of = left[1] if (len(line) % 3 == 2 or not left[0]) and left[1] else left[0]
            i = min(of[:WALL_TRIES], key=lambda j: close[j])       # of a few, the one least like those already up
            of.remove(i)
            line.append(i)
            close = np.maximum(close, X @ X[i])
        rows = [(idx.keys[got[i]], round(float(idx.times[got[i]]), 2), str(idx.scene_ids[got[i]])) for i in line]
        return [{**f, "odd": i in odd} for f, i in zip(self._cg_frames(rows), line)]

    # --- "All patterns": four lists taking turns ---------------------------------------------------

    @staticmethod
    def _cg_mixed(bank: str) -> list[str]:
        return [b + bank.removeprefix("all") for b in MIX]

    def _cg_run_mix(self, job, wait_on, bank: str) -> dict:
        """Looks again in all four, one after the other; each is there to go through once it's done."""
        class Part:                                    # the job, saying which list it's on
            def __init__(self, what):
                object.__setattr__(self, "what", what)

            cancelled = property(lambda self: job.cancelled)

            def __setattr__(self, k, v):
                setattr(job, k, {**v, "stage": f"{self.what}: {v['stage']}"} if k == "progress" else v)

        out, why = {"groups": 0, "frames": 0, "scenes": 0}, []
        for k, (b, what) in enumerate(zip(self._cg_mixed(bank), MIX.values())):
            what = f"{what} ({k + 1} of {len(MIX)})"
            if job is not None and job.cancelled:
                break
            try:
                got = self.run_concept_groups(None if job is None else Part(what), wait_on, b)
            except RuntimeError as exc:                # (attributes need enough performers named in Stash; the others don't)
                why.append(exc)
                continue
            out = {"groups": out["groups"] + got["groups"], **{k: max(out[k], got.get(k, 0)) for k in ("frames", "scenes")}}
        if len(why) == len(MIX):
            raise why[0]
        return out

    def _cg_mix(self, n: int, bank: str) -> dict:
        """The next batch, from the list whose turn it is. Read-only."""
        with self._cg_lock():
            mix, banks = self._cg_state(bank), self._cg_mixed(bank)
            all_ = {b: self._cg_state(b) for b in banks}
            k = int(mix.get("turn") or 0)
            line = [b for b in banks[k:] + banks[:k] if all_[b]["groups"]]
            line.sort(key=lambda b: bool(all_[b]["groups"][0].get("again")))        # new ones first, from any of them
            out = self.concept_groups(n, line[0] if line else banks[0])
            if out["group"]:
                out["group"]["kind"] = line[0].removesuffix("vr") or "look"
            last = all_[mix["was"]]["last"] if mix.get("was") in all_ else None
            read = max((st["read"] for st in all_.values() if st.get("read")), key=lambda r: r["frames"], default=None)
            lists = [{"what": MIX[b.removesuffix("vr")], **st["took"]} for b, st in all_.items() if st.get("took")]
            return {**out, "took": {"s": round(sum(x["s"] for x in lists), 1), "lists": lists} if lists else None, "at": max((st["at"] for st in all_.values() if st["at"]), default=None), "read": read, "tally": None,
                    "left": sum(len(st["groups"]) for st in all_.values()), "undo": (last or {}).get("label"),
                    "skipped": sum(self._cg_old_skip(s) for st in all_.values() for s in st["seen"])}

    def _cg_in_mix(self, bank: str, gid: str, act, stay: bool = False) -> dict:
        """Does it in the list that batch is from; then it's the next one's turn (`stay`: still this one's)."""
        with self._cg_lock():
            banks = self._cg_mixed(bank)
            b = next((b for b in banks if any(g["id"] == gid for g in self._cg_state(b)["groups"])), banks[0])
            out = act(gid, bank=b)
            self._cg_state(bank).update(turn=(banks.index(b) + (not stay)) % len(banks), was=b)
            self._cg_save(bank)
        return out

    def _cg_get(self, gid: str, bank: str = "") -> tuple[int, dict]:
        for i, g in enumerate(self._cg_state(bank)["groups"]):
            if g["id"] == gid:
                return i, g
        raise LookupError("that group isn't in the list any more — here's the next one")

    def concept_group_later(self, gid: str, bank: str = "") -> dict:
        """Another batch, please: this one goes to the back and may come round again."""
        if bank.startswith("all"):
            return self._cg_in_mix(bank, gid, self.concept_group_later)
        with self._cg_lock():
            st = self._cg_state(bank)
            i, g = self._cg_get(gid, bank)
            st["groups"].append(st["groups"].pop(i))
            g["again"] = True
            g.pop("gain", None)
            st["later"] = (st["later"] + [{"centre": g["centre"], **({"tidy": True} if g.get("few") is not None else {})}])[-LATER:]
            st["last"] = {"kind": "later", "label": "new batch", "group": g}
            self._cg_save(bank)
        return {"later": gid, "left": len(st["groups"])}

    def concept_group_more(self, gid: str, n: int = SHOW, bank: str = "") -> dict:
        """The next scenes like the frame you pointed at: the first `n`, on screen now, are behind you."""
        if bank.startswith("all"):
            return self._cg_in_mix(bank, gid, lambda gid, bank: self.concept_group_more(gid, n, bank), stay=True)
        with self._cg_lock():
            st = self._cg_state(bank)
            i, g = self._cg_get(gid, bank)
            own = self._cg_own(g["items"], bank)
            if not g.get("like") or len(own) <= n:
                raise ValueError("that's all of them for this frame")
            k = g["items"].index(own[n])
            g["past"] = (g.get("past") or []) + [g["items"][:k]]
            g["items"] = g["items"][k:]
            st["groups"].insert(0, st["groups"].pop(i))
            st["last"] = {"kind": "more", "label": "more like this", "group": {"id": gid}}
            self._cg_save(bank)
        return {"more": gid, "ahead": len(own) - n}

    def concept_group_blacklist(self, gid: str, bank: str = "") -> dict:
        """Never show this pattern again, not even after looking again."""
        if bank.startswith("all"):
            return self._cg_in_mix(bank, gid, self.concept_group_blacklist)
        with self._cg_lock():
            st = self._cg_state(bank)
            i, g = self._cg_get(gid, bank)
            st["groups"].pop(i)
            st["seen"].append({"id": gid, "centre": g["centre"], "black": True, "at": time.time()})
            st["last"] = {"kind": "blacklist", "label": "blacklist", "group": g}
            self._cg_save(bank)
        return {"blacklisted": gid}

    @staticmethod
    def _cg_old_skip(s: dict) -> bool:
        """Hidden by the old Skip button: neither named nor blacklisted on purpose."""
        return not s.get("slug") and not s.get("black")

    def concept_group_unskip(self, bank: str = "") -> dict:
        """Forget what the old Skip hid. The patterns return the next time Peaks looks."""
        if bank.startswith("all"):
            return {"back": sum(self.concept_group_unskip(b)["back"] for b in self._cg_mixed(bank))}
        with self._cg_lock():
            st = self._cg_state(bank)
            keep = [s for s in st["seen"] if not self._cg_old_skip(s)]
            n = len(st["seen"]) - len(keep)
            st["seen"] = keep
            self._cg_save(bank)
        return {"back": n}

    # --- naming -----------------------------------------------------------------------------------

    def _cg_renamed(self, slug: str, old: str, new: str) -> None:
        """A concept goes by another name now: so do the patterns that mention it."""
        said = "looks like “{}”, which you already have".format
        with self._cg_lock():
            for bank in BANKS:
                if bank.endswith("vr") != self._cx_is_vr(slug):
                    continue
                hit = [g for g in self._cg_state(bank)["groups"] if g.get("why") == said(old)]
                for g in hit:
                    g["why"], g["names"] = said(new), [new if n == old else n for n in g["names"]]
                if hit:
                    self._cg_save(bank)

    def _cg_mark(self, name: str, items: list[dict], bank: str = "") -> tuple[dict, list]:
        """Save marks, and what they replaced (for Undo): [key, t, label before or None, its scene, label now]."""
        vr = bank.endswith("vr")
        slug = self._cx_find(name, vr)
        was = {} if slug is None else {(x.key, round(x.time, 2)): int(x.label) for x in self._cx_store().for_profile(slug)}
        out = self.concept_label_many(name, items, vr=vr)
        return out, [[x["key"], round(float(x["t"]), 2), was.get((x["key"], round(float(x["t"]), 2))),
                      x.get("scene_id"), x.get("label")] for x in items]

    def concept_group_name(self, gid: str, name: str, no: list | None = None, n: int = SHOW,
                           bank: str = "", shown: list | None = None) -> dict:
        """This group is `name`: its shown frames are yes, except the ones in `no`
        ([[key, t], …]). `shown`: the ones on your screen, should their order have changed since. Returns the short round that shows where it ends."""
        if bank.startswith("all"):
            return self._cg_in_mix(bank, gid, lambda gid, bank: self.concept_group_name(gid, name, no, n, bank, shown))
        from .concepts import _slug

        name = (name or "").strip()
        if not _slug(name):
            raise ValueError("give it a name — a few plain words")
        off = {(str(k), round(float(t), 2)) for k, t in no or []}
        with self._cg_lock():
            st = self._cg_state(bank)
            i, g = self._cg_get(gid, bank)
            own = self._cg_own(g["items"], bank)
            if shown:
                on = {(str(k), round(float(t), 2)) for k, t in shown}
                own = [x for x in own if (x[0], round(float(x[1]), 2)) in on]
            items = [{**f, "label": 0 if (f["key"], f["t"]) in off else 1} for f in self._cg_frames(own if shown else own[:n])]
            if not any(x["label"] for x in items):
                raise ValueError("every frame is marked as not it — blacklist the batch instead")
            new = self._cx_find(name, bank.endswith("vr")) is None
            out, was = self._cg_mark(name, items, bank)
            slug = out["slug"]
            if new and bank.removesuffix("vr") in KIND:
                self.concept_bucket(slug, KIND[bank.removesuffix("vr")])
            st["groups"].pop(i)
            st["seen"].append({"id": gid, "centre": g["centre"], "slug": slug, "at": time.time()})
            st["last"] = {"kind": "name", "label": f"“{out['name']}”", "group": g, "slug": slug, "new": new, "was": was}
            self._cg_save(bank)
            done = self._cx_store().labeled_ids(slug)
            edge = [x for x in self._cg_own(g["edge"], bank) if (x[0], x[1]) not in done][:ROUND_EDGE]
            used = {x[2] for x in edge}
            far = [x for x in self._cg_own(g["far"], bank) if (x[0], x[1]) not in done and x[2] not in used][:ROUND_FAR]
            out["round"] = self._cg_frames(edge + far)
        return out

    def concept_group_round(self, slug: str, items: list[dict], bank: str = "") -> dict:
        """The round after naming. Its marks belong to that naming: Undo takes both back."""
        if bank.startswith("all"):
            bank = self._cg_state(bank).get("was") or bank.removeprefix("all")
        with self._cg_lock():
            st = self._cg_state(bank)
            nm = self._cx_reg()[self._cx_slug_of(slug)]["name"]
            out, was = self._cg_mark(nm, items, bank)
            last = st["last"]
            if last and last["kind"] == "name" and last["slug"] == out["slug"]:
                have = {(w[0], w[1]): w for w in last["was"]}
                for w in was:
                    if (w[0], w[1]) in have:
                        have[(w[0], w[1])][4:] = w[4:]
                    else:
                        last["was"].append(w)
                self._cg_save(bank)
        return out

    def concept_group_undo(self, bank: str = "") -> dict:
        """Take back the last name, new batch or blacklist — only what that step did."""
        if bank.startswith("all"):
            with self._cg_lock():
                mix = self._cg_state(bank)
                if mix.get("was") not in self._cg_mixed(bank):
                    raise LookupError("nothing to undo")
                out = self.concept_group_undo(mix["was"])
                mix.update(turn=self._cg_mixed(bank).index(mix["was"]), was=mix["was"] if self._cg_state(mix["was"])["last"] else None)
                self._cg_save(bank)
            return out
        from ..labels import LabelStore

        with self._cg_lock():
            st = self._cg_state(bank)
            last = st["last"]
            if not last:
                raise LookupError("nothing to undo")
            if last["kind"] == "more":                  # a screen back, and again as long as there are any
                g = self._cg_get(last["group"]["id"], bank)[1]
                g["items"] = g["past"].pop() + g["items"]
                st["last"] = last if g["past"] else None
                self._cg_save(bank)
                return {"undone": "more"}
            g = last["group"]
            if last["kind"] in ("later", "split"):       # (split: a step kept from before that button went)
                st["groups"] = [x for x in st["groups"] if x["id"] not in {g["id"], *last.get("parts", [])}]
                if last["kind"] == "later" and st["later"]:
                    st["later"].pop()
                    g = {**g, "again": False}
            else:
                st["seen"] = [s for s in st["seen"] if s.get("id") != g["id"]]
            if last["kind"] == "name" and last["slug"] in self._cx_reg():
                slug = last["slug"]
                with LabelStore.editing(self._cx_labels_path()) as store:
                    now = {(x.key, round(x.time, 2)): int(x.label) for x in store.for_profile(slug)}
                    for k, t, label, sid, *said in last["was"]:
                        if said and now.get((k, t)) != said[0]:
                            continue                        # answered again since: that stands
                        if label is None:
                            store.remove_one(k, t, slug)
                        else:
                            store.add(k, t, label, slug, scene_id=sid)
                    left = sum(store.counts(slug))
                if last["new"] and not left:
                    self.concept_delete(slug)
                else:
                    self.concept_train(slug)
            st["groups"].insert(0, g)
            st["last"] = None
            self._cg_save(bank)
        return {"undone": last["kind"]}
