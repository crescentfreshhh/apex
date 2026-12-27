"""What makes a Légendaire: which of your concepts, and pairs of them, turn up more
often in your Légendaires than in the other scenes you graded.

With many concepts there are hundreds of pairs, and some look special by luck. So a
finding has to pass all of these:
  * it beats the best that chance gives any of them (`_chance`);
  * scenes are compared with others of about the same length (longer ones show more);
  * a performer counts as one voice, however many of the scenes are theirs;
  * it points the same way in two halves of your performers;
  * a pair does better than each of its two concepts does without the other.

It's worked out in the background (`highlights_warm`) and kept in state/; a page only
reads it. Flat scenes only. Nothing here grades anything.
"""

from __future__ import annotations

import json
import time

import numpy as np

from .cxcheckup import shown

NEED = 60                  # Légendaires, and other graded scenes, before it says anything
MIN_SCENES = 10            # a finding shows in at least this many Légendaires …
MIN_VOICES = 5             # … by at least this many performers
LIFT = 1.3                 # and at least this much more (or less) often
PAIR_BEATS = 1.15          # a pair against the better of its two concepts
MOST_CONCEPTS = 100        # pairs grow fast: the most marked ones, past this
SHOW, SHOW_LESS, SAME = 8, 4, 3       # cards, and how many may share a concept
FLIPS = 400


def _voices(R: np.ndarray) -> np.ndarray:
    """How surely each column of (performer × thing) leans one way, a performer being one voice."""
    return R.sum(axis=0) / np.sqrt(np.maximum((R ** 2).sum(axis=0), 1e-9))


def _lean(X: np.ndarray, y: np.ndarray, strata: np.ndarray, who: np.ndarray, n_who: int) -> np.ndarray:
    """(performer × thing): how much of it goes with being a Légendaire, among scenes of like length."""
    out = np.zeros((n_who, X.shape[1]), np.float32)
    for s in np.unique(strata):
        k = np.flatnonzero(strata == s)
        x = X[k].astype(np.float32)
        np.add.at(out, who[k], (x - x.mean(axis=0)) * (y[k] - y[k].mean()).astype(np.float32)[:, None])
    return out / np.sqrt(np.maximum(np.bincount(who, minlength=n_who), 1)).astype(np.float32)[:, None]


def _chance(R: np.ndarray, rng) -> float:
    """The surest any of them would look if grades had nothing to do with it (95 times in 100)."""
    d = np.sqrt(np.maximum((R ** 2).sum(axis=0), 1e-9))
    flips = rng.choice(np.array([-1.0, 1.0], np.float32), (FLIPS, len(R)))
    top = np.zeros(FLIPS)
    for a in range(0, R.shape[1], 1000):
        top = np.maximum(top, np.abs(flips @ R[:, a:a + 1000] / d[a:a + 1000]).max(axis=1))
    return float(np.quantile(top, 0.95))


def find(X: np.ndarray, y: np.ndarray, length: np.ndarray, who: np.ndarray, pairs: list[tuple[int, int]]) -> tuple[list, list]:
    """X: scene × (concepts, then `pairs` of them), shown or not. y: 1 Légendaire, 0 another grade.
    `who`: its performer, 0… → (what turns up more, what turns up less): {"col", "in", "others", "scenes", "sure"}."""
    n_who, n_one = int(who.max()) + 1, X.shape[1] - len(pairs)
    y = y.astype(np.float32)
    strata = np.searchsorted(np.quantile(length, [0.25, 0.5, 0.75]), length)
    a = X[y == 1].mean(axis=0)
    b, share = np.zeros(X.shape[1]), 0.0
    for s in np.unique(strata):                              # the others, as if they were as long as your Légendaires
        k, n = (y == 0) & (strata == s), float(((y == 1) & (strata == s)).sum())
        if k.any():
            b += n * X[k].mean(axis=0)
            share += n
    b /= max(share, 1.0)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    lift = ((a * n1 + 0.5) / (n1 + 1)) / ((b * n0 + 0.5) / (n0 + 1))
    R = _lean(X, y, strata, who, n_who)
    z, rng = _voices(R), np.random.default_rng(0)
    bar = _chance(R, rng)
    half = rng.permutation(n_who) % 2 == 0
    z1, z2 = _voices(R[half]), _voices(R[~half])

    def voices(col, grade):
        return len(np.unique(who[(y == grade) & X[:, col]]))

    def card(c):
        return {"col": int(c), "in": round(float(a[c]), 3), "others": round(float(b[c]), 3), "scenes": int(X[y == 1, c].sum()),
                "sure": round(float(z[c]), 2)}

    def helps(c, one):
        """Among scenes with this concept, do those that have the pair do better?"""
        k = X[:, one]
        if y[k].min(initial=1) == y[k].max(initial=0):
            return False
        return _voices(_lean(X[k][:, [c]], y[k], strata[k], who[k], n_who))[0] >= 1.64

    more, less, used = [], [], {}
    for c in np.argsort(-lift):
        c = int(c)
        if lift[c] < LIFT:
            break
        parts = pairs[c - n_one] if c >= n_one else (c,)
        if z[c] < bar or min(z1[c], z2[c]) < 1.0 or X[y == 1, c].sum() < MIN_SCENES or voices(c, 1) < MIN_VOICES:
            continue
        if len(parts) == 2 and (lift[c] < PAIR_BEATS * max(lift[p] for p in parts) or not all(helps(c, p) for p in parts)):
            continue
        if any(used.get(p, 0) >= SAME for p in parts) or len(more) >= SHOW:
            continue
        for p in parts:
            used[p] = used.get(p, 0) + 1
        more.append(card(c))
    for c in np.argsort(lift[:n_one]):
        c = int(c)
        if lift[c] > 1 / LIFT or len(less) >= SHOW_LESS:
            break
        if z[c] <= -bar and max(z1[c], z2[c]) <= -1.0 and X[y == 0, c].sum() >= MIN_SCENES and voices(c, 0) >= MIN_VOICES:
            less.append(card(c))
    return more, less


class FindingsMixin:
    def _fnd_path(self):
        return self._state_dir() / "concept_findings.json"

    def _fnd_read(self) -> dict:
        p = self._fnd_path()
        try:
            st = p.stat().st_mtime_ns
            hit = self.__dict__.get("_fnd_mem")
            if hit is None or hit[0] != (str(p), st):
                hit = self._fnd_mem = ((str(p), st), json.loads(p.read_text()))
            return hit[1]
        except (OSError, ValueError):
            return {}

    def _fnd_concepts(self) -> tuple[list[dict], list[dict]]:
        """(the ones it goes by, the ones that aren't taught well enough yet)"""
        flat = [c for c in self._visual_concepts() if not c["vr"] and not c["off"]]
        ok = sorted((c for c in flat if c["trained"] and c["reliability"] == "taught well"), key=lambda c: -(c["yes"] + c["no"]))
        return ok[:MOST_CONCEPTS], [c for c in flat if c not in ok]

    def _fnd_graded(self, idx) -> list[tuple[dict, int]]:
        """(scene, 1 Légendaire or 0 another grade) for the flat scenes you graded that Peaks has looked at."""
        from ..tier_model import train_class

        out = []
        for r in self._catalogue_all():
            c = None if r.get("vr") or r.get("no_learn") else train_class(r.get("tier"))
            if c is not None and idx.sid_key.get(str(r["scene_id"])) in idx._key_rows:
                out.append((r, int(c == "legendaire")))
        return out

    def _fnd_sigs(self, idx, ok: list[dict], graded) -> tuple[str, str] | None:
        """(what the concepts say, that and your grades); None while a concept can't be scored."""
        store, reg = self._cx_store(), self._cx_reg()
        cs = [(c["slug"], self._hl_concept_sig(c["slug"]), self._cx_rule_sig(c["slug"], store, reg)) for c in ok]
        if any(c[1] is None for c in cs):
            return None
        shows = self._hl_hash(sorted(cs), self._hl_index_sig(self._model_name()))
        return shows, self._hl_hash(shows, sorted((str(r["scene_id"]), y, tuple(r.get("performer_ids") or ())[:4]) for r, y in graded))

    def _fnd_raw(self, slug: str):
        """Its score for every frame; only kept in memory if it already was."""
        had = slug in (self.__dict__.get("_cx_cache") or {})
        p = self._cx_frame_probs(slug)
        if not had:
            (self.__dict__.get("_cx_cache") or {}).pop(slug, None)
        return p

    def _fnd_probs(self, slug: str):
        """…by how strict the concept is."""
        return shown(self._fnd_raw(slug), self._cx_strict(slug))

    def _fnd_table(self, idx, slugs: list[str], sig: str) -> tuple[dict, np.ndarray, list]:
        """({scene key: row}, scene × (concepts, then pairs) shown or not, the pairs), for every
        scene, so new grades don't need the frames again."""
        pairs = [(i, j) for i in range(len(slugs)) for j in range(i + 1, len(slugs))]
        hit = self.__dict__.get("_fnd_tab")
        if hit is not None and hit[0] == sig:
            return hit[1], np.unpackbits(hit[2], axis=0, count=len(hit[1])).astype(bool), pairs
        keys = sorted((k for k, (a, b) in idx._key_rows.items() if b > a), key=lambda k: idx._key_rows[k][0])
        starts = np.array([idx._key_rows[k][0] for k in keys], np.int64)
        on, store = np.zeros((len(slugs), idx.size), bool), self._cx_store()
        for i, s in enumerate(slugs):
            on[i] = np.unpackbits(self._cx_bits(s, store)[1], count=idx.size)
        X = np.zeros((len(keys), len(slugs) + len(pairs)), bool)
        for i in range(len(slugs)):
            X[:, i] = np.logical_or.reduceat(on[i], starts)
        for n, (i, j) in enumerate(pairs):
            if (X[:, i] & X[:, j]).any():
                X[:, len(slugs) + n] = np.logical_or.reduceat(on[i] & on[j], starts)
        rows = {k: n for n, k in enumerate(keys)}
        self._fnd_tab = (sig, rows, np.packbits(X, axis=0))
        return rows, X, pairs

    def findings_run(self) -> bool:
        """Work the findings out again when your grades or concepts changed (→ did it?).
        Only in the background, and only from frames already in memory."""
        from .. import atomic

        idx = self._hl_loaded(self._model_name())
        if idx is None or not idx.size:
            return False
        ok, out = self._fnd_concepts()
        graded = self._fnd_graded(idx)
        sigs = self._fnd_sigs(idx, ok, graded)
        if sigs is None or self._fnd_read().get("sig") == sigs[1]:
            return False
        y = np.array([g for _, g in graded], np.int8)
        res = {"sig": sigs[1], "at": time.time(), "best": int(y.sum()), "others": int(len(y) - y.sum()), "used": [c["slug"] for c in ok],
               "more": [], "less": []}
        if ok and min(res["best"], res["others"]) >= NEED:
            slugs = [c["slug"] for c in ok]
            rows, X, pairs = self._fnd_table(idx, slugs, sigs[0])
            keys = [idx.sid_key[str(r["scene_id"])] for r, _ in graded]
            many: dict[str, int] = {}
            for r, _ in graded:
                for p in r.get("performer_ids") or []:
                    many[str(p)] = many.get(str(p), 0) + 1
            voice = [max((str(p) for p in r.get("performer_ids") or []), key=lambda p: (many[p], p), default="scene " + str(r["scene_id"]))
                     for r, _ in graded]
            place = {v: i for i, v in enumerate(dict.fromkeys(voice))}
            length = np.array([idx._key_rows[k][1] - idx._key_rows[k][0] for k in keys])
            X = X[[rows[k] for k in keys]]
            more, less = find(X, y, length, np.array([place[v] for v in voice]), pairs)
            for part, cards in (("more", more), ("less", less)):
                for c in cards:
                    col = c.pop("col")
                    c["concepts"] = [slugs[i] for i in (pairs[col - len(slugs)] if col >= len(slugs) else (col,))]
                    has = X[:, col] & (y == (part == "more"))
                    c["frames"] = self._fnd_frames(idx, c["concepts"], [(keys[i], str(graded[i][0]["scene_id"]), voice[i]) for i in np.flatnonzero(has)])
                    res[part].append(c)
        p = self._fnd_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(p, res, indent=1)
        return True

    def _fnd_frames(self, idx, slugs: list[str], scenes: list[tuple[str, str, str]], n: int = 3) -> list[dict]:
        """Its clearest moments in these scenes, each by someone else."""
        w = None
        store = self._cx_store()
        for s in slugs:
            q = np.where(np.unpackbits(self._cx_bits(s, store)[1], count=idx.size), self._fnd_probs(s), 0.0)
            w = q if w is None else np.minimum(w, q)
        best = []
        for key, sid, who in scenes:
            a, b = idx._key_rows[key]
            k = a + int(np.argmax(w[a:b]))
            best.append((float(w[k]), key, sid, who, round(float(idx.times[k]), 2)))
        out, seen = [], set()
        for _, key, sid, who, t in sorted(best, reverse=True):
            if who not in seen and len(out) < n:
                seen.add(who)
                out.append({"scene_id": sid, "key": key, "t": t, "thumb": f"/api/frame?key={key}&t={t:g}"})
        return out

    def findings(self) -> dict:
        """What was found, by the names your concepts go by now. `stale`: something changed since."""
        d, reg = self._fnd_read(), self._cx_reg()
        ok, out = self._fnd_concepts()
        idx = self._hl_loaded(self._model_name())
        stale = waiting = False
        if idx is not None and idx.size:
            graded = self._fnd_graded(idx)
            sigs = self._fnd_sigs(idx, ok, graded)
            waiting = sigs is None                       # the frames it needs aren't all in memory yet
            stale = sigs is not None and sigs[1] != d.get("sig")
        used = reg.keys() - self._cx_off()
        name = lambda s: reg[s].get("name", s)  # noqa: E731
        cards = {k: [{**c, "names": [name(s) for s in c["concepts"]]} for c in d.get(k) or [] if all(s in used for s in c["concepts"])]
                 for k in ("more", "less")}
        return {**cards, "ready": bool(d), "stale": stale, "loading": idx is None or waiting, "at": d.get("at"), "best": d.get("best", 0),
                "others": d.get("others", 0), "need": NEED, "used": len(d.get("used") or []), "taught": len(ok),
                "left_out": [c["name"] for c in out]}
