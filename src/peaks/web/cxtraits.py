"""Discover's Body attributes, from the pictures alone: hair, build, skin and so on.

They belong to the performer, so every frame of all of her scenes counts, averaged. What
differs between scenes of the same performer (the room, the studio's light, what she wears)
can't be her, so it's played down. Then two ways to see who's alike: the single things that
some have clearly and most don't, each a batch, and people who look alike altogether. No list
of words is behind it: what a batch shows is for you to say.
"""

from __future__ import annotations

import warnings

import numpy as np

THINGS, ALIKES = 64, 80    # at most this many single things, and groups of people who look alike (measured: more is muddle)
PEOPLE = 40                # needs this many performers with two scenes or more
LOUD, QUIETEST = 0.5, 2    # how much of the difference between loud things and quiet ones is taken away; never fewer things than this
CLEAREST, SHARPEN, ALIKE = 40, 3, 0.6    # a batch goes by what this many of its clearest performers share, found again this many times; two this alike are one
LEAST = 0.5                # a scene shows a thing when it has this share of what the clearest scenes have
SEEN = 16                  # frames of a scene looked at for the one that shows her best


def _unit(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)


class TraitsMixin:
    def _cg_who(self, s, pool) -> tuple:
        """Whose scene it is: its performers, the men aside; a scene with nobody named is its own."""
        men = {str(p.get("id")) for p in (self._meta.get(s) or {}).get("performers_detail") or [] if p.get("gender") == "MALE"}
        return tuple(sorted({str(p) for p in pool[s].get("performer_ids") or []} - men)) or (f"scene {s}",)

    def _cg_people(self, idx, scenes, spans, pool, sids, stopped, stage):
        """(each scene as who's in it, the frame that shows her best (a row of the index),
        whose they are, whose scene each is, [(rows, {"c": centre})] a batch each, what puts all things on
        equal footing), or None if stopped."""
        look, nth = np.zeros((len(scenes), idx.matrix.shape[1]), np.float32), np.full(len(spans), -1)
        nth[scenes] = np.arange(len(scenes))

        def average(_, M, w):
            cut = np.flatnonzero(np.r_[True, np.diff(w) != 0])
            return w[cut], np.add.reduceat(_unit(M), cut, axis=0) / np.diff(np.r_[cut, len(w)])[:, None]
        for (w, avg), done in self._cg_walk(idx, scenes, spans, stopped, average):
            look[nth[w]] = avg
            stage(f"reading every frame, {80 * done // len(scenes)}%")
        if stopped():
            return None
        stage("telling people apart")
        usual = look.mean(axis=0)
        look -= usual
        ids: dict = {}
        p = np.array([ids.setdefault(self._cg_who(sids[w], pool), len(ids)) for w in scenes])
        n = np.bincount(p)
        her = np.zeros((len(ids), look.shape[1]), np.float32)
        np.add.at(her, p, look)
        her /= n[:, None]
        some = np.flatnonzero(n >= 2)
        if len(some) < PEOPLE:
            raise RuntimeError(f"this needs at least {PEOPLE} performers with two scenes or more, named in Stash, and there are {len(some)}")
        R = (look - her[p])[n[p] >= 2]
        def evened(R, many):                           # what makes the differences between her scenes count for as little
            with self._train_lock:
                e, U = np.linalg.eigh((R.T @ R / max(1, len(R) - many)).astype(np.float64))
            return ((U * (e + 0.05 * e.mean() + 1e-12) ** -0.5) @ U.T).astype(np.float32)
        even = evened(R, len(some))
        her, sure = her @ even, (n / (n + 1.0)).astype(np.float32)       # one scene of hers says less about her than ten
        # A few things are far louder than the rest, and every batch would drift to one of those. So
        # they're turned down, and what's no louder than chance (her scenes' differences, added up with
        # random signs) is left out. Measured on made-up performers: up to 5 times the things found.
        coin, whose = np.random.default_rng(0).choice(np.float32([-1, 1]), len(R))[:, None], p[n[p] >= 2]
        chance, half = np.zeros_like(her), np.isin(whose, some[::2])
        for a in (half, ~half):                        # (each half of them seen through the other: through its own it looks too small)
            np.add.at(chance, whose[a], (R * coin)[a] @ evened(R[~a], len(np.unique(whose[~a]))))
        weigh = np.sqrt(sure[some])[:, None]
        chance = chance[some] / np.sqrt(n[some] * (n[some] - 1.0))[:, None].astype(np.float32) * weigh
        with self._train_lock:
            level = self._cg_level((her - her[some].mean(axis=0))[some] * weigh, chance)
        her, even = her @ level, even @ level
        mid = her[some].mean(axis=0)
        X = _unit((her - mid)[p] + 0.25 * (look - look.mean(axis=0)) @ even / np.sqrt(n[p])[:, None]) * sure[p][:, None]
        with self._train_lock:
            groups = self._cg_alike((her - mid)[some] * np.sqrt(sure[some])[:, None], X)

        def clearest(k):
            a, b, _ = spans[scenes[k]]
            r = np.unique(np.linspace(a, b - 1, min(SEEN, b - a)).round().astype(np.int64))
            return r[int(((_unit(idx.take(r)) - usual) @ even @ X[k]).argmax())]
        at = self._cg_scenes(clearest, len(scenes), stopped, lambda f: stage(f"reading every frame, {80 + int(20 * f)}%"))
        if at is None:
            return None
        return X, np.array(at, np.int64), scenes, p, groups, level

    @staticmethod
    def _cg_level(H, chance) -> np.ndarray:
        """What turns down the directions performers (`H`, one a row) differ most in, and leaves out
        those where they differ no more than by `chance`."""
        e, U = np.linalg.eigh((H.T @ H / len(H)).astype(np.float64))
        e, U = e[::-1], U[:, ::-1]
        most = float(np.linalg.eigvalsh((chance.T @ chance / len(chance)).astype(np.float64))[-1])
        k = int(np.clip((e > 1.1 * most).sum(), min(QUIETEST, len(e)), THINGS))
        return ((U[:, :k] * np.maximum(e[:k], 1e-12) ** (-LOUD / 2)) @ U[:, :k].T).astype(np.float32)

    @staticmethod
    def _cg_alike(H, X) -> list:
        """What performers (`H`, one a row) have in common, as batches of scenes (`X`)."""
        from sklearn.cluster import KMeans
        from sklearn.decomposition import FastICA

        k = min(THINGS, len(H) // 5, H.shape[1] - 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")            # (one that hasn't quite settled still says enough)
            ica = FastICA(k, whiten="unit-variance", max_iter=300, tol=1e-3, random_state=0)      # the same start every time: what you named or blacklisted is recognised
            Z = ica.fit_transform(H.astype(np.float64))
        lean = (Z ** 3).mean(axis=0)                   # the few who have it are on this side
        things = _unit(ica.components_ * np.sign(lean)[:, None])[np.argsort(-np.abs(lean))]
        U = _unit(H)
        lab = KMeans(max(2, min(ALIKES, len(H) // 12)), n_init=3, random_state=0).fit_predict(U)
        alike = [_unit(U[lab == g].mean(axis=0)) for g in np.argsort(-np.bincount(lab)) if (lab == g).sum() >= 6]
        out, kept, few = [], [], min(CLEAREST, max(6, len(U) // 10))
        for c in np.asarray([*things, *alike], np.float32):
            for _ in range(SHARPEN):
                c = _unit(U[np.argpartition(-(U @ c), few - 1)[:few]].mean(axis=0))      # what the clearest share
            if kept and float((np.stack(kept) @ c).max()) >= ALIKE:
                continue
            s = X @ c
            m = np.flatnonzero(s >= LEAST * np.sort(s)[-24:].mean())
            kept.append(c)
            out.append((m, {"c": c}))
        return out
