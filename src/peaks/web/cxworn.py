"""Discover's Outfits, from the pictures alone: what comes off.

A picture shows the room and the person more than the clothes. But they're the same all
through a scene and the clothes usually aren't: what the dressed part of a scene looks like,
less what the rest of it looks like, is mostly the outfit. That needs only the main model,
which has seen every scene. What never comes off doesn't show up that way. (Batches from
the text-search model's words were tried on top: next to none of them were any good.)
"""

from __future__ import annotations

import numpy as np

from .. import vocab

SPOTS = 48                 # a scene is looked at in at most this many steps to find where the clothes are on
SHORTEST = 0.08            # they're on for at least this share of it


def _unit(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)


def dressed(s: np.ndarray) -> tuple[int, int]:
    """The stretch [a, b) of a scene that stands out most from the rest of it, by how dressed
    each step looks. A teaser before it, or an end after it, isn't part of it."""
    n = len(s)
    c = np.r_[0.0, np.cumsum(s)]
    a, b = np.triu_indices(n + 1, max(1, int(np.ceil(SHORTEST * n))))
    m = b - a
    ok = m < n
    a, b, m = a[ok], b[ok], m[ok]
    inside = c[b] - c[a]
    gain = (inside / m - (c[-1] - inside) / (n - m)) * np.sqrt(m * (n - m))
    k = int(gain.argmax())
    return int(a[k]), int(b[k])


class WornMixin:
    def _cg_worn(self, idx, sk, scenes, spans, stopped, stage):
        """Each scene's outfit as a direction, the frame that shows it best (a row of the
        index), and whose they are; only scenes long enough to compare."""
        lay = sk._layout(idx)
        first = np.searchsorted(lay["which"], scenes, side="left")
        end = np.searchsorted(lay["which"], scenes, side="right")
        stage("finding where the clothes come off")

        def steps(k):
            """Scene k in steps: (each step's average look, each step's first and last row of the index)."""
            a, b = int(first[k]), int(end[k])
            if b - a >= 8:
                M, rows = _unit(sk.vecs[a:b].astype(np.float32)), sk.rows[a:b]
            else:                                      # short: straight from the index
                a, b, _ = spans[scenes[k]]
                M, rows = _unit(idx.rows(a, b) @ sk.proj), np.arange(a, b)
            if len(M) < 4:
                return None
            cut = np.unique(np.linspace(0, len(M), min(SPOTS, len(M)) + 1).round().astype(int))
            return np.add.reduceat(M, cut[:-1], axis=0) / np.diff(cut)[:, None], rows[cut[:-1]], np.r_[rows[cut[1:-1]], spans[scenes[k]][1]]

        got = []
        for k in range(len(scenes)):
            if k % 256 == 0:
                if stopped():
                    return None
                stage(f"finding where the clothes come off, {40 * k // len(scenes)}%")
            if (x := steps(k)) is not None:
                got.append((k, *x))
        if not got:
            return np.zeros((0, sk.vecs.shape[1]), np.float32), np.zeros(0, int), np.zeros(0, int)
        # which way every scene goes as the clothes come off: from how they start and end, then from the stretches found
        head = lambda M: M[:max(1, len(M) // 8)].mean(axis=0)         # noqa: E731
        tail = lambda M: M[-max(1, len(M) * 2 // 5):].mean(axis=0)     # noqa: E731
        axis = _unit(np.mean([head(M) - tail(M) for _, M, _, _ in got], axis=0))
        for _ in range(2):
            on = [dressed((M - M.mean(axis=0)) @ axis) for _, M, _, _ in got]
            rest = np.stack([(M.sum(axis=0) - M[a:b].sum(axis=0)) / (len(M) - (b - a)) for (_, M, _, _), (a, b) in zip(got, on)])
            worn = np.stack([M[a:b].mean(axis=0) for (_, M, _, _), (a, b) in zip(got, on)]) - rest
            axis = _unit(worn.mean(axis=0))
        # what positions change is played down: whatever varies among a scene's other steps
        C, n = np.zeros((worn.shape[1],) * 2), 0
        for (_, M, _, _), (a, b), r in zip(got, on, rest):
            R = np.concatenate([M[:a], M[b:]]) - r
            C += R.T @ R
            n += len(R)
        e, U = np.linalg.eigh(C / max(1, n))
        even = ((U * (e / np.median(e) + 0.5) ** -0.5) @ U.T).astype(np.float32)
        usual = worn.mean(axis=0)
        X = _unit((worn - usual) @ even).astype(np.float32)
        at = np.empty(len(got), np.int64)
        for i, ((k, _, lo, hi), (a, b)) in enumerate(zip(got, on)):
            if i % 64 == 0:
                if stopped():
                    return None
                stage(f"reading every frame, {40 + 60 * i // len(got)}%")
            s, t = int(lo[a]), int(hi[b - 1])
            F = _unit(idx.rows(s, t) @ sk.proj) - rest[i] - usual
            at[i] = s + int((_unit(F @ even) @ X[i]).argmax())        # the frame that shows it best
        return X, at, scenes[[g[0] for g in got]]

    def _cg_worn_before(self, state, X, whose, idx, at, which, scenes, spans, pool, sids, stopped, stage):
        """Outfits you named or blacklisted when they went by the text-search model's words,
        as the pictures see them, so they stay gone: what the scenes that fit each best share."""
        old = [s for k in ("seen", "later") for s in state[k] if len(s["centre"]) == len(vocab.WEAR) != X.shape[1]]
        if not old:
            return
        try:
            *_, view, _ = self._cg_worded(idx, at, which, scenes, spans, "wear", None, pool, sids, stopped, stage)
        except RuntimeError:                               # not without that model: another time
            return
        got = self._cg_every_frame(view, _unit(np.asarray([s["centre"] for s in old], np.float32)), scenes, spans, stopped, stage)
        if got is None:
            return
        _, w, g, _ = got
        with self._cg_lock():
            for j, s in enumerate(old):
                its = X[np.isin(whose, w[g == j][:24])]
                if len(its):
                    s["centre"] = [round(float(x), 5) for x in _unit(its.mean(axis=0))]
