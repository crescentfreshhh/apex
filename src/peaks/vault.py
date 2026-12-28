"""How good a scene is for the vault (your Merveilleuses), from what's in it and not its grade.

Four areas, each 0 … 1: your concepts, its great moments, the performer at their best, and the
picture with its light. A scene's score is those by your balance, out of 100. Most things are
a scene's place in the library, half of it among scenes about as long, so units don't matter and
a long scene doesn't win for being long. What isn't known counts as the middle.

Nothing here knows about grades beyond what a concept is worth, or reads or writes anything
(peaks.web.vault does).
"""

from __future__ import annotations

import numpy as np

AREAS = ("concepts", "moments", "performer", "picture")
EVEN = {a: 25 for a in AREAS}
GAP = 30.0                    # seconds between two moments
STANDOUT = 0.95               # a frame this far up the library, for your taste
BEST = 5                      # moments a scene is judged on
WORTH = (1 / 3, 3.0)          # a concept is worth this much of a usual one
VOICES = 15                   # performers it takes for half of what's seen of a concept's worth to count
MID = 0.5
LINE_LEG, LINE_MER = 0.75, 0.25
MER, MER_VOICES = 25, 8       # Merveilleuses (by this many performers) that set the line themselves
ANSWERS, EACH, BY = 30, 10, 8     # answers before another balance is looked for: of each kind, by this many performers
BETTER = 0.03
LATEST = 600                  # answers looked at, the latest


# --- one scene ---------------------------------------------------------------------------------

def moments(t: np.ndarray, s: np.ndarray, bar: float) -> dict:
    """{"n": standout moments, "best": how good its best few are, "spread": how much of the scene has
    one, "third": where most of them are (0, 1, 2), "at": when its best few are, best first}."""
    left, at, val = np.ones(len(t), bool), [], []
    while left.any():
        j = int(np.argmax(np.where(left, s, -np.inf)))
        if s[j] < bar and len(at) >= BEST:
            break
        at.append(float(t[j]))
        val.append(float(s[j]))
        left &= np.abs(t - t[j]) >= GAP
    out = [a for a, v in zip(at, val) if v >= bar]
    span = max(float(t[-1] - t[0]), 1e-9) if len(t) else 1.0
    where = [min(0.999, (a - float(t[0])) / span) for a in out]
    thirds = [sum(int(w * 3) == k for w in where) for k in range(3)]
    return {"n": len(out), "best": float(np.mean(val[:BEST])) if val else 0.0, "spread": len({int(w * 5) for w in where}) / 5,
            "third": int(np.argmax(thirds)) if out and max(thirds) * 2 > len(out) else None, "at": [round(a, 2) for a in at[:BEST]]}


# --- against the library ---------------------------------------------------------------------------

def place(v: np.ndarray) -> np.ndarray:
    """Each value's place among them all, 0 … 1 (ties in the middle); nan where unknown."""
    out, ok = np.full(len(v), np.nan), np.isfinite(v)
    base = np.sort(v[ok])
    if len(base):
        out[ok] = (np.searchsorted(base, v[ok], "left") + np.searchsorted(base, v[ok], "right")) / (2.0 * len(base))
    return out


def fair(v: np.ndarray, length: np.ndarray) -> np.ndarray:
    """`place`, half of it among the quarter of the library that's about as long."""
    ok = np.isfinite(length)
    if ok.sum() < 40:
        return place(v)
    band = np.where(ok, np.searchsorted(np.quantile(length[ok], [0.25, 0.5, 0.75]), np.where(ok, length, 0)), 1)
    near = np.full(len(v), np.nan)
    for b in np.unique(band):
        k = band == b
        near[k] = place(v[k])
    return 0.5 * place(v) + 0.5 * near


class Worth:
    """What each concept is worth to you: how much more your best scenes have it than the rest do.
    A performer is one voice in it, however many scenes are theirs, and never judges their own."""

    def __init__(self, H: np.ndarray, good: np.ndarray, rest: np.ndarray, who: list[list[str]]):
        names = sorted({p for w in who for p in w})
        self.at = {p: i for i, p in enumerate(names)}
        self.sides = []
        M = np.isfinite(H)
        Z = np.where(M, H, 0.0)
        for side in (good, rest):
            tot, n = np.zeros((len(names), H.shape[1])), np.zeros((len(names), H.shape[1]))
            for i in np.flatnonzero(side):
                for p in who[i]:
                    tot[self.at[p]] += Z[i]
                    n[self.at[p]] += M[i]
            rate, has = np.divide(tot, n, out=np.zeros_like(tot), where=n > 0), (n > 0).astype(float)
            self.sides.append((rate, has, rate.sum(axis=0), has.sum(axis=0)))
        self.memo: dict = {}

    def without(self, who: list[str]) -> np.ndarray:
        key = tuple(sorted(self.at[p] for p in who if p in self.at))
        got = self.memo.get(key)
        if got is None:
            k = list(key)
            (g, ng), (r, nr) = (((tot - rate[k].sum(axis=0)), (n - has[k].sum(axis=0))) for rate, has, tot, n in self.sides)
            ratio = np.log((g / np.maximum(ng, 1) + 0.03) / (r / np.maximum(nr, 1) + 0.03))
            least = np.minimum(ng, nr)
            got = self.memo[key] = np.clip(np.exp(ratio * least / (least + VOICES)), *WORTH)
        return got


def _known(parts: list[tuple[float, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """(the parts by their points, 0 … 1 with the middle for what isn't known; how much of it is known)."""
    all_ = sum(w for w, _ in parts)
    return (sum(w * np.where(np.isfinite(v), v, MID) for w, v in parts) / all_, sum(w * np.isfinite(v) for w, v in parts) / all_)


def concepts(H: np.ndarray, A: np.ndarray, bucket: list, worth: Worth, who: list[list[str]], length: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the area, how much is known, scene × concept: what each one brought)."""
    seen = np.isfinite(H).any(axis=1)
    W = np.stack([worth.without(w) for w in who]) if len(who) else np.zeros_like(H)
    by = np.nan_to_num(H) * (0.5 + 0.5 * np.where(np.isfinite(A), np.clip(A, 0, 1), 0.5)) * W
    kinds = [k for k in ("looks", "outfit", "action") if k in bucket]
    mix = np.mean([(np.nan_to_num(H)[:, [b == k for b in bucket]] > 0).any(axis=1) for k in kinds], axis=0).astype(float) if len(kinds) > 1 else np.full(len(H), np.nan)
    area, known = _known([(17, fair(np.where(seen, by.sum(axis=1), np.nan), length)), (8, np.where(seen, mix, np.nan))])
    return area, known, by


def great_moments(n: np.ndarray, best: np.ndarray, spread: np.ndarray, length: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rate = n / np.maximum(length / 600.0, 0.5)
    return _known([(10, 0.5 * place(n) + 0.5 * place(np.where(np.isfinite(length), rate, np.nan))), (10, fair(best, length)), (5, spread)])


def performer(read: np.ndarray, rated: np.ndarray, beats: np.ndarray, focus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`read`: Peaks' read of face, body and action; `rated`: your own, 0 … 1; `beats`: how far it's above
    their usual scene, -1 … 1; `focus`: how much of it is about them."""
    r = place(read)
    both = np.where(np.isfinite(r) & np.isfinite(rated), 0.6 * r + 0.4 * rated, np.where(np.isfinite(r), r, rated))
    return _known([(12, both), (8, np.clip(MID + beats, 0, 1)), (5, focus)])


def lit_like(L: np.ndarray, best: np.ndarray) -> np.ndarray:
    """How close each scene's light is to that of your best scenes: its place, the closest highest."""
    ok = np.isfinite(L).all(axis=1)
    if (ok & best).sum() < 20:
        return np.full(len(L), np.nan)
    lo, mid, hi = np.quantile(L[ok & best], [0.25, 0.5, 0.75], axis=0)
    far = np.where(ok, (np.abs(np.where(ok[:, None], L, 0) - mid) / np.maximum(hi - lo, 1e-6)).mean(axis=1), np.nan)
    return place(-far)


def picture(score: np.ndarray, light: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _known([(17, place(score)), (8, light)])


# --- the score and the line --------------------------------------------------------------------------

def share(balance: dict | None) -> np.ndarray:
    w = np.array([max(0.0, float((balance or EVEN).get(a, 0))) for a in AREAS])
    return w / w.sum() if w.sum() > 0 else np.full(4, 0.25)


def total(P: np.ndarray, balance: dict | None) -> np.ndarray:
    return 100.0 * (np.asarray(P, float).reshape(-1, 4) @ share(balance))


def line(leg: np.ndarray, mer: np.ndarray, mer_who: int, every: np.ndarray) -> float:
    """What a scene has to beat to be vault-worthy: 3 in 4 of your Légendaires; the weakest quarter of
    your Merveilleuses once there are enough of them."""
    if len(mer) >= MER and mer_who >= MER_VOICES:
        return float(np.quantile(mer, LINE_MER))
    if len(leg) >= 20:
        return float(np.quantile(leg, LINE_LEG))
    return float(np.quantile(every, 0.9)) if len(every) else 100.0


# --- the balance your answers point to -----------------------------------------------------------------

def _grid() -> np.ndarray:
    r = range(1, 8)
    return np.array([(a, b, c, 10 - a - b - c) for a in r for b in r for c in r if 1 <= 10 - a - b - c <= 7], float) / 10


def _right(P: np.ndarray, yes: np.ndarray, who: np.ndarray, W: np.ndarray) -> np.ndarray:
    """How often each balance puts a scene you admitted above one you didn't, a performer's scenes together one voice."""
    S = P @ W.T
    a, b = S[yes][:, None], S[~yes][None]
    k = ((a > b).mean(axis=1) + (a >= b).mean(axis=1)) / 2
    _, v, n = np.unique(who[yes], return_inverse=True, return_counts=True)
    return (k / n[v][:, None]).sum(axis=0) / len(n)


def suggest(P: np.ndarray, yes: np.ndarray, who: np.ndarray, balance: dict | None, seed: int = 0) -> dict | None:
    """Another balance, when it would have matched your answers clearly better, on performers it wasn't
    chosen by → {"balance", "was", "now": how often it's right}; None when there isn't one."""
    P, yes, who = P[-LATEST:], yes[-LATEST:], who[-LATEST:]
    if len(yes) < ANSWERS or min(yes.sum(), (~yes).sum()) < EACH or len(np.unique(who)) < BY:
        return None
    G, now = _grid(), share(balance)[None]
    lean = 0.15 * np.abs(G - now).sum(axis=1)                            # a big change has to earn it
    rng = np.random.default_rng(seed)
    was, new = [], []
    for _ in range(5):
        vs = rng.permutation(np.unique(who))
        for part in np.array_split(vs, 5):
            te = np.isin(who, part)
            if min((te & yes).sum(), (~te & yes).sum(), (~te & ~yes).sum()) < 1 or not (te & ~yes).any():
                continue
            pick = G[[int(np.argmax(_right(P[~te], yes[~te], who[~te], G) - lean))]]
            a, b = _right(P[te], yes[te], who[te], np.concatenate([now, pick]))
            was.append(a)
            new.append(b)
    if len(was) < 5:
        return None
    # luck: the same people, with your answers dealt out at random among them
    got = float(np.mean(new) - np.mean(was))

    def best_gain(y):
        r = _right(P, y, who, np.concatenate([now, G]))
        return float((r[1:] - lean).max() - r[0])

    real, luck = best_gain(yes), [best_gain(rng.permutation(yes)) for _ in range(150)]
    if got < BETTER or real <= np.quantile(luck, 0.98):
        return None
    best = G[int(np.argmax(_right(P, yes, who, G) - lean))]
    return {"balance": {a: int(round(100 * x)) for a, x in zip(AREAS, best)}, "was": round(float(np.mean(was)), 3), "now": round(float(np.mean(new)), 3)}
