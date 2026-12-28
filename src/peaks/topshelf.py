"""What sets your Merveilleuses apart from your Légendaires, when there are only a few of them.

Every trait is a scene's rank among your Légendaires of about the same length (-0.5 … 0.5), so
units don't matter and a missing value simply isn't counted. A performer is one voice however
many scenes are theirs. How far the Merveilleuses lean on a trait is then held against the best
that as many random Légendaires manage on any trait at all, so testing many things at once
doesn't turn luck into a finding.

Nothing here knows what a trait is, or reads or writes anything (peaks.web.topshelf does).
"""

from __future__ import annotations

import numpy as np

EARLY, FULL = 10, 25          # Merveilleuses before early signs, and before findings
VOICES_EARLY, VOICES = 5, 8   # … by at least this many performers
SURE, MAYBE = 0.95, 0.80      # luck does this well at most 1 time in 20 (findings), 1 in 5 (early signs)
LEAST = 0.12                  # and a voice leans at least this far, on average
DRAWS = 3000
UNTOLD = 0.5                  # what a scene counts for a trait you didn't say tipped it, when you said what did
SOFT = 1.5                    # the list goes only by what leans further than this
AUC_NEED = 0.65
STAYS = 20                    # this many "stays Légendaire" count as much as all the rest


def ranks(v: np.ndarray, top: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Each scene's place among the Légendaires of its stratum, -0.5 … 0.5 (ties in the middle); nan where unknown."""
    out = np.full(len(v), np.nan)
    ok = np.isfinite(v)
    for s in np.unique(strata):
        base = np.sort(v[ok & ~top & (strata == s)])
        k = np.flatnonzero(ok & (strata == s))
        if len(base) < 10 or not len(k):
            continue
        lo, hi = np.searchsorted(base, v[k], "left"), np.searchsorted(base, v[k], "right")
        out[k] = (lo + hi) / (2.0 * len(base)) - 0.5
    return out


def strata_of(length: np.ndarray, top: np.ndarray) -> np.ndarray:
    ok = np.isfinite(length)
    if (ok & ~top).sum() < 40:
        return np.zeros(len(length), int)
    q = np.quantile(length[ok & ~top], [0.25, 0.5, 0.75])
    return np.where(ok, np.searchsorted(q, np.where(ok, length, q[1])), 1)


def _voice_rows(X, W, who):
    """(voice × trait mean, voice × trait weight): a performer's scenes count as one."""
    vs = np.unique(who)
    A, B = np.zeros((len(vs), X.shape[1])), np.zeros((len(vs), X.shape[1]))
    M = np.isfinite(X)
    Z = np.where(M, X, 0.0)
    for i, v in enumerate(vs):
        k = who == v
        w = W[k] * M[k]
        n = w.sum(axis=0)
        A[i] = np.divide((Z[k] * w).sum(axis=0), n, out=np.zeros(X.shape[1]), where=n > 0)
        B[i] = np.divide((w * w).sum(axis=0), n, out=np.zeros(X.shape[1]), where=n > 0)
    return A, B


def lean(X, W, who) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(how surely, how far on average, how many voices know it) the scenes in X lean on each trait."""
    A, B = _voice_rows(X, W, who)
    s2 = np.sqrt((B ** 2).sum(axis=0))
    return (np.divide((A * B).sum(axis=0), s2, out=np.zeros(X.shape[1]), where=s2 > 0),
            np.divide((A * B).sum(axis=0), B.sum(axis=0), out=np.zeros(X.shape[1]), where=s2 > 0), (B > 0).sum(axis=0))


def compare(X: np.ndarray, top: np.ndarray, who: np.ndarray, W: np.ndarray, seed: int = 0) -> dict:
    """{"z", "far", "voices", "sure": the bar findings pass, "maybe": early signs}, per trait of X."""
    rng = np.random.default_rng(seed)
    base = X[~top]
    M = np.isfinite(base)
    sd = np.sqrt(np.where(M, base, 0.0).__pow__(2).sum(axis=0) / np.maximum(M.sum(axis=0), 1))
    sd = np.where((M.sum(axis=0) >= 30) & (sd > 0.02), sd, np.inf)            # nothing to compare with, or everyone the same
    z, far, voices = lean(X[top], W[top], who[top])
    _, B = _voice_rows(X[top], W[top], who[top])
    Z, best = np.where(M, base, 0.0), np.zeros(DRAWS)
    n = len(B)
    # as many random Légendaires instead, each by whoever: one whole scene at a time, so traits that go together still do
    perf = who[~top]
    share = 1.0 / np.unique(perf, return_inverse=True, return_counts=True)[2][np.unique(perf, return_inverse=True)[1]]
    share /= share.sum()
    for a in range(0, DRAWS, 250):
        k = rng.choice(len(base), (min(250, DRAWS - a), n), p=share)
        w = B[None] * M[k]
        s2 = np.sqrt((w ** 2).sum(axis=1))
        t = np.divide((Z[k] * w).sum(axis=1), s2, out=np.zeros_like(s2), where=s2 > 0) / sd
        best[a:a + len(k)] = np.abs(t[:, voices >= VOICES_EARLY]).max(axis=1, initial=0)
    return {"z": z / sd, "far": far, "voices": voices, "sure": float(np.quantile(best, SURE)), "maybe": float(np.quantile(best, MAYBE))}


def findings(got: dict, n: int, n_voices: int) -> tuple[str, list[int]]:
    """("facts" | "early" | "sure", the traits that stand out, surest first)."""
    if n >= FULL and n_voices >= VOICES:
        stage, bar, need = "sure", got["sure"], VOICES
    elif n >= EARLY and n_voices >= VOICES_EARLY:
        stage, bar, need = "early", got["maybe"], VOICES_EARLY
    else:
        return "facts", []
    ok = (np.abs(got["z"]) >= bar) & (np.abs(got["far"]) >= LEAST) & (got["voices"] >= need)
    return stage, sorted(np.flatnonzero(ok).tolist(), key=lambda j: -abs(got["z"][j]))


def weights(X, top, who, W, stays=None) -> np.ndarray:
    """What each trait is worth for the list: how surely it leans, less what luck easily does."""
    base = X[~top]
    M = np.isfinite(base)
    sd = np.sqrt(np.where(M, base, 0.0).__pow__(2).sum(axis=0) / np.maximum(M.sum(axis=0), 1))
    sd = np.where((M.sum(axis=0) >= 30) & (sd > 0.02), sd, np.inf)
    z, far, voices = lean(X[top], W[top], who[top])
    z = z / sd
    if stays is not None and stays.any():                                    # what those lean on isn't what makes one
        z2, _, _ = lean(X[stays], np.ones_like(X[stays]), who[stays])
        m = stays.sum()
        z = z - (m / (m + STAYS)) * z2 / sd
    return np.where(voices >= VOICES_EARLY, np.sign(z) * np.maximum(np.abs(z) - SOFT, 0.0), 0.0) / np.where(np.isfinite(sd), sd, 1.0)


def score(X, w) -> np.ndarray:
    return np.where(np.isfinite(X), X, 0.0) @ w


def held_out(X, top, who, W, stays=None, folds: int = 5, seed: int = 0) -> tuple[float, float]:
    """(how often a Merveilleuse beats a Légendaire when neither's performer was learned from, what it needs)."""
    rng = np.random.default_rng(seed)
    vs = np.unique(who[top])
    fold = {v: i % folds for i, v in enumerate(rng.permutation(vs))}
    f = np.array([fold.get(v, -1) for v in who])
    f[f < 0] = rng.integers(0, folds, len(np.unique(who)))[np.unique(who, return_inverse=True)[1][f < 0]]
    place: dict = {}
    for i in range(folds):
        te = f == i
        if not (te & top).any() or not (te & ~top).any() or (~te & top).sum() < 3:
            continue
        s = score(X, weights(X[~te], top[~te], who[~te], W[~te], None if stays is None else stays[~te]))
        ref = np.sort(s[te & ~top])
        for k in np.flatnonzero(te & top):
            place.setdefault(who[k], []).append((np.searchsorted(ref, s[k], "left") + np.searchsorted(ref, s[k], "right")) / (2.0 * len(ref)))
    if len(place) < VOICES_EARLY:
        return 0.5, 1.0
    return float(np.mean([np.mean(v) for v in place.values()])), max(AUC_NEED, 0.5 + 2.0 * (1 / (12 * len(place))) ** 0.5)
