"""Is this the same footage? Told from the frames already stored, whatever the file, its quality or its cut.

A scene becomes a track: its frames' vectors on an even grid of seconds, small. What two scenes share all
along (the performer, the room, the light) says nothing, so what stays the same for a minute or two is
taken out first: what's left is how the picture changes, and only the same footage changes the same way at
the same moments. Windows of a minute are compared at every time shift; the ones that agree have to follow
each other at the same shift, and together they are the footage the two have in common.

Maths only: no files, no Stash.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STEP = 4.0                   # seconds between points of a track
DIM = 128                    # size of a point
LOCAL = 90.0                 # what stays the same for this long says nothing (seconds, each side)
WINDOW = 60.0                # compared at once
AGREE = 0.65                 # how alike two windows change, 0 to 1, to be the same footage
SLACK = 0.1                  # … and less than that around the ones that agree
RUN = 45.0                   # windows in a row have to agree for this long beyond the first
STANDS_OUT = 0.25             # a cut or a clip: this much more alike than at any other shift
LOOPS = 0.1                  # … the same video: at least this, or it only repeats itself
SAME = 0.85                  # this much of both: the same video
PART = 0.5                   # this much of one of them, …
PART_S = 60.0                # … and at least this long: a cut or a clip
DRIFT = 0.06                 # copies can run a little faster or slower (PAL)


def projection(d: int, dim: int = DIM, seed: int = 11) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal((d, dim)) / np.sqrt(dim)).astype(np.float32)


def track(times: np.ndarray, vecs: np.ndarray, step: float = STEP) -> np.ndarray:
    """Points every `step` seconds from 0. Frames sit where the file has complete ones, seconds off and
    differently in every copy: each point is what's between its neighbours."""
    t = np.asarray(times, np.float64)
    if len(t) < 2:
        return np.zeros((0, vecs.shape[1] if vecs.ndim == 2 else DIM), np.float32)
    o = np.argsort(t, kind="stable")
    t, v = t[o], np.asarray(vecs, np.float32)[o]
    keep = np.r_[True, np.diff(t) > 1e-3]
    t, v = t[keep], v[keep]
    if len(t) < 2:
        return np.zeros((0, v.shape[1]), np.float32)
    at = np.arange(0.0, t[-1] + step / 2, step / 2)                    # twice as fine, then smoothed
    i = np.clip(np.searchsorted(t, at) - 1, 0, len(t) - 2)
    w = np.clip((at - t[i]) / (t[i + 1] - t[i]), 0, 1).astype(np.float32)[:, None]
    fine = v[i] * (1 - w) + v[i + 1] * w
    p = np.pad(fine, ((1, 1), (0, 0)), mode="edge")
    return ((p[:-2] + 2 * p[1:-1] + p[2:]) / 4)[::2]


def _mean_around(x: np.ndarray, r: int) -> np.ndarray:
    c = np.cumsum(np.pad(x, ((1, 0), (0, 0))), axis=0, dtype=np.float64)
    n = len(x)
    a, b = np.maximum(np.arange(n) - r, 0), np.minimum(np.arange(n) + r + 1, n)
    return ((c[b] - c[a]) / (b - a)[:, None]).astype(np.float32)


def changes(tr: np.ndarray, step: float = STEP) -> np.ndarray:
    """A track without what stays the same."""
    return tr - _mean_around(tr, max(1, int(LOCAL / step)))


@dataclass
class Match:
    kind: str | None = None                  # "same", "part", or None: not the same footage
    a: float = 0.0                           # how much of the first is in the second
    b: float = 0.0                           # … and the other way round
    seconds: float = 0.0                     # footage in common
    at: tuple[float, float] = (0.0, 0.0)     # where it starts, in each
    rate: float = 1.0                        # the second's time is the first's * rate + shift
    shift: float = 0.0
    best: float = 0.0                        # how alike the closest windows are
    clear: float = 0.0                       # how much more alike they are at this shift than at any other
    runs: list = field(default_factory=list)


def _windows(A: np.ndarray, B: np.ndarray, w: int) -> np.ndarray:
    """How alike the window from i in A and the one from j in B change, for every i and j."""
    n, m = len(A) - w + 1, len(B) - w + 1
    S = A @ B.T
    D = np.empty((n, m), np.float32)
    row = np.zeros(len(B) + 1, np.float64)
    past = [row]
    for i in range(len(A)):                                              # sums along the diagonals
        new = np.zeros_like(row)
        new[1:] = row[:-1] + S[i]
        row = new
        past.append(row)
        if i >= w - 1:
            k = i - w + 1
            D[k] = row[w:] - past[k][:m]
            past[k] = None
    ea, eb = (np.convolve((x * x).sum(axis=1), np.ones(w), "valid") for x in (A, B))
    floor = 1e-6 + 0.05 * min(np.median(ea), np.median(eb))              # nothing changes there: nothing to go by
    return D / np.sqrt(np.maximum(ea, floor)[:, None] * np.maximum(eb, floor)[None, :]).astype(np.float32)


def _runs(j: np.ndarray, top: np.ndarray, agree: float, least: int) -> list[tuple[int, int, int, int]]:
    """Stretches of windows that agree one after the other at the same shift: (i, i end, j, j end).
    `least` of them agree well; between and around those a little less will do."""
    ok, well = top >= agree - SLACK, top >= agree
    out, start, last = [], None, None
    at = np.flatnonzero(ok)
    for i in at:
        if start is not None:
            gap = i - last
            if (gap <= least and abs((j[i] - i) - (j[last] - last)) <= 1 + DRIFT * gap
                    and abs((j[i] - i) - (j[start] - start)) <= 1 + DRIFT * (i - start)):      # small steps don't add up to another shift
                last = i
                continue
            if last - start >= least and well[start:last + 1].sum() > least:
                out.append((int(start), int(last), int(j[start]), int(j[last])))
        start = last = i
    if start is not None and last - start >= least and well[start:last + 1].sum() > least:
        out.append((int(start), int(last), int(j[start]), int(j[last])))
    return out


def _clear(D: np.ndarray, runs: list, top: np.ndarray, w: int) -> float:
    on, off = [], []
    for i0, i1, j0, j1 in runs:
        for i in range(i0, i1 + 1):
            j = int(round(j0 + (j1 - j0) * (i - i0) / max(1, i1 - i0)))
            rest = max(D[i, :max(0, j - w)].max(initial=-1.0), D[i, j + w + 1:].max(initial=-1.0))
            if rest > -1:
                on.append(top[i])
                off.append(max(0.0, rest))
    return float(np.mean(on) - np.mean(off)) if on else 1.0


def _in_order(runs: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """The longest of them that come in the same order in both."""
    best: list[tuple[int, list]] = []
    for r in sorted(runs):
        prev = max((b for b in best if b[1][-1][1] < r[0] and b[1][-1][3] < r[2]), key=lambda b: b[0], default=(0, []))
        best.append((prev[0] + r[1] - r[0] + 1, [*prev[1], r]))
    return max(best, key=lambda b: b[0], default=(0, []))[1]


def compare(A: np.ndarray, B: np.ndarray, step: float = STEP, agree: float = AGREE) -> Match:
    """Two scenes' `changes`."""
    w = max(4, int(round(WINDOW / step)))
    short = min(len(A), len(B))
    if short < 6:
        return Match()
    w = min(w, max(5, short // 2))                                       # a clip of a minute or two
    flip = len(A) > len(B)
    if flip:
        A, B = B, A
    D = _windows(A, B, w)
    j = D.argmax(axis=1)
    top = D[np.arange(len(D)), j]
    least = max(1, min(int(round(RUN / step)), int(0.4 * len(D))))
    runs = _in_order(_runs(j, top, agree, least))
    out = Match(best=float(top.max()) if len(top) else 0.0)
    if not runs:
        return out
    ina, inb = np.zeros(len(A), bool), np.zeros(len(B), bool)
    for x, (i0, i1, j0, j1) in enumerate(runs):
        ina[i0:i1 + w], inb[j0:j1 + w] = True, True
        if x and abs((j0 - i0) - (runs[x - 1][3] - runs[x - 1][1])) <= 1 + DRIFT * (i0 - runs[x - 1][1]):
            ina[runs[x - 1][1]:i0], inb[runs[x - 1][3]:j0] = True, True         # the same shift before and after: also in between
    longest = max(runs, key=lambda r: r[1] - r[0])
    i = np.flatnonzero(top >= agree - SLACK)
    i = i[(i >= longest[0]) & (i <= longest[1])]
    i = i[np.abs(j[i] - np.interp(i, longest[:2], longest[2:])) <= 2]
    rate, off = 1.0, float((j[i] - i).mean())
    if len(i) * step >= 300:                                             # long enough to see it run faster
        k, c = np.polyfit(i, j[i], 1)
        if 0.01 < abs(k - 1) <= DRIFT + 0.01:
            rate, off = float(k), float(c)
    a, b = float(ina.mean()), float(inb.mean())
    out.seconds = float(max(ina.sum(), inb.sum()) * step)
    at = (runs[0][0] * step, runs[0][2] * step)
    out.a, out.b, out.at, out.rate, out.shift = a, b, at, rate, off * step
    if flip:
        out.a, out.b, out.at, out.rate, out.shift = b, a, (at[1], at[0]), 1 / rate, -off * step / rate
    out.runs = [tuple(float(v * step) for v in r) for r in runs]
    out.clear = _clear(D, runs, top, w)
    if min(a, b) >= SAME and out.clear >= LOOPS:
        out.kind = "same"
    elif max(a, b) >= PART and out.seconds >= PART_S and out.clear >= STANDS_OUT:
        out.kind = "part"
    return out


def groups(ids, same: set[frozenset], ask) -> list[list[str]]:
    """Copies that all match each other: a chain of lookalikes never pulls in a stranger.
    `same`: pairs that match, best first when it's a list. `ask(a, b)`: for a pair not looked at yet."""
    of: dict[str, list[str]] = {i: [i] for i in ids}
    for p in same:
        a, b = tuple(p)
        x, y = of[a], of[b]
        if x is y:
            continue
        if all(frozenset((p, q)) in same or ask(p, q) for p in x for q in y):
            x.extend(y)
            for q in y:
                of[q] = x
    seen, out = set(), []
    for g in of.values():
        if len(g) > 1 and id(g) not in seen:
            seen.add(id(g))
            out.append(g)
    return out
