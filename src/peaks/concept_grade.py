"""Your concepts, as a last step on top of the grade model.

Every concept is something you like, so finding one in a scene may lift its suggested
grade and can never lower it. How much each is worth is learned from the scenes you've
graded: one that's as common in your rejects as in your Légendaires is worth nothing.

    P(grade | scene)  ×  exp(how high the grade is × Σ weight × (shown − usual)),  weight ≥ 0

A look or an outfit can come with a second column (its name + WHOLE): how much of the whole
scene shows it, next to its strongest moments. Those are used only when they do better on
scenes held back than going without.

It learns from the grade model's verdicts on scenes it hadn't seen, and it's used only when
it gets clearly more grades right on scenes held back, a performer's scenes always together:
otherwise "she's in it" would pass for a concept. A scene whose concepts aren't known is left
exactly as it was.
"""

from __future__ import annotations

import numpy as np

from .tier_model import WHO_MARGIN, live_ordinal

WHOLE = "|whole"           # ends a column that's about the whole scene
LEAST = 20                 # graded scenes a grade needs before it's learned from here
MOVE = 0.05                # a concept that differs less than this between scenes isn't stretched up to count like the rest
HOLD = (0.5, 1.0, 2.0, 4.0)    # how tightly the weights are held to zero, tried in turn (× 1/√scenes)
FOLDS = 5
SURE = 0.05


class ConceptStep:
    """`slugs`, what each is worth (`w` ≥ 0) and how much of it scenes usually show (`usual`).
    `on`: the grades it moves a scene between; what the others got is left alone."""

    def __init__(self, slugs, w, usual, classes, on):
        self.slugs, self.w, self.usual = list(slugs), np.asarray(w, float), np.asarray(usual, float)
        self.classes, self.on = list(classes), list(on)

    def parts(self, A: np.ndarray) -> np.ndarray:
        """What each concept adds, scene by scene. One that isn't known for a scene adds nothing."""
        return np.nan_to_num((np.asarray(A, float) - self.usual) * self.w)

    def lift(self, A: np.ndarray) -> np.ndarray:
        return self.parts(A).sum(axis=1)

    def heights(self) -> np.ndarray:
        """How high each grade is, for the ones it moves between; None of that for the rest."""
        live = live_ordinal(self.on)
        return np.array([live.get(c, np.nan) for c in self.classes], float)

    def apply(self, P: np.ndarray, A: np.ndarray) -> np.ndarray:
        """The grade model's probabilities → with the concepts counted in."""
        out, h = np.array(P, float), self.heights()
        k, known = np.isfinite(h), np.isfinite(np.asarray(A, float)).any(axis=1)
        if not known.any() or k.sum() < 2:
            return out
        L = np.log(np.maximum(out[np.ix_(known, k)], 1e-12)) + self.lift(np.asarray(A)[known])[:, None] * h[k]
        q = np.exp(L - L.max(axis=1, keepdims=True))
        out[np.ix_(known, k)] = q / q.sum(axis=1, keepdims=True) * out[np.ix_(known, k)].sum(axis=1, keepdims=True)
        return out


def _weights(L, S, y, h, share, hold) -> np.ndarray:
    """The best weights ≥ 0. L: log-probabilities, S: concepts (centred), y: columns of L,
    share: how much each scene counts."""
    from scipy.optimize import minimize

    n = np.arange(len(y))

    def cost(w):
        Z = L + (S @ w)[:, None] * h
        Z -= Z.max(axis=1, keepdims=True)
        q = np.exp(Z)
        tot = q.sum(axis=1)
        q /= tot[:, None]
        off = share * (q @ h - h[y])
        return float(-(share * (Z[n, y] - np.log(tot))).sum() + hold * (w.sum() + 0.5 * w @ w)), S.T @ off + hold * (1 + w)
    return minimize(cost, np.zeros(S.shape[1]), jac=True, method="L-BFGS-B", bounds=[(0, None)] * S.shape[1], options={"maxiter": 200}).x


def _loss(L, s, y, h, share) -> float:
    Z = L + s[:, None] * h
    m = Z.max(axis=1)
    return float((share * (np.log(np.exp(Z - m[:, None]).sum(axis=1)) + m - Z[np.arange(len(y)), y])).sum() / share.sum())


def _split(y, groups, k, seed):
    from sklearn.model_selection import StratifiedGroupKFold

    return [(tr, te) for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups) if len(te) and len(tr)]


def fit(P: np.ndarray, A: np.ndarray, y: list[str], groups: np.ndarray, slugs: list[str], classes: list[str]) -> ConceptStep | None:
    """Learn what each concept is worth. P: verdicts by models that never saw the scene's grade;
    A: scene × concept, how much it shows (nan: not known). None with too few graded scenes."""
    y, P, A, groups = np.asarray(y), np.asarray(P, float), np.asarray(A, float), np.asarray(groups)
    on = [c for c in classes if (y == c).sum() >= LEAST]
    if len(on) < 2:
        return None
    k = np.isin(y, on)
    y, P, A, groups = y[k], P[k], A[k], groups[k]
    order = {c: i for i, c in enumerate(on)}
    yi, h = np.array([order[c] for c in y]), np.array([live_ordinal(on)[c] for c in on], float)
    L = np.log(np.maximum(P[:, [classes.index(c) for c in on]], 1e-12))
    share = (1.0 / np.bincount(yi, minlength=len(on)))[yi] / len(on)          # each grade counts the same, as in the grade model
    has = np.isfinite(A)
    usual = np.nan_to_num((np.where(has, A, 0) * share[:, None]).sum(axis=0) / np.maximum((has * share[:, None]).sum(axis=0), 1e-12))
    S = np.where(has, A - usual, 0.0)
    size = np.maximum(np.sqrt((S ** 2 * share[:, None]).sum(axis=0)), MOVE)
    S = S / size
    holds = [x / np.sqrt(len(y)) for x in HOLD]
    first = np.array([not s.endswith(WHOLE) for s in slugs], bool)
    tries = [(None, 0.0)] + [(c, hold) for c in ([slice(None)] if first.all() else [first, slice(None)]) for hold in holds]
    lost, folds = np.zeros(len(tries)), _split(yi, groups, 4, 1)
    for tr, te in folds:
        for i, (cols, hold) in enumerate(tries):
            s = np.zeros(len(te)) if cols is None else S[te][:, cols] @ _weights(L[tr], S[tr][:, cols], yi[tr], h, share[tr] / share[tr].sum(), hold)
            lost[i] += _loss(L[te], s, yi[te], h, share[te])
    # on a tie the first wins: the extra columns have to do better
    cols, hold = tries[min(range(len(tries)), key=lambda i: (lost[i], i or len(tries)))]
    w = np.zeros(A.shape[1])
    if cols is not None:
        w[cols] = _weights(L, S[:, cols], yi, h, share, hold)
    return ConceptStep(slugs, w / size, usual, classes, on)


def prove(P: np.ndarray, A: np.ndarray, y: list[str], groups: np.ndarray, slugs: list[str], classes: list[str]) -> tuple[dict | None, dict]:
    """→ ({"step", "folds", "fold_of", "P"} when it earns its place, else None; the report).
    `P`: each scene's verdict with its concepts, by a step that never saw its grade."""
    from .web.lab import sign_test_p

    y, P, A, groups = np.asarray(y), np.asarray(P, float), np.asarray(A, float), np.asarray(groups)
    rep = {"concepts_scenes": len(y), "concepts_rejects": int((y == "reject").sum()), "use_concepts": False}
    if len(y) < 2 * LEAST or len(set(groups)) < 2 * FOLDS:
        return None, {**rep, "concepts_few": True}
    Q, fold_of, steps = P.copy(), np.zeros(len(y), int), []
    for i, (tr, te) in enumerate(_split(y, groups, FOLDS, 0)):
        s = fit(P[tr], A[tr], y[tr], groups[tr], slugs, classes)
        if s is None:
            return None, {**rep, "concepts_few": True}
        Q[te], fold_of[te] = s.apply(P[te], A[te]), i
        steps.append(s)
    names = np.asarray(classes)
    was, now = names[P.argmax(axis=1)], names[Q.argmax(axis=1)]
    d = (now == y).astype(int) - (was == y).astype(int)
    by: dict = {}
    for g, x in zip(groups, d):                    # a performer is one voice, however many scenes are theirs
        by[g] = by.get(g, 0) + int(x)
    up, down = sum(x > 0 for x in by.values()), sum(x < 0 for x in by.values())
    rej = y == "reject"
    let_in = [int((v[rej] != "reject").sum()) for v in (was, now)]
    gain = float(d.mean())
    use = gain > WHO_MARGIN and sign_test_p(up, down) < SURE and let_in[1] <= let_in[0]
    rep.update({"concepts_gain": round(gain, 3), "use_concepts": bool(use), "concepts_let_in": let_in})
    if not use:
        return None, rep
    step = fit(P, A, y, groups, slugs, classes)
    reach = np.nanstd(A, axis=0) * step.w                 # how much it really moves scenes
    rep["concepts_top"] = list(dict.fromkeys(slugs[i].removesuffix(WHOLE) for i in np.argsort(-reach) if reach[i] > 0))[:5]
    rep["concepts_used"] = len({s.removesuffix(WHOLE) for s, w in zip(slugs, step.w) if w > 0})
    return {"step": step, "folds": steps, "fold_of": fold_of, "P": Q}, rep
