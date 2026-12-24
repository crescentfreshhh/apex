"""Discover's Body attributes: a batch for each trait, tall, blonde, tattooed and so on.

A trait belongs to the performer, so it's judged over all of her scenes. The word for it
picks who to start from; what their pictures share, against everyone else's, then ranks
everyone again. The word needs the text-search model, which may have seen only some scenes;
the pictures go by the main model, which has seen them all, so no scene is left out. Where Stash says
it outright (height, measurements, hair, tattoos …) that counts for more than the pictures,
and someone Stash says isn't, isn't shown. Nothing is written to Stash.
"""

from __future__ import annotations

import re

import numpy as np

START, ROUNDS = 40, 3      # who a trait is learned from, and how many times it's learned again (measured)
CLEAR, NEXT, OTHERS = 384, 60, 80      # scenes kept for each: that show it, just past those, and that don't
SAME_PEOPLE = 0.5          # two traits whose best scenes are this much the same are one ("fat", "a big beautiful woman"), unless Stash
                           # tells them apart
KNOWN, NOT = 3.0, 12.0     # what Stash says, in standard deviations of what the pictures say
CUPS = ["AA", "A", "B", "C", "D", "DD", "DDD", "F", "G", "H", "I", "J", "K"]


def _unit(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)


def plain(word: str) -> str:
    """"a person with tattoos" → "tattoos": how a batch is suggested."""
    return re.sub(r"^(a person with |a woman with |an? )", "", word)


def said(p: dict) -> dict[str, bool]:
    """What Stash's facts about a performer say of the traits: {trait: yes or no}. Only what's clear."""
    out: dict[str, bool] = {}

    def put(ok: bool, *names) -> None:
        out.update(dict.fromkeys(names, ok))

    cm = float(p.get("height_cm") or 0)
    if 120 <= cm <= 220:
        put(cm >= 173, "a tall woman")
        if cm >= 168:
            put(False, "a petite woman", "a small woman")
        elif cm <= 157:
            put(True, "a small woman")
        kg = float(p.get("weight") or 0)
        if 30 <= kg <= 250:
            bmi = kg / (cm / 100) ** 2
            if bmi < 19:
                put(True, "a slim woman", "a skinny woman")
            if bmi < 24:
                put(False, "a chubby woman", "a plus-size BBW woman", "a fat woman", "a big beautiful woman")
            if bmi >= 26:
                put(False, "a slim woman", "a skinny woman")
            if bmi >= 30:
                put(True, "a chubby woman", "a plus-size BBW woman", "a fat woman", "a big beautiful woman")
    m = re.match(r"\s*\d{2,3}\s*([A-K]+)", str(p.get("measurements") or "").upper())
    if m:
        cup = {"E": "DD", "DDDD": "G", "EE": "DDD", "FF": "G", "GG": "H"}.get(m[1], m[1])
        if cup in CUPS:
            n = CUPS.index(cup)
            put(n <= 2, "small breasts")
            put(n in (2, 3), "medium breasts")
            put(n >= 4, "large breasts")
            put(n >= 6, "huge breasts")
            put(n >= 8, "enormous breasts")
    fake = str(p.get("fake_tits") or "").strip().lower()
    if fake:
        no = bool(re.match(r"(no\b|natural|n$|false|real)", fake))
        if no or re.match(r"(yes|y$|true|fake|augmented|enhanced|implants?)", fake):
            put(not no, "enhanced fake breasts")
            put(no, "natural breasts")
            if not no:
                put(False, "a woman with big natural breasts")
    hair = str(p.get("hair_color") or "").lower()          # (it changes: what the pictures say can still win)
    for w, names in ((r"\bblond", ["a blonde woman"]), (r"\bbrunette", ["a brunette woman"]), (r"\bbrown", ["a brunette woman", "a woman with brown hair"]),
                     (r"\bred\b|\bredhead|\bginger", ["a woman with red hair"]), (r"\bauburn", ["a woman with red hair"]), (r"\bblack", ["a woman with black hair"]), (r"\bpink", ["pink hair"])):
        if re.search(w, hair):
            put(True, *names)
    race = str(p.get("ethnicity") or "").lower()
    if race:
        of = {"a black woman": r"\b(black|ebony|african)", "an asian woman": r"\basian", "a latina woman": r"\b(latin|hispanic)",
              "a white woman": r"\b(white|caucasian)"}
        hits = [k for k, w in of.items() if re.search(w, race)]
        if hits:
            put(False, *of)
            put(True, *hits)
    for field, trait in (("tattoos", "a person with tattoos"), ("piercings", "a person with piercings")):
        text = str(p.get(field) or "").strip().lower()
        if text:
            has = not re.match(r"(no\b|none|n/a|nil|-+$|0$)", text)
            put(has, trait)
            if field == "piercings":
                for words, t in ((("navel", "belly"), "a belly button piercing"), (("nipple",), "pierced nipples")):
                    if any(w in text for w in words):
                        put(True, t)
    return out


class TraitsMixin:
    def _cg_facts(self, whose: list[tuple], labels: list[str]) -> np.ndarray:
        """(performers, traits): 1 Stash says so, -1 it says not, 0 it doesn't say."""
        out = np.zeros((len(whose), len(labels)), np.int8)
        try:
            looks = {str(p["id"]): said(p) for p in self._meta_client().performer_looks()}
        except Exception:  # noqa: BLE001 — an older Stash, or it's away: the pictures alone
            return out
        col = {w: j for j, w in enumerate(labels)}
        for i, people in enumerate(whose):
            each = [looks.get(p, {}) for p in people]
            for w in {w for f in each for w in f}:
                if w in col:
                    v = [f.get(w) for f in each]
                    out[i, col[w]] = 1 if any(v) else -1 if all(x is False for x in v) else 0
        return out

    def _cg_traits(self, idx, scenes, spans, pool, sids, stopped, stage):
        """(scores: a row for each scene a trait keeps, in that trait's column; their rows of
        the index; whose they are; whose scene each is; the traits; [(rows, about it)] for each)."""
        name, clip = self._cg_clip()
        labels, L, V = self._cg_words(name, "traits")
        some = np.concatenate([np.arange(a, b)[:: max(1, (b - a) // 4)] for w in scenes for a, b in [clip._key_rows.get(spans[w][2], (0, 0))]] or [np.zeros(0, int)])
        if not len(some):
            raise RuntimeError("the text-search model hasn't looked at these scenes yet")
        nth = np.full(len(spans), -1)
        nth[scenes] = np.arange(len(scenes))
        starts = lambda w: (c := np.flatnonzero(np.r_[True, np.diff(w) != 0]), np.r_[c[1:], len(w)])      # noqa: E731
        # what the words say, in the scenes the text-search model has seen
        mid = _unit(np.asarray(clip.take(some[:: max(1, len(some) // 8192)]), np.float32)).mean(axis=0)
        told, best = np.full((len(scenes), len(L)), np.nan, np.float32), np.full((len(scenes), len(L)), -1, np.int64)
        for rows, M, w, done in self._cg_walk(clip, scenes, spans, stopped):
            m = _unit(M) - mid
            S = _unit(m - m @ V.T @ V) @ L.T                  # without what rooms, light and clothes have in it
            for a, b in zip(*starts(w)):
                told[nth[w[a]]] = S[a:b].mean(axis=0)
                best[nth[w[a]]] = rows[a + S[a:b].argmax(axis=0)]      # for each trait, the frame that shows it best
            stage(f"reading every frame, {50 * done // len(scenes)}%")
        # what every scene looks like, to the model that has seen them all
        look = np.zeros((len(scenes), idx.matrix.shape[1]), np.float32)
        for _, M, w, done in self._cg_walk(idx, scenes, spans, stopped):
            m = _unit(M)
            for a, b in zip(*starts(w)):
                look[nth[w[a]]] = m[a:b].mean(axis=0)
            stage(f"reading every frame, {50 + 50 * done // len(scenes)}%")
        if stopped():
            return np.zeros((0, len(labels)), np.float32), np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), labels, []
        stage("telling the attributes apart")
        mu = look.mean(axis=0)
        ids: dict = {}
        p = np.array([ids.setdefault(self._cg_who(sids[w], pool), len(ids)) for w in scenes])

        def hers(Z, i):
            """Everyone's average of these scenes; surer with more of them, 0 with none."""
            n = np.bincount(p[i], minlength=len(ids))
            out = np.zeros((len(ids), Z.shape[1]), np.float32)
            np.add.at(out, p[i], Z[i])
            return out / np.sqrt(np.maximum(n, 1) * (n + 1.0))[:, None].astype(np.float32), n > 0

        z = lambda R: (R - R.mean(axis=0)) / (R.std(axis=0) + 1e-9)       # noqa: E731
        seen = np.flatnonzero(~np.isnan(told[:, 0]))
        usual = told[seen].mean(axis=0)
        plainly, known = hers(told - usual, seen)
        word = np.zeros_like(plainly)
        word[known] = z(plainly[known])
        fact = self._cg_facts(list(ids), labels)
        say = KNOWN * (fact > 0) - NOT * (fact < 0)
        W, _ = hers(look - mu, np.arange(len(scenes)))
        e, U = np.linalg.eigh(np.cov(W.T))
        even = U * (e + 0.5 * e.mean() + 1e-12) ** -0.5           # evened out, so no one habit of the pictures decides
        half = W @ even
        half -= half.mean(axis=0)
        most, R = int(np.clip(len(ids) // 8, 4, START)), word + say
        like = np.empty((len(labels), half.shape[1]), np.float32)
        for _ in range(ROUNDS):
            new = np.empty_like(R)
            for a in range(len(labels)):
                top = np.argsort(-R[:, a])[:most]
                like[a] = half[top].mean(axis=0)
                f = half @ like[a]
                f[top] -= (half[top] ** 2).sum(axis=1) / len(top)       # nobody vouches for herself
                new[:, a] = f
            R = z(new) + word + say
        own = np.zeros_like(told)
        own[seen] = z(told[seen])
        r = z(R[p[seen]])                                  # a scene without words gets what's usual for someone like her: no worse off
        usual = (r * own[seen]).mean(axis=0) / (R[p[seen]].std(axis=0) + 1e-9)
        own[np.isnan(told[:, 0])] = ((R[p] - R[p[seen]].mean(axis=0)) * usual)[np.isnan(told[:, 0])]
        score = R[p] + 0.25 * own                          # and the scene that shows it best
        toward = (even @ like.T).astype(np.float32)        # each trait as a direction for single frames
        rng, out, groups = np.random.default_rng(0), [], []
        strong = np.sort(score, axis=0)[-24:].mean(axis=0)
        fits = np.sort(plainly + say * plainly.std(), axis=0)[-most:].mean(axis=0)      # of two that are the same people, the word that fits them best leads
        taken: list = []
        for a in np.argsort(-fits):
            s = score[:, a]
            order = np.argsort(-s)
            front = {int(p[i]) for i in order[:48]}
            same = next((g for g, them, b in taken if (fact[:, a] == fact[:, b]).all() and len(front & them) >= SAME_PEOPLE * min(len(front), len(them))), None)
            if same is not None:
                same["names"].append(plain(labels[a]))
                continue
            clear = max(12, int((s >= 0.5 * strong[a]).sum()))
            low = order[len(order) * 3 // 4:]
            pick = np.concatenate([order[:min(clear, CLEAR)], order[min(clear, CLEAR):][:NEXT], rng.permutation(low[s[low] < 0])[:OTHERS]])
            X = np.zeros((len(pick), len(labels)), np.float32)
            X[:, a] = s[pick]
            c = np.zeros(len(labels), np.float32)
            c[a] = 1.0
            about = {"c": c, "n": clear, "names": [plain(labels[a])], "kin": like[a] / (np.linalg.norm(like[a]) + 1e-9)}
            at = sum(len(x[0]) for x in out)
            groups.append((np.arange(at, at + min(clear, CLEAR, len(order))), about))
            taken.append((about, front, a))
            out.append((X, pick, np.full(len(pick), a), p[pick]))
        X, scene, trait, whom = (np.concatenate(x) for x in zip(*out))
        at = np.empty(len(scene), np.int64)
        there = best[scene, trait]
        ok = np.flatnonzero(there >= 0)
        for i in range(0, len(ok), 4096):                  # the same moments as rows of the main index
            k = ok[i:i + 4096]
            at[k] = self._cg_same_time(clip, idx, there[k], scenes[scene[k]], spans)
        rest = np.flatnonzero(there < 0)                   # no words there: the frame most like the others that show it
        for s in np.unique(scene[rest]):
            k = rest[scene[rest] == s]
            a, b, _ = spans[scenes[s]]
            at[k] = a + ((_unit(idx.rows(a, b)) - mu) @ toward[:, trait[k]]).argmax(axis=0)
        return X, at, scenes[scene], whom, labels, groups
