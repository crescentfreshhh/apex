"""Concepts: Peaks learns your words.

You name a concept in plain words ("close framing", "slow build"), mark a few
frames yes/no, and Peaks learns it: a linear probe on the frame embeddings of
the active index, trained on your marks. Because a probe is a direction in the
same space the search index already uses, finding a concept's frames is just
the index's own fast search — and every frame's probability is one dot product.

Concepts then turn up where Peaks explains itself (the Arbiter, gated the same
honest way as the CLIP words: only when a concept really separates two tiers),
as Catalogue filters and sorts, and in search.

State: state/concepts.json (the registry), state/concept_labels.json (your
marks — kept apart from your taste labels so they never mix), and
state/concepts/<slug>.npz (each probe).
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

import numpy as np

MIN_EACH = 3              # yes and no marks each before a concept is trained
SEED_N = 12               # frames offered per teaching round
SHOW_YES = 8                   # yes frames sent with each concept, to recognise it by
WARM_AFTER = 60.0         # seconds after your last mark before the pivots are refreshed


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")
    return s[:40]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


LOOKS, NO_LOOKS = 4, 8         # a concept taught from several batches keeps their looks apart
APART = 0.65                   # frames less alike than this (1 - cosine) are different looks
GOAL, SCORE_FROM, SCORE_LAST = 0.85, 12, 24    # "taught well": right this often when it's sure, from this many checks; over the last …
KEEP_CHECKS = 60


def reliability(score: float | None, trained: bool, was: str | None = None) -> str:
    if not trained:
        return "needs more examples"
    if score is None:                                     # no score yet; what it earned the old way stands till then
        return "taught well" if was == "taught well" else "checking"
    return "taught well" if score >= GOAL else "getting there" if score >= 0.7 else "needs more examples"


def whats_next(pos: int, neg: int, score: float | None, checks: int = 0) -> str:
    """What this concept needs to be "taught well", in one plain sentence."""
    more = [f"{MIN_EACH - n} more {k} mark{'s' if MIN_EACH - n > 1 else ''}" for k, n in (("Yes", pos), ("No", neg)) if n < MIN_EACH]
    if more:
        return " and ".join(more) + " and it can start learning"
    if score is None:
        k = max(1, SCORE_FROM - checks)
        return f"{k} more check{'s' if k > 1 else ''} to get a score. Every set has a few"
    if score >= GOAL:
        return "taught well. More marks still help"
    return "keep going, some of its sure ones are still wrong"


def _looks(X: np.ndarray, most: int) -> tuple[np.ndarray, dict]:
    """The separate looks in these frames, at most `most`: their centres, and which
    look each frame belongs to, and how many there really were (`apart`)."""
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    if len(X) > 1500:
        X = X[np.linspace(0, len(X) - 1, 1500).astype(int)]
    of, apart = np.zeros(len(X), int), 1
    if len(X) > 1:
        from sklearn.cluster import AgglomerativeClustering as Agg

        of = Agg(None, metric="cosine", linkage="average", distance_threshold=APART).fit_predict(X)
        apart = int(of.max()) + 1
        if apart > most:
            of = Agg(most, metric="cosine", linkage="average").fit_predict(X)
    c = np.stack([X[of == g].mean(axis=0) for g in range(of.max() + 1)])
    return (c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)).astype(np.float32), {"X": X, "of": of, "apart": apart}


class ConceptsMixin:
    # --- storage -----------------------------------------------------------------------

    def _cx_lock(self) -> threading.RLock:
        return self.__dict__.setdefault("_cx_lk", threading.RLock())

    def _cx_reg_path(self) -> Path:
        return self._state_dir() / "concepts.json"

    def _cx_dir(self) -> Path:
        return self._state_dir() / "concepts"

    def _cx_labels_path(self) -> Path:
        return self._state_dir() / "concept_labels.json"

    def _cx_reg(self) -> dict:
        try:
            d = json.loads(self._cx_reg_path().read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _cx_save_reg(self, d: dict) -> None:
        from .. import atomic

        p = self._cx_reg_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(p, d, indent=1)

    def _cx_store(self):
        from ..labels import LabelStore

        return LabelStore(self._cx_labels_path())

    def _cx_slug_of(self, name_or_slug: str) -> str:
        reg = self._cx_reg()
        s = _slug(name_or_slug)
        if s in reg:
            return s
        for k, v in reg.items():
            if v.get("name", "").strip().lower() == (name_or_slug or "").strip().lower():
                return k
        raise LookupError(f"no concept called “{name_or_slug}”")

    # --- the list ------------------------------------------------------------------------

    def concepts(self) -> list[dict]:
        """Visual concepts, then your named sound / motion concepts (kind tells them apart)."""
        out = self._visual_concepts()
        try:
            out += self.sense_concepts()
        except Exception:  # noqa: BLE001 — the senses are extra
            pass
        return out

    def _visual_concepts(self) -> list[dict]:
        reg = self._cx_reg()
        marks: dict[str, list] = {}                       # one pass over the marks, however many concepts
        for lab in self._cx_store():
            if lab.source == "explicit":
                marks.setdefault(lab.profile, []).append(lab)
        out = []
        for slug, v in sorted(reg.items(), key=lambda kv: kv[1].get("created", 0)):
            mine = sorted(marks.get(slug, []), key=lambda x: -(x.ts or 0.0))
            pos = sum(1 for x in mine if x.label == 1)
            neg = len(mine) - pos
            seen: dict = {}                               # its latest yes frames, one a scene
            for x in mine:
                if x.label == 1:
                    seen.setdefault(x.scene_id or x.key, x)
            rep = v.get("report") or {}
            out.append({"slug": slug, "name": v.get("name", slug), "kind": "visual", "yes": pos, "no": neg,
                        "trained": bool(rep.get("trained")), **self._cx_standing(v, pos, neg),
                        "trained_at": rep.get("at"),
                        "last": max([x.ts or 0.0 for x in mine] + [v.get("created", 0) or 0]),
                        "frames": [{"key": x.key, "t": x.time, "thumb": f"/api/frame?key={x.key}&t={x.time:g}"}
                                   for x in list(seen.values())[:SHOW_YES]]})
        return out

    def _cx_standing(self, v: dict, pos: int, neg: int) -> dict:
        """How a concept is doing. Its score comes only from the checks: frames from
        scenes it was sure about, picked at random and answered by you. The tricky
        frames it learns from would drag the score down the better it gets."""
        rep = v.get("report") or {}
        trained = bool(rep.get("trained"))
        ch = v.get("checks") or []
        if v.get("checks_model") != self._model_name():
            ch = []
        last = [c["yes"] for c in ch[-SCORE_LAST:]]
        score = round(sum(last) / len(last), 3) if trained and len(ch) >= SCORE_FROM else None
        return {"accuracy": score, "checks": len(last), "checks_need": SCORE_FROM,
                "reliability": reliability(score, trained, rep.get("reliability")),
                "next": whats_next(pos, neg, score, len(ch))}

    def _cx_note_check(self, slug: str, key: str, t: float, label: int | None, check: bool) -> None:
        """Keep, change or drop the answer to a check. Any other mark isn't one."""
        with self._cx_lock():
            reg = self._cx_reg()
            v = reg.get(slug)
            if v is None:
                return
            model, at = self._model_name(), (key, round(float(t), 2))
            ch = list(v.get("checks") or []) if v.get("checks_model") == model else []
            i = next((i for i, c in enumerate(ch) if (c["key"], c["t"]) == at), None)
            if i is not None:
                if label is None:
                    ch.pop(i)
                else:
                    ch[i] = {**ch[i], "yes": int(label)}
            elif check and label is not None:
                ch.append({"key": key, "t": at[1], "yes": int(label)})
            else:
                return
            v["checks"], v["checks_model"] = ch[-KEEP_CHECKS:], model
            self._cx_save_reg(reg)

    def concept_create(self, name: str) -> dict:
        name = (name or "").strip()[:60]
        slug = _slug(name)
        if not slug:
            raise ValueError("give the concept a name — a few plain words")
        with self._cx_lock():
            reg = self._cx_reg()
            if slug not in reg:
                reg[slug] = {"name": name, "created": time.time(), "report": None}
                self._cx_save_reg(reg)
        return next(c for c in self._visual_concepts() if c["slug"] == slug)

    def concept_delete(self, name_or_slug: str) -> dict:
        if (name_or_slug or "").split(":", 1)[0] in ("sound", "motion"):
            return self.sense_concept_delete(name_or_slug)
        slug = self._cx_slug_of(name_or_slug)
        from ..labels import LabelStore

        with self._cx_lock():
            reg = self._cx_reg()
            reg.pop(slug, None)
            self._cx_save_reg(reg)
            with LabelStore.editing(self._cx_labels_path()) as store:
                store.remove(slug)
            (self._cx_dir() / f"{slug}.npz").unlink(missing_ok=True)
            self.__dict__.setdefault("_cx_cache", {}).pop(slug, None)
        return {"deleted": slug}

    # --- teaching ------------------------------------------------------------------------

    def concept_candidates(self, name_or_slug: str, n: int = SEED_N, skip=()) -> list[dict]:
        """Frames to mark yes/no. They follow the look of the frames you said yes to;
        the name is only a label. Half look-alikes, half near misses; once trained,
        mostly the look-alikes it's least sure about. Only a concept with no yes yet
        starts from its name (a CLIP text match) and some varied frames.
        Once trained, a third are checks (`check`): the frames its score is made of.
        `skip`: scenes already shown this sitting, so "More" is always new ones."""
        slug = self._cx_slug_of(name_or_slug)
        idx = self.index(self._model_name())
        if idx.size == 0:
            return []
        done = self._cx_store().labeled_ids(slug)
        rng = np.random.default_rng()
        picked: list[int] = []
        seen_scene: set = {str(s) for s in skip}
        deep = max(400, n * 20) if not seen_scene else 20000          # past the ones already shown

        def take(rows, k):
            if len(picked) >= k:
                return
            for i in rows:
                i = int(i)
                sid = idx.scene_ids[i]
                if str(sid) in seen_scene or (idx.keys[i], round(float(idx.times[i]), 2)) in done:
                    continue
                picked.append(i)
                seen_scene.add(str(sid))
                if len(picked) >= k:
                    return

        p = self._cx_frame_probs(slug)
        looks, taught = self._cx_looks(slug, idx)
        checks = self._cx_checks(slug, idx, p, max(1, n // 3) if n > 1 else int(rng.random() < 0.3), seen_scene, rng)
        seen_scene |= {str(idx.scene_ids[i]) for i in checks}
        total, n = n, n - len(checks)
        if looks is not None and not (looks["spread"] and p is not None):
            self._cx_by_look(looks, p, total, len(checks), take, picked)
        elif p is not None:                                     # a detail (hair, a prop) that turns up in every look: anywhere
            take(np.argsort(np.abs(p - 0.5))[:deep], total - total // 3)  # least sure first
            take(np.argsort(-p)[:deep], n)                      # a few it's sure of
        else:
            try:                                                # no yes yet: the name is all there is to go on
                if not taught and self.has_clip_index():
                    clip = self.index(self._clip_name())
                    hits = clip.search(self._clip_query_vector(self._cx_reg()[slug]["name"], template=True),
                                       top_k=n * 4, per_scene=1)
                    rows = []
                    for h in hits:
                        span = idx._key_rows.get(h.key)
                        if span:
                            a, b = span
                            rows.append(a + int(np.argmin(np.abs(idx.times[a:b] - h.time))))
                    take(rows, n // 2)
            except Exception:  # noqa: BLE001 — CLIP is a seed, not a requirement
                pass
            take(rng.permutation(idx.size)[: n * 40 if not seen_scene else 20000], n)
        out = picked[:n] + checks
        if checks:
            out = [out[i] for i in rng.permutation(len(out))]   # nothing gives a check away
        return [{"key": idx.keys[i], "t": round(float(idx.times[i]), 2), "scene_id": idx.scene_ids[i],
                 "check": i in checks,
                 "guess": None if p is None else round(float(p[i]), 2),       # shown only once you've answered
                 "thumb": f"/api/frame?key={idx.keys[i]}&t={float(idx.times[i]):g}"} for i in out]

    def _cx_checks(self, slug: str, idx, p, k: int, skip: set, rng) -> list[int]:
        """Up to k frames that make a fair test: the clearest frame of scenes drawn at
        random from the surer half of those it picks out, none you've marked."""
        if p is None or k < 1:
            return []
        scores = self.concept_scene_scores(slug)
        order = sorted(scores, key=lambda s: -scores[s])
        on = sum(1 for s in order if scores[s] > 0.5) or 20     # picks out none yet: its best guesses
        marks = self._cx_store().for_profile(slug)
        done = {str(x.scene_id) for x in marks} | {str((idx.key_meta.get(x.key) or {}).get("scene_id")) for x in marks} | skip
        half = -(-on // 2)
        pool = [s for s in order[:half] if s not in done]
        pool = [pool[i] for i in rng.permutation(len(pool))[:k]]
        pool += [s for s in order[half:on] if s not in done][:k - len(pool)]      # you've marked most of the half: the next surest
        out = []
        for s in pool:
            a, b = idx._key_rows[idx.sid_key[s]]
            out.append(a + int(np.argmax(p[a:b])))
        return out

    def _cx_looks(self, slug: str, idx) -> tuple[dict | None, bool]:
        """How much every frame looks like the ones you said yes to → (looks, has yes
        marks). `look`: which of its looks each frame is nearest; `sim`: how near;
        `no`: nearer to a frame you said no to; `edge`/`mid`: per look, where your yes
        frames end, and halfway from there to an ordinary frame. Kept for the last
        concept until its marks (or the index) change."""
        rows, taught = {0: set(), 1: set()}, False
        for lab in self._cx_store().for_profile(slug):
            taught |= bool(lab.label)
            span = idx._key_rows.get(lab.key)
            if span and span[1] > span[0]:                      # its scene may be gone
                a, b = span
                rows[int(bool(lab.label))].add(a + int(np.argmin(np.abs(idx.times[a:b] - lab.time))))
        if not rows[1]:
            return None, taught
        gen = getattr(idx, "gen", id(idx))
        sig = (slug, gen, frozenset(rows[1]), frozenset(rows[0]))
        hit = self.__dict__.get("_cx_look")
        if hit and hit[0] == sig:
            return hit[1], taught
        avg = self.__dict__.get("_cx_mean")
        if not avg or avg[0] != gen:
            avg = self._cx_mean = (gen, idx.take(np.unique(np.linspace(0, idx.size - 1, 4096).astype(int))).mean(axis=0))
        mean = avg[1]
        yes, group = _looks(idx.take(sorted(rows[1])) - mean, LOOKS)
        no = _looks(idx.take(sorted(rows[0])) - mean, NO_LOOKS)[0] if rows[0] else yes[:0]
        # cosine of (frame - mean) with each look, for every frame in one pass
        q = np.concatenate([yes, no, mean[None]]).T
        d = idx.dot(q)
        far = np.sqrt(np.maximum(1 - 2 * d[:, -1] + float(mean @ mean), 1e-6))
        s = (d[:, :-1] - (mean @ q[:, :-1])) / far[:, None]
        k = len(yes)
        look = s[:, :k].argmax(axis=1).astype(np.int8)
        sim = s[:, :k].max(axis=1).astype(np.float32)
        usual = float(np.median(sim))
        edge = []
        for g in range(k):
            m = group["X"][group["of"] == g]
            if len(m) >= 3:                                     # each against the others, not itself
                rest = m.sum(axis=0) - m
                e = float(np.quantile((m * rest).sum(1) / np.maximum(np.linalg.norm(rest, axis=1), 1e-6), 0.1))
            else:
                e = float(np.quantile(sim, 0.99))               # too few to tell: the closest 1%
            edge.append(max(e, usual))
        out = {"look": look, "sim": sim, "no": s[:, k:].max(axis=1) > sim if len(no) else np.zeros(len(sim), bool),
               "spread": group["apart"] > LOOKS, "few_no": len(rows[0]) * 2 < len(rows[1]), "edge": edge, "mid": [(e + usual) / 2 for e in edge], "usual": usual}
        self._cx_look = (sig, out)
        return out, taught

    @staticmethod
    def _cx_by_look(lk: dict, p, n: int, checks: int, take, picked: list) -> None:
        """Pick the frames of a set of n that aren't checks, on the looks: see concept_candidates."""
        sim, look, no = lk["sim"], lk["look"], lk["no"]
        few = p is None or lk["few_no"]
        easy = 0 if n < 4 else max(1, n // 4) if few else 1     # clear noes: more while it's short of them, so it learns what it isn't
        k = len(lk["edge"])
        near = 0 if not few else (n - easy) // (2 if p is None else 3)
        best = [np.flatnonzero((look == g) & ~no) for g in range(k)] if few else []
        best = [r[np.argsort(-sim[r])] for r in best]
        if p is None:
            for i in range(n - easy - near):
                take(best[i % k], len(picked) + 1)
        else:
            on = np.flatnonzero(sim >= np.asarray(lk["mid"], np.float32)[look])
            sure = max(0, n // 3 - checks)                      # always some that are plainly on the look: the checks are
            n -= checks
            take(on[np.argsort(np.abs(p[on] - 0.5) + no[on])], n - easy - near - sure)    # least sure first
            take(on[np.argsort(-p[on])], n - easy - near)       # a few it's sure of
        for i in range(near):                                   # near misses: step down from where your yes frames end
            g = i % k
            want = lk["edge"][g] - (i // k + 1) / (near // k + 1) * (lk["edge"][g] - lk["mid"][g])
            take(best[g][np.searchsorted(-sim[best[g]], -want):], len(picked) + 1)
        other = np.flatnonzero(sim < lk["usual"])
        take(np.random.default_rng().permutation(other)[:20000], min(n, len(picked) + easy))
        take(np.argsort(no * 4.0 - sim), n)                     # still short: the next closest

    def concept_random_frames(self, n: int = 24) -> list[dict]:
        """A fresh handful of random frames — one per scene, rejects left out — to
        browse and name: the easy way to start a concept from what you see."""
        idx = self.index(self._model_name())
        if idx.size == 0:
            return []
        rejected = {r["scene_id"] for r in self._catalogue_all() if r["tier"] == "rejected"}
        rng = np.random.default_rng()
        out, seen = [], set()
        for i in rng.permutation(idx.size)[: max(2000, n * 60)]:
            sid = idx.scene_ids[int(i)]
            if sid in seen or str(sid) in rejected:
                continue
            seen.add(sid)
            k, t = idx.keys[int(i)], float(idx.times[int(i)])
            out.append({"key": k, "t": round(t, 2), "scene_id": sid, "thumb": f"/api/frame?key={k}&t={t:g}"})
            if len(out) >= n:
                break
        return out

    def concept_label_many(self, name: str, items: list[dict]) -> dict:
        """Mark several frames for a concept at once — creating the concept if it's
        new — then train once (when there are enough of each)."""
        from ..labels import LabelStore

        if not isinstance(items, list) or not all(isinstance(x, dict) and "key" in x and "t" in x for x in items):
            raise ValueError("items must be a list of {key, t, label}")
        c = self.concept_create(name)
        slug = c["slug"]
        with LabelStore.editing(self._cx_labels_path()) as store:
            for x in items:
                store.add(x["key"], float(x["t"]), 1 if int(x.get("label", 1)) else 0, slug, scene_id=x.get("scene_id"))
            pos, neg = store.counts(slug)
        out = {"slug": slug, "name": c["name"], "yes": pos, "no": neg}
        if pos >= MIN_EACH and neg >= MIN_EACH:
            out["report"] = self.concept_train(slug)
        return out

    def concept_label(self, name_or_slug: str, key: str, t: float, label: int | None,
                      scene_id: str | None = None, check: bool = False) -> dict:
        """One mark: 1 yes, 0 no, None takes it back. `check`: it was offered as one."""
        from ..labels import LabelStore

        if label is not None and int(label) not in (0, 1):
            raise ValueError("label is 1 (yes), 0 (no) or null (take it back)")
        slug = self._cx_slug_of(name_or_slug)
        with LabelStore.editing(self._cx_labels_path()) as store:
            if label is None:
                store.remove_one(key, float(t), slug)
            else:
                store.add(key, float(t), int(label), slug, scene_id=scene_id)
            pos, neg = store.counts(slug)
        self._cx_note_check(slug, key, t, label, check)
        out = {"slug": slug, "yes": pos, "no": neg}
        was = ((self._cx_reg().get(slug) or {}).get("report") or {}).get("trained")
        if (pos >= MIN_EACH and neg >= MIN_EACH) or (label is None and was):   # taken back below the least: it forgets
            out["report"] = self.concept_train(slug)             # small: retrain on every mark
        out.update(self._cx_standing(self._cx_reg().get(slug) or {}, pos, neg))
        return out

    # --- the probe -----------------------------------------------------------------------

    def concept_train(self, name_or_slug: str) -> dict:
        from sklearn.linear_model import LogisticRegression

        slug = self._cx_slug_of(name_or_slug)
        model = self._model_name()
        idx = self.index(model)
        X, y = [], []
        for lab in self._cx_store().for_profile(slug):
            v = idx.vector_at(lab.key, lab.time)
            if v is not None:
                X.append(v)
                y.append(int(lab.label))
        pos, neg = sum(y), len(y) - sum(y)
        if pos < MIN_EACH or neg < MIN_EACH:
            rep = {"trained": False, "yes": pos, "no": neg,
                   "reason": f"mark at least {MIN_EACH} yes and {MIN_EACH} no"}
            (self._cx_dir() / f"{slug}.npz").unlink(missing_ok=True)      # marks were taken back: forget it
        else:
            X = np.stack(X).astype(np.float32)
            y = np.asarray(y)
            clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=3000)
            clf.fit(X, y)
            p = self._cx_dir()
            p.mkdir(parents=True, exist_ok=True)
            from .. import atomic

            with atomic.temp_for(p / f"{slug}.npz", ".npz") as tmp, open(tmp, "wb") as fh:   # never half-written
                np.savez(fh, w=clf.coef_[0].astype(np.float32), b=np.float32(clf.intercept_[0]),
                         model=np.array(model))
            rep = {"trained": True, "yes": pos, "no": neg, "at": time.time(), "model": model}
        with self._cx_lock():
            reg = self._cx_reg()
            if slug in reg:
                if rep["trained"]:
                    rep["reliability"] = self._cx_standing({**reg[slug], "report": {
                        **rep, "reliability": (reg[slug].get("report") or {}).get("reliability")}}, pos, neg)["reliability"]
                reg[slug]["report"] = rep
                self._cx_save_reg(reg)
            self.__dict__.setdefault("_cx_cache", {}).pop(slug, None)
        if rep["trained"]:
            self._cx_warm_soon()
        return rep

    def _cx_warm_soon(self) -> None:
        """The Watch pivots score a freshly taught concept shortly after your last
        mark — once, however many marks came in a row (each pass reads every frame)."""
        old = self.__dict__.pop("_cx_warm_t", None)
        if old is not None:
            old.cancel()
        if self._hl_loaded(self._model_name()) is None:
            return
        t = self._cx_warm_t = threading.Timer(WARM_AFTER, self.highlights_warm)
        t.daemon = True
        t.start()

    def _cx_probe(self, slug: str):
        """(w, b) for the active model, or None (untrained, or trained on another model)."""
        p = self._cx_dir() / f"{slug}.npz"
        import zipfile

        try:
            z = np.load(p)
        except (OSError, ValueError, zipfile.BadZipFile):
            return None
        if str(z["model"]) != self._model_name():
            return None
        return z["w"].astype(np.float32), float(z["b"])

    def _cx_frame_probs(self, slug: str) -> np.ndarray | None:
        """P(concept) for every frame of the active index (cached per index build)."""
        probe = self._cx_probe(slug)
        if probe is None:
            return None
        idx = self.index(self._model_name())
        cache = self.__dict__.setdefault("_cx_cache", {})
        hit = cache.get(slug)
        if hit and hit[0] == getattr(idx, 'gen', id(idx)):
            return hit[1]
        w, b = probe
        probs = _sigmoid(idx.dot(w) + b).astype(np.float32)
        cache[slug] = (getattr(idx, 'gen', id(idx)), probs, None)
        return probs

    def concept_scene_scores(self, name_or_slug: str) -> dict[str, float]:
        """scene_id → how strongly the scene shows the concept (mean of its top 10% frames)."""
        if (name_or_slug or "").split(":", 1)[0] in ("sound", "motion"):
            return self.sense_concept_scene_scores(name_or_slug)
        slug = self._cx_slug_of(name_or_slug)
        probs = self._cx_frame_probs(slug)
        if probs is None:
            return {}
        idx = self.index(self._model_name())
        cache = self.__dict__.setdefault("_cx_cache", {})
        hit = cache.get(slug)
        if hit and hit[2] is not None:
            return hit[2]
        out = {}
        for key, (a, b) in idx._key_rows.items():
            sid = (idx.key_meta.get(key) or {}).get("scene_id")
            if sid is None or b <= a:
                continue
            seg = np.sort(probs[a:b])[::-1]
            out[str(sid)] = round(float(seg[: max(1, (b - a) // 10)].mean()), 4)
        cache[slug] = (hit[0], hit[1], out) if hit else (getattr(idx, 'gen', id(idx)), probs, out)
        return out

    def concept_search(self, name_or_slug: str, top_k: int | None = 60, per_scene: int | None = 3):
        """Frames showing the concept most strongly — the index's own search along
        the probe's direction, with each score turned into the concept's probability."""
        from ..search import Hit

        slug = self._cx_slug_of(name_or_slug)
        probe = self._cx_probe(slug)
        if probe is None:
            raise LookupError("teach this concept first — mark a few yes and no")
        w, b = probe
        norm = float(np.linalg.norm(w)) or 1.0
        # frames you marked "no" never come back as matches (nor anything within 2 s of one)
        nos: dict[str, list[float]] = {}
        for lab in self._cx_store().for_profile(slug):
            if int(lab.label) == 0:
                nos.setdefault(lab.key, []).append(float(lab.time))
        want = None if top_k is None else top_k + 4 * sum(len(v) for v in nos.values())
        hits = self.index(self._model_name()).search(w, top_k=want, per_scene=per_scene)
        hits = [h for h in hits if not any(abs(h.time - t) <= 2.0 for t in nos.get(h.key, ()))]
        hits = hits if top_k is None else hits[:top_k]
        return [Hit(scene_id=h.scene_id, key=h.key, time=h.time, score=float(_sigmoid(h.score * norm + b)))
                for h in hits]

    def concept_board(self, slug: str, top_k: int = 1500, per_scene: int = 3, min_score: float = 0.0):
        """A megaboard's worth of moments for one of your concepts — visual (the
        strongest frames, up to `per_scene` a scene) or a named sound / motion
        concept (its best clip a scene). Returns (concept, hits)."""
        c = next((x for x in self.concepts() if x["slug"] == slug), None)
        if c is None:
            raise LookupError(f"no concept “{slug}”")
        if not c.get("trained"):
            raise LookupError(f"teach “{c['name']}” first — mark a few yes and no")
        if c.get("kind", "visual") == "visual":
            hits = self.concept_search(slug, top_k=top_k, per_scene=per_scene if per_scene > 0 else None)
        else:
            hits = self.sense_concept_search(slug, top_k=top_k)
        if min_score > 0:
            hits = [h for h in hits if h.score >= min_score]
        return c, hits

    def trained_concepts(self) -> list[tuple[str, str]]:
        """[(slug, name)] of concepts with a probe for the active model."""
        return [(c["slug"], c["name"]) for c in self._visual_concepts() if self._cx_probe(c["slug"]) is not None]
