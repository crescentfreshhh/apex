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


GOAL, GOAL_MARKS = 0.85, 12    # "taught well": right this often on unseen scenes, from this many marks


def reliability(acc: float | None, n: int) -> str:
    if acc is None:
        return "needs more examples"
    if acc >= GOAL and n >= GOAL_MARKS:
        return "taught well"
    if acc >= 0.7:
        return "getting there"
    return "needs more examples"


def whats_next(pos: int, neg: int, acc: float | None, yes_right: float | None = None,
               no_right: float | None = None) -> str:
    """What this concept needs to be "taught well", in one plain sentence."""
    more = [f"{MIN_EACH - n} more {k} mark{'s' if MIN_EACH - n > 1 else ''}" for k, n in (("Yes", pos), ("No", neg)) if n < MIN_EACH]
    if more:
        return " and ".join(more) + " and it can start learning"
    if acc is None:
        return "needs Yes and No marks from more scenes"
    short = GOAL_MARKS - pos - neg
    if short > 0:
        return f"{short} more mark{'s' if short > 1 else ''} before it can count as taught well"
    if acc >= GOAL:
        return "taught well. More marks still help"
    if yes_right is None or no_right is None or abs(yes_right - no_right) < 0.05:
        return "more marks of both kinds"
    return "more No marks. It says yes too easily" if no_right < yes_right else "more Yes marks. It misses some"


def _unseen_accuracy(clf, X, y, groups) -> tuple[float, float] | None:
    """How often it's right on scenes it never learned from, for real yeses and real
    nos apart. Their average is its accuracy: both count the same, so many yes marks
    and few no marks can't flatter it. None = too few scenes."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedGroupKFold

    k = min(5, len(set(groups[y == 1])), len(set(groups[y == 0])))
    if k < 2:
        return None
    right: dict[int, list] = {0: [], 1: []}
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=0).split(X, y, groups):
        if len(set(y[tr])) < 2:
            continue
        for a, b in zip(y[te], clone(clf).fit(X[tr], y[tr]).predict(X[te])):
            right[int(a)].append(a == b)
    if not right[0] or not right[1]:
        return None
    return float(np.mean(right[1])), float(np.mean(right[0]))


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
                        "trained": bool(rep.get("trained")), "accuracy": rep.get("accuracy"),
                        "yes_right": rep.get("yes_right"), "no_right": rep.get("no_right"),
                        "next": whats_next(pos, neg, rep.get("accuracy"), rep.get("yes_right"), rep.get("no_right")),
                        "reliability": rep.get("reliability") or reliability(None, pos + neg),
                        "trained_at": rep.get("at"),
                        "last": max([x.ts or 0.0 for x in mine] + [v.get("created", 0) or 0]),
                        "frames": [{"key": x.key, "t": x.time, "thumb": f"/api/frame?key={x.key}&t={x.time:g}"}
                                   for x in list(seen.values())[:SHOW_YES]]})
        return out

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
        """Frames to mark yes/no. Before a concept is trained: half from a CLIP
        text match on its name (when CLIP is embedded), half deliberately varied.
        After: mostly the frames it's least sure about, plus a few it's sure of.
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
            for i in rows:
                i = int(i)
                sid = idx.scene_ids[i]
                if str(sid) in seen_scene or (idx.keys[i], round(float(idx.times[i]), 2)) in done:
                    continue
                picked.append(i)
                seen_scene.add(str(sid))
                if len(picked) >= k:
                    return

        probe, p = self._cx_probe(slug), None
        if probe is not None:
            p = self._cx_frame_probs(slug)
            order = np.argsort(np.abs(p - 0.5))[:deep]          # least sure first
            take(order, n - n // 3)
            take(np.argsort(-p)[:deep], n)                      # a few it's sure of
        else:
            try:
                if self.has_clip_index():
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
        return [{"key": idx.keys[i], "t": round(float(idx.times[i]), 2), "scene_id": idx.scene_ids[i],
                 "guess": None if p is None else round(float(p[i]), 2),       # shown only once you've answered
                 "thumb": f"/api/frame?key={idx.keys[i]}&t={float(idx.times[i]):g}"} for i in picked[:n]]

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
                      scene_id: str | None = None) -> dict:
        """One mark: 1 yes, 0 no, None takes it back."""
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
        out = {"slug": slug, "yes": pos, "no": neg}
        was = ((self._cx_reg().get(slug) or {}).get("report") or {}).get("trained")
        if (pos >= MIN_EACH and neg >= MIN_EACH) or (label is None and was):   # taken back below the least: it forgets
            out["report"] = self.concept_train(slug)             # small: retrain on every mark
        rep = out.get("report") or {}
        out["next"] = whats_next(pos, neg, rep.get("accuracy"), rep.get("yes_right"), rep.get("no_right"))
        return out

    # --- the probe -----------------------------------------------------------------------

    def concept_train(self, name_or_slug: str) -> dict:
        from sklearn.linear_model import LogisticRegression

        slug = self._cx_slug_of(name_or_slug)
        model = self._model_name()
        idx = self.index(model)
        X, y, groups = [], [], []
        for lab in self._cx_store().for_profile(slug):
            v = idx.vector_at(lab.key, lab.time)
            if v is not None:
                X.append(v)
                y.append(int(lab.label))
                groups.append(str(lab.scene_id or lab.key))
        pos, neg = sum(y), len(y) - sum(y)
        if pos < MIN_EACH or neg < MIN_EACH:
            rep = {"trained": False, "yes": pos, "no": neg,
                   "reason": f"mark at least {MIN_EACH} yes and {MIN_EACH} no"}
            (self._cx_dir() / f"{slug}.npz").unlink(missing_ok=True)      # marks were taken back: forget it
        else:
            X = np.stack(X).astype(np.float32)
            y = np.asarray(y)
            clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=3000)
            both = _unseen_accuracy(clf, X, y, np.asarray(groups))
            acc = None if both is None else sum(both) / 2
            clf.fit(X, y)
            p = self._cx_dir()
            p.mkdir(parents=True, exist_ok=True)
            from .. import atomic

            with atomic.temp_for(p / f"{slug}.npz", ".npz") as tmp, open(tmp, "wb") as fh:   # never half-written
                np.savez(fh, w=clf.coef_[0].astype(np.float32), b=np.float32(clf.intercept_[0]),
                         model=np.array(model))
            rep = {"trained": True, "yes": pos, "no": neg, "accuracy": None if acc is None else round(acc, 3),
                   "yes_right": both and round(both[0], 3), "no_right": both and round(both[1], 3),
                   "reliability": reliability(acc, pos + neg), "at": time.time(), "model": model}
        with self._cx_lock():
            reg = self._cx_reg()
            if slug in reg:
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
