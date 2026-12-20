"""Highlights: watch only your top-graded flat scenes, big, and pivot from what's
on screen — her, look-alikes, the studio, a similar look or body, the moment
you're watching, your concepts, a tag.

Everything here is read-only: it lists and ranks scenes you already graded; it
never grades, and it never builds the index inside a request — a pivot whose
data isn't in memory yet simply isn't offered.

The pool is flat scenes (no VR) in the tiers you pick: Légendaire,
Exceptionnelle, or both. Pivots stay inside the pool.
"""

from __future__ import annotations

import time

import numpy as np

POOL_TIERS = ("legendaire", "exceptionnelle")
RANK_TOP = 40              # a "similar" pivot keeps its closest scenes, not the whole pool reordered
MAX_ITEMS = 2000           # a list plays one at a time: the first few get their moment ticks up front
STRIP_FIRST = 60
TAG_SHARE_MAX = 0.4        # a tag on most of the pool says nothing about this scene
CONCEPT_PCT = 80           # this scene must be in the concept's top fifth of the pool
CONCEPT_MIN = 0.5
BODY_TERMS = 4
# the body / build part of the vocabulary (peaks/vocab.py), for "her body" words
_BODY_WORDS = ("slim", "skinny", "petite", "small woman", "athletic", "toned", "curvy", "hourglass",
               "voluptuous", "thick", "chubby", "bbw", "big beautiful", "wide hips", "small waist",
               "flat stomach", "tall", "muscular", "breasts", "butt", "milf", "mature")


class HighlightsMixin:
    # --- the pool ------------------------------------------------------------------------

    @staticmethod
    def _hl_tiers(tiers: str | None) -> tuple[str, ...]:
        want = tuple(t for t in (tiers or "").split(",") if t in POOL_TIERS)
        return want or POOL_TIERS

    def _hl_pool_rows(self, tiers: str | None) -> list[dict]:
        want = self._hl_tiers(tiers)
        return [r for r in self._catalogue_all() if r.get("tier") in want and not r.get("vr")]

    def _hl_items(self, rows: list[dict], starts: dict | None = None) -> list[dict]:
        """Rows as the player wants them: the catalogue row, its stream, its best
        moments (the ticks ←/→ jump between) and, for a pivot, where to start."""
        rows = rows[:MAX_ITEMS]
        try:          # the rest: the player asks for a scene's picks when it gets there
            moments = self._scene_moment_strips([r["scene_id"] for r in rows[:STRIP_FIRST]])
        except Exception:  # noqa: BLE001 — no index: the player finds its own
            moments = {}
        out = []
        for r in rows:
            sid = r["scene_id"]
            out.append({**r, "moments": moments.get(sid, []), "stream": self.stream_url(sid, start=0),
                        "hl_start": (starts or {}).get(sid)})
        return out

    def highlights(self, tiers: str | None = None, shuffle: bool = False, seed: int | None = None) -> dict:
        rows = self._hl_pool_rows(tiers)
        try:
            sig = self._scene_signals_soon(self._catalogue_all())
        except Exception:  # noqa: BLE001
            sig = {}
        if shuffle:
            import random

            rows = rows[:]
            random.Random(seed if seed is not None else time.time()).shuffle(rows)
        else:   # the best moment first (your taste model), newest as the tie-break
            rows = sorted(rows, key=lambda r: (-((sig.get(r["scene_id"]) or {}).get("best") or 0.0),
                                               -_date_key(r.get("date"))))
        return {"items": self._hl_items(rows), "total": len(rows), "tiers": list(self._hl_tiers(tiers))}

    # --- what's in memory (a pivot never loads it) ------------------------------------------

    def _hl_loaded(self, model: str):
        loaded = self.__dict__.get("_index") or {}
        return loaded.get(model)

    def _hl_scene_means(self) -> dict | None:
        idx = self._hl_loaded(self._model_name())
        hit = self.__dict__.get("_scene_means_cache")
        if idx is None or not hit or hit[0] != getattr(idx, "gen", id(idx)):
            return None
        return hit[1]

    # --- pivots ----------------------------------------------------------------------------

    def highlights_pivot(self, kind: str, value: str | None = None, scene_id: str | None = None,
                         t: float | None = None, tiers: str | None = None) -> dict:
        """The pool filtered or re-ranked by one pivot. `hl_start` = where that scene
        best matches the pivot (a moment pivot), else the player picks its best moment."""
        pool = self._hl_pool_rows(tiers)
        by = {r["scene_id"]: r for r in pool}
        sid = str(scene_id) if scene_id is not None else None
        starts: dict[str, float] = {}
        if kind in ("performer", "lookalike"):
            rows = [r for r in pool if str(value) in [str(p) for p in r.get("performer_ids") or []]]
        elif kind == "studio":
            rows = [r for r in pool if (r.get("studio") or "") == value]
        elif kind == "tag":
            rows = [r for r in pool if value in (r.get("tags") or [])]
        elif kind == "concept":          # the pool's strongest for it, not everything that clears a bar
            scores = self.concept_scene_scores(value or "")
            rows = sorted((r for r in pool if scores.get(r["scene_id"], 0) >= CONCEPT_MIN and r["scene_id"] != sid),
                          key=lambda r: -scores[r["scene_id"]])[:RANK_TOP]
        elif kind == "look":
            means = self._hl_scene_means()
            me = (means or {}).get(sid)
            if me is None:
                raise LookupError("this scene's look isn't ready yet")
            sims = sorted(((float(np.dot(me, v)), s) for s, v in means.items() if s in by and s != sid), reverse=True)
            rows = [by[s] for _, s in sims[:RANK_TOP]]
        elif kind == "moment":
            model = self._model_name()
            idx = self._hl_loaded(model)
            key = idx.sid_key.get(sid) if idx is not None and sid else None
            v = idx.vector_at(key, float(t or 0)) if key else None
            if v is None:
                raise LookupError("this moment isn't ready yet — the scene needs embedding first")
            hits = self._ranked_moments_for_scenes([s for s in by if s != sid], v, per_scene=1, model=model)
            rows = [by[h.scene_id] for h in hits[:RANK_TOP] if h.scene_id in by]
            starts = {h.scene_id: round(h.time, 2) for h in hits[:RANK_TOP]}
        elif kind == "body":
            clip = self._clip_name()
            if self._hl_loaded(clip) is None:
                raise LookupError("body words need the text-search model loaded")
            q = self._clip_query_vector(value or "")
            hits = self._ranked_moments_for_scenes(list(by), q, per_scene=1, model=clip)
            rows = [by[h.scene_id] for h in hits[:RANK_TOP] if h.scene_id in by]
            starts = {h.scene_id: round(h.time, 2) for h in hits[:RANK_TOP]}
        else:
            raise ValueError(f"no pivot called {kind!r}")
        rows = [r for r in rows if r["scene_id"] != sid]              # somewhere new — not the one on screen
        return {"items": self._hl_items(rows, starts), "total": len(rows), "kind": kind, "value": value}

    # --- the chips for what's on screen ------------------------------------------------------

    def highlights_facets(self, scene_id: str, t: float | None = None, tiers: str | None = None) -> dict:
        """Pivots worth offering for this scene, each with a picture: her photo for a
        performer, a frame for "this moment" / "similar look", else the cover of the
        first scene it leads to. `side`: "left" (the people), "right" (the rest).
        Filters say how many pool scenes they give; ones that give nothing are left out."""
        sid = str(scene_id)
        rows = self._catalogue_all()
        me = next((r for r in rows if r["scene_id"] == sid), None)
        if me is None:
            raise LookupError(f"scene {sid} isn't in your library")
        pool = self._hl_pool_rows(tiers)
        others = [r for r in pool if r["scene_id"] != sid]
        chips: list[dict] = []
        cover = lambda x: f"/api/scene/{x}/cover"  # noqa: E731

        def first(pred) -> tuple[int, str | None]:
            n, top = 0, None
            for r in others:
                if pred(r):
                    n += 1
                    top = top or r["scene_id"]
            return n, top

        def has(pid):
            return lambda r: pid in [str(x) for x in r.get("performer_ids") or []]

        def photo(pid, top):
            return {"thumb": f"/api/performer/{pid}/photo", "fallback": cover(top) if top else None}

        names = dict(zip([str(p) for p in me.get("performer_ids") or []], me.get("performers") or []))
        for pid, name in names.items():
            n, top = first(has(pid))
            if n:
                chips.append({"kind": "performer", "value": pid, "label": name, "n": n, "side": "left", **photo(pid, top)})
        if self.__dict__.get("_perf_stats_cache") is not None:      # look-alikes only when the leaderboard is built
            seen = set(names)
            for pid in list(names)[:2]:
                try:
                    sims = self.similar_performers(pid, k=8)
                except Exception:  # noqa: BLE001
                    sims = []
                for x in sims:
                    if x["id"] in seen:
                        continue
                    n, top = first(has(x["id"]))
                    if n:
                        seen.add(x["id"])
                        chips.append({"kind": "lookalike", "value": x["id"], "label": x["name"], "n": n,
                                      "side": "left", **photo(x["id"], top)})
                    if sum(1 for c in chips if c["kind"] == "lookalike") >= 4:
                        break
        if me.get("studio"):
            n, top = first(lambda r: r.get("studio") == me["studio"])
            if n:
                chips.append({"kind": "studio", "value": me["studio"], "label": me["studio"], "n": n,
                              "side": "left", "thumb": cover(top)})
        idx = self._hl_loaded(self._model_name())
        key = idx.sid_key.get(sid) if idx is not None else None
        frame = f"/api/frame?key={key}&t={float(t or 0):g}" if key else cover(sid)
        if key:
            chips.append({"kind": "moment", "value": None, "label": "More like this moment", "n": None,
                          "side": "right", "thumb": frame})
        means = self._hl_scene_means()
        if means and sid in means:
            chips.append({"kind": "look", "value": None, "label": "Similar look & body", "n": None,
                          "side": "right", "thumb": cover(sid)})
        chips += [{**c, "side": "right"} for c in self._hl_body_chips(me)]
        try:
            concepts = [(s, n) for s, n in self.trained_concepts()] + \
                       [(c["slug"], c["name"]) for c in self.sense_concepts("motion") if c.get("trained")]
        except Exception:  # noqa: BLE001
            concepts = []
        for slug, name in concepts:
            try:
                sc = self.concept_scene_scores(slug)
            except Exception:  # noqa: BLE001
                continue
            mine = sc.get(sid, 0)
            vals = [sc[r["scene_id"]] for r in others if r["scene_id"] in sc]
            if mine < CONCEPT_MIN or not vals or mine < float(np.percentile(vals, CONCEPT_PCT)):
                continue                                          # not one of this scene's standout qualities
            best = max((r for r in others if sc.get(r["scene_id"], 0) >= CONCEPT_MIN),
                       key=lambda r: sc[r["scene_id"]], default=None)
            if best is not None:
                chips.append({"kind": "concept", "value": slug, "label": name, "n": None, "side": "right",
                              "thumb": cover(best["scene_id"])})
        tags = []
        for tag in me.get("tags") or []:
            n, top = first(lambda r, g=tag: g in (r.get("tags") or []))
            if n and n <= TAG_SHARE_MAX * max(1, len(others)):
                tags.append({"kind": "tag", "value": tag, "label": tag, "n": n, "side": "right", "thumb": cover(top)})
        chips += sorted(tags, key=lambda c: c["n"])[:6]               # the most telling first
        return {"scene_id": sid, "chips": chips}

    def _hl_body_chips(self, me: dict) -> list[dict]:
        """Her top body words (from the text-search model), cached per performer."""
        clip = None
        try:
            clip = self._clip_name()
        except Exception:  # noqa: BLE001
            return []
        if self._hl_loaded(clip) is None:
            return []
        pids = [str(p) for p in me.get("performer_ids") or []]
        if not pids:
            return []
        cache = self.__dict__.setdefault("_hl_body", {})
        pid = pids[0]
        if pid not in cache:
            try:
                terms = self.performer_fingerprint(self._scenes_of_performer(pid), top_k=40)
            except Exception:  # noqa: BLE001
                terms = []
            cache[pid] = [t for t, _ in terms if any(w in t.lower() for w in _BODY_WORDS)][:BODY_TERMS]
        return [{"kind": "body", "value": term, "label": term.removeprefix("a ").removeprefix("an "), "n": None}
                for term in cache[pid]]


def _date_key(d) -> int:
    try:
        return int(str(d or "").replace("-", "")[:8] or 0)
    except ValueError:
        return 0
