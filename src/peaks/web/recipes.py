"""Recipes: a mix of your concepts, played as a channel in Highlights.

A moment matches when, in the same frame, every "with" concept is more likely than not
and every "without" one is less likely than not. It counts as much as its weakest part,
so one strong concept can't hide a missing one. Flat scenes only, never a reject.

Pages only read what's in memory. Scoring a concept reads every frame, so it happens in
the background, one concept at a time, and the page is told it's still being worked out.
Nothing here grades anything or writes to Stash.
"""

from __future__ import annotations

import json
import random
import secrets
import threading
import time
import weakref

import numpy as np

from .cxcheckup import shown

MOST = 6                   # concepts in one recipe
MOMENTS = 6                # how many matching moments of a scene the arrow keys go through
FRAMES = 6                 # shown while you build it
NEAR = 2.0                 # a mark speaks for the frames this close to it (s)
KEPT = 12                  # finished mixes kept in memory


def _good(p: np.ndarray, on: np.ndarray, has: bool, against=None) -> np.ndarray:
    """How surely each frame is right for one part of a recipe: over a half where it counts (`on`, see
    `cxrule`), or for a part to be without, where it doesn't."""
    if has:
        return np.where(on, p, np.minimum(p, 0.5))
    return np.where(on | against, 0.0, np.maximum(1.0 - p, 0.51))


class RecipesMixin:
    # --- kept in state/recipes.json -----------------------------------------------------------

    def _rcp_path(self):
        return self._state_dir() / "recipes.json"

    def _rcp_lock(self) -> threading.RLock:
        return self.__dict__.setdefault("_rcp_lk", threading.RLock())

    def _rcp_all(self) -> dict:
        try:
            d = json.loads(self._rcp_path().read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _rcp_save(self, d: dict) -> None:
        from .. import atomic

        p = self._rcp_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(p, d, indent=1)

    @staticmethod
    def _rcp_part(part: dict, reg: dict) -> dict:
        """A concept of a recipe as it is now. An id can be used again after a delete:
        that's another concept, made at another time."""
        v = reg.get(part["slug"])
        if v is not None and v.get("created") != part.get("created"):
            v = None
        return {"slug": part["slug"], "name": (v or part).get("name") or part["slug"], "missing": v is None, "off": bool((v or {}).get("off"))}

    def _rcp_view(self, rid: str, r: dict, reg: dict) -> dict:
        out = {"id": rid, "name": r["name"], **{k: [self._rcp_part(p, reg) for p in r.get(k) or []] for k in ("with", "without")}}
        out["missing"] = [p["name"] for k in ("with", "without") for p in out[k] if p["missing"]]
        out["paused"] = [p["name"] for k in ("with", "without") for p in out[k] if p["off"]]
        return out

    def recipes(self, new: bool = True) -> list[dict]:
        """`new`: also how many new scenes match each."""
        reg, n = self._cx_reg(), self._new_counts("recipes") if new else {}
        return [{**self._rcp_view(rid, r, reg), **({"new": n.get(rid, 0)} if new else {})} for rid, r in self._rcp_all().items()]

    def _rcp_renamed(self, slug: str, name: str) -> None:
        """A concept goes by another name: keep it, to say which one is missing if it's deleted."""
        with self._rcp_lock():
            d = self._rcp_all()
            hit = [p for r in d.values() for k in ("with", "without") for p in r.get(k) or [] if p["slug"] == slug]
            for p in hit:
                p["name"] = name
            if hit:
                self._rcp_save(d)

    def _rcp_check(self, with_, without) -> tuple[list[str], list[str]]:
        w, n = list(dict.fromkeys(map(str, with_ or []))), list(dict.fromkeys(map(str, without or [])))
        reg = self._cx_reg()
        if set(w) & set(n):
            raise ValueError("a concept can't be both with and without")
        if not w:
            raise ValueError("pick at least one concept to have in it")
        if len(w) + len(n) > MOST:
            raise ValueError(f"a recipe takes up to {MOST} concepts")
        for s in w + n:
            if s not in reg:
                raise LookupError("one of its concepts isn't there any more")
            if self._cx_is_vr(s):
                raise ValueError("recipes play flat scenes, so they take Flat concepts")
        return w, n

    def recipe_save(self, name: str, with_, without=(), rid: str | None = None) -> dict:
        """A new recipe, or (`rid`) another version of one."""
        name = " ".join((name or "").split())[:60]
        if not name:
            raise ValueError("give it a name")
        w, n = self._rcp_check(with_, without)
        with self._rcp_lock():
            d, reg = self._rcp_all(), self._cx_reg()
            if rid is not None and rid not in d:
                raise LookupError("that recipe isn't there any more")
            if any(k != rid and r["name"].lower() == name.lower() for k, r in d.items()):
                raise ValueError(f"you already have a recipe called “{name}”")
            rid = rid or secrets.token_hex(4)
            part = lambda s: {"slug": s, "name": reg[s].get("name", s), "created": reg[s].get("created")}  # noqa: E731
            d[rid] = {"name": name, "with": [part(s) for s in w], "without": [part(s) for s in n],
                      "created": (d.get(rid) or {}).get("created") or time.time()}
            self._rcp_save(d)
        self._rcp_warm(w + n)
        return self._rcp_view(rid, d[rid], reg)

    def recipe_delete(self, rid: str) -> dict:
        with self._rcp_lock():
            d = self._rcp_all()
            if rid not in d:
                raise LookupError("that recipe isn't there any more")
            r = d.pop(rid)
            self._rcp_save(d)
        return self._rcp_view(rid, r, self._cx_reg())

    # --- the concepts' scores: from memory, or made in the background ----------------------------

    def _rcp_probs(self, slug: str):
        """A concept's score for every frame when it's in memory or kept on disk, else None (never worked out here)."""
        idx = self._hl_loaded(self._model_name())
        hit = (self.__dict__.get("_cx_cache") or {}).get(slug)
        if idx is None:
            return None
        if hit is None or hit[0][0] != getattr(idx, "gen", id(idx)) or len(hit[1]) != idx.size:
            return self._cx_kept_probs(slug, idx)
        return hit[1]

    def _rcp_warm(self, slugs) -> None:
        """Score these concepts behind the scenes, one after another."""
        if self._hl_loaded(self._model_name()) is None:
            return
        with self._rcp_lock():
            want = self.__dict__.setdefault("_rcp_want", [])
            want += [s for s in slugs if s not in want and self._rcp_probs(s) is None]
            if not want or self.__dict__.get("_rcp_busy"):
                return
            self._rcp_busy = True

        def run():
            while True:
                with self._rcp_lock():
                    if not want:
                        self._rcp_busy = False
                        return
                    slug = want[0]
                try:
                    if self._hl_loaded(self._model_name()) is not None:        # (never the one to load it)
                        self._cx_frame_probs(slug)
                except Exception:  # noqa: BLE001 — asked for again by the next look
                    pass
                with self._rcp_lock():
                    want.remove(slug)
        threading.Thread(target=run, daemon=True, name="peaks-recipes").start()

    # --- what matches ------------------------------------------------------------------------------

    def _rcp_allowed(self, idx) -> np.ndarray:
        """For every frame: is it from a flat scene you still have and didn't reject?"""
        hidden = self.hidden_scene_ids()
        ok = {str(r["scene_id"]) for r in self._catalogue_all() if not r.get("vr") and r.get("tier") != "rejected"} - {str(x) for x in hidden}
        m = np.zeros(idx.size, bool)
        for key, (a, b) in idx._key_rows.items():
            if str((idx.key_meta.get(key) or {}).get("scene_id")) in ok:
                m[a:b] = True
        return m

    @staticmethod
    def _rcp_marked(idx, store, slug: str, label: int) -> np.ndarray:
        """For every frame: did you answer `label` for it, or for one right beside it?"""
        out = np.zeros(idx.size, bool)
        for lab in store.for_profile(slug):
            if int(lab.label) == label and lab.key in idx._key_rows:
                a, b = idx._key_rows[lab.key]
                out[a:b] |= np.abs(np.asarray(idx.times[a:b], np.float64) - float(lab.time)) <= NEAR
        return out

    def _rcp_match(self, with_: list[str], without: list[str]) -> dict | None:
        """{"scenes": [(scene_id, key, score, [times, strongest first])…] best first, "moments", "parts"},
        or None while a concept is still being scored (it's started) or the frames aren't loaded."""
        slugs = [*with_, *without]
        idx = self._hl_loaded(self._model_name())
        probs = [self._rcp_probs(s) for s in slugs]
        if idx is None or any(p is None for p in probs):
            self._rcp_warm(slugs)
            return None
        try:
            marks = self._cx_labels_path().stat().st_mtime_ns
        except OSError:
            marks = 0
        rows_all, reg = self._catalogue_all(), self._cx_reg()
        store = self._cx_store()
        strict = [self._cx_rule_sig(s, store, reg) for s in slugs]
        key = (tuple(with_), tuple(without), getattr(idx, "gen", id(idx)), marks, id(rows_all), len(rows_all),
               tuple(strict), self.__dict__.get("_cat_ver", 0), self.__dict__.get("_cat_edit_seq", 0), len(self.hidden_scene_ids()))
        kept = self.__dict__.setdefault("_rcp_kept", {})
        hit = kept.get(key)
        if hit is not None and all(r() is p for r, p in zip(hit[0], probs)):
            return hit[1]
        allowed = self._rcp_allowed(idx)
        spans = np.array(sorted(idx._key_rows.values()) or [(0, 0)], np.int64)
        keys = sorted(idx._key_rows, key=lambda k: idx._key_rows[k])
        weakest, parts = np.ones(idx.size, np.float32), []
        for i, (slug, p) in enumerate(zip(slugs, probs)):
            has, on = i < len(with_), np.zeros(idx.size, bool)
            on[self._cx_rows(slug, idx, p, allowed & ~self._rcp_marked(idx, store, slug, 0), aside=self._cl_rows(idx, self._cl_aside(slug, store)))] = True
            against = None if has else self._rcp_marked(idx, store, slug, 1)       # (your own yes comes before its guess)
            np.minimum(weakest, _good(shown(p, self._cx_strict(slug, reg)), on, has, against), out=weakest)
            shows = np.flatnonzero((on if has else on | against) & allowed)
            parts.append({"slug": slug, "with": has,
                          "scenes": int(len(np.unique(np.searchsorted(spans[:, 0], shows, "right")))) if len(shows) else 0})
        rows = np.flatnonzero((weakest > 0.5) & allowed)
        rows, _, scene = self._cx_apart(idx, rows, weakest, MOMENTS)
        by: dict[int, list] = {}
        for r, s in zip(rows.tolist(), scene.tolist()):          # each scene's strongest comes first
            by.setdefault(s, []).append(r)
        scenes = [(str((idx.key_meta.get(keys[s]) or {}).get("scene_id")), keys[s], float(weakest[rs[0]]),
                   [round(float(idx.times[r]), 2) for r in rs]) for s, rs in by.items()]
        scenes.sort(key=lambda x: -x[2])
        out = {"scenes": scenes, "moments": len(rows), "parts": parts}
        while len(kept) >= KEPT:
            kept.pop(next(iter(kept)), None)
        kept[key] = ([weakref.ref(p) for p in probs], out)
        return out

    def _rcp_untaught(self, slugs) -> list[str]:
        reg = self._cx_reg()
        return [reg[s].get("name", s) for s in slugs if self._cx_probe(s) is None]

    def _rcp_off(self, slugs) -> list[str]:
        reg, off = self._cx_reg(), self._cx_off()
        return [reg[s].get("name", s) for s in slugs if s in off]

    @staticmethod
    def _rcp_paused(names: list[str]) -> str:
        """Without a part it would be another recipe, so it waits."""
        return f"Paused: “{'”, “'.join(names)}” {'are' if len(names) > 1 else 'is'} off"

    def recipe_preview(self, with_, without=()) -> dict:
        """What this mix would play: how much, six of its best frames, and each part on its own."""
        w, n = self._rcp_check(with_, without)
        reg = self._cx_reg()
        if off := self._rcp_off(w + n):
            return {"pending": False, "paused": off, "untaught": [], "scenes": 0, "moments": 0, "parts": [], "frames": []}
        if bare := self._rcp_untaught(w + n):
            return {"pending": False, "untaught": bare, "scenes": 0, "moments": 0, "parts": [], "frames": []}
        m = self._rcp_match(w, n)
        if m is None:
            return {"pending": True, "loading": self._hl_loaded(self._model_name()) is None}
        titles = {str(r["scene_id"]): r.get("title") or "" for r in self._catalogue_all()} if m["scenes"] else {}
        return {"pending": False, "untaught": [], "scenes": len(m["scenes"]), "moments": m["moments"],
                "parts": [{**p, "name": reg[p["slug"]].get("name", p["slug"])} for p in m["parts"]],
                "frames": [{"scene_id": s, "t": ts[0], "score": round(p, 3), "title": titles.get(s, ""),
                            "thumb": f"/api/frame?key={k}&t={ts[0]:g}"} for s, k, p, ts in m["scenes"][:FRAMES]]}

    def recipe_board(self, rid: str | None = None, with_=(), without=(), top_k: int = 20000, per_scene: int = 3) -> dict:
        """A recipe (or a mix that isn't saved) as megaboard moments: {"name", "hits", "found"},
        every scene's best before anyone's second. "pending" while a concept is being scored."""
        from ..search import Hit

        if rid is not None:
            r = self._rcp_all().get(rid)
            if r is None:
                raise LookupError("that recipe isn't there any more")
            view = self._rcp_view(rid, r, self._cx_reg())
            if view["missing"]:
                raise LookupError(f"“{'”, “'.join(view['missing'])}” was deleted: edit the recipe in Highlights to play it")
            name, w, n = view["name"], *([p["slug"] for p in view[k]] for k in ("with", "without"))
        else:
            w, n = self._rcp_check(with_, without)
            reg = self._cx_reg()
            name = " + ".join(reg[s].get("name", s) for s in w)
        if off := self._rcp_off(w + n):
            raise LookupError(self._rcp_paused(off) + ". Turn it back on in Concepts to play it")
        if bare := self._rcp_untaught(w + n):
            raise LookupError(f"teach “{'”, “'.join(bare)}” first: mark a few yes and no")
        m = self._rcp_match(w, n)
        if m is None:
            return {"name": name, "pending": True, "loading": self._hl_loaded(self._model_name()) is None}
        hits = [Hit(scene_id=s, key=k, time=ts[i], score=p) for i in range(max(1, per_scene)) for s, k, p, ts in m["scenes"] if i < len(ts)]
        return {"name": name, "pending": False, "hits": hits[:top_k], "found": {"moments": len(hits), "scenes": len(m["scenes"])}}

    def recipe_play(self, rid: str, seed: int | None = None) -> dict:
        """The recipe as a Highlights list: every scene that matches, once, dealt fresh each time with the
        strongest more likely early. A scene starts at its best match; `hl_at` are its matching moments."""
        r = self._rcp_all().get(rid)
        if r is None:
            raise LookupError("that recipe isn't there any more")
        view = self._rcp_view(rid, r, self._cx_reg())
        out = {"items": [], "total": 0, "source": "recipe", "recipe": view, "pending": False}
        w, n = ([p["slug"] for p in view[k]] for k in ("with", "without"))
        if view["missing"]:
            return {**out, "note": f"“{'”, “'.join(view['missing'])}” was deleted. Edit the recipe to play it."}
        if view["paused"]:
            return {**out, "note": self._rcp_paused(view["paused"]) + ". Turn it back on in Concepts, or edit the recipe."}
        if bare := self._rcp_untaught(w + n):
            return {**out, "note": f"Teach “{'”, “'.join(bare)}” first: mark a few yes and no."}
        m = self._rcp_match(w, n)
        if m is None:
            return {**out, "pending": True, "note": "Peaks is still loading your library's frames…"
                    if self._hl_loaded(self._model_name()) is None else "Working it out…"}
        rng, many = random.Random(seed if seed is not None else time.time_ns()), max(1, len(m["scenes"]))
        deal = sorted(((rng.random() ** (1.0 / (1.0 - 0.8 * k / many)), x) for k, x in enumerate(m["scenes"])),
                      key=lambda kx: -kx[0])
        by = {str(x["scene_id"]): x for x in self._catalogue_all()}
        at = {x[0]: x[3] for _, x in deal if x[0] in by}
        items = self._hl_items([by[s] for s in at], {s: ts[0] for s, ts in at.items()})
        for x in items:
            x["hl_at"] = sorted(at[x["scene_id"]])
        if not items:
            out["note"] = "Nothing matches it yet. Edit it, or teach its concepts some more."
        return {**out, "items": items, "total": len(items), "moments": m["moments"]}
