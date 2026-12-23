"""Highlights: watch only your top-graded flat scenes, big, and pivot from what's
on screen — her, look-alikes, the studio, a similar look or body, the moment
you're watching, your concepts, a tag.

Everything here is read-only: it lists and ranks scenes you already graded; it
never grades, and it never builds the index inside a request — a pivot whose
data isn't in memory yet simply isn't offered.

Fast and slow: the quick pivots (her, look-alikes, studio, tags, this moment,
similar look) come at once; the slow ones (your concepts, her body words) are
worked out in the background (`highlights_warm`) and kept on disk with the
index they were made from, so a restart or a first visit doesn't redo them.
Each scene's finished pivot list is kept too, until the pool or the index
changes.

The pool is flat scenes (no VR) in the tiers you pick: Légendaire,
Exceptionnelle, or both. Pivots stay inside the pool.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time

import numpy as np

POOL_TIERS = ("legendaire", "exceptionnelle")
RANK_TOP = 40              # a "similar" pivot keeps its closest scenes, not the whole pool reordered
FULL_FIRST = 200           # the whole list comes as ids; only these first come with their details —
STRIP_FIRST = 60           # the page fetches the rest in batches as you get near them (no cap on the pool)
ITEMS_BATCH = 200
TAG_SHARE_MAX = 0.4        # a tag on most of the pool says nothing about this scene
CONCEPT_PCT = 80           # this scene must be in the concept's top fifth of the pool
BODY_TERMS = 4
HER_BEST = 60              # "her best moments": this many of her top moments across her scenes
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

    def _hl_pool_rows(self, tiers: str | None, vr: bool = False) -> list[dict]:
        want = self._hl_tiers(tiers)
        return [r for r in self._catalogue_all() if r.get("tier") in want and bool(r.get("vr")) == vr]

    def _hl_items(self, rows: list[dict], starts: dict | None = None) -> list[dict]:
        """Rows as the player wants them: the catalogue row, its stream, its best
        moments (the ticks ←/→ jump between) and, for a pivot, where to start."""
        try:          # the rest: the player asks for a scene's picks when it gets there
            moments = self._scene_moment_strips([r["scene_id"] for r in rows[:STRIP_FIRST]])
        except Exception:  # noqa: BLE001 — no index: the player finds its own
            moments = {}
        out = []
        for k, r in enumerate(rows):
            sid = r["scene_id"]
            start = (starts or {}).get(sid)
            if k >= FULL_FIRST:                   # just where it is in the list: details on the way
                out.append({"scene_id": sid, "hl_start": start, "stub": True})
                continue
            out.append({**r, "moments": moments.get(sid, []), "stream": self.stream_url(sid, start=0), "hl_start": start})
        return out

    def highlights_details(self, ids: list[str]) -> dict:
        """The details of these scenes (the page's next batch), in the order asked."""
        by = {r["scene_id"]: r for r in self._catalogue_all()}
        rows = [by[str(i)] for i in ids[:ITEMS_BATCH] if str(i) in by]
        return {"items": self._hl_items(rows)}

    def highlights(self, tiers: str | None = None, shuffle: bool = False, seed: int | None = None,
                   order: str = "mixed") -> dict:
        """The pool, in `order`: "mixed" (default — a new deal each time, your best
        scenes more likely early), "best" (best moment first, always the same) or
        "random". `shuffle` is the old name for "random"."""
        import random

        rows = self._hl_pool_rows(tiers)
        order = "random" if shuffle else (order if order in ("mixed", "best", "random") else "mixed")
        rng = random.Random(seed if seed is not None else time.time_ns())
        try:
            sig = self._scene_signals_soon(self._catalogue_all())
        except Exception:  # noqa: BLE001
            sig = {}
        best = sorted(rows, key=lambda r: (-((sig.get(r["scene_id"]) or {}).get("best") or 0.0),
                                           -_date_key(r.get("date"))))
        if order == "best":
            rows = best
        elif order == "random":
            rows = rows[:]
            rng.shuffle(rows)
        else:      # weighted shuffle: the top of "best" weighs 1, the bottom 0.2 (u ** (1 / w), highest first)
            n = max(1, len(best))
            keys = [rng.random() ** (1.0 / (1.0 - 0.8 * k / n)) for k in range(len(best))]
            rows = [r for _, r in sorted(zip(keys, best), key=lambda kr: -kr[0])]
        return {"items": self._hl_items(rows), "total": len(rows), "tiers": list(self._hl_tiers(tiers)), "order": order}

    def highlights_radio(self, exclude=(), count: int = 30, profile: str | None = None) -> dict:
        """Radio, as a Highlights list: your taste across the whole library (graded or not),
        a fresh rank-weighted deal each time, each scene starting at the moment that matched.
        `exclude`: scenes already played, so the stream never repeats itself. Only from the
        index already in memory — a page never loads it."""
        if self._hl_loaded(self._model_name()) is None:
            return {"items": [], "total": 0, "source": "radio",
                    "note": "Radio needs the scene index in memory — it's still loading, try again shortly"}
        r = self.recommend(top_k=max(1, min(int(count), 60)), exclude={str(x) for x in exclude},
                           shuffle=True, profile=profile)
        by = {row["scene_id"]: row for row in self._catalogue_all()}
        rows, starts = [], {}
        for h in r.get("hits") or []:
            sid = str(h.scene_id or "")
            if sid in by and sid not in starts and not by[sid].get("vr"):
                rows.append(by[sid])
                starts[sid] = round(float(h.time or 0.0), 2)
        out = {"items": self._hl_items(rows, starts), "total": len(rows), "source": "radio"}
        if not rows:
            out["note"] = ("No taste yet — 👍 or save (⚑) a few moments first" if not r.get("sources")
                           else "You've heard everything for now — starting over")
        return out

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

    # --- what's kept on disk: concept scores, body words, finished pivot lists ---------------

    def _hl_cache_path(self):
        return self._state_dir() / "highlights_cache.json"

    def _hl_disk(self) -> dict:
        d = self.__dict__.get("_hl_disk_d")
        if d is None:
            try:
                d = json.loads(self._hl_cache_path().read_text())
            except (OSError, ValueError):
                d = {}
            d.setdefault("concepts", {}); d.setdefault("body", {}); d.setdefault("facets", {})
            self._hl_disk_d = d
        return d

    def _hl_save(self) -> None:
        from .. import atomic

        with self.__dict__.setdefault("_hl_save_lk", threading.Lock()):
            atomic.write_json(self._hl_cache_path(), self._hl_disk())

    @staticmethod
    def _hl_hash(*parts) -> str:
        h = hashlib.sha1()
        for p in parts:
            h.update(p.tobytes() if isinstance(p, np.ndarray) else repr(p).encode())
        return h.hexdigest()[:16]

    def _hl_index_sig(self, model: str) -> str | None:
        idx = self._hl_loaded(model)
        return None if idx is None else self._hl_hash(model, idx.size, len(idx._key_rows))

    def _hl_concept_sig(self, slug: str) -> str | None:
        """What a concept's scene scores were made from: its trained probe and the
        frames (or the sound/motion bank) it scored. None = can't be scored now."""
        try:
            if slug.split(":", 1)[0] in ("sound", "motion"):
                probe = self._se_concept_probe(slug)
                v = self._se_reg().get(slug) or {}
                bank = self._se_bank(v.get("sense")) if probe is not None and v else None
                return None if bank is None else self._hl_hash(slug, probe[0], probe[1], len(bank[1]))
            probe = self._cx_probe(slug)
            isig = self._hl_index_sig(self._model_name())
            if probe is None or isig is None:
                return None
            more = self._cx_more(slug)                    # it goes by both picture models: both must be loaded
            if more is None:
                return self._hl_hash(slug, probe[0], probe[1], isig)
            csig = None if self._cx_clip() is None else self._hl_index_sig(self._clip_name())
            return None if csig is None else self._hl_hash(slug, more["ws"], more["wd"], more["b"], isig, csig)
        except Exception:  # noqa: BLE001
            return None

    def _hl_concept_scores(self, slug: str, compute: bool = False) -> dict | None:
        """A concept's scene scores from disk when they still match; else computed
        (in the background warm only) and kept."""
        disk = self._hl_disk()["concepts"].get(slug)
        sig = self._hl_concept_sig(slug) if (disk is None or compute) else None
        if disk is not None and (not compute or disk.get("sig") == sig):
            return disk["scores"]
        if not compute or sig is None:
            return None
        scores = self.concept_scene_scores(slug)
        self._hl_disk()["concepts"][slug] = {"sig": sig, "scores": scores, "at": time.time()}
        return scores

    def _hl_concept_starts(self, slug: str, sids: list[str]) -> dict[str, float]:
        """Where each scene shows a visual concept most — so the pivot opens there."""
        probe = None if slug.split(":", 1)[0] in ("sound", "motion") else self._cx_probe(slug)
        model = self._model_name()
        if probe is None or not sids or self._hl_loaded(model) is None:
            return {}
        try:
            more = self._cx_more(slug)
            if more is not None:
                idx, hit = self._hl_loaded(model), (self.__dict__.get("_cx_cache") or {}).get(slug)
                if hit is not None and len(hit[1]) == idx.size:             # scored already: its strongest frame
                    out = {}
                    for s in sids:
                        a, b = idx._key_rows.get(idx.sid_key.get(str(s)), (0, 0))
                        if b > a:
                            out[s] = round(float(idx.times[a + int(np.argmax(hit[1][a:b]))]), 2)
                    return out
                if self._cx_clip(load=False) is not None:
                    return self._hl_rank(self._clip_name(), more["wd"], sids, len(sids))[1]
            return self._hl_rank(model, probe[0], sids, len(sids))[1]
        except Exception:  # noqa: BLE001 — the scene's best moment stands in
            return {}

    def _hl_concepts(self) -> list[tuple[str, str]]:
        try:
            return list(self.trained_concepts(vr=False)) + \
                [(c["slug"], c["name"]) for c in self.sense_concepts("motion") if c.get("trained")]
        except Exception:  # noqa: BLE001
            return []

    def _hl_body_terms(self, pid: str, compute: bool = False) -> list[str] | None:
        disk = self._hl_disk()["body"]
        if pid in disk:
            return disk[pid]
        if not compute:
            return None
        clip = self._clip_name()
        if self._hl_loaded(clip) is None:
            return None
        try:
            terms = self.performer_fingerprint(self._scenes_of_performer(pid), top_k=40)
        except Exception:  # noqa: BLE001
            return None
        disk[pid] = [t for t, _ in terms if any(w in t.lower() for w in _BODY_WORDS)][:BODY_TERMS]
        return disk[pid]

    def highlights_warm(self, wait: bool = False) -> dict:
        """Work out the slow pivots behind the scenes — every concept's scene scores,
        then the pool's performers' body words — saving as it goes. Only from what's
        already in memory: it never loads an index. One at a time."""
        lk = self.__dict__.setdefault("_hl_warm_lk", threading.Lock())
        if not lk.acquire(blocking=False):
            return {"started": False}

        def run():
            done = {"concepts": 0, "body": 0}
            try:
                if self._hl_loaded(self._model_name()) is not None:
                    self.concepts_split()                # VR marks to their own side, then
                    self.concepts_relearn()              # those taught before they could see colour
                for m in (self._model_name(), self._clip_name_safe()):   # the quick search, before the rest
                    if m and self._hl_loaded(m) is not None and self._hl_sketch(m, build=False) is None:
                        self._hl_sketch_build(m, wait=True)
                skip = set()
                for slug, _ in self._hl_concepts():
                    sig = self._hl_concept_sig(slug)
                    if sig is None:
                        skip.add(slug)                  # its index / bank isn't in memory: not now
                        continue
                    disk = self._hl_disk()["concepts"].get(slug)
                    if disk is not None and disk.get("sig") == sig:
                        continue
                    if self._hl_concept_scores(slug, compute=True) is not None:
                        done["concepts"] += 1
                        self._hl_save()
                self._hl_unscorable = skip
                try:
                    clip_ready = self._hl_loaded(self._clip_name()) is not None
                except Exception:  # noqa: BLE001
                    clip_ready = False
                if clip_ready:
                    pids: dict[str, int] = {}
                    for r in self._hl_pool_rows(None):
                        for p in r.get("performer_ids") or []:
                            pids[str(p)] = pids.get(str(p), 0) + 1
                    for k, pid in enumerate(sorted(pids, key=lambda x: -pids[x])):
                        if pid in self._hl_disk()["body"]:
                            continue
                        if self._hl_body_terms(pid, compute=True) is not None:
                            done["body"] += 1
                        if done["body"] and done["body"] % 50 == 0:
                            self._hl_save()
                    if done["body"]:
                        self._hl_save()
                self.highlights_flush()
                self.checkups_run()                      # marks to look over, and concepts that are the same thing
                self.arrivals_run()                      # new scenes that match your concepts and recipes
                self.findings_run()                      # what makes a Légendaire, when that changed
            except Exception:  # noqa: BLE001 — the next warm carries on
                pass
            finally:
                lk.release()
            return done

        if wait:
            return {"started": True, **run()}
        threading.Thread(target=run, daemon=True, name="peaks-highlights-warm").start()
        return {"started": True}

    # --- the quick-search sketch (peaks.sketch): built behind, kept beside the index ----------

    def _hl_sketch_paths(self, model: str):
        from .. import index_snapshot as snap
        from ..cache import EmbeddingCache

        d = snap.snap_dir(EmbeddingCache(self.cfg.embedding.cache_dir), model)
        return d, d / "manifest.json"

    def _hl_sketch(self, model: str, build: bool = True):
        """The sketch for the loaded `model` index when it matches it — from memory,
        else from disk; otherwise None (and, with `build`, it's made in the background)."""
        from .. import sketch as sk

        idx = self._hl_loaded(model)
        if idx is None:
            return None
        d, man = self._hl_sketch_paths(model)
        sig = sk.index_sig(idx, model, man)
        mem = self.__dict__.setdefault("_hl_sketches", {})
        got = mem.get(model)
        if got is not None and got.sig == sig:
            return got
        got = sk.Sketch.load(d / f"sketch-{sig}.npz", sig)
        if got is not None:
            mem[model] = got
            return got
        if build:
            self._hl_sketch_build(model)
        return None

    def _hl_sketch_build(self, model: str, wait: bool = False):
        from .. import sketch as sk

        lk = self.__dict__.setdefault("_hl_sketch_lk", threading.Lock())
        if not lk.acquire(blocking=wait):               # one build at a time (waiting: for that one)
            return None

        def run():
            try:
                idx = self._hl_loaded(model)
                if idx is None:
                    return None
                d, man = self._hl_sketch_paths(model)
                sig = sk.index_sig(idx, model, man)
                have = self.__dict__.get("_hl_sketches", {}).get(model)
                if have is not None and have.sig == sig:
                    return have                         # the build we waited for made it
                got = sk.Sketch.build(idx, sig, stop=lambda: self._hl_loaded(model) is not idx)
                if got is None:
                    return None
                self.__dict__.setdefault("_hl_sketches", {})[model] = got
                try:
                    for old in d.glob("sketch-*.npz"):
                        old.unlink(missing_ok=True)
                    got.save(d / f"sketch-{sig}.npz")
                except OSError:
                    pass
                return got
            except Exception:  # noqa: BLE001 — the exact search stands in
                return None
            finally:
                lk.release()
        if wait:
            return run()
        threading.Thread(target=run, daemon=True, name="peaks-sketch").start()
        return None

    def _hl_rank(self, model: str, v, sids: list[str], top: int) -> tuple[list[str], dict]:
        """The best moment of each scene in `sids` for vector `v`, best first: the sketch
        when it's ready (milliseconds), else the exact pass over every frame."""
        sk = self._hl_sketch(model)
        if sk is not None:
            got = sk.best_per_scene(self._hl_loaded(model), v, sids, top=top)
            return [s for s, _, _ in got], {s: round(t, 2) for s, _, t in got}
        hits = self._ranked_moments_for_scenes(sids, v, per_scene=1, model=model)[:top]
        return [h.scene_id for h in hits], {h.scene_id: round(h.time, 2) for h in hits}

    def _clip_name_safe(self) -> str | None:
        try:
            return self._clip_name()
        except Exception:  # noqa: BLE001
            return None

    def highlights_forget(self) -> None:
        """The index changed (new embeds): finished pivot lists are re-made as asked."""
        d = self._hl_disk()
        d["facets"] = {}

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
        elif kind == "her_best":                 # her top moments, one after another, across her scenes
            if self._hl_loaded(self._model_name()) is None:
                raise LookupError("her moments aren't ready yet — Peaks is still loading your library's frames")
            mine = [r["scene_id"] for r in pool if str(value) in [str(p) for p in r.get("performer_ids") or []]]
            res = self.performer_best(performer_id=str(value), count=HER_BEST * 3, per_scene=3)
            items = [{**by[h.scene_id], "hl_start": round(h.time, 2)} for h in res["hits"] if h.scene_id in set(mine)][:HER_BEST]
            if not items:
                raise LookupError("her moments aren't ready yet — her scenes need embedding first")
            return {"items": self._hl_moment_items(items), "total": len(items), "kind": kind, "value": value}
        elif kind == "studio":
            rows = [r for r in pool if (r.get("studio") or "") == value]
        elif kind == "tag":
            rows = [r for r in pool if value in (r.get("tags") or [])]
        elif kind == "concept":          # the pool's strongest for it, not everything that clears a bar
            scores = self._hl_concept_scores(value or "")
            if scores is None:
                raise LookupError("that concept is still being worked out — try again in a moment")
            rows = sorted((r for r in pool if scores.get(r["scene_id"], 0) >= self._cx_cut(value or "") and r["scene_id"] != sid),
                          key=lambda r: -scores[r["scene_id"]])[:RANK_TOP]
            starts = self._hl_concept_starts(value or "", [r["scene_id"] for r in rows])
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
            ids, starts = self._hl_rank(model, v, [s for s in by if s != sid], RANK_TOP)
            rows = [by[s] for s in ids if s in by]
        elif kind == "body":
            clip = self._clip_name()
            if self._hl_loaded(clip) is None:
                raise LookupError("body words need the text-search model loaded")
            q = self._clip_query_vector(value or "")
            ids, starts = self._hl_rank(clip, q, list(by), RANK_TOP)
            rows = [by[s] for s in ids if s in by]
        else:
            raise ValueError(f"no pivot called {kind!r}")
        rows = [r for r in rows if r["scene_id"] != sid]              # somewhere new — not the one on screen
        return {"items": self._hl_items(rows, starts), "total": len(rows), "kind": kind, "value": value}

    def _hl_moment_items(self, items: list[dict]) -> list[dict]:
        """A list of moments (a scene can come back with another moment)."""
        return [{**x, "moments": [], "stream": self.stream_url(x["scene_id"], start=0)} for x in items]

    # --- the pivots for what's on screen -----------------------------------------------------

    def _hl_pool_sig(self, pool: list[dict]) -> str:
        return self._hl_hash(sorted((r["scene_id"], r.get("tier"), r.get("studio"), tuple(r.get("performer_ids") or ()),
                                     tuple(r.get("tags") or ())) for r in pool),
                             self._hl_index_sig(self._model_name()))

    def _hl_pool_sig_memo(self, rows: list[dict], pool: list[dict], tiers: str | None) -> str:
        """The pool's signature, worked out once per catalogue version (it sorts and
        hashes the whole pool: too much to redo for every scene you move to)."""
        ck = (id(rows), len(rows), self.__dict__.get("_cat_ver", 0), self._hl_tiers(tiers),
              self._hl_index_sig(self._model_name()))
        hit = self.__dict__.get("_hl_psig_memo")
        if hit is not None and hit[0] == ck:
            return hit[1]
        sig = self._hl_pool_sig(pool)
        self._hl_psig_memo = (ck, sig)
        return sig

    def highlights_facets(self, scene_id: str, t: float | None = None, tiers: str | None = None,
                          part: str = "all") -> dict:
        """Pivots worth offering for this scene, each with a picture (her photo, a
        frame, else the cover of the first scene it leads to) and, where it leads to
        one scene first, a `preview` to play on hover. `side`: "left" (the people),
        "right" (the rest). `part`: "quick" (at once), "slow" (concepts and body
        words — `pending` while the background warm works them out) or "all"."""
        sid = str(scene_id)
        rows = self._catalogue_all()
        me = next((r for r in rows if r["scene_id"] == sid), None)
        if me is None:
            raise LookupError(f"scene {sid} isn't in your library")
        pool = self._hl_pool_rows(tiers)
        out: dict = {"scene_id": sid, "chips": [], "pending": False}
        if part in ("quick", "all"):
            psig = self._hl_pool_sig_memo(rows, pool, tiers)
            fc = self._hl_disk()["facets"]
            key = f"{','.join(self._hl_tiers(tiers))}:{sid}"
            hit = fc.get(key)
            if hit and hit.get("sig") == psig:
                out["chips"] += hit["chips"]
            else:
                chips = self._hl_quick_chips(me, pool, t)
                fc[key] = {"sig": psig, "chips": chips}
                if len(fc) > 20000:
                    for k in list(fc)[: len(fc) - 20000]:
                        fc.pop(k, None)
                self.__dict__["_hl_facets_dirty"] = self.__dict__.get("_hl_facets_dirty", 0) + 1
                out["chips"] += chips
        if part in ("slow", "all"):
            chips, pending = self._hl_slow_chips(me, pool)
            out["chips"] += chips
            out["pending"] = pending
            if pending:
                self.highlights_warm()
        return out

    def highlights_flush(self) -> None:
        """Keep the finished pivot lists on disk (called from the background, not a page)."""
        if self.__dict__.get("_hl_facets_dirty"):
            self._hl_facets_dirty = 0
            self._hl_save()

    def _hl_quick_chips(self, me: dict, pool: list[dict], t: float | None) -> list[dict]:
        sid = me["scene_id"]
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

        def lead(top):
            return {"preview": self.stream_url(top, start=0), "preview_sid": top} if top else {}

        def photo(pid, top):
            return {"thumb": f"/api/performer/{pid}/photo", "fallback": cover(top) if top else None, **lead(top)}

        names = dict(zip([str(p) for p in me.get("performer_ids") or []], me.get("performers") or []))
        for pid, name in names.items():
            n, top = first(has(pid))
            if n:
                chips.append({"kind": "performer", "value": pid, "label": name, "n": n, "side": "left", **photo(pid, top)})
            if n >= 2:
                chips.append({"kind": "her_best", "value": pid, "label": f"{name}'s best moments", "n": None,
                              "side": "left", "thumb": cover(top)})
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
                              "side": "left", "thumb": cover(top), **lead(top)})
        idx = self._hl_loaded(self._model_name())
        key = idx.sid_key.get(sid) if idx is not None else None
        if key:
            a, b = idx._key_rows.get(key, (0, 0))
            ts = idx.times[a:b]
            step = float(np.median(np.diff(ts))) if len(ts) > 1 else 2.0
            chips.append({"kind": "moment", "value": None, "label": "More like this moment", "n": None,
                          "side": "right", "thumb": f"/api/frame?key={key}&t={float(t or 0):g}",
                          # the scene's sampled frames: the page snaps the playhead to one (what the search uses)
                          "frame_key": key, "t0": round(float(ts[0]), 3) if len(ts) else 0.0, "step": round(step, 3)})
        means = self._hl_scene_means()
        if means and sid in means:
            chips.append({"kind": "look", "value": None, "label": "Similar look & body", "n": None,
                          "side": "right", "thumb": cover(sid)})
        tags = []
        for tag in me.get("tags") or []:
            n, top = first(lambda r, g=tag: g in (r.get("tags") or []))
            if n and n <= TAG_SHARE_MAX * max(1, len(others)):
                tags.append({"kind": "tag", "value": tag, "label": tag, "n": n, "side": "right",
                             "thumb": cover(top), **lead(top)})
        chips += sorted(tags, key=lambda c: c["n"])[:6]               # the most telling first
        return chips

    def _hl_slow_chips(self, me: dict, pool: list[dict]) -> tuple[list[dict], bool]:
        """Concepts and body words from what's kept — `pending` when some aren't worked out yet."""
        sid = me["scene_id"]
        others = [r for r in pool if r["scene_id"] != sid]
        chips: list[dict] = []
        pending = False
        pids = [str(p) for p in me.get("performer_ids") or []]
        if pids:
            terms = self._hl_body_terms(pids[0])
            if terms is None:
                try:
                    pending = pending or self._hl_loaded(self._clip_name()) is not None
                except Exception:  # noqa: BLE001
                    pass
            for term in terms or []:
                chips.append({"kind": "body", "value": term, "n": None, "side": "right",
                              "label": term.removeprefix("a ").removeprefix("an ")})
        for slug, name in self._hl_concepts():
            sc = self._hl_concept_scores(slug)
            if sc is None:          # not worked out yet — unless the warm found it can't be scored now
                pending = pending or slug not in self.__dict__.get("_hl_unscorable", set())
                continue
            mine, cut = sc.get(sid, 0), self._cx_cut(slug)
            vals = [sc[r["scene_id"]] for r in others if r["scene_id"] in sc]
            if mine < cut or not vals or mine < float(np.percentile(vals, CONCEPT_PCT)):
                continue                                          # not one of this scene's standout qualities
            best = max((r for r in others if sc.get(r["scene_id"], 0) >= cut),
                       key=lambda r: sc[r["scene_id"]], default=None)
            if best is not None:
                chips.append({"kind": "concept", "value": slug, "label": name, "n": None, "side": "right",
                              "thumb": f"/api/scene/{best['scene_id']}/cover",
                              "preview": self.stream_url(best["scene_id"], start=0), "preview_sid": best["scene_id"]})
        return chips, pending


def _date_key(d) -> int:
    try:
        return int(str(d or "").replace("-", "")[:8] or 0)
    except ValueError:
        return 0
