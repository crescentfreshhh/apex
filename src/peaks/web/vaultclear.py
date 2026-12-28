"""Deleting the scenes you turned down for the vault: the list to look through, and what's kept of them.

Only you delete, and only what you were shown: `vault_out` lists the scenes you said no to (blind, as in
the vault: no grade, rating, O-count, tag, score or path), `vault_out_delete` checks each again right
before it goes. What Peaks learned from a scene is kept first; when that can't be saved, it stays:
  - its grade, with what the grade model needs    `graded_memory` (models/grade_memory-*.npz) and models/graded_frames
  - the frames behind your thumbs, your saves and its best moments    models/taste_kept/<model>/<file>.npz
  - the frames your concepts learned from         `concept_frames_before_delete`
  - its measures for the vault's scores and %     store: vault_gone

In the store:
  vault_keep   scene → when you said to keep it
  vault_gone   scene → {"fp", "performer_ids", "performers", "men", "tier", "duration", "at", "raw": what it's scored by, or None,
               "gone": Stash has deleted it}
Without "gone", a record only counts while its scene isn't in the library.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

import numpy as np

from .. import vault as vt

PAGE = 60
AROUND = 2                  # frames each side of a kept one: what the taste model looks at with it
BEST, APART = 3, 10.0       # its best moments, as the taste model counts them, seconds apart
SAID = "you've answered it differently since"
_log = logging.getLogger("peaks.web")


class VaultClearMixin:
    # --- the list ----------------------------------------------------------------------------------

    @staticmethod
    def _vo_stamp(r: dict) -> str:
        """Which file you were shown, without saying where it is."""
        return hashlib.sha1(f"{r.get('fingerprint') or r.get('path')}|{r.get('size')}".encode()).hexdigest()[:12]

    def _vault_out_rows(self) -> list[dict]:
        st = self.store()
        say, keep = st.map_all("vault_say"), st.map_all("vault_keep")
        return [r for r in self._vault_rows() if (say.get(r["scene_id"]) or {}).get("say") == "no" and r["scene_id"] not in keep
                and r["tier"] not in ("merveilleuse", "rejected") and not r.get("vr")]

    def vault_out(self, sort: str = "size", offset: int = 0, limit: int = PAGE) -> dict:
        """What you turned down. `ids`: all of it, as [scene, which file, bytes]; `items`: a page of cards."""
        rows, say = self._vault_out_rows(), self.store().map_all("vault_say")
        name = {r["scene_id"]: ", ".join(n for _, n in self._people(r)).lower() for r in rows}
        key = {"performer": lambda r: (not name[r["scene_id"]], name[r["scene_id"]], -self._all_bytes(r), r["scene_id"]),
               "when": lambda r: (-float(say[r["scene_id"]].get("at") or 0), r["scene_id"])}.get(sort, lambda r: (-self._all_bytes(r), r["scene_id"]))
        rows.sort(key=key)
        d, L = self._vault_read(), None
        if d:
            L = self._vault_lists()
        items = []
        for r in rows[max(0, offset):max(0, offset) + max(1, min(limit, 200))]:
            sid = r["scene_id"]
            pid = str(say[sid].get("pid") or "")
            theirs = [p for p in (L["tot"].get(sid) or {}) if sid in L["who"].get(p, {}).get("asks", ())] if L else []
            items.append({**self._vault_file(r, (d.get("scenes") or {}).get(sid) or {}), "size": self._all_bytes(r), "files": 1 + len(r.get("more_files") or []),
                          "at": say[sid].get("at"), "pid": pid if pid in theirs else next(iter(theirs), None)})
        return {"n": len(rows), "bytes": sum(self._all_bytes(r) for r in rows), "capable": bool(self.capabilities()["ops"].get("scenesDestroy")),
                "ids": [[r["scene_id"], self._vo_stamp(r), self._all_bytes(r)] for r in rows], "items": items}

    def _vault_out_size(self) -> dict:
        rows = self._vault_out_rows()
        return {"n": len(rows), "bytes": sum(self._all_bytes(r) for r in rows)}

    def vault_keep(self, scene_id: str, keep: bool = True) -> dict:
        """Off the list for good (or back on it)."""
        sid, st = str(scene_id), self.store()
        if keep:
            if (st.map_get("vault_say", sid) or {}).get("say") != "no":
                raise LookupError("that scene isn't on this list any more")
            st.map_set("vault_keep", sid, time.time())
        else:
            st.map_delete("vault_keep", sid)
        return {"scene_id": sid, "keep": bool(keep)}

    # --- deleting ------------------------------------------------------------------------------------

    def _vault_out_why(self, row: dict, shown: dict) -> str | None:
        """Why this one stays after all (never saying what it's graded). None: it can go."""
        st, sid = self.store(), str(row["scene_id"])
        if (st.map_get("vault_say", sid) or {}).get("say") != "no":
            return SAID
        if sid in st.map_all("vault_keep"):
            return "you chose to keep it"
        if row["tier"] in ("merveilleuse", "rejected") or row.get("vr"):
            return "it was changed in Stash since"
        if shown.get(sid) != self._vo_stamp(row):
            return "its file isn't the one you were shown"
        return None

    def vault_out_delete(self, job, items: list, confirm: bool = False) -> dict:
        """Delete these ([scene, which file] as `vault_out` gave them), files included. Says nothing you weren't to see."""
        shown = {str(x[0]): str(x[1]) for x in items}
        res = self.delete_scenes(job, list(shown), confirm=confirm, reason="vault", shown=shown)
        why: dict[str, int] = {}
        for x in res["refused"]:
            why[x["why"]] = why.get(x["why"], 0) + 1
        return {"deleted": res["deleted"], "freed_bytes": res["freed_bytes"], "ids": res["ids"], "stayed": [[n, w] for w, n in why.items()],
                "failed": len(res["failed"]), "unsaved": sum(bool(x.get("unsaved")) for x in res["failed"]), "asked": len(shown)}

    # --- what's kept of them ---------------------------------------------------------------------------

    def _vault_remember(self, rows: list[dict]) -> None:
        """All Peaks learned from these scenes, before they go. Raises when any of it can't be saved."""
        self._remember_graded(rows)
        self._cxg_keep_rejects(rows, graded=True)
        self._taste_keep(rows)
        self.concept_frames_before_delete(rows)
        self.store().map_set_many("vault_gone", self._vg_records(rows))

    def graded_memory(self):
        from ..reject_memory import RejectMemory

        key = (str(self.cfg.modeling.dir), self._model_name(), "grade_memory")
        cache = self.__dict__.setdefault("_reject_mem", {})
        if key not in cache:
            cache[key] = RejectMemory(*key)
        return cache[key]

    def _remember_graded(self, rows: list[dict]) -> None:
        """What the grade model learns from a graded scene, with its grade: it goes on counting as that."""
        from ..tier_model import train_class, who_of

        rows = [r for r in rows if r["tier"] != "rejected" and train_class(r["tier"]) and r.get("fingerprint") and not r.get("vr")]
        if not rows:
            return
        feats, pics, mem = self._scene_features(rows), self._picture_entries(), self.graded_memory()
        rows = [r for r in rows if r["scene_id"] in feats]                     # (not scanned yet: the model never knew it)
        mem.drop([r["fingerprint"] for r in rows])                            # (here before, and gone before: as it is now)
        mem.add({r["fingerprint"]: (*feats[r["scene_id"]][:2], {**who_of(r), "tier": r["tier"], "picture": pics.get(r["scene_id"])}) for r in rows})

    def _taste_kept_dir(self) -> Path:
        return Path(self.cfg.modeling.dir) / "taste_kept"

    def _taste_cache(self):
        """The scenes' frames, and the kept ones of those that are gone."""
        from ..cache import CacheWithKept

        return CacheWithKept(self.cfg.embedding.cache_dir, self._taste_kept_dir())

    def _taste_keep(self, rows: list[dict]) -> None:
        """The frames of these your taste was learned from: those you rated or saved, and the best moments of a graded one."""
        cache, main, profile = self._taste_cache(), self._model_name(), self.cfg.markers.tag_name
        from ..cache import path_key

        marks = self._saved_markers(profile)
        if profile not in (self.__dict__.get("_marker_cache") or {}):
            raise RuntimeError("Stash didn't say which moments you saved")
        saved: dict[str, list[float]] = {}
        for m in marks:
            saved.setdefault(str(m.get("scene_id")), []).append(float(m.get("seconds") or 0.0))
        rated: dict[str, list[float]] = {}
        keys = {r["scene_id"]: r.get("fingerprint") or path_key(r.get("path") or r["scene_id"]) for r in rows}
        want = set(keys.values())
        for x in self._label_store():
            if x.key in want:
                rated.setdefault(x.key, []).append(float(x.time))
        idx = self._hl_loaded(main)
        scores = self._taste_scores(main, wait=False)[0] if idx is not None else None
        for model in dict.fromkeys([main, *(m for m in cache.models() if any((Path(self.cfg.modeling.dir) / "taste").glob(f"*__{m}.pkl")))]):
            for r in rows:
                sid, key = r["scene_id"], keys[r["scene_id"]]
                if not cache.here(key, model):
                    continue
                times, vecs, _ = cache.load(key, model)
                best: list[float] = []
                a, b = idx._key_rows.get(key, (0, 0)) if idx is not None else (0, 0)
                if model == main and r["tier"] in self._TIER_WEAK and scores is not None and b > a and len(scores) >= b:
                    for i in np.argsort(-scores[a:b]):
                        t = float(idx.times[a + int(i)])
                        if all(abs(t - x) >= APART for x in best):
                            best.append(t)
                        if len(best) == BEST:
                            break
                at = [*rated.get(key, ()), *saved.get(sid, ()), *best]
                if not at or not len(times):
                    continue
                k = np.unique(np.clip(np.array([int(np.argmin(np.abs(times - t))) for t in at])[:, None] + np.arange(-AROUND, AROUND + 1), 0, len(times) - 1))
                cache.kept.save(key, model, times[k], vecs[k], {"scene_id": sid, "tier": r["tier"], "saved": saved.get(sid, []), "best": best, "at": time.time()})

    def _taste_gone(self, model: str) -> dict[str, dict]:
        """{file: what was noted of it} for the scenes that are gone, whose frames are kept."""
        cache, out = self._taste_cache(), {}
        for key in cache.kept.keys(model):
            if cache.here(key, model):
                continue
            try:
                out[key] = cache.kept.peek_meta(key, model)
            except Exception:  # noqa: BLE001 — unreadable: without it
                continue
        return out

    # --- the vault goes on counting them ------------------------------------------------------------------

    def _vg_records(self, rows: list[dict]) -> dict[str, dict]:
        d, men = self._vault_read(), self._vault_men()
        scenes, men = d.get("scenes") or {}, men | set(d.get("men") or ())
        raw = self._vault_raw(rows)
        out = {}
        for r in rows:
            sid, x = r["scene_id"], scenes.get(r["scene_id"])
            out[sid] = {"fp": r.get("fingerprint"), "performer_ids": [str(p) for p in r.get("performer_ids") or []], "performers": list(r.get("performers") or []),
                        "men": [p for p, _ in self._people(r) if p in men], "tier": r["tier"], "duration": r.get("duration"), "at": time.time(),
                        "raw": None if x is None else {**raw[sid], **{k: x[k] for k in ("n", "best", "spread")}}}
        return out

    def _vault_gone(self, here) -> dict[str, dict]:
        """The records of scenes that aren't in the library (`here`: those its list has: just after a start,
        that can be the list from before a delete)."""
        return {s: g for s, g in self.store().map_all("vault_gone").items() if g.get("gone") or s not in here}

    def _vault_rows(self) -> list[dict]:
        """The library, without what you've deleted from the vault's list."""
        gone = self.store().map_all("vault_gone")
        return [r for r in self._catalogue_all() if not (gone.get(r["scene_id"]) or {}).get("gone")]

    def _vg_done(self, sids: list[str]) -> None:
        st = self.store()
        st.map_set_many("vault_gone", {s: {**g, "gone": True} for s in sids if (g := st.map_get("vault_gone", s))})

    def _vg_back(self, rows: list[dict]) -> None:
        """The same file is in the library again: you've answered about it already."""
        gone = self._vault_gone({r["scene_id"] for r in self._vault_rows()})
        fps = {g["fp"]: s for s, g in gone.items() if g.get("fp")}
        for r in rows if fps else ():
            old = fps.pop(r.get("fingerprint"), None)
            if old is not None:
                self.vault_carry([old], r["scene_id"])
                self.store().map_delete("vault_gone", old)
