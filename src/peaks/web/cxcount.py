"""Which of your concepts each scene has, for the Catalogue: to filter by them and sort by how many.

A scene has a concept when Review's "Concepts in it" would show it (the same rule, on the same
frames), flat and VR alike. The table (state/concept_in.npz) is worked out behind the scenes,
after the concepts themselves (`highlights_warm`); a page only reads it.
"""

from __future__ import annotations

import zipfile

import numpy as np

BADGE, SPAN, UNKNOWN = 1, 2, 255        # enough of the scene for a badge · a stretch on its timeline · not looked at yet


class ConceptCountMixin:
    def _cxn_path(self):
        return self._state_dir() / "concept_in.npz"

    def _cxn_table(self) -> dict | None:
        """{"slugs", "sigs", "of", "rows": {scene: row}, "H": scene × concept}, read again only when it changed."""
        try:
            st = self._cxn_path().stat()
        except OSError:
            return None
        sig, hit = (st.st_mtime_ns, st.st_size), self.__dict__.get("_cxn_mem")
        if hit is None or hit[0] != sig:
            try:
                with np.load(self._cxn_path()) as z:
                    d = {"slugs": [str(x) for x in z["slugs"]], "sigs": [str(x) for x in z["sigs"]], "of": str(z["of"]),
                         "model": str(z["model"]), "H": z["H"], "rows": {str(x): i for i, x in enumerate(z["scenes"])}}
            except (OSError, ValueError, KeyError, zipfile.BadZipFile):
                d = None
            hit = self._cxn_mem = (sig, d)
        d = hit[1]
        return d if d is not None and d["model"] == self._model_name() else None

    @staticmethod
    def _cxn_on(h: np.ndarray, bucket: str | None) -> np.ndarray:
        """A look or outfit is there with a badge or a stretch; anything else with a stretch."""
        from .concepts import OF_MOST

        return (h != UNKNOWN) & ((h & (BADGE | SPAN if bucket in OF_MOST else SPAN)) != 0)

    def concepts_in(self) -> dict[str, list[str]] | None:
        """{scene: the names of its concepts}, those the player shows: not one that's off or still
        needs examples. None while it hasn't been worked out; a scene that's missing isn't known yet."""
        t = self._cxn_table()
        if t is None:
            return None
        reg = self._cx_reg()
        use = [(j, reg[s]) for j, s in enumerate(t["slugs"]) if s in reg and not reg[s].get("off")
               and self._cx_standing(reg[s], 0, 0)["reliability"] != "needs more examples"]
        sig = (self.__dict__["_cxn_mem"][0], [(j, v.get("name"), v.get("bucket")) for j, v in use])
        hit = self.__dict__.get("_cxn_names")
        if hit is None or hit[0] != sig:
            use.sort(key=lambda x: (("looks", "outfit", "action", None).index(x[1].get("bucket")), str(x[1].get("name")).casefold()))
            names, H = [str(v.get("name")) for _, v in use], t["H"][:, [j for j, _ in use]]
            on = np.zeros(H.shape, bool)
            for i, (_, v) in enumerate(use):
                on[:, i] = self._cxn_on(H[:, i], v.get("bucket"))
            known = (H != UNKNOWN).any(axis=1)
            hit = self._cxn_names = (sig, {s: [names[i] for i in np.flatnonzero(on[r])] for s, r in t["rows"].items() if known[r]})
        return hit[1]

    def concept_scenes(self, slug: str) -> set[str]:
        """The scenes that have this concept. Never waits for the library."""
        t, reg = self._cxn_table(), self._cx_reg()
        if slug.split(":", 1)[0] in ("sound", "motion"):
            return {s for s, x in self.concept_scene_scores(slug).items() if x >= 0.5}
        if slug not in reg:
            return set()
        if t is None or slug not in t["slugs"]:                  # taught a moment ago: by its scores, when there are any
            vr, vrs = self._cx_is_vr(slug), self._cx_vr_scenes()
            return {s for s, x in (self._hl_concept_scores(slug) or {}).items() if x >= 0.5 and (s in vrs) == vr}
        on = self._cxn_on(t["H"][:, t["slugs"].index(slug)], reg[slug].get("bucket"))
        return {s for s, r in t["rows"].items() if on[r]}

    # --- made behind the scenes ------------------------------------------------------------

    def concepts_in_run(self) -> bool:
        """Bring the table up to date (→ did it change?). Only from frames already in memory; a
        concept that hasn't changed isn't looked for again, and one that can't be scored just now keeps
        what was known."""
        from .. import atomic
        from .concepts import SHOWN, _badge, _stretches

        idx = self._hl_loaded(self._model_name())
        if idx is None or not idx.size:
            return False
        was, reg, vrs = self._cxn_table(), self._cx_reg(), self._cx_vr_scenes()
        cs = [s for s, v in reg.items() if (v.get("report") or {}).get("trained")]       # (one that's off too: back on, it counts at once)
        keys = [(k, a, b, str(idx.key_meta[k]["scene_id"])) for k, (a, b) in sorted(idx._key_rows.items(), key=lambda kv: kv[1])
                if b > a and (idx.key_meta.get(k) or {}).get("scene_id") is not None]
        if not keys:
            return False
        scenes, starts = [k[3] for k in keys], np.array([k[1] for k in keys], np.int64)
        side = np.array([s in vrs for s in scenes])
        of = self._hl_hash(self._hl_index_sig(self._model_name()), scenes, side)
        H, sigs, todo = np.full((len(keys), len(cs)), UNKNOWN, np.uint8), [], []
        old = {} if was is None else {s: i for i, s in enumerate(was["slugs"])}
        row = np.array([-1 if was is None else was["rows"].get(s, -1) for s in scenes], int)
        for j, slug in enumerate(cs):
            sig, i = self._hl_concept_sig(slug), old.get(slug)
            sig = None if sig is None else self._hl_hash(sig, self._cx_strict(slug, reg))
            same = i is not None and was["of"] == of
            if i is not None and (sig is None or (same and was["sigs"][i] == sig)):
                mine = (row >= 0) & (side == self._cx_is_vr(slug))
                H[mine, j] = was["H"][row[mine], i]
                sigs.append(was["sigs"][i] if same else "")
            else:
                sigs.append(sig or "")
                if sig is not None:
                    todo.append(j)
        if was is not None and not todo and was["of"] == of and was["slugs"] == cs:
            return False
        for j in todo:
            p = self._fnd_probs(cs[j])
            mine = side == self._cx_is_vr(cs[j])
            H[mine, j] = 0
            for i in np.flatnonzero(mine & (np.maximum.reduceat(p, starts) >= SHOWN)):          # (no frame shows it: neither)
                _, a, b, _ = keys[i]
                t, q = idx.times[a:b], p[a:b]
                H[i, j] = (BADGE if _badge(t, q) else 0) | (SPAN if _stretches(t, q) else 0)
        f = self._cxn_path()
        f.parent.mkdir(parents=True, exist_ok=True)
        with atomic.temp_for(f) as tmp, open(tmp, "wb") as fh:
            np.savez(fh, slugs=np.array(cs, dtype=str), sigs=np.array(sigs, dtype=str), scenes=np.array(scenes, dtype=str),
                     of=np.array(of), model=np.array(self._model_name()), H=H)
        return True
