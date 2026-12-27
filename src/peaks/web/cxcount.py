"""Which of your concepts each scene has, for the Catalogue: to filter by them and sort by how many.

A scene has a concept when Review's "Concepts in it" shows it: the one rule (`cxrule`), flat and VR alike. The table (state/concept_in.npz) is worked out behind the scenes,
after the concepts themselves (`highlights_warm`); a page only reads it.
"""

from __future__ import annotations

import zipfile

import numpy as np

UNKNOWN = 255                  # not looked at yet (0: it isn't there; anything else: it is)


class ConceptCountMixin:
    def _cxn_path(self):
        return self._state_dir() / "concept_in.npz"

    def _cxn_table(self) -> dict | None:
        """{"slugs", "sigs", "scenes", "st" (what each row was made from), "rows": {scene: row}, "H": scene × concept}, read again only when it changed."""
        try:
            st = self._cxn_path().stat()
        except OSError:
            return None
        sig, hit = (st.st_mtime_ns, st.st_size), self.__dict__.get("_cxn_mem")
        if hit is None or hit[0] != sig:
            try:
                with np.load(self._cxn_path()) as z:
                    d = {"slugs": [str(x) for x in z["slugs"]], "sigs": [str(x) for x in z["sigs"]], "scenes": [str(x) for x in z["scenes"]],
                         "model": str(z["model"]), "H": z["H"], "st": z["st"] if "st" in z.files else None, "rows": {str(x): i for i, x in enumerate(z["scenes"])}}
            except (OSError, ValueError, KeyError, zipfile.BadZipFile):
                d = None
            hit = self._cxn_mem = (sig, d)
        d = hit[1]
        return d if d is not None and d["model"] == self._model_name() else None

    @staticmethod
    def _cxn_on(h: np.ndarray) -> np.ndarray:
        return (h != UNKNOWN) & (h != 0)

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
            on = self._cxn_on(H)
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
        on = self._cxn_on(t["H"][:, t["slugs"].index(slug)])
        return {s for s, r in t["rows"].items() if on[r]}

    # --- made behind the scenes ------------------------------------------------------------

    def concepts_in_run(self) -> bool:
        """Bring the table up to date (→ did it change?). Only from frames already in memory; a
        concept that hasn't changed is only looked for in scenes that are new or changed, and one that
        can't be scored just now keeps what was known."""
        from .. import atomic

        idx = self._hl_loaded(self._model_name())
        if idx is None or not idx.size:
            return False
        was, reg, vrs, store = self._cxn_table(), self._cx_reg(), self._cx_vr_scenes(), self._cx_store()
        cs = [s for s, v in reg.items() if (v.get("report") or {}).get("trained")]       # (one that's off too: back on, it counts at once)
        keys = [(k, a, b, str(idx.key_meta[k]["scene_id"])) for k, (a, b) in sorted(idx._key_rows.items(), key=lambda kv: kv[1])
                if b > a and (idx.key_meta.get(k) or {}).get("scene_id") is not None]
        if not keys:
            return False
        scenes, starts = [k[3] for k in keys], np.array([k[1] for k in keys], np.int64)
        ends, side = np.array([k[2] for k in keys], np.int64), np.array([s in vrs for s in scenes])
        H, sigs, todo = np.full((len(keys), len(cs)), UNKNOWN, np.uint8), [], []
        old = {} if was is None else {s: i for i, s in enumerate(was["slugs"])}
        row = np.array([-1 if was is None else was["rows"].get(s, -1) for s in scenes], int)
        st, by_shape, by_both = self._cx_made_from(idx, [k[0] for k in keys], None if was is None else was["st"], row)
        for j, slug in enumerate(cs):
            sig, i, mine = self._hl_concept_sig(slug), old.get(slug), side == self._cx_is_vr(slug)
            can = sig is not None
            sig = self._hl_hash(self._cx_learned_sig(slug), self._cx_rule_sig(slug, store, reg)) if can else None
            if i is not None and (not can or was["sigs"][i] == sig):
                H[mine & (row >= 0), j] = was["H"][row[mine & (row >= 0)], i]
                new = mine & ~((by_shape if self._cx_more(slug) is None else by_both) & (H[:, j] != UNKNOWN)) if can else np.zeros(len(keys), bool)
                sigs.append(was["sigs"][i] if can or not (mine & ~by_both).any() else "")
            else:
                sigs.append(sig or "")
                new = mine if can else np.zeros(len(keys), bool)
            if new.any():
                todo.append((j, new))
        if was is not None and not todo and was["scenes"] == scenes and was["slugs"] == cs:
            return False
        for j, new in todo:
            use = np.zeros(idx.size, bool)
            for a, b in zip(starts[new].tolist(), ends[new].tolist()):
                use[a:b] = True
            rows = self._cx_rows(cs[j], idx, self._fnd_raw(cs[j]), use & self._cx_usable(cs[j], idx, True, store), aside=self._cl_rows(idx, self._cl_aside(cs[j], store)))
            H[new, j] = 0
            at = np.searchsorted(starts, rows, "right") - 1
            H[np.unique(at[(at >= 0) & (rows < ends[at])]), j] = 1
        f = self._cxn_path()
        f.parent.mkdir(parents=True, exist_ok=True)
        with atomic.temp_for(f) as tmp, open(tmp, "wb") as fh:
            np.savez(fh, slugs=np.array(cs, dtype=str), sigs=np.array(sigs, dtype=str), scenes=np.array(scenes, dtype=str),
                     st=st, model=np.array(self._model_name()), H=H)
        return True
