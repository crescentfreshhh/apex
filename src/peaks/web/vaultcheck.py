"""The desktop check: a random few of the scenes you admitted on your phone, to see on a big screen.

Each answer is about the file you were shown, so another file of the same scene can come up again.
In the store:
  vault_say    …, "by": where you admitted it, "phone" or "desk" (not noted before this: those come up too)
               "was": for a better copy that took a scene's place, the grade to go back to
  vault_check  scene → {"say": good | better (Upgrades looks for one) | out (taken out of the vault), "at", "file",
               "upg": how Upgrades had it before "better"}
"""

from __future__ import annotations

import random
import time

AGAIN = ("grabbed", "stalled", "arrived")                 # Upgrades is on it already


class VaultCheckMixin:
    def _vcheck(self, r: dict, say: dict | None, c: dict | None) -> str | None:
        """What you said of this file, since you admitted it."""
        return c["say"] if c and c.get("file") == self._vo_stamp(r) and c["at"] >= float((say or {}).get("at") or 0) else None

    def _vault_check_left(self, L: dict) -> list[tuple[str, str]]:
        """Still to sample: (scene, on whose list it is)."""
        st = self.store()
        say, seen, out = st.map_all("vault_say"), st.map_all("vault_check"), []
        for s, v in say.items():
            r = L["by"].get(s)
            if v.get("say") != "yes" or v.get("by") == "desk" or not (v.get("prev") or v.get("was")) or r is None or r["tier"] != "merveilleuse" or r.get("vr"):
                continue
            if self._vcheck(r, v, seen.get(s)):
                continue
            theirs = [p for p in L["tot"].get(s, ()) if s in L["who"].get(p, {}).get("asks", ())]
            if theirs:
                out.append((s, str(v.get("pid")) if str(v.get("pid")) in theirs else theirs[0]))
        return out

    def vault_check_counts(self, L: dict | None = None) -> dict:
        got = [c["say"] for c in self.store().map_all("vault_check").values()]
        return {"left": len(self._vault_check_left(L or self._vault_lists())), "n": len(got), **{k: got.count(k) for k in ("good", "better", "out")}}

    def vault_check(self, n: int = 10) -> dict:
        """A random few, blind like the vault itself."""
        d = self._vault_read()
        if not d:
            raise LookupError("the vault is still being worked out")
        L, say = self._vault_lists(), self.store().map_all("vault_say")
        left = sorted(self._vault_check_left(L))
        items = [{**self._vault_file(L["by"][s], d["scenes"].get(s) or {}), "pid": p, "new": False, "say": None, "phone": say[s].get("by") == "phone"}
                 for s, p in random.sample(left, min(max(1, min(int(n), 50)), len(left)))]
        return {"id": "check", "name": "Desktop check", "items": items, "progress": self._vault_progress(L), "check": self.vault_check_counts(L)}

    def vault_check_say(self, pid: str, scene_id: str, say: str | None) -> dict:
        """`say`: good, better, out, or None to take it back."""
        if say not in ("good", "better", "out", None):
            raise ValueError("say good, better, out or undo")
        pid, sid, st = str(pid), str(scene_id), self.store()
        with self._vault_lock():
            r, v, c = self._vault_check(pid, sid)["by"][sid], st.map_get("vault_say", sid) or {}, st.map_get("vault_check", sid)
            now = self._vcheck(r, v, c)
            if now != say:
                if say in ("better", "out") and now != "out" and (v.get("say") != "yes" or r["tier"] != "merveilleuse"):
                    raise ValueError("it isn't in the vault any more")
                if now == "out":
                    self.vault_answer(pid, sid, "yes")
                elif now == "better":
                    self._upg_unwant(sid, c.get("upg"))
                upg = None
                if say == "out":
                    if not v.get("prev"):
                        if not v.get("was"):
                            raise ValueError("Peaks doesn't know its old grade: grade it yourself instead")
                        st.map_set("vault_say", sid, {**v, "prev": self._vault_was(sid, v["was"])})
                    self.vault_answer(pid, sid, "no")
                elif say == "better":
                    upg = self._upg_want(sid)
                if say:
                    st.map_set("vault_check", sid, {"say": say, "at": time.time(), "file": self._vo_stamp(r), **({"upg": upg} if upg else {})})
                else:
                    st.map_delete("vault_check", sid)
            L = self._vault_lists()
            return {"item": {"scene_id": sid, "say": say}, "progress": self._vault_progress(L), "check": self.vault_check_counts(L)}

    def vault_check_good(self, pid: str, scene_id: str, good: bool = True) -> dict:
        """The light one: nothing changes in Stash or in Upgrades."""
        sid = str(scene_id)
        if (self.store().map_get("vault_check", sid) or {}).get("say") not in (None, "good"):
            r = self._vault_check(str(pid), sid)["by"][sid]
            if self._vcheck(r, self.store().map_get("vault_say", sid), self.store().map_get("vault_check", sid)):
                raise ValueError("undo your other answer first")
        return self.vault_check_say(pid, sid, "good" if good else None)

    def _vault_was(self, sid: str, was: dict) -> dict:
        """The old grade, for a copy that never had it itself: with that tier's tag, and no other's."""
        from ..tiers import tier_of

        cur = self._meta_client().scene_details([sid]).get(sid)
        if not cur:
            raise LookupError(f"scene {sid} not found in Stash")
        tags = self._tier_tag_list(list(cur.get("tag_ids") or []), tier_of(was.get("rating100"), was.get("o_counter")))
        if tags is None:
            drop = {i for i in self._tier_tag_ids().values() if i} | self._retired_tag_ids()
            tags = [str(t) for t in cur.get("tag_ids") or [] if str(t) not in drop]
        return {**was, "tag_ids": tags}

    # --- Upgrades: the ones you want a better copy of ------------------------------------------------

    def vault_better(self) -> set[str]:
        """In the vault, but the file didn't look good on your desktop."""
        st = self.store()
        want = {s: c for s, c in st.map_all("vault_check").items() if c["say"] == "better"}
        if not want:
            return set()
        say = st.map_all("vault_say")
        return {r["scene_id"] for r in self._catalogue_all() if r["scene_id"] in want and r["tier"] == "merveilleuse"
                and (say.get(r["scene_id"]) or {}).get("say") == "yes" and self._vcheck(r, say[r["scene_id"]], want[r["scene_id"]])}

    def _upg_want(self, sid: str) -> dict:
        """Looked for again, also when you'd dismissed it or it was searched lately. Returns how it was."""
        with self._upg_lock():
            d = self._upg_load()
            e = d["scenes"].setdefault(sid, {})
            was = {k: e.get(k) for k in ("state", "searched_at")}
            if e.get("state") not in AGAIN:
                e["state"] = "found" if e.get("found") else "wanted"
                e.pop("searched_at", None)
                self._upg_save(d)
        return was

    def _upg_unwant(self, sid: str, was: dict | None) -> None:
        with self._upg_lock():
            d = self._upg_load()
            e = d["scenes"].get(sid)
            if e is None or e.get("state") in AGAIN or not was:
                return
            if was.get("state") == "dismissed" or not e.get("searched_at"):              # (searched since: that stands)
                for k, x in was.items():
                    e.pop(k, None) if x is None else e.update({k: x})
            if not e:
                d["scenes"].pop(sid)
            self._upg_save(d)
