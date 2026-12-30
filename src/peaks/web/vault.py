"""The vault: each performer's best scenes, put to you one by one for Merveilleuse, blind both ways.

You never see a nominee's grade, and until you've answered not Peaks' score either; Peaks doesn't
count the grade (`peaks.vault`). So nothing here sends a tier, a rating, an O-count, a tag or a path
of a nominee, and a score only of one you've answered. A list's order is mixed until it's done.

The scores are worked out in the background (`highlights_warm`) and kept in state/vault.json, for
any balance; a page only reads them. What you did is in the store:
  vault_say    scene → {"say": yes | no | None, "first", "at", "pid", "parts", "above", "prev"}
  vault_round  performer → {"ids": the order their scenes had when you started, "new", "later", "at"} ("more": kept by an older version)
  vault_set    "at": where you were · "balance"
  vault_days   day → [Merveilleuses, bytes]
  vault_keep, vault_gone: see `vaultclear` (scenes you turned down and deleted go on counting)

Names that are really tags (`_excluded_performers`) aren't performers here.
A scene with GROUP or more performers is in nobody's list: they have one of their own, "group".
"""

from __future__ import annotations

import datetime as _dt
import json
import threading
import time
import zlib

import numpy as np

from .. import vault as vt

TEN = 10                      # a list goes best ten first, then the next ten …, mixed within each
GROUP = 3
NEAR = 5.0                    # points under the line that are still worth measuring
VERSION = 1
READS = ("face", "body", "action")
LIGHT = ("bright", "contrast", "warm", "colour", "hard", "stand")
NAMES = {"concepts": "Your concepts", "moments": "Great moments", "performer": "Performer at their best", "picture": "Picture and lighting"}


class VaultMixin:
    # --- kept ---------------------------------------------------------------------------------

    def _vault_path(self):
        return self._state_dir() / "vault.json"

    def _vault_read(self) -> dict:
        p = self._vault_path()
        try:
            st = p.stat()
            key, hit = (str(p), st.st_mtime_ns, st.st_size), self.__dict__.get("_vault_mem")
            if hit is None or hit[0] != key:
                d = json.loads(p.read_text())
                hit = self._vault_mem = (key, d if d.get("v") == VERSION else {})
            return hit[1]
        except (OSError, ValueError):
            return {}

    def _vault_lock(self) -> threading.RLock:
        return self.__dict__.setdefault("_vault_lk", threading.RLock())

    def _vault_balance(self) -> dict:
        b = self.store().map_get("vault_set", "balance")
        return b if isinstance(b, dict) and set(b) == set(vt.AREAS) else dict(vt.EVEN)

    # --- made behind the scenes --------------------------------------------------------------------

    def _vault_men(self) -> set[str]:
        """Those Stash says are men: their lists are there, but don't make up the 100%."""
        return {str(p["id"]) for m in list(self._meta.values()) for p in m.get("performers_detail") or [] if p.get("id") is not None and p.get("gender") == "MALE"}

    def _vault_sig(self, rows, taste) -> str:
        def stamp(p):
            try:
                st = p.stat()
                return st.st_mtime_ns, st.st_size
            except OSError:
                return None

        pics, light = self._pic_measures(), self._light_measures()
        st, reg = self.store(), self._cx_reg()
        say = st.map_all("vault_say")
        return self._hl_hash(
            VERSION, "by performer", taste, sorted((r["scene_id"], r["tier"], tuple(p for p, _ in self._people(r)), r.get("duration")) for r in rows),
            sorted(self._vault_gone({r["scene_id"] for r in self._vault_rows()})), stamp(self._cxn_path()), stamp(self._cxg_path()), sorted(self._cx_off()), sorted((s, v.get("bucket")) for s, v in reg.items()),
            self._crit_store().version("criteria"), sorted((p, [e.get(a) for a in READS]) for p, e in self.performer_criteria().items()),
            len(pics) // 25, len(light) // 25, sorted((s, v.get("first")) for s, v in say.items()), sorted(st.map_all("top_stays")), sorted(self._vault_balance().items()))

    def _vault_taste(self, idx) -> tuple[np.ndarray, str] | None:
        """(the taste score of every frame, what it was made from), or None while there's none."""
        model = self._model_name()
        s, _ = self._taste_scores(model, wait=False)
        if s is None or len(s) != idx.size:
            return None
        return s, self._hl_hash(self._model_sig(self.cfg.markers.tag_name, model), idx.size, model)

    def vault_run(self) -> bool:
        """Score every scene again when something it goes by changed (→ did it?). Only from what's in memory."""
        from .. import atomic

        idx = self._hl_loaded(self._model_name())
        if idx is None or not idx.size:
            return False
        rows = [r for r in self._vault_rows() if not r.get("vr")]
        self._vault_note_size()
        self._vg_back(rows)
        got = self._vault_taste(idx)
        if got is None:
            return False
        taste, tsig = got
        was, sig = self._vault_read(), self._vault_sig(rows, tsig)
        if was.get("sig") == sig:
            return False
        out = {"v": VERSION, "sig": sig, "at": time.time(), "taste": tsig, **self._vault_score(rows, idx, taste, tsig, was)}
        out["seen"] = self._vault_seen(was, out["scenes"], {r["scene_id"]: [p for p, _ in self._people(r)] for r in rows})
        out["suggest"] = self._vault_suggest()
        with self._vault_lock():
            p = self._vault_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            atomic.write_json(p, out)
            self._vault_news(out)
        self.__dict__.pop("_pic_todo_cache", None)
        self.__dict__.pop("_light_todo_cache", None)
        return True

    def _vault_seen(self, was: dict, scenes: dict, who: dict[str, list[str]]) -> dict[str, dict[str, float]]:
        """{scene: {performer: since when it's known as theirs}}: a scene is new to someone when it first has
        their name. What's there the first time isn't new."""
        now, old = time.time() if was else 0.0, was.get("seen") or {}
        named: dict[tuple, float] = {}
        if any(not isinstance(v, dict) for v in old.values()):           # it used to be by scene: orphans named since then are in the history
            for e in self.history(5000):
                if e.get("action") == "performers" and e.get("source") == "orphans":
                    try:
                        at = _dt.datetime.fromisoformat(e["ts"]).timestamp()
                    except (KeyError, TypeError, ValueError):
                        continue
                    for p in {str(x) for x in e.get("after") or []} - {str(x) for x in e.get("before") or []}:
                        named.setdefault((str(e.get("scene_id")), p), at)
        out = {}
        for s in {*old, *scenes}:
            had = old.get(s)
            if s in scenes:
                ps = who.get(s, [])
                had = {p: named.get((s, p), had) for p in ps} if had is not None and not isinstance(had, dict) else {**{p: now for p in ps}, **(had or {})}
            out[s] = had
        return out

    def _vault_moments(self, rows, idx, taste, tsig, was) -> tuple[dict, float, list]:
        """(scene → its moments, how good stands out, [the taste that's from, frames there were]). Those whose frames and scores haven't changed keep theirs."""
        old, bar = (was.get("scenes") or {}, was.get("bar")) if was.get("taste") == tsig else ({}, None)
        of = self._model_sig(self.cfg.markers.tag_name, self._model_name())
        of, n = self._hl_hash(of), idx.size
        if bar is None and was.get("bar_of") and was["bar_of"][0] == of and n <= 1.1 * was["bar_of"][1]:
            bar = was["bar"]                                          # (scenes went, your taste didn't change: nor does what stands out)
        if bar is not None:
            of, n = was.get("bar_of") or (of, n)
        else:
            flat = np.concatenate([taste[a:b] for r in rows if (ab := idx._key_rows.get(idx.sid_key.get(r["scene_id"], ""))) for a, b in [ab]] or [taste])
            bar = float(np.quantile(flat, vt.STANDOUT))
        out = {}
        for r in rows:
            key = idx.sid_key.get(r["scene_id"])
            a, b = idx._key_rows.get(key, (0, 0)) if key else (0, 0)
            if b <= a or not taste[a:b].any():                       # not scored yet
                continue
            had = old.get(r["scene_id"])
            if had and had["key"] == key and had["frames"] == b - a:
                out[r["scene_id"]] = {k: had[k] for k in ("key", "frames", "n", "best", "spread", "third", "at")}
                continue
            out[r["scene_id"]] = {"key": key, "frames": b - a, **vt.moments(np.asarray(idx.times[a:b], float), np.asarray(taste[a:b], float), bar)}
        return out, bar, [of, n]

    def _vault_slugs(self) -> list[str]:
        t, reg, off = self._cxn_table(), self._cx_reg(), self._cx_off()
        return [s for s in (t["slugs"] if t else []) if s in reg and s not in off and not self._cx_is_vr(s)
                and self._cx_standing(reg[s], 0, 0)["reliability"] != "needs more examples"]

    def _vault_raw(self, rows: list[dict]) -> dict[str, dict]:
        """What each scene is scored by, besides its moments: {scene: {"h", "a": concept → is it there, how much
        of it; "pic", "light", "read"}}, None for what isn't known."""
        t, slugs, sids = self._cxn_table(), self._vault_slugs(), [r["scene_id"] for r in rows]
        H = np.full((len(rows), len(slugs)), np.nan)
        for j, s in enumerate(slugs):
            col = t["H"][:, t["slugs"].index(s)]
            for i, sid in enumerate(sids):
                k = t["rows"].get(sid)
                if k is not None and col[k] != 255:
                    H[i, j] = float(self._cxn_on(col[k:k + 1])[0])
        A = self._cxg_rows(slugs, sids).astype(float) if slugs else np.zeros((len(rows), 0))
        scores, light, cm, out = self.picture_scores(), self._light_measures(), self.criteria_models(wait=False), {}
        for i, (sid, r) in enumerate(zip(sids, rows)):
            lit = light.get(self._pic_key(r)) or {}
            v = [float(x) for a in READS if cm[a]["used"] and (x := cm[a]["scores"].get(sid)) is not None]
            pic = (scores.get(sid) or {}).get("score")
            out[sid] = {"h": {s: float(x) for s, x in zip(slugs, H[i]) if np.isfinite(x)}, "a": {s: round(float(x), 4) for s, x in zip(slugs, A[i]) if np.isfinite(x)},
                        "pic": None if pic is None else float(pic), "light": [None if (x := lit.get(k)) is None else float(x) for k in LIGHT], "read": float(np.mean(v)) if v else None}
        return out

    def _vault_score(self, rows, idx, taste, tsig, was) -> dict:
        """Scenes you turned down and deleted are scored along, by what was known of them: what's left
        is judged as before, and the line stays where it was."""
        mom, bar, of = self._vault_moments(rows, idx, taste, tsig, was)
        rows = [r for r in rows if r["scene_id"] in mom and self._people(r)]
        gone = {s: g for s, g in self._vault_gone({r["scene_id"] for r in self._vault_rows()}).items() if g["raw"] and self._people(g)}
        raw = {**self._vault_raw(rows), **{s: g["raw"] for s, g in gone.items()}}
        mom.update({s: g["raw"] for s, g in gone.items()})
        rows = [*rows, *({**g, "scene_id": s} for s, g in gone.items())]
        sids = [r["scene_id"] for r in rows]
        who = [[p for p, _ in self._people(r)] for r in rows]
        tier = np.array([r["tier"] for r in rows], dtype=object)
        live = tier != "rejected"
        length = np.array([float(r.get("duration") or np.nan) for r in rows])
        reg, men = self._cx_reg(), self._vault_men() | {p for g in gone.values() for p in g["men"]}

        def table(which, cols):
            return np.array([[np.nan if (x := raw[s][which].get(c)) is None else x for c in cols] for s in sids], float).reshape(len(sids), len(cols))

        # your concepts
        slugs = self._vault_slugs()
        H, A = table("h", slugs), table("a", slugs)
        best = np.isin(tier, ("legendaire", "merveilleuse"))
        worth = vt.Worth(H, best, np.isin(tier, ("exceptionnelle", "rejected")), who)

        keep = np.flatnonzero(live)                                       # (rejects only teach what a concept is worth)
        sids, who, best, length, H, A = [sids[i] for i in keep], [who[i] for i in keep], best[keep], length[keep], H[keep], A[keep]
        c, c_known, by = vt.concepts(H, A, [reg[s].get("bucket") for s in slugs], worth, who, length) if slugs else (np.full(len(sids), vt.MID), np.zeros(len(sids)), H)
        n, top5, spread = (np.array([float(mom[s][k]) for s in sids]) for k in ("n", "best", "spread"))
        m, _ = vt.great_moments(n, top5, spread, length)

        # the picture, and its light
        crit = self.performer_criteria()
        pic, reads = (np.array([np.nan if raw[s][k] is None else raw[s][k] for s in sids], float) for k in ("pic", "read"))
        L = np.array([[np.nan if x is None else x for x in raw[s]["light"]] for s in sids], float).reshape(-1, len(LIGHT))
        lit = vt.lit_like(L, best)
        q, q_known = vt.picture(pic, lit)

        # the performer: one row for each of them
        group = np.array([len(w) >= GROUP for w in who], bool)
        both = (c + m) / 2
        theirs: dict[str, list[int]] = {}
        for i, w in enumerate(who):
            if not group[i]:
                for p in w:
                    theirs.setdefault(p, []).append(i)

        def rated(ps):
            v = [np.mean(x) for p in ps if (x := [float(crit[p][a]) for a in READS if (crit.get(p) or {}).get(a) is not None])]
            return (max(v) + 1) / 3 if v else np.nan

        pair, R, B, F = [], [], [], []
        for i, w in enumerate(who):
            for p in ["group"] if group[i] else w:
                pair.append((i, p))
                R.append(rated(w if group[i] else [p]))
                rest = [k for k in theirs.get(p, ()) if k != i]
                B.append(both[i] - float(np.median(both[rest])) if len(rest) >= 3 else np.nan)
                F.append(np.nan if group[i] else 1.0 if not [x for x in w if x != p and x not in men] else 0.6)
        at = np.array([i for i, _ in pair], int)
        f, f_known = vt.performer(reads[at] if len(at) else np.zeros(0), np.array(R, float), np.array(B, float), np.array(F, float))
        scenes, out = {}, {}
        for i, s in enumerate(sids):
            if s in gone:
                scenes[s] = out[s] = {"c": round(float(c[i]), 4), "m": round(float(m[i]), 4), "q": round(float(q[i]), 4), "p": {}, "beats": {}}
                continue
            has = np.flatnonzero(np.nan_to_num(H[i]) > 0) if slugs else []
            scenes[s] = {**mom[s], "c": round(float(c[i]), 4), "m": round(float(m[i]), 4), "q": round(float(q[i]), 4), "p": {}, "beats": {},
                         "has": [slugs[j] for j in sorted(has, key=lambda j: -by[i, j])],
                         "pic": None if not np.isfinite(pic[i]) else round(float(pic[i])), "lit": None if not np.isfinite(lit[i]) else round(float(lit[i]), 2),
                         "read": None if not np.isfinite(reads[i]) else round(float(reads[i]), 2), "ck": bool(c_known[i] > 0), "qk": round(float(q_known[i]), 2)}
        for (i, p), x, b in zip(pair, f, B):
            scenes[sids[i]]["p"][p] = round(float(x), 4)
            if np.isfinite(b):
                scenes[sids[i]]["beats"][p] = round(float(b), 3)
        for s in out:
            scenes.pop(s).pop("beats")
        return {"scenes": scenes, "gone": out, "bar": bar, "bar_of": of, "men": sorted(men & set(theirs))}

    def _vault_suggest(self) -> dict | None:
        say = sorted(((v["at"], s, v) for s, v in self.store().map_all("vault_say").items() if v.get("first") and v.get("parts")), key=lambda x: x[:2])
        if not say:
            return None
        got = vt.suggest(np.array([v["parts"] for _, _, v in say], float), np.array([v["first"] == "yes" for _, _, v in say]),
                         np.array([str(v.get("pid")) for _, _, v in say]), self._vault_balance())
        return got if got and got["balance"] != self._vault_balance() else None

    def _vault_news(self, d: dict) -> None:
        """New scenes by someone whose list you've started: you're told."""
        st = self.store()
        rounds, say = st.map_all("vault_round"), st.map_all("vault_say")
        if not rounds:
            return
        L = self._vault_lists()
        twins = {}                                                        # copies of one you've judged aren't new
        for g in (self.cached_duplicates() or {}).get("groups") or []:
            ids = [r["scene_id"] for r in g["scenes"]]
            if any((say.get(s) or {}).get("say") for s in ids):
                twins.update(dict.fromkeys(ids))
        add = {}
        for s, since in d["seen"].items():
            if s not in L["ok"] or not isinstance(since, dict) or not any(since.values()) or s in say or s in twins:
                continue
            for p in self._vault_totals(d, s):
                t = since.get(p, 0)
                if p == "group" or t <= 0:
                    continue
                r = add.get(p) or rounds.get(p)
                if r is not None and t > r["at"] and s not in r["ids"] + r.get("more", []) + r.get("new", []):
                    add[p] = {**r, "new": [*r.get("new", []), s]}
        if add:
            st.map_set_many("vault_round", add)

    def _vault_note_size(self) -> None:
        n, size, _ = self._vault_size()
        days, day = self.store().map_all("vault_days"), _dt.date.today().isoformat()
        if not days:                                                      # what it was before: growth is counted from here
            self.store().map_set("vault_days", (_dt.date.today() - _dt.timedelta(days=1)).isoformat(), [n, size])
        elif days[max(days)] != [n, size]:
            self.store().map_set("vault_days", day, [n, size])

    # --- whose list has what ----------------------------------------------------------------------------

    def _vault_totals(self, d: dict, sid: str) -> dict[str, float]:
        """{performer: the scene's score out of 100}, by your balance."""
        x = d["scenes"].get(sid) or (d.get("gone") or {}).get(sid)
        if x is None:
            return {}
        w = vt.share(self._vault_balance())
        return {p: float(100 * (w[0] * x["c"] + w[1] * x["m"] + w[2] * v + w[3] * x["q"])) for p, v in x["p"].items()}

    def _vault_lists(self) -> dict:
        """Everything as it stands: {"who": performer → {"ids" their list, "open", "judged", "new", …},
        "line", "counted": everyone with a scene of their own, "ok": scenes that can be asked about}. Remembered until something changes."""
        d, st = self._vault_read(), self.store()
        rows = self._catalogue_all()
        key = (id(d), id(rows), len(rows), self.__dict__.get("_cat_ver", 0), self.__dict__.get("_cat_edit_seq", 0),
               *(st.version(k) for k in ("vault_say", "vault_round", "vault_set", "top_stays", "vault_gone")))
        hit = self.__dict__.get("_vault_lists_c")
        if hit is not None and hit[0] == key:
            return hit[1]
        out = self._vault_lists_raw(d, rows)
        self._vault_lists_c = (key, out)
        return out

    def _vault_lists_raw(self, d: dict, rows: list[dict]) -> dict:
        st = self.store()
        say, rounds, stays = st.map_all("vault_say"), st.map_all("vault_round"), st.map_all("top_stays")
        rows = [r for r in rows if not (st.map_get("vault_gone", r["scene_id"]) or {}).get("gone")]
        by = {r["scene_id"]: r for r in rows}
        said = {s for s, v in say.items() if v.get("say")}
        ok, inn, leg, mer, mer_who, tot, every = set(), {}, [], [], set(), {}, []
        scenes, men = d.get("scenes") or {}, set(d.get("men") or ())
        for s, x in scenes.items():
            r = by.get(s)
            if r is None or r["tier"] == "rejected" or r.get("vr"):
                continue
            pids = [p for p, _ in self._people(r)]
            group = len(pids) >= GROUP
            t = self._vault_totals(d, s)
            t = {p: t[p] for p in (["group"] if group else pids) if p in t}      # (credits changed since: only where it still belongs)
            if not t:
                continue
            tot[s], top = t, max(t.values())
            every.append(top)
            if r["tier"] == "merveilleuse":
                mer.append(top)
                mer_who |= set(pids)
                if s not in said:                                        # in already, by another way
                    for p in pids if not group else ():
                        inn[p] = inn.get(p, 0) + 1
                    continue
            elif r["tier"] == "legendaire":
                leg.append(top)
            if s not in stays or s in said:
                ok.add(s)
        old: dict[str, list[str]] = {}                                       # turned down and deleted: judged, and still theirs
        gone = self._vault_gone(by)
        for s, g in gone.items():
            pids, t = [p for p, _ in self._people(g)], self._vault_totals(d, s)
            men |= set(g["men"])
            for p in ["group"] if len(pids) >= GROUP else pids:
                old.setdefault(p, []).append(s)
            if t:
                every.append(max(t.values()))
                if g["tier"] == "legendaire":
                    leg.append(every[-1])
        line = vt.line(np.array(leg), np.array(mer), len(mer_who), np.array(every))
        theirs: dict[str, list[tuple[float, str]]] = {}
        for s in ok:
            for p, v in tot[s].items():
                theirs.setdefault(p, []).append((v, s))
        names = dict(x for r in [*gone.values(), *rows] for x in self._people(r))
        who = {}
        for p in {*theirs, *rounds, *inn, *old}:                                   # (`inn`: all theirs may be in already)
            if p != "group" and p not in names:
                continue
            mine = [s for _, s in sorted(theirs.get(p, ()), key=lambda x: (-x[0], x[1]))]
            r = rounds.get(p)
            new = (r or {}).get("new", [])
            asked = list(dict.fromkeys([*((*r["ids"], *r.get("more", ()), *new) if r else ()), *mine, *old.get(p, ())]))      # all of theirs, whatever the number
            here, newer, later = set(mine), set(new), {s: i for i, s in enumerate((r or {}).get("later", []))}
            asks = [s for s in asked if s in here or s in said]            # rejected, gone, or Merveilleuse some other way: settled
            part = {s: i // TEN for i, s in enumerate(asked)}
            left = sorted((s for s in asks if s not in said), key=lambda s: (s in later, later.get(s, 0), -1 if s in newer else part[s], zlib.crc32(f"{p}:{s}".encode())))
            open_ = set(left)
            who[p] = {"ids": asked, "asks": asks, "open": left, "new": [s for s in new if s in open_], "started": r is not None, "gone": len(old.get(p, ())),
                      "in": inn.get(p, 0) + sum(s in said and by[s]["tier"] == "merveilleuse" for s in mine),
                      "best": max((tot[s][p] for s in mine if s not in said), default=0.0), "scenes": len(mine) + inn.get(p, 0), "name": "Group scenes" if p == "group" else names[p]}
        counted = sorted(p for p, x in who.items() if p != "group" and p not in men and (x["scenes"] or x["gone"]))
        return {"who": who, "line": line, "counted": counted, "ok": ok, "tot": tot, "by": by, "said": said}

    # --- read ---------------------------------------------------------------------------------------------

    def _vault_size(self) -> tuple[int, int, float]:
        rows = [r for r in self._catalogue_all() if r["tier"] == "merveilleuse"]
        return len(rows), sum(int(r.get("size") or 0) for r in rows), sum(float(r.get("duration") or 0) for r in rows) / 3600

    def _vault_progress(self, L: dict | None = None) -> dict:
        L = L or self._vault_lists()
        every, left, done = set(), set(), 0
        for p in L["counted"]:
            x = L["who"][p]
            every.update(x["ids"])
            left.update(x["open"])
            done += not x["open"]
        n, size, hours = self._vault_size()
        days, week = self.store().map_all("vault_days"), (_dt.date.today() - _dt.timedelta(days=7)).isoformat()
        before = [d for d in days if d <= week]
        base = days[max(before)] if before else [0, 0] if not days else days[min(days)]
        judged = len(every) - len(left)
        return {"pct": 100 if every and not left else int(1000 * judged / len(every)) / 10 if every else 0, "judged": judged, "total": len(every),
                "done": done, "performers": len(L["counted"]), "new": len({s for x in L["who"].values() for s in x["new"]}), "out": self._vault_out_size(),
                "size": {"n": n, "bytes": size, "hours": round(hours, 1), "grew": size - base[1], "since": None if before or not days else min(days)}}

    def _vault_next(self, L: dict) -> dict | None:
        """Where to carry on: the scene you were on (`here`), or what comes after it. The page goes by its
        own order for who's next, from who you were on last (`after`)."""
        at, who = self.store().map_get("vault_set", "at") or {}, L["who"]
        p = str(at.get("pid") or "")
        if p in who and who[p]["open"]:
            s, same = str(at.get("scene_id")), str(at.get("scene_id")) in who[p]["open"]
            return {"pid": p, "name": who[p]["name"], "scene_id": s if same else who[p]["open"][0], "t": at.get("t") if same else None, "again": True, "here": True, "after": None}
        p = next((x for x in self._vault_order(L) if who[x]["open"] and x in set(L["counted"])), None)
        return None if p is None else {"pid": p, "name": who[p]["name"], "scene_id": who[p]["open"][0], "t": None, "again": bool(at), "here": False, "after": str(at["pid"]) if at.get("pid") else None}

    def _vault_order(self, L: dict) -> list[str]:
        counted = set(L["counted"])

        def key(p):
            x = L["who"][p]
            return (not x["open"], not (x["started"] and x["open"]), p not in counted, -x["best"], x["name"])
        return sorted((p for p in L["who"] if p != "group"), key=key)

    def vault_new(self) -> int:
        """The tab's badge: how many new scenes there are by those you've started."""
        if not self.store().map_all("vault_round") or not self._vault_read():
            return 0
        return len({s for x in self._vault_lists()["who"].values() for s in x["new"]})

    def vault(self) -> dict:
        d = self._vault_read()
        if not d:
            return {"ready": False, "balance": self._vault_balance(), "names": NAMES}
        L = self._vault_lists()
        counted = set(L["counted"])

        def one(p):
            x = L["who"][p]
            n, left = len(x["asks"]), len(x["open"])
            return {"id": p, "name": x["name"], "n": n, "judged": n - left, "in": x["in"], "new": len(x["new"]), "scenes": x["scenes"], "counts": p in counted,
                    "photo": 0 if p == "group" else self.performer_photo_version(p),
                    "state": "done" if not left else "going" if x["started"] else "fresh"}

        days = sorted(self.store().map_all("vault_days").items())
        sg = d.get("suggest")
        shown, men, unnamed, waiting = [p for p in self._vault_order(L) if L["who"][p]["asks"] or L["who"][p]["in"]], self._vault_men(), 0, set()
        for s, r in L["by"].items():
            if r.get("vr") or r["tier"] == "rejected":
                continue
            who = [p for p, _ in self._people(r)]
            unnamed += not who
            if len(who) < GROUP and s not in d["scenes"]:                         # nothing to go by yet
                waiting.update(who)
        return {"ready": True, **self._vault_progress(L), "next": self._vault_next(L), "balance": self._vault_balance(), "names": NAMES, "check": self.vault_check_counts(L),
                "suggest": sg if sg and sg["balance"] != self._vault_balance() else None, "days": [[k, *v] for k, v in days][-400:],
                "list": [one(p) for p in shown], "unnamed": unnamed, "waiting": len(waiting - men - set(shown)),
                "group": one("group") if "group" in L["who"] and L["who"]["group"]["asks"] else None}

    def _vault_file(self, r: dict, x: dict) -> dict:
        """Only what's on the tin. `x`: what's in the vault's file on it."""
        times = x.get("at") or []
        pic = (self.picture_scores().get(r["scene_id"]) or {}).get("score")
        pic = x.get("pic") if pic is None else pic
        return {"scene_id": r["scene_id"], "title": r["title"], "date": r.get("date") or "", "studio": r.get("studio") or "", "performers": [n for _, n in self._people(r)][:6], "duration": r.get("duration"),
                "size": r.get("size"), "res": (r.get("quality") or {}).get("res"), "pic": None if pic is None else round(pic), "moments": times, "thumbs": [f"/api/frame?key={x['key']}&t={t:g}" for t in times[:4]], "stream": self.stream_url(r["scene_id"], start=0)}

    def _vault_card(self, sid: str, pid: str, L: dict, d: dict, row: dict | None = None) -> dict:
        """One scene as you may see it: before your answer, only what's on the tin."""
        r, x, v = L["by"].get(sid) or row, d["scenes"].get(sid) or {}, self.store().map_get("vault_say", sid) or {}
        out = {**self._vault_file(r, x), "pid": pid, "new": sid in L["who"].get(pid, {}).get("new", ()), "say": v.get("say")}
        if v.get("say"):
            out["seen"] = self._vault_reveal(sid, pid, L, d)
        return out

    def _vault_reveal(self, sid: str, pid: str, L: dict, d: dict) -> dict | None:
        """What Peaks made of it. Only for one you've answered."""
        x = d["scenes"].get(sid)
        p = pid if x and pid in x["p"] else next(iter(x["p"]), None) if x else None
        if p is None:
            return None
        score, reg, why = self._vault_totals(d, sid)[p], self._cx_reg(), []
        names = [reg[s].get("name", s) for s in x["has"] if s in reg and not reg[s].get("off")]
        if x["ck"]:
            why.append(f"{len(names)} of your concepts" + (": " + ", ".join(names[:4]) if names else ""))
        why.append(f"{x['n'] or 'No'} standout moment{'' if x['n'] == 1 else 's'}" + ({0: ", most in the first third", 1: ", most in the middle", 2: ", best in the last third"}.get(x["third"], "") if x["n"] > 2 else ""))
        b = x["beats"].get(p)
        if b is not None and abs(b) >= 0.08:
            why.append("Better than their usual scene" if b > 0 else "Weaker than their usual scene")
        if x["lit"] is not None and (x["lit"] >= 0.75 or x["lit"] <= 0.25):
            why.append("Lit like your best scenes" if x["lit"] >= 0.75 else "Lit unlike your best scenes")
        unknown = [n for n, k in (("concepts", x["ck"]), ("picture", x["pic"] is not None), ("lighting", x["lit"] is not None)) if not k]
        parts = {"concepts": x["c"], "moments": x["m"], "performer": x["p"][p], "picture": x["q"]}
        return {"score": round(score), "above": score >= L["line"], "parts": {k: round(100 * v) for k, v in parts.items()}, "why": why, "unknown": unknown}

    def vault_of(self, pid: str) -> dict:
        """One performer's list ("group": the group scenes; "new": what's new for everyone you've started)."""
        d = self._vault_read()
        if not d:
            raise LookupError("the vault is still being worked out")
        L = self._vault_lists()
        if pid == "new":
            open_ = {}
            for p in self._vault_order(L):
                for s in L["who"][p]["new"]:
                    open_.setdefault(s, p)
            return {"id": "new", "name": "New scenes", "items": [self._vault_card(s, p, L, d) for s, p in open_.items()], "done": False, "in": None, "photo": 0, "names": NAMES, "progress": self._vault_progress(L)}
        x = L["who"].get(str(pid))
        if x is None:
            raise LookupError("no scenes for the vault by that performer")
        judged = [s for s in x["asks"] if s in L["said"] and s in L["by"]]
        done = bool(x["asks"]) and not x["open"]
        cards = [self._vault_card(s, pid, L, d) for s in [*x["open"], *judged]]
        out = {"id": str(pid), "name": x["name"], "photo": 0 if pid == "group" else self.performer_photo_version(str(pid)), "done": done, "in": x["in"], "names": NAMES, "progress": self._vault_progress(L)}
        if done:                                                     # nothing left to give away: best first, and where Peaks would have stopped
            cards.sort(key=lambda c: -(c["seen"] or {}).get("score", 0))
            seen = [c for c in cards if c["seen"]]
            out.update(line=round(L["line"]), agreed=sum(c["seen"]["above"] == (c["say"] == "yes") for c in seen), of=len(seen))
        return {**out, "items": cards}

    # --- what you do -------------------------------------------------------------------------------------------

    def _vault_start(self, pid: str, L: dict) -> dict:
        """The performer's list, fixed from now on."""
        r = self.store().map_get("vault_round", pid)
        if r is None:
            x = L["who"][pid]
            r = {"ids": list(x["ids"]), "new": [], "later": [], "at": time.time()}
            self.store().map_set("vault_round", pid, r)
        return r

    def _vault_check(self, pid: str, sid: str) -> dict:
        L = self._vault_lists()
        x = L["who"].get(str(pid))
        if x is None or sid not in x["asks"] or sid not in L["by"]:
            raise LookupError("that scene isn't on this list any more")
        return L

    def vault_answer(self, pid: str, scene_id: str, say: str, by: str | None = None) -> dict:
        """`say`: yes (it becomes a Merveilleuse), no (it stays what it is, and isn't asked again), or undo.
        `by`: where you said it, "phone" or "desk"."""
        if say not in ("yes", "no", "undo"):
            raise ValueError("say yes, no or undo")
        pid, sid, st = str(pid), str(scene_id), self.store()
        with self._vault_lock():
            L, d = self._vault_check(pid, sid), self._vault_read()
            was = st.map_get("vault_say", sid) or {}
            now = {"yes": "yes", "no": "no", "undo": None}[say]
            if was.get("say") == now:
                return self._vault_after(pid, sid, L["by"].get(sid))
            rec = {**was, "say": now, "pid": was.get("pid") or pid, "at": time.time(), **({"by": by} if now == "yes" and by in ("phone", "desk") else {})}
            tier = L["by"][sid]["tier"]
            if now == "yes" and tier != "merveilleuse":
                rec["prev"] = self.grade_scene(sid, "merveilleuse", source="vault")["previous"]
            elif was.get("say") == "yes" and was.get("prev") and tier == "merveilleuse":      # (graded again since: that stands)
                self.restore_scene_grade(sid, **{k: was["prev"].get(k) for k in ("rating100", "o_counter", "tag_ids", "organized")})
                rec.pop("prev", None)
            x = d["scenes"].get(sid)
            if now and not was.get("first") and x:
                p = pid if pid in x["p"] else next(iter(x["p"]))
                rec.update(first=now, parts=[x["c"], x["m"], x["p"][p], x["q"]], above=bool(L["tot"].get(sid, {}).get(p, 0) >= L["line"]))
            self._vault_start(pid, L)
            st.map_set("vault_say", sid, rec)
            if sid in st.map_all("vault_keep"):                       # (kept when you'd said no before: asked again)
                st.map_delete("vault_keep", sid)
            self._vault_note_size()
        return self._vault_after(pid, sid, L["by"].get(sid))

    def vault_no(self, pid: str, scene_id: str) -> dict:
        """A first "Not this one": nothing changes in Stash, so nothing else has to be worked out again."""
        if (self.store().map_get("vault_say", str(scene_id)) or {}).get("say") == "yes":
            raise ValueError("it's in the vault: undo that first")
        return self.vault_answer(pid, scene_id, "no")

    def _vault_after(self, pid: str, sid: str, row: dict | None = None) -> dict:
        """`row`: the scene as it was, for when the library's list hasn't got it just now."""
        L, d = self._vault_lists(), self._vault_read()
        return {"item": self._vault_card(sid, pid, L, d, row), "progress": self._vault_progress(L)}

    def vault_later(self, pid: str, scene_id: str) -> dict:
        """Not now: to the end of the performer's list."""
        pid, sid = str(pid), str(scene_id)
        with self._vault_lock():
            r = self._vault_start(pid, self._vault_check(pid, sid))
            self.store().map_set("vault_round", pid, {**r, "later": [*(s for s in r.get("later", []) if s != sid), sid]})
        return {"scene_id": sid}

    def vault_place(self, pid: str, scene_id: str, t: float | None) -> dict:
        """Where you are, to carry on from on any device."""
        self._vault_check(str(pid), str(scene_id))
        self.store().map_set("vault_set", "at", {"pid": str(pid), "scene_id": str(scene_id), "t": None if t is None else round(max(0.0, float(t)), 1), "at": time.time()})
        return {"ok": True}

    def vault_set_balance(self, balance: dict) -> dict:
        try:
            b = {a: int(balance[a]) for a in vt.AREAS}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("a balance has a number for each of " + ", ".join(vt.AREAS)) from exc
        if min(b.values()) < 0 or max(b.values()) > 100 or not sum(b.values()):
            raise ValueError("each is 0 to 100, and not all of them 0")
        self.store().map_set("vault_set", "balance", b)
        return self.vault()

    # --- looking after it -----------------------------------------------------------------------------------------

    def vault_measure_ids(self) -> list[str]:
        """Scenes near the line, best first: their picture and light are measured before the rest."""
        L = self._vault_lists()
        hit = self.__dict__.get("_vault_near")
        if hit is None or hit[0] is not L:
            top = {s: max(L["tot"][s].values()) for x in L["who"].values() for s in x["ids"] if s in L["tot"]}
            hit = self._vault_near = (L, sorted((s for s, v in top.items() if v >= L["line"] - NEAR), key=lambda s: (-top[s], s)))
        return hit[1]

    def vault_picture_ids(self) -> list[str]:
        """Whose picture is measured before the rest, for the score on every file: all you still have to judge,
        the performers you've started first, best first; then what else is near the line."""
        L = self._vault_lists()
        hit = self.__dict__.get("_vault_pics")
        if hit is None or hit[0] is not L:
            first: dict[str, bool] = {}
            for x in L["who"].values():
                for s in x["open"]:
                    first[s] = first.get(s, False) or x["started"]
            order = sorted(first, key=lambda s: (not first[s], -max(L["tot"][s].values()), s))
            hit = self._vault_pics = (L, list(dict.fromkeys([*order, *self.vault_measure_ids()])))
        return hit[1]

    def vault_carry(self, gone: list[str], keep: str) -> None:
        """A better copy of a scene you've judged: your answer is about the scene, so it moves along."""
        st = self.store()
        with self._vault_lock():
            say = st.map_all("vault_say")
            old = next((say[str(s)] for s in gone if (say.get(str(s)) or {}).get("say")), None)
            if old and not (say.get(str(keep)) or {}).get("say"):
                was = {k: old["prev"].get(k) for k in ("rating100", "o_counter", "organized")} if old.get("prev") else old.get("was")
                st.map_set("vault_say", str(keep), {**{k: v for k, v in old.items() if k != "prev"}, **({"was": was} if was else {})})
                if any(str(s) in st.map_all("vault_keep") for s in gone):
                    st.map_set("vault_keep", str(keep), time.time())
                swap = {str(s): str(keep) for s in gone}
                for p, r in list(st.map_all("vault_round").items()):
                    n = {k: list(dict.fromkeys(swap.get(s, s) for s in r.get(k, []))) for k in ("ids", "more", "new", "later")}
                    if any(n[k] != r.get(k, []) for k in n):
                        st.map_set("vault_round", p, {**r, **n})
