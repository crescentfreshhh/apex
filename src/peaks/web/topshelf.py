"""What makes a Merveilleuse: how the few at the very top differ from your Légendaires, in the picture,
the light, who's in it, your concepts, the sound and the rest. The comparing is `peaks.topshelf`.

It says as much as the number of them allows: facts about each one first, early signs from
EARLY, findings from FULL. The list of Légendaires that share the traits only shows once the
traits pick out Merveilleuses by performers they weren't learned from.

Worked out in the background (`highlights_warm`) and kept in state/topshelf.json; a page only
reads it. Flat scenes only. Nothing here grades anything, or is a suggested grade.
"""

from __future__ import annotations

import json
import time

import numpy as np

from .. import topshelf as ts

GROUPS = {"performer": "Performer", "body": "Body", "outfit": "Outfit", "action": "Action", "light": "Lighting", "picture": "Picture", "sound": "Sound"}
# key: (what you'd tap for it, where it's shown, more of it, less of it)
TRAITS = {
    "eff_h": ("picture", "picture", "More real detail", "Less real detail"),
    "sharp": ("picture", "picture", "Sharper", "Less sharp"),
    "noise": ("picture", "picture", "Grainier", "Less grainy"),
    "block": ("picture", "picture", "More compression damage", "Less compression damage"),
    "mbps": ("picture", "picture", "Higher bitrate", "Lower bitrate"),
    "fps": ("picture", "picture", "Higher frame rate", "Lower frame rate"),
    "pic": ("picture", "picture", "Better picture, by your own scale,", "Weaker picture, by your own scale,"),
    "bright": ("light", "light", "Brighter", "Darker"),
    "contrast": ("light", "light", "More contrast", "Less contrast"),
    "warm": ("light", "light", "Warmer light", "Cooler light"),
    "colour": ("light", "light", "Richer colour", "More muted colour"),
    "hard": ("light", "light", "Harder light", "Softer light"),
    "stand": ("light", "light", "Middle of the picture lit more", "Middle of the picture lit less"),
    "record": ("performer", "performer", "Performers you grade higher", "Performers you grade lower"),
    "face": ("performer", "performer", "A face you rate higher", "A face you rate lower"),
    "body": ("body", "performer", "A body you rate higher", "A body you rate lower"),
    "act": ("action", "performer", "A performer whose action you rate higher", "A performer whose action you rate lower"),
    "people": ("performer", "performer", "More people in it", "Fewer people in it"),
    "loud": ("sound", "sound", "Louder peaks", "Quieter peaks"),
    "build": ("sound", "sound", "Gets louder towards the end, more", "Gets louder towards the end, less"),
    "busy": ("sound", "sound", "More going on in the sound", "Less going on in the sound"),
    "studio": (None, "rest", "Studios you grade higher", "Studios you grade lower"),
    "length": (None, "rest", "Longer", "Shorter"),
    "year": (None, "rest", "Newer", "Older"),
}
ENOUGH = 40                # Légendaires to compare with
LIST, EACH = 24, 3         # how long the list is, and scenes in it by the same performer
RARE = 0.15                # a concept worth saying a scene has: this few of your Légendaires do
FAR = 0.4                  # a fact about one scene: beyond 9 in 10 of them
BUCKET = {"looks": ("body",), "outfit": ("outfit",), "action": ("action",)}


class TopShelfMixin:
    def _top_path(self):
        return self._state_dir() / "topshelf.json"

    def _top_read(self) -> dict:
        p = self._top_path()
        try:
            st = p.stat().st_mtime_ns
            hit = self.__dict__.get("_top_mem")
            if hit is None or hit[0] != (str(p), st):
                hit = self._top_mem = ((str(p), st), json.loads(p.read_text()))
            return hit[1]
        except (OSError, ValueError):
            return {}

    # --- what you said ---------------------------------------------------------------------

    def _top_row(self, sid: str, tier: str) -> dict:
        row = next((r for r in self._catalogue_all() if r["scene_id"] == str(sid)), None)
        if row is None:
            raise LookupError("no such scene")
        if row["tier"] != tier or row.get("vr"):
            raise ValueError(f"that scene isn't a flat {self.tier_display_names().get(tier, tier)}")
        return row

    def topshelf_why(self, scene_id: str, what: list[str]) -> dict:
        """What tipped this Merveilleuse: any of GROUPS (none: forget the answer)."""
        got = [g for g in GROUPS if g in {str(x) for x in what}]
        if len(got) != len({str(x) for x in what}):
            raise ValueError("what tipped it is any of " + ", ".join(GROUPS))
        sid = str(scene_id)
        if got:
            self._top_row(sid, "merveilleuse")
            self.store().map_set("top_why", sid, {"what": got, "at": time.time()})
        else:
            self.store().map_delete("top_why", sid)
        return {"scene_id": sid, "what": got}

    def topshelf_stays(self, scene_id: str, on: bool = True) -> dict:
        """This one stays Légendaire: off the list for good (or back on it)."""
        sid = str(scene_id)
        if on:
            self._top_row(sid, "legendaire")
            self.store().map_set("top_stays", sid, {"at": time.time()})
        else:
            self.store().map_delete("top_stays", sid)
        return {"scene_id": sid, "stays": bool(on)}

    # --- what's known about each scene -------------------------------------------------------

    def _top_scenes(self) -> tuple[list[dict], np.ndarray]:
        """Your flat Légendaires and Merveilleuses, and which are the latter."""
        rows = [r for r in self._catalogue_all() if r["tier"] in ("legendaire", "merveilleuse") and not r.get("vr")]
        return rows, np.array([r["tier"] == "merveilleuse" for r in rows], bool)

    def _top_sig(self, rows, top) -> str:
        mine = [r for r, t in zip(rows, top) if t]
        pics, light = self._pic_measures(), self._light_measures()
        seen = [(self._pic_key(r) in pics, self._pic_key(r) in light) for r in rows]
        why, stays = self.store().map_all("top_why"), self.store().map_all("top_stays")
        crit = self.performer_criteria()
        return self._hl_hash(
            sorted((r["scene_id"], tuple((why.get(r["scene_id"]) or {}).get("what") or ())) for r in mine),
            sorted(r["scene_id"] for r, t in zip(rows, top) if not t), sorted(stays),
            [s for s, t in zip(seen, top) if t], sum(a for a, _ in seen) // 25, sum(b for _, b in seen) // 25,       # (measuring goes on for days)
            self._cxg_stamp(), sorted(self._cx_off()), sorted((p, e.get("face"), e.get("body"), e.get("action")) for p, e in crit.items()), sorted(self._excluded_performers()), 2)

    def _top_sound(self, sid: str):
        """(how far the peaks rise above the rest, does it get louder, how busy), once per hearing."""
        idx = self._hl_loaded(self._model_name())            # (never builds the index)
        key = idx.sid_key.get(sid) if idx is not None else None
        if not key:
            return None
        memo = self.__dict__.setdefault("_top_sound_memo", {})
        if (sid, key) not in memo:
            s, out = self._sound_load_raw(sid), None
            if s is not None and len(s[0]) >= 20:
                loud, t = s[1][:, 0].astype(float), (s[0] - s[0][0]) / max(float(s[0][-1] - s[0][0]), 1e-9)
                on = loud > np.percentile(loud, 5)
                out = (float(np.percentile(loud, 95) - np.median(loud)), float(np.polyfit(t[on], loud[on], 1)[0]) if on.sum() > 10 else np.nan,
                       float(s[1][:, 1].mean()))
            memo[(sid, key)] = out
        return memo[(sid, key)]

    def _top_records(self) -> tuple[dict, dict]:
        """How many scenes you graded, and how many Légendaire or better, by performer and by studio."""
        from ..tiers import is_top

        perf, studio = {}, {}
        for r in self._catalogue_all():
            if r.get("vr") or r["tier"] not in ("rejected", "exceptionnelle", "legendaire", "merveilleuse"):
                continue
            for d, ks in ((perf, r.get("performer_ids") or []), (studio, [r.get("studio")])):
                for k in filter(None, ks):
                    n = d.setdefault(str(k), [0, 0])
                    n[0] += 1
                    n[1] += is_top(r["tier"])
        return perf, studio

    def _top_table(self, rows) -> tuple[list[dict], np.ndarray]:
        """(the traits, scene × trait), nan where it isn't known."""
        pics, light, scores = self._pic_measures(), self._light_measures(), self.picture_scores()
        perf, studio = self._top_records()
        crit = self.performer_criteria()
        keys = list(TRAITS)
        X = np.full((len(rows), len(keys)), np.nan)

        usual = [sum(g for _, g in d.values()) / max(sum(n for n, _ in d.values()), 1) for d in (studio, perf)]

        def without(d, k):                       # the record apart from this scene, which is one of the good ones
            n, good = d.get(str(k), (0, 0))
            return (good - 1 + 2.0 * usual[d is perf]) / (n - 1 + 2.0) if n >= 3 else np.nan

        def best(xs):
            xs = [x for x in xs if x is not None and np.isfinite(x)]
            return max(xs) if xs else np.nan

        for i, r in enumerate(rows):
            sid, q, k = r["scene_id"], r.get("quality") or {}, self._pic_key(r)
            m, li, ids = pics.get(k) or {}, light.get(k) or {}, [str(p) for p in r.get("performer_ids") or []]
            m, li = ({} if d.get("error") else d for d in (m, li))
            snd = self._top_sound(sid) or (None,) * 3
            v = {**{a: m.get(a) for a in ("eff_h", "sharp", "noise", "block")}, "mbps": q.get("mbps"), "fps": q.get("fps"),
                 "pic": (scores.get(sid) or {}).get("score"), **{a: li.get(a) for a in ("bright", "contrast", "warm", "colour", "hard", "stand")},
                 "record": best(without(perf, p) for p in ids), **{a: best((crit.get(p) or {}).get(b) for p in ids) for a, b in (("face", "face"), ("body", "body"), ("act", "action"))},
                 "people": len(ids) or None, "loud": snd[0], "build": snd[1], "busy": snd[2], "studio": without(studio, r.get("studio")),
                 "length": r.get("duration"), "year": int(r["date"][:4]) if (r.get("date") or "")[:4].isdigit() else None}
            X[i] = [np.nan if v[a] is None else float(v[a]) for a in keys]
        cols = [{"key": a, "tap": (TRAITS[a][0],) if TRAITS[a][0] else (), "group": TRAITS[a][1]} for a in keys]
        t, reg = self._cxg_table(), self._cx_reg()
        slugs = [s for s in (t["slugs"] if t else []) if s in reg and s not in self._cx_off()]
        if slugs:
            from ..concept_grade import WHOLE

            A = self._cxg_rows(slugs, [r["scene_id"] for r in rows]).astype(float)
            B = self._cxg_rows([s + WHOLE for s in slugs], [r["scene_id"] for r in rows]).astype(float)
            X = np.concatenate([X, np.where(np.isfinite(A), A >= 0.5, np.nan), B], axis=1)
            for how in ("has", "much"):
                cols += [{"key": s, "how": how, "tap": BUCKET.get(reg[s].get("bucket"), ("body", "outfit", "action")), "group": reg[s].get("bucket") or "other"} for s in slugs]
        return cols, X

    # --- made behind the scenes --------------------------------------------------------------

    def topshelf_run(self) -> bool:
        """Compare again when your grades, your answers or what's known changed (→ did it?)."""
        from .. import atomic

        rows, top = self._top_scenes()
        was = self._top_read()
        if not top.any() and not was:
            return False
        sig = self._top_sig(rows, top)
        if was.get("sig") == sig:
            return False
        out = {"sig": sig, "at": time.time(), "n": int(top.sum()), "others": int((~top).sum()), "stage": "facts", "found": [], "scenes": [], "list": [], "held": None}
        if top.any() and (~top).sum() >= ENOUGH:
            self._top_compare(rows, top, out)
        p = self._top_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(p, out)
        return True

    def _top_compare(self, rows, top, out) -> None:
        cols, V = self._top_table(rows)
        sids = [r["scene_id"] for r in rows]
        many: dict[str, int] = {}
        for r in rows:
            for p, _ in self._people(r):
                many[p] = many.get(p, 0) + 1
        who = np.array([max((p for p, _ in self._people(r)), key=lambda p: (many[p], p), default="scene " + r["scene_id"]) for r in rows])
        length = V[:, list(TRAITS).index("length")]
        st, flat = ts.strata_of(length, top), np.zeros(len(rows), int)
        X = np.stack([ts.ranks(V[:, j], top, flat if c["key"] == "length" else st) for j, c in enumerate(cols)], axis=1)
        why = self.store().map_all("top_why")
        W = np.ones_like(X)
        for i in np.flatnonzero(top):
            said = (why.get(sids[i]) or {}).get("what")
            if said:
                W[i] = [1.0 if set(c["tap"]) & set(said) else ts.UNTOLD for c in cols]
        out["voices"] = len(np.unique(who[top]))
        names = [i for i, c in enumerate(cols) if "how" not in c]
        out["known"] = {g: round(float(np.isfinite(X[:, [i for i in names if cols[i]["group"] == g]]).any(axis=1).mean()), 3) for g in ("picture", "light", "sound")}

        def said_of(j) -> dict:
            """A trait as it's kept; words are put to it when it's read (names change)."""
            c = {k: v for k, v in cols[j].items() if k != "tap"}
            return {**c, "tap": list(cols[j]["tap"])}

        got = ts.compare(X, top, who, W)
        out["stage"], found = ts.findings(got, out["n"], out["voices"])
        seen: set = set()
        for j in found:
            c = cols[j]
            if c["key"] in seen or len(out["found"]) >= 12:
                continue
            seen.add(c["key"])
            has = np.isfinite(V[:, j])
            pick = np.flatnonzero(top & has)
            pick = pick[np.argsort(-X[pick, j] * np.sign(got["far"][j]), kind="stable")]
            out["found"].append({**said_of(j), "up": bool(got["far"][j] > 0), "far": round(float(got["far"][j]), 3), "sure": round(float(abs(got["z"][j]) / got["sure"]), 2),
                                 **({"in": round(float(np.mean(V[top & has, j])), 3), "others": round(float(np.mean(V[~top & has, j])), 3)} if "how" in c else {}),
                                 "scenes": self._top_one_each(pick, sids, who, 3)})
        # each one, as it is
        rare = {j for j, c in enumerate(cols) if c.get("how") == "has" and np.nan_to_num(np.nanmean(V[~top, j]) if np.isfinite(V[~top, j]).any() else 1.0, nan=1.0) <= RARE}
        for i in np.flatnonzero(top):
            odd = sorted((j for j in names if np.isfinite(X[i, j]) and abs(X[i, j]) >= FAR), key=lambda j: -abs(X[i, j]))[:5]
            out["scenes"].append({"scene_id": sids[i], "facts": [{**said_of(j), "up": bool(X[i, j] > 0), "far": round(float(X[i, j]), 3)} for j in odd]
                                  + [{**said_of(j), "others": round(float(np.nanmean(V[~top, j])), 3)} for j in sorted(rare, key=lambda j: np.nanmean(V[~top, j])) if V[i, j] == 1][:4]})
        if out["stage"] != "sure":
            return
        stays = np.isin(sids, list(self.store().map_all("top_stays"))) & ~top
        auc, need = ts.held_out(X, top, who, W, stays)
        out["held"] = {"right": round(auc, 3), "need": round(need, 3)}
        if auc < need:
            return
        w = ts.weights(X, top, who, W, stays)
        s, by, know = ts.score(X, w), {}, (np.isfinite(X) * np.abs(w)).sum(axis=1) >= 0.5 * np.abs(w).sum()
        line = min(float(np.quantile(s[top], 0.25)), float(np.quantile(s[~top], 0.95)))     # as good as most of them, or the closest there are
        for i in np.argsort(-s, kind="stable"):
            if s[i] < line or len(out["list"]) >= LIST * 2:                # (spares: some leave it before it's made again)
                break
            if top[i] or stays[i] or not know[i] or by.get(who[i], 0) >= EACH:
                continue
            part = np.where(np.isfinite(X[i]), X[i], 0.0) * w
            because, keys = [], set()
            for j in np.argsort(-part):
                if part[j] <= 0 or len(because) >= 4:
                    break
                if abs(got["z"][j]) < got["maybe"] or cols[j]["key"] in keys or (cols[j].get("how") == "has" and w[j] > 0 and V[i, j] != 1):
                    continue
                keys.add(cols[j]["key"])
                because.append({**said_of(j), "up": bool(w[j] > 0), "far": round(float(X[i, j]), 3)})
            if not because:                                              # nothing solid to point at
                continue
            by[who[i]] = by.get(who[i], 0) + 1
            out["list"].append({"scene_id": sids[i], "because": because})

    @staticmethod
    def _top_one_each(at, sids, who, n) -> list[str]:
        out, seen = [], set()
        for i in at:
            if who[i] not in seen and len(out) < n:
                seen.add(who[i])
                out.append(sids[i])
        return out

    # --- read ----------------------------------------------------------------------------------

    def _top_words(self, c: dict, reg: dict, L: str) -> str | None:
        """One trait in plain words; None when its concept is gone or off."""
        if "how" in c:
            v = reg.get(c["key"])
            if v is None or v.get("off"):
                return None
            n = v.get("name", c["key"])
            if "far" not in c:
                return f"{n}: only {round(100 * c['others'])}% of your {L}s have it"
            if c["how"] == "has":
                return n if c["up"] else f"No {n}"
            return f"More {n}" if c["up"] else f"Less {n}"
        up = c["up"]
        return f"{TRAITS[c['key']][2 if up else 3]} than {min(9, max(5, round(10 * (0.5 + abs(c['far'])))))} in 10 {L}s"

    def topshelf_ids(self) -> list[str]:
        """The Légendaires worth another look, as they stand now, best match first."""
        stays, tier = self.store().map_all("top_stays"), {r["scene_id"]: r["tier"] for r in self._catalogue_all()}
        return [x["scene_id"] for x in self._top_read().get("list") or [] if tier.get(x["scene_id"]) == "legendaire" and x["scene_id"] not in stays][:LIST]

    def topshelf(self) -> dict:
        d, reg = self._top_read(), self._cx_reg()
        rows, top = self._top_scenes()
        L = self.tier_display_names().get("legendaire", "Légendaire")
        by = {r["scene_id"]: r for r in self._catalogue_all()}
        mine = {r["scene_id"] for r, t in zip(rows, top) if t}
        why = {s: v["what"] for s, v in self.store().map_all("top_why").items() if s in mine}
        said = {g: sum(g in v for v in why.values()) for g in GROUPS}
        idx = self._hl_loaded(self._model_name())
        ids = self.topshelf_ids()
        show = {s for c in d.get("found") or [] for s in c["scenes"]} | set(ids) | mine
        strips = self._scene_moment_strips([s for s in show if s in by]) if idx is not None else {}

        def pic(sid):
            m = max(strips.get(sid) or [], key=lambda x: x.get("score") or 0, default=None)
            key = m["key"] if m else idx.sid_key.get(sid) if idx is not None else None
            if key is None:
                return None
            a, b = idx._key_rows.get(key, (0, 0)) if not m else (0, 0)
            t = m["t"] if m else float(idx.times[(a + b) // 2]) if b > a else None
            return None if t is None else f"/api/frame?key={key}&t={t:g}"

        def card(sid):
            r = by[sid]
            return {"scene_id": sid, "title": r["title"], "performers": r["performers"][:3], "thumb": pic(sid)}

        def words(cs):
            return [w for w in (self._top_words(c, reg, L) for c in cs) if w]

        found = []
        for c in d.get("found") or []:
            w = self._top_words(c, reg, L)
            if w:
                found.append({"text": w, "group": c["group"], "concept": c["key"] if "how" in c else None, "how": c.get("how"), "up": c["up"], "far": c["far"],
                              "in": c.get("in"), "others": c.get("others"), "you": sum(bool(set(c["tap"]) & set(v)) for v in why.values()),
                              "scenes": [card(s) for s in c["scenes"] if s in mine]})
        facts = {x["scene_id"]: words(x["facts"]) for x in d.get("scenes") or []}
        because = {x["scene_id"]: words(x["because"]) for x in d.get("list") or []}
        who: dict[str, int] = {}
        for s in mine:
            for p in by[s]["performers"]:
                who[p] = who.get(p, 0) + 1
        order = sorted(mine, key=lambda s: (self.store().map_get("top_why", s) or {}).get("at", 0), reverse=True)
        return {"ready": bool(d) or not mine, "stale": bool(mine or d) and d.get("sig") != self._top_sig(rows, top), "n": len(mine), "others": len(rows) - len(mine),
                "need_others": ENOUGH, "early": ts.EARLY, "full": ts.FULL, "need_voices": ts.VOICES if len(mine) >= ts.FULL else ts.VOICES_EARLY, "voices": d.get("voices", 0),
                "stage": d.get("stage", "facts"), "known": d.get("known") or {}, "held": d.get("held"), "groups": GROUPS, "said": said, "answered": len(why),
                "who": [{"name": p, "n": n} for p, n in sorted(who.items(), key=lambda kv: (-kv[1], kv[0])) if n > 1][:6],
                "found": found, "scenes": [{**card(s), "facts": facts.get(s, []), "what": why.get(s, [])} for s in order[:60]],
                "list": [{**card(s), "because": because[s]} for s in ids]}
