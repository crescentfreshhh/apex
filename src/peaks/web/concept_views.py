"""Your concepts, by scene and by performer: which new scenes match them (and your
recipes), what a performer is strongest in, and who has the same mix.

New arrivals are matched in the background (`highlights_warm`), from those scenes' frames
only, and kept in state/. Performers come from the scene scores Highlights already keeps.
Flat scenes only. Nothing here grades or writes to Stash.
"""

from __future__ import annotations

import datetime as dt
import json
import time

import numpy as np

from .cxcheckup import shown
from .recipes import _good

NEW_DAYS = 14                  # added this lately, and not graded yet
NEW_MOST = 3000                # new scenes looked at, newest first
CHUNK = 60                     # scenes read at a time
MOMENTS = 5                    # moments kept a scene
NEED_SCENES = 3                # of a performer's, before anything is said
PULL = 2.0                     # so many average scenes are added in: a few good ones aren't a habit
STRONG, STRONG_FROM = 6, 0.75  # shown on a performer's page, and only above this share of the others
LOOK_AT, PLAY_MOST = 20, 200   # their best scenes for a concept: to find its frame, and to play
ALIKE, MIX_LEAST = 8, 4        # performers with the same mix; and concepts it takes to say so


class ConceptViewsMixin:
    # --- matching a few scenes ------------------------------------------------------------------

    def _cv_probs(self, idx, keys: list[str], slugs: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """(their frames, {concept: its score for each}), as `_cx_frame_probs` has it, for just these scenes."""
        clip = (self.__dict__.get("_index") or {}).get(self._cx_clip_name() or "")
        clip = clip if clip is not None and clip.size else None
        probes = [(s, self._cx_probe(s), self._cx_more(s)) for s in slugs]
        probes = [x for x in probes if x[1] is not None]
        rows, out = [], {s: [] for s, _, _ in probes}
        for i in range(0, len(keys), CHUNK):
            part = keys[i:i + CHUNK]
            spans = [idx._key_rows[k] for k in part]
            rows += [np.arange(a, b) for a, b in spans]
            X = np.concatenate([idx.rows(a, b) for a, b in spans])
            at = D = None
            if clip is not None and any(m is not None for _, _, m in probes):
                pairs = [self._cx_pair_rows(idx, clip, k) for k in part]
                at = np.flatnonzero(np.concatenate(pairs) >= 0)
                D = np.concatenate([clip.rows(*clip._key_rows[k])[j[j >= 0] - clip._key_rows[k][0]]
                                    for k, j in zip(part, pairs) if (j >= 0).any()]) if len(at) else None
            for s, (w, b), more in probes:
                q = X @ w + b
                if more is not None and D is not None:
                    q[at] = X[at] @ more["ws"] + D @ more["wd"] + more["b"]
                out[s].append((1.0 / (1.0 + np.exp(-np.clip(q, -30, 30)))).astype(np.float32))
        if not rows:
            return np.zeros(0, np.int64), {}
        return np.concatenate(rows), {s: np.concatenate(p) for s, p in out.items()}

    def _cv_match(self, idx, rows, probs: dict, with_, without=(), store=None, per: int = MOMENTS) -> list[tuple[str, float, list[float]]]:
        """[(scene key, how surely, its moments, strongest first)], surest first: what `_rcp_match` finds, among these frames."""
        store = self._cx_store() if store is None else store
        reg, weakest = self._cx_reg(), np.ones(len(rows), np.float32)
        for s, has in [(s, True) for s in with_] + [(s, False) for s in without]:
            if s not in probs:
                return []
            p = shown(probs[s], self._cx_strict(s, reg))
            on = self._cx_counts(idx, rows, np.where(self._rcp_marked(idx, store, s, 0)[rows], 0.0, p), self._cx_secs(s, reg), self._cl_rows(idx, self._cl_aside(s, store)))
            np.minimum(weakest, _good(p, on, has, None if has else self._rcp_marked(idx, store, s, 1)[rows]), out=weakest)
        score = np.zeros(idx.size, np.float32)
        score[rows] = weakest
        hit, _, _ = self._cx_apart(idx, np.sort(rows[weakest > 0.5]), score, per)
        by: dict[str, list[int]] = {}
        for r in hit.tolist():
            by.setdefault(idx.keys[r], []).append(r)
        return sorted(((k, round(float(score[rs[0]]), 3), [round(float(idx.times[r]), 2) for r in rs]) for k, rs in by.items()), key=lambda x: -x[1])

    # --- new arrivals ------------------------------------------------------------------------------

    def _new_path(self):
        return self._state_dir() / "concept_arrivals.json"

    def _new_read(self) -> dict:
        p = self._new_path()
        try:
            st = (str(p), p.stat().st_mtime_ns)
            hit = self.__dict__.get("_new_mem")
            if hit is None or hit[0] != st:
                hit = self._new_mem = (st, json.loads(p.read_text()))
            return hit[1]
        except (OSError, ValueError):
            return {}

    def _new_scenes(self) -> dict[str, dict]:
        """{scene: its row} for the flat scenes added lately that you haven't graded, newest first."""
        since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=NEW_DAYS)).isoformat()[:19]
        hidden = {str(x) for x in self.hidden_scene_ids()}

        def when(r):
            try:
                t = dt.datetime.fromisoformat((r.get("created_at") or "").replace("Z", "+00:00"))
            except ValueError:
                return ""
            return (t.astimezone(dt.timezone.utc) if t.tzinfo else t).isoformat()[:19]
        new = [(when(r), r) for r in self._catalogue_all()
               if r.get("tier") == "unreviewed" and not r.get("vr") and str(r["scene_id"]) not in hidden]
        new = sorted((x for x in new if x[0] >= since), key=lambda x: x[0], reverse=True)[:NEW_MOST]
        return {str(r["scene_id"]): r for _, r in new}

    def _new_concepts(self) -> list[dict]:
        return [c for c in self._visual_concepts() if not c["vr"] and not c["off"] and c["trained"] and c["reliability"] != "needs more examples"]

    def _new_recipes(self) -> list[dict]:
        return [r for r in self.recipes(new=False) if not r["missing"] and not r["paused"]]

    def _new_sig(self, idx, keys: list[str], concepts, recipes) -> str:
        try:
            marks = self._cx_labels_path().stat().st_mtime_ns
        except OSError:
            marks = 0
        reg, store = self._cx_reg(), self._cx_store()
        parts = {c["slug"] for c in concepts} | {p["slug"] for r in recipes for k in ("with", "without") for p in r[k]}
        return self._hl_hash(sorted(keys), marks, sorted((s, self._hl_concept_sig(s), self._cx_rule_sig(s, store, reg)) for s in parts),
                             [(r["id"], [[p["slug"] for p in r[k]] for k in ("with", "without")]) for r in recipes])

    def _new_keys(self, idx) -> dict[str, str]:
        """{scene key: scene} for the new scenes Peaks has looked at."""
        return {k: s for s in self._new_scenes() if (k := idx.sid_key.get(s)) in idx._key_rows and idx._key_rows[k][1] > idx._key_rows[k][0]}

    def arrivals_run(self) -> bool:
        """Match the new scenes with your concepts and recipes when any of them changed (→ did it?). Background only."""
        from .. import atomic

        idx = self._hl_loaded(self._model_name())
        if idx is None or not idx.size:
            return False
        keys, concepts, recipes = self._new_keys(idx), self._new_concepts(), self._new_recipes()
        sig = self._new_sig(idx, list(keys), concepts, recipes)
        if self._new_read().get("sig") == sig:
            return False
        slugs = list(dict.fromkeys([c["slug"] for c in concepts] + [p["slug"] for r in recipes for k in ("with", "without") for p in r[k]]))
        rows, probs = self._cv_probs(idx, list(keys), slugs)
        store = self._cx_store()
        found = lambda w, n=(): [[keys[k], p, ts] for k, p, ts in self._cv_match(idx, rows, probs, w, n, store)] if len(rows) else []  # noqa: E731
        res = {"sig": sig, "at": time.time(), "seen": len(keys),
               "concepts": {c["slug"]: found([c["slug"]]) for c in concepts},
               "recipes": {r["id"]: found(*([p["slug"] for p in r[k]] for k in ("with", "without"))) for r in recipes}}
        p = self._new_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(p, res)
        return True

    def _new_live(self) -> tuple[dict, dict]:
        """({kind: {id: its matches}}, the new scenes) as they are now: graded, deleted or older ones are out."""
        d = self._new_read()
        if not (d.get("concepts") or d.get("recipes")):
            return {"recipes": {}, "concepts": {}}, {}
        new, off = self._new_scenes(), self._cx_off()       # (what it was matched with may be off by now)
        out = {"concepts": off, "recipes": {r["id"] for r in self.recipes(new=False) if r["paused"]} if off else set()}
        return {k: {i: hit for i, xs in (d.get(k) or {}).items() if i not in out[k] and (hit := [x for x in xs if x[0] in new])} for k in ("recipes", "concepts")}, new

    def _new_counts(self, kind: str) -> dict[str, int]:
        return {i: len(xs) for i, xs in self._new_live()[0][kind].items()}

    def arrivals(self) -> dict:
        """Which new scenes match your recipes and concepts: a page's read of what the background found."""
        live, _ = self._new_live()
        reg = self._cx_reg()
        idx = self._hl_loaded(self._model_name())
        recipes = self._new_recipes()
        names = {"recipes": {r["id"]: r["name"] for r in recipes}, "concepts": {s: v.get("name", s) for s, v in reg.items()}}
        items = [{"kind": k[:-1], "id": i, "name": names[k][i], "n": len(xs), "scene_id": xs[0][0], "t": xs[0][2][0],
                  "key": idx.sid_key.get(xs[0][0]) if idx is not None else None}
                 for k in ("recipes", "concepts") for i, xs in sorted(live[k].items(), key=lambda x: -len(x[1])) if i in names[k]]
        for x in items:
            x["thumb"] = f"/api/frame?key={x['key']}&t={x['t']:g}" if x["key"] else f"/api/scene/{x['scene_id']}/cover"
        stale = idx is not None and self._new_read().get("sig") != self._new_sig(idx, list(self._new_keys(idx)), self._new_concepts(), recipes)
        return {"items": items, "scenes": len({x[0] for k in live.values() for xs in k.values() for x in xs}), "days": NEW_DAYS, "stale": stale}

    def arrivals_play(self, kind: str, rid: str) -> dict:
        """The new scenes that match a recipe or concept, surest first, as a Highlights list."""
        if kind not in ("recipe", "concept"):
            raise ValueError("kind is recipe or concept")
        live, new = self._new_live()
        xs = live[kind + "s"].get(rid)
        if not xs:
            raise LookupError("no new scenes match that any more")
        name = (self._rcp_all() if kind == "recipe" else self._cx_reg()).get(rid, {}).get("name", rid)
        return self._cv_list(xs, new, f"New · {name}")

    def _cv_list(self, xs: list, by: dict, label: str) -> dict:
        items = self._hl_items([by[s] for s, _, _ in xs], {s: ts[0] for s, _, ts in xs})
        at = {s: sorted(ts) for s, _, ts in xs}
        for x in items:
            x["hl_at"] = at[str(x["scene_id"])]
        return {"items": items, "total": len(items), "label": label}

    # --- performers ----------------------------------------------------------------------------------

    def _cv_table(self) -> dict | None:
        """Every performer against your flat concepts, from the scene scores already kept. A scene is
        shared between everyone in it, and a few scenes are drawn towards the average."""
        concepts = [(c, sc) for c in self._new_concepts() if (sc := self._hl_concept_scores(c["slug"])) is not None]
        rows = self._catalogue_all()
        key = (id(rows), len(rows), self.__dict__.get("_cat_ver", 0), tuple((c["slug"], id(sc)) for c, sc in concepts))
        hit = self.__dict__.get("_cv_tab")
        if hit is not None and hit[0] == key:
            return hit[1]
        if not concepts:
            return None
        hidden = {str(x) for x in self.hidden_scene_ids()}
        known = concepts[0][1]
        rows = [r for r in rows if not r.get("vr") and r["scene_id"] in known and str(r["scene_id"]) not in hidden and r.get("performer_ids")]
        who: dict[str, list[int]] = {}
        for i, r in enumerate(rows):
            for p in dict.fromkeys(map(str, r["performer_ids"])):
                who.setdefault(p, []).append(i)
        pids = [p for p, xs in who.items() if len(xs) >= NEED_SCENES]
        S = np.array([[sc.get(r["scene_id"], 0.0) for r in rows] for _, sc in concepts], np.float32).T.reshape(len(rows), len(concepts))
        share = np.array([1.0 / len(set(map(str, r["performer_ids"]))) for r in rows], np.float32)
        out = {"concepts": [c for c, _ in concepts], "count": {p: len(xs) for p, xs in who.items()}, "at": {}, "z": None, "above": None}
        if pids:
            avg = S.mean(axis=0)
            M = np.stack([(share[who[p]] @ S[who[p]] + PULL * avg) / (share[who[p]].sum() + PULL) for p in pids])
            out["z"] = (M - M.mean(axis=0)) / np.maximum(M.std(axis=0), 1e-6)
            order = np.argsort(np.argsort(M, axis=0, kind="stable"), axis=0, kind="stable")
            out["above"] = order / max(1, len(pids) - 1)
            out["at"] = {p: i for i, p in enumerate(pids)}
        self._cv_tab = (key, out)
        return out

    def _cv_scenes(self, pid: str, slug: str | None = None, most: int = PLAY_MOST) -> dict[str, dict]:
        """{scene: row}: their flat scenes that you didn't reject, the strongest for a concept first."""
        hidden = {str(x) for x in self.hidden_scene_ids()}
        rows = [r for r in self._catalogue_all() if str(pid) in map(str, r.get("performer_ids") or []) and not r.get("vr")
                and r.get("tier") != "rejected" and str(r["scene_id"]) not in hidden]
        sc = (self._hl_concept_scores(slug) or {}) if slug else {}
        return {str(r["scene_id"]): r for r in sorted(rows, key=lambda r: -sc.get(r["scene_id"], 0.0))[:most]}

    def performer_concepts(self, pid: str) -> dict:
        """What a performer is strongest in, next to your other performers, and who has the same mix."""
        pid, tab, idx = str(pid), self._cv_table(), self._hl_loaded(self._model_name())
        out = {"ready": tab is not None, "scenes": 0, "need": NEED_SCENES, "strong": [], "same": []}
        if tab is None:
            return out
        out["scenes"] = tab["count"].get(pid, 0)
        i = tab["at"].get(pid)
        if i is None:
            return out
        above, z = tab["above"][i], tab["z"][i]
        for j in np.argsort(-z):
            if above[j] < STRONG_FROM or len(out["strong"]) >= STRONG or len(tab["at"]) < 4:
                break
            c = tab["concepts"][int(j)]
            x = {"slug": c["slug"], "name": c["name"], "above": round(float(above[j]), 2), "thumb": None}
            if idx is not None:                              # the frame that shows it best; none does: it isn't theirs
                keys = {k: s for s in self._cv_scenes(pid, c["slug"], LOOK_AT) if (k := idx.sid_key.get(s)) in idx._key_rows}
                best = self._cv_match(idx, *self._cv_probs(idx, list(keys), [c["slug"]]), [c["slug"]], per=1) if keys else []
                if not best:
                    continue
                x["thumb"] = f"/api/frame?key={best[0][0]}&t={best[0][2][0]:g}"
            out["strong"].append(x)
        reg, order = self._cx_reg(), {"looks": 0, "outfit": 1}
        for x in out["strong"]:
            x["bucket"] = (reg.get(x["slug"]) or {}).get("bucket")
        out["strong"].sort(key=lambda x: order.get(x["bucket"], 2))      # what they look like, what they wear, then what happens
        if len(tab["concepts"]) >= MIX_LEAST:
            Z = np.clip(tab["z"], -3, 3)
            n = np.linalg.norm(Z, axis=1)
            like = Z @ Z[i] / np.maximum(n * n[i], 1e-6)
            pids = list(tab["at"])
            names = {str(p["id"]): p["name"] for p in self._stash_performers()}
            for k in np.argsort(-like):
                if len(out["same"]) >= ALIKE or like[k] < 0.5:
                    break
                if int(k) != i and pids[k] in names:
                    both = [tab["concepts"][int(j)]["name"] for j in np.argsort(-np.minimum(Z[k], Z[i]))[:2] if min(Z[k][j], Z[i][j]) > 0.5]
                    out["same"].append({"id": pids[k], "name": names[pids[k]], "both": both})
        return out

    def performers_by_concept(self, slug: str) -> dict:
        """{performer: how they compare with the others, 0…1} for the Performers page's sort."""
        tab = self._cv_table()
        j = next((j for j, c in enumerate(tab["concepts"]) if c["slug"] == slug), None) if tab else None
        if j is None or tab["above"] is None:
            return {"order": {}}
        return {"order": {p: round(float(tab["above"][i][j]), 4) for p, i in tab["at"].items()}}

    def performer_concept_play(self, pid: str, slug: str) -> dict:
        """Their moments of one concept, as a Highlights list."""
        slug = self._cx_slug_of(slug)
        idx = self._hl_loaded(self._model_name())
        if idx is None:
            raise LookupError("Peaks is still loading your library's frames. Try again in a minute")
        by = self._cv_scenes(pid, slug)
        keys = {k: s for s in by if (k := idx.sid_key.get(s)) in idx._key_rows}
        xs = [(keys[k], p, ts) for k, p, ts in self._cv_match(idx, *self._cv_probs(idx, list(keys), [slug]), [slug])] if keys else []
        if not xs:
            raise LookupError("no moments of it any more")
        who = next((p["name"] for p in self._stash_performers() if str(p["id"]) == str(pid)), "")
        return self._cv_list(xs, by, f"{who} · {self._cx_reg()[slug].get('name', slug)}")
