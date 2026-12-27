"""Looking after your concepts: how strict each one is, and a check-up of your marks.

Strictness only moves where "shows it" starts, everywhere a concept is used. What it
learned, what it asks you while teaching, and its score don't change.

The check-up looks for marks that don't fit the rest, near-identical frames with
opposite answers, a concept that has become two different things, and two concepts that
show the same thing. It never changes a mark: it asks. It's worked out in the background
(`highlights_warm`) and kept in state/; a page only reads it.
"""

from __future__ import annotations

import json
import threading
import time

import numpy as np
from .cxrule import scene_of

STRICT = 5                     # notches either way from the middle
SURE_WRONG = 0.8               # the rest of your marks say the opposite, at least this surely
ALIKE_LEAST = 0.9              # two frames this alike, and as alike as neighbours in a scene, are the same picture
ASK, KEEP_ASKS = 12, 40        # asked at once, and kept for when some are answered
HALF = 12                      # yes marks in each half before drift can be told
SAME_THING = 0.7               # two concepts: of the frames either shows in, this many show both
LOOK_SCENES = 4                # frames to show at each notch


_BITS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.uint8)


def _ones(b: np.ndarray) -> int:
    return int(_BITS[b].sum())


def shown(p, strict: int):
    """A score by how strict the concept is: 0.5 is always where it starts to count."""
    if not strict:
        return p
    k = float(np.exp(0.5 * strict))
    return p / (p + (1 - p) * k)


def doubts(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray | None:
    """For each mark, how surely marks from other scenes say the opposite (None: too few to tell)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold

    k = min(5, len(set(groups[y == 1])), len(set(groups[y == 0])))
    if k < 3:
        return None
    u, s, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    Z, p = u * s, np.full(len(y), 0.5)
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=0).split(Z, y, groups):
        if len(set(y[tr])) == 2 and len(te):
            p[te] = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
    return np.where(y == 1, 1 - p, p)


def drifted(X: np.ndarray, y: np.ndarray, groups: np.ndarray, ts: np.ndarray) -> bool:
    """Is it two different things by now? What your first yes frames teach doesn't know
    your latest ones, nor the other way round. (Only one way: it just got wider.)"""
    from sklearn.linear_model import LogisticRegression

    yes = np.flatnonzero(y == 1)
    yes, no = yes[np.argsort(ts[yes], kind="stable")], np.flatnonzero(y == 0)
    a, b = yes[: len(yes) // 2], yes[len(yes) // 2:]
    if len(a) < HALF or len(no) < HALF:
        return False
    for learn, ask in ((a, b), (b, a)):
        ask = ask[~np.isin(groups[ask], groups[learn])]
        if len(ask) < HALF // 2:
            return False
        tr = np.concatenate([learn, no])
        m = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000).fit(X[tr], y[tr])
        if (m.predict_proba(X[ask])[:, 1] > 0.5).mean() >= 0.5:
            return False
    return True


class CheckupMixin:
    # --- strictness ------------------------------------------------------------------------

    def _cx_strict(self, slug: str, reg: dict | None = None) -> int:
        v = (self._cx_reg() if reg is None else reg).get(slug) or {}
        return max(-STRICT, min(STRICT, int(v.get("strict") or 0)))

    def concept_strict(self, name_or_slug: str, value: int) -> dict:
        slug = self._cx_slug_of(name_or_slug)
        value = max(-STRICT, min(STRICT, int(value)))
        with self._cx_lock():
            reg = self._cx_reg()
            if value != self._cx_strict(slug, reg) and self._cx_done(reg[slug], []):
                raise ValueError(f"“{reg[slug].get('name', slug)}” is done: reopen it to change how strict it is")
            if value:
                reg[slug]["strict"] = value
            else:
                reg[slug].pop("strict", None)
            reg[slug].pop("secs_was", None)
            self._cx_save_reg(reg)
        self._cx_warm_soon()
        return {"slug": slug, "strict": value}

    def concept_bucket(self, name_or_slug: str, value: str | None) -> dict:
        """Say what kind of thing it is (None: not sorted). Nothing it learned changes."""
        from .concepts import BUCKETS

        if value and value not in BUCKETS:
            raise ValueError("a concept is a look, an outfit or an action")
        with self._cx_lock():
            slug, reg = self._cx_slug_of(name_or_slug), self._cx_reg()
            if value:
                reg[slug]["bucket"] = value
            else:
                reg[slug].pop("bucket", None)
            self._cx_save_reg(reg)
        self._cx_warm_soon()                             # (an action has to last a while)
        return {"slug": slug, "bucket": value or None}

    def _cx_models(self) -> list:
        """The picture models it learned with: another one means it learns again from your marks."""
        return [self._model_name(), self._cx_clip_name() or ""]

    def concept_done(self, name_or_slug: str, on: bool) -> dict:
        """You're happy with it as it is (or not any more). How strict it is stays put until you
        reopen it; it can still be taught, and nothing it learned or shows changes."""
        with self._cx_lock():
            slug, reg = self._cx_slug_of(name_or_slug), self._cx_reg()
            if on:
                if not (reg[slug].get("report") or {}).get("trained"):
                    raise ValueError("teach this concept first — mark a few yes and no")
                was_off = reg[slug].pop("off", False)       # happy with it: it's used again
                reg[slug]["done"] = {"at": time.time(), "marks": sum(self._cx_store().counts(slug)), "models": self._cx_models()}
            else:
                was_off = False
                reg[slug].pop("done", None)
            self._cx_save_reg(reg)
        if was_off:
            self._cx_use_changed()
        return {"slug": slug, "done": self._cx_done(reg[slug], []) if on else None, "off": bool(reg[slug].get("off"))}

    def concept_on(self, name_or_slug: str, on: bool) -> dict:
        """Off: Peaks doesn't go by it anywhere until it's on again (→ see `_cx_off`). Your marks, what
        it learned and its settings stay, and it can still be taught and looked at."""
        with self._cx_lock():
            slug, reg = self._cx_slug_of(name_or_slug), self._cx_reg()
            v = reg[slug]
            if not on and not (v.get("report") or {}).get("trained"):
                raise ValueError("teach this concept first — mark a few yes and no")
            changed = bool(v.get("off")) == bool(on)
            if on:
                v.pop("off", None)
            else:
                v["off"] = True
                v.pop("done", None)                          # you're working on it again
            if changed:
                self._cx_save_reg(reg)
        if changed:
            self._cx_use_changed()
        return {"slug": slug, "off": not on, "done": self._cx_done(v, [])}

    def _cx_off(self) -> set[str]:
        """The concepts you turned off."""
        return {s for s, v in self._cx_reg().items() if v.get("off")}

    def _cx_in_use(self, vr: bool | None = None) -> list[tuple[str, str]]:
        """`trained_concepts`, without the ones you turned off."""
        off = self._cx_off()
        return [x for x in self.trained_concepts(vr=vr) if x[0] not in off]

    def _cx_use_changed(self) -> None:
        """New scenes, findings and the grade model go by other concepts now. Behind the scenes, and
        once, however many you turned on or off in a row."""
        from .concepts import WARM_AFTER

        self._cx_warm_soon()
        old = self.__dict__.pop("_cx_use_t", None)
        if old is not None:
            old.cancel()

        def run():
            if getattr(self, "_tier_training", False):       # that one started with the old list
                return arm()
            self._retrain_soon()

        def arm():
            t = self._cx_use_t = threading.Timer(WARM_AFTER, run)
            t.daemon = True
            t.start()
        rep = self._tier_model_state()["report"] or {}
        if "concepts" in rep or "concepts_waiting" in rep:   # only when suggested grades look at concepts at all
            arm()

    def _cx_done(self, v: dict, marks: list) -> dict | None:
        """When you called it done, and what changed since: marks made or taken back, or a new model."""
        d = v.get("done")
        if not d or not (v.get("report") or {}).get("trained"):
            return None
        new = sum((x.ts or 0.0) > d["at"] for x in marks)
        return {"at": d["at"], "since": max(new, abs(len(marks) - d["marks"])) if marks else 0, "relearned": d["models"] != self._cx_models()}

    def concept_strict_look(self, name_or_slug: str) -> dict:
        """What each notch would show: how many scenes, and the last few that still make it."""
        slug = self._cx_slug_of(name_or_slug)
        if self._cx_probe(slug) is None:
            raise LookupError("teach this concept first — mark a few yes and no")
        idx, p = self._hl_loaded(self._model_name()), self._rcp_probs(slug)
        if p is None:
            self._rcp_warm([slug])
            return {"pending": True, "loading": idx is None}
        usable, secs, aside = self._cx_usable(slug, idx), self._cx_secs(slug), self._cl_rows(idx, self._cl_aside(slug))
        g, steps = self._cx_places(idx), {}
        may = np.flatnonzero((shown(p, -STRICT) > 0.49) & usable)       # only these can count at any notch: looked up once
        q = p[may]
        for v in range(-STRICT, STRICT + 1):
            sure = shown(q, v)
            may, q, sure = may[k := sure > 0.49], q[k], sure[k]           # (each notch is stricter than the last)
            on = self._cx_counts(idx, may, sure, secs, aside)
            rows, pr, edge, n = may[on], q[on], [], 0
            if len(rows):
                scene = scene_of(rows, g["a"])
                at = np.r_[0, np.flatnonzero(np.diff(scene)) + 1]
                best, n = np.maximum.reduceat(pr, at), len(at)
                for k in np.argsort(best, kind="stable")[:LOOK_SCENES].tolist():      # the scenes that only just make it, each by its strongest
                    i = at[k] + int(np.argmax(pr[at[k]:at[k + 1] if k + 1 < n else None]))
                    key, t = g["keys"][scene[i]], round(float(idx.times[rows[i]]), 2)
                    edge.append({"key": key, "t": t, "thumb": f"/api/frame?key={key}&t={t:g}"})
            steps[v] = {"v": v, "scenes": n, "edge": edge}
        return {"pending": False, "slug": slug, "strict": self._cx_strict(slug), "secs": secs, "steps": [steps[v] for v in sorted(steps)]}

    def _cx_usable(self, slug: str, idx, hidden: bool = False, store=None) -> np.ndarray:
        """For every frame: on the concept's side, not what you marked "no" (nor 2 s around it),
        nor (without `hidden`) from a scene you marked for deletion."""
        ok = self._cx_side(idx, self._cx_is_vr(slug)) & ~self._rcp_marked(idx, self._cx_store() if store is None else store, slug, 0)
        for sid in () if hidden else self.hidden_scene_ids():
            if (key := idx.sid_key.get(str(sid))) in idx._key_rows:
                a, b = idx._key_rows[key]
                ok[a:b] = False
        return ok

    def _cx_bits(self, slug: str, store=None) -> tuple[str, np.ndarray] | None:
        """(what it was made from, for every frame: does it show the concept? packed), kept so that a
        change to one concept doesn't score the others again (see `cxrule`). None while it can't be scored."""
        idx, sig = self._hl_loaded(self._model_name()), self._hl_concept_sig(slug)
        if sig is None or idx is None:
            return None
        store = self._cx_store() if store is None else store
        sig = self._hl_hash(sig, self._cx_rule_sig(slug, store), sorted(self._cx_vr_scenes()))
        kept = self.__dict__.setdefault("_cx_bit_mem", {})
        hit = kept.get(slug)
        if hit is None or hit[0] != sig:
            on = np.zeros(idx.size, bool)
            on[self._cx_rows(slug, idx, self._fnd_raw(slug), self._cx_usable(slug, idx, True, store), aside=self._cl_rows(idx, self._cl_aside(slug, store)))] = True
            hit = kept[slug] = (sig, np.packbits(on))
        return hit

    # --- the check-up ------------------------------------------------------------------------

    def _cku_path(self):
        return self._state_dir() / "concept_checkups.json"

    def _cku_read(self) -> dict:
        p = self._cku_path()
        try:
            st = (str(p), p.stat().st_mtime_ns)
            hit = self.__dict__.get("_cku_mem")
            if hit is None or hit[0] != st:
                hit = self._cku_mem = (st, json.loads(p.read_text()))
            return hit[1]
        except (OSError, ValueError):
            return {}

    def _cku_marks(self, by: dict, slug: str) -> list:
        return sorted(by.get(slug, []), key=lambda x: (x.key, x.time))

    def _cku_by(self) -> dict[str, list]:
        by: dict[str, list] = {}
        for x in self._cx_store():
            if x.source == "explicit":
                by.setdefault(x.profile, []).append(x)
        return by

    def _cku_sigs(self, by: dict) -> dict[str, str]:
        reg = self._cx_reg()
        return {s: self._hl_hash([(x.key, round(float(x.time), 2), int(x.label)) for x in self._cku_marks(by, s)],
                                 self._cx_eyes_model(v["report"]), v["report"].get("eyes"))
                for s, v in reg.items() if (v.get("report") or {}).get("trained")}

    def checkups_run(self) -> bool:
        """Look over the concepts whose marks changed since last time (→ did it?). Background only."""
        from .. import atomic

        idx = self._hl_loaded(self._model_name())
        if idx is None or not idx.size:
            return False
        by = self._cku_by()
        sigs, old = self._cku_sigs(by), self._cku_read()
        was = old.get("concepts") or {}
        near = None
        out = {}
        for slug, sig in sigs.items():
            if (was.get(slug) or {}).get("sig") == sig:
                out[slug] = was[slug]
                continue
            if near is None:
                near = self._cku_near(idx)
            out[slug] = {"sig": sig, **self._cku_look(idx, slug, self._cku_marks(by, slug), near)}
        same, osig = self._cku_overlaps(sigs)
        if osig is None:                                     # one can't be scored right now: what was found stands
            same, osig = old.get("same") or [], old.get("osig")
        if out == was and osig == old.get("osig") and old:
            return False
        p = self._cku_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(p, {"at": time.time(), "concepts": out, "same": same, "osig": osig}, indent=1)
        return True

    @staticmethod
    def _cku_near(idx) -> float:
        """How alike two frames next to each other in a scene usually are."""
        spans = [(a, b) for a, b in idx._key_rows.values() if b - a > 1]
        rng, sims = np.random.default_rng(0), []
        for i in rng.integers(0, len(spans), min(400, 4 * len(spans))) if spans else []:
            k = int(rng.integers(spans[i][0], spans[i][1] - 1))
            x = idx.rows(k, k + 2)
            sims.append(float(x[0] @ x[1]))
        return max(ALIKE_LEAST, float(np.median(sims))) if sims else 1.0

    def _cku_look(self, idx, slug: str, marks: list, near: float) -> dict:
        """{"odd": marks the rest speak against, "pairs": same picture, opposite answers, "drift"}"""
        rows, vecs = [], []
        for x in marks:
            v = idx.vector_at(x.key, x.time)
            if v is not None:
                rows.append(x)
                vecs.append(v)
        y = np.array([int(x.label) for x in rows])
        res = {"odd": [], "pairs": [], "drift": False}
        if len(rows) < 2 or len(set(y.tolist())) < 2:
            return res
        X = np.stack(vecs).astype(np.float32)
        groups = np.array([str(x.scene_id or x.key) for x in rows])
        at = [(x.key, float(x.time)) for x in rows]
        tag = lambda i: [at[i][0], round(at[i][1], 2), int(y[i])]  # noqa: E731
        clip = self._cx_clip_name()
        V = self._cx_clip_vectors(clip, at) if clip else [None] * len(at)
        ok = np.array([v is not None for v in V])
        D = np.stack([v for v in V if v is not None]).astype(np.float32) if ok.any() else None
        yes, no = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        S = X[yes] @ X[no].T
        paired = set()
        where = {int(i): j for j, i in enumerate(np.flatnonzero(ok))}
        for f in np.argsort(-S, axis=None):
            i, j = int(yes[f // len(no)]), int(no[f % len(no)])
            if S.flat[f] < near or len(res["pairs"]) >= KEEP_ASKS:
                break
            if i in paired or j in paired:
                continue
            if i in where and j in where and float(D[where[i]] @ D[where[j]]) < ALIKE_LEAST:      # colour tells them apart
                continue
            paired |= {i, j}
            res["pairs"].append([tag(i), tag(j)])
        eyes = (self._cx_reg().get(slug, {}).get("report") or {}).get("eyes") or "shape"
        use = np.arange(len(y))
        if eyes != "shape" and ok.sum() >= 2:
            apart = lambda A: float(np.sqrt(((A - A.mean(axis=0)) ** 2).sum(axis=1).mean()))  # noqa: E731
            use = np.flatnonzero(ok)
            D = D * (apart(X[use]) / max(apart(D), 1e-6))
            X = D if eyes == "detail" else np.concatenate([X[use], D], axis=1) / np.sqrt(2)
        d = doubts(X, y[use], groups[use]) if len(set(y[use].tolist())) == 2 else None
        if d is not None:
            for k in np.argsort(-d):
                if d[k] < SURE_WRONG or len(res["odd"]) >= KEEP_ASKS:
                    break
                if int(use[k]) not in paired:
                    res["odd"].append(tag(int(use[k])))
            res["drift"] = drifted(X, y[use], groups[use], np.array([rows[i].ts or 0.0 for i in use]))
        return res

    def _cku_overlaps(self, sigs: dict) -> tuple[list, str | None]:
        """[[slug, slug, share of the frames either shows in that show both], …]"""
        good = [c for c in self._visual_concepts() if c["trained"] and c["reliability"] != "needs more examples" and c["slug"] in sigs]
        bits, seen, store = [], [], self._cx_store()
        for c in good:
            b = self._cx_bits(c["slug"], store)
            if b is None:
                return [], None
            bits.append(b[1])
            seen.append((c["slug"], b[0]))
        osig = self._hl_hash(seen)
        old = self._cku_read()
        if old.get("osig") == osig:
            return old.get("same") or [], osig
        out = []
        n = [_ones(b) for b in bits]
        for i in range(len(good)):
            for j in range(i + 1, len(good)):
                if good[i]["vr"] != good[j]["vr"] or min(n[i], n[j]) < SAME_THING * max(n[i], n[j], 1) or not n[i]:
                    continue
                both = _ones(bits[i] & bits[j])
                if both >= SAME_THING * (n[i] + n[j] - both):
                    out.append([good[i]["slug"], good[j]["slug"], round(both / (n[i] + n[j] - both), 2)])
        return sorted(out, key=lambda x: -x[2]), osig

    def _cku_open(self, by: dict | None = None) -> tuple[dict, list]:
        """What's still to answer: ({slug: {"odd", "pairs", "drift"}}, overlaps), without what was
        answered, kept as it was, or changed since."""
        d, reg = self._cku_read(), self._cx_reg()
        if not d:
            return {}, []
        by = self._cku_by() if by is None else by
        out = {}
        for slug, c in (d.get("concepts") or {}).items():
            v = reg.get(slug)
            if v is None or not (c.get("odd") or c.get("pairs") or c.get("drift")):
                continue
            now = {(x.key, round(float(x.time), 2), int(x.label)) for x in by.get(slug, [])}
            fine = {tuple(x) for x in v.get("fine") or []}
            live = lambda m: tuple(m) in now  # noqa: E731
            pairs = [p for p in c.get("pairs") or [] if all(map(live, p)) and not all(tuple(m) in fine for m in p)]
            odd = [m for m in c.get("odd") or [] if live(m) and tuple(m) not in fine]
            yes = sum(1 for m in now if m[2] == 1)
            drift = bool(c.get("drift")) and yes >= (v.get("drift_ok") or 0) + 2 * HALF * bool(v.get("drift_ok"))
            pairs = pairs[: ASK // 2]
            odd = odd[: ASK - 2 * len(pairs)]
            if pairs or odd or drift:
                out[slug] = {"odd": odd, "pairs": pairs, "drift": drift}
        same = [s for s in d.get("same") or [] if s[0] in reg and s[1] in reg and s[1] not in (reg[s[0]].get("apart") or [])]
        return out, same

    def _cku_counts(self, by: dict) -> dict[str, int]:
        """{slug: how many things the check-up would ask about it}"""
        per, same = self._cku_open(by)
        n = {s: len(c["odd"]) + len(c["pairs"]) + int(c["drift"]) for s, c in per.items()}
        for a, b, _ in same:
            n[a], n[b] = n.get(a, 0) + 1, n.get(b, 0) + 1
        return n

    def concepts_checkup(self, vr: bool = False) -> dict:
        """What there is to look over on one side: a page's read, nothing is worked out here."""
        by, reg = self._cku_by(), self._cx_reg()
        per, same = self._cku_open(by)
        d = self._cku_read()
        idx = self._hl_loaded(self._model_name())
        sigs = self._cku_sigs(by)
        stale = idx is not None and any(((d.get("concepts") or {}).get(s) or {}).get("sig") != x for s, x in sigs.items())
        scene = {(x.key, round(float(x.time), 2)): x.scene_id for xs in by.values() for x in xs}
        pic = lambda m: {"key": m[0], "t": m[1], "label": m[2], "scene_id": scene.get((m[0], m[1])),  # noqa: E731
                         "thumb": f"/api/frame?key={m[0]}&t={m[1]:g}"}
        name = lambda s: reg[s].get("name", s)  # noqa: E731
        return {"loading": idx is None, "stale": stale, "ready": bool(d),
                "concepts": sorted(({"slug": s, "name": name(s), "drift": c["drift"], "odd": [pic(m) for m in c["odd"]],
                                     "pairs": [[pic(m) for m in p] for p in c["pairs"]]}
                                    for s, c in per.items() if self._cx_is_vr(s) == vr),
                                   key=lambda c: -(len(c["odd"]) + 2 * len(c["pairs"]))),
                "same": [{"share": x, "a": {"slug": a, "name": name(a), "yes": self._cku_yes(by, a)},
                          "b": {"slug": b, "name": name(b), "yes": self._cku_yes(by, b)}} for a, b, x in same if self._cx_is_vr(a) == vr]}

    @staticmethod
    def _cku_yes(by: dict, slug: str) -> int:
        return sum(1 for x in by.get(slug, []) if int(x.label) == 1)

    def concept_checkup_answer(self, name_or_slug: str, no=(), yes=(), fine=(), drift_ok=None, unfine=()) -> dict:
        """Your answers: marks to switch (`no`, `yes`: [[key, t], …]), and marks that are right as they
        are (`fine`: [[key, t, label], …]), so they aren't asked about again. It learns once. → `undo`"""
        slug = self._cx_slug_of(name_or_slug)
        mark = lambda m: [str(m[0]), round(float(m[1]), 2), int(m[2])]  # noqa: E731
        fine, unfine = [mark(m) for m in fine], [mark(m) for m in unfine]
        with self._cx_lock():
            reg = self._cx_reg()
            v = reg[slug]
            had = v.get("fine") or []
            new = [m for m in fine if m not in had]
            v["fine"] = [m for m in had if m not in unfine] + new
            was = v.get("drift_ok")
            if drift_ok is not None:
                v["drift_ok"] = self._cku_yes(self._cku_by(), slug) if drift_ok is True else int(drift_ok)
            self._cx_save_reg(reg)
            name = v.get("name", slug)
        r = {"turned": 0, "undo": {"no": [], "yes": []}}
        if no or yes:
            r = self.concept_rename(slug, name, no=no, yes=yes)
        undo = {"slug": slug, "no": r["undo"]["no"], "yes": r["undo"]["yes"], "unfine": new}
        if drift_ok is not None:
            undo["drift_ok"] = was or 0
        return {"slug": slug, "name": name, "turned": r["turned"], "undo": undo}

    def concepts_apart(self, a: str, b: str, same: bool = False) -> dict:
        """Two concepts that look alike are both wanted: don't bring it up again (`same`: do)."""
        a, b = self._cx_slug_of(a), self._cx_slug_of(b)
        with self._cx_lock():
            reg = self._cx_reg()
            for x, y in ((a, b), (b, a)):
                rest = [s for s in reg[x].get("apart") or [] if s != y]
                reg[x]["apart"] = rest if same else rest + [y]
            self._cx_save_reg(reg)
        return {"a": a, "b": b, "apart": not same}

    # --- two concepts into one -----------------------------------------------------------------

    def _mrg_path(self):
        return self._state_dir() / "concept_merge_undo.json"

    def concept_merge(self, keep: str, gone: str) -> dict:
        """Give `gone`'s marks to `keep` (where both have one, `keep`'s stands) and use `keep` in your
        recipes. What it was is kept, so `concept_unmerge` can put it back."""
        from dataclasses import asdict

        from .. import atomic
        from ..labels import LabelStore
        from .concepts import MIN_EACH

        keep, gone = self._cx_slug_of(keep), self._cx_slug_of(gone)
        if keep == gone or self._cx_is_vr(keep) != self._cx_is_vr(gone):
            raise ValueError("pick two different concepts from the same side")
        with self._cx_lock(), self._rcp_lock():
            reg, rcp = self._cx_reg(), self._rcp_all()
            hit = {rid: {k: [dict(p) for p in r.get(k) or []] for k in ("with", "without")} for rid, r in rcp.items()
                   if any(p["slug"] == gone for k in ("with", "without") for p in r.get(k) or [])}
            for rid, r in hit.items():
                side = {k: {p["slug"] for p in r[k]} for k in r}
                if (gone in side["with"] and keep in side["without"]) or (gone in side["without"] and keep in side["with"]):
                    raise ValueError(f"your recipe “{rcp[rid].get('name', '')}” uses one with and the other without, so they aren't the same to you")
            with LabelStore.editing(self._cx_labels_path()) as store:
                marks = [asdict(x) for x in store.for_profile(gone)]
                have = store.labeled_ids(keep)
                moved = [[m["key"], round(float(m["time"]), 2)] for m in marks if (m["key"], round(float(m["time"]), 2)) not in have]
                p = self._mrg_path()
                p.parent.mkdir(parents=True, exist_ok=True)
                note = {"id": f"{time.time():.6f}", "keep": keep, "gone": gone, "entry": reg[gone], "marks": marks, "moved": moved, "recipes": hit, "done": reg[keep].get("done")}
                atomic.write_json(p, note, indent=1)         # before anything goes
                for x in list(store.for_profile(gone)):
                    store.move(x, keep)
            for rid in hit:
                for k in ("with", "without"):
                    out = []
                    for q in rcp[rid].get(k) or []:
                        if q["slug"] == gone:
                            q = {"slug": keep, "name": reg[keep].get("name", keep), "created": reg[keep].get("created")}
                        if q["slug"] not in {o["slug"] for o in out}:
                            out.append(q)
                    rcp[rid][k] = out
            if hit:
                self._rcp_save(rcp)
            self.concept_delete(gone)
            reg = self._cx_reg()
            if reg[keep].pop("done", None):                  # it has other marks now: yours to look at again
                self._cx_save_reg(reg)
        if (reg[keep].get("report") or {}).get("trained") or min(self._cx_store().counts(keep)) >= MIN_EACH:
            self.concept_train(keep)
        return {"slug": keep, "name": reg[keep].get("name", keep), "gone": note["entry"].get("name", gone), "moved": len(moved), "undo": note["id"]}

    def concept_unmerge(self, undo: str) -> dict:
        from .. import atomic
        from ..labels import Label, LabelStore

        note = atomic.read_json(self._mrg_path(), default={})
        if not note or note.get("id") != str(undo):
            raise LookupError("that merge can't be undone any more")
        keep, gone = note["keep"], note["gone"]
        with self._cx_lock(), self._rcp_lock():
            reg = self._cx_reg()
            if gone in reg or keep not in reg:
                raise LookupError("that merge can't be undone any more")
            reg[gone] = note["entry"]
            if note.get("done"):
                reg[keep].setdefault("done", note["done"])
            self._cx_save_reg(reg)
            with LabelStore.editing(self._cx_labels_path()) as store:
                now = {(x.key, round(float(x.time), 2)): int(x.label) for x in store.for_profile(keep)}
                then = {(m["key"], round(float(m["time"]), 2)): int(m["label"]) for m in note["marks"]}
                for k, t in note["moved"]:
                    if now.get((k, t)) == then.get((k, t)):              # (answered again since: that stands)
                        store.remove_one(k, t, keep)
                for m in note["marks"]:
                    x = Label(**m)
                    store._labels[store._id(x.key, x.time, gone)] = x           # with the date it had
            rcp = self._rcp_all()
            for rid, r in note["recipes"].items():
                if rid in rcp:
                    rcp[rid].update(r)
            if note["recipes"]:
                self._rcp_save(rcp)
            self._mrg_path().unlink(missing_ok=True)
        for s in (keep, gone):
            self.concept_train(s)
        return {"slug": keep, "back": gone}
