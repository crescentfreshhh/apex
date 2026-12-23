"""Discover: Peaks finds the pattern, you name it.

Instead of hunting for frames that show a concept, you're handed groups of
frames that look alike — one frame a scene, from many scenes — and say what
they are. A name saves the group as marks for that concept (peaks.web.concepts);
nothing is marked, and no concept is made, until you save.

The frames come from the Légendaire and Exceptionnelle scenes, sampled
evenly from the in-memory sketch (peaks.sketch): no decoding, no GPU, and the
index is never loaded for it. Grouping runs as a background job you start; a
page only reads what it kept.

Flat and VR scenes are looked through apart, each with its own list.

State: state/concept_groups.json (and _vr) — the groups still to look at, what you named
or blacklisted (recognised by likeness, so it stays gone after a refresh), what
you passed on for now (back of the line), and the last step for Undo.
"""

from __future__ import annotations

import json
import threading
import time

import numpy as np

SAMPLE = 60_000            # frames looked at, spread evenly over the scenes
GROUPS = 400               # at most this many groups …
FRAMES_PER_GROUP = 40      # … and about this many frames in each when the library is small
MIN_SCENES = 12            # a pattern shows up in at least this many scenes
LATER = 400                # batches you passed on that stay at the back after looking again
KEEP_FRAMES = 96           # frames kept per group (one a scene)
SHOW = 24
ROUND_EDGE, ROUND_FAR = 8, 4   # the short round after naming: borderline frames, then clearly different ones
SAME = 0.85                # two groups this alike are the same pattern
MOSTLY = 0.6               # "mostly" one performer / studio / the ends of scenes
COMMON = 0.3               # …unless that performer or studio is this much of the pool anyway
IDENTICAL = 0.97           # frames this alike across scenes are blanks and title cards, not a pattern
BANKS = ("", "vr")          # flat scenes' patterns, VR scenes' patterns
COVERED = 0.7              # this share already shows a concept you taught
ENDS = 0.02                # first / last share of a scene
WAIT_FOR = ("ingest", "embed", "fix", "warmup", "sync", "backup", "restore")


def _unit(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)


class ConceptGroupsMixin:
    # --- what's kept ---------------------------------------------------------------------

    def _cg_lock(self) -> threading.RLock:
        return self.__dict__.setdefault("_cg_lk", threading.RLock())

    def _cg_path(self, bank: str = ""):
        return self._state_dir() / ("concept_groups" + (f"_{bank}" if bank else "") + ".json")

    def _cg_state(self, bank: str = "") -> dict:
        """What's kept for one bank of patterns: "" flat scenes, "vr" VR scenes."""
        kept = self.__dict__.setdefault("_cg_d", {})
        d = kept.get(bank)
        if d is None:
            try:
                d = json.loads(self._cg_path(bank).read_text())
            except (OSError, ValueError):
                d = {}
            if not isinstance(d, dict):
                d = {}
            for k, v in (("groups", []), ("seen", []), ("later", []), ("mean", None), ("at", None), ("last", None)):
                d.setdefault(k, v)
            kept[bank] = d
        return d

    @staticmethod
    def _cg_bank(bank) -> str:
        bank = str(bank or "")
        if bank not in BANKS:
            raise ValueError("no such list of patterns")
        return bank

    def _cg_save(self, bank: str = "") -> None:
        from .. import atomic

        p = self._cg_path(bank)
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(p, self._cg_state(bank))

    # --- finding the groups (a job) --------------------------------------------------------

    def run_concept_groups(self, job=None, wait_on=None, bank: str = "") -> dict:
        """Group the pool's frames by look. `wait_on()` names the library work that's
        running, if any: this waits its turn."""
        def stage(s):
            if job is not None:
                job.progress = {"stage": s}

        def stopped():
            return job is not None and job.cancelled

        while wait_on is not None and (busy := wait_on()):
            if stopped():
                return {"groups": 0}
            stage(f"waiting for {busy} to finish")
            time.sleep(1.0)
        stage("gathering frames")
        model = self._model_name()
        idx = self._hl_loaded(model)
        if idx is None or idx.size == 0:
            raise RuntimeError("Peaks is still loading your library's frames — try again in a few minutes")
        sk = self._hl_sketch(model, build=False) or self._hl_sketch_build(model, wait=True)
        if sk is None:
            raise RuntimeError("your library's frames changed while Peaks was reading them — try again")
        vr = bank.endswith("vr")
        pool = {r["scene_id"]: r for r in self._hl_pool_rows(None, vr=vr)}
        rows, which, spans, sids = self._cg_sample(idx, sk, pool)
        if len({int(w) for w in which}) < MIN_SCENES:
            raise RuntimeError(f"this needs at least {MIN_SCENES} embedded Légendaire or Exceptionnelle {'VR' if vr else 'flat'} scenes")
        raw = _unit(sk.vecs[rows].astype(np.float32))
        mean = raw.mean(axis=0)
        X = _unit(raw - mean)                          # what sets a frame apart, not what every frame shares
        if stopped():
            return {"groups": 0}
        stage("grouping look-alikes")
        from sklearn.cluster import MiniBatchKMeans

        k = int(np.clip(len(X) // FRAMES_PER_GROUP, 2, GROUPS))
        lab = MiniBatchKMeans(k, batch_size=4096, n_init=3, max_iter=60, random_state=0).fit_predict(X)
        t = idx.times[sk.rows[rows]].astype(np.float32)
        last = np.array([float(idx.times[b - 1]) for _, b, _ in spans], dtype=np.float32)[which]
        ends = (t < ENDS * last) | (t > (1 - ENDS) * last)
        rng = np.random.default_rng(0)

        def item(i):
            return [spans[which[i]][2], round(float(t[i]), 2), sids[which[i]]]

        def one_per_scene(order, n, skip=()):
            out, seen = [], set(skip)
            for i in order:
                w = int(which[i])
                if w in seen:
                    continue
                seen.add(w)
                out.append(int(i))
                if len(out) >= n:
                    break
            return out

        state = self._cg_state(bank)
        with self._cg_lock():
            gone = [np.asarray(s["centre"], np.float32) for s in state["seen"]]
        gone = _unit(np.stack([g for g in gone if len(g) == len(mean)]) - mean) if any(
            len(g) == len(mean) for g in gone) else None
        stamp, found = format(int(time.time()), "x"), []
        for g in range(k):
            if stopped():
                return {"groups": 0}
            mem = np.flatnonzero(lab == g)
            if len(mem) < MIN_SCENES:
                continue
            centre = _unit(X[mem].mean(axis=0))
            if gone is not None and float((gone @ centre).max()) >= SAME:
                continue                               # you named or blacklisted this one before
            sim = X @ centre
            order = mem[np.argsort(-sim[mem])]
            best = one_per_scene(order, KEEP_FRAMES)
            if len(best) < MIN_SCENES:
                continue
            show = best[:SHOW]
            near = np.argsort(-sim)[: len(mem) + 600]
            shown = {int(which[i]) for i in show}
            outside = one_per_scene([i for i in near if lab[i] != g], ROUND_EDGE, shown)
            fringe = one_per_scene(order[::-1], ROUND_EDGE, shown | {int(which[i]) for i in outside})
            far = one_per_scene(rng.permutation(np.flatnonzero(sim < np.median(sim)))[:200], ROUND_FAR * 3, shown)
            mix = [x for pair in zip(outside, fringe) for x in pair]
            mix += [x for x in outside + fringe if x not in mix]
            why = self._cg_doubt(show, sids, which, pool, ends, raw)
            found.append({"id": f"{stamp}-{g}", "scenes": len({int(w) for w in which[mem]}),
                          "items": [item(i) for i in best], "edge": [item(i) for i in mix], "far": [item(i) for i in far],
                          "centre": [round(float(x), 5) for x in raw[mem].mean(axis=0)], "why": why,
                          "tight": float(sim[show].mean()), "names": []})
            if job is not None and g % 20 == 0:
                job.progress = {"stage": "grouping look-alikes", "done": g, "total": k}
        stage("checking them against your concepts")
        self._cg_covered(found, vr)
        self._cg_names(found)
        with self._cg_lock():
            passed = state["later"][:]
        for f in found:
            f["again"] = self._cg_is_seen(f["centre"], passed, mean)
        # new ones first, then those you passed on; the clearest patterns in the most
        # scenes first, the doubtful ones at the back
        found.sort(key=lambda x: (x["again"], bool(x["why"]), -x["tight"] * np.log(x["scenes"])))
        with self._cg_lock():
            # named or blacklisted while this ran: still gone
            seen_now = state["seen"][:]
            fresh = [f for f in found if not self._cg_is_seen(f["centre"], seen_now, mean)]
            state.update(groups=fresh, mean=[round(float(x), 5) for x in mean], at=time.time(), last=None)
            self._cg_save(bank)
        return {"groups": len(fresh), "frames": len(X), "scenes": len({int(w) for w in which})}

    @staticmethod
    def _cg_sample(idx, sk, pool):
        """Sketch rows spread evenly over the pool's scenes: (sketch rows, each one's
        span, the spans, the spans' scene ids)."""
        lay = sk._layout(idx)
        spans, sids, which = lay["spans"], lay["sids"], lay["which"]
        ok = np.fromiter((s in pool for s in sids), bool, count=len(sids))
        rr = np.flatnonzero(ok[which])
        n = len(np.unique(which[rr])) or 1
        per = max(1, SAMPLE // n)
        cut = np.flatnonzero(np.diff(which[rr])) + 1
        take = []
        for seg in np.split(rr, cut):
            if len(seg) > per:
                seg = seg[np.linspace(0, len(seg) - 1, per).round().astype(int)]
            take.append(seg)
        rows = np.concatenate(take) if take else np.zeros((0,), np.int64)
        return rows, which[rows], spans, sids

    @staticmethod
    def _cg_doubt(show, sids, which, pool, ends, raw) -> str | None:
        """Why a group goes to the back of the line (None = it doesn't)."""
        c = _unit(raw[show].mean(axis=0))
        if float((raw[show] @ c).mean()) >= IDENTICAL:
            return "nearly identical frames"
        if float(ends[show].mean()) > MOSTLY:
            return "mostly the start or end of scenes"
        rows = [pool[sids[which[i]]] for i in show]
        for what, of in (("performer", lambda r: r.get("performer_ids") or []),
                         ("studio", lambda r: [r["studio"]] if r.get("studio") else [])):
            n: dict = {}
            for r in rows:
                for x in set(of(r)):
                    n[x] = n.get(x, 0) + 1
            if not n:
                continue
            top = max(n, key=n.get)
            if n[top] > MOSTLY * len(rows):
                if sum(top in of(r) for r in pool.values()) < COMMON * len(pool):
                    return f"mostly one {what}"
        return None

    def _cg_covered(self, found: list[dict], vr: bool) -> None:
        taught = self.trained_concepts(vr=vr)
        for f in found:
            for slug, nm in taught:
                p = self._cx_says(slug, [(k, t) for k, t, _ in f["items"][:8]])
                if len(p) and float((p > 0.5).mean()) >= COVERED:
                    f["why"] = f"looks like “{nm}”, which you already have"
                    f["names"] = [nm]
                    break

    def _cg_names(self, found: list[dict]) -> None:
        """A few names to start from, when the text-search model is already loaded."""
        try:
            clip = self._hl_loaded(self._clip_name())
            if clip is None or (self.__dict__.get("_vocab_cache") is None and getattr(self, "_clip", None) is None):
                return
            labels, mat = self._vocab_matrix()
            got, V = [], []
            for f in found:
                vs = [v for k, t, _ in f["items"][:8] if (v := clip.vector_at(k, t)) is not None]
                if vs:
                    got.append(f)
                    V.append(_unit(np.mean(vs, axis=0)))
            if len(got) < 3:
                return
            S = np.stack(V) @ mat.T
            S = (S - S.mean(axis=0)) / (S.std(axis=0) + 1e-6)       # what fits this group more than the others
            for f, s in zip(got, S):
                for j in np.argsort(-s)[:4]:
                    nm = labels[int(j)].removeprefix("a ").removeprefix("an ")
                    if nm not in f["names"]:
                        f["names"].append(nm)
        except Exception:  # noqa: BLE001 — names are only a hint
            pass

    # --- one group at a time -------------------------------------------------------------------

    @staticmethod
    def _cg_is_seen(centre, seen: list[dict], mean) -> bool:
        c = np.asarray(centre, np.float32)
        S = [s["centre"] for s in seen if len(s["centre"]) == len(c)]
        if not S:
            return False
        m = np.asarray(mean, np.float32)
        return float((_unit(np.asarray(S, np.float32) - m) @ _unit(c - m)).max()) >= SAME

    @staticmethod
    def _cg_frames(items) -> list[dict]:
        return [{"key": k, "t": t, "scene_id": sid, "thumb": f"/api/frame?key={k}&t={t:g}"} for k, t, sid in items]

    def _cg_own(self, items, bank: str) -> list:
        """The frames still on this side: a scene may have been tagged VR since."""
        vr, vrs = bank.endswith("vr"), self._cx_vr_scenes()
        return [x for x in items if (str(x[2]) in vrs) == vr]

    def concept_groups(self, n: int = SHOW, bank: str = "") -> dict:
        """The next group to look at. Read-only."""
        with self._cg_lock():
            st = self._cg_state(bank)
            out = {"at": st["at"], "left": len(st["groups"]), "group": None,
                   "undo": (st["last"] or {}).get("label"),
                   "skipped": sum(self._cg_old_skip(s) for s in st["seen"])}
            if st["groups"]:
                g = st["groups"][0]
                out["group"] = {"id": g["id"], "scenes": g["scenes"], "why": g["why"], "names": g["names"][:5],
                                "again": bool(g.get("again")),
                                "items": self._cg_frames(self._cg_own(g["items"], bank)[:n])}
            return out

    def _cg_get(self, gid: str, bank: str = "") -> tuple[int, dict]:
        for i, g in enumerate(self._cg_state(bank)["groups"]):
            if g["id"] == gid:
                return i, g
        raise LookupError("that group isn't in the list any more — here's the next one")

    def concept_group_later(self, gid: str, bank: str = "") -> dict:
        """Another batch, please: this one goes to the back and may come round again."""
        with self._cg_lock():
            st = self._cg_state(bank)
            i, g = self._cg_get(gid, bank)
            st["groups"].append(st["groups"].pop(i))
            g["again"] = True
            st["later"] = (st["later"] + [{"centre": g["centre"]}])[-LATER:]
            st["last"] = {"kind": "later", "label": "new batch", "group": g}
            self._cg_save(bank)
        return {"later": gid, "left": len(st["groups"])}

    def concept_group_blacklist(self, gid: str, bank: str = "") -> dict:
        """Never show this pattern again, not even after looking again."""
        with self._cg_lock():
            st = self._cg_state(bank)
            i, g = self._cg_get(gid, bank)
            st["groups"].pop(i)
            st["seen"].append({"id": gid, "centre": g["centre"], "black": True, "at": time.time()})
            st["last"] = {"kind": "blacklist", "label": "blacklist", "group": g}
            self._cg_save(bank)
        return {"blacklisted": gid}

    @staticmethod
    def _cg_old_skip(s: dict) -> bool:
        """Hidden by the old Skip button: neither named nor blacklisted on purpose."""
        return not s.get("slug") and not s.get("black")

    def concept_group_unskip(self, bank: str = "") -> dict:
        """Forget what the old Skip hid. The patterns return the next time Peaks looks."""
        with self._cg_lock():
            st = self._cg_state(bank)
            keep = [s for s in st["seen"] if not self._cg_old_skip(s)]
            n = len(st["seen"]) - len(keep)
            st["seen"] = keep
            self._cg_save(bank)
        return {"back": n}

    # --- naming -----------------------------------------------------------------------------------

    def _cg_mark(self, name: str, items: list[dict], bank: str = "") -> tuple[dict, list]:
        """Save marks, and what they replaced (for Undo): [key, t, label before or None, its scene]."""
        vr = bank.endswith("vr")
        slug = self._cx_slug_for(name, vr)
        was = {(x.key, round(x.time, 2)): int(x.label) for x in self._cx_store().for_profile(slug)}
        out = self.concept_label_many(name, items, vr=vr)
        return out, [[x["key"], round(float(x["t"]), 2), was.get((x["key"], round(float(x["t"]), 2))),
                      x.get("scene_id")] for x in items]

    def concept_group_name(self, gid: str, name: str, no: list | None = None, n: int = SHOW,
                           bank: str = "") -> dict:
        """This group is `name`: its shown frames are yes, except the ones in `no`
        ([[key, t], …]). Returns the short round that shows where it ends."""
        from .concepts import _slug

        name = (name or "").strip()
        if not _slug(name):
            raise ValueError("give it a name — a few plain words")
        off = {(str(k), round(float(t), 2)) for k, t in no or []}
        with self._cg_lock():
            st = self._cg_state(bank)
            i, g = self._cg_get(gid, bank)
            items = [{**f, "label": 0 if (f["key"], f["t"]) in off else 1} for f in self._cg_frames(self._cg_own(g["items"], bank)[:n])]
            if not any(x["label"] for x in items):
                raise ValueError("every frame is marked as not it — blacklist the batch instead")
            slug = self._cx_slug_for(name, bank.endswith("vr"))
            new = slug not in self._cx_reg()
            out, was = self._cg_mark(name, items, bank)
            st["groups"].pop(i)
            st["seen"].append({"id": gid, "centre": g["centre"], "slug": slug, "at": time.time()})
            st["last"] = {"kind": "name", "label": f"“{out['name']}”", "group": g, "slug": slug, "new": new, "was": was}
            self._cg_save(bank)
            done = self._cx_store().labeled_ids(slug)
            edge = [x for x in self._cg_own(g["edge"], bank) if (x[0], x[1]) not in done][:ROUND_EDGE]
            used = {x[2] for x in edge}
            far = [x for x in self._cg_own(g["far"], bank) if (x[0], x[1]) not in done and x[2] not in used][:ROUND_FAR]
            out["round"] = self._cg_frames(edge + far)
        return out

    def concept_group_round(self, slug: str, items: list[dict], bank: str = "") -> dict:
        """The round after naming. Its marks belong to that naming: Undo takes both back."""
        with self._cg_lock():
            st = self._cg_state(bank)
            nm = self._cx_reg()[self._cx_slug_of(slug)]["name"]
            out, was = self._cg_mark(nm, items, bank)
            last = st["last"]
            if last and last["kind"] == "name" and last["slug"] == out["slug"]:
                have = {(k, t) for k, t, *_ in last["was"]}
                last["was"] += [w for w in was if (w[0], w[1]) not in have]
                self._cg_save(bank)
        return out

    def concept_group_undo(self, bank: str = "") -> dict:
        """Take back the last name, new batch or blacklist — only what that step did."""
        from ..labels import LabelStore

        with self._cg_lock():
            st = self._cg_state(bank)
            last = st["last"]
            if not last:
                raise LookupError("nothing to undo")
            g = last["group"]
            if last["kind"] in ("later", "split"):       # (split: a step kept from before that button went)
                st["groups"] = [x for x in st["groups"] if x["id"] not in {g["id"], *last.get("parts", [])}]
                if last["kind"] == "later" and st["later"]:
                    st["later"].pop()
                    g = {**g, "again": False}
            else:
                st["seen"] = [s for s in st["seen"] if s.get("id") != g["id"]]
            if last["kind"] == "name" and last["slug"] in self._cx_reg():
                slug = last["slug"]
                with LabelStore.editing(self._cx_labels_path()) as store:
                    for k, t, label, sid in last["was"]:
                        if label is None:
                            store.remove_one(k, t, slug)
                        else:
                            store.add(k, t, label, slug, scene_id=sid)
                    left = sum(store.counts(slug))
                if last["new"] and not left:
                    self.concept_delete(slug)
                else:
                    self.concept_train(slug)
            st["groups"].insert(0, g)
            st["last"] = None
            self._cg_save(bank)
        return {"undone": last["kind"]}
