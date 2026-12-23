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

"What I love" starts from your Légendaires and keeps the patterns clearly more
common there than in the rest of your graded scenes: a pattern found in one half
of the scenes is counted in the other half. "My moments" lists every look that
keeps coming back in the moments you saved or gave a 👍; the ones clearly more
common there than in the rest of the same scenes come first.

State: state/concept_groups.json (and _vr, _love, _moments …) — the groups still to look at, what you named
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
BANKS = ("", "vr", "love", "lovevr", "moments", "momentsvr")     # patterns in flat scenes and in VR ones; the same, from your Légendaires; from your moments
LOVE_MIN = 40              # "What I love" needs this many Légendaires, and as many others to compare with
LOVE_REST = 1200           # …of which it reads at most this many
LOVE_SURE, LOVE_MORE = 3.0, 1.3     # more common in your Légendaires beyond luck (standard errors), and by this much
MOMENTS_MIN, MOMENTS_IN = 40, 20    # "My moments" needs this many, in this many scenes
MOMENT_SCENES = 5          # a look is listed when your moments show it in at least this many scenes
MOMENTS_MOST = 6000        # more moments than this: an even draw of them
MOMENT_SAME = 4.0          # seconds: a save and a 👍 this close are one moment
MOMENT_FRAME = 8.0         # …and the frame that stands for a moment is at most this far from it
MOMENT_STRAY = 0.6         # a moment that fits its look less than this, next to the others in it, isn't one of them
MOMENT_AWAY, MOMENT_REST = 30.0, 40    # its scene's other frames: this far from any moment, at most this many
MOMENT_ALIKE = (0.9, 0.8, 0.7, 0.6, 0.5)     # how far apart moments of one look may be, from loose to strict …
MOMENT_SPLIT = 0.6         # … going stricter while that separates looks that are less alike than this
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
        love, moments = bank.startswith("love"), bank.startswith("moments")
        mine = self._cg_moments_pool(idx, vr) if moments else None
        pool = self._cg_love_pool(idx, vr) if love else {r["scene_id"]: r for r in self._hl_pool_rows(None, vr=vr)}
        rows, which, spans, sids = self._cg_sample(idx, sk, pool)
        if not love and not moments and len({int(w) for w in which}) < MIN_SCENES:
            raise RuntimeError(f"this needs at least {MIN_SCENES} embedded Légendaire or Exceptionnelle {'VR' if vr else 'flat'} scenes")
        raw = _unit(sk.vecs[rows].astype(np.float32))
        at = sk.rows[rows]                             # the frames, as rows of the index
        kind = np.zeros(len(at), np.int8)              # 0 the usual sample; else see _cg_moments
        if moments:                                    # exact frames, which the sketch mostly skips, seen its way
            pool = {**pool, **mine["pool"]}
            starts = np.array([a for a, _, _ in spans])
            order = np.argsort(starts)
            which = np.concatenate([which, order[np.searchsorted(starts[order], mine["rows"], side="right") - 1]])
            raw = np.concatenate([raw, *(_unit(idx.take(mine["rows"][i:i + 8192]) @ sk.proj) for i in range(0, len(mine["rows"]), 8192))])
            at, kind = np.concatenate([at, mine["rows"]]), np.concatenate([kind, mine["kind"]])
        mean = raw.mean(axis=0)
        X = _unit(raw - mean)                          # what sets a frame apart, not what every frame shares
        if stopped():
            return {"groups": 0}
        stage("grouping look-alikes")
        from sklearn.cluster import MiniBatchKMeans

        t = idx.times[at].astype(np.float32)
        last = np.array([float(idx.times[b - 1]) for _, b, _ in spans], dtype=np.float32)[which]
        ends = (t < ENDS * last) | (t > (1 - ENDS) * last)
        rng = np.random.default_rng(0)
        if love:
            groups = self._cg_love(X, which, sids, pool)
        elif moments:
            groups = self._cg_moments(X, which, kind)
        else:
            k = int(np.clip(len(X) // FRAMES_PER_GROUP, 2, GROUPS))
            lab = MiniBatchKMeans(k, batch_size=4096, n_init=3, max_iter=60, random_state=0).fit_predict(X)
            groups = [(np.flatnonzero(lab == g), {}) for g in range(k)]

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
            # what you named or blacklisted on either list of this side
            had = [s for b in BANKS if b.endswith("vr") == vr for s in self._cg_state(b)["seen"]]
            had = [s for s in had if len(s["centre"]) == len(mean)]
        gone = _unit(np.asarray([s["centre"] for s in had], np.float32) - mean) if had else None
        tally = {"stamp": "", "scenes": 0, "found": 0, "named": 0, "blacklisted": 0, "skipped": 0}

        def drop(s):
            tally["named" if s.get("slug") else "blacklisted" if s.get("black") else "skipped"] += 1

        few = MOMENT_SCENES if moments else MIN_SCENES
        stamp, found = format(time.time_ns() // 1000, "x"), []
        tally["stamp"] = stamp
        for g, (mem, more) in enumerate(groups):
            if stopped():
                return {"groups": 0}
            if len(mem) < few:
                continue
            centre = _unit(X[mem].mean(axis=0))
            sim = X @ centre
            order = mem[np.argsort(-sim[mem])]
            best = one_per_scene(order, KEEP_FRAMES)
            if len(best) < few:
                continue
            tally["found"] += 1
            if gone is not None and float((like := gone @ centre).max()) >= SAME:
                drop(had[int(like.argmax())])          # you named or blacklisted this one before
                continue
            show = best[:SHOW]
            inside = np.zeros(len(X), bool)
            inside[mem] = True
            close = np.argsort(-sim)[: len(mem) + 600]
            shown = {int(which[i]) for i in show}
            outside = one_per_scene([i for i in close if not inside[i]], ROUND_EDGE, shown)
            fringe = one_per_scene(order[::-1], ROUND_EDGE, shown | {int(which[i]) for i in outside})
            far = one_per_scene(rng.permutation(np.flatnonzero(sim < np.median(sim)))[:200], ROUND_FAR * 3, shown)
            mix = [x for pair in zip(outside, fringe) for x in pair]
            mix += [x for x in outside + fringe if x not in mix]
            why = self._cg_doubt(show, sids, which, pool, ends, raw)
            if more.get("disliked"):
                why = "just as common where you gave a 👎"
            found.append({"id": f"{stamp}-{g}", "scenes": len({int(w) for w in which[mem]}),
                          "items": [item(i) for i in best], "edge": [item(i) for i in mix], "far": [item(i) for i in far],
                          "centre": [round(float(x), 5) for x in raw[mem].mean(axis=0)], "why": why,
                          "tight": float(sim[show].mean()), "names": [], **more})
            if job is not None and g % 20 == 0:
                job.progress = {"stage": "grouping look-alikes", "done": g, "total": len(groups)}
        stage("checking them against your concepts")
        self._cg_covered(found, vr)
        self._cg_names(found)
        with self._cg_lock():
            passed = state["later"][:]
        for f in found:
            f["again"] = self._cg_is_seen(f["centre"], passed, mean)
        # new ones first, then those you passed on; the clearest patterns in the most scenes
        # first, the doubtful ones behind them, and what a concept already covers at the back
        def turn(x):
            how = (-(x["share"][0] - x["share"][1]),) if love else (-x["clear"], -x["scenes"]) if moments \
                else (-x["tight"] * np.log(x["scenes"]),)
            return (x["again"], bool(x.get("covered")) and (love or moments), bool(x["why"]), *how)

        found.sort(key=turn)
        with self._cg_lock():
            # named or blacklisted while this ran: still gone
            seen_now = state["seen"][:]
            fresh = []
            for f in found:
                s = next((s for s in seen_now if self._cg_is_seen(f["centre"], [s], mean)), None)
                drop(s) if s else fresh.append(f)
            at1 = kind == 1 if moments else np.array([pool[sids[w]].get("tier") == "legendaire" for w in which], bool)
            tally["scenes"] = len({int(w) for w in which[at1]})
            if moments:
                tally["moments"] = int(at1.sum())
            state.update(groups=fresh, tally=tally if love or moments else None, mean=[round(float(x), 5) for x in mean], at=time.time(), last=None)
            self._cg_save(bank)
        return {"groups": len(fresh), "frames": len(X), "scenes": len({int(w) for w in which})}

    def _cg_love_pool(self, idx, vr: bool) -> dict:
        """{scene id: row} of your Légendaires and the other graded scenes."""
        rows = {str(x["scene_id"]): x for x in self._catalogue_all()
                if bool(x.get("vr")) == vr and str(x["scene_id"]) in idx.sid_key}
        best = [s for s, x in rows.items() if x.get("tier") == "legendaire"]
        rest = [s for s, x in rows.items() if x.get("tier") in ("exceptionnelle", "merveilleuse", "rejected")]
        kind = "VR " if vr else ""
        if len(best) < LOVE_MIN:
            raise RuntimeError(f"Not enough yet: this needs {LOVE_MIN} {kind}Légendaires that Peaks has looked at, and you have {len(best)}")
        if len(rest) < LOVE_MIN:
            raise RuntimeError(f"Not enough yet: this needs {LOVE_MIN} other graded {kind}scenes to compare your Légendaires with, and you have {len(rest)}")
        rest = np.random.default_rng(0).permutation(rest)[:LOVE_REST]
        return {s: rows[s] for s in [*best, *map(str, rest)]}

    def _cg_moments_pool(self, idx, vr: bool) -> dict:
        """The frames of the moments you saved or gave a 👍 (kind 1), other frames of the
        same scenes (2) and the moments you gave a 👎 (3), as rows of the index; and those
        scenes' catalogue rows. Lingering on a moment isn't an answer: not counted."""
        profile = self.cfg.markers.tag_name
        rows = {str(x["scene_id"]): x for x in self._catalogue_all()
                if bool(x.get("vr")) == vr and str(x["scene_id"]) in idx.sid_key}
        liked: dict[str, list] = {}
        down: dict[str, list] = {}
        try:
            for m in self._saved_markers(profile):
                liked.setdefault(str(m.get("scene_id")), []).append(float(m.get("seconds") or 0.0))
        except Exception:  # noqa: BLE001 — Stash can't say: your 👍s alone
            pass
        for lab in self._label_store().for_profile(profile):
            if lab.source == "explicit" and lab.key in idx.key_meta:
                sid = str(idx.key_meta[lab.key].get("scene_id"))
                (liked if lab.label == 1 else down).setdefault(sid, []).append(float(lab.time))

        def frames(sid, when) -> list:
            """The frame nearest each moment; ones close together count once."""
            a, b = idx._key_rows[idx.sid_key[sid]]
            out, last = [], None
            for w in sorted(when):
                if b <= a or (last is not None and w - last <= MOMENT_SAME):
                    continue
                k = int(np.argmin(np.abs(idx.times[a:b] - w)))
                if abs(float(idx.times[a + k]) - w) <= MOMENT_FRAME:
                    last = w
                    if a + k not in out:
                        out.append(a + k)
            return out

        got = {s: f for s, w in liked.items() if s in rows and (f := frames(s, w))}
        n = sum(len(f) for f in got.values())
        if n < MOMENTS_MIN or len(got) < MOMENTS_IN:
            what = "VR " if vr else ""
            raise RuntimeError(f"Not enough yet: this needs {MOMENTS_MIN} saved or liked moments in {MOMENTS_IN} {what}scenes that Peaks has "
                               f"looked at, and you have {n} in {len(got)}")
        if n > MOMENTS_MOST:
            keep = set(np.random.default_rng(0).permutation([i for f in got.values() for i in f])[:MOMENTS_MOST].tolist())
            got = {s: f for s, w in got.items() if (f := [i for i in w if i in keep])}
        at, kind = [], []
        for s, f in got.items():
            a, b = idx._key_rows[idx.sid_key[s]]
            tt = idx.times[a:b]
            away = np.flatnonzero(np.abs(tt[:, None] - np.asarray(liked[s], np.float32)[None]).min(axis=1) >= MOMENT_AWAY)
            if len(away) > MOMENT_REST:
                away = away[np.linspace(0, len(away) - 1, MOMENT_REST).round().astype(int)]
            at += f + [a + int(i) for i in away]
            kind += [1] * len(f) + [2] * len(away)
        for s, w in down.items():
            f = [i for i in frames(s, w) if i not in got.get(s, ())] if s in rows else []
            at += f
            kind += [3] * len(f)
        return {"rows": np.asarray(at, np.int64), "kind": np.asarray(kind, np.int8),
                "pool": {s: rows[s] for s in {*got, *(s for s in down if s in rows)}}}

    @staticmethod
    def _cg_moments(X, which, kind) -> list:
        """[(the moments that show one look, {"count", "of", "clear", "disliked"})] for every
        look in MOMENT_SCENES scenes or more. `clear`: how much more common it is at your
        moments than in the rest of those scenes, when that's beyond luck, else 0."""
        from scipy.cluster.hierarchy import fcluster, linkage

        fav = np.flatnonzero(kind == 1)
        M = X[fav].astype(np.float64)
        if len(fav) < 2:
            return []
        tree = linkage(M, "average", metric="cosine")
        cuts = [fcluster(tree, d, "distance") for d in MOMENT_ALIKE]

        def looks(m, level) -> list:
            """The looks inside these moments: one, or the several that a stricter cut tells apart."""
            for lv in range(level, len(cuts)):
                parts = [p for g in np.unique(cuts[lv][m]) if len(np.unique(which[fav[p := m[cuts[lv][m] == g]]])) >= MOMENT_SCENES]
                if len(parts) > 1:
                    C = _unit(np.stack([M[p].sum(axis=0) for p in parts]))
                    if float((C @ C.T).min()) < MOMENT_SPLIT:
                        return [x for p in parts for x in looks(p, lv + 1)]
            return [m]

        def per_scene(hit, k, side):
            """{scene: the share of its frames of this kind that show it}, on one side"""
            i = np.flatnonzero((kind == k) & side)
            s, inv = np.unique(which[i], return_inverse=True)
            return s, np.bincount(inv, hit[i], len(s)) / np.maximum(1, np.bincount(inv, minlength=len(s)))

        def compare(m) -> tuple[float, bool]:
            """Learned from the moments in one half of the scenes, counted in the other half, both ways."""
            a, b, d = [], [], []
            for h in (0, 1):
                here, own = half[which] == h, m[half[which[m]] == h]
                if len(own) < 3:
                    continue
                whole = X[own].sum(axis=0)
                sim = X @ _unit(whole)
                fair = sim.copy()                      # its own moments are judged against the others in it
                fair[own] = (_unit(whole - X[own]) * X[own]).sum(axis=1)
                mine, rest = fair[here & (kind == 1)], fair[here & (kind == 2)]
                # where it ends: what tells moments from the rest best
                edge = max(np.quantile(fair[own], np.linspace(0.02, 0.98, 25)), key=lambda e: (mine >= e).mean() - (rest >= e).mean())
                hit = (sim >= edge).astype(float)
                s1, x = per_scene(hit, 1, ~here)
                s2, y = per_scene(hit, 2, ~here)
                both = np.intersect1d(s1, s2)
                a.append(x[np.searchsorted(s1, both)])
                b.append(y[np.searchsorted(s2, both)])
                d.append(per_scene(hit, 3, half[which] != h)[1])
            if not a:
                return 0.0, False
            a, b, d = np.concatenate(a), np.concatenate(b), np.concatenate(d)
            gain = a - b
            sure = (len(gain) >= 3 and (gain > 0).sum() >= 3 and a.mean() >= LOVE_MORE * b.mean()
                    and gain.mean() >= LOVE_SURE * max(float(gain.std(ddof=1)), 1e-6) / np.sqrt(len(gain)))
            return float(gain.mean()) if sure else 0.0, len(d) >= 10 and float(d.mean()) * LOVE_MORE >= float(a.mean()) > 0

        scenes = np.unique(which)
        half = np.zeros(int(which.max()) + 1, int)
        half[scenes] = np.random.default_rng(1).permutation(len(scenes)) % 2
        out = []
        for g in np.unique(cuts[0]):
            for m in looks(np.flatnonzero(cuts[0] == g), 1):
                whole = M[m].sum(axis=0)
                own = (_unit(whole - M[m]) * M[m]).sum(axis=1)
                m = fav[m[own >= MOMENT_STRAY * np.median(own)]]
                if len(np.unique(which[m])) < MOMENT_SCENES:
                    continue
                clear, disliked = compare(m)
                out.append((m, {"count": len(m), "of": len(fav), "clear": round(clear, 4), "disliked": disliked}))
        return out

    @staticmethod
    def _cg_love(X, which, sids, pool) -> list:
        """[(the frames of a pattern among your Légendaires, [its share of your Légendaires,
        its share of the rest])]: only patterns clearly more common in your Légendaires."""
        from sklearn.cluster import MiniBatchKMeans

        at = np.flatnonzero(np.r_[True, np.diff(which) != 0])       # the frames are in scene order: where each scene starts
        scene = np.repeat(np.arange(len(at)), np.diff(np.r_[at, len(which)]))
        ids = [str(sids[which[i]]) for i in at]
        tier = [pool[s].get("tier") for s in ids]
        best = np.array([x == "legendaire" for x in tier])
        rest = np.array([x in ("exceptionnelle", "merveilleuse", "rejected") for x in tier])
        fav = best[scene]
        half = np.random.default_rng(1).permutation(len(ids)) % 2
        kept: list = []
        for h in (0, 1):
            mine = np.flatnonzero(fav & (half[scene] == h))
            other = best & (half != h)
            k = int(np.clip(len(mine) // FRAMES_PER_GROUP, 2, GROUPS // 2))
            if len(mine) < k or not other.any():
                continue
            km = MiniBatchKMeans(k, batch_size=4096, n_init=3, max_iter=60, random_state=0).fit(X[mine])
            for g in range(k):
                m = mine[km.labels_ == g]
                if not len(m):
                    continue
                c = _unit(X[m].mean(axis=0))
                sim = X @ c
                edge = float(np.quantile(sim[m], 0.25))
                has = np.maximum.reduceat(sim, at) >= edge
                a, b, na, nb = has[other].mean(), has[rest].mean(), other.sum(), rest.sum()
                al = (has[other].sum() + has[rest].sum()) / (na + nb)
                sure = (a - b) / max(1e-9, np.sqrt(al * (1 - al) * (1 / na + 1 / nb)))
                if sure >= LOVE_SURE and a >= LOVE_MORE * b:
                    kept.append((float(a - b), c, np.flatnonzero(fav & (sim >= edge)), [round(float(a), 3), round(float(b), 3)]))
        out: list = []
        for gain, c, mem, share in sorted(kept, key=lambda x: -x[0]):       # both halves find the same ones: once each
            if not any(float(c @ o[0]) >= SAME for o in out):
                out.append((c, mem, share))
        return [(mem, {"share": share}) for _, mem, share in out]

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
                    f["why"], f["covered"] = f"looks like “{nm}”, which you already have", True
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
                   "skipped": sum(self._cg_old_skip(s) for s in st["seen"]), "tally": None}
            if t := st.get("tally"):                   # with what you named or blacklisted since it looked
                now = [s for s in st["seen"] if str(s.get("id", "")).startswith(t["stamp"] + "-")]
                out["tally"] = {**{k: v for k, v in t.items() if k != "stamp"},
                                "named": t["named"] + sum(bool(s.get("slug")) for s in now),
                                "blacklisted": t["blacklisted"] + sum(bool(s.get("black")) for s in now)}
            if st["groups"]:
                g = st["groups"][0]
                out["group"] = {"id": g["id"], "scenes": g["scenes"], "why": g["why"], "names": g["names"][:5],
                                "again": bool(g.get("again")), "share": g.get("share"),
                                "count": g.get("count"), "of": g.get("of"), "clear": bool(g.get("clear")),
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

    def _cg_renamed(self, slug: str, old: str, new: str) -> None:
        """A concept goes by another name now: so do the patterns that mention it."""
        said = "looks like “{}”, which you already have".format
        with self._cg_lock():
            for bank in BANKS:
                if bank.endswith("vr") != self._cx_is_vr(slug):
                    continue
                hit = [g for g in self._cg_state(bank)["groups"] if g.get("why") == said(old)]
                for g in hit:
                    g["why"], g["names"] = said(new), [new if n == old else n for n in g["names"]]
                if hit:
                    self._cg_save(bank)

    def _cg_mark(self, name: str, items: list[dict], bank: str = "") -> tuple[dict, list]:
        """Save marks, and what they replaced (for Undo): [key, t, label before or None, its scene]."""
        vr = bank.endswith("vr")
        slug = self._cx_find(name, vr)
        was = {} if slug is None else {(x.key, round(x.time, 2)): int(x.label) for x in self._cx_store().for_profile(slug)}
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
            new = self._cx_find(name, bank.endswith("vr")) is None
            out, was = self._cg_mark(name, items, bank)
            slug = out["slug"]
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
