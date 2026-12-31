"""Finding duplicates: likely pairs from three places, each checked on the footage itself.

  1. Stash's own finder (one small fingerprint per video), from exact to its loosest
  2. the details: the same performer, studio and date, or nearly the same title
  3. scenes whose stored frames look alike overall, whoever is named on them

`peaks.samefootage` decides, on the frames already stored: no video is read. Kinds of group:
  same        nearly all of both is the same footage: a copy to keep is suggested
  part        a cut or a clip, always two scenes: what they share is shown, and nothing is suggested
  unchecked   Stash is sure, but the footage couldn't be checked, or doesn't agree

How strict it is, is measured on your library every time: the same scenes are compared with one played
backwards, where anything that "matches" is chance, and the bar is put above that.

What was found is kept in duplicates_found.json, so it's there after a restart.
"""

from __future__ import annotations

import difflib
import logging
import re
import time
from pathlib import Path

import numpy as np

from .. import cores
from .. import samefootage as sf
from ..cache import EmbeddingCache

NEAR = 10                    # the scenes that look most like one, checked with it
PROBES, PROBE_S, PROBE_DIM = 12, 24.0, 64
BIG = 40                     # a loose group of Stash's bigger than this isn't one scene's copies
BACKWARDS = 400              # pairs compared with one played backwards
_JUNK = re.compile(r"\b(2160p?|1440p?|1080p?|720p?|480p?|360p?|[48]k|uhd|fhd|hd|sd|web|webrip|web dl|rip|mp4|mkv|wmv|xxx|h ?26[45]|x26[45]|hevc|avc|av1|aac|hdr|\d+fps|upscaled?|remaster(ed)?)\b")
_log = logging.getLogger("peaks.web")


def title_key(title: str) -> str:
    """A title without what differs between copies of one file."""
    t = re.sub(r"[^a-z0-9]+", " ", (title or "").lower())
    t = re.sub(r"\bh 26([45])\b", r"h26\1", t)
    return " ".join(_JUNK.sub(" ", t).split())


def _clock(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _long(s: float) -> str:
    return f"{int(s)} seconds" if s < 90 else f"{round(s / 60)} minutes"


class Tracks:
    """The library's tracks, small: whole numbers with a scale each."""

    def __init__(self):
        self.of: dict[str, tuple[np.ndarray, float]] = {}
        self._last: dict[str, np.ndarray] = {}

    def put(self, sid: str, tr: np.ndarray) -> None:
        m = float(np.abs(tr).max()) or 1.0
        self.of[sid] = (np.rint(tr / m * 127).astype(np.int8), m / 127)

    def __contains__(self, sid: str) -> bool:
        return sid in self.of

    def raw(self, sid: str) -> np.ndarray:
        x, s = self.of[sid]
        return x.astype(np.float32) * s

    def changes(self, sid: str) -> np.ndarray:
        hit = self._last.get(sid)
        if hit is None:
            hit = sf.changes(self.raw(sid))
            if len(self._last) > 64:                                     # (asked for in runs of the same scene)
                self._last = {}
            self._last[sid] = hit
        return hit


class DupeFindMixin:
    # --- what's kept ---------------------------------------------------------------------------------

    def _dupe_found_path(self) -> Path:
        return self._state_dir() / "duplicates_found.json"

    def cached_duplicates(self) -> dict | None:
        """The last search's groups, also after a restart."""
        if self.__dict__.get("_dupe_cache") is None and not self.__dict__.get("_dupe_read"):
            from .. import atomic

            self._dupe_read = True
            try:
                d = atomic.read_json(self._dupe_found_path(), default=None, set_aside=True)
                if isinstance(d, dict) and isinstance(d.get("groups"), list):
                    self._dupe_cache = d
            except Exception:  # noqa: BLE001 — a search makes it again
                _log.exception("the saved duplicates can't be read")
        return self.__dict__.get("_dupe_cache")

    def _dupe_keep(self) -> None:
        """Save them. The page reads everything again from Stash, so this only follows a search or an answer."""
        from .. import atomic

        d = self.__dict__.get("_dupe_cache")
        if not d:
            return
        slim = [{**g, "scenes": [{k: v for k, v in r.items() if k != "stream"} for r in g["scenes"]], "picture": {}} for g in [*d["groups"], *(d.get("held") or [])]]
        try:
            atomic.write_json(self._dupe_found_path(), {**{k: v for k, v in d.items() if k != "held"}, "groups": slim})
        except OSError:
            _log.exception("the duplicates found couldn't be saved")

    def same_video_groups(self) -> list[dict]:
        """Groups that are copies of one video: not cuts or clips."""
        return [g for g in (self.cached_duplicates() or {}).get("groups") or [] if g.get("kind") != "part"]

    def duplicate_count(self) -> int | None:
        """Groups to go through; None before the first search."""
        return len(self.same_video_groups()) if self.cached_duplicates() else None

    # --- tracks ----------------------------------------------------------------------------------------

    def _dupe_tracks(self, rows: list[dict], job=None, load: bool = True) -> Tracks:
        """`load`: with the library's index; without, from each scene's own frames (a few new ones)."""
        model, out = self._model_name(), Tracks()
        idx = self.index(model) if load else None
        if idx is not None and not idx.size:
            return out
        proj, cache = {}, EmbeddingCache(self.cfg.embedding.cache_dir)

        def one(r):
            sid = r["scene_id"]
            try:
                if idx is not None:
                    key = idx.sid_key.get(sid)
                    if key is None:
                        return sid, None
                    a, b = idx._key_rows[key]
                    t, v = idx.times[a:b], idx.rows(a, b)
                else:
                    t, v, _ = cache.load(r["fingerprint"], model)
                P = proj.get(v.shape[1])
                if P is None:
                    P = proj[v.shape[1]] = sf.projection(v.shape[1])
                return sid, sf.track(t, np.asarray(v, np.float32) @ P)
            except Exception:  # noqa: BLE001 — not scanned, or its frames can't be read: it isn't checked
                return sid, None
        for i, (sid, tr) in enumerate(cores.each(one, rows)):
            if tr is not None and len(tr) >= 6:
                out.put(sid, tr)
            if job is not None:
                if job.cancelled:
                    break
                if i % 100 == 0:
                    job.progress = {"stage": "reading the stored frames", "done": i, "total": len(rows)}
        return out

    @staticmethod
    def _dupe_near(tr: Tracks, vr: set[str], job=None) -> list[tuple[str, str]]:
        """Scenes that look alike overall: a few moments of each against everyone's, averaged so that a few
        seconds more or less don't matter. A clip finds the scene it's from, not the other way round."""
        ids = sorted(tr.of)
        if len(ids) < 2:
            return []
        k = max(1, int(PROBE_S / sf.STEP))
        W, Q, start = [], [], [0]
        for s in ids:
            x = tr.raw(s)[:, :PROBE_DIM]
            n = max(1, len(x) // k)
            w = np.add.reduceat(x[:max(n * k, 1)], np.arange(0, max(n * k, 1), k), axis=0)
            W.append(w)
            start.append(start[-1] + len(w))
        mean = np.concatenate(W).mean(axis=0)
        W = [w - mean for w in W]
        W = [w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-6) for w in W]
        Q = [w[np.linspace(0, len(w) - 1, PROBES).round().astype(int)] for w in W]
        all_, first = np.concatenate(W).astype(np.float32), np.array(start[:-1])
        blocks, i = [], 0
        while i < len(ids):                                              # whole scenes, up to 60,000 points at once
            j = max(i + 1, int(np.searchsorted(start, start[i] + 60_000, side="right")) - 1)
            blocks.append((i, min(j, len(ids))))
            i = blocks[-1][1]
        isvr = np.array([s in vr for s in ids])

        def one(s: slice):
            q = np.concatenate(Q[s])
            got = np.empty((s.stop - s.start, len(ids)), np.float32)
            for a, b in blocks:
                m = np.maximum.reduceat(q @ all_[start[a]:start[b]].T, first[a:b] - start[a], axis=1)
                got[:, a:b] = m.reshape(-1, PROBES, b - a).mean(axis=1)
            got[isvr[s][:, None] != isvr[None, :]] = -9
            got[np.arange(len(got)), np.arange(s.start, s.stop)] = -9
            n = min(NEAR, len(ids) - 1)
            best = np.argpartition(-got, n - 1, axis=1)[:, :n]
            return [(ids[s.start + x], ids[y]) for x in range(len(got)) for y in best[x] if got[x, y] > 0]
        out, parts = [], cores.split(len(ids), 8)
        for i, got in enumerate(cores.each(one, parts)):
            out += got
            if job is not None:
                if job.cancelled:
                    break
                if i % 20 == 0:
                    job.progress = {"stage": "looking for scenes that look alike", "done": i * 8, "total": len(ids)}
        return out

    @staticmethod
    def _dupe_by_details(rows: list[dict], only: set[str] | None = None) -> list[tuple[str, str]]:
        """The same performer, studio and date, or nearly the same title."""
        out, by, title, who = set(), {}, {}, {}
        for r in rows:
            sid, k = r["scene_id"], title_key(r.get("title") or "")
            if len(k.split()) >= 3:
                title.setdefault(k, []).append(sid)
            for p in r.get("performer_ids") or []:
                who.setdefault(p, []).append((sid, k))
                if r.get("date") and r.get("studio"):
                    by.setdefault((p, r["studio"].lower(), r["date"]), []).append(sid)
        for g in [*by.values(), *title.values()]:
            if len(g) <= BIG:
                out |= {tuple(sorted((a, b))) for i, a in enumerate(g) for b in g[i + 1:]}
        for g in who.values():
            words = [(s, k, set(k.split())) for s, k in g if len(k) >= 8]
            for i, (a, ka, wa) in enumerate(words):
                for b, kb, wb in words[i + 1:]:
                    if len(wa & wb) * 3 >= 2 * max(len(wa), len(wb)) and difflib.SequenceMatcher(None, ka, kb).ratio() >= 0.85:
                        out.add(tuple(sorted((a, b))))
        return [p for p in out if p[0] != p[1] and (only is None or p[0] in only or p[1] in only)]

    # --- the search --------------------------------------------------------------------------------------

    def find_duplicates(self, job=None, only_ids: set[str] | None = None) -> dict:
        """Every group in the library, or (`only_ids`, after an ingest) those with one of these scenes."""
        self.require_op("findDuplicateScenes")
        log = job.log if job is not None else (lambda *_: None)
        only = None if only_ids is None else {str(i) for i in only_ids}
        rows = self._catalogue_all()
        known = {r["scene_id"]: r for r in rows}
        if job is not None:
            job.progress = {"stage": "asking Stash"}
        client = self.fresh_client()
        client.timeout = 900                              # comparing a big library loosely can take minutes
        log("asking Stash for the copies it's sure of…")
        sure = client.duplicate_groups(0)
        loose = []
        if only is None:
            log("asking Stash for the copies it isn't sure of…")
            try:
                loose = client.duplicate_groups(10)
            except Exception as exc:  # noqa: BLE001 — the other two places still find them
                log(f"  Stash didn't manage that: {exc}")
        else:
            sure = [g for g in sure if set(g) & only]
        missing = [s for g in sure for s in g if s not in known]
        if missing:                                       # e.g. copies outside the library folder
            for sid, m in client.scene_details(missing).items():
                known[sid] = self._cat_row(sid, m)
        vr = {s for s, r in known.items() if r.get("vr")}

        def pairs(g):
            g = [s for s in g if s in known]
            return [tuple(sorted((a, b))) for i, a in enumerate(g) for b in g[i + 1:]] if len(g) <= BIG else []

        certain = {p for g in sure for p in pairs(g)}
        cand = dict.fromkeys(sorted(certain))
        cand.update(dict.fromkeys(p for g in loose for p in pairs(g)))
        cand.update(dict.fromkeys(self._dupe_by_details(rows, only)))
        if only is None:
            log("reading the stored frames…")
            tracks = self._dupe_tracks(list(known.values()), job)
            log(f"{len(tracks.of)} of {len(known)} scenes have frames to go by")
            near = self._dupe_near(tracks, vr, job)
        else:
            tracks, near = self._dupe_tracks([known[s] for s in {s for p in cand for s in p}], job, load=False), []
        cand.update(dict.fromkeys(tuple(sorted(p)) for p in near))
        ignored = self._dupe_ignored()
        no = {tuple(sorted(g)) for g in ignored if len(g) == 2}
        todo = sorted(p for p in cand if p[0] in tracks and p[1] in tracks and (p[0] in vr) == (p[1] in vr) and p not in no)
        log(f"comparing the footage of {len(todo)} pairs…")
        agree, chance = self._dupe_bar(tracks, known, job)

        def look(ps: list) -> list:
            mine = Tracks()                               # (its own shelf of the last few: no waiting on each other)
            mine.of = tracks.of
            return [(p, sf.compare(mine.changes(p[0]), mine.changes(p[1]), agree=agree)) for p in ps]
        got: dict[tuple, sf.Match] = {}
        for i, part in enumerate(cores.each(look, [todo[x] for x in cores.split(len(todo), 40)])):
            got.update(part)
            if job is not None:
                if job.cancelled:
                    log("stopped: what was found before stays as it was")
                    return {"groups": [], "stopped": True}
                job.progress = {"stage": "comparing the footage", "done": min(len(todo), (i + 1) * 40), "total": len(todo)}
        if job is not None and job.cancelled:
            return {"groups": [], "stopped": True}
        out = self._dupe_lay_out(known, tracks, got, certain, sure, ignored, agree, only)
        both = [p for p in certain if p in got]
        result = {"groups": out, "checked_at": time.strftime("%Y-%m-%d %H:%M"), "ignored": len(ignored),
                  "reclaim": sum(g["reclaim"] for g in out),
                  "trust": {"sure": len(both), "agreed": sum(got[p].kind is not None for p in both), "compared": len(got),
                            "chance": chance, "bar": round(agree, 2), "scenes": len(rows), "scanned": sum(r["scene_id"] in tracks for r in rows)}}
        if only is None:
            self._dupe_cache = result
            self._dupe_keep()
        log(f"done: {len(out)} group(s)")
        return result

    def _dupe_bar(self, tracks: Tracks, known: dict, job=None) -> tuple[float, dict]:
        """How alike two windows have to be: pairs of the same performer, one of them played backwards, so
        whatever matches is chance. The bar goes up until (almost) none does."""
        by: dict[str, list[str]] = {}
        for s in sorted(tracks.of):
            for p in (known.get(s) or {}).get("performer_ids") or []:
                by.setdefault(p, []).append(s)
        r, some = np.random.default_rng(0), [g for g in by.values() if len(g) > 1]
        if len(some) < 5:
            return sf.AGREE, {"n": 0, "wrong": 0}
        ps = sorted({tuple(sorted(map(str, r.choice(some[i], 2, replace=False)))) for i in r.integers(0, len(some), BACKWARDS)})
        if job is not None:
            job.progress = {"stage": "seeing how strict to be"}
        bars = [round(sf.AGREE + 0.05 * i, 2) for i in range(5)]

        def one(p):
            a, b = tracks.raw(p[0]), tracks.raw(p[1])
            A, B = sf.changes(a), sf.changes(b[::-1].copy())
            if sf.compare(A, sf.changes(b)).kind:                        # the same footage: that isn't chance
                return None
            wrong = []
            for bar in bars:
                k = sf.compare(A, B, agree=bar).kind
                if k is None:
                    break
                wrong.append(k)
            return wrong
        got = [w for w in cores.each(one, ps) if w is not None]
        for i, bar in enumerate(bars):
            wrong = [w[i] for w in got if len(w) > i]
            if "same" not in wrong and len(wrong) <= len(got) // BACKWARDS:
                break
        return bar, {"n": len(got), "wrong": len(wrong)}

    def _dupe_lay_out(self, known, tracks, got, certain, sure, ignored, agree, only=None) -> list[dict]:
        try:
            pics = self.picture_scores()
        except Exception:  # noqa: BLE001 — picture quality is extra
            pics = {}
        same = {frozenset(p): m for p, m in sorted(got.items(), key=lambda x: -min(x[1].a, x[1].b)) if m.kind == "same"}
        asked: dict[frozenset, bool] = {}
        no = {g for g in ignored if len(g) == 2}

        def ask(a, b):
            k = frozenset((a, b))
            if k in no:
                return False
            if k not in asked:
                m = got.get(tuple(sorted((a, b)))) or sf.compare(tracks.changes(a), tracks.changes(b), agree=agree)
                asked[k] = m.kind == "same"
                if asked[k]:
                    got[tuple(sorted((a, b)))] = m
            return asked[k]
        out, rep = [], {}
        for ids in sf.groups(sorted({s for p in same for s in p}), same, ask):
            for s in ids:
                rep[s] = min(ids)
            ms = [got[p] for i, a in enumerate(ids) for b in ids[i + 1:] if (p := tuple(sorted((a, b)))) in got]
            low = min(min(m.a, m.b) for m in ms)
            line = {ids[0]: [1.0, 0.0]}                                   # the same moment in each, for watching them together
            for s in ids[1:]:
                m = got.get((ids[0], s))
                k, c = (m.rate, m.shift) if m else (1 / got[s, ids[0]].rate, -got[s, ids[0]].shift / got[s, ids[0]].rate) if (s, ids[0]) in got else (1.0, 0.0)
                line[s] = [round(k, 4), round(c, 1)] if abs(c) > 2 or k != 1 else [1.0, 0.0]
            out.append((ids, {"kind": "same", "why": f"{min(100, round(100 * low))}% of the footage matches", "line": line}))
        shown = {frozenset(rep.get(s, s) for s in g) for g in no}         # you said they aren't: nor are their copies
        for p, m in sorted(got.items(), key=lambda x: -x[1].seconds):
            if m.kind != "part":
                continue
            k = frozenset(rep.get(s, s) for s in p)                       # one of the copies is enough
            if len(k) < 2 or k in shown:
                continue
            shown.add(k)
            out.append((list(p), {"kind": "part", **self._dupe_part_words(p, m)}))
        for g in sure:                                                    # Stash is sure, and the footage can't say, or says no
            left = sorted({rep.get(s, s) for s in g if s in known})       # one of those that do match stands for them
            if len(left) < 2 or all(frozenset((a, b)) in shown for i, a in enumerate(left) for b in left[i + 1:]):
                continue
            blind = [s for s in left if s not in tracks]
            out.append((left, {"kind": "unchecked", "why": "Stash says they're the same. " + ("Peaks hasn't scanned " + ("all of them" if len(blind) > 1 else "one of them") + " yet, so the footage isn't checked."
                                                                                              if blind else "The footage doesn't line up, so look before you delete.")}))
        groups = []
        for ids, how in out:
            if frozenset(ids) in ignored or (only is not None and not set(ids) & only):
                continue
            groups.append(self._dupe_group([known[s] for s in ids], pics, how))
        order = {"same": 0, "unchecked": 1, "part": 2}
        groups.sort(key=lambda g: (order[g["kind"]], -g["reclaim"]))
        return self.dupe_queue_hide(groups)                               # already waiting in the delete queue

    @staticmethod
    def _dupe_part_words(p: tuple[str, str], m: sf.Match) -> dict:
        """How two scenes of different length belong together. `shared`: how much of each; `at`: where it starts."""
        small, big = (0, 1) if m.a >= m.b else (1, 0)
        cov, at = (m.a, m.b), m.at
        if cov[small] >= sf.SAME:
            why = "All of the shorter one is in the longer one" + (f", from {_clock(at[big])}" if at[big] >= 30 else "")
        else:
            why = f"They share {_long(m.seconds)} of footage"
        return {"why": why, "shared": {p[0]: round(100 * m.a), p[1]: round(100 * m.b)}, "at": {p[0]: round(at[0], 1), p[1]: round(at[1], 1)},
                "line": {p[0]: [1.0, 0.0], p[1]: [round(m.rate, 4), round(m.shift, 1)]}}
