"""Concepts: Peaks learns your words.

You name a concept in plain words ("close framing", "slow build"), mark a few
frames yes/no, and Peaks learns it: a linear probe on the frame embeddings,
trained on your marks, so every frame's probability is a dot product. It learns
from both picture models: the main one sees shape (positions, angles) and barely
notices colour; the text-search one sees what you can name (hair colour, outfits).
Which of them, or both, is measured on your own marks.

Flat and VR scenes look nothing alike (a VR frame is warped and doubled), so a
concept belongs to one side: it's offered, learns from, is scored on and finds
only scenes of its own. The same name can be taught on both.

Concepts then turn up where Peaks explains itself (the Arbiter, gated the same
honest way as the CLIP words: only when a concept really separates two tiers),
as Catalogue filters and sorts, and in search.

State: state/concepts.json (the registry), state/concept_labels.json (your
marks — kept apart from your taste labels so they never mix), and
state/concepts/<slug>.npz (each probe).
"""

from __future__ import annotations

import json
import re
import threading
import time
import zlib
from pathlib import Path

import numpy as np

from .cxcheckup import shown
from .cxrule import NEW_SECS, SURE, apart_by, counts, stretches, without
from .recipes import NEAR

SEED_UNTIL = 10           # yes marks a copied concept has when it no longer follows the one it came from
MIN_EACH = 3              # yes and no marks each before a concept is trained
SEED_N = 12               # frames offered per teaching round
SHOW_YES = 8                   # yes frames sent with each concept, to recognise it by
WARM_AFTER = 60.0         # seconds after your last mark before the pivots are refreshed


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")
    return s[:40]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


LOOKS, NO_LOOKS = 4, 8         # a concept taught from several batches keeps their looks apart
SHOWN = 0.6                    # in the player: a solid badge goes by frames at least this sure
VR_END = "--vr"                # a VR concept's slug
BUCKETS = ("looks", "outfit", "action")        # what kind of thing a concept is, when you've said: the performer, what's worn, what happens
OF_MOST = ("looks", "outfit")                  # …these are about the scene as a whole: a badge in the player, and how much of it counts too
BADGE_FRAMES, BADGE_SHARE, BADGE_SURE = 3, 0.15, 0.8       # a badge takes this many frames, and they're this much of the scene or this sure (measured: 1 wrong frame in 20 gets past SHOWN, about 1 in 1,000 past 0.8)
APART = 0.65                   # frames less alike than this (1 - cosine) are different looks
GOAL, SCORE_FROM, SCORE_LAST = 0.85, 12, 24    # "taught well": right this often on its surest scenes, from this many checks; over the last …
KEEP_CHECKS, CHECKS_FRESH = 60, 40             # …of those answered lately: older ones tested what it knew then
DEEP = 8                       # …and this many of them from the further half before it claims that far
FEWEST = 20                    # its surest scenes: never a claim about fewer
EYES_FROM, EYES_AGAIN = 20, 12 # marks before "both" is put to the test, and new marks before it's tested again
EYES_WIN = 0.05                # …and how much better another choice must be to replace the one in use
OWN_KEPT = 4                   # scenes read from their own file, kept for a moment
CLEAR = 0.8                    # teaching asks about finds at least this sure (or as sure as most of your own yes frames)
FILL_FROM = 2000               # fewer of those than a set has room for: from this many next surest, those that don't look like one you couldn't tell
NEAR_MISS = 4                  # …and before it has learned, one in this many of its look-alikes is a near miss
UNCLEAR_KEPT = 1000            # frames you couldn't tell, kept per concept
CLOSE = 4.0                    # seconds: the two models' frames of one moment
HOLD_BYTES = 512 << 20         # concepts' scores held in memory; the rest are read from their files (`peaks.frame_scores`)
NEW_MOST = 0.25                # more of the library than this new: one pass over all of it is quicker
AT_ONCE = 8                    # concepts scored together, when many need the whole library
LOAD_AGAIN = 600.0             # no room to load the text-search frames: how long before trying again


def _badge(times: np.ndarray, p: np.ndarray) -> dict | None:
    """How much of the scene shows it, and its clearest frame; None when that could be a few unlucky frames."""
    on = p >= SHOWN
    n, share = int(on.sum()), float(on.mean()) if len(p) else 0.0
    if n < BADGE_FRAMES or (share < BADGE_SHARE and (p >= BADGE_SURE).sum() < BADGE_FRAMES):
        return None
    return {"share": round(share, 3), "t": round(float(times[int(np.argmax(p))]), 2)}


def _spans(t: np.ndarray, p: np.ndarray, on: np.ndarray, step: float, secs: float) -> list:
    """The frames that count as lines on a timeline: [[from, to, strongest moment, how sure], …]."""
    i = np.flatnonzero(on)
    a, lasts = stretches(t[i], np.zeros(len(i), np.int64), np.full(len(i), step), secs)
    out = []
    for g, d in zip(np.split(i, a[1:]), lasts.tolist()):
        k, t0 = g[int(np.argmax(p[g]))], float(t[g[0]]) - step / 2
        out.append([round(max(0.0, t0), 1), round(t0 + d, 1), round(float(t[k]), 1), round(float(p[k]), 2)])
    return out


def reliability(score: float | None, trained: bool, was: str | None = None) -> str:
    if not trained:
        return "needs more examples"
    if score is None:                                     # no score yet; what it earned the old way stands till then
        return "taught well" if was == "taught well" else "checking"
    return "taught well" if score >= GOAL else "getting there" if score >= 0.7 else "needs more examples"


def whats_next(pos: int, neg: int, score: float | None, checks: int = 0) -> str:
    """What this concept needs to be "taught well", in one plain sentence."""
    more = [f"{MIN_EACH - n} more {k} mark{'s' if MIN_EACH - n > 1 else ''}" for k, n in (("Yes", pos), ("No", neg)) if n < MIN_EACH]
    if more:
        return " and ".join(more) + " and it can start learning"
    if score is None:
        k = max(1, SCORE_FROM - checks)
        return f"{k} more check{'s' if k > 1 else ''} to get a score, or sooner once you've answered most of its surest scenes"
    if score >= GOAL:
        return "taught well. More marks still help"
    return "keep going, some of its surest are still wrong"


def trusted(order: list, known: dict, checks: list) -> tuple[float, int] | None:
    """How far down its surest scenes it can be trusted → (share right, how many
    scenes): the most of them that are still GOAL right, else its few surest.
    `order`: scenes, surest first. `known`: {scene: 1 right, 0 wrong} from your marks.
    `checks`: [(rank, yes)], oldest first; they stand for the scenes you haven't marked."""
    sizes, k = [], FEWEST
    while k < len(order):
        sizes.append(k)
        k = int(k * 1.25)
    first = best = None
    for k in sizes + ([len(order)] if order else []):
        near = [c for c in checks[-CHECKS_FRESH:] if c[0] < k][-SCORE_LAST:]
        left = k - sum(s in known for s in order[:k])
        deep, open_ = sum(n >= k // 2 for n, _ in near), sum(s not in known for s in order[k // 2:k])
        if (len(near) < SCORE_FROM and left > 0.1 * k) or (first and deep < DEEP and open_ > 0.1 * k):
            continue                                       # too few answers this near the top, or this far down, to say
        rate = (sum(y for _, y in near) + 1) / (len(near) + 2)      # a few lucky answers aren't certainty
        right = 0.0
        for a, b in ((0, k // 2), (k // 2, k)):            # it's less right further down: each half by its own answers
            mine = [y for n, y in near if a <= n < b]
            seen = [known[s] for s in order[a:b] if s in known]
            right += sum(seen) + (b - a - len(seen)) * (sum(mine) + 2 * rate) / (len(mine) + 2)
        first = first or (right / k, k)
        if right / k >= GOAL:
            best = (right / k, k)
    return best or first


def _best_eyes(Xs: np.ndarray, Xd: np.ndarray, y: np.ndarray, groups: np.ndarray, now: str) -> str:
    """Which picture model tells these marks apart best on scenes it didn't learn
    from: "shape", "detail" or "both". `now` stays unless another is clearly better."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold

    k = min(5, len(set(groups[y == 1])), len(set(groups[y == 0])))
    if k < 2:
        return now
    loss = {}
    for name, X in (("shape", Xs), ("detail", Xd), ("both", np.concatenate([Xs, Xd], axis=1) / np.sqrt(2))):
        u, s, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)      # the same fit in far fewer numbers
        Z, out = u * s, np.full(len(y), np.nan)
        for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=0).split(Z, y, groups):
            if len(set(y[tr])) == 2:
                p = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
                out[te] = -np.log(np.clip(np.where(y[te] == 1, p, 1 - p), 1e-4, 1))
        a, b = out[y == 1], out[y == 0]
        if np.isnan(a).all() or np.isnan(b).all():
            return now
        loss[name] = float(np.nanmean(a) + np.nanmean(b)) / 2
    best = min(loss, key=loss.get)
    return best if loss[best] < loss[now] * (1 - EYES_WIN) else now


def learn(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """What a concept learns from its marks, on one model's view of them → (weights, offset)."""
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=3000).fit(X, y)
    return clf.coef_[0], clf.intercept_[0]


def learn_both(Xs: np.ndarray, Xd: np.ndarray, y: np.ndarray, groups: np.ndarray, eyes: str = "both", tested: int = 0) -> dict:
    """The same from both models: `eyes` is the one it goes by now, `tested` how many marks it
    had when that was last put to the test. With "shape" there's nothing more to learn."""
    apart = lambda A: float(np.sqrt(((A - A.mean(axis=0)) ** 2).sum(axis=1).mean()))
    scale = apart(Xs) / max(apart(Xd), 1e-6)             # its frames differ far less: evened out, so both count
    if len(y) >= EYES_FROM and abs(len(y) - tested) >= EYES_AGAIN:
        eyes, tested = _best_eyes(Xs, Xd * scale, y, groups, eyes), len(y)
    if eyes == "shape":
        return {"eyes": eyes, "tested": tested}
    a = 0.0 if eyes == "detail" else 1 / np.sqrt(2)
    d = scale * (1.0 if eyes == "detail" else 1 / np.sqrt(2))
    w, b = learn(np.concatenate([Xs * a, Xd * d], axis=1) if a else Xd * d, y)
    n = Xs.shape[1] if a else 0
    return {"eyes": eyes, "tested": tested, "ws": (w[:n] * a if n else np.zeros(Xs.shape[1])).astype(np.float32),
            "wd": (w[n:] * d).astype(np.float32), "b": np.float32(b)}


def _looks(X: np.ndarray, most: int) -> tuple[np.ndarray, dict]:
    """The separate looks in these frames, at most `most`: their centres, and which
    look each frame belongs to, and how many there really were (`apart`)."""
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    if len(X) > 1500:
        X = X[np.linspace(0, len(X) - 1, 1500).astype(int)]
    of, apart = np.zeros(len(X), int), 1
    if len(X) > 1:
        from sklearn.cluster import AgglomerativeClustering as Agg

        of = Agg(None, metric="cosine", linkage="average", distance_threshold=APART).fit_predict(X)
        apart = int(of.max()) + 1
        if apart > most:
            of = Agg(most, metric="cosine", linkage="average").fit_predict(X)
    c = np.stack([X[of == g].mean(axis=0) for g in range(of.max() + 1)])
    return (c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)).astype(np.float32), {"X": X, "of": of, "apart": apart}


class ConceptsMixin:
    # --- storage -----------------------------------------------------------------------

    def _cx_lock(self) -> threading.RLock:
        return self.__dict__.setdefault("_cx_lk", threading.RLock())

    def _cx_reg_path(self) -> Path:
        return self._state_dir() / "concepts.json"

    def _cx_dir(self) -> Path:
        return self._state_dir() / "concepts"

    def _cx_labels_path(self) -> Path:
        return self._state_dir() / "concept_labels.json"

    def _cx_reg(self) -> dict:
        try:
            d = json.loads(self._cx_reg_path().read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _cx_save_reg(self, d: dict) -> None:
        from .. import atomic

        p = self._cx_reg_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(p, d, indent=1)

    def _cx_store(self):
        from ..labels import LabelStore

        return LabelStore(self._cx_labels_path())

    def _cx_slug_of(self, name_or_slug: str) -> str:
        """An id, else the name it goes by now (an id doesn't change when the name does)."""
        reg = self._cx_reg()
        if name_or_slug in reg:
            return name_or_slug
        for vr in (False, True):
            if k := self._cx_find(name_or_slug, vr, reg):
                return k
        raise LookupError(f"no concept called “{name_or_slug}”")

    # --- flat and VR -----------------------------------------------------------------------

    @staticmethod
    def _cx_slug_for(name: str, vr: bool = False) -> str:
        s = _slug(name)
        return s + VR_END if s and vr else s              # (a name can't make two dashes in a row)

    def _cx_find(self, name: str, vr: bool = False, reg: dict | None = None) -> str | None:
        """The id of the concept that goes by this name on this side (capitals, spaces and punctuation aside)."""
        s = _slug(name)
        return next((k for k, v in (self._cx_reg() if reg is None else reg).items()
                     if s and self._cx_is_vr(k) == vr and _slug(v.get("name") or k.removesuffix(VR_END)) == s), None)

    def _cx_free_id(self, name: str, vr: bool, reg: dict) -> str:
        """An id for a new concept: another may still have this one from before it was renamed."""
        s, n = _slug(name), 1
        while (k := self._cx_slug_for(s if n == 1 else f"{s[:36]}-{n}", vr)) in reg:
            n += 1
        return k

    @staticmethod
    def _cx_is_vr(slug: str) -> bool:
        return slug.endswith(VR_END)

    def _cx_vr_scenes(self) -> frozenset:
        """The VR scenes, by the rule the rest of Peaks uses (their folder or tag)."""
        try:
            return frozenset(str(x["scene_id"]) for x in self._catalogue_all() if x.get("vr"))
        except Exception:  # noqa: BLE001 — Stash can't be reached: what was known last
            hit = self.__dict__.get("_cx_side_c")
            return hit[0][1] if hit else frozenset()

    def _cx_side(self, idx, vr: bool) -> np.ndarray:
        """For every frame of the index: is it from a scene on this side?"""
        key = (getattr(idx, "gen", id(idx)), self._cx_vr_scenes())
        hit = self.__dict__.get("_cx_side_c")
        if not hit or hit[0] != key:
            m = np.zeros(idx.size, bool)
            for k, (a, b) in idx._key_rows.items():
                if str((idx.key_meta.get(k) or {}).get("scene_id")) in key[1]:
                    m[a:b] = True
            hit = self._cx_side_c = (key, m, ~m)
        return hit[1] if vr else hit[2]

    def concepts_split(self) -> int:
        """Marks on VR scenes that sit in a flat concept move to the VR concept of the
        same name (→ how many moved). Only that way round, and only for scenes known to
        be VR, so a lost setting can't stir them together again. In the background."""
        import shutil

        from ..labels import LabelStore

        vrs = self._cx_vr_scenes()
        if not vrs:
            return 0
        with self._cx_lock():
            reg, todo = self._cx_reg(), {}
            idx = self._hl_loaded(self._model_name())
            meta = idx.key_meta if idx is not None else {}
            isvr = lambda x: str(x.scene_id or (meta.get(x.key) or {}).get("scene_id")) in vrs
            for lab in self._cx_store():
                if lab.profile in reg and not self._cx_is_vr(lab.profile) and isvr(lab):
                    todo[lab.profile] = todo.get(lab.profile, 0) + 1
            if not todo:
                return 0
            keep = self._state_dir() / "concepts-before-vr-split"
            if not keep.exists():
                part = keep.with_name(keep.name + ".part")
                shutil.rmtree(part, ignore_errors=True)
                part.mkdir(parents=True)
                for f in (self._cx_reg_path(), self._cx_labels_path()):
                    shutil.copy2(f, part / f.name)
                part.rename(keep)
            # both sides are marked to learn again first: cut short here, nothing is forgotten
            into = {}
            for slug in todo:
                name = reg[slug].get("name", slug)
                to = into[slug] = self._cx_find(name, True, reg) or self._cx_free_id(name, True, reg)
                reg.setdefault(to, {"name": name, "created": time.time(), "report": None})
                for s in (slug, to):
                    reg[s].update(relearn=True, checks=[], score=None)
            self._cx_save_reg(reg)
            with LabelStore.editing(self._cx_labels_path()) as store:
                for lab in [x for x in store if x.profile in todo and isvr(x)]:
                    store.move(lab, into[lab.profile])
                left = {slug: any(store.for_profile(slug)) for slug in todo}
            reg = self._cx_reg()
            for slug, some in left.items():
                if not some:                              # taught on VR only: it moved over whole
                    old = reg.pop(slug)
                    to = reg[into[slug]]
                    to["created"] = min(to["created"], old.get("created") or to["created"])
                    (self._cx_dir() / f"{slug}.npz").unlink(missing_ok=True)
            self._cx_save_reg(reg)
            self.__dict__.setdefault("_cx_cache", {}).clear()
        return sum(todo.values())

    # --- the list ------------------------------------------------------------------------

    def concepts(self) -> list[dict]:
        """Visual concepts, then your named sound / motion concepts (kind tells them apart)."""
        new = self._new_counts("concepts")
        out = [{**c, "new": new.get(c["slug"], 0)} for c in self._visual_concepts()]
        try:
            out += self.sense_concepts()
        except Exception:  # noqa: BLE001 — the senses are extra
            pass
        return out

    def _visual_concepts(self) -> list[dict]:
        reg = self._cx_reg()
        marks: dict[str, list] = {}                       # one pass over the marks, however many concepts
        for lab in self._cx_store():
            if lab.source == "explicit":
                marks.setdefault(lab.profile, []).append(lab)
        out, fix, untimed, (gone, kept) = [], self._cku_counts(marks), set(self._tm_open(reg)), self._ck_gone()
        for slug, v in sorted(reg.items(), key=lambda kv: kv[1].get("created", 0)):
            mine = sorted(marks.get(slug, []), key=lambda x: -(x.ts or 0.0))
            pos = sum(1 for x in mine if x.label == 1)
            neg = len(mine) - pos
            seen: dict = {}                               # its latest yes frames, one a scene
            for x in mine:
                if x.label == 1:
                    seen.setdefault(x.scene_id or x.key, x)
            rep, left = v.get("report") or {}, [(x.key, round(float(x.time), 2)) for x in mine if x.key in gone]
            out.append({"slug": slug, "gone": len(left), "lost": sum(a not in kept for a in left),       # examples whose scene was deleted; those that can't be used
                         "name": v.get("name", slug), "kind": "visual", "vr": self._cx_is_vr(slug), "yes": pos, "no": neg,
                        "bucket": v.get("bucket"), "from": v.get("from") if v.get("from") in reg else None, "done": self._cx_done(v, mine), "off": bool(v.get("off")), "strict": self._cx_strict(slug, reg), "secs": self._cx_secs(slug, reg), "untimed": slug in untimed, "fix": fix.get(slug, 0),
                        "trained": bool(rep.get("trained")), **self._cx_standing(v, pos, neg),
                        "trained_at": rep.get("at"),
                        "last": max([x.ts or 0.0 for x in mine] + [v.get("created", 0) or 0]),
                        "frames": [{"key": x.key, "t": x.time, "thumb": f"/api/frame?key={x.key}&t={x.time:g}"}
                                   for x in list(seen.values())[:SHOW_YES]]})
        return out

    def _cx_standing(self, v: dict, pos: int, neg: int) -> dict:
        """How a concept is doing. Its score is about its surest scenes (see `trusted`):
        what you've marked of them, and checks picked at random for the rest. The tricky
        frames it learns from would drag the score down the better it gets."""
        rep = v.get("report") or {}
        trained = bool(rep.get("trained"))
        same = v.get("checks_model") == self._cx_eyes_model(rep)
        n = sum("rank" in c for c in v.get("checks") or []) if same else 0        # (older checks didn't say how sure it was)
        got = v.get("score") if same and trained else None
        score = got["right"] if got else None
        return {"accuracy": score, "scenes": got["scenes"] if got else None,
                "checks": min(n, SCORE_FROM) if score is None else n, "checks_need": SCORE_FROM,
                "reliability": reliability(score, trained, rep.get("reliability")),
                "eyes": rep.get("eyes") if trained else None, "unseen": rep.get("unseen") if trained else None,
                "next": whats_next(pos, neg, score, n)}

    def _cx_eyes_model(self, rep: dict) -> str:
        """What the checks were a test of: another picture model starts a new score, and so did
        going by each scene's best moment instead of its average."""
        model = self._model_name()
        return ((rep.get("eyes_model") or model) if rep.get("model") == model else model) + " best"

    def _cx_note_check(self, slug: str, key: str, t: float, label: int | None, rank: int | None, skip: bool = False) -> None:
        """Keep, change or drop the answer to a check (`rank`: how many scenes it was
        surer of; None for any other mark). `skip`: you can't tell, so the set is done without it. The score is worked out again when a set's
        checks are all answered, so it doesn't jump with every click."""
        with self._cx_lock():
            reg = self._cx_reg()
            v = reg.get(slug)
            if v is None:
                return
            model, at = self._cx_eyes_model(v.get("report") or {}), (key, round(float(t), 2))
            same = v.get("checks_model") == model
            ch = [c for c in v.get("checks") or [] if "rank" in c] if same else []
            now = (self.__dict__.get("_cx_round") or {}).get(slug)
            i = next((i for i, c in enumerate(ch) if (c["key"], c["t"]) == at), None)
            changed = i is not None
            if changed:
                if label is None:
                    ch.pop(i)
                    if now is not None:
                        now["left"].add(at)
                else:
                    ch[i] = {**ch[i], "yes": int(label)}
            elif rank is not None and label is not None:
                ch.append({"key": key, "t": at[1], "yes": int(label), "rank": int(rank)})
                if now is not None and at in now["left"]:
                    now["left"].discard(at)
                    changed = not now["left"]
            elif skip and now is not None and at in now["left"]:
                now["left"].discard(at)
                if now["left"] or not ch:
                    return
                changed = True
            elif rank is not None and now is not None and not skip and at in {(k, round(now["order_t"][s], 2)) for k, s in now["scene"].items()}:
                now["left"].add(at)                       # "can't tell" taken back: it's still to be answered
                return
            elif now is None or not now["due"]:
                return
            score = v.get("score") if same else None
            if now is not None and (changed or now["due"]):      # `trusted` says if that's enough: checks, or your marks on nearly all of them
                got = trusted(now["order"], self._cx_known(slug, now), [(c["rank"], c["yes"]) for c in ch])
                score = {"right": round(got[0], 3), "scenes": got[1]} if got else None if label is None and not skip and len(ch) < SCORE_FROM else score
                now["due"] = False
            v["checks"], v["checks_model"], v["score"] = ch[-KEEP_CHECKS:], model, score
            self._cx_save_reg(reg)

    def _cx_known(self, slug: str, now: dict) -> dict:
        """{scene: 1 or 0} for the scenes your marks settle: a yes anywhere in it, or a
        no at the moment it's surest of (a no elsewhere says nothing about the rest)."""
        out: dict[str, int] = {}
        for x in self._cx_store().for_profile(slug):
            s = now["scene"].get(x.key)
            if s is not None and (x.label or abs(float(x.time) - now["order_t"][s]) <= CLOSE):
                out[s] = max(out.get(s, 0), int(x.label))
        return out

    def concept_create(self, name: str, vr: bool = False) -> dict:
        name = (name or "").strip()[:60]
        if not _slug(name):
            raise ValueError("give the concept a name — a few plain words")
        with self._cx_lock():
            reg = self._cx_reg()
            slug = self._cx_find(name, vr, reg)
            if slug is None:
                slug = self._cx_free_id(name, vr, reg)
                reg[slug] = {"name": name, "created": time.time(), "report": None, "secs": NEW_SECS}     # (how long it has to last, if it's an action)
                self._cx_save_reg(reg)
        return next(c for c in self._visual_concepts() if c["slug"] == slug)

    def concepts_copy(self, slugs: list[str], vr: bool) -> list[dict]:
        """These concepts on the other side too (→ [{"slug", "to", "name", "made"}]). The two look too
        different to share marks or scores, so a copy starts untaught, and what the first one learned
        only picks the frames it asks about to begin with (`_cx_seed`). It takes along the name, the
        kind, and how long an action has to last. One that's already there by that name keeps
        everything it has. The first one isn't touched."""
        out = []
        with self._cx_lock():
            reg = self._cx_reg()
            for s in dict.fromkeys(slugs):
                v = reg.get(s)
                if v is None:
                    raise LookupError(f"no concept “{s}”")
                if self._cx_is_vr(s) == vr:
                    raise ValueError(f"“{v.get('name', s)}” is already a {'VR' if vr else 'flat'} concept")
                if not (v.get("report") or {}).get("trained"):
                    raise ValueError(f"“{v.get('name', s)}” hasn't learned anything to bring over yet: teach it a little first")
            for s in dict.fromkeys(slugs):
                name = reg[s].get("name", s)
                to = self._cx_find(name, vr, reg)
                if made := to is None:
                    to = self._cx_free_id(name, vr, reg)
                    reg[to] = {"name": name, "created": time.time(), "report": None, "secs": reg[s].get("secs", NEW_SECS),
                               **({"bucket": reg[s]["bucket"]} if reg[s].get("bucket") else {})}
                reg[to]["from"] = s
                out.append({"slug": s, "to": to, "name": name, "made": made})
            self._cx_save_reg(reg)
        return out

    def _cx_seed(self, slug: str, idx) -> np.ndarray | None:
        """What the concept this one was copied from makes of every frame, while this one is still
        short of yes marks of its own. Only good for an order: how sure it is means nothing over here."""
        src = (self._cx_reg().get(slug) or {}).get("from")
        if not src or src not in self._cx_reg() or self._cx_store().counts(slug)[0] >= SEED_UNTIL:
            return None
        try:
            p = self._cx_frame_probs(src)
        except Exception:  # noqa: BLE001 — a head start, not a requirement
            return None
        return p if p is not None and len(p) == idx.size else None

    def concept_yes_frames(self, name_or_slug: str, odd: bool = False) -> dict:
        """Every frame you said yes to, newest first: to look over when a concept has shifted.
        `odd`: the ones least like your others first, and how sure it would be of each without it (`fit`)."""
        slug = self._cx_slug_of(name_or_slug)
        yes = sorted((x for x in self._cx_store().for_profile(slug) if x.label == 1 and x.source == "explicit"), key=lambda x: -(x.ts or 0.0))
        fit, gone = self._cx_fit(slug) if odd else {}, self._ck_gone()[0]
        if odd:
            yes.sort(key=lambda x: fit.get((x.key, x.time), 2.0))          # (stable: newest first among equals)
        return {"slug": slug, "name": self._cx_reg()[slug].get("name", slug), "least": MIN_EACH,
                "frames": [{"key": x.key, "t": x.time, "scene_id": x.scene_id, "thumb": f"/api/frame?key={x.key}&t={x.time:g}",
                            **({"fit": round(fit[x.key, x.time], 2)} if (x.key, x.time) in fit else {}), **({"gone": True} if x.key in gone else {})} for x in yes]}

    def _cx_fit(self, slug: str) -> dict:
        """{(key, time): how sure the concept would be of each yes frame, had it learned from the other scenes only}."""
        from sklearn.model_selection import StratifiedGroupKFold

        idx, X, y, groups, at = self._hl_loaded(self._model_name()), [], [], [], []
        for x in self._cx_store().for_profile(slug):
            v = self._cx_vector(idx, x.key, float(x.time))
            if v is not None:
                X.append(v), y.append(int(x.label)), groups.append(str(x.scene_id or x.key)), at.append((x.key, x.time))
        y, groups = np.asarray(y, int), np.asarray(groups)
        n = min([10, *(len(set(groups[y == c])) for c in (0, 1))])
        if n < 2:
            return {}
        X, eyes = np.stack(X).astype(np.float32), ((self._cx_reg().get(slug) or {}).get("report") or {}).get("eyes")
        clip = self._cx_clip_name() if eyes in ("both", "detail") else None
        V = self._cx_clip_vectors(clip, [(k, float(t)) for k, t in at]) if clip else []
        D = np.stack(V).astype(np.float32) if V and all(v is not None for v in V) else None      # (some not scanned yet: by shape alone)
        p = np.full(len(y), np.nan)
        for a, b in StratifiedGroupKFold(n, shuffle=True, random_state=0).split(X, y, groups):
            if len(set(y[a])) < 2:
                continue
            if D is None:
                w, c = learn(X[a], y[a])
                p[b] = _sigmoid(X[b] @ w + c)
            else:
                m = learn_both(X[a], D[a], y[a], groups[a], eyes, len(a))
                p[b] = _sigmoid(X[b] @ m["ws"] + D[b] @ m["wd"] + m["b"])
        return {at[i]: float(p[i]) for i in np.flatnonzero((y == 1) & np.isfinite(p))}

    def concept_rename(self, name_or_slug: str, name: str, no=(), yes=()) -> dict:
        """Another name for it. Its id stays, so nothing it learned is touched. `no` / `yes`
        ([[key, t], …]): marks to switch as well, then it learns once. `undo` puts it all back."""
        from ..labels import LabelStore

        name = (name or "").strip()[:60]
        if not _slug(name):
            raise ValueError("give the concept a name — a few plain words")
        turn = {(str(k), round(float(t), 2)): label for label, rows in ((0, no or ()), (1, yes or ())) for k, t in rows}
        with self._cx_lock():
            slug = self._cx_slug_of(name_or_slug)
            reg = self._cx_reg()
            other = self._cx_find(name, self._cx_is_vr(slug), {k: v for k, v in reg.items() if k != slug})
            if other is not None:
                raise ValueError(f"you already have a concept called “{reg[other].get('name', other)}”")
            old = reg[slug].get("name", slug)
            reg[slug]["name"] = name
            self._cx_save_reg(reg)
            done: dict[int, list] = {0: [], 1: []}
            pos = neg = 0
            if turn:
                with LabelStore.editing(self._cx_labels_path()) as store:
                    for x in list(store.for_profile(slug)):          # only marks you made, and only those that change
                        to = turn.get((x.key, round(float(x.time), 2)))
                        if to is not None and x.source == "explicit" and int(x.label) != to:
                            store.add(x.key, x.time, to, slug, scene_id=x.scene_id)
                            done[to].append([x.key, round(float(x.time), 2)])
                    pos, neg = store.counts(slug)
                checks = {(c["key"], c["t"]) for c in reg[slug].get("checks") or []}
                for to, rows in done.items():
                    for k, t in rows:
                        if (k, t) in checks:
                            self._cx_note_check(slug, k, t, to, None)
        self._cg_renamed(slug, old, name)
        self._rcp_renamed(slug, name)
        if (done[0] or done[1]) and ((pos >= MIN_EACH and neg >= MIN_EACH) or (reg[slug].get("report") or {}).get("trained")):
            self.concept_train(slug)
        return {"slug": slug, "name": name, "was": old, "turned": len(done[0]) + len(done[1]),
                "undo": {"name": old, "no": done[1], "yes": done[0]}}

    def concept_unmark(self, name_or_slug: str, frames=(), undo: dict | None = None) -> dict:
        """Forget these yes marks ([[key, t], …]), as if you never answered; then it learns once.
        `undo` (what this returned) puts them back with their dates, and the checks among them."""
        from dataclasses import asdict

        from ..labels import Label, LabelStore

        at = lambda k, t: (str(k), round(float(t), 2))  # noqa: E731
        with self._cx_lock():
            slug = self._cx_slug_of(name_or_slug)
            stand = lambda: {k: v[k] for k in ("checks", "checks_model", "score") if k in (v := self._cx_reg()[slug])}  # noqa: E731
            was, gone = stand(), []
            with LabelStore.editing(self._cx_labels_path()) as store:
                if undo is not None:
                    have = store.labeled_ids(slug)
                    back = [Label(key=str(m["key"]), time=float(m["time"]), label=1, profile=slug, scene_id=m.get("scene_id"), ts=float(m.get("ts") or 0.0))
                            for m in undo.get("marks") or [] if at(m["key"], m["time"]) not in have]
                    for x in back:                            # (one you answered again since stands)
                        store._labels[store._id(x.key, x.time, slug)] = x
                    changed = len(back)
                else:
                    want = {at(k, t) for k, t in frames}
                    for x in store.for_profile(slug):
                        if x.source == "explicit" and int(x.label) == 1 and at(x.key, x.time) in want:
                            gone.append(asdict(x))
                            store.remove_one(x.key, x.time, slug)
                    changed = len(gone)
                pos, neg = store.counts(slug)
            if undo is not None:
                if changed and undo.get("was") and stand() == undo.get("now"):       # nothing was checked in between
                    reg = self._cx_reg()
                    for k in ("checks", "checks_model", "score"):
                        reg[slug].pop(k, None)
                    reg[slug].update(undo["was"])
                    self._cx_save_reg(reg)
            else:
                checks = {(c["key"], c["t"]) for c in was.get("checks") or []}
                for m in gone:
                    if at(m["key"], m["time"]) in checks:
                        self._cx_note_check(slug, m["key"], m["time"], None, None)
            now = stand()
            if changed and ((pos >= MIN_EACH and neg >= MIN_EACH) or (self._cx_reg()[slug].get("report") or {}).get("trained")):
                self.concept_train(slug)
            out = {"slug": slug, "name": self._cx_reg()[slug].get("name", slug), "changed": changed, "yes": pos, "no": neg}
            return out if undo is not None else {**out, "undo": {"marks": gone, "was": was, "now": now}}

    def concept_delete(self, name_or_slug: str) -> dict:
        if (name_or_slug or "").split(":", 1)[0] in ("sound", "motion"):
            return self.sense_concept_delete(name_or_slug)
        slug = self._cx_slug_of(name_or_slug)
        from ..labels import LabelStore

        with self._cx_lock():
            reg = self._cx_reg()
            reg.pop(slug, None)
            self._cx_save_reg(reg)
            with LabelStore.editing(self._cx_labels_path()) as store:
                store.remove(slug)
            (self._cx_dir() / f"{slug}.npz").unlink(missing_ok=True)
            self.__dict__.setdefault("_cx_cache", {}).pop(slug, None)
        self._cx_scores().forget(slug)
        self._cx_unclear_put(slug, None)
        self._cl_forget(slug)
        return {"deleted": slug}

    # --- teaching ------------------------------------------------------------------------

    def concept_candidates(self, name_or_slug: str, n: int = SEED_N, skip=(), draw: int | None = None, ahead: bool = False) -> list[dict]:
        """Frames to mark yes/no. They follow the look of the frames you said yes to;
        the name is only a label. Mostly look-alikes, a few near misses and clear noes; once trained,
        its strongest finds and a clear no. It never goes looking for what it's unsure of, and leaves out
        what looks like a frame you couldn't tell: a guess teaches it the wrong thing. Only a concept with no yes yet
        starts from its name (a CLIP text match) and some varied frames.
        Once trained, a third are checks (`check`): the frames its score is made of.
        `skip`: scenes already shown this sitting, so "More" is always new ones.
        `ahead`: what set number `draw` will most likely be, while you still answer the one
        before it, so its pictures can be cut by then. Asking again with that `draw` gives the
        real one: the same frames, but what's checked goes by all of your answers."""
        slug = self._cx_slug_of(name_or_slug)
        idx = self.index(self._model_name())
        if idx.size == 0:
            return []
        done = self._cx_store().labeled_ids(slug)
        unclear = self._cx_unclear_rows(slug, idx)
        rng = np.random.default_rng(draw)
        side = self._cx_side(idx, self._cx_is_vr(slug))        # flat scenes for a flat concept, VR for VR
        mine = np.flatnonzero(side)
        picked: list[int] = []
        seen_scene: set = {str(s) for s in skip}

        def take(rows, k):
            if len(picked) >= k or not len(rows):
                return
            rows = np.asarray(rows)
            for i in rows[side[rows]]:
                i = int(i)
                sid = idx.scene_ids[i]
                if str(sid) in seen_scene or i in unclear or (idx.keys[i], round(float(idx.times[i]), 2)) in done:
                    continue
                picked.append(i)
                seen_scene.add(str(sid))
                if len(picked) >= k:
                    return

        p = self._cx_frame_probs(slug)
        if ahead and p is None:                                 # each answer still changes what to ask
            return []
        more = self._cx_more(slug)
        if p is not None and more is not None and more["eyes"] == "detail":
            looks, taught = None, True                          # what it goes by isn't the look
        else:
            looks, taught = self._cx_looks(slug, idx, side)
        many = max(1, n // 3) if n > 1 else int(rng.random() < 0.3)
        ranks = self._cx_checks(slug, idx, p, many, seen_scene, rng, draw, ahead)
        checks = list(ranks)
        seen_scene |= {str(idx.scene_ids[i]) for i in checks}
        total, n = n, n - min(len(checks), many)                # (ahead: there are spare ones)
        soon = self.__dict__.setdefault("_cx_soon", {})
        was = None if draw is None else soon.get(slug) if ahead else soon.pop(slug, None)
        if was and p is not None and was[:3] == (draw, id(idx), getattr(idx, "gen", 0)):
            take(was[3], n)                                     # got ready while you answered: kept
        seed = self._cx_seed(slug, idx)                         # copied from the other side: that one points the way at first
        if seed is not None:
            best = self._cx_strongest(slug, idx, seed, mark_free=True)
            if p is not None or looks is not None:              # with what it has learned here
                take(best, max(1, n // 2))
            else:                                               # and scenes it's least like, so it learns what it isn't
                take(best, n - n // 4)
                take(rng.permutation(mine[seed[mine] <= np.median(seed[mine])] if len(mine) else mine)[:20000], n)
        if p is not None:
            # its strongest finds, in Find's order: when one is wrong, that's plain to see, and teaches it the most.
            # Then the next surest that you can probably tell, and a clear no (more of those while it's short of them).
            # Measured on 5,000 photos, 33 things, 132 starts, against asking about what it's unsure of too: 15%
            # couldn't be told instead of 23% (when you say so), 0.017 behind after 24 answers, level from 84
            easy = 0 if total < 4 else max(1, total // 4) if looks is not None and looks["few_no"] else 1
            strong = self._cx_strongest(slug, idx, p, mark_free=True)
            take(strong[p[strong] >= self._cx_clear(slug, idx, p)], n - easy)
            other = np.flatnonzero((p < 0.2 if looks is None else looks["sim"] < looks["usual"]) & side)
            weak = self._cx_tellable(slug, idx, strong[p[strong] < self._cx_clear(slug, idx, p)][:FILL_FROM], unclear)
            take(weak, n - easy)
            take(rng.permutation(other)[:20000], min(n, len(picked) + easy))
            take(weak, n)
        elif looks is not None:
            self._cx_by_look(looks, total, take, picked, side)
        else:
            try:                                                # no yes yet: the name is all there is to go on
                if not taught and self.has_clip_index():
                    clip = self.index(self._clip_name())
                    hits = clip.search(self._clip_query_vector(self._cx_reg()[slug]["name"], template=True),
                                       top_k=n * (40 if self._cx_is_vr(slug) else 8), per_scene=1)
                    rows = []
                    for h in hits:
                        span = idx._key_rows.get(h.key)
                        if span:
                            a, b = span
                            rows.append(a + int(np.argmin(np.abs(idx.times[a:b] - h.time))))
                    take(rows, n // 2)
            except Exception:  # noqa: BLE001 — CLIP is a seed, not a requirement
                pass
            take(rng.permutation(mine)[: n * 40 if not seen_scene else 20000], n)
        if ahead:
            soon[slug] = (draw, id(idx), getattr(idx, "gen", 0), picked[:n])
        out = picked[:n] + checks
        if checks:
            out = [out[i] for i in rng.permutation(len(out))]   # nothing gives a check away
        return [{"key": idx.keys[i], "t": round(float(idx.times[i]), 2), "scene_id": idx.scene_ids[i],
                 "check": i in ranks, "rank": ranks.get(i),
                 "guess": None if p is None else round(float(p[i]), 2),       # shown only once you've answered
                 "thumb": f"/api/frame?key={idx.keys[i]}&t={float(idx.times[i]):g}"} for i in out]

    def _cx_checks(self, slug: str, idx, p, k: int, skip: set, rng, draw=None, ahead: bool = False) -> dict[int, int]:
        """Up to k frames that make a fair test → {frame: how many scenes it was surer
        of}: the clearest frame of scenes drawn at random from its surest ones, as far
        as one step past where it can be trusted now, none your marks settle already."""
        if p is None or k < 1 or not self._cx_final(slug):
            return {}
        rows = self._cx_strongest(slug, idx, p)
        on = max(FEWEST, int((p[rows] > 0.5).sum()))
        v = self._cx_reg().get(slug) or {}
        got = v.get("score") or {}
        line = got["scenes"] if got.get("right", 0) >= GOAL else 0
        best = {str(idx.scene_ids[i]): int(i) for i in rows[:min(on, max(2 * FEWEST, int(line * 1.25) + 1))]}
        order = list(best)
        rounds = self.__dict__.setdefault("_cx_round", {})
        was = rounds.get(slug) if ahead else rounds.pop(slug, None)
        now = {"order": order, "order_t": {s: float(idx.times[i]) for s, i in best.items()},
               "scene": {idx.keys[i]: s for s, i in best.items()}}
        known = self._cx_known(slug, now)
        done = self._cx_store().labeled_ids(slug)
        unclear = self._cx_unclear_rows(slug, idx)
        pool = [n for n, s in enumerate(order) if s not in known and best[s] not in unclear
                and (idx.keys[best[s]], round(now["order_t"][s], 2)) not in done]
        if draw is None:
            pool = [pool[i] for i in rng.permutation(len(pool))]
        else:                                          # as random, but each scene's place in it stays if the others change
            pool.sort(key=lambda n: zlib.crc32(f"{draw}:{order[n]}".encode()))
        pool.sort(key=lambda n: order[n] in skip)      # shown this sitting, and still not settled: only when there's nothing else
        out = {best[order[n]]: int(n) for n in pool[:k + 2 * ahead]}      # two spare: your next answers may rule one out
        if ahead:                                      # nothing's been asked yet
            return out
        now["left"] = {(idx.keys[i], round(float(idx.times[i]), 2)) for i in out}
        # the last set wasn't finished, or has no score yet: this one's first answer scores it
        now["due"] = not out or bool(was and (was["left"] or was["due"])) or (not got and len(v.get("checks") or []) >= SCORE_FROM)
        while len(rounds) >= 8:
            rounds.pop(next(iter(rounds)), None)
        rounds[slug] = now
        return out

    def _cx_looks(self, slug: str, idx, side=None) -> tuple[dict | None, bool]:
        """How much every frame looks like the ones you said yes to → (looks, has yes
        marks). `look`: which of its looks each frame is nearest; `sim`: how near;
        `no`: nearer to a frame you said no to; `edge`/`mid`: per look, where your yes
        frames end, and halfway from there to an ordinary frame (of its own `side`). Kept for the last
        concept until its marks (or the index) change."""
        rows, taught, kept = {0: set(), 1: set()}, False, {0: {}, 1: {}}
        for lab in self._cx_store().for_profile(slug):
            taught |= bool(lab.label)
            span = idx._key_rows.get(lab.key)
            if span and span[1] > span[0]:                      # its scene may be gone
                a, b = span
                rows[int(bool(lab.label))].add(a + int(np.argmin(np.abs(idx.times[a:b] - lab.time))))
            elif (v := self._ck_vector(self._model_name(), lab.key, lab.time)) is not None:
                kept[int(bool(lab.label))][lab.key, lab.time] = v
        seen = {x: [idx.take(sorted(rows[x]))] * bool(rows[x]) + ([np.stack(list(kept[x].values()))] if kept[x] else []) for x in (0, 1)}
        if not seen[1]:
            return None, taught
        gen = getattr(idx, "gen", id(idx))
        if side is None:
            side = self._cx_side(idx, self._cx_is_vr(slug))
        mine = np.flatnonzero(side)
        if not len(mine):
            return None, taught
        own = (gen, self._cx_is_vr(slug), len(mine))
        sig = (slug, own, frozenset(rows[1]), frozenset(rows[0]), frozenset(kept[1]), frozenset(kept[0]))
        hit = self.__dict__.get("_cx_look")
        if hit and hit[0] == sig:
            return hit[1], taught
        avg = self.__dict__.get("_cx_mean")
        if not avg or avg[0] != own:
            avg = self._cx_mean = (own, idx.take(mine[np.unique(np.linspace(0, len(mine) - 1, 4096).astype(int))]).mean(axis=0))
        mean = avg[1]
        yes, group = _looks(np.concatenate(seen[1]) - mean, LOOKS)
        no = _looks(np.concatenate(seen[0]) - mean, NO_LOOKS)[0] if seen[0] else yes[:0]
        # cosine of (frame - mean) with each look, for every frame in one pass
        q = np.concatenate([yes, no, mean[None]]).T
        d = idx.dot(q)
        far = np.sqrt(np.maximum(1 - 2 * d[:, -1] + float(mean @ mean), 1e-6))
        s = (d[:, :-1] - (mean @ q[:, :-1])) / far[:, None]
        k = len(yes)
        look = s[:, :k].argmax(axis=1).astype(np.int8)
        sim = s[:, :k].max(axis=1).astype(np.float32)
        usual = float(np.median(sim[mine]))
        edge = []
        for g in range(k):
            m = group["X"][group["of"] == g]
            if len(m) >= 3:                                     # each against the others, not itself
                rest = m.sum(axis=0) - m
                e = float(np.quantile((m * rest).sum(1) / np.maximum(np.linalg.norm(rest, axis=1), 1e-6), 0.1))
            else:
                e = float(np.quantile(sim[mine], 0.99))               # too few to tell: the closest 1%
            edge.append(max(e, usual))
        out = {"look": look, "sim": sim, "no": s[:, k:].max(axis=1) > sim if len(no) else np.zeros(len(sim), bool),
               "spread": group["apart"] > LOOKS, "few_no": (len(rows[0]) + len(kept[0])) * 2 < len(rows[1]) + len(kept[1]), "edge": edge, "mid": [(e + usual) / 2 for e in edge], "usual": usual}
        self._cx_look = (sig, out)
        return out, taught

    @staticmethod
    def _cx_by_look(lk: dict, n: int, take, picked: list, side) -> None:
        """Pick the frames of a set of n before it's trained, on the looks: see concept_candidates."""
        sim, look, no = lk["sim"], lk["look"], lk["no"]
        easy = 0 if n < 4 else max(1, n // 4)                   # clear noes, so it learns what it isn't
        k = len(lk["edge"])
        near = (n - easy) // NEAR_MISS
        best = [np.flatnonzero((look == g) & ~no & side) for g in range(k)]
        best = [r[np.argsort(-sim[r])] for r in best]
        for i in range(n - easy - near):
            take(best[i % k], len(picked) + 1)
        for i in range(near):                                   # near misses: step down from where your yes frames end
            g = i % k
            want = lk["edge"][g] - (i // k + 1) / (near // k + 1) * (lk["edge"][g] - lk["mid"][g])
            take(best[g][np.searchsorted(-sim[best[g]], -want):], len(picked) + 1)
        other = np.flatnonzero((sim < lk["usual"]) & side)
        take(np.random.default_rng().permutation(other)[:20000], min(n, len(picked) + easy))
        take(np.argsort(no * 4.0 - sim), n)                     # still short: the next closest

    def _cx_strongest(self, slug: str, idx, p: np.ndarray, mark_free: bool = False) -> np.ndarray:
        """The strongest frame of every scene on the concept's side, the surest scene first: the order
        Find shows them in. A short moment counts as much as one that lasts the whole scene.
        `mark_free`: leaves out scenes you said yes to, and frames you said no to."""
        q = np.where(self._cx_usable(slug, idx) if mark_free else self._cx_side(idx, self._cx_is_vr(slug)), p, -1.0)
        if mark_free and (unclear := self._cx_unclear_rows(slug, idx)):
            q[sorted(unclear)] = -1.0
        yes = {x.key for x in self._cx_store().for_profile(slug) if x.label} if mark_free else ()
        spans = sorted(ab for k, ab in idx._key_rows.items() if ab[1] > ab[0] and k not in yes and (idx.key_meta.get(k) or {}).get("scene_id") is not None)
        rows = np.array([a + int(np.argmax(q[a:b])) for a, b in spans], np.int64)
        rows = rows[q[rows] >= 0] if len(rows) else rows
        return rows[np.argsort(-p[rows], kind="stable")]

    def _cx_clear(self, slug: str, idx, p: np.ndarray) -> float:
        """How sure it has to be of a find to ask about it: `CLEAR`, or, while it knows little and is
        very sure of nothing, as sure as it is of most of your own yes frames."""
        mine = []
        for x in self._cx_store().for_profile(slug):
            a, b = idx._key_rows.get(x.key, (0, 0))
            if x.label and b > a:
                mine.append(p[a + int(np.argmin(np.abs(idx.times[a:b] - x.time)))])
        return max(0.5, min(CLEAR, float(np.quantile(mine, 0.25)))) if mine else CLEAR

    def _cx_tellable(self, slug: str, idx, rows: np.ndarray, unclear: set) -> np.ndarray:
        """These frames without the ones that look more like one you couldn't tell than like any you could."""
        if not unclear or not len(rows):
            return rows
        said = []
        for x in self._cx_store().for_profile(slug):
            a, b = idx._key_rows.get(x.key, (0, 0))
            if b > a:
                said.append(a + int(np.argmin(np.abs(idx.times[a:b] - x.time))))
        X, U, Y = (np.asarray(idx.take(np.asarray(i, np.int64)), np.float32) for i in (rows, sorted(unclear), sorted(set(said))))
        return rows[(X @ U.T).max(axis=1) <= ((X @ Y.T).max(axis=1) if len(Y) else -1.0)]

    # --- "can't tell": neither a yes nor a no, and not asked again ---------------------------

    def _cx_unclear_path(self) -> Path:
        return self._state_dir() / "concept_unclear.json"

    def _cx_unclear(self) -> dict:
        from .. import atomic

        d = atomic.read_json(self._cx_unclear_path(), default={}, set_aside=True)
        return d if isinstance(d, dict) else {}

    def _cx_unclear_rows(self, slug: str, idx) -> set[int]:
        """The frames you couldn't tell for this concept, and those right beside them."""
        out: set[int] = set()
        for k, t in self._cx_unclear().get(slug) or ():
            a, b = idx._key_rows.get(k, (0, 0))
            out.update((a + np.flatnonzero(np.abs(idx.times[a:b] - t) <= NEAR)).tolist())
        return out

    def _cx_unclear_put(self, slug: str, key: str | None, t: float = 0.0, on: bool = False) -> bool:
        """Remember a frame as unclear, or not any more (key None: none of them) → did that change anything?"""
        from .. import atomic

        at, path = [str(key), round(float(t), 2)], self._cx_unclear_path()
        if not on and not path.exists():
            return False
        with atomic.edit_lock(path):
            d = self._cx_unclear()
            was = d.get(slug) or []
            now = [] if key is None else [x for x in was if x != at] + ([at] if on else [])
            if now == was:
                return False
            d[slug] = now[-UNCLEAR_KEPT:]
            if not now:
                del d[slug]
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic.write_json(path, d)
        return True

    def concept_unclear(self, name_or_slug: str, key: str, t: float, on: bool = True, rank: int | None = None) -> dict:
        """You can't tell whether this frame shows it. It teaches nothing and says nothing about the
        score, and teaching doesn't ask about it again. An answer you gave it before goes; `on` False takes this back.
        `rank`: it was offered as a check, with this rank."""
        slug, at = self._cx_slug_of(name_or_slug), (str(key), round(float(t), 2))
        if on and at in self._cx_store().labeled_ids(slug):
            self.concept_label(slug, key, t, None, rank=rank)
        self._cx_unclear_put(slug, key, t, on)
        self._cx_note_check(slug, str(key), t, None, rank, skip=on)
        v = self._cx_reg().get(slug) or {}
        pos, neg = self._cx_store().counts(slug)
        return {"slug": slug, "yes": pos, "no": neg, **self._cx_standing(v, pos, neg)}

    def concept_random_frames(self, n: int = 24, vr: bool = False) -> list[dict]:
        """A fresh handful of random frames — one per scene, rejects left out — to
        browse and name: the easy way to start a concept from what you see."""
        idx = self.index(self._model_name())
        if idx.size == 0:
            return []
        rejected = {r["scene_id"] for r in self._catalogue_all() if r["tier"] == "rejected"}
        rng = np.random.default_rng()
        out, seen = [], set()
        for i in rng.permutation(np.flatnonzero(self._cx_side(idx, vr)))[: max(2000, n * 60)]:
            sid = idx.scene_ids[int(i)]
            if sid in seen or str(sid) in rejected:
                continue
            seen.add(sid)
            k, t = idx.keys[int(i)], float(idx.times[int(i)])
            out.append({"key": k, "t": round(t, 2), "scene_id": sid, "thumb": f"/api/frame?key={k}&t={t:g}"})
            if len(out) >= n:
                break
        return out

    def concept_label_many(self, name: str, items: list[dict], vr: bool = False, slug: str = "") -> dict:
        """Mark several frames for a concept at once — creating the concept if it's
        new — then train once (when there are enough of each). `slug`: one you have, by its
        id. A label of null takes that mark back."""
        from ..labels import LabelStore

        if not isinstance(items, list) or not all(isinstance(x, dict) and "key" in x and "t" in x for x in items):
            raise ValueError("items must be a list of {key, t, label}")
        c = {"slug": slug, "name": self._cx_reg()[slug]["name"]} if slug and (slug := self._cx_slug_of(slug)) else self.concept_create(name, vr)
        slug = c["slug"]
        with LabelStore.editing(self._cx_labels_path()) as store:
            for x in items:
                if x.get("label", 1) is None:
                    store.remove_one(x["key"], float(x["t"]), slug)
                    continue
                store.add(x["key"], float(x["t"]), 1 if int(x.get("label", 1)) else 0, slug, scene_id=x.get("scene_id"))
            pos, neg = store.counts(slug)
        out = {"slug": slug, "name": c["name"], "yes": pos, "no": neg}
        if (pos >= MIN_EACH and neg >= MIN_EACH) or ((self._cx_reg().get(slug) or {}).get("report") or {}).get("trained"):
            out["report"] = self.concept_train(slug)
        return out

    def concept_label(self, name_or_slug: str, key: str, t: float, label: int | None,
                      scene_id: str | None = None, rank: int | None = None) -> dict:
        """One mark: 1 yes, 0 no, None takes it back. `rank`: it was offered as a check, with this rank."""
        from ..labels import LabelStore

        if label is not None and int(label) not in (0, 1):
            raise ValueError("label is 1 (yes), 0 (no) or null (take it back)")
        slug = self._cx_slug_of(name_or_slug)
        with LabelStore.editing(self._cx_labels_path()) as store:
            if label is None:
                store.remove_one(key, float(t), slug)
            else:
                store.add(key, float(t), int(label), slug, scene_id=scene_id)
            pos, neg = store.counts(slug)
        if label is not None:
            self._cx_unclear_put(slug, key, t)                   # you can tell after all
        self._cx_note_check(slug, key, t, label, rank)
        out = {"slug": slug, "yes": pos, "no": neg}
        was = ((self._cx_reg().get(slug) or {}).get("report") or {}).get("trained")
        if (pos >= MIN_EACH and neg >= MIN_EACH) or (label is None and was):   # taken back below the least: it forgets
            out["report"] = self.concept_train(slug)             # small: retrain on every mark
        out.update(self._cx_standing(self._cx_reg().get(slug) or {}, pos, neg))
        return out

    # --- in the player ---------------------------------------------------------------------

    def _cx_scene_frames(self, sid: str) -> tuple:
        """(key, times, vectors) of a scene's frames: from the loaded library, else from the
        scene's own file. A scene scanned a minute ago isn't in the library yet (it's
        brought up to date now and then), and right after a start nothing is loaded at all.
        (key, [], []) when it isn't scanned; key None when nobody knows its file."""
        from ..cache import EmbeddingCache, path_key

        model = self._model_name()
        idx, none = self._hl_loaded(model), np.zeros(0, np.float32)
        key = idx.sid_key.get(sid) if idx is not None else None
        a, b = idx._key_rows.get(key, (0, 0)) if key else (0, 0)
        if b > a:
            return key, idx.times[a:b], idx.rows(a, b)
        try:
            row = next((r for r in self._catalogue_all() if str(r.get("scene_id")) == sid), None)
        except Exception:  # noqa: BLE001 — Stash can't be reached
            row = None
        if not row or not (row.get("fingerprint") or row.get("path")):
            return key, none, none
        key = str(row.get("fingerprint") or path_key(row["path"]))
        kept = self.__dict__.setdefault("_cx_own", {})          # the last few, for going back and marking
        try:
            cache = EmbeddingCache(self.cfg.embedding.cache_dir)
            at = (model, key, cache._file(key, model).stat().st_mtime_ns)
            got = kept.get(at)
            if got is None:
                got = cache.load(key, model)[:2]
                while len(kept) >= OWN_KEPT:
                    kept.pop(next(iter(kept), None), None)
                kept[at] = got
        except Exception:  # noqa: BLE001 — not scanned yet (or its file is being written)
            return key, none, none
        return key, got[0], got[1]

    def _cx_vector(self, idx, key: str, t: float):
        """An example's frame: from the loaded library, else from its scene's own file."""
        v = idx.vector_at(key, t) if idx is not None else None
        if v is None:
            try:
                from ..cache import EmbeddingCache

                got = EmbeddingCache(self.cfg.embedding.cache_dir).load_near(key, self._model_name(), [t])[1]
                v = np.asarray(got[0], np.float32) if len(got) else None
            except Exception:  # noqa: BLE001 — that scene is gone
                pass
        return self._ck_vector(self._model_name(), key, t) if v is None else v

    def scene_concepts(self, scene_id: str) -> dict:
        """What the player shows: every concept this scene has by the one rule (`cxrule`), as lines on a
        timeline (`strips`), a look or an outfit as a badge (`badges`; `brief`: seen in only a few frames);
        why each other one isn't there, the nearest misses first (`hidden`); and the times of its
        frames, for marking one while you watch. Reads this scene's frames only; nothing is loaded, built or written."""
        sid, idx = str(scene_id), self._hl_loaded(self._model_name())
        key, times, X = self._cx_scene_frames(sid)
        out = {"ready": idx is not None or key is not None, "vr": sid in self._cx_vr_scenes(), "key": None, "times": [], "strips": [], "badges": [], "hidden": []}
        if not len(times):
            return out
        out.update(key=key, times=[round(float(x), 2) for x in times])
        t, D, store = np.asarray(times, np.float32), None, self._cx_store()
        step = float(t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else 8.0
        marked: dict[str, list] = {}                      # your "no"s in this scene
        for x in store:
            if x.key == key and int(x.label) == 0:
                marked.setdefault(x.profile, []).append(float(x.time))
        for c in self._visual_concepts():
            if c["vr"] != out["vr"]:
                continue
            it = {"slug": c["slug"], "name": c["name"], "bucket": c["bucket"]}
            probe = self._cx_probe(c["slug"]) if not c["off"] and c["reliability"] != "needs more examples" else None
            if probe is None:
                out["hidden"].append({**it, "why": "off" if c["off"] else "examples", "best": None, "t": None})
                continue
            p, more = X @ probe[0] + probe[1], self._cx_more(c["slug"])
            if more is not None:
                if D is None:                             # that model's view of the same moments, once
                    D = self._cx_clip_vectors(self._cx_clip_name(), [(key, float(x)) for x in times])
                    seen = np.asarray([i for i, d in enumerate(D) if d is not None], int)
                if len(seen):
                    p[seen] = X[seen] @ more["ws"] + np.stack([D[i] for i in seen]) @ more["wd"] + more["b"]
            p = shown(_sigmoid(p), c["strict"])
            for at in marked.get(c["slug"], ()):
                p = np.where(np.abs(t - at) <= NEAR, 0.0, p)
            on, why = self._cx_scene_rule(c["slug"], key, t, p, step, c["secs"], store)
            if why:
                if why["why"] == "low" and more is not None and not len(seen):
                    why["why"] = "noclip"
                out["hidden"].append({**it, **why})
                continue
            q = np.where(on, p, 0.0)
            if c["bucket"] in OF_MOST:
                badge = _badge(times, q)
                out["badges"].append({**it, **(badge or {"share": round(float(on.mean()), 3), "t": round(float(times[int(np.argmax(q))]), 2), "brief": True})})
            if c["bucket"] != "looks":                    # a look is about the whole scene: no line of its own
                top = np.sort(p)[-max(1, len(p) // 10):]
                out["strips"].append({"slug": c["slug"], "name": c["name"], "score": round(float(top.mean()), 3), "spans": _spans(t, p, on, step, c["secs"])})
        if out["strips"] or out["badges"]:                # the ones that turn up more in your Légendaires, as last worked out
            best = {c["concepts"][0] for c in self._fnd_read().get("more") or [] if len(c["concepts"]) == 1}
            for s in out["strips"] + out["badges"]:
                s["best"] = s["slug"] in best
        out["strips"].sort(key=lambda s: -s["score"])
        out["badges"].sort(key=lambda s: ("brief" in s, not s["best"], -s["share"]))
        out["hidden"].sort(key=lambda s: -(s["best"] or 0.0))
        return out

    def _cx_scene_rule(self, slug: str, key: str, t: np.ndarray, p: np.ndarray, step: float, secs: int, store) -> tuple[np.ndarray, dict | None]:
        """One scene by the rule: (the frames that count, None), or (none, why it isn't there and its nearest frame)."""
        from .closer import PER

        i, on = np.flatnonzero(p > 0.5), np.zeros(len(p), bool)
        k = int(np.argmax(p))
        no = {"best": round(float(p[k]), 3), "t": round(float(t[k]), 2)}
        if not len(i):
            return on, {**no, "why": "low"}
        rule = lambda i: i[counts(p[i], t[i], np.zeros(len(i), np.int64), np.full(len(i), step), secs)]  # noqa: E731
        hit = rule(i)
        if len(hit):
            if gone := [x for x in ((self._cl_recs().get(slug) or {}).get("aside") or ()) if x[0] == key]:
                now = self._cl_aside(slug, store)
                at = np.array([(key, round(float(x), 2)) in now for x in t[hit]]) if any((k_, round(float(x), 2)) in now for k_, x in gone) else np.zeros(len(hit), bool)
                if at.any():
                    hit = rule(hit[without(p[hit], t[hit], at, apart_by(t[0], t[-1], PER), PER)])
            if not len(hit):
                return on, {**no, "why": "aside"}
            on[hit] = True
            return on, None
        if secs:
            a, lasts = stretches(t[i], np.zeros(len(i), np.int64), np.full(len(i), step), secs)
            j = int(np.argmax(lasts))
            g = np.split(i, a[1:])[j]
            return on, {**no, "t": round(float(t[g[int(np.argmax(p[g]))]]), 2), "why": "short", "on": round(float(lasts[j]), 1), "secs": secs}
        return on, {**no, "why": "once", "sure": SURE}

    def scene_concept_mark(self, scene_id: str, name: str, t: float, label: int) -> dict:
        """Yes or no for the frame nearest `t`, on the scene's own side; a new name
        makes a new concept. `undo` is what puts it back as it was."""
        sid = str(scene_id)
        key, times, _ = self._cx_scene_frames(sid)
        if not len(times):
            raise LookupError("Peaks hasn't looked at this scene yet")
        if int(label) not in (0, 1):
            raise ValueError("label is 1 (yes) or 0 (no)")
        t = round(float(times[int(np.argmin(np.abs(times - float(t))))]), 2)
        vr = sid in self._cx_vr_scenes()
        with self._cx_lock():
            made = self._cx_find(name, vr) is None
            c = self.concept_create(name, vr)
            was = next((x.label for x in self._cx_store().for_profile(c["slug"]) if (x.key, round(x.time, 2)) == (key, t)), None)
            out = self.concept_label(c["slug"], key, t, int(label), scene_id=sid)
        return {**out, "name": c["name"], "vr": vr, "t": t, "label": int(label),
                "undo": {"slug": c["slug"], "key": key, "t": t, "was": was, "made": made}}

    def scene_concept_undo(self, scene_id: str, undo: dict) -> dict:
        """Take that mark back: the answer from before returns, and a concept it made goes."""
        slug, was = str(undo["slug"]), undo.get("was")
        with self._cx_lock():
            if slug not in self._cx_reg():
                raise LookupError("that concept is gone")
            out = self.concept_label(slug, str(undo["key"]), float(undo["t"]), None if was is None else int(was), scene_id=str(scene_id))
            if undo.get("made") and not self._cx_store().for_profile(slug):
                self.concept_delete(slug)
                out["deleted"] = True
        return out

    # --- the probe -----------------------------------------------------------------------

    def concept_train(self, name_or_slug: str) -> dict:
        slug = self._cx_slug_of(name_or_slug)
        model = self._model_name()
        idx = self._hl_loaded(model)             # a mark never waits for the library to load: the examples' own files do
        with self._cx_lock():                    # which training this is: an older one never lands on a newer one
            turn = self._cx_turn = self.__dict__.get("_cx_turn", 0) + 1
        X, y, groups, at = [], [], [], []
        for lab in self._cx_store().for_profile(slug):
            v = self._cx_vector(idx, lab.key, float(lab.time))
            if v is not None:
                X.append(v)
                y.append(int(lab.label))
                groups.append(str(lab.scene_id or lab.key))
                at.append((lab.key, float(lab.time)))
        pos, neg = sum(y), len(y) - sum(y)
        if pos < MIN_EACH or neg < MIN_EACH:
            said, was = [int(x.label) for x in self._cx_store().for_profile(slug)], (self._cx_reg().get(slug) or {}).get("report") or {}
            if min(sum(said), len(said) - sum(said)) >= MIN_EACH and was.get("trained") and was.get("model") == model and self._cx_npz(slug) is not None:
                with self._cx_lock():                        # you've said enough, but the scenes are gone: what it learned stays
                    reg = self._cx_reg()
                    if slug in reg and reg[slug].pop("relearn", None):
                        self._cx_save_reg(reg)
                return was
            rep = {"trained": False, "yes": pos, "no": neg,
                   "reason": f"mark at least {MIN_EACH} yes and {MIN_EACH} no"}
        else:
            X = np.stack(X).astype(np.float32)
            y = np.asarray(y)
            w, b = learn(X, y)
            was = (self._cx_reg().get(slug) or {}).get("report") or {}
            more, rep_more = self._cx_learn_more(X, y, np.asarray(groups), at, was if was.get("model") == model else {})
            rep = {"trained": True, "yes": pos, "no": neg, "at": time.time(), "model": model, **rep_more}
        with self._cx_lock():
            reg, done = self._cx_reg(), self.__dict__.setdefault("_cx_turns", {})
            if slug in reg and done.get(slug, 0) > turn:       # taught again meanwhile, and that one's done
                return reg[slug].get("report") or rep
            if slug in reg:
                done[slug] = turn
                p = self._cx_dir() / f"{slug}.npz"
                if not rep["trained"]:
                    p.unlink(missing_ok=True)                 # marks were taken back: forget it
                else:
                    from .. import atomic

                    p.parent.mkdir(parents=True, exist_ok=True)
                    with atomic.temp_for(p, ".npz") as tmp, open(tmp, "wb") as fh:   # never half-written
                        np.savez(fh, w=w.astype(np.float32), b=np.float32(b), model=np.array(model), **more)
                if rep["trained"]:
                    rep["reliability"] = self._cx_standing({**reg[slug], "report": {
                        **rep, "reliability": (reg[slug].get("report") or {}).get("reliability")}}, pos, neg)["reliability"]
                reg[slug]["report"] = rep
                reg[slug].pop("relearn", None)
                self._cx_save_reg(reg)
            self.__dict__.setdefault("_cx_cache", {}).pop(slug, None)
        if rep["trained"]:
            self._cx_warm_soon()
        return rep

    # --- the second picture model ----------------------------------------------------------

    def _cx_learn_more(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray, at: list, was: dict) -> tuple[dict, dict]:
        """The part of the probe that uses the text-search model, and which of the two
        it should go by → (kept with the probe, kept in the report)."""
        clip = self._cx_clip_name()
        V = self._cx_clip_vectors(clip, at) if clip else [None] * len(at)
        ok = np.array([v is not None for v in V])
        unseen = round(1 - float(ok.mean()), 2)
        base = {"eyes": np.array("shape"), "clip": np.array(clip or "")}
        if min((y[ok] == 1).sum(), (y[ok] == 0).sum()) < MIN_EACH:
            return base, {"eyes": "shape", "unseen": unseen}
        Xs, Xd, yy = X[ok], np.stack([v for v in V if v is not None]).astype(np.float32), y[ok]
        eyes = was.get("eyes") if was.get("eyes_model") else "both"
        got = learn_both(Xs, Xd, yy, groups[ok], eyes if eyes in ("shape", "detail", "both") else "both", int(was.get("eyes_tested") or 0))
        rep = {"eyes": got["eyes"], "unseen": unseen, "eyes_model": f"{self._model_name()}+{clip}", "eyes_tested": got["tested"]}
        if got["eyes"] == "shape":
            return base, rep
        return {"eyes": np.array(got["eyes"]), "clip": np.array(clip), "ws": got["ws"], "wd": got["wd"], "bb": got["b"]}, rep

    def _cx_clip_name(self) -> str | None:
        try:
            clip = self._clip_name()
        except Exception:  # noqa: BLE001 — no text-search model set up
            return None
        return None if clip == self._model_name() else clip

    def _cx_clip_vectors(self, clip: str, at: list) -> list:
        """The text-search model's view of these (key, time) frames, None where it has
        none: from memory, else from the scene's own file."""
        idx = (self.__dict__.get("_index") or {}).get(clip)
        keep = self.__dict__.setdefault("_cx_vecs", {})
        out: list = [None] * len(at)
        todo: dict[str, list[int]] = {}
        for i, (key, t) in enumerate(at):
            hit = keep.get((clip, key, t))
            if hit is not None:
                out[i] = hit
            else:
                todo.setdefault(key, []).append(i)
        cache = None
        for key, rows in todo.items():
            if idx is not None and key in idx._key_rows:
                a, b = idx._key_rows[key]
                if a == b:
                    continue
                near = [a + int(np.argmin(np.abs(idx.times[a:b] - at[i][1]))) for i in rows]
                times, vecs = idx.times[near], [idx.rows(j, j + 1)[0] for j in near]
            else:
                try:
                    if cache is None:
                        from ..cache import EmbeddingCache

                        cache = EmbeddingCache(self.cfg.embedding.cache_dir)
                    times, vecs = cache.load_near(key, clip, [at[i][1] for i in rows])
                except Exception:  # noqa: BLE001 — not looked at by that model
                    continue
            for i, when, v in zip(rows, times, vecs):
                if abs(float(when) - at[i][1]) <= CLOSE:
                    if len(keep) >= 4000:
                        keep.clear()
                    out[i] = keep[(clip, key, at[i][1])] = np.array(v, dtype=np.float32)
        return [self._ck_vector(clip, *at[i]) if v is None else v for i, v in enumerate(out)]       # (its scene is gone)

    def _cx_more(self, slug: str) -> dict | None:
        """The probe over both models, when this concept goes by more than shape."""
        z = self._cx_npz(slug)
        if z is None or str(z.get("eyes", "shape")) == "shape" or "wd" not in z or str(z["clip"]) != self._cx_clip_name():
            return None
        return {"eyes": str(z["eyes"]), "ws": z["ws"], "wd": z["wd"], "b": float(z["bb"])}

    def _cx_clip(self, load: bool = True):
        """The text-search model's frames if they're in memory; else they start
        loading in the background, when there's room for them beside the main ones."""
        clip = self._cx_clip_name()
        idx = (self.__dict__.get("_index") or {}).get(clip) if clip else None
        if idx is not None and idx.size:
            return idx
        if load and clip and time.time() - self.__dict__.get("_cx_clip_try", 0.0) > LOAD_AGAIN:
            self._cx_clip_try = time.time()
            threading.Thread(target=self._cx_load_clip, args=(clip,), daemon=True, name="peaks-concepts").start()
        return None

    def _cx_load_clip(self, clip: str) -> bool:
        from ..cache import EmbeddingCache
        from . import memwatch

        try:
            cache = EmbeddingCache(self.cfg.embedding.cache_dir)
            keys = cache.keys(clip)
            limit = memwatch.soft_limit_bytes()
            # never at the main frames' expense: the ordinary load makes room by dropping them
            if not keys or self.__dict__.get("_index_building") or (
                    limit and memwatch.rss_bytes() + self._index_need_bytes(cache, clip, keys) + (2 << 30) > limit):
                return False
            self.index(clip)
        except Exception:  # noqa: BLE001 — shape alone stands in
            return False
        self._cx_warm_soon()
        return True

    def _cx_final(self, slug: str) -> bool:
        """Do its scores come from everything it learned from? Not while the
        text-search frames are still loading, nor before it has learned from both."""
        z = self._cx_npz(slug)
        hit = (self.__dict__.get("_cx_cache") or {}).get(slug)
        return z is not None and "eyes" in z and (self._cx_more(slug) is None or self._cx_clip(load=False) is not None
                                                  or (hit is not None and hit[0][1] is not None))

    def _cx_pairs(self, idx, clip) -> np.ndarray:
        """For every main frame, the text-search model's row for the same moment, or -1."""
        gen = (getattr(idx, "gen", id(idx)), getattr(clip, "gen", id(clip)))
        hit = self.__dict__.get("_cx_pair")
        if hit and hit[0] == gen:
            return hit[1]
        out = np.full(idx.size, -1, dtype=np.int32)
        for key, (a, b) in idx._key_rows.items():
            out[a:b] = self._cx_pair_rows(idx, clip, key)
        self._cx_pair = (gen, out)
        return out

    @staticmethod
    def _cx_pair_rows(idx, clip, key: str) -> np.ndarray:
        """The same for one scene's frames."""
        a, b = idx._key_rows[key]
        span = clip._key_rows.get(key)
        if not span or span[1] <= span[0] or b <= a:
            return np.full(max(0, b - a), -1, dtype=np.int32)
        t, c = idx.times[a:b], clip.times[span[0]:span[1]]
        j = np.clip(np.searchsorted(c, t), 1, max(1, len(c) - 1)) if len(c) > 1 else np.zeros(b - a, int)
        if len(c) > 1:
            j = j - (np.abs(t - c[j - 1]) <= np.abs(c[j] - t))
        return np.where(np.abs(c[j] - t) <= CLOSE, span[0] + j, -1).astype(np.int32)

    def concepts_relearn(self) -> int:
        """Concepts taught before they could learn from both models (or from another
        text-search model) learn again from the marks they have. In the background."""
        clip, n = self._cx_clip_name(), 0
        for slug, v in self._cx_reg().items():
            z = self._cx_npz(slug)
            if not v.get("relearn") and (z is None or ("eyes" in z and str(z["clip"]) == (clip or ""))):
                continue
            try:
                self.concept_train(slug)
                n += 1
            except Exception:  # noqa: BLE001 — the next mark does it
                pass
        return n

    def _cx_warm_soon(self) -> None:
        """The Watch pivots score a freshly taught concept shortly after your last
        mark — once, however many marks came in a row (each pass reads every frame)."""
        old = self.__dict__.pop("_cx_warm_t", None)
        if old is not None:
            old.cancel()
        if self._hl_loaded(self._model_name()) is None:
            return
        t = self._cx_warm_t = threading.Timer(WARM_AFTER, self.highlights_warm)
        t.daemon = True
        t.start()

    def _cx_probe(self, slug: str):
        """(w, b) for the active model, or None (untrained, or trained on another model)."""
        z = self._cx_npz(slug)
        return None if z is None else (z["w"].astype(np.float32), float(z["b"]))

    def _cx_npz(self, slug: str) -> dict | None:
        """What was learned, for the active model; read again only when it changed."""
        p = self._cx_dir() / f"{slug}.npz"
        import zipfile

        try:
            st = p.stat()
            sig = (st.st_mtime_ns, st.st_size, st.st_ino)
            hit = self.__dict__.setdefault("_cx_npzs", {}).get(slug)
            if hit is None or hit[0] != sig:
                with np.load(p) as f:
                    hit = (sig, {k: f[k] for k in f.files})
                self._cx_npzs[slug] = hit
        except (OSError, ValueError, zipfile.BadZipFile):
            return None
        return hit[1] if str(hit[1]["model"]) == self._model_name() else None

    def _cx_frame_probs(self, slug: str) -> np.ndarray | None:
        """P(concept) for every frame of the active index (cached per index build)."""
        z, probe = self._cx_npz(slug), self._cx_probe(slug)
        if probe is None:
            return None
        idx = self.index(self._model_name())
        more = self._cx_more(slug)
        clip = self._cx_clip() if more is not None else None
        cache = self.__dict__.setdefault("_cx_cache", {})
        gen = (getattr(idx, "gen", id(idx)), None if clip is None else getattr(clip, "gen", id(clip)))
        hit = cache.get(slug)
        if hit and (hit[0] == gen or (more is not None and clip is None and hit[0][0] == gen[0])):
            return hit[1]                                       # (the other model's frames were let go since: still good)
        got = self._cx_from_file(slug, idx, clip)               # kept: only the scenes that are new are scored
        if got is not None:
            return self._cx_put(slug, z, (gen[0], got[2] if more is not None and clip is None else gen[1]), got[0], got[1])
        return self._cx_put(slug, z, gen, self._cx_score_all(idx, clip, [(*probe, more)])[0])

    def _cx_score_all(self, idx, clip, probes: list[tuple]) -> list[np.ndarray]:
        """The whole library, for these concepts [(w, b, more)] in one go: each pass reads every frame.
        Frames the other model hasn't seen go by shape alone."""
        two = [i for i, x in enumerate(probes) if x[2] is not None and clip is not None]
        q = idx.dot(np.stack([x[0] for x in probes] + [probes[i][2]["ws"] for i in two], axis=1).astype(np.float32))
        d = clip.dot(np.stack([probes[i][2]["wd"] for i in two], axis=1)) if two else None
        out = []
        for i, (_, b, more) in enumerate(probes):
            s = q[:, i] + b
            if i in two:
                row, j = self._cx_pairs(idx, clip), two.index(i)
                s = np.where(row >= 0, q[:, len(probes) + j] + d[row, j] + more["b"], s)
            out.append(_sigmoid(s).astype(np.float32))
        return out

    def _cx_put(self, slug: str, z, gen: tuple, probs: np.ndarray, tops: dict | None = None) -> np.ndarray:
        """Held in memory, the latest few: the rest are a quick read of their file."""
        cache = self.__dict__.setdefault("_cx_cache", {})
        with self._cx_lock():                                   # taught while this ran: not kept, they're yesterday's scores
            if self._cx_npz(slug) is z:
                cache.pop(slug, None)
                cache[slug] = (gen, probs, tops)
                left = HOLD_BYTES
                for s in list(cache)[::-1]:
                    left -= cache[s][1].nbytes
                    if left < 0 and s != slug:
                        cache.pop(s)
        return probs

    # --- the scores on disk (peaks.frame_scores) ---------------------------------------------

    def _cx_scores(self):
        from .. import index_snapshot as snap
        from ..cache import EmbeddingCache
        from ..frame_scores import FrameScores

        model = self._model_name()
        fs = self.__dict__.get("_cx_fs")
        if fs is None or fs[0] != model:
            fs = self._cx_fs = (model, FrameScores(snap.snap_dir(EmbeddingCache(self.cfg.embedding.cache_dir), model) / "concepts"))
        return fs[1]

    def _cx_scenes(self, idx, clip=None):
        """The library's scenes and the files they come from (→ `frame_scores.Scenes`), once per load."""
        from ..frame_scores import Scenes

        gen = (id(idx), getattr(idx, "gen", 0), idx.size, None if clip is None else (id(clip), getattr(clip, "gen", 0)))
        hit = self.__dict__.setdefault("_cx_sc", {}).get(clip is None)
        if hit is None or hit[0] != gen:
            hit = self._cx_sc[clip is None] = (gen, Scenes(idx, clip))
        return hit[1]

    def _cx_learned_sig(self, slug: str) -> str | None:
        """What it learned, whatever the library holds."""
        probe, more = self._cx_probe(slug), self._cx_more(slug)
        if probe is None:
            return None
        return self._hl_hash("scores 1", *probe, *(() if more is None else (self._cx_clip_name(), more["ws"], more["wd"], more["b"])))

    def _cx_from_file(self, slug: str, idx, clip, whole: bool = False) -> tuple | None:
        """(its score for every frame, {scene: how strongly it shows}, "kept" or None: is that from everything it
        learned?) from its file, with the few scenes that are new or changed scored now. None when
        there's no file, or too much is new. `whole`: only when nothing has to be scored."""
        from ..frame_scores import top_of

        fs, sig, more = self._cx_scores(), self._cx_learned_sig(slug), self._cx_more(slug)
        k = None if sig is None else fs.kept(slug, sig)
        if k is None:
            return None
        clip = clip if more is not None else None
        sc = self._cx_scenes(idx, clip)
        at = fs.match(k, sc, more is not None)
        new = np.flatnonzero(at < 0)
        if len(new) and (whole or int((sc.b - sc.a)[new].sum()) > NEW_MOST * sc.size):
            return None
        p = fs.read(slug, k, sc, at)
        if p is None:
            return None
        top = np.where(at >= 0, k.top[at], 0.0) if len(k.keys) else np.zeros(len(at))
        w, b = self._cx_probe(slug)
        for j in new.tolist():
            a, e = int(sc.a[j]), int(sc.b[j])
            X = idx.rows(a, e)
            s = X @ w + b
            if clip is not None:
                row = self._cx_pair_rows(idx, clip, sc.keys[j])
                if (on := row >= 0).any():
                    s[on] = X[on] @ more["ws"] + clip.take(row[on]) @ more["wd"] + more["b"]
            p[a:e] = _sigmoid(s).astype(np.float32)
            top[j] = top_of(p[a:e])
        tops = {}
        for j, key in enumerate(sc.keys):
            sid = (idx.key_meta.get(key) or {}).get("scene_id")
            if sid is not None:
                tops[str(sid)] = round(float(top[j]), 4)
        return p, tops, "kept" if more is None or not len(new) else None

    def _cx_made_from(self, idx, keys: list[str], was: np.ndarray | None, row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For a table with a row per scene (`was`: what its rows were made from, `row`: each scene's row there, or -1):
        (what they'd be made from now, which rows still stand for a concept that goes by shape, …by both models)."""
        clip, st, have = self._cx_clip(load=False), getattr(idx, "scene_st", None) or {}, row >= 0
        if keys and all(k in st for k in keys):
            now = np.array([st[k] for k in keys], np.int64).reshape(-1, 2)
        else:                                                   # it can't tell which scenes changed: all of them, when any did
            now = np.full((len(keys), 2), int(self._hl_index_sig(self._model_name())[:15], 16), np.int64)
        old = np.zeros((len(keys), 4), np.int64)
        if was is not None and have.any():
            old[have] = was[row[have]]
        st2 = (getattr(clip, "scene_st", None) or {}) if clip is not None else {}
        both = np.concatenate([now, np.array([st2.get(k, (-1, -1)) for k in keys], np.int64).reshape(-1, 2) if st2 else old[:, 2:]], axis=1)
        shape = have & (was is not None) & (both[:, :2] == old[:, :2]).all(axis=1)
        return both, shape, shape & (both[:, 2:] == old[:, 2:]).all(axis=1)

    def _cx_kept_probs(self, slug: str, idx) -> np.ndarray | None:
        """Its kept scores, when nothing's missing from them: a read of one small file."""
        z, more = self._cx_npz(slug), self._cx_more(slug)
        clip = self._cx_clip(load=False) if more is not None else None
        got = None if z is None else self._cx_from_file(slug, idx, clip, whole=True)
        if got is None:
            return None
        gen = "kept" if more is not None and clip is None else None if clip is None else getattr(clip, "gen", id(clip))
        return self._cx_put(slug, z, (getattr(idx, "gen", id(idx)), gen), got[0], got[1])

    def concept_scores_run(self) -> int:
        """Bring the kept scores up to date: a concept that was taught, and scenes that are new or changed
        (→ how many concepts). In the background, and only from frames already in memory."""
        idx = self._hl_loaded(self._model_name())
        if idx is None or not idx.size or not self._cx_scenes(idx).known:
            return 0
        fs, reg, clip, n, whole = self._cx_scores(), self._cx_reg(), self._cx_clip(load=False), 0, []
        fs.tidy(reg)

        def keep(slug, z, sig, p):
            nonlocal n
            if self._cx_npz(slug) is z:                           # (taught meanwhile: the next pass has it right)
                n += fs.save(slug, sig, self._cx_scenes(idx, clip if self._cx_more(slug) is not None else None),
                             self._cx_more(slug) is not None, p)
        try:
            for slug in reg:
                z, more = self._cx_npz(slug), self._cx_more(slug)
                if z is None or (more is not None and clip is None):  # its other half isn't loaded: what's kept stands
                    continue
                sig = self._cx_learned_sig(slug)                      # (filed under what it had learned here, whatever it learns meanwhile)
                if self._cx_npz(slug) is not z:
                    continue
                k = fs.kept(slug, sig)
                if fs.current(k, self._cx_scenes(idx, clip if more is not None else None), more is not None):
                    continue
                hit = (self.__dict__.get("_cx_cache") or {}).get(slug)
                if hit is not None and hit[0] == (getattr(idx, "gen", id(idx)), None if more is None else getattr(clip, "gen", id(clip))):
                    keep(slug, z, sig, hit[1])                             # scored a moment ago, for a page
                elif (got := self._cx_from_file(slug, idx, clip)) is not None:
                    keep(slug, z, sig, got[0])
                else:
                    whole.append((slug, z, sig))
            for i in range(0, len(whole), AT_ONCE):
                part = whole[i:i + AT_ONCE]
                probes = [(z["w"].astype(np.float32), float(z["b"]), self._cx_more(s)) for s, z, _ in part]
                for (slug, z, sig), p in zip(part, self._cx_score_all(idx, clip, probes)):
                    keep(slug, z, sig, p)
        except OSError:                                               # no room on the disk: scored as they're asked for
            pass
        return n

    def _cx_says(self, slug: str, items: list, seen: dict | None = None) -> np.ndarray:
        """P(concept) for a few (key, time) frames, without reading the library. `seen`: the
        text-search model's view of each, when that's been looked up already."""
        idx, out = self.index(self._model_name()), []
        probe, more = self._cx_probe(slug), self._cx_more(slug)
        D = [None] * len(items) if more is None else self._cx_clip_vectors(self._cx_clip_name(), items) if seen is None else [seen.get(tuple(x)) for x in items]
        for (key, t), d in zip(items, D):
            v = idx.vector_at(key, t)
            if v is not None and probe is not None:
                out.append(v @ probe[0] + probe[1] if d is None else v @ more["ws"] + d @ more["wd"] + more["b"])
        return _sigmoid(np.asarray(out, dtype=np.float32))

    def concept_scene_scores(self, name_or_slug: str) -> dict[str, float]:
        """scene_id → how strongly the scene shows the concept (mean of its top 10%
        frames), for the scenes on its side: a scene that's missing is unknown, not a no."""
        if (name_or_slug or "").split(":", 1)[0] in ("sound", "motion"):
            return self.sense_concept_scene_scores(name_or_slug)
        slug = self._cx_slug_of(name_or_slug)
        vr, vrs = self._cx_is_vr(slug), self._cx_vr_scenes()
        return {s: x for s, x in self._cx_all_scores(slug).items() if (s in vrs) == vr}

    def _cx_all_scores(self, slug: str) -> dict[str, float]:
        probs = self._cx_frame_probs(slug)
        if probs is None:
            return {}
        if not self._cx_final(slug) and hasattr(self, "_hl_disk"):      # its other half isn't loaded: the scores kept from when it was
            kept = self._hl_disk()["concepts"].get(slug)
            if kept and self._cx_more(slug) is not None:
                return kept["scores"]
        from ..frame_scores import top_of

        idx = self.index(self._model_name())
        cache = self.__dict__.setdefault("_cx_cache", {})
        hit = cache.get(slug)
        if hit and hit[1] is probs and hit[2] is not None:
            return hit[2]
        out = {}
        for key, (a, b) in idx._key_rows.items():
            sid = (idx.key_meta.get(key) or {}).get("scene_id")
            if sid is None or b <= a:
                continue
            out[str(sid)] = round(top_of(probs[a:b]), 4)
        with self._cx_lock():
            if hit and hit[1] is probs and cache.get(slug) is hit:
                cache[slug] = (hit[0], hit[1], out)
        return out

    def concept_search(self, name_or_slug: str, top_k: int | None = 60, per_scene: int | None = 3):
        """The moments that show the concept, strongest first (see `concept_found`)."""
        return self.concept_found(name_or_slug, top_k=top_k, per_scene=per_scene)[0]

    def concept_found(self, name_or_slug: str, top_k: int | None = None, per_scene: int | None = 3,
                      min_score: float = 0.0, start: int = 0, weakest: bool = False, skip=(), closer: str = "") -> tuple[list, dict]:
        """(moments, {"moments", "scenes"}): the frames more likely than not to show the concept,
        from every scene that has one. At most `per_scene` a scene (None: every frame), its strongest
        and apart from each other. When `top_k` cuts, every scene's best goes before anyone's second;
        `start` (whole `top_k`s of them) goes on from there. `weakest`: the scenes it's least sure of that
        still count, by their strongest moment, without those you've answered on or `skip`.
        The counts are from before that cut. What the second look set aside (`closer.py`) is left out
        and counted; `closer`: "no" leaves it in, "only" lists just those."""
        from ..search import Hit
        from .closer import PER

        slug = self._cx_slug_of(name_or_slug)
        p = self._cx_frame_probs(slug)
        if p is None:
            raise LookupError("teach this concept first — mark a few yes and no")
        idx = self.index(self._model_name())
        raw, usable, strict, secs = p, self._cx_usable(slug, idx), self._cx_strict(slug), self._cx_secs(slug)
        aside = np.zeros(0, np.int64) if weakest or closer == "no" else self._cl_rows(idx, self._cl_aside(slug))
        if closer == "only":
            rows = aside[usable[aside]]
            rows = rows[np.argsort(-p[rows], kind="stable")]
            return ([Hit(scene_id=idx.scene_ids[i], key=idx.keys[i], time=float(idx.times[i]), score=float(p[i])) for i in rows.tolist()],
                    {"moments": len(rows), "scenes": len({idx.keys[i] for i in rows.tolist()}), **({} if len(rows) else {"why": "Nothing is set aside now."})})
        at, rows = self._cx_eased(slug, idx, raw, usable, strict, secs)
        p = shown(raw, at)
        eased = strict - at if len(rows) else 0
        if min_score > 0.5:
            rows = rows[p[rows] >= min_score]
        if not len(rows):
            return [], {"moments": 0, "scenes": 0, "why": self._cx_why_none(slug, idx, raw, usable, min_score, secs)}
        if weakest:
            rows = self._cx_apart(idx, rows, p, 1)[0]
            done, skip = {x.key for x in self._cx_store().for_profile(slug)} | {k for k, _ in self._cx_unclear().get(slug) or ()}, {str(s) for s in skip}
            rows = np.array([i for i in rows.tolist() if idx.keys[i] not in done], np.int64)
            left = len(rows)
            rows = np.array([i for i in rows.tolist() if str(idx.scene_ids[i]) not in skip], np.int64)
            more = max(0, len(rows) - (top_k or len(rows)))
            rows = rows[np.argsort(p[rows], kind="stable")][:top_k]
            return ([Hit(scene_id=idx.scene_ids[i], key=idx.keys[i], time=float(idx.times[i]), score=float(p[i])) for i in rows.tolist()],
                    {"moments": left, "scenes": left, "more": more, **({"eased": eased} if eased else {}),
                     **({} if len(rows) else {"why": "That's all of them: you've been through every scene that counts."})})
        gone, pick = 0, lambda rows, n: self._cx_apart(idx, rows, p, n)[:2] if n is not None else (rows, np.zeros(len(rows), np.int32))  # noqa: E731
        if not len(aside):
            n_scenes = len(self._cx_scenes_of(idx, rows))
            rows, turn = pick(rows, per_scene)
        else:                                                 # nothing takes the place of what was set aside: it hasn't been looked at
            gone = int(np.isin(pick(rows, per_scene)[0], aside).sum())
            had, turn = pick(rows, None if per_scene is None else max(per_scene, PER))
            rows = self._cx_rows(slug, idx, raw, usable, at, secs, aside)
            rows = rows[p[rows] >= min_score] if min_score > 0.5 else rows
            scenes, stay = self._cx_scenes_of(idx, rows), np.isin(had, rows)
            n_scenes, had, turn = len(scenes), had[stay], turn[stay]
            left = rows[~np.isin(np.searchsorted(self._cx_places(idx)["a"], rows, "right") - 1, self._cx_scenes_of(idx, had))]
            if len(left):                                     # (a scene that has it is always listed)
                more, t2 = pick(left, per_scene)
                had, turn = np.concatenate([had, more]), np.concatenate([turn, t2])
            if per_scene is not None and len(had):            # the first few of each scene that are left
                at_ = np.searchsorted(self._cx_places(idx)["a"], had, "right")
                o = np.lexsort((turn, at_))
                new = np.r_[True, np.diff(at_[o]) > 0]
                nth = np.arange(len(o)) - np.maximum.accumulate(np.where(new, np.arange(len(o)), 0))
                o, turn = o[nth < per_scene], nth[nth < per_scene].astype(np.int32)
                had = had[o]
            rows = had
        found = {"moments": len(rows), "scenes": n_scenes, **({"eased": eased} if eased else {}), **({"aside": gone} if gone else {})}
        if not len(rows):
            return [], {**found, "why": "The second look set all of its finds aside."}
        if top_k is not None and len(rows) > top_k:
            rows = rows[np.lexsort((-p[rows], turn))[start:start + top_k]]
        elif start:
            rows = rows[:0]
        rows = rows[np.argsort(-p[rows], kind="stable")]
        return [Hit(scene_id=idx.scene_ids[i], key=idx.keys[i], time=float(idx.times[i]), score=float(p[i])) for i in rows.tolist()], found

    def find_by_picks(self, yes: list, no: list, top_k: int = 1000, per_scene: int = 3) -> list:
        """Moments like the ones you picked and unlike the ones you didn't, from scenes you haven't
        answered: learned on the spot from [(key, t), …], and forgotten again. On the side (flat or VR)
        of the first yes. Measured: 73% of the next page is right, against 60% for the first frame alone."""
        from sklearn.linear_model import LogisticRegression

        from ..search import Hit

        idx = self.index(self._model_name())
        got = [[v for k, t in side if (v := idx.vector_at(str(k), float(t))) is not None] for side in (yes, no)]
        if not got[0]:
            raise LookupError("Peaks hasn't looked at those frames yet")
        first = next(k for k, t in yes if str(k) in idx._key_rows)
        side = self._cx_side(idx, str((idx.key_meta.get(str(first)) or {}).get("scene_id")) in self._cx_vr_scenes())
        ok = side.copy()
        hidden = {idx.sid_key.get(str(s)) for s in self.hidden_scene_ids()}
        for k in {str(k) for k, _ in [*yes, *no]} | hidden:
            if k in idx._key_rows:
                a, b = idx._key_rows[k]
                ok[a:b] = False
        rows = np.flatnonzero(ok)
        if not len(rows):
            return []
        usual = idx.take(np.sort(np.random.default_rng(0).choice(rows, min(200, len(rows)), replace=False)))    # what's ordinary, so it knows what stands out
        X = np.stack([*got[0], *got[1], *usual]).astype(np.float32)
        n, m = len(got[0]), len(got[1])
        w = np.r_[np.full(n, 1 / n), np.full(m, 0.5 / max(1, m)), np.full(len(usual), (0.5 if m else 1.0) / len(usual))]
        clf = LogisticRegression(C=30, max_iter=1000).fit(X, np.r_[np.ones(n), np.zeros(m + len(usual))], sample_weight=2 * w)
        p = _sigmoid(idx.dot(clf.coef_[0].astype(np.float32)) + float(clf.intercept_[0])).astype(np.float32)
        most = min(len(rows), max(20000, top_k * 40))
        rows = np.sort(rows[np.argpartition(-p[rows], most - 1)[:most]])
        if per_scene:
            rows = self._cx_apart(idx, rows, p, per_scene)[0]
        rows = rows[np.argsort(-p[rows], kind="stable")][:top_k]
        return [Hit(scene_id=idx.scene_ids[i], key=idx.keys[i], time=float(idx.times[i]), score=float(p[i])) for i in rows.tolist()]

    def _cx_eased(self, slug: str, idx, raw: np.ndarray, usable: np.ndarray, strict: int, secs: int) -> tuple[int, np.ndarray]:
        """(how strict its page is, what counts then): so strict that nothing is left, the strictest that shows something."""
        for at in range(strict, min(strict, 0) - 1, -1):
            rows = self._cx_rows(slug, idx, raw, usable, at, secs)
            if len(rows):
                break
        return at, rows

    def find_within(self, key: str, t: float, slug: str = "", performer: str = "", order: str = "spread",
                    start: int = 0, page: int = 300) -> tuple[list, dict]:
        """(frames, {"moments", "more", …}) to look through from one frame on: its own scene's, or with
        `performer` (an id) those from their other scenes on the same side. Scored for the concept `slug` as on
        its page, or else by how alike they are to that frame. Nothing is left out for a low score or an answer.
        A scene's come by `order`: "spread" from start to end, "best" (the strongest, apart from each other), "all"."""
        from ..search import Hit

        idx = self.index(self._model_name())
        if str(key) not in idx._key_rows or idx._key_rows[str(key)][0] >= idx._key_rows[str(key)][1]:
            raise LookupError("Peaks hasn't looked at this scene yet")
        a, b = idx._key_rows[str(key)]
        sid, vrs = str((idx.key_meta.get(str(key)) or {}).get("scene_id")), self._cx_vr_scenes()
        me, vr, hidden = a + int(np.argmin(np.abs(np.asarray(idx.times[a:b]) - float(t)))), sid in vrs, self.hidden_scene_ids()
        if performer:
            want, gone = str(performer), self._excluded_performers()
            of = {str(x["scene_id"]) for x in self._catalogue_all()
                  if any(str(i) == want and n.strip().lower() not in gone for i, n in zip(x.get("performer_ids") or [], x.get("performers") or []))}
            spans = [idx._key_rows[k] for s in of - {sid} - hidden if (s in vrs) == vr and (k := idx.sid_key.get(s)) in idx._key_rows]
        else:
            spans = [] if sid in hidden else [(a, b)]
        spans = sorted((x, y) for x, y in spans if y > x)
        if not spans:
            return [], {"moments": 0, "more": 0, "why": f"Peaks has no other {'VR' if vr else 'flat'} scenes of this performer to look through."
                        if performer else "This scene is marked for deletion."}
        rows = np.concatenate([np.arange(x, y) for x, y in spans])
        raw = self._cx_frame_probs(slug) if slug and self._cx_is_vr(slug) == vr else None
        if raw is not None:
            at = self._cx_eased(slug, idx, raw, self._cx_usable(slug, idx), self._cx_strict(slug), self._cx_secs(slug))[0]
            got = shown(raw[rows], at)
        else:
            v = idx.vector_at(str(key), float(t))
            got = np.clip(np.concatenate([idx.rows(x, y) @ v for x, y in spans]), 0, 1)
        p = np.zeros(idx.size, np.float32)
        p[rows] = got
        if performer or order == "best":
            rows = self._cx_apart(idx, rows, p, 3 if performer else 60)[0]
            rows = rows[np.argsort(-p[rows], kind="stable")]
        elif order != "all":
            rows = np.union1d(np.linspace(a, b - 1, min(120, b - a)).round().astype(np.int64), [me])
        n, rows = len(rows), rows[start:start + page]
        return ([Hit(scene_id=idx.scene_ids[i], key=idx.keys[i], time=float(idx.times[i]), score=float(p[i])) for i in rows.tolist()],
                {"moments": n, "more": max(0, n - start - len(rows)), "by": slug if raw is not None else "", "at": round(float(idx.times[me]), 2)})

    def find_said(self, items: list[dict], slug: str = "") -> list[dict]:
        """For results you can answer on: which side each is from, and what you said already for this concept."""
        vrs = self._cx_vr_scenes()
        said = {(x.key, round(float(x.time), 2)): int(x.label) for x in self._cx_store().for_profile(slug)} if slug else {}
        for it in items:
            it["side"], it["said"] = "vr" if str(it["scene_id"]) in vrs else "flat", said.get((it["key"], it["time"]))
        return items

    def _cx_why_none(self, slug: str, idx, p: np.ndarray, usable: np.ndarray, min_score: float, secs: int = 0) -> str:
        """Why a concept has nothing to show, in one plain sentence."""
        if min_score <= 0.5 and (usable & (p > 0.5)).any():
            return (f"Peaks sees it, but nowhere for {secs} seconds. Pick a shorter time, or “More, looser”." if secs else
                    "Peaks sees it only in single frames it isn't very sure of. A few more Yes marks should do it.")
        if (usable & (p > 0.5)).any():
            return f"Nothing is as sure as the {min_score:.0%} you asked for."
        n, vr = int((p > 0.5).sum()), self._cx_is_vr(slug)
        if not self._cx_side(idx, vr).any():
            return f"Peaks doesn't know of any {'VR' if vr else 'flat'} scenes right now, and this is a {'VR' if vr else 'flat'} concept."
        if n:
            return (f"{n:,} moments match, but all of them are {'flat' if vr else 'VR'} scenes (this is a {'VR' if vr else 'flat'} concept), "
                    "frames you marked No, or scenes marked for deletion.")
        return f"The closest moment is {float(p.max()) if len(p) else 0:.0%} sure, and it takes more than 50%. A few more Yes marks should do it."

    @staticmethod
    def _cx_apart(idx, rows: np.ndarray, score: np.ndarray, per: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of these frames, up to `per` a scene: its strongest, then the next strongest that isn't
        beside it, … → (frames, which pick of its scene each is, its scene's place in the index)."""
        if not len(rows):
            return rows, np.zeros(0, np.int32), np.zeros(0, np.int64)
        spans = np.array(sorted(idx._key_rows.values()), np.int64)
        times = np.asarray(idx.times, np.float32)
        last = np.minimum(np.maximum(spans[:, 1] - 1, spans[:, 0]), len(times) - 1)
        gap = np.clip((times[last] - times[np.minimum(spans[:, 0], len(times) - 1)]) / (4 * max(1, per)), 10.0, 120.0)
        scene = np.searchsorted(spans[:, 0], rows, "right") - 1
        o = np.lexsort((-score[rows], scene))                   # scene by scene, strongest first
        left, sc, out = rows[o], scene[o], []
        for k in range(per):
            first = np.ones(len(left), bool)
            first[1:] = sc[1:] != sc[:-1]
            out.append((left[first], np.full(int(first.sum()), k, np.int32), sc[first]))
            near = times[left[first]][np.cumsum(first) - 1]
            keep = np.abs(times[left] - near) >= gap[sc]
            left, sc = left[keep], sc[keep]
            if not len(left):
                break
        return tuple(np.concatenate(x) for x in zip(*out))

    def concept_board(self, slug: str, top_k: int = 20000, per_scene: int = 3, min_score: float = 0.0):
        """A megaboard's worth of moments for one of your concepts — visual (the
        strongest frames, up to `per_scene` a scene) or a named sound / motion
        concept (its best clip a scene). Returns (concept, hits, how many there are)."""
        c = next((x for x in self.concepts() if x["slug"] == slug), None)
        if c is None:
            raise LookupError(f"no concept “{slug}”")
        if not c.get("trained"):
            raise LookupError(f"teach “{c['name']}” first — mark a few yes and no")
        if c.get("kind", "visual") == "visual":
            return c, *self.concept_found(slug, top_k=top_k, per_scene=per_scene if per_scene > 0 else None, min_score=min_score)
        else:
            hits = self.sense_concept_search(slug, top_k=top_k)
        if min_score > 0:
            hits = [h for h in hits if h.score >= min_score]
        return c, hits, {"moments": len(hits), "scenes": len({h.scene_id for h in hits})}

    def trained_concepts(self, vr: bool | None = None) -> list[tuple[str, str]]:
        """[(slug, name)] of concepts with a probe for the active model; `vr`: one side's. The ones you
        turned off too: `_cx_in_use` leaves those out."""
        return [(c["slug"], c["name"]) for c in self._visual_concepts()
                if vr in (None, c["vr"]) and self._cx_probe(c["slug"]) is not None]
