"""Highlights: your Légendaire / Exceptionnelle flat scenes in the big player,
and pivots from what's on screen that stay inside them. Read-only."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")

from fakestash import FakeStash  # noqa: E402

LEG, EXC, OLD = (100, 18), (100, 17), (100, 16)


def _sc(grade, who, studio="Vixen", tags=(), path=None):
    r, o = grade if grade else (None, 0)
    return {"rating100": r, "o_counter": o, "studio": studio, "tags": list(tags), "width": 3840, "height": 2160,
            "performers": [n for _, n in who], "performers_detail": [{"id": i, "name": n} for i, n in who],
            **({"path": path} if path else {})}


@pytest.fixture
def stash():
    jane, ava, mia = ("p1", "Jane"), ("p2", "Ava"), ("p3", "Mia")
    return FakeStash({
        "1": _sc(LEG, [jane], tags=["Blowjob", "Outdoor"]),
        "2": _sc(EXC, [jane, ava], studio="Tushy", tags=["Outdoor"]),
        "3": _sc(EXC, [ava], tags=["Blowjob"]),
        "4": _sc(OLD, [jane]),                                   # an unusual O-count: never in
        "5": _sc(None, [jane]),                                  # unreviewed: never in
        "6": _sc(LEG, [jane], tags=["Virtual Reality"]),          # VR: never in
        "7": _sc(LEG, [mia], studio="Blacked"),
    })


@pytest.fixture
def svc(tmp_path, stash, monkeypatch):
    import peaks.web.service as svc_mod
    from peaks.config import Config

    cfg = Config()
    cfg.embedding.cache_dir = str(tmp_path / "cache")
    cfg.modeling.dir = str(tmp_path / "models")
    cfg.modeling.labels_path = str(tmp_path / "labels.json")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    return svc_mod.Service(cfg)


def _ids(d):
    return [x["scene_id"] for x in d["items"]]


def test_the_pool_is_top_graded_flat_scenes_only(svc):
    assert sorted(_ids(svc.highlights())) == ["1", "2", "3", "7"]
    assert sorted(_ids(svc.highlights(tiers="legendaire"))) == ["1", "7"]
    assert sorted(_ids(svc.highlights(tiers="exceptionnelle"))) == ["2", "3"]
    assert _ids(svc.highlights(tiers="merveilleuse")) == []
    assert sorted(_ids(svc.highlights(tiers="rejected"))) == ["1", "2", "3", "7"]       # not a choice: all of them
    svc.grade_scene("1", "merveilleuse")
    assert _ids(svc.highlights(tiers="merveilleuse")) == ["1"] and _ids(svc.highlights(tiers="legendaire")) == ["7"]
    assert sorted(_ids(svc.highlights())) == ["1", "2", "3", "7"]
    it = svc.highlights()["items"][0]
    assert it["stream"] and "moments" in it and it["hl_start"] is None


def test_filter_pivots_stay_in_the_pool(svc):
    assert sorted(_ids(svc.highlights_pivot("performer", "p1"))) == ["1", "2"]          # not 4, 5 or 6
    assert _ids(svc.highlights_pivot("performer", "p1", scene_id="1")) == ["2"]          # not the one on screen
    assert _ids(svc.highlights_pivot("performer", "p1", tiers="legendaire")) == ["1"]
    assert _ids(svc.highlights_pivot("studio", "Tushy")) == ["2"]
    assert sorted(_ids(svc.highlights_pivot("tag", "Blowjob"))) == ["1", "3"]
    with pytest.raises(ValueError):
        svc.highlights_pivot("nonsense")


def _index(svc, monkeypatch):
    from peaks.search import SearchIndex

    rng = np.random.default_rng(0)
    sids, F, D = ["1", "2", "3", "7"], 20, 16
    m = rng.standard_normal((len(sids) * F, D)).astype(np.float32)
    m[2 * F + 11] = m[0 * F + 5] + 0.01 * rng.standard_normal(D)           # scene 3 at 22 s ≈ scene 1 at 10 s
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    idx = SearchIndex(None, "m")
    idx.matrix, idx.times = m, np.tile(np.arange(F, dtype=np.float32) * 2.0, len(sids))
    idx.keys = [f"k{s}" for s in sids for _ in range(F)]
    idx.scene_ids = [s for s in sids for _ in range(F)]
    idx._key_rows = {f"k{s}": (i * F, (i + 1) * F) for i, s in enumerate(sids)}
    idx.key_meta = {f"k{s}": {"scene_id": s} for s in sids}
    svc._index = {svc._model_name(): idx}
    monkeypatch.setattr(type(svc), "index", lambda self, model=None: idx)
    return idx


def test_this_moment_starts_each_scene_at_its_closest_moment(svc, monkeypatch):
    _index(svc, monkeypatch)
    d = svc.highlights_pivot("moment", scene_id="1", t=10.0)
    assert _ids(d)[0] == "3" and "1" not in _ids(d)
    assert d["items"][0]["hl_start"] == 22.0


def test_a_pivot_never_loads_the_index(svc):
    svc._index = {}                                                    # nothing in memory
    with pytest.raises(LookupError):
        svc.highlights_pivot("moment", scene_id="1", t=10.0)
    with pytest.raises(LookupError):
        svc.highlights_pivot("look", scene_id="1")
    chips = svc.highlights_facets("1")["chips"]
    assert not [c for c in chips if c["kind"] in ("moment", "look", "body")]


def test_facets_offer_only_pivots_that_give_something(svc, monkeypatch):
    _index(svc, monkeypatch)
    chips = {(c["kind"], c["value"]): c for c in svc.highlights_facets("1")["chips"]}
    assert chips[("performer", "p1")]["n"] == 1                           # scene 2 (not itself, not 4/5/6)
    assert ("studio", "Vixen") in chips and chips[("studio", "Vixen")]["n"] == 1   # scene 3
    assert chips[("tag", "Blowjob")]["n"] == 1 and chips[("tag", "Outdoor")]["n"] == 1
    assert ("moment", None) in chips
    assert chips[("performer", "p1")]["side"] == "left" and chips[("performer", "p1")]["thumb"] == "/api/performer/p1/photo"
    assert chips[("tag", "Blowjob")]["thumb"] == "/api/scene/3/cover"                      # where the pivot leads
    assert chips[("moment", None)]["side"] == "right" and chips[("moment", None)]["thumb"].startswith("/api/frame?key=k1")
    m = chips[("moment", None)]
    assert m["frame_key"] == "k1" and m["t0"] == 0.0 and m["step"] == 2.0     # the page snaps the playhead to these
    assert not any(k == "performer" and v == "p3" for k, v in chips)
    solo = {c["kind"] for c in svc.highlights_facets("7")["chips"]}
    assert "performer" not in solo and "studio" not in solo               # nothing else of hers / Blacked


def test_the_routes(svc, monkeypatch):
    from test_ingest import _api

    c = _api(svc, monkeypatch)
    assert sorted(_ids(c.get("/api/highlights", params={"tiers": "legendaire"}).json())) == ["1", "7"]
    assert c.get("/api/highlights/pivot", params={"kind": "studio", "value": "Tushy"}).json()["total"] == 1
    assert c.get("/api/highlights/pivot", params={"kind": "moment", "scene_id": "1", "t": 3}).status_code == 409
    assert c.get("/api/highlights/pivot", params={"kind": "bogus"}).status_code == 400
    assert c.get("/api/highlights/facets", params={"scene_id": "999"}).status_code == 404


def test_a_tag_on_most_of_the_pool_isnt_offered(svc, stash):
    for sid in ("2", "3", "7"):
        stash.s[sid]["tags"] = ["HD"]
    stash.s["1"]["tags"] = ["HD", "Outdoor"]
    stash.s["2"]["tags"] = ["HD", "Outdoor"]
    svc._catalogue_all(refresh=True)
    tags = [c["value"] for c in svc.highlights_facets("1")["chips"] if c["kind"] == "tag"]
    assert tags == ["Outdoor"]                                                            # HD is on all of them


def test_a_big_pool_isnt_cut_to_a_few_hundred(svc, stash):
    for i in range(100, 500):
        stash.s[str(i)] = {**_sc(EXC, [("p9", "Zoe")]), "rating100": 100, "o_counter": 17,
                           "tag_ids": [], "organized": False, "fingerprint": f"fp{i}"}
    svc._catalogue_all(refresh=True)
    d = svc.highlights()
    assert d["total"] == 404 and len(d["items"]) == 404
    full = [x for x in d["items"] if not x.get("stub")]
    assert len(full) == 200 and all("title" in x and x["stream"] for x in full)   # details for the first ones
    rest = [x["scene_id"] for x in d["items"] if x.get("stub")]
    got = svc.highlights_details(rest[:150])["items"]
    assert [x["scene_id"] for x in got] == rest[:150] and all(x["stream"] for x in got)   # the next batch


def test_quick_pivots_come_at_once_and_slow_ones_wait_for_the_warm(svc, monkeypatch):
    _index(svc, monkeypatch)
    scores = {"1": 0.95, "2": 0.9, "3": 0.2, "7": 0.1}
    calls = []
    monkeypatch.setattr(type(svc), "trained_concepts", lambda self, vr=None: [("heels", "Heels")])
    monkeypatch.setattr(type(svc), "sense_concepts", lambda self, sense=None: [])
    monkeypatch.setattr(type(svc), "_hl_concept_sig", lambda self, slug: "sig1")
    monkeypatch.setattr(type(svc), "concept_scene_scores", lambda self, slug: calls.append(slug) or scores)
    monkeypatch.setattr(type(svc), "concept_scenes", lambda self, slug: {"1", "2"})
    quick = svc.highlights_facets("1", part="quick")
    assert {c["kind"] for c in quick["chips"]} >= {"performer", "moment"} and not calls       # nothing slow asked
    monkeypatch.setattr(type(svc), "highlights_warm", lambda self, wait=False: {"started": True})
    slow = svc.highlights_facets("1", part="slow")
    assert slow["pending"] and slow["chips"] == []                                          # not worked out yet
    from peaks.web.highlights import HighlightsMixin
    monkeypatch.setattr(type(svc), "highlights_warm", HighlightsMixin.highlights_warm)     # the real warm
    svc.highlights_warm(wait=True)
    assert calls == ["heels"]
    slow = svc.highlights_facets("1", part="slow")
    assert not slow["pending"] and [c["value"] for c in slow["chips"]] == ["heels"]


def test_worked_out_pivots_are_kept_on_disk_for_the_next_start(svc, monkeypatch, tmp_path):
    import peaks.web.service as svc_mod

    _index(svc, monkeypatch)
    monkeypatch.setattr(type(svc), "trained_concepts", lambda self, vr=None: [("heels", "Heels")])
    monkeypatch.setattr(type(svc), "sense_concepts", lambda self, sense=None: [])
    monkeypatch.setattr(type(svc), "_hl_concept_sig", lambda self, slug: "sig1")
    monkeypatch.setattr(type(svc), "concept_scene_scores", lambda self, slug: {"1": 0.95, "2": 0.9})
    svc.highlights_facets("1", part="quick")
    svc.highlights_warm(wait=True)                                       # concepts saved, quick lists flushed
    fresh = svc_mod.Service(svc.cfg)                                     # a restart
    monkeypatch.setattr(type(svc), "concept_scene_scores", lambda self, slug: (_ for _ in ()).throw(AssertionError("recomputed")))
    assert fresh._hl_concept_scores("heels") == {"1": 0.95, "2": 0.9}
    assert any(k.endswith(":1") for k in fresh._hl_disk()["facets"])


def test_her_best_moments_play_one_after_another(svc, monkeypatch):
    from peaks.search import Hit

    _index(svc, monkeypatch)
    monkeypatch.setattr(type(svc), "performer_best", lambda self, **kw: {"performer": "Jane", "hits": [
        Hit(scene_id="2", key="k2", time=30.0, score=0.9), Hit(scene_id="1", key="k1", time=12.0, score=0.8),
        Hit(scene_id="2", key="k2", time=4.0, score=0.7), Hit(scene_id="5", key="k5", time=1.0, score=0.6)]})
    d = svc.highlights_pivot("her_best", "p1")
    assert [(x["scene_id"], x["hl_start"]) for x in d["items"]] == [("2", 30.0), ("1", 12.0), ("2", 4.0)]  # 5: not a highlight
    svc._index = {}
    with pytest.raises(LookupError):
        svc.highlights_pivot("her_best", "p1")


def test_the_list_is_dealt_afresh_but_still_favours_your_best(svc, stash):
    for i in range(100, 160):
        stash.s[str(i)] = {**_sc(EXC, [("p9", "Zoe")]), "tag_ids": [], "organized": False, "fingerprint": f"fp{i}"}
    svc._catalogue_all(refresh=True)
    best = _ids(svc.highlights(order="best"))
    assert best == _ids(svc.highlights(order="best"))                         # "Best first": always the same
    deals = [_ids(svc.highlights(seed=s)) for s in range(30)]                  # the default: mixed
    assert len({tuple(d[:5]) for d in deals}) > 20                             # a different start almost every time
    top, bottom = set(best[:16]), set(best[-16:])
    firsts = [x for d in deals for x in d[:8]]
    assert sum(x in top for x in firsts) > sum(x in bottom for x in firsts)    # …and your best come up early more often
    assert sorted(_ids(svc.highlights(order="random", seed=1))) == sorted(best)


def test_the_quick_search_finds_the_same_moments_and_is_kept_for_the_next_start(svc, monkeypatch):
    import peaks.web.service as svc_mod

    _index(svc, monkeypatch)
    exact = svc.highlights_pivot("moment", scene_id="1", t=10.0)        # before the sketch exists
    built = svc._hl_sketch_build(svc._model_name(), wait=True)
    assert built is not None
    fast = svc.highlights_pivot("moment", scene_id="1", t=10.0)
    assert [(x["scene_id"], x["hl_start"]) for x in fast["items"]][:1] == [(x["scene_id"], x["hl_start"]) for x in exact["items"]][:1]
    assert fast["items"][0]["scene_id"] == "3" and fast["items"][0]["hl_start"] == 22.0

    fresh = svc_mod.Service(svc.cfg)                                     # a restart
    fresh._index = dict(svc._index)
    monkeypatch.setattr(type(fresh), "_hl_sketch_build", lambda self, m, wait=False: (_ for _ in ()).throw(AssertionError("rebuilt")))
    assert fresh._hl_sketch(fresh._model_name()) is not None             # loaded from disk


def test_sketch_matches_the_exact_search_on_a_bigger_index():
    from peaks.search import SearchIndex
    from peaks.sketch import Sketch

    rng = np.random.default_rng(2)
    S, F, D = 60, 200, 64
    base = rng.standard_normal((S, 4, D)).astype(np.float32)
    m = base[:, np.repeat(np.arange(4), F // 4)].reshape(S * F, D) + 0.5 * rng.standard_normal((S * F, D)).astype(np.float32)
    q = rng.standard_normal(D).astype(np.float32); q /= np.linalg.norm(q)
    for k in range(20):                                                   # 20 scenes with a look-alike stretch
        a = (k + 5) * F + 40 + 5 * k
        m[a:a + 6] = q + (0.03 + 0.005 * k) * rng.standard_normal((6, D)).astype(np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    idx = SearchIndex(None, "m")
    idx.matrix, idx.times = m, np.tile(np.arange(F, dtype=np.float32) * 2.0, S)
    idx._key_rows = {f"k{i}": (i * F, (i + 1) * F) for i in range(S)}
    idx.key_meta = {f"k{i}": {"scene_id": str(i)} for i in range(S)}
    sk = Sketch.build(idx, "s", dim=32)
    got = sk.best_per_scene(idx, q, [str(i) for i in range(S)], top=20)
    exact = []
    for i in range(S):
        sc = m[i * F:(i + 1) * F] @ q
        exact.append((str(i), float(sc.max()), float(idx.times[i * F + int(sc.argmax())])))
    exact.sort(key=lambda x: -x[1])
    assert [g[0] for g in got] == [e[0] for e in exact[:20]]
    assert all(abs(g[2] - e[2]) < 1e-6 for g, e in zip(got, exact[:20]))


def test_radio_is_a_highlights_list_of_your_taste_starting_at_the_matching_moment(svc, monkeypatch):
    """Radio lives in Highlights: your taste across the library (graded or not, flat only),
    each scene starting where it matched, never what's already played."""
    from peaks.search import Hit

    _index(svc, monkeypatch)
    asked = {}

    def rec(self, top_k=60, exclude=None, shuffle=None, profile=None, **kw):
        asked.update(exclude=set(exclude or ()), shuffle=shuffle)
        hits = [Hit("5", "k5", 14.0, .9), Hit("6", "k6", 3.0, .8), Hit("1", "k1", 8.0, .7), Hit("1", "k1", 30.0, .6),
                Hit("2", "k2", 40.0, .5)]
        return {"hits": [h for h in hits if h.scene_id not in (exclude or ())], "sources": 3}
    monkeypatch.setattr(type(svc), "recommend", rec)
    d = svc.highlights_radio(exclude=["2"])
    assert _ids(d) == ["5", "1"]                     # unreviewed 5 is in; VR 6 isn't; 1 once; 2 already played
    assert [x["hl_start"] for x in d["items"]] == [14.0, 8.0] and d["source"] == "radio"
    assert asked == {"exclude": {"2"}, "shuffle": True}
    assert all(x["stream"] for x in d["items"])


def test_radio_never_loads_the_index(svc, monkeypatch):
    svc._index = {}
    monkeypatch.setattr(type(svc), "recommend", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded")))
    d = svc.highlights_radio()
    assert d["items"] == [] and "loading" in d["note"]


def test_a_concept_pivot_opens_where_the_concept_is(svc, monkeypatch):
    idx = _index(svc, monkeypatch)
    w = idx.matrix[2 * 20 + 11]                                          # scene 3 at 22 s is the concept
    monkeypatch.setattr(type(svc), "_cx_probe", lambda self, slug: (w, 0.0))
    monkeypatch.setattr(type(svc), "_hl_concept_scores", lambda self, slug, compute=False: {"3": 0.9, "7": 0.8, "5": 0.95})
    monkeypatch.setattr(type(svc), "concept_scenes", lambda self, slug: {"3", "7"})      # (5: a high score, but it doesn't have it)
    d = svc.highlights_pivot("concept", "heels", scene_id="1")
    assert _ids(d) == ["3", "7"] and d["items"][0]["hl_start"] == 22.0
