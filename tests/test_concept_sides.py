"""Flat and VR concepts stay apart: what's offered, learned, scored and found (peaks.web.concepts)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from fakestash import FakeStash  # noqa: E402
from test_highlights import EXC, LEG, _sc  # noqa: E402

LOOKS, D, F, N = 4, 32, 40, 30


@pytest.fixture
def svc(tmp_path, monkeypatch):
    """30 flat scenes and 30 VR ones; each quarter of a scene is one of four looks,
    and VR frames are shifted: the same look isn't in the same place."""
    import peaks.web.service as svc_mod
    from peaks.config import Config
    from peaks.search import SearchIndex

    sc = {f"f{i}": _sc(LEG if i % 2 else EXC, [(f"p{i}", f"N{i}")], studio=f"S{i % 9}") for i in range(N)}
    sc.update({f"v{i}": _sc(LEG if i % 2 else EXC, [(f"q{i}", f"M{i}")], studio=f"T{i % 9}", tags=["Virtual Reality"]) for i in range(N)})
    stash = FakeStash(sc)
    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "cache"), str(tmp_path / "models")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    s = svc_mod.Service(cfg)
    rng = np.random.default_rng(1)
    look, warp = rng.standard_normal((LOOKS, D)) * 1.5, rng.standard_normal(D) * 1.5
    sids = list(sc)
    m = np.concatenate([look[np.arange(F) * LOOKS // F] + warp * x.startswith("v") + 0.45 * rng.standard_normal((F, D)) for x in sids])
    idx = SearchIndex(None, "m")
    idx.matrix, idx.times = (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32), np.tile(np.arange(F, dtype=np.float32) * 2.0, len(sids))
    idx.keys, idx.scene_ids = [f"k{x}" for x in sids for _ in range(F)], [x for x in sids for _ in range(F)]
    idx._key_rows = {f"k{x}": (i * F, (i + 1) * F) for i, x in enumerate(sids)}
    idx.key_meta = {f"k{x}": {"scene_id": x} for x in sids}
    s._index = {s._model_name(): idx}
    monkeypatch.setattr(svc_mod.Service, "index", lambda self, model=None: idx)
    monkeypatch.setattr(svc_mod.Service, "has_clip_index", lambda self: False)
    monkeypatch.setattr("peaks.web.cxgroups.FRAMES_PER_GROUP", 100)
    return s


def look_of(x):
    return int(x["t"] // 2) * LOOKS // F


def _marks(svc, slug, side, look, scenes, label):
    """Marks straight into the file, as they'd been kept before the split."""
    from peaks.labels import LabelStore

    with LabelStore.editing(svc._cx_labels_path()) as s:
        for i in scenes:
            s.add(f"k{side}{i}", (look * F // LOOKS + i % 10) * 2.0, label, slug, scene_id=f"{side}{i}")


def _teach(svc, name, vr, look=1):
    slug = svc.concept_create(name, vr=vr)["slug"]
    side = "v" if vr else "f"
    _marks(svc, slug, side, look, range(6), 1)
    _marks(svc, slug, side, (look + 2) % 4, range(6, 12), 0)
    svc.concept_train(slug)
    return slug


@pytest.mark.parametrize("vr", [False, True])
def test_a_concept_only_ever_meets_its_own_side(svc, vr):
    side = "v" if vr else "f"
    own = lambda xs: xs and all(str(x["scene_id"] if isinstance(x, dict) else x.scene_id).startswith(side) for x in xs)
    slug = svc.concept_create("From above", vr=vr)["slug"]
    assert own(svc.concept_candidates(slug, 12))                      # nothing known yet: varied frames
    _marks(svc, slug, side, 1, range(3), 1)
    assert own(svc.concept_candidates(slug, 12))                      # following the look
    slug = _teach(svc, "From above", vr)
    shown = []
    for _ in range(3):
        fr = svc.concept_candidates(slug, 9, skip=[x["scene_id"] for x in shown])
        assert own(fr)
        shown += fr
    assert 24 <= len(shown) <= 27 and any(x["check"] for x in shown)
    assert set(svc.concept_scene_scores(slug)) == {f"{side}{i}" for i in range(N)}
    assert len(svc.concept_search(slug, top_k=500, per_scene=None)) == 500 and own(svc.concept_search(slug, top_k=500, per_scene=None))
    assert own(svc.concept_random_frames(20, vr=vr)) and len(svc.concept_random_frames(20, vr=vr)) == 20


def test_a_detail_seen_in_every_look_stays_on_its_side_too(svc, monkeypatch):
    slug = _teach(svc, "Red hair", True)
    monkeypatch.setattr(type(svc), "_cx_looks", lambda self, *a: (None, True))
    fr = svc.concept_candidates(slug, 12)
    assert len(fr) == 12 and all(x["scene_id"].startswith("v") for x in fr)


def test_one_name_is_two_concepts(svc):
    a, b = _teach(svc, "From above", False, 1), _teach(svc, "From above", True, 2)
    assert a != b and svc._cx_slug_of(a) == a and svc._cx_slug_of(b) == b and svc._cx_slug_of("From above") == a
    assert [(c["name"], c["vr"]) for c in svc.concepts()] == [("From above", False), ("From above", True)]
    assert svc.trained_concepts(vr=False) == [(a, "From above")] and svc.trained_concepts(vr=True) == [(b, "From above")]
    assert svc.concept_create("From above VR")["slug"] not in (a, b)     # a name that says VR is still its own concept
    top = lambda s: {int(h.time // 2) * LOOKS // F for h in svc.concept_search(s, top_k=20)}
    assert top(a) == {1} and top(b) == {2}
    svc.concept_delete(b)
    assert svc._cx_probe(a) is not None and len(svc._cx_store().for_profile(a)) == 12


def test_marks_from_before_go_to_their_own_side(svc):
    both = svc.concept_create("Both")["slug"]
    _marks(svc, both, "f", 1, range(6), 1)
    _marks(svc, both, "f", 3, range(6, 12), 0)
    _marks(svc, both, "v", 1, range(4), 1)
    _marks(svc, both, "v", 3, range(4, 8), 0)
    only = svc.concept_create("Only VR")["slug"]
    _marks(svc, only, "v", 2, range(5), 1)
    flat = _teach(svc, "Only flat", False)
    for s in (both, only):
        svc.concept_train(s)
    reg = svc._cx_reg()
    for s in (both, flat):
        reg[s].update(checks=[{"key": "kf1", "t": 0.0, "yes": 1, "rank": 1}] * 14, checks_model=svc._cx_eyes_model(reg[s]["report"]), score={"right": 0.9, "scenes": 20})
    svc._cx_save_reg(reg)
    before = {(x.key, x.time, x.label, x.ts) for x in svc._cx_store()}
    old = svc._cx_labels_path().read_bytes()

    assert svc.concepts_split() == 13 and svc.concepts_split() == 0       # once
    svc.concepts_relearn()
    assert {(x.key, x.time, x.label, x.ts) for x in svc._cx_store()} == before       # every mark kept, as it was
    assert all(x.profile.endswith("--vr") == x.scene_id.startswith("v") for x in svc._cx_store())
    c = {(x["name"], x["vr"]): x for x in svc.concepts()}
    assert set(c) == {("Both", False), ("Both", True), ("Only VR", True), ("Only flat", False)}
    assert (c["Both", False]["yes"], c["Both", False]["no"], c["Both", True]["yes"], c["Both", True]["no"]) == (6, 6, 4, 4)
    assert c["Both", False]["trained"] and c["Both", True]["trained"] and not c["Only VR", True]["trained"]
    assert c["Both", False]["accuracy"] is None and c["Both", False]["checks"] == 0      # it learned again: a new test
    assert c["Only flat", False]["accuracy"] == 0.9                       # no VR marks: nothing changed
    assert (svc._state_dir() / "concepts-before-vr-split" / "concept_labels.json").read_bytes() == old
    assert not any(v.get("relearn") for v in svc._cx_reg().values())


def test_a_split_cut_short_is_finished_next_time(svc, monkeypatch):
    from peaks.labels import LabelStore

    both = svc.concept_create("Both")["slug"]
    _marks(svc, both, "f", 1, range(6), 1)
    _marks(svc, both, "f", 3, range(6, 12), 0)
    _marks(svc, both, "v", 1, range(4), 1)
    svc.concept_train(both)
    n, move = len(svc._cx_store()), LabelStore.move
    monkeypatch.setattr(LabelStore, "move", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        svc.concepts_split()
    assert len(svc._cx_store()) == n
    monkeypatch.setattr(LabelStore, "move", move)
    assert svc.concepts_split() == 4 and len(svc._cx_store()) == n
    assert svc.concepts_relearn() == 2 and len(svc._cx_store().for_profile(both)) == 12


def test_a_lost_setting_never_mixes_them_again(svc, monkeypatch):
    _teach(svc, "From above", True)
    monkeypatch.setattr(type(svc), "_cx_vr_scenes", lambda self: frozenset())
    before = svc._cx_labels_path().read_bytes()
    assert svc.concepts_split() == 0 and svc._cx_labels_path().read_bytes() == before


def test_each_side_has_its_own_patterns(svc):
    svc.run_concept_groups(bank="vr")
    assert svc.concept_groups()["at"] is None                             # the flat list wasn't touched
    g = svc.concept_groups(bank="vr")["group"]
    assert all(x["scene_id"].startswith("v") for x in g["items"])
    svc.run_concept_groups()
    f = svc.concept_groups()["group"]
    assert all(x["scene_id"].startswith("f") for x in f["items"])
    out = svc.concept_group_name(g["id"], "Close", bank="vr")
    assert out["slug"] == "close--vr" and svc.concept_groups()["group"]["id"] == f["id"]
    assert all(x["scene_id"].startswith("v") for x in out["round"])
    svc.concept_group_undo(bank="vr")
    assert svc.concepts() == [] and svc.concept_groups(bank="vr")["group"]["id"] == g["id"]
    late = f["items"][0]["scene_id"]                                  # tagged VR after the patterns were found
    svc._cx_vr_scenes = lambda: frozenset([late, *(f"v{i}" for i in range(N))])
    now = svc.concept_groups()["group"]
    assert now["id"] == f["id"] and late not in {x["scene_id"] for x in now["items"]}
    svc.concept_group_name(f["id"], "Close")
    assert late not in {x.scene_id for x in svc._cx_store()}
    with pytest.raises(ValueError):
        svc._cg_bank("../x")


def test_explanations_use_the_scenes_own_side(svc):
    a, b = _teach(svc, "Flat one", False), _teach(svc, "VR one", True)
    rows = svc._catalogue_all()
    names, pos, Z = svc._arb_concept_table(rows)
    assert names == ["Flat one"] and set(pos) == {f"f{i}" for i in range(N)}
    names, pos, _ = svc._arb_concept_table(rows, vr=True)
    assert names == ["VR one"] and set(pos) == {f"v{i}" for i in range(N)}
    assert [s for s, _ in svc._hl_concepts()] == [a] and b not in svc.concept_scene_scores(a)


def test_the_routes_know_the_side(svc, monkeypatch):
    from fastapi.testclient import TestClient
    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)

    c = TestClient(app_mod.create_app(svc.cfg))
    r = c.post("/api/concepts", json={"name": "Close", "vr": True}).json()
    assert r["vr"] and r["slug"] == "close--vr"
    assert all(x["scene_id"].startswith("v") for x in c.get("/api/concepts-random?n=8&vr=true").json())
    assert all(x["scene_id"].startswith("v") for x in c.get("/api/concepts/close--vr/teach?n=6").json())
    assert c.get("/api/concept-groups?bank=nope").status_code == 400
    assert c.delete("/api/concepts/close--vr").json() == {"deleted": "close--vr"}


# --- in the player -------------------------------------------------------------------------

def _files(d):
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in d.rglob("*") if p.is_file() and "concept" in str(p.relative_to(d))}


def test_a_scenes_strips_show_where_its_concepts_are(svc, monkeypatch):
    a, b = _teach(svc, "From above", False, 1), _teach(svc, "From above", True, 2)
    svc.concept_strict(a, 1), svc.concept_strict(b, 1)
    before = _files(svc._state_dir())
    monkeypatch.setattr(type(svc), "index", lambda *a, **k: pytest.fail("a scene's strips never load the library"))
    for sid, slug, look in (("f20", a, 1), ("v20", b, 2)):
        d = svc.scene_concepts(sid)
        assert d["ready"] and d["vr"] == sid.startswith("v") and d["key"] == f"k{sid}" and len(d["times"]) == F
        assert [s["slug"] for s in d["strips"]] == [slug]                  # its own side's only
        frm, to, best, sure = max(d["strips"][0]["spans"], key=lambda x: x[1] - x[0])
        assert abs(frm - look * 20) <= 6 and abs(to - (look + 1) * 20) <= 6 and frm <= best <= to and sure > 0.6
    assert _files(svc._state_dir()) == before
    svc._index = {}
    none = {"vr": False, "key": None, "times": [], "strips": [], "badges": [], "hidden": []}
    assert svc.scene_concepts("f20") == {"ready": True, **none}                    # nothing loaded and no file of its own: not scanned
    assert svc.scene_concepts("nobody") == {"ready": False, **none}


def test_looks_are_badges_outfits_are_both(svc, monkeypatch):
    a, b, c = (_teach(svc, n, False, look) for n, look in (("Neon hair", 1), ("Corset", 2), ("From above", 1)))
    v = _teach(svc, "Freckles", True, 1)
    was, all_ = svc.scene_concepts("f20"), {x["slug"]: x for x in svc.concepts()}
    assert was["badges"] == [] and all_[a]["bucket"] is None
    svc.concept_bucket(a, "looks"), svc.concept_bucket("Corset", "outfit"), svc.concept_bucket(c, "action"), svc.concept_bucket(v, "looks")
    before = _files(svc._state_dir())
    d = svc.scene_concepts("f20")
    assert {s["slug"] for s in d["strips"]} == {b, c}
    assert {(x["slug"], x["bucket"]) for x in d["badges"]} == {(a, "looks"), (b, "outfit")} and [x["slug"] for x in svc.scene_concepts("v20")["badges"]] == [v]
    x = next(x for x in d["badges"] if x["slug"] == a)
    assert .15 < x["share"] < .5 and 20 <= x["t"] < 40 and x["t"] in d["times"] and not x["best"]
    assert _files(svc._state_dir()) == before
    monkeypatch.setattr(type(svc), "_fnd_read", lambda self: {"more": [{"concepts": [b]}]})
    assert [(x["slug"], x["best"]) for x in svc.scene_concepts("f20")["badges"]] == [(b, True), (a, False)]       # those in your Légendaires first
    now = {x["slug"]: x for x in svc.concepts()}                       # sorting changes nothing else but how long an action lasts
    assert all({**now[s], "bucket": None, "secs": 0} == all_[s] for s in all_) and now[c]["secs"] == 10
    for i in range(14):
        _teach(svc, f"Look {i}", False, 1)
        svc.concept_bucket(f"Look {i}", "looks")
    assert len(svc.scene_concepts("f20")["strips"]) == 2 and len(svc.scene_concepts("f20")["badges"]) == 16       # they take no line from the rest


def test_a_look_seen_briefly_is_a_badge_and_the_rest_say_why(svc, monkeypatch):
    a, b, c = (_teach(svc, n, False, look) for n, look in (("Neon hair", 1), ("Corset", 2), ("From above", 1)))
    v = _teach(svc, "Freckles", True, 1)
    bare = svc.concept_create("Braces")["slug"]
    for s, k in ((a, "looks"), (b, "outfit"), (c, "action"), (v, "looks"), (bare, "looks")):
        svc.concept_bucket(s, k)
    reg = svc._cx_reg()
    reg[c].pop("secs")                                                 # an action from before it had a time
    svc._cx_save_reg(reg)
    before = _files(svc._state_dir())
    real, p = svc._cx_scene_frames("f20"), {a: np.full(F, -3.0), b: np.full(F, -3.0), c: np.full(F, -3.0)}
    p[a][[10, 11]], p[b][:20], p[c][[10, 11]] = 2.0, 3.0, 2.0                         # two frames of forty: a bar, never a full badge
    X = np.zeros((F, F), np.float32) + np.eye(F, dtype=np.float32)
    monkeypatch.setattr(type(svc), "_cx_scene_frames", lambda self, sid: (real[0], real[1], X))
    monkeypatch.setattr(type(svc), "_cx_probe", lambda self, slug: (p[slug], 0.0) if slug in p else None)
    d = svc.scene_concepts("f20")
    assert [(x["slug"], bool(x.get("brief"))) for x in d["badges"]] == [(b, False), (a, True)]     # the full ones first
    assert d["badges"][1]["share"] == 0.05 and d["badges"][1]["t"] == 20.0
    assert {s["slug"] for s in d["strips"]} == {b, c}
    why = lambda: {x["slug"]: x["why"] for x in svc.scene_concepts("f20")["hidden"]}  # noqa: E731
    assert why() == {bare: "examples"} and svc.scene_concepts("f20")["strips"][-1]["spans"]      # (that action has no time yet; never the VR ones)
    svc.concept_secs(c, 10)
    h = svc.scene_concepts("f20")["hidden"][0]
    assert (h["slug"], h["why"], h["on"], h["secs"], h["t"]) == (c, "short", 4.0, 10, 20.0)
    p[c][10:15] = 2.0
    assert why() == {bare: "examples"}
    before = _files(svc._state_dir())
    p[a][:] = -1.0
    p[a][30] = 1.0
    h = svc.scene_concepts("f20")["hidden"][0]
    assert (h["slug"], h["why"], h["t"], h["best"], h["sure"]) == (a, "once", 60.0, 0.731, 0.8)
    p[a][30] = -0.5
    h = svc.scene_concepts("f20")["hidden"][0]
    assert (h["slug"], h["why"], h["t"], h["best"]) == (a, "low", 60.0, 0.378)
    more = {"eyes": "detail", "ws": np.zeros(F, np.float32), "wd": np.ones(3, np.float32), "b": -2.0}
    monkeypatch.setattr(type(svc), "_cx_more", lambda self, slug: more if slug == a else None)
    seen = [None] * F
    monkeypatch.setattr(type(svc), "_cx_clip_vectors", lambda self, clip, at: seen)
    assert why() == {a: "noclip", bare: "examples"}
    seen[0] = np.zeros(3, np.float32)
    assert why() == {a: "low", bare: "examples"}
    assert _files(svc._state_dir()) == before
    svc.concept_on(a, False)
    assert why() == {a: "off", bare: "examples"}


def test_a_bucket_stays_with_the_concept(svc):
    a, b = _teach(svc, "Neon hair", False, 1), _teach(svc, "Bright hair", False, 1)
    svc.concept_bucket(a, "looks")
    svc.concept_rename(a, "Neon")
    svc.concept_train(a)
    svc.concept_strict(a, 1)
    of = lambda: {x["slug"]: x["bucket"] for x in svc.concepts()}  # noqa: E731
    assert of() == {a: "looks", b: None}
    svc.concept_bucket(a, None)
    assert of()[a] is None and "bucket" not in svc._cx_reg()[a]
    with pytest.raises(ValueError):
        svc.concept_bucket(a, "hair")
    with pytest.raises(LookupError):
        svc.concept_bucket("nothing like it", "looks")


def test_a_few_unlucky_frames_are_no_badge():
    from peaks.web.concepts import _badge

    t, p = np.arange(100) * 8.0, np.full(100, .1)
    p[[4, 5, 50, 51, 70]] = .7                                         # 1 in 20 gets past on an ordinary scene
    assert _badge(t, p) is None
    p[[4, 5]] = .95
    assert _badge(t, p) is None
    p[70] = .97                                                        # three it's really sure of: shows now and then
    assert _badge(t, p) == {"share": .05, "t": 560.0}
    p[:] = .1
    p[:16] = .65
    assert _badge(t, p)["share"] == .16 and _badge(t[:2], np.ones(2)) is None and _badge(t[:0], p[:0]) is None


def test_all_of_them_and_none_that_need_more_examples(svc, monkeypatch):
    for i in range(14):
        _teach(svc, f"Look {i}", False, 1)
    svc.concept_create("Untaught")
    assert len(svc.scene_concepts("f20")["strips"]) == 14
    monkeypatch.setattr("peaks.web.concepts.reliability", lambda *a, **k: "needs more examples")
    assert svc.scene_concepts("f20")["strips"] == []


def test_a_mark_from_the_player_lands_on_the_frame_and_side_and_undo_restores(svc, monkeypatch):
    from fastapi.testclient import TestClient
    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)
    c = TestClient(app_mod.create_app(svc.cfg))
    say = lambda sid, **k: c.post(f"/api/scene/{sid}/concept-mark", json=k)
    marks = lambda: {(x.profile, x.key, x.time): x.label for x in svc._cx_store()}
    a = say("v3", name="Close up", t=21.2, label=1).json()
    assert a["vr"] and a["t"] == 22.0 and marks() == {("close-up--vr", "kv3", 22.0): 1}
    b = say("f3", name="Close up", t=0, label=0).json()
    assert not b["vr"] and marks()[("close-up", "kf3", 0.0)] == 0
    again = say("v3", name="close up", t=21.9, label=0).json()              # you changed your mind …
    assert marks()[("close-up--vr", "kv3", 22.0)] == 0 and not again["undo"]["made"]
    say("v3", undo=again["undo"])                                        # … and back
    assert marks()[("close-up--vr", "kv3", 22.0)] == 1
    say("v3", undo=a["undo"])
    assert [x["slug"] for x in svc.concepts()] == ["close-up"]           # the concept it made goes with its only mark
    assert say("nope", name="x", t=0, label=1).status_code == 404 and say("v3", name=" ", t=0, label=1).status_code == 400
    assert say("v3", name="x", t=0, label=5).status_code == 400 and [x["slug"] for x in svc.concepts()] == ["close-up"]
    assert len(c.get("/api/scene/v3/concepts").json()["times"]) == F


# --- What I love -----------------------------------------------------------------------------

@pytest.fixture
def lovers(tmp_path, monkeypatch):
    """60 Légendaires and 160 others. Every scene has looks 0–2; look 3 is in 60% of the
    Légendaires and 10% of the rest; look 4 in half of both."""
    import peaks.web.service as svc_mod
    from peaks.config import Config
    from peaks.search import SearchIndex

    rng = np.random.default_rng(3)
    best = {str(i) for i in range(60)}
    sc = {str(i): _sc(LEG if i < 60 else (20, 0) if i % 5 == 0 else EXC, [(f"p{i}", f"N{i}")], studio=f"S{i % 19}") for i in range(220)}
    has = {s: [0, 1, 2, 3 if rng.random() < (0.6 if s in best else 0.1) else 0, 4 if rng.random() < 0.5 else 1] for s in sc}
    stash = FakeStash(sc)
    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "cache"), str(tmp_path / "models")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    s = svc_mod.Service(cfg)
    look = rng.standard_normal((6, D)) * 1.5
    s.has = has
    m = np.concatenate([look[np.repeat(has[x], 6)] + 0.45 * rng.standard_normal((30, D)) for x in sc])
    idx = SearchIndex(None, "m")
    idx.matrix, idx.times = (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32), np.tile(np.arange(30, dtype=np.float32) * 8.0, len(sc))
    idx.keys, idx.scene_ids = [f"k{x}" for x in sc for _ in range(30)], [x for x in sc for _ in range(30)]
    idx._key_rows = {f"k{x}": (i * 30, (i + 1) * 30) for i, x in enumerate(sc)}
    idx.key_meta = {f"k{x}": {"scene_id": x} for x in sc}
    s._index = {s._model_name(): idx}
    monkeypatch.setattr(svc_mod.Service, "index", lambda self, model=None: idx)
    monkeypatch.setattr(svc_mod.Service, "has_clip_index", lambda self: False)
    monkeypatch.setattr(svc_mod.Service, "_saved_markers", lambda self, profile: [])
    monkeypatch.setattr("peaks.web.cxgroups.FRAMES_PER_GROUP", 24)
    return s


def _shows(svc, x):
    return svc.has[x["scene_id"]][int(x["t"] // 8) // 6]


def test_what_i_love_finds_what_sets_the_legendaires_apart(lovers):
    svc = lovers
    svc.run_concept_groups(bank="love")
    d = svc.concept_groups(bank="love")
    g = d["group"]
    assert {_shows(svc, x) for x in g["items"]} == {3} and all(int(x["scene_id"]) < 60 for x in g["items"])
    assert 0.4 < g["share"][0] < 0.85 and g["share"][1] < 0.2
    assert d["left"] == 1                                                # and nothing that's just as common elsewhere
    assert svc.concept_groups()["at"] is None and not svc._cg_path().exists()

    out = svc.concept_group_name(g["id"], "The one", bank="love")
    svc.concept_group_round(out["slug"], [{**x, "label": int(_shows(svc, x) == 3)} for x in out["round"]], bank="love")
    assert out["slug"] == "the-one" and svc.run_concept_groups(bank="love")["groups"] == 0
    none = svc.concept_groups(bank="love")
    assert none["group"] is None and none["tally"] == {"scenes": 60, "found": 1, "named": 1, "blacklisted": 0, "skipped": 0}
    left = svc.run_concept_groups()["groups"]                            # named here: gone from the other list too
    seen = [_shows(svc, x) for f in svc._cg_state()["groups"] for x in svc._cg_frames(f["items"][:5])]
    assert left and 3 not in seen


def test_nothing_stands_out_when_the_legendaires_are_like_the_rest(lovers):
    svc, rng = lovers, np.random.default_rng(9)
    idx = svc._index[svc._model_name()]
    order = rng.permutation(220)                                         # the same scenes, graded at random
    idx.matrix = np.concatenate([idx.matrix[i * 30:(i + 1) * 30] for i in order])
    svc.run_concept_groups(bank="love")
    assert svc.concept_groups(bank="love")["group"] is None


def test_too_few_legendaires_says_so(lovers, monkeypatch):
    monkeypatch.setattr("peaks.web.cxgroups.LOVE_MIN", 61)
    with pytest.raises(RuntimeError, match="needs 61 Légendaires that Peaks has looked at, and you have 60"):
        lovers.run_concept_groups(bank="love")
    with pytest.raises(RuntimeError, match="VR Légendaires .* you have 0"):
        lovers.run_concept_groups(bank="lovevr")


# --- My moments ------------------------------------------------------------------------------

PER, SCENES = 60, 120


@pytest.fixture
def moments(tmp_path, monkeypatch):
    """120 flat scenes (and 30 VR) of looks 0–3, look 0 in all of them; look 4 is a short
    burst in each. `like(scene, t)`, `dislike` and `save` say what you did."""
    import peaks.web.service as svc_mod
    from peaks.config import Config
    from peaks.labels import LabelStore
    from peaks.search import SearchIndex

    rng = np.random.default_rng(5)
    sids = [str(i) for i in range(SCENES)] + [f"v{i}" for i in range(30)]
    sc = {s: _sc(LEG if k % 4 == 0 else EXC, [(f"p{s}", f"N{s}")], studio=f"S{k % 19}", tags=["Virtual Reality"] if s[0] == "v" else []) for k, s in enumerate(sids)}
    stash = FakeStash(sc)
    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir, cfg.modeling.labels_path = str(tmp_path / "cache"), str(tmp_path / "models"), str(tmp_path / "labels.json")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    s = svc_mod.Service(cfg)
    look = rng.standard_normal((5, D)) * 1.5
    s.look, s.burst = {}, {}
    for x in sids:
        s.look[x] = np.r_[np.zeros(20, int), np.repeat(rng.integers(1, 4, 4), 10)]
        s.burst[x] = int(rng.integers(4, PER - 6))
        s.look[x][s.burst[x]:s.burst[x] + 3] = 4
    m = np.concatenate([look[s.look[x]] + 0.45 * rng.standard_normal((PER, D)) for x in sids])
    idx = SearchIndex(None, "m")
    idx.matrix, idx.times = (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32), np.tile(np.arange(PER, dtype=np.float32) * 8.0, len(sids))
    idx.keys, idx.scene_ids = [f"k{x}" for x in sids for _ in range(PER)], [x for x in sids for _ in range(PER)]
    idx._key_rows = {f"k{x}": (i * PER, (i + 1) * PER) for i, x in enumerate(sids)}
    idx.key_meta = {f"k{x}": {"scene_id": x} for x in sids}
    s._index = {s._model_name(): idx}
    s.saved = []
    monkeypatch.setattr(svc_mod.Service, "index", lambda self, model=None: idx)
    monkeypatch.setattr(svc_mod.Service, "has_clip_index", lambda self: False)
    monkeypatch.setattr(svc_mod.Service, "_saved_markers", lambda self, profile: self.saved)

    def mark(rows, label, source="explicit"):
        with LabelStore.editing(cfg.modeling.labels_path) as st:
            for x, t in rows:
                st.add(f"k{x}", t, label, cfg.markers.tag_name, scene_id=x, source=source)

    s.mark = mark
    s.save = lambda rows: s.saved.extend({"scene_id": x, "seconds": t} for x, t in rows)
    s.at_burst = lambda x: (s.burst[x] + 1) * 8.0
    s.rng = rng
    return s


def _at(svc, x):
    return int(svc.look[x["scene_id"]][int(x["t"] // 8)])


def _anywhere(svc, sids):
    return [(x, float(svc.rng.integers(0, PER)) * 8) for x in sids]


def _suggested(svc, bank="moments"):
    svc.run_concept_groups(bank=bank)
    return svc._cg_state(bank)["groups"]


def _look(svc, g):
    """The look of a batch, which all its shown frames share (bar a few)."""
    seen = [_at(svc, x) for x in svc._cg_frames(g["items"][:24])]
    top = max(set(seen), key=seen.count)
    assert seen.count(top) >= 0.8 * len(seen)
    return top


def test_my_moments_lists_what_keeps_coming_back_and_the_look_you_pick_out_first(moments):
    svc = moments
    svc.save([(str(i), svc.at_burst(str(i)) + 2.5) for i in range(0, 40)])             # half saved, half 👍
    svc.mark([(str(i), svc.at_burst(str(i))) for i in range(40, 80)] + _anywhere(svc, map(str, range(80, 120))), 1)
    groups = _suggested(svc)
    looks = [_look(svc, g) for g in groups]
    assert looks[0] == 4 and len(set(looks)) == len(looks) >= 3           # one batch a look
    assert groups[0]["clear"] and not any(g["clear"] for g in groups[1:])
    assert 80 <= groups[0]["count"] <= 88 and groups[0]["of"] == 120
    shown = svc.concept_groups(bank="moments")["group"]
    assert shown["clear"] is True and (shown["count"], shown["of"]) == (groups[0]["count"], 120)
    assert [g["scenes"] for g in groups[1:]] == sorted((g["scenes"] for g in groups[1:]), reverse=True)

    first = svc._cg_frames(groups[0]["items"])
    out = svc.concept_group_name(groups[0]["id"], "The one", bank="moments")
    assert len(out["round"]) == 12 and not {x["scene_id"] for x in out["round"]} & {x["scene_id"] for x in first[:24]}
    svc.concept_group_round(out["slug"], [{**x, "label": int(_at(svc, x) == 4)} for x in out["round"]], bank="moments")
    assert 4 not in [_look(svc, g) for g in _suggested(svc)]              # named: it doesn't come back


def test_an_empty_list_says_what_became_of_every_look(moments):
    svc = moments
    svc.mark([(str(i), svc.at_burst(str(i))) for i in range(60)] + _anywhere(svc, map(str, range(60, 120))), 1)
    n = len(_suggested(svc))
    svc.concept_group_name(svc._cg_state("moments")["groups"][0]["id"], "The one", bank="moments")
    for g in list(svc._cg_state("moments")["groups"]):
        svc.concept_group_blacklist(g["id"], bank="moments")
    want = {"moments": 120, "scenes": 120, "found": n, "named": 1, "blacklisted": n - 1, "skipped": 0}
    assert n >= 3 and svc.concept_groups(bank="moments")["tally"] == want
    assert _suggested(svc) == [] and svc.concept_groups(bank="moments")["tally"] == want       # the same after looking again


def test_a_list_kept_from_the_version_before_still_opens(moments):
    svc = moments
    svc.mark([(str(i), svc.at_burst(str(i))) for i in range(60)], 1)
    st = svc._cg_state("moments")
    assert len(_suggested(svc)) == 1
    del st["tally"]
    for k in ("count", "of", "clear", "disliked"):
        del st["groups"][0][k]
    st["groups"][0]["share"] = [0.5, 0.1]
    d = svc.concept_groups(bank="moments")
    assert d["tally"] is None and d["group"]["share"] == [0.5, 0.1] and d["group"]["count"] is None


def test_looks_a_concept_covers_go_last_and_can_still_be_saved(moments, monkeypatch):
    svc = moments
    svc.mark([(str(i), svc.at_burst(str(i))) for i in range(60)] + _anywhere(svc, map(str, range(60, 120))), 1)
    monkeypatch.setattr(type(svc), "trained_concepts", lambda self, vr=None: [("burst", "Burst")])
    monkeypatch.setattr(type(svc), "_cx_says", lambda self, slug, at, seen=None: np.array([float(svc.look[k[1:]][int(t // 8)] == 4) for k, t in at]))
    groups = _suggested(svc)
    assert len(groups) >= 3 and _look(svc, groups[-1]) == 4 and groups[-1]["clear"]
    assert groups[-1]["why"] == "looks like “Burst”, which you already have" and groups[-1]["names"][0] == "Burst"
    assert not any(g.get("covered") for g in groups[:-1])
    assert svc.concept_group_name(groups[-1]["id"], "Burst", bank="moments")["yes"] == 24


def test_moments_all_over_the_place_are_never_called_clear(moments):
    for k in range(3):
        moments.mark(_anywhere(moments, map(str, range(SCENES))), 1)
        groups = _suggested(moments)
        assert groups and not any(g["clear"] for g in groups)


def test_random_picks_are_never_clear_and_favoured_looks_are_listed():
    from peaks.web.cxgroups import ConceptGroupsMixin as C

    def world(seed, tilt):
        r = np.random.default_rng(seed)
        unit = lambda m: m / np.linalg.norm(m, axis=-1, keepdims=True)
        look, w = unit(r.standard_normal((12, 64))), np.r_[np.full(3, tilt), np.ones(9)]
        X, which, kind, true = [], [], [], []
        for s in range(100):
            here = r.choice(12, 6, replace=False)
            for k, c, p in ((1, 1 + int(r.random() < 0.4), w[here]), (2, 20, np.ones(6))):
                x = r.choice(here, c, p=p / p.sum())
                X.append(look[x] + 0.3 * unit(r.standard_normal(64)) + 0.6 * r.standard_normal((c, 64)) / 8)
                which += [s] * c
                kind += [k] * c
                true += list(x)
        X = np.concatenate(X)
        return unit(X - X.mean(axis=0)), np.array(which), np.array(kind), np.array(true)

    for seed in range(20):
        assert not any(d["clear"] for _, d in C._cg_moments(*world(seed, 1.0)[:3]))
    for seed in range(5):
        X, which, kind, true = world(seed, 3.0)
        got = C._cg_moments(X, which, kind)
        top = [int(np.bincount(true[m]).argmax()) for m, _ in got]
        assert {0, 1, 2} <= set(top)
        assert min(np.bincount(true[m]).max() / len(m) for m, _ in got) >= 0.8


def test_five_scenes_make_a_look_and_four_do_not(moments):
    from peaks.web.cxgroups import ConceptGroupsMixin as C

    look = np.eye(4, 32)
    def run(n, each=1):
        lk = np.r_[np.repeat(0, n * each), np.repeat(1, 9)]
        X = look[lk] + 0.02 * np.random.default_rng(0).standard_normal((len(lk), 32))
        which = np.r_[np.repeat(np.arange(n), each), 50 + np.arange(9)]
        return sorted(d["count"] for _, d in C._cg_moments(X / np.linalg.norm(X, axis=1, keepdims=True), which, np.ones(len(lk), np.int8)))
    assert run(5) == [5, 9] and run(4) == [9] and run(4, each=3) == [9]


def test_a_look_you_dislike_as_often_goes_behind_the_others(moments):
    svc = moments
    svc.mark([(str(i), svc.at_burst(str(i))) for i in range(60)] + _anywhere(svc, map(str, range(60, 120))), 1)
    assert _look(svc, _suggested(svc)[0]) == 4
    svc.mark([(str(i), svc.at_burst(str(i))) for i in range(60, 120)], 0)
    groups = _suggested(svc)
    assert _look(svc, groups[-1]) == 4 and groups[-1]["why"] == "just as common where you gave a 👎"


def test_one_scene_cant_carry_a_pattern(moments):
    svc = moments
    svc.look["0"][:] = 4
    svc._index[svc._model_name()].matrix[:PER] = svc._index[svc._model_name()].matrix[PER + svc.burst["1"] + 1]
    svc.mark([("0", i * 8.0) for i in range(30)] + _anywhere(svc, map(str, range(1, 40))), 1)
    assert not [g for g in _suggested(svc) if _look(svc, g) == 4]


def test_what_counts_as_a_moment(moments):
    svc, idx = moments, moments._index[moments._model_name()]
    rows = [(str(i), 80.0 + 160 * k) for i in range(25) for k in range(2)]
    svc.mark(rows, 1)
    n = lambda: int((svc._cg_moments_pool(idx, False)["kind"] == 1).sum())
    assert n() == 50
    svc.save([(x, t + 3.5) for x, t in rows])                             # saved as well: the same moments
    assert n() == 50
    svc.mark([(str(i), 400.0) for i in range(25)], 1, source="engage")    # only lingered there
    assert n() == 50
    svc.save([("0", 5000.0), ("gone", 8.0)])                              # past the frames there are; a scene that's gone
    assert n() == 50
    p = svc._cg_moments_pool(idx, False)
    rest = p["rows"][p["kind"] == 2]
    assert len(rest) and all(abs(idx.times[r] - 80) >= 26 and abs(idx.times[r] - 240) >= 26 for r in rest)
    type(svc)._saved_markers = lambda self, profile: (_ for _ in ()).throw(OSError("Stash is away"))
    assert n() == 50                                                      # your 👍s alone


def test_moments_keep_flat_and_vr_apart_and_say_when_there_are_too_few(moments):
    svc = moments
    svc.mark([(str(i), svc.at_burst(str(i))) for i in range(60)] + [(f"v{i}", svc.at_burst(f"v{i}")) for i in range(18)], 1)
    with pytest.raises(RuntimeError, match="40 saved or liked moments in 20 VR scenes .* you have 18 in 18"):
        svc.run_concept_groups(bank="momentsvr")
    svc.mark([(f"v{i}", svc.at_burst(f"v{i}")) for i in range(18, 30)] + [(f"v{i}", 0.0) for i in range(30)], 1)
    vr, flat = _suggested(svc, "momentsvr"), _suggested(svc)
    assert vr and all(x[2][0] == "v" for g in vr for x in g["items"] + g["edge"] + g["far"])
    assert flat and all(x[2][0] != "v" for g in flat for x in g["items"] + g["edge"] + g["far"])


def test_what_i_love_no_longer_leans_on_saved_moments(lovers, monkeypatch):
    lovers.run_concept_groups(bank="love")
    a = lovers._cg_state("love")["groups"][0]["items"]
    monkeypatch.setattr(type(lovers), "_saved_markers", lambda self, p: pytest.fail("not asked"))
    lovers.run_concept_groups(bank="love")
    assert lovers._cg_state("love")["groups"][0]["items"] == a


def test_a_scenes_strips_say_which_turn_up_more_in_your_legendaires(svc, monkeypatch):
    a, b = _teach(svc, "Mirror", False, 1), _teach(svc, "Window", False, 1)
    best = lambda: {s["slug"]: s["best"] for s in svc.scene_concepts("f20")["strips"]}  # noqa: E731
    assert best() == {a: False, b: False}                                # nothing worked out yet
    monkeypatch.setattr(type(svc), "_fnd_read", lambda self: {"more": [{"concepts": [a]}, {"concepts": [a, b]}], "less": [{"concepts": [b]}]})
    assert best() == {a: True, b: False}                                 # a pair says nothing about one of them alone
