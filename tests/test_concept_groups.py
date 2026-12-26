"""Discover: groups of look-alike frames, named by you (peaks.web.cxgroups)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from fakestash import FakeStash  # noqa: E402
from test_highlights import EXC, LEG, _sc  # noqa: E402

LOOKS, D, F = 4, 32, 40


@pytest.fixture
def svc(tmp_path, monkeypatch):
    """40 graded scenes, an unreviewed one and a reject: each quarter of every scene is
    one of four looks. Plus a VR scene that must never turn up."""
    import peaks.web.service as svc_mod
    from peaks.config import Config
    from peaks.search import SearchIndex

    sc = {str(i): _sc(LEG if i % 2 else EXC, [(f"p{i}", f"N{i}")], studio=f"S{i % 9}") for i in range(40)}
    sc["u"] = _sc(None, [("pu", "U")])
    sc["r"] = _sc((20, 0), [("pr", "R")])
    sc["v"] = _sc(LEG, [("pv", "V")], tags=["Virtual Reality"])
    stash = FakeStash(sc)
    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "cache"), str(tmp_path / "models")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    s = svc_mod.Service(cfg)
    rng = np.random.default_rng(1)
    look = rng.standard_normal((LOOKS, D)) * 1.5
    sids = list(sc)
    m = np.concatenate([look[np.arange(F) * LOOKS // F] + 0.45 * rng.standard_normal((F, D)) for _ in sids])
    m = (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)
    idx = SearchIndex(None, "m")
    idx.matrix, idx.times = m, np.tile(np.arange(F, dtype=np.float32) * 2.0, len(sids))
    idx.keys = [f"k{x}" for x in sids for _ in range(F)]
    idx.scene_ids = [x for x in sids for _ in range(F)]
    idx._key_rows = {f"k{x}": (i * F, (i + 1) * F) for i, x in enumerate(sids)}
    idx.key_meta = {f"k{x}": {"scene_id": x} for x in sids}
    s._index = {s._model_name(): idx}
    monkeypatch.setattr(svc_mod.Service, "index", lambda self, model=None: idx)
    monkeypatch.setattr("peaks.web.cxgroups.FRAMES_PER_GROUP", 100)       # four looks → four groups
    return s


def look_of(x):
    return int(x["t"] // 2) * LOOKS // F


def test_look_alikes_come_together_one_frame_a_scene_from_every_flat_one(svc):
    r = svc.run_concept_groups()
    assert r["groups"] == LOOKS and r["scenes"] == 42
    for _ in range(LOOKS):
        g = svc.concept_groups()["group"]
        assert len({look_of(x) for x in g["items"]}) == 1 and len(g["items"]) == 24
        s = [x["scene_id"] for x in g["items"]]
        assert len(set(s)) == len(s) and "v" not in s
        svc.concept_group_blacklist(g["id"])
    assert svc.concept_groups()["group"] is None


def test_naming_teaches_and_the_round_shows_where_it_ends(svc):
    svc.run_concept_groups()
    g = svc.concept_groups()["group"]
    assert svc.concepts() == []                                       # nothing until you save
    out = svc.concept_group_name(g["id"], "Close framing", no=[[g["items"][0]["key"], g["items"][0]["t"]]])
    assert (out["yes"], out["no"]) == (23, 1)
    assert len(out["round"]) == 12
    want = look_of(g["items"][1])
    rnd = [{**x, "label": int(look_of(x) == want)} for x in out["round"]]
    assert any(x["label"] for x in rnd) and any(not x["label"] for x in rnd)
    done = svc.concept_group_round(out["slug"], rnd)
    assert done["report"]["trained"] and done["yes"] + done["no"] == 36


def test_named_and_blacklisted_groups_stay_gone_after_looking_again(svc):
    svc.run_concept_groups()
    a = svc.concept_groups()["group"]
    svc.concept_group_name(a["id"], "one")
    b = svc.concept_groups()["group"]
    svc.concept_group_blacklist(b["id"])
    assert svc.run_concept_groups()["groups"] == LOOKS - 2
    left = {look_of(x) for g in svc._cg_state()["groups"] for x in svc._cg_frames(g["items"])}
    assert not left & {look_of(a["items"][0]), look_of(b["items"][0])}


def test_undo_takes_back_only_its_own_marks(svc):
    svc.run_concept_groups()
    g = svc.concept_groups()["group"]
    mine = g["items"][0]
    svc.concept_label_many("mine", [{**mine, "label": 0}, {"key": "k39", "t": 0.0, "label": 0}])   # marked by hand
    out = svc.concept_group_name(g["id"], "mine")
    svc.concept_group_round("mine", [{**x, "label": 0} for x in out["round"]])
    assert svc._cx_probe("mine") is not None
    svc.concept_group_undo()
    left = {(x.key, x.time): x.label for x in svc._cx_store().for_profile("mine")}
    assert left == {(mine["key"], mine["t"]): 0, ("k39", 0.0): 0}
    assert svc._cx_probe("mine") is None                              # too few marks again: forgotten
    assert svc.concept_groups()["group"]["id"] == g["id"]             # and the group is back
    svc.concept_group_name(g["id"], "brand new")
    svc.concept_group_undo()
    assert [c["slug"] for c in svc.concepts()] == ["mine"]            # a concept it made goes too
    with pytest.raises(LookupError):
        svc.concept_group_undo()


def test_new_batch_moves_on_without_losing_the_pattern(svc):
    svc.run_concept_groups()
    a = svc.concept_groups()
    svc.concept_group_later(a["group"]["id"])
    b = svc.concept_groups()
    assert b["group"]["id"] != a["group"]["id"] and b["left"] == a["left"] == LOOKS      # another one; nothing lost
    svc.concept_group_undo()
    assert svc.concept_groups()["group"]["id"] == a["group"]["id"] and not svc.concept_groups()["group"]["again"]
    for _ in range(LOOKS):                                            # all the way round: it comes back, and says so
        svc.concept_group_later(svc.concept_groups()["group"]["id"])
    assert svc.concept_groups()["group"]["id"] == a["group"]["id"] and svc.concept_groups()["group"]["again"]


def test_passed_on_batches_stay_at_the_back_after_looking_again(svc):
    svc.run_concept_groups()
    g = svc.concept_groups()["group"]
    svc.concept_group_later(g["id"])
    assert svc.run_concept_groups()["groups"] == LOOKS
    st = svc._cg_state()["groups"]
    assert look_of(svc._cg_frames(st[-1]["items"])[0]) == look_of(g["items"][0])
    assert [x["again"] for x in st] == [False] * (LOOKS - 1) + [True]


def test_what_the_old_skip_hid_can_come_back_but_not_the_blacklist(svc):
    svc.run_concept_groups()
    a, b = svc._cg_state()["groups"][:2]
    svc.concept_group_blacklist(a["id"])
    svc.concept_group_blacklist(b["id"])
    del svc._cg_state()["seen"][-1]["black"]                          # as the old Skip saved it
    assert svc.concept_groups()["skipped"] == 1
    assert svc.concept_group_unskip() == {"back": 1}
    assert svc.concept_groups()["skipped"] == 0 and svc.run_concept_groups()["groups"] == LOOKS - 1


def test_one_performers_group_goes_to_the_back(svc):
    pool = {str(i): {"performer_ids": ["x"] if i < 20 else [f"p{i}"], "studio": ""} for i in range(100)}
    sids, which = [str(i) for i in range(100)], np.arange(100)
    raw = np.random.default_rng(0).standard_normal((100, 8))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    why = lambda show: svc._cg_doubt(show, sids, which, pool, np.zeros(100), raw)  # noqa: E731
    assert why(list(range(20))) == "mostly one performer" and why(list(range(40, 60))) is None


def test_the_page_only_reads(svc, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)
    c = TestClient(app_mod.create_app(svc.cfg))
    monkeypatch.setattr(type(svc), "index", lambda self, model=None: (_ for _ in ()).throw(AssertionError("built the index")))
    d = c.get("/api/concept-groups").json()
    assert d["group"] is None and d["at"] is None and not svc._cg_path().exists()
    assert c.post("/api/concept-groups/blacklist", json={"id": "nope"}).status_code == 404
    assert c.post("/api/concept-groups/name", json={"id": "nope", "name": " "}).status_code == 400
    assert c.post("/api/concept-groups/undo").status_code == 404
    svc._index = {}
    with pytest.raises(RuntimeError, match="still loading"):          # never loads it either
        svc.run_concept_groups()


def test_it_waits_for_library_work(svc, monkeypatch):
    busy = iter(["Embedding", "Embedding", None])
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert svc.run_concept_groups(wait_on=lambda: next(busy))["groups"] == LOOKS


def _marks(svc, slug, looks, each, label, start=0):
    """Marks written straight to the file, as a concept saved long ago has them."""
    from peaks.labels import LabelStore

    with LabelStore.editing(svc._cx_labels_path()) as s:
        for g in looks:
            for i in range(start, start + each):
                s.add(f"k{i}", (g * F // LOOKS + i % 5) * 2.0, label, slug, scene_id=str(i))


@pytest.fixture
def words(svc, monkeypatch):
    """A text search that would point at the wrong frames; says when it's asked."""
    from peaks.search import Hit

    asked = []
    idx = svc.index()
    monkeypatch.setattr(type(svc), "has_clip_index", lambda self: True)
    monkeypatch.setattr(type(svc), "_clip_query_vector", lambda self, q, template=False: asked.append(q))
    monkeypatch.setattr(type(idx), "search", lambda self, *a, **k: [Hit(str(i), f"k{i}", 70.0, 0.9) for i in range(30, 40)])
    return asked


def test_teaching_a_saved_batch_follows_its_look_never_its_name(svc, words):
    svc.run_concept_groups()
    g = svc.concept_groups()["group"]
    g["items"] = g["items"][:12]
    want = look_of(g["items"][0])
    out = svc.concept_group_name(g["id"], "PD")
    fr = svc.concept_candidates("pd", 12)
    assert words == [] and out["no"] == 0 and len(fr) == 12
    assert sum(look_of(x) == want for x in fr) >= 5                   # the look-alikes come first …
    assert all(look_of(x) == want for x in fr[:5]) and any(look_of(x) != want for x in fr[5:])     # … with some to say no to
    assert len({x["scene_id"] for x in fr}) == 12


def test_a_concept_saved_before_follows_its_look_too(svc, words):
    slug = svc.concept_create("PD")["slug"]
    _marks(svc, slug, [1], 8, 1)
    fr = svc.concept_candidates(slug, 12)
    assert words == [] and all(look_of(x) == 1 for x in fr[:5])
    _marks(svc, slug, [3], 3, 0, start=10)                            # and once it has learned
    svc.concept_train(slug)
    short = svc.concept_candidates(slug, 12)
    _marks(svc, slug, [3], 8, 0, start=20)
    svc.concept_train(slug)
    before = svc._cx_labels_path().read_bytes()
    fr = svc.concept_candidates(slug, 12)
    assert words == [] and fr[0]["guess"] is not None and sum(look_of(x) == 1 for x in fr) >= 10
    assert 3 <= sum(look_of(x) != 1 for x in short) <= 8                   # short of noes: more to say no to
    more = svc.concept_candidates(slug, 12, skip=[x["scene_id"] for x in fr])
    assert not {x["scene_id"] for x in more} & {x["scene_id"] for x in fr}
    assert svc._cx_labels_path().read_bytes() == before               # looking changes nothing


def test_two_batches_under_one_name_keep_both_looks(svc, words):
    slug = svc.concept_create("PD")["slug"]
    _marks(svc, slug, [0, 2], 6, 1)
    looks, _ = svc._cx_looks(slug, svc.index())
    assert len(looks["edge"]) == 2
    assert {look_of(x) for x in svc.concept_candidates(slug, 12)[:4]} == {0, 2}


def test_what_you_said_no_to_drops_back(svc, words):
    slug = svc.concept_create("PD")["slug"]
    _marks(svc, slug, [0], 6, 1)
    _marks(svc, slug, [3], 2, 0, start=8)
    idx = svc.index()
    looks, _ = svc._cx_looks(slug, idx)
    of = np.arange(idx.size) % F * LOOKS // F
    assert looks["no"][of == 3].mean() > 0.95 and looks["no"][of == 0].mean() < 0.05


def test_a_typed_name_starts_from_its_words_until_the_first_yes(svc, words):
    slug = svc.concept_create("window light")["slug"]
    assert len(svc.concept_candidates(slug, 12)) == 12 and words == ["window light"]
    svc.concept_label(slug, "k1", 0.0, 0, scene_id="1")
    svc.concept_candidates(slug, 12)
    assert len(words) == 2                                            # a no alone says nothing about the look
    svc.concept_label(slug, "k2", 24.0, 1, scene_id="2")
    fr = svc.concept_candidates(slug, 12)
    assert len(words) == 2 and look_of(fr[0]) == 1


def test_yes_frames_whose_scenes_are_gone_do_no_harm(svc, words):
    slug = svc.concept_create("PD")["slug"]
    svc.concept_label(slug, "gone", 4.0, 1, scene_id="gone")
    assert len(svc.concept_candidates(slug, 12)) == 12 and words == []        # nothing to follow, still not its name
    svc.concept_label(slug, "k2", 24.0, 1, scene_id="2")
    assert look_of(svc.concept_candidates(slug, 12)[0]) == 1
    assert len(svc.concept_candidates(slug, 2)) == 2


def test_checks_are_drawn_from_the_scenes_it_is_surest_about(svc, words):
    slug = svc.concept_create("PD")["slug"]
    _marks(svc, slug, [1], 6, 1)
    assert not any(x["check"] for x in svc.concept_candidates(slug, 12))      # nothing learned: nothing to check
    _marks(svc, slug, [3], 6, 0, start=6)
    svc.concept_train(slug)
    before = svc._cx_reg_path().read_bytes()
    idx = svc.index()
    order = [idx.scene_ids[i] for i in svc._cx_strongest(slug, idx, svc._cx_frame_probs(slug))]
    marked = {str(i) for i in range(6)}                               # a yes settles its scene
    where, seen = set(), set()
    for _ in range(12):
        fr = svc.concept_candidates(slug, 12)
        ch = [x for x in fr if x["check"]]
        assert len(fr) == 12 and len({x["scene_id"] for x in fr}) == 12 and len(ch) == 4
        assert all(order[x["rank"]] == x["scene_id"] for x in ch) and not {x["scene_id"] for x in ch} & marked
        assert all((x["rank"] is None) != x["check"] for x in fr)
        where |= {i for i, x in enumerate(fr) if x["check"]}
        seen |= {x["scene_id"] for x in ch}
    assert len(where) > 6 and len(seen) > 4                           # any place in the set, not always the same scenes
    assert svc._cx_reg_path().read_bytes() == before                  # looking changes nothing
    assert len(svc.concept_candidates(slug, 2)) == 2 and len(svc.concept_candidates(slug, 1)) == 1


def _answer(svc, slug, fr, yes):
    out = [svc.concept_label(slug, x["key"], x["t"], int(yes(x)), scene_id=x["scene_id"], rank=x["rank"]) for x in fr]
    return out


def test_the_score_moves_once_a_set(svc, words):
    slug = svc.concept_create("PD")["slug"]
    _marks(svc, slug, [1], 6, 1)
    _marks(svc, slug, [3], 6, 0, start=6)
    svc.concept_train(slug)
    yes, said, o = (lambda x: look_of(x) == 1), [], None
    for k in range(1, 5):
        fr = svc.concept_candidates(slug, 9)
        ch = [x for x in fr if x["check"]]
        assert len(ch) == 3
        out = _answer(svc, slug, fr, yes)
        said.append([o["accuracy"] for o in out])
        assert out[-1]["checks"] == 3 * k
    assert all(x is None for x in said[0])                            # 3 checks, and few of its surest scenes answered: too little
    last = [x for x in said[3]]
    assert last[-1] >= 0.85 and out[-1]["scenes"] >= 20 and out[-1]["reliability"] == "taught well"
    assert all(len(set(s)) <= 2 for s in said)                        # it moves once: when the last check was answered
    c = next(x for x in svc.concepts() if x["slug"] == slug)
    assert (c["accuracy"], c["scenes"]) == (out[-1]["accuracy"], out[-1]["scenes"])
    x = min(ch, key=lambda x: x["rank"])
    svc.concept_label(slug, x["key"], x["t"], 1 - int(yes(x)), scene_id=x["scene_id"], rank=x["rank"])
    changed = next(v for v in svc.concepts() if v["slug"] == slug)
    assert changed["checks"] == 12     # changed your mind: the same check, scored again
    if x["rank"] < min(c["scenes"], changed["scenes"]):              # (further down than the score goes, it says nothing about it)
        assert changed["accuracy"] < c["accuracy"]
    o = svc.concept_label(slug, x["key"], x["t"], None, scene_id=x["scene_id"], rank=x["rank"])
    assert (o["accuracy"] is None or o["accuracy"] >= 0.85) and o["checks"] <= 12      # taken back: what's left decides
    assert len(svc._cx_reg()[slug]["checks"]) == 11
    before = svc._cx_reg_path().read_bytes()
    svc.concepts()
    svc.concept_candidates(slug, 9)
    assert svc._cx_reg_path().read_bytes() == before                  # looking changes nothing


def test_a_set_left_unfinished_is_scored_with_the_next(svc, words):
    slug = svc.concept_create("PD")["slug"]
    _marks(svc, slug, [1], 6, 1)
    _marks(svc, slug, [3], 6, 0, start=6)
    svc.concept_train(slug)
    yes, o = (lambda x: look_of(x) == 1), None
    for _ in range(6):
        fr = [x for x in svc.concept_candidates(slug, 12) if x["check"]]
        o = _answer(svc, slug, fr[:-1], yes)[-1]
    assert o["checks"] >= 12 and o["accuracy"] is not None


def test_checks_from_before_start_over_and_the_name_stays(svc, words):
    slug = svc.concept_create("PD")["slug"]
    _marks(svc, slug, [1], 6, 1)
    _marks(svc, slug, [3], 6, 0, start=6)
    svc.concept_train(slug)
    reg = svc._cx_reg()
    reg[slug]["report"]["reliability"] = "taught well"
    reg[slug]["checks"] = [{"key": "k1", "t": 0.0, "yes": i % 2} for i in range(24)]       # no rank: how it was kept
    reg[slug]["checks_model"] = svc._cx_eyes_model(reg[slug]["report"])
    svc._cx_save_reg(reg)
    c = next(x for x in svc.concepts() if x["slug"] == slug)
    assert c["accuracy"] is None and c["checks"] == 0 and c["reliability"] == "taught well"
    ch = [x for x in svc.concept_candidates(slug, 12) if x["check"]]
    assert _answer(svc, slug, ch, lambda x: look_of(x) == 1)[-1]["checks"] == len(ch)


def test_a_detail_seen_in_every_look_is_taught_from_all_of_them(svc):
    idx = svc.index()
    rng = np.random.default_rng(3)
    idx.matrix = rng.standard_normal(idx.matrix.shape).astype(np.float32)     # nothing here looks alike
    idx.matrix /= np.linalg.norm(idx.matrix, axis=1, keepdims=True)
    slug = svc.concept_create("Red hair")["slug"]
    _marks(svc, slug, [1], 8, 1)
    assert svc._cx_looks(slug, idx)[0]["spread"]
    _marks(svc, slug, [3], 8, 0, start=8)
    svc.concept_train(slug)
    assert len(svc.concept_candidates(slug, 12)) == 12


# --- two picture models: shape, and what you can name ----------------------------------

@pytest.fixture
def colour(svc, monkeypatch):
    """A text-search model that sees a trait (every third scene has it) the main one
    can't, on frames taken a second later. It hasn't looked at scene 39."""
    from peaks.search import SearchIndex

    rng = np.random.default_rng(5)
    main = svc.index()
    trait, base = rng.standard_normal(48) * 1.2, rng.standard_normal(48) * 4
    keys = [k for k in main._key_rows if k != "k39"]
    has = {k: k[1:].isdigit() and int(k[1:]) % 3 == 0 for k in main._key_rows}
    m = np.concatenate([base + has[k] * trait + rng.standard_normal((F, 48)) for k in keys]).astype(np.float32)
    clip = SearchIndex(None, "c")
    clip.matrix, clip.times = m / np.linalg.norm(m, axis=1, keepdims=True), np.tile(np.arange(F, dtype=np.float32) * 2.0 + 1.0, len(keys))
    clip.keys, clip.scene_ids = [k for k in keys for _ in range(F)], [k[1:] for k in keys for _ in range(F)]
    clip._key_rows = {k: (i * F, (i + 1) * F) for i, k in enumerate(keys)}
    clip.key_meta = {k: {"scene_id": k[1:]} for k in keys}
    monkeypatch.setattr(type(svc), "_clip_name", lambda self: "c")
    monkeypatch.setattr(type(svc), "index", lambda self, model=None: clip if model == "c" else main)
    monkeypatch.setattr(type(svc), "has_clip_index", lambda self: False)
    svc._index["c"] = clip
    svc.has = has
    return clip


def _mark_trait(svc, slug, scenes):
    from peaks.labels import LabelStore

    with LabelStore.editing(svc._cx_labels_path()) as s:
        for i in scenes:
            s.add(f"k{i}", (i * 7 % F) * 2.0, int(svc.has[f"k{i}"]), slug, scene_id=str(i))


def test_a_colour_the_main_model_cannot_see_is_learned(svc, colour, monkeypatch):
    slug = svc.concept_create("Red hair")["slug"]
    _mark_trait(svc, slug, range(24))
    rep = svc.concept_train(slug)
    assert rep["eyes"] in ("both", "detail") and rep["unseen"] == 0
    sc = svc.concept_scene_scores(slug)
    new = [str(i) for i in range(24, 39)]
    assert min(sc[i] for i in new if svc.has[f"k{i}"]) > max(sc[i] for i in new if not svc.has[f"k{i}"])
    assert all(svc.has[h.key] for h in svc.concept_search(slug, top_k=5, per_scene=1))
    assert 0 < sc["39"] < 1                                           # never looked at by it: goes by shape alone
    c = next(x for x in svc.concepts() if x["slug"] == slug)
    assert c["eyes"] == rep["eyes"] and c["unseen"] == 0
    p = svc._cx_says(slug, [("k24", 10.0), ("k25", 10.0)])
    assert p[0] > 0.5 > p[1]
    # the main model alone couldn't
    monkeypatch.setattr(type(svc), "_clip_name", lambda self: svc._model_name())
    assert svc.concept_train(slug)["eyes"] == "shape"
    sc = svc.concept_scene_scores(slug)
    assert min(sc[i] for i in new if svc.has[f"k{i}"]) < max(sc[i] for i in new if not svc.has[f"k{i}"])


def test_a_look_still_goes_by_shape(svc, colour):
    slug = svc.concept_create("From above")["slug"]
    _marks(svc, slug, [1], 14, 1)
    _marks(svc, slug, [3], 14, 0, start=14)
    assert svc.concept_train(slug)["eyes"] == "shape"
    p, of = svc._cx_frame_probs(slug), np.arange(svc.index().size) % F * LOOKS // F
    assert (p[of == 1] > 0.5).mean() > 0.95 and (p[of == 3] < 0.5).mean() > 0.95


def test_the_choice_does_not_flip_on_a_small_difference():
    from peaks.web.concepts import _best_eyes

    rng = np.random.default_rng(0)
    y, g = np.array([0, 1] * 30), np.arange(60)
    A = rng.standard_normal((60, 20)) + y[:, None] * 0.8
    assert {_best_eyes(A, A.copy(), y, g, now) for now in ("shape", "detail")} == {"shape", "detail"}    # equal: stays
    assert _best_eyes(rng.standard_normal((60, 20)), A * 2, y, g, "shape") != "shape"                      # clearly better: goes


def test_concepts_taught_before_learn_again_from_their_marks(svc, colour):
    slug = svc.concept_create("Red hair")["slug"]
    _mark_trait(svc, slug, range(24))
    svc.concept_train(slug)
    f = svc._cx_dir() / f"{slug}.npz"
    z = dict(np.load(f))
    np.savez(f, **{k: z[k] for k in ("w", "b", "model")})             # as it was kept before
    reg = svc._cx_reg()
    reg[slug]["report"] = {"trained": True, "yes": 8, "no": 16, "model": svc._model_name(), "reliability": "taught well"}
    reg[slug]["checks"], reg[slug]["checks_model"] = [{"key": "k1", "t": 0.0, "yes": 1, "rank": 3}] * 14, svc._cx_eyes_model(reg[slug]["report"])
    reg[slug]["score"] = {"right": 1.0, "scenes": 20}
    svc._cx_save_reg(reg)
    marks = svc._cx_labels_path().read_bytes()
    assert next(x for x in svc.concepts() if x["slug"] == slug)["accuracy"] == 1.0
    assert not any(x["check"] for x in svc.concept_candidates(slug, 12))       # the old version isn't put to the test
    assert svc.concepts_relearn() == 1 and svc.concepts_relearn() == 0
    c = next(x for x in svc.concepts() if x["slug"] == slug)
    assert c["eyes"] in ("both", "detail") and c["accuracy"] is None and c["checks"] == 0      # a new test …
    assert c["reliability"] == "taught well" and svc._cx_labels_path().read_bytes() == marks   # … the marks and the name stay
    assert sum(x["check"] for x in svc.concept_candidates(slug, 12)) == 4


def test_the_other_models_frames_never_load_while_a_page_waits(svc, colour, monkeypatch):
    import peaks.web.concepts as cx

    slug = svc.concept_create("Red hair")["slug"]
    _mark_trait(svc, slug, range(24))
    svc.concept_train(slug)
    svc._index.pop("c")
    asked = []
    monkeypatch.setattr(type(svc), "_cx_load_clip", lambda self, clip: asked.append(clip))
    before = svc._cx_reg_path().read_bytes()
    svc.concepts()
    assert asked == []                                                # the list needs none of it
    fr = svc.concept_candidates(slug, 12)
    svc.concept_candidates(slug, 12)
    for t in cx.threading.enumerate():
        if t.name == "peaks-concepts":
            t.join(5)
    assert asked == ["c"] and len(fr) == 12 and not any(x["check"] for x in fr)      # asked for once, in the background
    assert svc._cx_reg_path().read_bytes() == before


def test_the_main_frames_are_never_dropped_to_make_room(svc, colour, monkeypatch):
    from peaks.cache import EmbeddingCache
    from peaks.web import memwatch

    svc._index.pop("c")
    built = []
    monkeypatch.setattr(EmbeddingCache, "keys", lambda self, m: ["k1"])
    monkeypatch.setattr(type(svc), "_index_need_bytes", staticmethod(lambda *a: 6 << 30))
    monkeypatch.setattr(type(svc), "index", lambda self, model=None: built.append(model))
    monkeypatch.setattr(memwatch, "rss_bytes", lambda: 10 << 30)
    monkeypatch.setattr(memwatch, "soft_limit_bytes", lambda: 17 << 30)
    assert svc._cx_load_clip("c") is False and built == [] and svc._model_name() in svc._index
    monkeypatch.setattr(memwatch, "soft_limit_bytes", lambda: 19 << 30)
    assert svc._cx_load_clip("c") is True and built == ["c"]


def test_the_next_set_is_ready_while_you_answer_and_the_score_stays_fair(svc, words):
    slug = svc.concept_create("PD")["slug"]
    _marks(svc, slug, [1], 6, 1)
    assert svc.concept_candidates(slug, 12, draw=5, ahead=True) == []             # nothing learned: every answer still changes what to ask
    _marks(svc, slug, [3], 6, 0, start=6)
    svc.concept_train(slug)
    yes, shown, ready, same, scored = (lambda x: look_of(x) == 1), [], 0, 0, []
    fr = svc.concept_candidates(slug, 6, draw=1)
    for k in range(2, 5):
        shown += [x["scene_id"] for x in fr]
        _answer(svc, slug, fr[:2], yes)
        was = svc._cx_reg_path().read_bytes()
        soon = svc.concept_candidates(slug, 6, skip=shown, draw=k, ahead=True)
        assert svc._cx_reg_path().read_bytes() == was
        _answer(svc, slug, fr[2:-2], yes)
        late = svc.concept_candidates(slug, 6, skip=shown, draw=k, ahead=True)      # near the end: what those answers changed
        out = _answer(svc, slug, fr[-2:], yes)                                    # the set on screen still counts in full
        scored.append(out[-1]["checks"])
        fr = svc.concept_candidates(slug, 6, skip=shown, draw=k)
        soon = [*soon, *late]
        got = {(x["key"], x["t"]) for x in soon}
        ready, same = ready + sum((x["key"], x["t"]) in got for x in fr), same + len(fr)
        assert len(fr) == 6 and not {x["scene_id"] for x in fr} & set(shown) and len({x["scene_id"] for x in fr}) == 6
        assert sum(x["check"] for x in fr) == 2
        assert len(soon) >= 6                                                     # (and spare checks, while there are any)
    assert ready >= 0.8 * same and scored == [2, 4, 6]


def test_what_is_checked_is_still_drawn_at_random(svc, words):
    slug = svc.concept_create("PD")["slug"]
    _marks(svc, slug, [1], 6, 1)
    _marks(svc, slug, [3], 6, 0, start=6)
    svc.concept_train(slug)
    n: dict = {}
    for d in range(300):
        for x in svc.concept_candidates(slug, 9, draw=d, ahead=True):
            if x["check"]:
                n[x["rank"]] = n.get(x["rank"], 0) + 1
    seen = np.array(sorted(n.values()))
    assert len(seen) > 10 and seen.sum() == 1500 and seen.max() < 3 * seen.mean() and seen.min() > seen.mean() / 3


def test_undo_leaves_what_you_answered_since(svc):
    svc.run_concept_groups()
    g = svc.concept_groups()["group"]
    svc.concept_group_name(g["id"], "mine")
    x = g["items"][1]
    svc.concept_label_many("mine", [{**x, "label": 0}])                # looked again: it isn't
    svc.concept_group_undo()
    assert {(m.key, m.time): m.label for m in svc._cx_store().for_profile("mine")} == {(x["key"], x["t"]): 0}
