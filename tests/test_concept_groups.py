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
    """40 pool scenes: each quarter of every scene is one of four looks. Plus an
    unreviewed, a reject and a VR scene that must never turn up."""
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


def test_look_alikes_come_together_one_frame_a_scene_from_the_pool_only(svc):
    r = svc.run_concept_groups()
    assert r["groups"] == LOOKS and r["scenes"] == 40
    for _ in range(LOOKS):
        g = svc.concept_groups()["group"]
        assert len({look_of(x) for x in g["items"]}) == 1 and len(g["items"]) == 24
        s = [x["scene_id"] for x in g["items"]]
        assert len(set(s)) == len(s) and not {"u", "r", "v"} & set(s)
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
