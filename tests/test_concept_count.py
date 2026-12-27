"""The Catalogue by your concepts (peaks.web.cxcount): how many each scene has, and which ones to show."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from test_concept_own_lists import lib  # noqa: E402,F401

flat = pytest.mark.parametrize("lib", [""], indirect=True)


@pytest.fixture
def taught(lib, monkeypatch):  # noqa: F811
    s, r = lib, np.random.default_rng(0)
    for p in range(3):
        yes, no = (np.argwhere((s.pos[:480] == p) == v) for v in (True, False))
        s.concept_label_many(f"P{p}", [{"key": f"k{i}", "t": float(j * 2), "scene_id": str(i), "label": v}
                                       for w, v in ((yes, 1), (no, 0)) for i, j in w[r.choice(len(w), 60, replace=False)]], **({"vr": True} if s.side else {}))
    for c in s._visual_concepts():
        if c["name"] != "P2":
            s.concept_bucket(c["slug"], {"P0": "looks", "P1": "action"}[c["name"]])
    s.warmed = []
    monkeypatch.setattr(type(s), "highlights_warm", lambda self, wait=False: self.warmed.append(1))
    return s


def shown(s, sid):
    d = s.scene_concepts(sid)
    return {x["name"] for x in d["badges"] + d["strips"]}


def slug(s, name):
    return next(c["slug"] for c in s._visual_concepts() if c["name"] == name)


def ids(s, **kw):
    return s.catalogue(ids_only=True, **kw)["ids"]


def test_a_scene_counts_what_review_shows(taught):
    s = taught
    assert s.concepts_in_run() and not s.concepts_in_run()                 # worked out once, then only when something changed
    got = s.concepts_in()
    want = {str(i): shown(s, str(i)) for i in range(480)}
    assert {k: set(got[k]) for k in want} == want and len({frozenset(v) for v in want.values()}) >= 3
    assert "480" not in got and "481" not in got                           # the other side: nothing taught there, so not known
    for v in (-2, 2, 5):                                                   # strictness and sorting change both alike
        s.concept_strict(slug(s, "P1"), v)
        s.concept_bucket(slug(s, "P2"), "outfit" if v > 0 else "action")
        assert s.concepts_in_run()
        assert all(set(s.concepts_in()[str(i)]) == shown(s, str(i)) for i in range(0, 480, 7))


@flat
def test_sorting_and_filtering(taught):
    s = taught
    s.concepts_in_run()
    got, (a, b, c) = s.concepts_in(), (slug(s, f"P{i}") for i in range(3))
    for way in ("desc", "asc"):
        out = ids(s, sort="concepts", dir=way)
        n = [len(got[x]) for x in out if x in got]
        assert n == sorted(n, reverse=way == "desc") and set(out[-2:]) == {"480", "481"}       # not known: last either way
    have = lambda n: {k for k, v in got.items() if n in v}  # noqa: E731
    assert set(ids(s, concepts=[a])) == have("P0") and set(ids(s, concepts=[a, b])) == have("P0") & have("P1")
    assert set(ids(s, concepts=[a, b], concept_mode="any")) == have("P0") | have("P1")
    assert set(ids(s, concepts=[a], concepts_not=[c])) == have("P0") - have("P2")
    assert {"480", "481"} <= set(ids(s, concepts_not=[a])) and ids(s, concepts=["gone"]) == []
    d = s.catalogue(sort="concepts", limit=5)
    assert d["concepts_ready"] and [x["concepts"] for x in d["items"]] == [got[x["scene_id"]] for x in d["items"]] and not s.warmed
    s._cx_save_reg({k: {**v, "off": k == a} for k, v in s._cx_reg().items()})                  # one you turned off doesn't count
    assert all("P0" not in v for v in s.concepts_in().values()) and not s.concepts_in_run()


@flat
def test_before_its_worked_out(taught, monkeypatch):
    s = taught
    monkeypatch.setattr(type(s), "index", lambda self, m=None: (_ for _ in ()).throw(RuntimeError("a page waited for the library")))
    monkeypatch.setattr(type(s), "_cx_frame_probs", lambda *a: (_ for _ in ()).throw(RuntimeError("a page scored a concept")))
    d = s.catalogue(limit=5)
    assert d["concepts_ready"] is False and not s.warmed                     # not asked for: nothing starts
    d = s.catalogue(sort="concepts", concepts=[slug(s, "P0")], limit=5)
    assert d["concepts_ready"] is False and s.warmed == [1] and not s._cxn_path().exists()


@flat
def test_one_that_cant_be_scored_now_keeps_what_was_known(taught, monkeypatch):
    s = taught
    s.concepts_in_run()
    was, a, real = s.concepts_in(), slug(s, "P0"), type(s)._hl_concept_sig
    monkeypatch.setattr(type(s), "_hl_concept_sig", lambda self, x: None if x == a else real(self, x))
    s.concept_strict(slug(s, "P1"), 3)
    assert s.concepts_in_run()
    now = s.concepts_in()
    assert {k for k, v in now.items() if "P0" in v} == {k for k, v in was.items() if "P0" in v}
    assert sum("P1" in v for v in now.values()) < sum("P1" in v for v in was.values())
    monkeypatch.undo()


@flat
def test_the_page_can_ask(taught, monkeypatch):
    from test_ingest import _api

    s = taught
    s.concepts_in_run()
    c, a, b = _api(s, monkeypatch), slug(s, "P0"), slug(s, "P1")
    r = c.get(f"/api/catalogue?sort=concepts&dir=desc&concepts={a}&concepts={b}&concept_mode=any&concepts_not=x&limit=3").json()
    assert r["total"] == sum(bool({"P0", "P1"} & set(v)) for v in s.concepts_in().values()) and len(r["items"][0]["concepts"]) == 3
    assert s.save_view("mine", {"concepts": [a], "concept_mode": "any", "concepts_not": [b]})[0]["params"] == {"concepts": [a], "concept_mode": "any", "concepts_not": [b]}
