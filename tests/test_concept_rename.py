"""A concept can go by another name: what it learned stays, and the old name is free again."""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from test_concept_groups import look_of  # noqa: E402
from test_concept_groups import svc as disc  # noqa: E402,F401
from test_concept_sides import N, svc  # noqa: E402,F401


def _teach(s, name, side="f", n=8, vr=False, yes=0, no=20):
    """Yes: one frame of each of `n` scenes; no: another frame of the same scenes."""
    idx = s.index()
    at = lambda i, k: {"key": idx.keys[(a := idx._key_rows[idx.sid_key[f"{side}{i}"]][0]) + k], "t": float(idx.times[a + k]), "scene_id": f"{side}{i}"}
    return s.concept_label_many(name, [{**at(i, yes), "label": 1} for i in range(n)] + [{**at(i, no), "label": 0} for i in range(n)], vr=vr)


def _get(s, slug):
    return next(c for c in s.concepts() if c["slug"] == slug)


def test_everything_it_learned_stays_and_the_old_name_starts_fresh(svc):  # noqa: F811
    _teach(svc, "PD")
    before, p = _get(svc, "pd"), svc._cx_frame_probs("pd").copy()
    strips = svc.scene_concepts("f0")["strips"]
    r = svc.concept_rename("pd", " Mirror! ")
    after = _get(svc, "pd")
    assert r["was"] == "PD" and after["name"] == "Mirror!" and {**after, "name": 0} == {**before, "name": 0}
    assert np.array_equal(svc._cx_frame_probs("pd"), p)
    now = svc.scene_concepts("f0")["strips"]
    assert [s["name"] for s in now] == ["Mirror!"] * len(strips) and [s["spans"] for s in now] == [s["spans"] for s in strips]
    assert svc._cx_slug_of("mirror") == "pd" and svc.concept_create("MIRROR")["slug"] == "pd"      # by its name now
    new = svc.concept_create("PD")
    assert new["slug"] == "pd-2" and (new["yes"], new["trained"]) == (0, False)
    assert svc._cx_slug_of("PD") == "pd-2" and svc.concept_create("pd!")["slug"] == "pd-2"
    assert _teach(svc, "PD", n=2)["slug"] == "pd-2" and _get(svc, "pd")["yes"] == before["yes"]
    with pytest.raises(ValueError, match="already have a concept called “PD”"):       # so Undo can't put two under one name
        svc.concept_rename("pd", r["undo"]["name"])
    svc.concept_delete("pd-2")
    assert svc.concept_rename("pd", r["undo"]["name"])["name"] == "PD" and _get(svc, "pd") == before


def test_a_taken_or_empty_name_changes_nothing_and_the_sides_stay_apart(svc):  # noqa: F811
    for name in ("One", "Two"):
        svc.concept_create(name)
    vr = svc.concept_create("Two", vr=True)["slug"]
    was = svc._cx_reg()
    for bad in ("two", " TWO ", "", "!!"):
        with pytest.raises(ValueError):
            svc.concept_rename("one", bad)
    with pytest.raises(LookupError):
        svc.concept_rename("nope", "x")
    assert svc._cx_reg() == was
    svc.concept_rename("two", "Three")
    assert _get(svc, vr)["name"] == "Two"                                 # the VR one keeps its name …
    svc.concept_rename("one", "Two")                                      # … and doesn't stand in the way
    svc.concept_rename("one", "two")                                      # only its capitals
    assert _get(svc, "one")["name"] == "two"
    assert svc.concept_create("Three", vr=True)["slug"] == "three--vr"
    svc.concept_rename(vr, "Four")
    assert svc.concept_create("Two", vr=True)["slug"] == "two-2--vr" and svc._cx_is_vr("two-2--vr")


def test_yes_frames_that_no_longer_fit_become_nos_and_it_learns_once(svc, monkeypatch):  # noqa: F811
    _teach(svc, "PD")
    yes = svc.concept_yes_frames("pd")
    assert len(yes["frames"]) == 8 and yes["name"] == "PD"
    n, train = [], type(svc).concept_train
    monkeypatch.setattr(type(svc), "concept_train", lambda self, s: n.append(s) or train(self, s))
    off = [[x["key"], x["t"]] for x in yes["frames"][:3]]
    r = svc.concept_rename("pd", "Mirror", no=[*off, ["gone", 1.0]])       # one that isn't a mark: left alone
    c = _get(svc, "pd")
    assert (c["yes"], c["no"], r["turned"], n) == (5, 11, 3, ["pd"])
    svc.concept_rename("pd", **r["undo"])
    c = _get(svc, "pd")
    assert (c["name"], c["yes"], c["no"], n) == ("PD", 8, 8, ["pd", "pd"])
    svc.concept_rename("pd", "Mirror")                                     # just the name: nothing to learn
    assert len(n) == 2


def test_marks_from_the_player_go_to_the_name_it_has_now(svc):  # noqa: F811
    _teach(svc, "PD")
    svc.concept_rename("pd", "Mirror")
    o = svc.scene_concept_mark("f20", "mirror", 0.0, 1)
    assert o["undo"]["slug"] == "pd" and not o["undo"]["made"]
    o = svc.scene_concept_mark("f20", "PD", 0.0, 1)
    assert o["undo"]["slug"] == "pd-2" and o["undo"]["made"]
    svc.scene_concept_undo("f20", o["undo"])
    assert [c["slug"] for c in svc.concepts()] == ["pd"]


def test_discover_goes_by_the_new_name_too(disc):  # noqa: F811
    s = disc
    n = s.run_concept_groups()["groups"]
    g = s.concept_groups()["group"]
    slug = s.concept_group_name(g["id"], "Kitchen")["slug"]
    s.concept_rename(slug, "Hallway")
    assert s.run_concept_groups()["groups"] == n - 1                       # still known: it stays gone
    g = s._cg_state("")["groups"][0]
    g.update(why="looks like “Hallway”, which you already have", names=["Hallway", "Stairs"])
    s.concept_rename(slug, "Attic")
    g = s._cg_state("")["groups"][0]
    assert g["why"] == "looks like “Attic”, which you already have" and g["names"] == ["Attic", "Stairs"]
    before = _get(s, slug)["yes"]
    out = s.concept_group_name(g["id"], "Kitchen")                         # the old name is another concept now
    assert out["slug"] == "kitchen-2" and _get(s, slug)["yes"] == before
    s.concept_group_undo()
    assert [c["slug"] for c in s.concepts()] == [slug]


def test_vr_marks_find_their_concept_after_a_rename(svc):  # noqa: F811
    svc.concept_create("PD", vr=True)
    svc.concept_rename("pd--vr", "Other")
    _teach(svc, "PD")
    idx = svc.index()
    k = idx.sid_key["v3"]
    svc.concept_label("pd", k, 0.0, 1, scene_id="v3")                      # a scene that turned out to be VR
    assert svc.concepts_split() == 1
    assert _get(svc, "pd--vr")["yes"] == 0 and _get(svc, "pd-2--vr")["yes"] == 1 and _get(svc, "pd-2--vr")["name"] == "PD"


def test_the_moment_models_words_use_the_name_it_has_now(svc, monkeypatch):  # noqa: F811
    svc.concept_create("PD")
    svc.concept_rename("pd", "Mirror")
    w = [{"feature": "concept:pd", "words": "◇ pd", "weight": 1.0}, {"feature": "concept:gone", "words": "◇ gone", "weight": 0.5}, {"feature": "pd", "words": "x", "weight": 0.4}]
    monkeypatch.setattr(type(svc), "_zoom_view", lambda self: {"scenes": {}, "model": {"weights": w}})
    assert [x["words"] for x in svc.zoom_status()["model"]["weights"]] == ["◇ Mirror", "◇ gone", "x"] and w[0]["words"] == "◇ pd"


def test_the_routes(svc, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda *a, **k: svc)
    try:
        c = TestClient(app_mod.create_app(svc.cfg))
    except TypeError:
        pytest.skip("the app is built another way here")
    _teach(svc, "PD")
    assert len(c.get("/api/concepts/pd/yes").json()["frames"]) == 8
    assert c.post("/api/concepts/pd/rename", json={"name": "Mirror"}).json()["was"] == "PD"
    assert c.post("/api/concepts/pd/rename", json={"name": ""}).status_code == 400
    assert c.post("/api/concepts/nope/rename", json={"name": "x"}).status_code == 404 and c.get("/api/concepts/nope/yes").status_code == 404


def _yes(s, slug):
    return {(x.key, round(x.time, 2)): x.ts for x in s._cx_store().for_profile(slug) if x.label == 1}


@pytest.mark.parametrize("vr", [False, True])
def test_yes_frames_can_be_taken_out_and_put_back(svc, monkeypatch, vr):  # noqa: F811
    slug = _teach(svc, "PD", side="v" if vr else "f", vr=vr)["slug"]
    before, probs = _yes(svc, slug), svc._cx_frame_probs(slug).copy()
    pick = [list(k) for k in list(before)[:2]]
    reg = svc._cx_reg()
    reg[slug].update(checks=[{"key": pick[0][0], "t": pick[0][1], "yes": 1, "rank": 3}, {"key": "z", "t": 1.0, "yes": 0, "rank": 9}],
                     checks_model=svc._cx_eyes_model(reg[slug]["report"]), score={"right": 0.9, "scenes": 20})
    svc._cx_save_reg(reg)
    was = {k: reg[slug][k] for k in ("checks", "checks_model", "score")}
    learned, real = [], type(svc).concept_train
    monkeypatch.setattr(type(svc), "concept_train", lambda self, s: (learned.append(s), real(self, s))[1])
    r = svc.concept_unmark(slug, [*pick, ["gone", 3.0]])
    assert r["changed"] == 2 and r["yes"] == 6 and r["no"] == 8 and learned == [slug]
    assert _yes(svc, slug) == {k: t for k, t in before.items() if list(k) not in pick}
    assert [c["key"] for c in svc._cx_reg()[slug]["checks"]] == ["z"]
    svc.concept_unmark(slug, undo=r["undo"])
    assert _yes(svc, slug) == before and {k: svc._cx_reg()[slug][k] for k in was} == was
    assert abs(svc._cx_frame_probs(slug) - probs).max() < 1e-3


def test_too_few_yes_frames_stops_it_until_they_are_back(svc):  # noqa: F811
    _teach(svc, "PD")
    pick = [list(k) for k in list(_yes(svc, "pd"))[:6]]
    r = svc.concept_unmark("pd", pick)
    assert r["yes"] == 2 and not _get(svc, "pd")["trained"] and svc._cx_frame_probs("pd") is None
    svc.concept_label("pd", pick[0][0], pick[0][1], 0)                  # answered again meanwhile: that stands
    svc.concept_unmark("pd", undo=r["undo"])
    c = _get(svc, "pd")
    assert c["trained"] and (c["yes"], c["no"]) == (7, 9)
    assert svc.concept_unmark("pd", [pick[0]])["changed"] == 0           # a no isn't a yes to take out


def test_the_unmark_page(svc, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    _teach(svc, "PD")
    monkeypatch.setattr(app_mod, "Service", lambda *a, **k: svc)
    c = TestClient(app_mod.create_app(svc.cfg))
    f = c.get("/api/concepts/pd/yes").json()["frames"][0]
    r = c.post("/api/concepts/pd/unmark", json={"frames": [[f["key"], f["t"]]]}).json()
    assert r["changed"] == 1 and c.post("/api/concepts/pd/unmark", json={"undo": r["undo"]}).json()["yes"] == 8
    assert c.post("/api/concepts/nope/unmark", json={"frames": []}).status_code == 404
    assert c.post("/api/concepts/pd/unmark", json={"frames": [1]}).status_code == 400
