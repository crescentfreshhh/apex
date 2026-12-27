"""What a concept's megaboard and Find bring back: every scene that shows it, and only moments that do."""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from test_concept_sides import N, svc  # noqa: E402,F401


@pytest.fixture
def known(svc, monkeypatch):  # noqa: F811
    """A concept whose score I choose for every frame: 40 frames a scene, 2 s apart."""
    svc.concept_create("Look")
    idx, p = svc.index(), np.full(svc.index().size, 0.1, np.float32)
    monkeypatch.setattr(type(svc), "_cx_frame_probs", lambda self, s: p)
    at = lambda sid: slice(*idx._key_rows[idx.sid_key[sid]])
    return svc, p, at


def _scenes(hits):
    return {h.scene_id for h in hits}


def test_scenes_full_of_it_dont_crowd_out_the_others(known):
    s, p, at = known
    for i in range(N):
        p[at(f"f{i}")] = 0.95 - i * 0.01                                   # every frame, each scene a little weaker
    hits, found = s.concept_found("look", top_k=N, per_scene=3)
    assert len(hits) == N and _scenes(hits) == {f"f{i}" for i in range(N)}  # room for one each: everyone's best
    assert found == {"moments": 3 * N, "scenes": N}
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert len(s.concept_search("look", top_k=None, per_scene=None)) == 40 * N


def test_a_scenes_moments_are_its_strongest_and_apart(known):
    s, p, at = known
    x = p[at("f0")]
    x[:] = 0.6
    x[10:14], x[30], x[5] = (0.9, 0.99, 0.98, 0.9), 0.8, 0.7                # 20–26 s, 60 s, 10 s
    hits, _ = s.concept_found("look", per_scene=3)
    assert [h.time for h in hits] == [22.0, 60.0, 10.0]
    x[:] = 0.1
    x[10:13] = 0.9
    assert len(s.concept_search("look", top_k=None)) == 1                  # one short stretch is one moment


def test_only_moments_that_show_it(known):
    s, p, at = known
    hits, found = s.concept_found("look")
    assert (hits, found["moments"], found["scenes"]) == ([], 0, 0) and "10% sure" in found["why"]
    p[at("f3").start + 4], p[at("f3").start + 20] = 0.52, 0.51            # two frames, however far apart
    p[at("f5").start + 4] = 0.79                                           # one that isn't very sure
    p[at("v3")] = 0.99                                                     # a VR scene isn't this concept's
    assert [(h.scene_id, h.time) for h in s.concept_search("look", top_k=500)] == [("f3", 8.0), ("f3", 40.0)]
    assert s.concept_found("look", min_score=0.6)[1]["moments"] == 0
    k = s.index().sid_key["f3"]
    s.concept_label("look", k, 8.0, 0, scene_id="f3")                      # you said no
    assert not s.concept_search("look")


def test_a_scene_you_marked_for_deletion_stays_out(known, monkeypatch):
    s, p, at = known
    p[at("f1")] = p[at("f2")] = 0.9
    monkeypatch.setattr(type(s), "hidden_scene_ids", lambda self: {"f1", "gone"})
    assert _scenes(s.concept_found("look")[0]) == {"f2"}


def _brief(s, p, at, monkeypatch):
    """12 scenes with a sure but short moment, 12 that are kind of close all the way through."""
    for i in range(12):
        p[at(f"f{i}").start + 7] = 0.95 - i * 0.005
        p[at(f"f{12 + i}")] = 0.6
    monkeypatch.setattr(type(s), "_cx_final", lambda self, slug: True)
    return {f"f{i}" for i in range(12)}


def test_a_short_moment_is_surer_than_a_long_near_miss(known, monkeypatch):
    s, p, at = known
    short = _brief(s, p, at, monkeypatch)
    idx, found = s.index(), s.concept_found("look", per_scene=1)[0]
    rows = s._cx_strongest("look", idx, p)
    assert [idx.scene_ids[i] for i in rows[:24]] == [h.scene_id for h in found]                      # as Find has them
    assert {idx.scene_ids[i] for i in rows[:12]} == short
    ranks = s._cx_checks("look", idx, p, 24, set(), np.random.default_rng(0))
    assert all((n < 12) == (idx.scene_ids[i] in short) and p[i] == p[at(idx.scene_ids[i])].max() for i, n in ranks.items())
    k = idx.sid_key["f0"]                                                 # a no counts against it, it isn't skipped for the next frame
    s.concept_label("look", k, 14.0, 0, scene_id="f0")
    assert idx.scene_ids[s._cx_strongest("look", idx, p)[0]] == "f0"


def test_a_set_is_mostly_its_strongest_finds(known, monkeypatch):
    s, p, at = known
    short = _brief(s, p, at, monkeypatch)
    fr = s.concept_candidates("look", 12, draw=1)
    top = [x for x in fr if x["guess"] >= 0.8]
    assert len(fr) == 12 == len({x["scene_id"] for x in fr}) and len(top) >= 5 and {x["scene_id"] for x in top} <= short
    assert any(x["guess"] == 0.6 for x in fr) and any(x["guess"] < 0.2 for x in fr)                     # a near miss, a clear no
    # what you answered isn't asked again: not the scene of a yes, nor beside a no
    k = {f"f{i}": s.index().sid_key[f"f{i}"] for i in range(2)}
    s.concept_label("look", k["f0"], 14.0, 1, scene_id="f0")
    p[at("f1").start + 8] = 0.94
    s.concept_label("look", k["f1"], 14.0, 0, scene_id="f1")
    left = [s.index().scene_ids[i] for i in s._cx_strongest("look", s.index(), p, mark_free=True)]
    assert "f0" not in left and "f1" not in left[:11]


def test_find_says_which_concept_a_yes_or_no_teaches(known):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    s, p, at = known
    app_mod.Service, was = (lambda cfg: s), app_mod.Service
    try:
        c = TestClient(app_mod.create_app(s.cfg))
    finally:
        app_mod.Service = was
    s.trained_concepts = lambda *a: [("look", "Look")]
    p[at("f3").start + 4], p[at("f4").start + 4] = 0.9, 0.8
    ask = lambda: {x["scene_id"]: x for x in c.get("/api/search/text?q=look").json()["items"]}  # noqa: E731
    got = ask()
    assert {k: (x["cx"], x["said"]) for k, x in got.items()} == {"f3": ("look", None), "f4": ("look", None)}
    for k, lab in (("f3", 1), ("f4", 0)):
        x = got[k]
        assert c.post(f"/api/concepts/{x['cx']}/label", json={"key": x["key"], "t": x["time"], "scene_id": k, "label": lab}).status_code == 200
    got = ask()
    assert set(got) == {"f3"} and got["f3"]["said"] == 1                                               # the no is gone


def _few_sure(s, p, at, monkeypatch, n=22):
    """Only `n` scenes it's sure of, every one of them right."""
    for i in range(n):
        p[at(f"f{i}").start + 7] = 0.95 - i * 0.005
    monkeypatch.setattr(type(s), "_cx_final", lambda self, slug: True)
    monkeypatch.setattr(type(s), "_cx_eyes_model", lambda self, rep: "m")
    monkeypatch.setattr(type(s), "concept_train", lambda self, slug: None)
    reg = s._cx_reg()
    reg["look"]["report"] = {"trained": True}
    s._cx_save_reg(reg)
    say = lambda x: s.concept_label("look", x["key"], x["t"], int(x["guess"] > 0.5), scene_id=x["scene_id"], rank=x["rank"])  # noqa: E731
    return say, lambda: next(c for c in s.concepts() if c["slug"] == "look")


def test_a_score_comes_when_the_checks_run_out(known, monkeypatch):
    s, p, at = known
    say, card = _few_sure(s, p, at, monkeypatch)
    checks = []
    for k in range(6):                                                    # teaching takes its surest scenes too: too few are left to check
        fr = s.concept_candidates("look", 12, draw=k)
        checks.append(sum(x["check"] for x in fr))
        for x in fr:
            say(x)
    c = card()
    assert sum(checks) < 12 and checks[-1] == 0
    assert c["accuracy"] >= 0.85 and c["scenes"] >= 20 and c["reliability"] == "taught well"


def test_answers_given_in_find_make_a_score_too(known, monkeypatch):
    s, p, at = known
    say, card = _few_sure(s, p, at, monkeypatch)
    for h in s.concept_found("look", per_scene=1)[0]:
        s.concept_label("look", h.key, h.time, 1, scene_id=h.scene_id)
    assert card()["accuracy"] is None
    say(s.concept_candidates("look", 12, draw=1)[0])                      # the next answer while teaching
    assert card()["accuracy"] >= 0.85 and card()["checks"] == 0


def test_too_little_to_go_on_is_no_score(known, monkeypatch):
    s, p, at = known
    say, card = _few_sure(s, p, at, monkeypatch, n=N)
    for x in s.concept_candidates("look", 12, draw=1):
        say(x)
    assert card()["accuracy"] is None and card()["checks"] == 4


def test_a_scene_shown_but_not_settled_can_be_checked_when_nothing_else_is_left(known, monkeypatch):
    s, p, at = known
    _few_sure(s, p, at, monkeypatch, n=20)
    idx = s.index()
    draw = lambda skip, k: [idx.scene_ids[i] for i in s._cx_checks("look", idx, p, k, skip, None, draw=3)]  # noqa: E731
    first = {f"f{i}" for i in range(17)}
    got = draw(first, 5)
    assert set(got[:3]) == {"f17", "f18", "f19"} and len(got) == 5
    s.concept_label("look", idx.sid_key["f0"], 14.0, 1, scene_id="f0")
    assert "f0" not in draw(first, 20) and len(draw(first, 20)) == 19
