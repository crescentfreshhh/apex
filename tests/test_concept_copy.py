"""A concept copied to the other side: a head start in what's asked, and nothing else crosses over."""

import numpy as np
import pytest

from test_concept_sides import _teach, look_of, svc  # noqa: F401


@pytest.fixture
def made(svc):  # noqa: F811
    _teach(svc, "Mirror", vr=False)                    # look 1, in flat scenes
    svc.concept_bucket("mirror", "looks")
    return svc, next(c["slug"] for c in svc._visual_concepts() if c["name"] == "Mirror")


def _state(s, slug):
    reg = s._cx_reg()[slug]
    return reg, sorted((x.key, x.time, x.label) for x in s._cx_store().for_profile(slug)), s._cx_frame_probs(slug).tobytes()


def test_the_first_frames_are_the_right_ones(made):
    s, src = made
    was = _state(s, src)
    [r] = s.concepts_copy([src], vr=True)
    assert r["made"] and s._cx_is_vr(r["to"]) and r["name"] == "Mirror" and _state(s, src) == was
    c = next(c for c in s._visual_concepts() if c["slug"] == r["to"])
    assert c["from"] == src and c["bucket"] == "looks" and not c["trained"] and c["yes"] == c["no"] == 0      # no mark came along
    got = s.concept_candidates(r["to"], n=12, draw=1)
    assert len(got) == 12 and all(str(x["scene_id"]).startswith("v") for x in got)                           # VR scenes only
    assert sum(look_of(x) == 1 for x in got) >= 8 and any(look_of(x) != 1 for x in got)
    plain = s.concept_create("Something else", vr=True)["slug"]
    assert sum(look_of(x) == 1 for x in s.concept_candidates(plain, n=12, draw=1)) < 8                       # without it: luck
    for x in got:
        s.concept_label(r["to"], x["key"], x["t"], int(look_of(x) == 1), scene_id=x["scene_id"])
    s.concept_train(r["to"])
    idx = s.index()
    p, side = s._cx_frame_probs(r["to"]), s._cx_side(idx, True)
    is_it = np.array([int(t // 2) * 4 // 40 == 1 for t in idx.times])
    assert p[side & is_it].mean() > 0.6 > 0.4 > p[side & ~is_it].mean()                                      # it learned here, from one set
    assert _state(s, src) == was


def test_back_again_and_twice(made):
    s, src = made
    [a] = s.concepts_copy([src], vr=True)
    [b] = s.concepts_copy([src, src], vr=True)
    assert b["to"] == a["to"] and not b["made"]                                                              # the one that's there
    with pytest.raises(ValueError, match="hasn't learned"):
        s.concepts_copy([a["to"]], vr=False)
    with pytest.raises(ValueError, match="already a flat"):
        s.concepts_copy([src], vr=False)
    with pytest.raises(LookupError):
        s.concepts_copy([src, "nope"], vr=True)
    _teach(s, "Window", vr=True, look=2)
    v = next(c["slug"] for c in s._visual_concepts() if c["name"] == "Window")
    [r] = s.concepts_copy([v], vr=False)
    got = s.concept_candidates(r["to"], n=8, draw=3)
    assert all(str(x["scene_id"]).startswith("f") for x in got) and sum(look_of(x) == 2 for x in got) >= 5


def test_one_already_taught_there_keeps_what_it_has(made):
    s, src = made
    _teach(s, "Mirror", vr=True, look=3)
    v = s._cx_find("Mirror", True)
    marks, p = sorted((x.key, x.time, x.label) for x in s._cx_store().for_profile(v)), s._cx_frame_probs(v).copy()
    [r] = s.concepts_copy([src], vr=True)
    assert not r["made"] and r["to"] == v
    assert sorted((x.key, x.time, x.label) for x in s._cx_store().for_profile(v)) == marks and np.array_equal(p, s._cx_frame_probs(v))


def test_the_first_one_can_go(made):
    s, src = made
    [r] = s.concepts_copy([src], vr=True)
    s.concept_delete(src)
    assert s.concept_candidates(r["to"], n=6) and next(c for c in s._visual_concepts() if c["slug"] == r["to"])["from"] is None


def test_the_route(made, monkeypatch):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    s, src = made
    monkeypatch.setattr(app_mod, "Service", lambda *a, **k: s)
    with TestClient(app_mod.create_app(None)) as c:
        assert c.post("/api/concepts-copy", json={"slugs": [src], "vr": True}).json()[0]["made"]
        assert c.post("/api/concepts-copy", json={"slugs": []}).status_code == 400
        assert c.post("/api/concepts-copy", json={"slugs": ["nope"], "vr": True}).status_code == 404
        assert c.post("/api/concepts-copy", json={"slugs": [src], "vr": False}).status_code == 400
