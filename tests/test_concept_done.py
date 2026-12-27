"""Marking a concept as done: a note to yourself that changes nothing it does."""

import json

import pytest

pytest.importorskip("fastapi")

from test_concept_sides import _files, _marks, _teach, svc  # noqa: E402, F401


def _of(svc, slug):  # noqa: F811
    return next(c for c in svc.concepts() if c["slug"] == slug)


def test_done_and_reopened_changes_nothing_else(svc):  # noqa: F811
    a = _teach(svc, "From above", False)
    svc.concept_strict(a, 2)
    was, strips = _of(svc, a), svc.scene_concepts("f20")
    assert was["done"] is None
    assert svc.concept_done("From above", True)["done"]["since"] == 0
    before = _files(svc._state_dir())
    now = _of(svc, a)
    assert now["done"].pop("at") and now["done"] == {"since": 0, "relearned": False}
    assert {**now, "done": None} == was and svc.scene_concepts("f20") == strips
    assert _files(svc._state_dir()) == before                                       # looking writes nothing
    svc.concept_rename(a, "Seen from above")
    svc.__dict__.pop("_cx_reg_mem", None)
    assert _of(svc, a)["done"] and "done" in json.loads(svc._cx_reg_path().read_text())[a]
    svc.concept_done(a, False)
    assert _of(svc, a)["done"] is None and "done" not in svc._cx_reg()[a]
    empty = svc.concept_create("Mirror")["slug"]
    with pytest.raises(ValueError):
        svc.concept_done(empty, True)
    with pytest.raises(LookupError):
        svc.concept_done("nothing like it", True)


def test_done_locks_how_strict_it_is_and_nothing_else(svc):  # noqa: F811
    a = _teach(svc, "From above", False)
    svc.concept_strict(a, 2), svc.concept_done(a, True)
    with pytest.raises(ValueError, match="reopen it"):
        svc.concept_strict(a, 3)
    with pytest.raises(ValueError):
        svc.concept_strict(a, 0)
    assert svc.concept_strict(a, 2)["strict"] == 2 and _of(svc, a)["strict"] == 2     # the same again is fine
    svc.concept_label(a, "kf20", 24.0, 1, scene_id="f20"), svc.concept_train(a)       # still taught
    assert _of(svc, a)["done"] and _of(svc, a)["strict"] == 2
    svc.concept_done(a, False)
    assert svc.concept_strict(a, 3)["strict"] == 3
    svc.concept_done(a, True), svc.concept_on(a, False)                               # turning it off reopens it
    assert svc.concept_strict(a, -1)["strict"] == -1


def test_it_says_what_changed_since(svc, monkeypatch):  # noqa: F811
    a = _teach(svc, "From above", False)
    svc.concept_done(a, True)
    svc.concept_label(a, "kf20", 24.0, 1, scene_id="f20")
    svc.concept_label(a, "kf21", 24.0, 1, scene_id="f21")
    assert _of(svc, a)["done"]["since"] == 2                                        # still done: it isn't a lock
    svc.concept_label(a, "kf20", 24.0, None)
    svc.concept_label(a, "kf21", 24.0, None)
    assert _of(svc, a)["done"]["since"] == 0
    svc.concept_label(a, "kf0", 20.0, None)
    assert _of(svc, a)["done"]["since"] == 1
    monkeypatch.setattr(type(svc), "_cx_clip_name", lambda self: "another")
    assert _of(svc, a)["done"]["relearned"]
    svc.concept_done(a, False), svc.concept_done(a, True)
    assert _of(svc, a)["done"] == {**_of(svc, a)["done"], "since": 0, "relearned": False}


def test_a_merge_reopens_it_and_undoing_that_does_not(svc):  # noqa: F811
    a, b = _teach(svc, "From above", False), svc.concept_create("Overhead")["slug"]
    _marks(svc, b, "f", 1, range(12, 18), 1)
    _marks(svc, b, "f", 3, range(18, 24), 0)
    svc.concept_train(b)
    svc.concept_done(a, True), svc.concept_done(b, True)
    r = svc.concept_merge(a, b)
    assert _of(svc, a)["done"] is None
    svc.concept_unmerge(r["undo"])
    assert _of(svc, a)["done"]["since"] == 0 and _of(svc, b)["done"]


def test_the_route(svc, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    a = _teach(svc, "From above", False)
    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)
    api = TestClient(app_mod.create_app(svc.cfg))
    assert api.post(f"/api/concepts/{a}/done", json={"done": True}).status_code == 200 and _of(svc, a)["done"]
    assert api.post(f"/api/concepts/{a}/done", json={"done": False}).json()["done"] is None
    svc.concept_create("Mirror")
    assert api.post("/api/concepts/mirror/done", json={"done": True}).status_code == 400
    assert api.post("/api/concepts/nope/done", json={"done": True}).status_code == 404
