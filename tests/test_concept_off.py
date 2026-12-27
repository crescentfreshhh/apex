"""Turning a concept off while you work on it: nothing goes by it, and nothing about it is lost."""

import json
import threading
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

import peaks.web.concepts as C  # noqa: E402
from test_concept_grades import flat, graded, look  # noqa: E402,F401
from test_concept_own_lists import lib as own  # noqa: E402,F401
from test_concept_sides import _files, _marks, _teach, svc  # noqa: E402,F401
from test_concept_views import lib as arrived  # noqa: E402,F401

lib = own                                       # (what `graded` is built on)


def _of(s, slug):
    return next(c for c in s.concepts() if c["slug"] == slug)


def test_off_and_on_again_leaves_it_as_it_was(svc):  # noqa: F811
    a = _teach(svc, "From above", False)
    svc.concept_strict(a, 2), svc.concept_bucket(a, "action")
    was, sid = _of(svc, a), next(s for s in ("f20", "f0", "f1") if svc.scene_concepts(s)["strips"])
    strips, sources, files = svc.scene_concepts(sid), svc.board_sources(), _files(svc._state_dir())
    said = svc._cx_reg_path().read_text()
    assert was["off"] is False and svc.concept_on(a, True)["off"] is False and _files(svc._state_dir()) == files      # already on
    assert svc.concept_on("From above", False) == {"slug": a, "off": True, "done": None}
    before = _files(svc._state_dir())
    assert {**_of(svc, a), "off": False} == was
    assert not svc.scene_concepts(sid)["strips"] and not svc.board_sources()["concepts"] and svc._cx_in_use() == []
    assert _files(svc._state_dir()) == before                                       # looking writes nothing
    assert svc.concept_board(a)[1] and svc.trained_concepts()                       # its own results are still there
    svc.concept_on(a, True)
    assert _of(svc, a) == was and svc.scene_concepts(sid) == strips and svc.board_sources() == sources
    assert json.loads(svc._cx_reg_path().read_text()) == json.loads(said)


def test_it_can_be_taught_while_off_and_stays_off(svc):  # noqa: F811
    a = _teach(svc, "From above", False)
    svc.concept_on(a, False)
    svc.concept_label(a, "kf20", 24.0, 1, scene_id="f20")
    svc.concept_train(a), svc.concept_strict(a, 1), svc.concept_rename(a, "Seen from above")
    svc.__dict__.pop("_cx_reg_mem", None)
    c = _of(svc, a)
    assert c["off"] and c["trained"] and c["strict"] == 1 and json.loads(svc._cx_reg_path().read_text())[a]["off"] is True
    empty = svc.concept_create("Mirror")["slug"]
    with pytest.raises(ValueError):
        svc.concept_on(empty, False)
    with pytest.raises(LookupError):
        svc.concept_on("nothing like it", False)


def test_done_and_off_never_go_together(svc):  # noqa: F811
    a = _teach(svc, "From above", False)
    svc.concept_done(a, True), svc.concept_on(a, False)
    assert _of(svc, a)["off"] and _of(svc, a)["done"] is None
    assert svc.concept_done(a, False)["off"] and _of(svc, a)["off"]                 # reopening isn't turning on
    svc.concept_done(a, True)
    assert not _of(svc, a)["off"] and _of(svc, a)["done"]


def test_a_merge_keeps_the_kept_ones_own_setting(svc):  # noqa: F811
    a, b = _teach(svc, "From above", False), svc.concept_create("Overhead")["slug"]
    _marks(svc, b, "f", 1, range(12, 18), 1)
    _marks(svc, b, "f", 3, range(18, 24), 0)
    svc.concept_train(b)
    svc.concept_on(b, False)
    r = svc.concept_merge(a, b)
    assert not _of(svc, a)["off"]
    svc.concept_unmerge(r["undo"])
    assert _of(svc, b)["off"] and not _of(svc, a)["off"]


def test_new_scenes_performers_and_recipes(arrived):  # noqa: F811
    s = arrived
    r = s.recipe_save("Mix", ["a"], ["b"])["id"]
    only = s.recipe_save("Only B", ["b"])["id"]
    s.arrivals_run()
    end = time.monotonic() + 20
    while s.recipe_board(r)["pending"] and time.monotonic() < end:           # its concepts are scored behind the scenes
        time.sleep(0.02)
    all_, board, top = s.arrivals()["items"], s.recipe_board(r)["hits"], s._new_counts("concepts")
    for x in s._new_concepts():
        s._hl_concept_scores(x["slug"], compute=True)
    order = s.performers_by_concept("a")["order"]
    assert {x["id"] for x in all_} == {r, only, "a", "b"} and top["a"] and order and board
    s.concept_on("a", False)
    assert {x["id"] for x in s.arrivals()["items"]} == {only, "b"}                 # at once, from what was matched before
    assert _of(s, "a")["new"] == 0 and s.performers_by_concept("a")["order"] == {}
    for kind, i in (("concept", "a"), ("recipe", r)):
        with pytest.raises(LookupError):
            s.arrivals_play(kind, i)
    views = {x["id"]: x["paused"] for x in s.recipes()}
    assert views == {r: ["A"], only: []}
    p = s.recipe_play(r)
    assert not p["items"] and not p["pending"] and p["note"].startswith("Paused: “A” is off")
    assert s.recipe_preview(["a"], ["b"])["paused"] == ["A"]
    for args in ((r,), (None, ["b"], ["a"])):                                       # as a “without” too
        with pytest.raises(LookupError, match="is off"):
            s.recipe_board(*args)
    assert [x["key"] for x in s.board_sources()["recipes"]] == [only]
    assert s.arrivals()["stale"] and s.arrivals_run() and not s.arrivals()["stale"]
    s.concept_on("a", True)
    s.arrivals_run()
    assert s.arrivals()["items"] == all_ and s.recipe_board(r)["hits"] == board and s.performers_by_concept("a")["order"] == order


def test_findings_leave_it_out(arrived):  # noqa: F811
    s = arrived
    c = {"concepts": ["a"], "frames": []}
    s._fnd_path().parent.mkdir(parents=True, exist_ok=True)
    s._fnd_path().write_text(json.dumps({"more": [c, {**c, "concepts": ["a", "b"]}, {**c, "concepts": ["b"]}], "less": [c]}))
    assert len(s.findings()["more"]) == 3
    s.concept_on("a", False)
    d = s.findings()
    assert [x["names"] for x in d["more"]] == [["B"]] and d["less"] == [] and "A" not in d["left_out"] and d["taught"] == 1


@flat
def test_suggested_grades_stop_counting_it_at_once(graded, monkeypatch):  # noqa: F811
    s = graded
    s.concept_grades_run()
    s.train_tier_model()
    with_, m, slug = look(s), s._tier_model_state()["model"], s._cx_slug_of("P0")
    ver, table = s._cxg_ver(m), s._cxg_path().read_bytes()
    assert m.concepts and isinstance(ver, tuple)
    armed = []
    monkeypatch.setattr(threading.Timer, "start", lambda self: armed.append(self))
    s.concept_on(slug, False)
    assert s._cxg_ver(m) != ver and slug not in {x["slug"] for x in s._new_concepts()}
    P = np.array([[.2, .3, .5]] * 400)
    rows = s._cxg_rows([slug, s._cx_slug_of("P1")], [str(i) for i in range(400)])
    assert np.isnan(rows[:, 0]).all() and np.isfinite(rows[:, 1]).any()
    step = m.concepts["step"]
    A = s._cxg_rows(step.slugs, [str(i) for i in range(400)])
    assert np.allclose(s._cxg_apply(m, [str(i) for i in range(400)], P), step.apply(P, A)) and look(s) != with_
    assert not s.concept_grades_run() and s._cxg_path().read_bytes() == table       # what it worked out is kept
    assert all(f["name"] != "P0" for g in s.tier_explain("450")["groups"] if g["group"] == "concepts" for f in g["features"] if f["push"])
    s.concept_on(slug, True)
    assert s._cxg_ver(m) == ver and look(s) == with_                                # and it's back as it was

    s.concept_on(slug, False)                                                       # learned again without it
    seen, real = [], s._cxg_rows
    monkeypatch.setattr(s, "_cxg_rows", lambda slugs, *a, **k: seen.append(slugs) or real(slugs, *a, **k))
    rep = s.train_tier_model()
    assert rep["concepts"] == 2 and slug not in seen[0]
    s.asked.clear()                                                                 # by itself, once, and never on top of another
    t = [x for x in armed if x.function.__name__ == "run"][-1]
    s._tier_training = True
    n = len(armed)
    t.function()
    assert s.asked == [] and len(armed) == n + 1 and armed[-1].interval == C.WARM_AFTER
    s._tier_training = False
    armed[-1].function()
    for th in threading.enumerate():
        if th.name == "peaks-tier-train":
            th.join()
    assert s.asked == ["train"]


@flat
def test_all_of_them_off_is_the_grade_model_alone(graded):  # noqa: F811
    s = graded
    s.train_tier_model()
    plain = look(s)
    s.concept_grades_run()
    for c in s._visual_concepts():
        s.concept_on(c["slug"], False)
    rep = s.train_tier_model()
    assert not rep.get("concepts_waiting") and not rep.get("use_concepts")
    assert {k: v["tier"] for k, v in look(s).items()} == {k: v["tier"] for k, v in plain.items()}


def test_the_route(svc, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    a = _teach(svc, "From above", False)
    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)
    api = TestClient(app_mod.create_app(svc.cfg))
    assert api.post(f"/api/concepts/{a}/on", json={"on": False}).json()["off"] and _of(svc, a)["off"]
    assert api.post(f"/api/concepts/{a}/on", json={}).status_code == 400 and _of(svc, a)["off"]
    assert api.post(f"/api/concepts/{a}/on", json={"on": True}).json()["off"] is False
    assert api.post("/api/concepts/nope/on", json={"on": True}).status_code == 404
    svc.concept_create("Mirror")
    assert api.post("/api/concepts/mirror/on", json={"on": False}).status_code == 400
