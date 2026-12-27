"""Recipes: what a mix of concepts plays, on a library where I know the answer."""

import time

import numpy as np
import pytest

pytest.importorskip("sklearn")

from test_concept_sides import N, svc  # noqa: E402,F401


@pytest.fixture
def mix(svc, monkeypatch):  # noqa: F811
    """Three concepts, A B C, whose score I choose for every frame (40 a scene, 2 s apart)."""
    idx, p = svc.index(), {}
    for n in "ABC":
        slug = svc.concept_create(n)["slug"]
        p[slug] = np.full(idx.size, 0.1, np.float32)
        svc.__dict__.setdefault("_cx_cache", {})[slug] = ((getattr(idx, "gen", id(idx)), None), p[slug], None)
    monkeypatch.setattr(type(svc), "_cx_probe", lambda self, s: (np.zeros(1), 0.0) if s in p else None)
    svc._index = {svc._model_name(): idx}
    row = lambda sid, k: idx._key_rows[idx.sid_key[sid]][0] + k

    def put(slug, sid, *ks, v=0.9):
        for k in ks:
            p[slug][row(sid, k)] = v
    return svc, p, put


def _plays(s, w, n=()):
    r = s.recipe_play(s.recipe_save("x", w, n)["id"])
    s.recipe_delete(s.recipes()[0]["id"])
    return {x["scene_id"]: x["hl_at"] for x in r["items"]}


def test_a_match_is_one_frame_with_all_of_it_and_none_of_the_without(mix):
    s, p, put = mix
    put("a", "f0", 5); put("b", "f0", 5)                       # both at once
    put("a", "f1", 5); put("b", "f1", 30)                      # both in the scene, never together
    put("a", "f2", 5, 20); put("b", "f2", 5, 20); put("c", "f2", 5)      # C spoils one of its two moments
    assert _plays(s, ["a", "b"]) == {"f0": [10.0], "f2": [10.0, 40.0]}
    assert _plays(s, ["a", "b"], ["c"]) == {"f0": [10.0], "f2": [40.0]}
    pv = s.recipe_preview(["a", "b"], ["c"])
    assert (pv["scenes"], pv["moments"]) == (2, 2)
    assert [(x["name"], x["with"], x["scenes"]) for x in pv["parts"]] == [("A", True, 3), ("B", True, 3), ("C", False, 1)]


def test_the_weakest_part_decides_the_order_and_where_a_scene_starts(mix):
    s, p, put = mix
    put("a", "f0", 5, v=0.99); put("b", "f0", 5, v=0.55)
    put("a", "f0", 25, v=0.8); put("b", "f0", 25, v=0.8)
    put("a", "f1", 8, 9, v=0.7); put("b", "f1", 8, 9, v=0.7)
    assert [f["scene_id"] for f in s.recipe_preview(["a", "b"])["frames"]] == ["f0", "f1"]
    r = s.recipe_play(s.recipe_save("x", ["a", "b"])["id"])
    x = next(x for x in r["items"] if x["scene_id"] == "f0")
    assert x["hl_start"] == 50.0 and x["hl_at"] == [10.0, 50.0]


def test_rejects_vr_and_deleted_scenes_never_play_and_nothing_repeats(mix, monkeypatch):
    s, p, put = mix
    for i in range(N):
        put("a", f"f{i}", *range(40)); put("a", f"v{i}", *range(40))
    rows = [{**r, "tier": "rejected"} if r["scene_id"] == "f3" else r for r in s._catalogue_all()]
    monkeypatch.setattr(type(s), "_catalogue_all", lambda self: rows)
    monkeypatch.setattr(type(s), "hidden_scene_ids", lambda self: {"f4"})
    rid = s.recipe_save("All", ["a"])["id"]
    ids = [x["scene_id"] for x in s.recipe_play(rid)["items"]]
    assert sorted(ids) == sorted(f"f{i}" for i in range(N) if i not in (3, 4)) and len(ids) == len(set(ids))
    assert len({tuple(x["scene_id"] for x in s.recipe_play(rid)["items"]) for _ in range(5)}) > 1        # a fresh deal


def test_the_strongest_come_early_more_often(mix):
    s, p, put = mix
    for i in range(N):
        put("a", f"f{i}", 5, 6, v=0.95 - i * 0.01)
    rid = s.recipe_save("All", ["a"])["id"]
    place = [[x["scene_id"] for x in s.recipe_play(rid, seed=k)["items"]].index for k in range(200)]
    assert np.mean([f("f0") for f in place]) + 5 < np.mean([f(f"f{N - 1}") for f in place])


def test_your_marks_come_before_its_guess(mix):
    s, p, put = mix
    put("a", "f0", 5); put("a", "f1", 5)
    s.concept_label("a", s.index().sid_key["f0"], 10.0, 0, scene_id="f0")      # not A
    s.concept_label("c", s.index().sid_key["f1"], 10.0, 1, scene_id="f1")      # is C, whatever it guesses
    assert _plays(s, ["a"]) == {"f1": [10.0]} and _plays(s, ["a"], ["c"]) == {}


def test_a_deleted_or_renamed_concept(mix):
    s, p, put = mix
    put("a", "f0", 5); put("b", "f0", 5)
    r = s.recipe_save("Mix", ["a"], ["c"])
    s.concept_rename("a", "Alpha")
    assert s.recipes()[0]["with"][0]["name"] == "Alpha" and s.recipe_play(r["id"])["total"] == 1
    s.concept_delete("c")
    got = s.recipes()[0]
    assert got["missing"] == ["C"] and "“C” was deleted" in s.recipe_play(r["id"])["note"]
    s.concept_delete("a")
    s.concept_create("A")                                        # the id is used again by something else
    assert set(s.recipes()[0]["missing"]) == {"Alpha", "C"} and s.recipe_play(r["id"])["items"] == []
    assert s.recipe_save("Mix", ["b"], rid=r["id"])["missing"] == []


def test_what_it_refuses(mix):
    s, p, put = mix
    vr = s.concept_create("A", vr=True)["slug"]
    for w, n in ((["a"], ["a"]), ([], ["a"]), ([vr], []), (list("abcdefg"), [])):
        with pytest.raises(ValueError):
            s.recipe_save("x", w, n)
    with pytest.raises(LookupError):
        s.recipe_save("x", ["nope"])
    with pytest.raises(ValueError):
        s.recipe_save("  ", ["a"])
    a = s.recipe_save("One", ["a"])
    with pytest.raises(ValueError, match="already have"):
        s.recipe_save("one", ["b"])
    assert s.recipe_save("ONE", ["b"], rid=a["id"])["name"] == "ONE" and len(s.recipes()) == 1
    with pytest.raises(LookupError):
        s.recipe_save("Two", ["b"], rid="gone")
    s.recipe_delete(a["id"])
    assert s.recipes() == []


def test_a_new_answer_after_marks_or_teaching(mix):
    s, p, put = mix
    put("a", "f0", 5)
    assert s.recipe_preview(["a"])["scenes"] == 1
    q = p["a"].copy()
    q[s.index()._key_rows[s.index().sid_key["f7"]][0]] = 0.9
    s._cx_cache["a"] = (s._cx_cache["a"][0], q, None)            # taught again
    assert s.recipe_preview(["a"])["scenes"] == 2


def test_looking_never_scores_loads_or_writes(svc, monkeypatch, tmp_path):  # noqa: F811
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod
    import threading
    from test_concept_rename import _teach

    _teach(svc, "A")
    real, idx, on = type(svc)._cx_frame_probs, svc.index(), []
    monkeypatch.setattr(type(svc), "_cx_frame_probs", lambda self, x: (on.append(threading.current_thread().name), real(self, x))[1])
    monkeypatch.setattr(app_mod, "Service", lambda *a, **k: svc)
    c = TestClient(app_mod.create_app(svc.cfg))
    rid = c.post("/api/recipes", json={"name": "Mix", "with": ["a"], "without": []}).json()["id"]
    while svc._rcp_busy:                                         # saving it started the scoring
        time.sleep(0.01)
    svc._cx_cache.clear(); svc._index = {}                       # frames not loaded: it says so, and doesn't load them
    on.clear()
    r = c.get(f"/api/recipes/{rid}/play").json()
    assert r["pending"] and "loading" in r["note"] and c.get("/api/recipes/preview?with=a").json() == {"pending": True, "loading": True} and not on
    svc._index = {svc._model_name(): idx}
    state = lambda: {f: f.stat().st_mtime_ns for f in svc._state_dir().rglob("*") if f.is_file() and "log" not in f.name}
    was = state()
    for _ in range(100):
        r = c.get(f"/api/recipes/{rid}/play").json()
        if not r["pending"]:
            break
        time.sleep(0.05)
    assert r["items"] and all(x["hl_start"] in x["hl_at"] for x in r["items"]) and set(on) == {"peaks-recipes"}
    assert c.get("/api/recipes/preview?with=a").json()["scenes"] == r["total"]
    assert {k: v for k, v in state().items() if k in was} == was
    assert c.get("/api/recipes/nope/play").status_code == 404 and c.get("/api/recipes/preview?with=").status_code == 400
    assert c.delete(f"/api/recipes/{rid}").json()["name"] == "Mix" and c.get("/api/recipes").json() == []
