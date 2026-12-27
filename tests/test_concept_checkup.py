"""Strictness, the check-up of your marks, and two concepts into one."""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from fastapi.testclient import TestClient  # noqa: E402

import peaks.web.app as app_mod  # noqa: E402
from peaks.labels import LabelStore  # noqa: E402
from peaks.web.cxcheckup import doubts, drifted, shown  # noqa: E402
from test_concept_rename import _teach  # noqa: E402
from test_concept_sides import N, svc  # noqa: E402,F401


def _marks(seed, n=240, flip=0.0, D=96):
    r = np.random.default_rng(seed)
    c = r.standard_normal(D)
    c /= np.linalg.norm(c)
    y, g = r.integers(0, 2, n), r.integers(0, n // 2, n)
    X = r.standard_normal((n // 2, D))[g] * 0.6 + r.standard_normal((n, D)) * 0.5
    X += np.outer(np.where(y == 1, 1, -1) * (0.4 + r.gamma(2, 0.5, n)) * 5 - X @ c, c)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    bad = r.random(n) < flip
    return X.astype(np.float32), np.where(bad, 1 - y, y), g, bad


def test_wrong_marks_are_found_and_good_ones_left_alone():
    asked = right = there = 0
    for s in range(8):
        X, y, g, bad = _marks(s, flip=0.05)
        d = doubts(X, y, g) >= 0.8
        asked, right, there = asked + d.sum(), right + (d & bad).sum(), there + bad.sum()
        X, y, g, _ = _marks(50 + s)
        assert (doubts(X, y, g) >= 0.8).sum() == 0
    assert right >= 0.95 * asked and right >= 0.6 * there


def test_drift_is_two_different_things_not_a_wider_one():
    r = np.random.default_rng(0)
    e = np.eye(64, dtype=np.float32)
    f = lambda *ks: np.stack([sum(e[k] for k in ks) * 3 + r.standard_normal(64) * 0.4 for _ in range(40)])  # noqa: E731
    y, g, ts = np.r_[np.ones(80, int), np.zeros(60, int)], np.arange(140), np.arange(140.0)
    no = np.concatenate([f(3), f(4)[:20]])
    assert drifted(np.concatenate([f(1), f(2), no]), y, g, ts)                     # mirrors, then beaches
    assert not drifted(np.concatenate([f(1), f(1, 2), no]), y, g, ts)
    assert not drifted(np.concatenate([f(1), f(1), no]), y, g, ts)


def test_the_middle_changes_nothing():
    p = np.linspace(0, 1, 101, dtype=np.float32)
    assert shown(p, 0) is p
    for v in (-5, -1, 1, 5):
        q = shown(p, v)
        assert (np.diff(q) > 0).all() and q[0] == 0 and q[-1] == 1 and ((q < p)[1:-1] if v > 0 else (q > p)[1:-1]).all()


@pytest.fixture
def two(svc, monkeypatch):  # noqa: F811
    """A and B, taught, with scores that go up from scene to scene."""
    for n, k in (("A", 0), ("B", 20)):
        _teach(svc, n, yes=k, no=30)
    idx = svc.index()
    svc._index = {svc._model_name(): idx}
    p = {s: np.full(idx.size, 0.05, np.float32) for s in "ab"}
    for i in range(N):
        a, _ = idx._key_rows[idx.sid_key[f"f{i}"]]
        p["a"][a + 5:a + 7] = p["b"][a + 7:a + 9] = (i + 0.5) / N
        p["b"][a + 5:a + 7] = 0.4
    gen = (getattr(idx, "gen", id(idx)), None)
    fill = lambda: svc.__dict__.setdefault("_cx_cache", {}).update({s: (gen, p[s], None) for s in p})  # noqa: E731
    fill()
    monkeypatch.setattr(type(svc), "_cx_frame_probs", lambda self, s: p[s])
    return svc, p


def test_strictness_moves_every_place_the_same_way(two):
    s, p = two
    n = {}
    for v in (0, -4, 4):
        s.concept_strict("a", v)
        got = s.concept_found("a")[1]["scenes"]
        n[v] = got
        rcp = s._rcp_match(["a"], [])
        look = s.concept_strict_look("a")
        assert got == next(x["scenes"] for x in look["steps"] if x["v"] == v) and look["strict"] == v
        assert len(rcp["scenes"]) == got
        assert next(c for c in s.concepts() if c["slug"] == "a")["strict"] == v
    assert n[4] < n[0] < n[-4]
    s.concept_strict("a", 0)
    assert "strict" not in s._cx_reg()["a"] and s.concept_found("a")[1]["scenes"] == n[0]
    assert s._rcp_probs("a") is p["a"]                       # what teaching goes by never moved
    s.concept_strict("a", 99)
    assert s._cx_strict("a") == 5


def test_strictness_never_empties_a_concept_and_an_empty_board_says_why(two, monkeypatch):
    s, p = two
    svc_ = lambda **k: s.concept_board("a", **k)  # noqa: E731
    full = p["a"].copy()
    assert "eased" not in svc_()[2] and "why" not in svc_()[2]
    p["a"] *= 0.85 / full.max()                              # taught well, yet never above 85% sure
    s.concept_strict("a", 5)
    assert not (shown(p["a"], 5) > 0.5).any()
    _, hits, found = svc_()
    assert found["eased"] == 2 and 0 < found["scenes"] < N and len(hits) == found["moments"]     # notch 3: 82% is enough
    assert all(h.score > 0.5 for h in hits) and s._cx_strict("a") == 5                          # your setting stays
    s.concept_strict("a", 0)
    assert svc_(min_score=0.99)[2]["why"].startswith("Nothing is as sure as the 99%")
    p["a"][:] = full * 0.4 / full.max()
    assert "40% sure" in svc_()[2]["why"]
    p["a"][:] = full
    monkeypatch.setattr(type(s), "_cx_vr_scenes", lambda self: frozenset(f"f{i}" for i in range(N)) | frozenset(f"v{i}" for i in range(N)))
    assert "any flat scenes" in svc_()[2]["why"]


def test_strictness_shows_the_last_frames_that_still_make_it(two):
    s, p = two
    step = next(x for x in s.concept_strict_look("a")["steps"] if x["v"] == 0)
    idx = s.index()
    at = [float(p["a"][idx._key_rows[f["key"]][0] + 5]) for f in step["edge"]]
    assert len(at) == 4 and all(0.5 < x < 0.7 for x in at) and at == sorted(at)
    s._cx_cache.clear()
    s._rcp_warm = lambda slugs: None
    assert s.concept_strict_look("a")["pending"]


def _found(s, **c):
    import json

    s._cku_path().parent.mkdir(parents=True, exist_ok=True)
    s._cku_path().write_text(json.dumps({"at": 1, "osig": "x", **c}))


def _of(s, slug):
    return {(x.key, round(x.time, 2)): x.label for x in s._cx_store().for_profile(slug)}


def test_answers_switch_marks_remember_the_rest_and_undo(two):
    s, _ = two
    before = _of(s, "a")
    m = [[k, t, v] for (k, t), v in before.items()]
    yes, no = next(x for x in m if x[2]), [x for x in m if not x[2]]
    _found(s, concepts={"a": {"sig": "", "odd": [yes, no[0]], "pairs": [[yes, no[1]]], "drift": True}}, same=[["a", "b", 0.9]])
    c = s.concepts_checkup()
    assert [len(c["concepts"][0][k]) for k in ("odd", "pairs")] == [2, 1] and c["concepts"][0]["drift"] and c["same"][0]["share"] == 0.9
    assert {x["slug"]: x["fix"] for x in s.concepts()} == {"a": 5, "b": 1}
    r = s.concept_checkup_answer("a", no=[yes[:2]], fine=[no[0]])
    assert _of(s, "a")[tuple(yes[:2])] == 0 and r["turned"] == 1
    c = s.concepts_checkup()["concepts"][0]                    # answered, changed or fine: not asked again
    assert not c["odd"] and not c["pairs"] and c["drift"]
    d = s.concept_checkup_answer("a", drift_ok=True)
    assert not s.concepts_checkup()["concepts"]
    s.concept_checkup_answer("a", **{k: v for k, v in d["undo"].items() if k != "slug"})
    assert s.concepts_checkup()["concepts"][0]["drift"]
    s.concept_checkup_answer("a", **{k: v for k, v in r["undo"].items() if k != "slug"})
    assert _of(s, "a") == before and len(s.concepts_checkup()["concepts"][0]["odd"]) == 2
    s.concepts_apart("b", "a")
    assert not s.concepts_checkup()["same"]
    s.concepts_apart("b", "a", same=True)
    assert s.concepts_checkup()["same"] and not s.concepts_checkup(vr=True)["same"]


def test_merge_and_apart_again(two):
    s, p = two
    s.recipe_save("Mix", ["b"], [])
    s.recipe_save("Both", ["a", "b"], [])
    s.concept_bucket("a", "looks"), s.concept_bucket("b", "outfit")
    a, b, reg, rcp = _of(s, "a"), _of(s, "b"), s._cx_reg()["b"], s._rcp_all()
    dates = {(x.key, x.time): x.ts for x in s._cx_store().for_profile("b")}
    r = s.concept_merge("a", "b")
    assert s._cx_reg()["a"]["bucket"] == "looks" and _of(s, "a") == {**b, **a} and "b" not in s._cx_reg() and not _of(s, "b")
    assert [[q["slug"] for q in x["with"]] for x in s._rcp_all().values()] == [["a"], ["a"]]
    s.concept_unmerge(r["undo"])
    assert _of(s, "a") == a and _of(s, "b") == b and s._rcp_all() == rcp
    assert {(x.key, x.time): x.ts for x in s._cx_store().for_profile("b")} == dates
    assert {k: v for k, v in s._cx_reg()["b"].items() if k != "report"} == {k: v for k, v in reg.items() if k != "report"}
    with pytest.raises(LookupError):
        s.concept_unmerge(r["undo"])
    s.recipe_save("Not", ["a"], ["b"])
    with pytest.raises(ValueError):
        s.concept_merge("a", "b")
    with pytest.raises(ValueError):
        s.concept_merge("a", "a")


def test_found_in_the_background_and_only_what_changed(two, monkeypatch):
    s, p = two
    idx = s.index()
    k = [f"k{i}" for i in range(3)] if "k0" in idx._key_rows else sorted(idx._key_rows)[:3]
    a, _ = idx._key_rows[k[0]]
    with LabelStore.editing(s._cx_labels_path()) as st:          # two moments of one scene, the same picture
        st.remove("a")
        for i, key in enumerate(sorted(idx._key_rows)[:12]):
            r0 = idx._key_rows[key][0]
            st.add(key, float(idx.times[r0]), i % 2, "a", scene_id=str(i))
    looked = []
    real = type(s)._cku_look
    monkeypatch.setattr(type(s), "_cku_look", lambda self, i, slug, m, near: (looked.append(slug), real(self, i, slug, m, near))[1])
    monkeypatch.setattr(type(s), "_hl_concept_sig", lambda self, slug: "x")
    p["b"][:] = p["a"]
    monkeypatch.setattr(type(s), "_cx_standing", lambda self, v, a, b: {"reliability": "taught well", "accuracy": 0.9})
    assert s.checkups_run() and sorted(looked) == ["a", "b"] and not s.checkups_run()
    assert s._cku_read()["same"] and s._cku_read()["same"][0][:2] == ["a", "b"]
    s.concept_label("b", sorted(idx._key_rows)[20], 0.0, 1, scene_id="z")
    looked.clear()
    assert s.concepts_checkup()["stale"] and s.checkups_run() and looked == ["b"]


def test_the_pages(two, monkeypatch):
    s, _ = two
    monkeypatch.setattr(app_mod, "Service", lambda *a, **k: s)
    c = TestClient(app_mod.create_app(s.cfg))
    assert c.post("/api/concepts/a/strict", json={"value": 2}).json()["strict"] == 2
    assert c.get("/api/concepts/a/strict").json()["strict"] == 2 and c.get("/api/concepts/nope/strict").status_code == 404
    assert c.get("/api/concepts-checkup").json()["concepts"] == []
    r = c.post("/api/concepts-merge", json={"keep": "a", "gone": "b"}).json()
    assert r["name"] == "A" and c.post("/api/concepts-merge", json={"undo": r["undo"]}).json()["back"] == "b"
    assert c.post("/api/concepts-merge", json={"keep": "a", "gone": "a"}).status_code == 400
    assert c.post("/api/concepts-checkup", json={"a": "a", "b": "b"}).json()["apart"]
    assert c.post("/api/concepts-checkup", json={"slug": "a", "fine": [["k", 1, 1]]}).json()["turned"] == 0


def test_taking_a_merge_apart_keeps_a_newer_answer(two):
    s, p = two
    b = _of(s, "b")
    had = set(_of(s, "a"))
    (k, t), was = next((at, v) for at, v in b.items() if at not in had)
    r = s.concept_merge("a", "b")
    s.concept_label_many("a", [{"key": k, "t": t, "label": 1 - was}])
    s.concept_unmerge(r["undo"])
    assert _of(s, "a")[(k, t)] == 1 - was and _of(s, "b") == b
