"""What makes a Légendaire: it finds what's there, and nothing when there's nothing."""

import itertools

import numpy as np
import pytest

pytest.importorskip("sklearn")

from peaks.web.findings import find  # noqa: E402
from test_concept_sides import N, svc  # noqa: E402,F401

K = 14


def _library(seed, plant=True, n=900):
    """Scenes by ~200 performers with 14 concepts at random. Planted: concept 0 is three times as common in
    Légendaires, and 1 with 2 together matter where neither does alone. Performers have their own habits."""
    r = np.random.default_rng(seed)
    who = np.minimum(r.geometric(0.012, n) - 1, 199)
    who = np.unique(who, return_inverse=True)[1]
    y = (r.random(n) < np.clip(0.3 + 0.25 * r.standard_normal(who.max() + 1)[who], 0.05, 0.9)).astype(np.int8)
    length = r.integers(60, 400, n)
    base = np.clip(r.uniform(0.05, 0.4, K) + 0.12 * r.standard_normal((who.max() + 1, K)), 0.01, 0.9)[who]
    ones = r.random((n, K)) < np.clip(base * (0.5 + length / 260)[:, None], 0, 0.95)       # longer scenes show more
    pairs = list(itertools.combinations(range(K), 2))
    both = np.stack([ones[:, i] & ones[:, j] & (r.random(n) < 0.6) for i, j in pairs], axis=1)
    if plant:
        ones[:, 0] = r.random(n) < np.where(y == 1, 0.45, 0.15)
        c = pairs.index((1, 2))
        ones[:, 1], ones[:, 2] = r.random(n) < 0.5, r.random(n) < 0.5
        both[:, c] = ones[:, 1] & ones[:, 2] & (r.random(n) < np.where(y == 1, 0.9, 0.25))
        for k, (i, j) in enumerate(pairs):
            both[:, k] &= ones[:, i] & ones[:, j]
    return np.concatenate([ones, both], axis=1), y, length, who, pairs


def test_what_is_planted_is_found():
    hit = 0
    for seed in range(20):
        X, y, ln, who, pairs = _library(seed)
        more, _ = find(X, y, ln, who, pairs)
        got = {m["col"] for m in more}
        hit += {0, K + pairs.index((1, 2))} <= got
        stray = [c for c in got if 0 not in ((c,) if c < K else pairs[c - K]) and c != K + pairs.index((1, 2))]
        assert len(stray) <= 1
    assert hit >= 18


def test_nothing_is_found_where_there_is_nothing():
    wrong = 0
    for seed in range(20):
        more, less = find(*_library(100 + seed, plant=False))
        wrong += bool(more or less)
    assert wrong <= 2


def test_one_performer_cannot_make_a_finding():
    X, y, ln, who, pairs = _library(7, plant=False)
    k = np.flatnonzero(who != 0)[:60]
    who[k], y[k], X[k, 3] = 0, 1, True                                     # 60 Légendaires by one performer, all with it
    X[:, 3] &= (who == 0) | (np.arange(len(y)) % 5 == 0)
    assert 3 not in {m["col"] for m in find(X, y, ln, who, pairs)[0]}


def test_length_alone_is_not_a_finding():
    r = np.random.default_rng(3)
    n = 1200
    ln = r.integers(50, 500, n)
    y = (r.random(n) < ln / 600).astype(np.int8)                           # your Légendaires are longer
    X = r.random((n, 6)) < (ln / 700)[:, None]                             # and longer scenes show more of everything
    more, less = find(X, y, ln, r.integers(0, 300, n), [])
    assert not less and not [m for m in more if m["in"] / max(m["others"], 0.01) > 1.5]


@pytest.fixture
def lib(svc, monkeypatch):  # noqa: F811
    """30 flat scenes graded half and half; A shows in every Légendaire, B in every scene."""
    import peaks.web.findings as F

    monkeypatch.setattr(F, "NEED", 10)
    idx = svc.index()
    svc._index = {svc._model_name(): idx}
    p = {}
    for n in "AB":
        s = svc.concept_create(n)["slug"]
        p[s] = np.full(idx.size, 0.1, np.float32)
        for i in range(N):
            a, _ = idx._key_rows[idx.sid_key[f"f{i}"]]
            p[s][a + 5] = 0.9 if n == "B" or i % 2 else 0.1
    svc.concept_create("Untaught")
    asked = []
    monkeypatch.setattr(type(svc), "_cx_frame_probs", lambda self, s: (asked.append(s), p[s])[1])
    monkeypatch.setattr(type(svc), "_hl_concept_sig", lambda self, s: "x")
    real = type(svc)._visual_concepts
    monkeypatch.setattr(type(svc), "_visual_concepts", lambda self: [{**c, "trained": c["slug"] in p, "reliability": "taught well" if c["slug"] in p else "checking"} for c in real(self)])
    return svc, asked


def test_worked_out_once_and_again_when_grades_change(lib, monkeypatch):
    s, asked = lib
    assert s.findings()["stale"] and not s.findings()["ready"]
    assert s.findings_run() and not s.findings_run()
    d = s.findings()
    assert [m["names"] for m in d["more"]] == [["A"]] and d["left_out"] == ["Untaught"] and not d["stale"]
    m = d["more"][0]
    assert m["in"] == 1 and m["others"] == 0 and len(m["frames"]) == 3 and all(f["t"] == 10.0 and int(f["scene_id"][1:]) % 2 for f in m["frames"])
    s.concept_rename("a", "Alpha")
    assert s.findings()["more"][0]["names"] == ["Alpha"]
    asked.clear()
    rows = [{**r, "tier": "rejected"} if r["scene_id"] == "f1" else r for r in s._catalogue_all()]
    monkeypatch.setattr(type(s), "_catalogue_all", lambda self: rows)
    assert s.findings()["stale"] and s.findings_run() and set(asked) <= {"a"}      # only its pictures: the frames weren't read again
    s.concept_delete("a")
    assert s.findings()["more"] == []


def test_too_little_to_go_on_says_how_much(lib, monkeypatch):
    import peaks.web.findings as F

    s, _ = lib
    monkeypatch.setattr(F, "NEED", 60)
    s.findings_run()
    d = s.findings()
    assert (d["best"], d["others"], d["need"], d["more"]) == (15, 15, 60, [])


def test_a_recipe_is_a_megaboard_channel(svc, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod
    from test_concept_rename import _teach

    for n, k in (("A", 0), ("B", 20)):
        _teach(svc, n, yes=k, no=30)
    svc._index = {svc._model_name(): svc.index()}
    for s in "ab":
        svc._cx_frame_probs(s)
    r = svc.recipe_save("Mix", ["a"], ["b"])
    monkeypatch.setattr(app_mod, "Service", lambda *a, **k: svc)
    c = TestClient(app_mod.create_app(svc.cfg))
    assert c.get("/api/board/sources").json()["recipes"] == [{"key": r["id"], "label": "Mix"}]
    d = c.get(f"/api/board/recipe?id={r['id']}").json()
    play = svc.recipe_play(r["id"])
    assert d["name"] == "Mix" and d["found"]["scenes"] == play["total"] and {x["scene_id"] for x in d["items"]} == {x["scene_id"] for x in play["items"]}
    assert len({x["scene_id"] for x in d["items"][:d["found"]["scenes"]]}) == d["found"]["scenes"]       # everyone's best first
    assert c.get("/api/board/recipe?with=a,b").json()["name"] == "A + B"
    assert c.get("/api/board/recipe?id=nope").status_code == 404 and c.get("/api/board/recipe").status_code == 400
    svc._cx_cache.clear()
    assert c.get(f"/api/board/recipe?id={r['id']}").json()["pending"]
    svc.concept_delete("b")
    assert c.get("/api/board/sources").json()["recipes"] == []
