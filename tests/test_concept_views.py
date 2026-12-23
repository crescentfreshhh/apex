"""New scenes that match your concepts and recipes, and performers by concept."""

import datetime as dt

import numpy as np
import pytest

pytest.importorskip("sklearn")

from fastapi.testclient import TestClient  # noqa: E402

import peaks.web.app as app_mod  # noqa: E402
from test_concept_rename import _teach  # noqa: E402
from test_concept_sides import N, svc  # noqa: E402,F401

ago = lambda d: (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=d)).isoformat()  # noqa: E731


@pytest.fixture
def lib(svc, monkeypatch):  # noqa: F811
    """A and B taught. f0–f9 were added yesterday and aren't graded, f10 and f11 a month ago; the
    rest is graded. Three flat scenes each for ten performers; p0's and p1's show A the most."""
    for n, k, no in (("A", 0, 20), ("B", 20, 0)):
        _teach(svc, n, yes=k, no=no)
    svc._index = {svc._model_name(): svc.index()}
    rows = [dict(r) for r in svc._catalogue_all()]
    for r in rows:
        s, i = r["scene_id"][0], int(r["scene_id"][1:])
        r["performer_ids"] = [f"p{i % 10}"] if s == "f" else ["vr"]
        r["created_at"] = ago(1 if i < 10 else 30)
        if i < 12:
            r["tier"] = "unreviewed"
    monkeypatch.setattr(type(svc), "_catalogue_all", lambda self: rows)
    monkeypatch.setattr(type(svc), "_stash_performers", lambda self, refresh=False: [{"id": f"p{i}", "name": f"P{i}"} for i in range(10)])
    real = type(svc)._visual_concepts
    monkeypatch.setattr(type(svc), "_visual_concepts", lambda self: [{**c, "reliability": "taught well"} for c in real(self)])
    svc._rows = rows
    return svc


def test_new_scenes_match_as_the_recipe_would(lib):
    s = lib
    r = s.recipe_save("Mix", ["a"], ["b"])
    assert s.arrivals()["items"] == [] and s.arrivals()["stale"]
    assert s.arrivals_run() and not s.arrivals_run()
    d = s.arrivals()
    assert not d["stale"] and d["items"][0]["kind"] == "recipe" and d["items"][0]["name"] == "Mix"
    for slug in "ab":
        s._cx_frame_probs(slug)
    for kind, i, w, n in (("recipe", r["id"], ["a"], ["b"]), ("concept", "a", ["a"], []), ("concept", "b", ["b"], [])):
        full = {x[0]: x for x in s._rcp_match(w, n)["scenes"] if int(x[0][1:]) < 10}
        got = s.arrivals_play(kind, i)
        assert {x["scene_id"] for x in got["items"]} == set(full) and full
        assert all(x["hl_start"] == full[x["scene_id"]][3][0] for x in got["items"])
        assert next(x["n"] for x in d["items"] if x["id"] == i) == len(full)
    assert all(x["scene_id"][0] == "f" for x in s.arrivals_play("concept", "a")["items"])
    assert s.recipes()[0]["new"] == d["items"][0]["n"] and {c["slug"]: c["new"] for c in s.concepts()}["a"] == next(x["n"] for x in d["items"] if x["id"] == "a")


def test_graded_old_and_strict_ones_drop_out(lib):
    s = lib
    s.arrivals_run()
    n = lambda: {x["id"]: x["n"] for x in s.arrivals()["items"]}  # noqa: E731
    was = n()["a"]
    sid = s.arrivals_play("concept", "a")["items"][0]["scene_id"]
    row = next(r for r in s._rows if r["scene_id"] == sid)
    row["tier"] = "rejected"
    assert n()["a"] == was - 1
    row.update(tier="unreviewed", created_at=ago(20))
    assert n()["a"] == was - 1
    row["created_at"] = "not a date"
    assert n()["a"] == was - 1
    row["created_at"] = ago(2)
    s.concept_strict("a", 5)
    assert s.arrivals()["stale"] and s.arrivals_run() and n().get("a", 0) <= was
    for r in s._rows:
        r["tier"] = "exceptionnelle" if r["tier"] == "unreviewed" else r["tier"]
    assert s.arrivals()["items"] == []
    with pytest.raises(LookupError):
        s.arrivals_play("concept", "a")


def _scores(s, monkeypatch, sc):
    real = type(s)._visual_concepts
    cs = [{**real(s)[0], "slug": c, "name": c.upper()} for c in sc]
    monkeypatch.setattr(type(s), "_new_concepts", lambda self: cs)
    monkeypatch.setattr(type(s), "_hl_concept_scores", lambda self, c, compute=False: sc.get(c))
    s.__dict__.pop("_cv_tab", None)


def test_strongest_and_same_mix(lib, monkeypatch):
    s = lib
    r = np.random.default_rng(0)
    base = {c: {f"f{i}": 0.1 + 0.1 * r.random() for i in range(N)} for c in "abcd"}
    for i in range(N):
        if i % 10 < 2:
            base["a"][f"f{i}"] = base["c"][f"f{i}"] = 0.9
        if i % 10 == 5:
            base["b"][f"f{i}"] = 0.9
    _scores(s, monkeypatch, base)
    d = s.performer_concepts("p0")
    assert d["scenes"] == 3 and d["strong"][0]["slug"] == "a" and d["strong"][0]["above"] >= 0.85 and d["strong"][0]["thumb"]
    assert d["same"][0]["id"] == "p1" and set(d["same"][0]["both"]) == {"A", "C"}
    assert "a" not in {x["slug"] for x in s.performer_concepts("p5")["strong"]}
    order = s.performers_by_concept("b")["order"]
    assert max(order, key=order.get) == "p5" and "vr" not in order
    got = s.performer_concept_play("p0", "a")
    assert got["label"] == "P0 · A" and {x["scene_id"] for x in got["items"]} <= {"f0", "f10", "f20"} and all(x["hl_at"] for x in got["items"])


def test_more_scenes_alone_is_not_strength(lib, monkeypatch):
    """Everyone's scenes are alike: having thirty of them says nothing."""
    s, r = lib, np.random.default_rng(2)
    top = 0
    for _ in range(40):
        for x in s._rows:
            i = int(x["scene_id"][1:])
            if x["scene_id"][0] == "f":
                x["performer_ids"] = ["p0"] if i < 12 else [f"p{1 + i % 6}"]
        _scores(s, monkeypatch, {"a": {f"f{i}": float(r.random()) for i in range(N)}})
        order = s.performers_by_concept("a")["order"]
        top += order["p0"] == max(order.values())
    assert top <= 14                                       # one of seven: by luck about 6 in 40


def test_too_few_scenes_says_so_and_the_pages(lib, monkeypatch):
    s = lib
    next(r for r in s._rows if r["scene_id"] == "f3")["performer_ids"] = ["p77"]
    _scores(s, monkeypatch, {"a": {f"f{i}": 0.5 for i in range(N)}})
    d = s.performer_concepts("p77")
    assert (d["scenes"], d["need"], d["strong"], d["same"]) == (1, 3, [], [])
    monkeypatch.setattr(app_mod, "Service", lambda *a, **k: s)
    c = TestClient(app_mod.create_app(s.cfg))
    s.arrivals_run()
    first = c.get("/api/arrivals").json()["items"][0]
    assert c.get(f"/api/arrivals/play?kind={first['kind']}&id={first['id']}").json()["total"] == first["n"]
    assert c.get("/api/arrivals/play?kind=recipe&id=no").status_code == 404 and c.get("/api/arrivals/play?kind=x&id=no").status_code == 400
    assert c.get("/api/performer/p1/concepts").json()["ready"] and c.get("/api/performers/by-concept?slug=a").json()["order"]
    assert c.get("/api/performer/p1/concepts/a/play").status_code == 200 and c.get("/api/performer/p99/concepts/a/play").status_code == 404
