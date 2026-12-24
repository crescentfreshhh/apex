"""Find: from a frame you like to a batch like it, without saving anything until it has a name."""

import re

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("httpx")

from test_concept_sides import N, svc  # noqa: E402,F401


@pytest.fixture
def page(svc, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient

    from peaks.web import app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)
    return svc, TestClient(app_mod.create_app(svc.cfg))


def _plant(svc, sides, seed=99):  # noqa: F811
    """Frames 4-7 of these scenes share a look; returns it."""
    idx = svc.index()
    look = np.random.default_rng(seed).standard_normal(idx.matrix.shape[1]) * 3
    for sid in sides:
        a, _ = idx._key_rows[idx.sid_key[sid]]
        m = idx.matrix[a + 4:a + 8] + look / np.linalg.norm(look) * 3
        idx.matrix[a + 4:a + 8] = m / np.linalg.norm(m, axis=1, keepdims=True)
    return look


def _marks(svc):  # noqa: F811
    return [(x.profile, x.key, x.time, x.label) for x in svc._cx_store()]


def test_picks_find_more_like_the_yes_and_only_on_their_side(page):
    s, c = page
    shown, vr = [f"f{i}" for i in range(12)], ["v0", "v1", "v2"]
    _plant(s, shown + vr)
    k, was = s.index().sid_key, _marks(s)
    r = c.post("/api/search/picks", json={"yes": [[k["f0"], 10.0], [k["f1"], 10.0]], "no": [[k["f20"], 10.0]], "per_scene": 1}).json()["items"]
    assert {x["scene_id"] for x in r[:10]} == set(shown[2:])                # everyone else who has it, before anyone who doesn't
    assert not {"f0", "f1", "f20"} & {x["scene_id"] for x in r}             # the ones you answered are done
    assert {x["side"] for x in r} == {"flat"}
    r = c.post("/api/search/picks", json={"yes": [[k["v0"], 10.0]], "no": [], "per_scene": 1}).json()["items"]
    assert {x["side"] for x in r} == {"vr"} and {x["scene_id"] for x in r[:2]} == {"v1", "v2"}
    assert _marks(s) == was and not s.concepts()                             # searching saves nothing


def test_a_scene_marked_for_deletion_isnt_offered(page, monkeypatch):
    s, c = page
    _plant(s, ["f0", "f1", "f2"])
    monkeypatch.setattr(type(s), "hidden_scene_ids", lambda self: {"f1"})
    r = c.post("/api/search/picks", json={"yes": [[s.index().sid_key["f0"], 10.0]]}).json()["items"]
    assert r[0]["scene_id"] == "f2" and "f1" not in {x["scene_id"] for x in r}


def test_similar_keeps_to_its_side_and_knows_your_answers(page):
    s, c = page
    _plant(s, ["f0", "f1", "f2", "v0"])
    s.concept_create("Look")
    k = s.index().sid_key
    r = c.get("/api/search/similar", params={"key": k["f0"], "t": 10.0, "per_scene": 1, "top_k": 1000, "find": True}).json()["items"]
    assert {x["side"] for x in r} == {"flat"}
    t = next(x["time"] for x in r if x["scene_id"] == "f1")
    s.concept_label("look", k["f1"], t, 0, scene_id="f1")
    r = c.get("/api/search/similar", params={"key": k["f0"], "t": 10.0, "per_scene": 1, "top_k": 1000, "find": True, "concept": "look"}).json()["items"]
    assert {x["scene_id"]: x["said"] for x in r if x["scene_id"] in ("f1", "f2")} == {"f1": 0, "f2": None}
    plain = c.get("/api/search/similar", params={"key": k["f0"], "t": 10.0, "per_scene": 1, "top_k": 1000}).json()["items"]
    assert "v0" in {x["scene_id"] for x in plain} and "said" not in plain[0]       # the megaboard's pivots are as they were


def test_odd_requests_are_told_so(page):
    s, c = page
    assert c.post("/api/search/picks", json={"yes": [["nowhere", 3.0]]}).status_code == 404
    assert c.post("/api/search/picks", json={"yes": []}).status_code == 404
    assert c.post("/api/search/picks", json={"yes": [3]}).status_code == 400
    assert c.get("/api/search/text", params={"q": "x", "concept": "nope"}).status_code == 404


def test_the_page_has_every_part_find_needs():
    from pathlib import Path

    at = Path(__file__).resolve().parents[1] / "src/peaks/web/static"
    page, app = (at / "index.html").read_text(), (at / "app.js").read_text()
    for x in ("concepts", "explore", "lab", "cx-teach", "cx-list", "cg", "fd-trail", "fd-top", "fd-bar", "fd-size", "results"):
        assert page.count(f'id="{x}"') == 1, x
    views = re.search(r"const VIEWS = \[(.*?)\]", app, re.S)[1]
    for v in re.findall(r'data-view="(\w+)"', page):
        assert f'"{v}"' in views, v
