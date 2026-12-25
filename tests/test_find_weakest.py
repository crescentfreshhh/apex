"""Find, on a concept's own page: the ones it's least sure of, answers for a whole page, and the rest of the list."""

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("httpx")

from test_concept_sides import svc  # noqa: E402,F401
from test_find_picks import _marks, page  # noqa: E402,F401


@pytest.fixture
def taught(page, monkeypatch):  # noqa: F811
    s, c = page
    s.concept_create("Look")
    idx, k = s.index(), s.index().sid_key
    for i in range(8):
        s._cx_store()
        s.concept_label("look", k[f"f{i}"], 10.0, int(i < 4), scene_id=f"f{i}")
    p = np.linspace(0.02, 0.98, len(idx.times), dtype=np.float32)
    np.random.default_rng(3).shuffle(p)
    monkeypatch.setattr(type(s), "_cx_frame_probs", lambda self, slug: p)
    return s, c, p


def _get(c, **k):
    r = c.get("/api/search/text", params={"q": "look", "concept": "look", "top_k": 1000, **k})
    assert r.status_code == 200, r.text
    return r.json()


def _best(s, p):
    idx, ok = s.index(), None
    ok = np.where(s._cx_usable("look", idx), p, 0)
    return {str(idx.scene_ids[a]): float(ok[a:b].max()) for a, b in idx._key_rows.values()}


def test_least_sure_first_is_the_weakest_scenes_that_still_count(taught):
    s, c, p = taught
    d, best = _get(c, weakest=True), _best(s, p)
    want = sorted((v, i) for i, v in best.items() if v > .5 and i.startswith("f") and i not in {f"f{n}" for n in range(8)})
    assert [x["scene_id"] for x in d["items"]] == [i for _, i in want]                   # one a scene, by its strongest moment, none you answered, no VR
    assert d["found"]["moments"] == len(want) and d["found"]["more"] == 0
    a = _get(c, weakest=True, top_k=5)
    seen = [x["scene_id"] for x in a["items"]]
    b = _get(c, weakest=True, top_k=5, skip=",".join(seen))
    assert [i for _, i in want][:10] == seen + [x["scene_id"] for x in b["items"]]
    assert a["found"]["more"] == len(want) - 5 and b["found"]["more"] == max(0, len(want) - 10)


def test_it_follows_the_strictness(taught):
    s, c, p = taught
    n = {}
    for v in (-3, 0, 3):
        s.concept_strict("look", v)
        n[v] = len(_get(c, weakest=True)["items"])
    assert n[-3] >= n[0] >= n[3]
    s.concept_strict("look", 0)
    d = _get(c, weakest=True, skip=",".join(x["scene_id"] for x in _get(c, weakest=True)["items"]))
    assert d["items"] == [] and "all of them" in d["found"]["why"]


def test_a_whole_page_is_learned_from_once_and_undo_leaves_what_was_there(taught, monkeypatch):
    s, c, _ = taught
    was, runs, real = _marks(s), [], type(s).concept_train
    monkeypatch.setattr(type(s), "concept_train", lambda self, slug: runs.append(slug) or real(self, slug))
    items = [{"key": x["key"], "t": x["time"], "scene_id": x["scene_id"]} for x in _get(c, weakest=True)["items"][:9]]
    r = c.post("/api/concepts-mark", json={"slug": "look", "items": [{**x, "label": 0} for x in items]}).json()
    assert (r["slug"], r["yes"], r["no"]) == ("look", 4, 13) and runs == ["look"]
    assert not {x["scene_id"] for x in items} & {x["scene_id"] for x in _get(c, weakest=True)["items"]}
    r = c.post("/api/concepts-mark", json={"slug": "look", "items": [{**x, "label": None} for x in items]}).json()
    assert (r["yes"], r["no"]) == (4, 4) and runs == ["look"] * 2 and sorted(_marks(s)) == sorted(was)
    assert c.post("/api/concepts-mark", json={"slug": "nope", "items": items}).status_code in (400, 404)
    assert len(s.concepts()) == 1


@pytest.mark.parametrize("top", [7, 1000])
def test_show_more_goes_through_every_match_once(taught, top):
    s, c, _ = taught
    got, at = [], 0
    while True:
        d = _get(c, start=at, enrich=3, top_k=top, per_scene=3)
        if at == 0:
            d["items"] = d["items"][:3]
        if not d["items"]:
            break
        got += [(x["key"], x["time"]) for x in d["items"]]
        at += len(d["items"])
        assert all("said" in x and "cx" in x for x in d["items"])
    assert len(got) == len(set(got)) == d["found"]["moments"] or len(got) == _get(c)["found"]["moments"] == len(set(got))
