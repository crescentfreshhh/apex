"""Find: from one frame to the rest of its scene, or to its performer's other scenes."""

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("httpx")

from test_concept_sides import F, _teach, svc  # noqa: E402,F401
from test_find_picks import _marks, page  # noqa: E402,F401

ANN, JUNK = {"id": "p0", "name": "N0"}, {"id": "u1", "name": "Upscale"}


def _cast(s, who, sids):
    """Put someone in these scenes too."""
    for sid in sids:
        m = s.client().s[sid]
        m["performers_detail"] = [*m["performers_detail"], who]
        m["performers"] = [p["name"] for p in m["performers_detail"]]


def _ask(c, code=200, **k):
    r = c.get("/api/search/within", params=k)
    assert r.status_code == code, r.text
    return r.json()


def test_a_scenes_frames_in_order_with_the_one_you_came_from(page, monkeypatch):  # noqa: F811
    s, c = page
    k = s.index().sid_key
    got = _ask(c, key=k["f3"], t=21.0)
    t = [x["time"] for x in got["items"]]
    assert {x["scene_id"] for x in got["items"]} == {"f3"} and t == sorted(t) and len(t) == F and got["found"]["at"] in (20.0, 22.0)
    monkeypatch.setattr(np, "linspace", lambda a, b, n, _ls=np.linspace: _ls(a, b, 7))        # a long scene: only some of them
    t = [x["time"] for x in _ask(c, key=k["f3"], t=22.0)["items"]]
    assert 22.0 in t and t[0] == 0 and t[-1] == (F - 1) * 2 and len(t) in (7, 8)
    assert len(_ask(c, key=k["f3"], t=22.0, order="all")["items"]) == F


def test_percentages_are_the_concepts_own_and_the_misses_are_there_too(page):  # noqa: F811
    s, c = page
    slug, k = _teach(s, "Look", False), s.index().sid_key
    on = {(x["key"], x["time"]): x["score"] for x in c.get("/api/search/text", params={"q": "Look", "concept": slug, "per_scene": 0, "top_k": 5000}).json()["items"]}
    sid = next(x for x in (f"f{i}" for i in range(20, 30)) if any(key == k[x] for key, _ in on))
    for order in ("spread", "best", "all"):
        got = _ask(c, key=k[sid], t=0, by=slug, concept=slug, order=order)
        mine = {(x["key"], x["time"]): x["score"] for x in got["items"]}
        assert got["found"]["by"] == slug and all(mine[i] == on[i] for i in mine if i in on) and set(mine) & set(on)
        if order == "best":
            assert [x["score"] for x in got["items"]] == sorted(mine.values(), reverse=True)
        else:
            assert min(mine.values()) < 0.5 and {i for i in on if i[0] == k[sid]} <= set(mine)
    was = _marks(s)
    s.concept_label(slug, k[sid], 4.0, 0, scene_id=sid)
    said = {x["time"]: x["said"] for x in _ask(c, key=k[sid], t=0, by=slug, concept=slug)["items"]}
    assert said[4.0] == 0 and said[6.0] is None and len(_marks(s)) == len(was) + 1


def test_without_a_concept_its_how_alike_they_are(page):  # noqa: F811
    s, c = page
    _teach(s, "Look", False)
    k = s.index().sid_key
    best = _ask(c, key=k["f3"], t=20.0, order="best")
    assert best["found"]["by"] == "" and best["items"][0]["time"] == 20.0 and best["items"][0]["score"] == pytest.approx(1, abs=0.01)
    assert _ask(c, key=k["v3"], t=20.0, by="look")["found"]["by"] == ""               # a flat concept says nothing about a VR scene
    _ask(c, 404, key="nope", t=1)
    _ask(c, 422, key=k["f3"], t=1, order="sideways")


def test_a_performers_other_scenes_on_the_same_side(page, monkeypatch):  # noqa: F811
    s, c = page
    _cast(s, ANN, ["f4", "f5", "f6", "v2"])
    _cast(s, JUNK, ["f0", "f7"])
    s._catalogue_all(refresh=True)
    monkeypatch.setattr(type(s), "hidden_scene_ids", lambda self: {"f6"})
    slug, k, was = _teach(s, "Look", False), s.index().sid_key, _marks(s)
    got = _ask(c, key=k["f0"], t=20.0, performer="p0", by=slug)
    ids = [x["scene_id"] for x in got["items"]]
    assert set(ids) == {"f4", "f5"} and max(ids.count(i) for i in ids) <= 3
    assert [x["score"] for x in got["items"]] == sorted((x["score"] for x in got["items"]), reverse=True)
    assert not _ask(c, key=k["f0"], t=20.0, performer="u1")["items"]                    # not really a performer
    none = _ask(c, key=k["f9"], t=20.0, performer="p9")
    assert not none["items"] and "no other flat scenes" in none["found"]["why"]
    assert not _ask(c, key=k["f6"], t=20.0)["items"]                                   # marked for deletion
    f0 = _ask(c, key=k["f0"], t=0)["items"][0]
    assert f0["people"] == [ANN] and _marks(s) == was


def test_pages_go_on_without_repeating(page):  # noqa: F811
    s, _ = page
    k = s.index().sid_key["f3"]
    whole = s.find_within(k, 0, order="all")[0]
    seen, start = [], 0
    while True:
        hits, found = s.find_within(k, 0, order="all", start=start, page=15)
        seen += [h.time for h in hits]
        start += len(hits)
        if not found["more"]:
            break
    assert seen == [h.time for h in whole] and len(set(seen)) == F
