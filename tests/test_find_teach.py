"""Find's Teach list: the same sets, checks and score as the Teach screen, with what a card shows."""

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("httpx")

from test_concept_sides import look_of, svc  # noqa: E402,F401
from test_find_picks import _marks, page  # noqa: E402,F401


def _teach(c, slug, draw, skip=(), **k):
    r = c.get(f"/api/concepts/{slug}/teach", params={"n": 9, "draw": draw, "skip": ",".join(skip), **k})
    assert r.status_code == 200, r.text
    return r.json()


def _say(c, slug, x, label):
    r = c.post(f"/api/concepts/{slug}/label", json={"key": x["key"], "t": x["t"], "scene_id": x["scene_id"], "label": label, "rank": x["rank"]})
    assert r.status_code == 200, r.text
    return r.json()


def _sitting(c, slug, **k):
    skip, last = [], None
    for draw in range(1, 5):
        got = _teach(c, slug, draw, skip, **k)
        assert draw > 2 or not set(skip) & {x["scene_id"] for x in got}   # never one twice in a sitting (while there are others)
        skip += [x["scene_id"] for x in got]
        for x in got:
            last = _say(c, slug, x, int(look_of(x) == 1))
    return last


def test_the_same_answers_end_the_same_way_as_on_the_teach_screen(page):  # noqa: F811
    s, c = page
    k = s.index().sid_key
    for name in ("One", "Two"):
        s.concept_create(name)
        for i in range(8):
            s.concept_label(name.lower(), k[f"f{i}"], 30.0 if i < 4 else 70.0, int(i < 4), scene_id=f"f{i}")
    a, b = _sitting(c, "one"), _sitting(c, "two", cards=True)
    assert {k: v for k, v in a.items() if k not in ("slug", "report")} == {k: v for k, v in b.items() if k not in ("slug", "report")}
    reg = s._cx_reg()
    assert reg["one"]["checks"] and reg["one"]["checks"] == reg["two"]["checks"] and reg["one"]["score"] == reg["two"]["score"]
    of = lambda slug: sorted(x[1:] for x in _marks(s) if x[0] == slug)  # noqa: E731
    assert of("one") == of("two")


@pytest.mark.parametrize("vr", [False, True])
def test_a_card_has_its_details_and_a_plain_request_is_as_it_was(page, vr):  # noqa: F811
    s, c = page
    slug, pre, k = s.concept_create("Look", vr)["slug"], "v" if vr else "f", s.index().sid_key
    for i in range(8):
        s.concept_label(slug, k[f"{pre}{i}"], 30.0 if i < 4 else 70.0, int(i < 4), scene_id=f"{pre}{i}")
    plain, cards = _teach(c, slug, 5), _teach(c, slug, 5, cards=True)
    assert set(plain[0]) == {"key", "t", "scene_id", "check", "rank", "guess", "thumb"}
    assert [(x["key"], x["t"]) for x in plain] == [(x["key"], x["t"]) for x in cards]
    for p, x in zip(plain, cards):
        assert x["time"] == x["t"] and x["rank"] == p["rank"] and x["cx"] == slug and x["said"] is None
        assert x["side"] == ("vr" if vr else "flat") and x["scene_id"].startswith(pre) and x["performers"]


def test_a_check_taken_back_is_gone_and_a_deleted_scene_doesnt_break_a_set(page, monkeypatch):  # noqa: F811
    s, c = page
    k = s.index().sid_key
    s.concept_create("Look")
    for i in range(8):
        s.concept_label("look", k[f"f{i}"], 30.0 if i < 4 else 70.0, int(i < 4), scene_id=f"f{i}")
    x = next(x for x in _teach(c, "look", 3, cards=True) if x["check"])
    _say(c, "look", x, 1)
    assert len(s._cx_reg()["look"]["checks"]) == 1
    _say(c, "look", x, None)
    assert s._cx_reg()["look"]["checks"] == []
    monkeypatch.setattr(type(s), "hidden_scene_ids", lambda self: {f"f{i}" for i in range(20, 30)})
    a, b = _teach(c, "look", 4), _teach(c, "look", 4, cards=True)
    assert [x["key"] for x in a] == [x["key"] for x in b] and all("time" in x for x in b)
