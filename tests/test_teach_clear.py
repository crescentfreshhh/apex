"""Teaching asks about clear pictures only, takes "can't tell" for an answer, and shows which yes frames are the odd ones."""

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("httpx")

from test_concept_sides import N, _marks, _teach, svc  # noqa: E402,F401
from test_find_picks import page  # noqa: E402,F401


@pytest.fixture
def scored(svc, monkeypatch):  # noqa: F811
    """A taught concept whose score I choose for each frame."""
    slug = _teach(svc, "Look", False)
    idx, p = svc.index(), np.full(svc.index().size, 0.05, np.float32)
    monkeypatch.setattr(type(svc), "_cx_frame_probs", lambda self, s: p)
    monkeypatch.setattr(type(svc), "_cx_final", lambda self, slug: True)
    return svc, slug, p, lambda sid: slice(*idx._key_rows[idx.sid_key[sid]])


def _yes_at(p, at, sure):
    for i in range(6):
        p[at(f"f{i}")] = sure                                      # its own yes frames


def test_the_clear_ones_come_first_and_none_like_what_you_couldnt_tell(scored):
    s, slug, p, at = scored
    _yes_at(p, at, 0.95)
    p[::2] -= .001                                                 # (an ordinary spread)
    idx = s.index()
    for i in range(12, N):                                         # three clear, the rest so-so: half in one look, half in another
        p[at(f"f{i}").start + (3 if i % 2 else 33)] = 0.93 if i < 15 else 0.6 - (i - 15) * 0.01
    ask = lambda d, **k: [x for x in s.concept_candidates(slug, 12, draw=d, **k) if not x["check"]]  # noqa: E731
    finds = lambda got: [x for x in got if x["guess"] >= .3]  # noqa: E731
    seen = {x["scene_id"] for d in range(6) for x in finds(ask(d + 1))}
    assert {f"f{i}" for i in (12, 13, 14)} <= seen and len(seen) > 6
    for sid in ("f15", "f17"):
        s.concept_unclear(slug, idx.sid_key[sid], 6.0)             # you can't tell these two
    after = [x for d in range(6) for x in finds(ask(d + 9)) + finds(ask(d + 20, ahead=True))]
    so_so = [x for x in after if x["guess"] < .8]
    assert so_so and all(x["t"] == 66.0 for x in so_so)            # …so no others in that look
    assert "f13" in {x["scene_id"] for x in after}                 # a clear one is asked about all the same


def test_while_it_knows_little_its_as_sure_as_of_your_own_yes_frames(scored):
    s, slug, p, at = scored
    _yes_at(p, at, 0.66)                                           # a few marks in: it's very sure of nothing
    for i in range(12, N):
        p[at(f"f{i}").start + 3] = 0.7 if i < 24 else 0.55
    got = [x for x in s.concept_candidates(slug, 12, draw=1) if not x["check"] and x["guess"] > .2]
    assert sum(x["guess"] == .7 for x in got) >= 6
    assert s._cx_clear(slug, s.index(), p) == pytest.approx(.66)


def test_checks_go_one_step_past_where_its_trusted(scored):
    s, slug, p, at = scored
    for i in range(N):
        p[at(f"f{i}").start + 3] = 0.99 - i * 0.01
    reg = s._cx_reg()
    s.concept_candidates(slug, 12, draw=1)
    assert len(s._cx_round[slug]["order"]) == N                     # (a small library: all of them)
    import peaks.web.concepts as C

    old, C.FEWEST = C.FEWEST, 4
    try:
        s.concept_candidates(slug, 12, draw=2)
        assert len(s._cx_round[slug]["order"]) == 8
        reg[slug]["score"] = {"right": .9, "scenes": 16}
        s._cx_save_reg(reg)
        s.concept_candidates(slug, 12, draw=3)
        assert len(s._cx_round[slug]["order"]) == 21                # it was 32
    finally:
        C.FEWEST = old


def _say(c, slug, x, what, **k):
    r = c.post(f"/api/concepts/{slug}/{what}", json={"key": x["key"], "t": x["t"], "scene_id": x["scene_id"], "rank": x["rank"], **k})
    assert r.status_code == 200, r.text
    return r.json()


def test_cant_tell_teaches_nothing_and_isnt_asked_again(page):  # noqa: F811
    s, c = page
    slug = _teach(s, "Look", False)
    get = lambda draw: c.get(f"/api/concepts/{slug}/teach", params={"n": 12, "draw": draw}).json()  # noqa: E731
    marks, at = [(x.key, x.time, x.label) for x in s._cx_store()], s._cx_reg()[slug]["report"]["at"]
    said = get(1)[:5]
    for x in said:
        r = _say(c, slug, x, "unclear")
        assert (r["yes"], r["no"]) == (6, 6)
    assert [(x.key, x.time, x.label) for x in s._cx_store()] == marks and s._cx_reg()[slug]["report"]["at"] == at
    s.__dict__.pop("_cx_soon", None)                               # (kept in a file: a restart knows it too)
    no = {(x["key"], x["t"]) for x in said}
    assert s._cx_unclear_path().exists() and not no & {(x["key"], x["t"]) for d in range(2, 12) for x in get(d)}
    if any(x["guess"] > .5 for x in said):
        weak = s.concept_found(slug, top_k=60, weakest=True)[0]
        assert not {x["key"] for x in said} & {h.key for h in weak}
    _say(c, slug, said[0], "unclear", on=False)                    # taken back
    assert [said[0]["key"], said[0]["t"]] not in s._cx_unclear()[slug]
    _say(c, slug, said[1], "label", label=1)                       # you can tell after all
    assert [said[1]["key"], said[1]["t"]] not in s._cx_unclear()[slug] and s._cx_store().counts(slug)[0] == 7
    _say(c, slug, said[1], "unclear")                              # and changed your mind: the mark goes
    assert s._cx_store().counts(slug) == (6, 6)
    s.concept_delete(slug)
    assert slug not in s._cx_unclear()
    assert c.post("/api/concepts/nope/unclear", json={"key": "k", "t": 1}).status_code == 404
    assert c.post(f"/api/concepts/{_teach(s, 'Two', False)}/unclear", json={"key": "k", "t": "x"}).status_code == 400


def test_a_set_with_unclear_checks_still_gets_its_score(scored, monkeypatch):
    s, slug, p, at = scored
    monkeypatch.setattr(type(s), "concept_train", lambda self, slug: {"trained": True})
    for i in range(N):
        p[at(f"f{i}").start + 3] = 0.99 - i * 0.005
    reg = s._cx_reg()
    reg[slug]["checks_model"] = s._cx_eyes_model(reg[slug]["report"])
    reg[slug]["checks"] = [{"key": f"old{i}", "t": 0.0, "yes": 1, "rank": i} for i in range(14)]
    s._cx_save_reg(reg)
    checks = [x for x in s.concept_candidates(slug, 12, draw=1) if x["check"]]
    s._cx_round[slug]["due"] = False
    assert len(checks) == 4
    for x in checks[:3]:
        s.concept_label(slug, x["key"], x["t"], 1, scene_id=x["scene_id"], rank=x["rank"])
    assert "score" not in s._cx_reg()[slug] or s._cx_reg()[slug]["score"] is None      # one still open
    x = checks[3]
    out = s.concept_unclear(slug, x["key"], x["t"], True, x["rank"])
    assert out["accuracy"] and len(s._cx_reg()[slug]["checks"]) == 17                    # done without it
    was = s._cx_reg()[slug]["score"]
    s.concept_unclear(slug, x["key"], x["t"], False, x["rank"])
    assert s._cx_round[slug]["left"] == {(x["key"], x["t"])} and s._cx_reg()[slug]["score"] == was
    s.concept_label(slug, x["key"], x["t"], 0, scene_id=x["scene_id"], rank=x["rank"])
    assert len(s._cx_reg()[slug]["checks"]) == 18 and s._cx_reg()[slug]["score"]["right"] < was["right"]


def test_a_wrong_yes_is_the_oddest(page):  # noqa: F811
    s, c = page
    slug = s.concept_create("Look")["slug"]
    _marks(s, slug, "f", 1, range(12), 1)
    _marks(s, slug, "f", 3, range(12, 24), 0)
    _marks(s, slug, "f", 3, (25,), 1)                              # a guess, and wrong
    s.concept_train(slug)
    was = s._cx_labels_path().read_bytes()
    odd, new = c.get(f"/api/concepts/{slug}/yes?odd=true").json()["frames"], c.get(f"/api/concepts/{slug}/yes").json()["frames"]
    assert odd[0]["scene_id"] == "f25" and odd[0]["fit"] < .5 < odd[1]["fit"] and [x["fit"] for x in odd] == sorted(x["fit"] for x in odd)
    assert {x["key"] for x in odd} == {x["key"] for x in new} and "fit" not in new[0] and s._cx_labels_path().read_bytes() == was
    two = s.concept_create("Few")["slug"]
    _marks(s, two, "f", 1, (1, 2), 1)
    assert [x["scene_id"] for x in s.concept_yes_frames(two, odd=True)["frames"]] and "fit" not in s.concept_yes_frames(two, odd=True)["frames"][0]
