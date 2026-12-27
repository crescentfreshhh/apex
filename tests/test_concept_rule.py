"""When a scene has a concept (peaks.web.cxrule): one rule, everywhere."""

import json
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from test_concept_count import shown, slug, taught  # noqa: E402,F401
from test_concept_own_lists import lib  # noqa: E402,F401

from peaks.web.cxrule import apart_by, counts, stretches, without  # noqa: E402

flat = pytest.mark.parametrize("lib", [""], indirect=True)


def on(p, secs, every=2.0):
    """The frames that count, of one scene with a frame every so many seconds."""
    p = np.asarray(p, np.float32)
    i = np.flatnonzero(p > 0.5)
    return i[counts(p[i], i * every, np.zeros(len(i), int), np.full(len(i), every), secs)].tolist()


def test_a_look_takes_two_frames_or_one_very_sure():
    x = np.zeros(100)
    x[10] = 0.79
    assert on(x, 0) == []
    x[90] = 0.51
    assert on(x, 0) == [10, 90]
    x[:] = 0
    x[10] = 0.8
    assert on(x, 0) == [10] and on(np.zeros(5), 0) == [] == on(np.zeros(0), 10)


@pytest.mark.parametrize("secs", [5, 10, 30, 60])
def test_an_action_has_to_last(secs):
    n = int(np.ceil(secs / 2))
    x = np.zeros(200)
    x[20:20 + n] = 0.7
    assert on(x, secs) == list(range(20, 20 + n))
    x[20] = 0                                             # a frame short
    assert on(x, secs) == [] and len(on(x, 0)) == n - 1
    x[100:100 + n - 1] = 0.99                             # sure of it doesn't make it longer, nor does another place
    assert on(x, secs) == []


def test_a_short_dip_doesnt_break_it_and_a_long_one_does():
    x = np.zeros(200)
    x[20:27] = 0.7
    x[23] = 0.2
    assert on(x, 10) == [20, 21, 22, 24, 25, 26]
    x[[22, 24]] = 0.2                                     # three in a row: 4 s and 4 s
    assert on(x, 10) == []
    x[20:60] = 0.7
    x[35:38] = 0.2                                        # …which a minute gets over
    assert len(on(x, 60)) == 37


def test_files_with_frames_further_apart_go_by_the_same_seconds():
    x = np.zeros(50)
    x[5] = 0.7
    assert on(x, 10, 8.0) == [] == on(x, 5, 8.0)          # one doubtful frame is never enough
    x[6] = 0.7
    assert on(x, 10, 8.0) == [5, 6] and on(x, 30, 8.0) == []
    x[:] = 0
    x[5] = 0.9
    assert on(x, 5, 8.0) == [5] and on(x, 10, 8.0) == []


def test_scenes_never_run_into_each_other():
    t, scene = np.array([0, 2, 4, 6, 8.0]), np.array([0, 0, 0, 1, 1])
    a, d = stretches(t, scene, np.full(5, 2.0), 10)
    assert a.tolist() == [0, 3] and d.tolist() == [6, 4] and not counts(np.full(5, .7), t, scene, np.full(5, 2.0), 10).any()


def test_what_was_set_aside_takes_whats_beside_it_along():
    t, q = np.arange(100) * 2.0, np.full(100, 0.6)
    q[10], q[80], aside = 0.9, 0.8, np.zeros(100, bool)
    gap = apart_by(0, 198, 3)
    aside[10] = True
    left = without(q, t, aside, gap, 3)
    assert left[80] and not left[10] and not left[np.abs(t - 20) < gap].any()
    aside[[80, 45]] = True                                # all it's listed with
    assert not without(q, t, aside | (q < 0.7), gap, 3).any()


def places(s, name):
    """The scenes that have it, asked of everything that has a list of them."""
    sl, idx = slug(s, name), s.index()
    vr = s._cx_is_vr(sl)
    rec = lambda xs: {x[0] for x in xs}  # noqa: E731
    keys = [f"k{i}" for i in range(480)]
    out = {"find": {h.scene_id for h in s.concept_found(sl, per_scene=1)[0]}, "every": {h.scene_id for h in s.concept_found(sl, per_scene=None)[0]},
           "catalogue": s.concept_scenes(sl), "review": {str(i) for i in range(480) if name in shown(s, str(i))},
           "new": {k[1:] for k in rec(s._cv_match(idx, *s._cv_probs(idx, keys, [sl]), [sl]))},
           "bits": {idx.scene_ids[i] for i in np.flatnonzero(np.unpackbits(s._cx_bits(sl)[1], count=idx.size))}}
    if not vr:
        s._cx_frame_probs(sl)
        out["recipe"] = rec(s._rcp_match([sl], [])["scenes"])
    look = s.concept_strict_look(sl)
    out["slider"] = next(x["scenes"] for x in look["steps"] if x["v"] == look["strict"])
    assert s.concept_found(sl)[1]["scenes"] == out["slider"]
    return out


def agree(s, name):
    got = places(s, name)
    n, some = got.pop("slider"), got["review"]
    assert {k: len(v ^ some) for k, v in got.items()} == dict.fromkeys(got, 0) and n == len(some)
    return some


def test_every_place_gives_the_same_scenes(taught):
    s, seen = taught, {}
    for v, secs in ((0, 0), (3, 0), (1, 5), (2, 10), (-2, 30)):
        for name in ("P0", "P1"):
            s.concept_strict(slug(s, name), v)
        s.concept_secs(slug(s, "P1"), secs)
        s.concepts_in_run()
        seen[v, secs] = [agree(s, n) for n in ("P0", "P1")]
    assert len(seen[3, 0][0]) < len(seen[0, 0][0]) and 0 < len(seen[-2, 30][1]) < 480


def test_a_no_and_what_was_set_aside_count_nowhere(taught, monkeypatch):
    s = taught
    a = slug(s, "P0")
    s.concept_strict(a, 3)
    s.concepts_in_run()
    was, idx = agree(s, "P0"), s.index()
    by = {}
    for h in s.concept_found(a, per_scene=None)[0]:
        by.setdefault(h.scene_id, []).append(h)
    sid, hs = min(by.items(), key=lambda x: len(x[1]))
    aside = {(h.key, round(h.time, 2)) for h in hs}
    with monkeypatch.context() as m:
        m.setattr(type(s), "_cl_recs", lambda self: {a: {"aside": [list(x) for x in aside]}})
        m.setattr(type(s), "_cl_aside", lambda self, slug, store=None: aside if slug == a else set())
        assert s.concepts_in_run() and agree(s, "P0") == was - {sid}
        assert next(x for x in s.scene_concepts(sid)["hidden"] if x["slug"] == a)["why"] == "aside"
    from peaks.labels import Label, LabelStore
    with LabelStore.editing(s._cx_labels_path()) as store:                 # (without learning from it, so only the mark decides)
        for h in hs:
            store._labels[store._id(h.key, h.time, a)] = Label(key=h.key, time=h.time, label=0, profile=a, scene_id=sid)
    assert s.concepts_in_run() and agree(s, "P0") == was - {sid} and idx is s.index()


def test_a_recipe_without_it_plays_where_it_doesnt_count(taught):
    s = taught
    if s.side:
        return
    a, b, idx = slug(s, "P0"), slug(s, "P1"), s.index()
    s.concept_secs(b, 60)
    for x in (a, b):
        s._cx_frame_probs(x)
    w = {x[0] for x in s._rcp_match([a], [b])["scenes"]}
    assert w and s._rcp_match([b], [])["scenes"] == [] and w == {x[0] for x in s._rcp_match([a], [])["scenes"]}      # nowhere for a minute: nothing to leave out
    assert idx.size


# --- actions from before there was a time ----------------------------------------------------------

def old(s, name, **its):
    """As it was before the update."""
    reg = s._cx_reg()
    v = reg[slug(s, name)]
    v.pop("secs", None)
    v.update(its)
    s._cx_save_reg(reg)
    return slug(s, name)


def test_an_old_action_keeps_to_the_first_rule_until_you_answer(taught, monkeypatch):
    s = taught
    monkeypatch.setattr("peaks.web.cxrule.NEW_SECS", 30)                  # (these scenes are 48 s, and what's in them lasts)
    b = old(s, "P1", strict=2)
    a = old(s, "P0")
    assert s._cx_secs(b) == 0 == s._cx_secs(a) and s.concept_times() == {"secs": 30, "waiting": 1, "items": []}
    assert [c["slug"] for c in s.concepts() if c.get("untimed")] == [b]
    was = json.loads(json.dumps(s._cx_reg()))
    assert s.concept_times_run() and not s.concept_times_run() and s._cx_reg() == was                 # only suggested
    s.concepts_in_run()
    before, d = agree(s, "P1"), s.concept_times()
    (x,) = d["items"]
    assert (x["slug"], x["strict"], x["now"], d["waiting"]) == (b, 2, len(before), 0) and x["to"] < 2
    assert abs(x["then"] - x["now"]) <= abs(x["mine"] - x["now"]) and x["mine"] < x["now"] and 0 < len(x["drop"]) <= 4
    assert s.concept_times_run() is False and s._cx_reg() == was
    r = s.concept_time_answer(b, True, x["to"])
    assert (r["strict"], r["secs"]) == (x["to"], 30) and s.concept_times()["items"] == []
    s.concepts_in_run()
    now = agree(s, "P1")
    assert len(now) == x["then"] and {f["key"][1:] for f in x["join"]} <= now - before and {f["key"][1:] for f in x["drop"]} <= before - now
    s.concept_time_undo(b)
    assert s._cx_reg() == was and s.concept_times()["items"] == [x]
    s.concept_time_answer(b, False)
    assert (s._cx_strict(b), s._cx_secs(b)) == (2, 30)
    s.concept_strict(b, 1)
    with pytest.raises(ValueError):
        s.concept_time_undo(b)                                            # you moved it since
    with pytest.raises(ValueError):
        s.concept_time_answer(b, True, 0)


def test_done_locks_the_time_but_not_the_answer(taught):
    s = taught
    b = old(s, "P1", strict=2)
    s.concept_done(b, True)
    with pytest.raises(ValueError, match="is done"):
        s.concept_secs(b, 30)
    s.concept_time_answer(b, True, -1)
    c = next(c for c in s._visual_concepts() if c["slug"] == b)
    assert c["done"] and (c["strict"], c["secs"]) == (-1, 10)
    with pytest.raises(ValueError, match="is done"):
        s.concept_secs(b, 30)
    s.concept_time_undo(b)
    assert s._cx_strict(b) == 2 and "secs" not in s._cx_reg()[b] and s._cx_reg()[b]["done"]
    for bad in (7, -1):
        with pytest.raises(ValueError):
            s.concept_secs(b, bad)
    with pytest.raises(ValueError, match="only an action"):
        s.concept_secs(slug(s, "P0"), 5)


@flat
def test_the_routes_and_a_page_writes_nothing(taught, monkeypatch):
    from fastapi.testclient import TestClient
    import peaks.web.app as app_mod

    s = taught
    b = old(s, "P1", strict=3)
    s.concept_times_run()
    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: s)
    c = TestClient(app_mod.create_app())
    files = lambda: {p: p.stat().st_mtime_ns for p in s._state_dir().rglob("*") if p.is_file() and "concept" in p.name}  # noqa: E731
    was = files()
    (x,) = c.get("/api/concepts-times").json()["items"]
    assert files() == was and x["slug"] == b
    assert c.post("/api/concepts-times", json={"slug": b, "use": True, "to": x["to"]}).json()["secs"] == 10
    assert c.post("/api/concepts-times", json={"slug": b, "use": True, "to": 0}).status_code == 400
    assert c.post("/api/concepts-times", json={"slug": b, "undo": True}).json()["strict"] == 3
    assert c.post(f"/api/concepts/{b}/secs", json={"value": 30}).json() == {"slug": b, "secs": 30}
    assert c.post(f"/api/concepts/{b}/secs", json={"value": "x"}).status_code == 400 and c.post("/api/concepts/nope/secs", json={"value": 5}).status_code == 404
    for _ in range(40):
        if not (d := c.get(f"/api/concepts/{b}/strict").json())["pending"]:
            break
        time.sleep(.1)
    assert d["secs"] == 30 and len(d["steps"]) == 11
