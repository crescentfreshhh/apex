"""The second look at work (peaks.web.closer): a concept it helps loses its wrong finds, every
other one stays as it is, and what you answered always wins."""

import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from peaks.web import closer as C  # noqa: E402
from test_concept_own_lists import lib  # noqa: E402,F401
from test_eyetest import Eyes, files, ready  # noqa: E402,F401
from test_posetrial import Job as PoseJob  # noqa: E402
from test_secondlook import close  # noqa: E402,F401

flat = pytest.mark.parametrize("lib", [""], indirect=True)


class Job(PoseJob):
    kind = "closer"


@pytest.fixture
def two(close, monkeypatch):  # noqa: F811
    """D0 is of something small that the squares show; Dn's marks are all over the place: nothing helps it."""
    s = close
    monkeypatch.setattr(C, "QUIET", 0.0)
    for p in range(1, 5):
        s.concept_delete(f"D{p}")
    r = np.random.default_rng(9)
    s.concept_label_many("Dn", [{"key": f"k{i}", "t": float(r.integers(20) * 2), "scene_id": str(i), "label": int(r.integers(2))} for i in range(150)])
    s.d0, s.dn = s._cx_slug_of("D0"), s._cx_slug_of("Dn")
    s.looked.clear()
    return s


def ids(got):
    return [(h.key, round(h.time, 2)) for h in got[0]]


def true(s, at):
    return bool(s.small[0, int(at[0][1:]), int(at[1] // 2)])


def kept(s):
    """D0's frames whose squares are kept."""
    return {p.name for p in (s._cl_dir() / "maps" / s.d0).glob("*.npy")}


def again(s, had):
    """The frames read just now that were kept already."""
    return {(i, j) for _, i, j in s.looked if s._cl_file(s.d0, f"k{i}", float(j * 2)).name in had}


def others(s):
    return {k: v for k, v in files(s._state_dir()).items() if not k.startswith("closer")}


@flat
def test_wrong_finds_go_and_right_ones_stay(two, monkeypatch):
    s = two
    was, was_n = s.concept_found(s.d0, top_k=500), s.concept_found(s.dn, top_k=500)
    assert s.closer_due() and s.concept_closer(s.d0)["state"] == "waiting" and not s._cl_dir().exists()          # looking writes nothing
    before, soon = others(s), []
    monkeypatch.setattr(type(s), "_cx_warm_soon", lambda self: soon.append(1))
    out = s.run_closer(Job())
    assert soon == [1] and out["looked"] == 2 and out["helps"] == 1 and others(s) == before
    now, d = s.concept_found(s.d0, top_k=500), s.concept_closer(s.d0)
    gone = set(ids(was)) - set(ids(now))
    right = [a for a in ids(was) if true(s, a)]
    assert d["state"] == "on" and d["checked"] > 100 and d["aside"] == len(s._cl_aside(s.d0)) > 0
    assert sum(not true(s, a) for a in gone) > .3 * (len(was[0]) - len(right)) and sum(true(s, a) for a in gone) <= .06 * len(right)
    left = was[1]["moments"] - len(gone)                                       # nothing takes their place; a lone doubtful frame beside one goes too
    assert now[1]["aside"] == len(gone) and .97 * left <= now[1]["moments"] <= left and set(ids(now)) <= set(ids(s.concept_found(s.d0, closer="no")))
    # the other concept: the same list, nothing kept of it
    assert s.concept_closer(s.dn)["state"] == "no" and s.concept_found(s.dn, top_k=500) == was_n
    assert [p.name for p in (s._cl_dir() / "maps").iterdir() if p.is_dir()] == [s.d0]
    # nothing else goes by it
    assert s.concept_found(s.d0, closer="no", top_k=500) == was
    assert set(ids(s.concept_found(s.d0, closer="only"))) == s._cl_aside(s.d0) and "aside" not in s.concept_found(s.d0, weakest=True)[1]
    assert not s.closer_due()                                                  # done, until something changes
    page = files(s._state_dir())
    s.concept_found(s.d0), s.concept_closer(s.d0), s.closer_due()
    assert files(s._state_dir()) == page


@flat
def test_pages_through_what_is_left(two):
    s = two
    s.run_closer(Job())
    whole = ids(s.concept_found(s.d0, top_k=100000))
    n, parts = 0, []
    while got := ids(s.concept_found(s.d0, top_k=70, start=n)):
        parts += got
        n += 70
    assert sorted(parts) == sorted(whole) and not set(whole) & s._cl_aside(s.d0)
    assert not set(ids(s.concept_found(s.d0, per_scene=None))) & s._cl_aside(s.d0)


@flat
def test_your_answer_wins_and_teaching_reads_nothing_twice(two):
    s = two
    s.run_closer(Job())
    a, b = sorted(s._cl_aside(s.d0))[:2]
    s.concept_label(s.d0, *a, 1)
    assert a not in s._cl_aside(s.d0) and b in s._cl_aside(s.d0)                # it's back at once; the rest stays aside
    had = kept(s)
    s.looked.clear()
    assert len(had) > 200 and s.closer_due() and s.run_closer(Job())["looked"] == 1
    assert len(s.looked) < len(had) / 2 and not again(s, had) and a not in s._cl_aside(s.d0)
    assert not s.closer_due()


@flat
def test_a_fifth_more_marks_asks_again_and_it_can_leave(two, monkeypatch):
    s = two
    s.run_closer(Job())
    assert s._cl_aside(s.d0)
    r = np.random.default_rng(4)
    s.concept_label_many("D0", [{"key": f"k{i}", "t": float(r.integers(20) * 2), "scene_id": str(i), "label": int(r.integers(2))} for i in range(300, 340)])
    assert not s._cl_aside(s.d0) and s.concept_closer(s.d0)["state"] == "waiting" and (s.d0, "ask") in s._cl_todo()
    monkeypatch.setattr(C.sl, "closer", lambda *a, **k: None)
    s.run_closer(Job())
    assert s.concept_closer(s.d0)["state"] == "no" and not (s._cl_dir() / "maps" / s.d0).exists()


@flat
def test_off_and_on_and_gone(two):
    s = two
    was = s.concept_found(s.d0, top_k=500)
    s.run_closer(Job())
    n = len(s._cl_aside(s.d0))
    assert s.concept_closer_set(s.d0, False)["state"] == "off" and s.concept_found(s.d0, top_k=500) == was and not s.closer_due()
    assert not (s._cl_dir() / "maps" / s.d0).exists()
    assert s.concept_closer_set(s.d0, True)["aside"] == n                       # at once: what was decided was kept
    s.concept_rename(s.d0, "Another name")
    assert s.concept_closer(s.d0)["aside"] == n
    s.concept_delete(s.d0)
    assert s.d0 not in s._cl_state()["concepts"] and not (s._cl_dir() / "maps" / s.d0).exists()


@flat
def test_another_model_starts_over(two, monkeypatch):
    s = two
    s.run_closer(Job())
    s.concept_closer_set(s.dn, False)
    s._cl_edit(lambda d: d.update(clip="another"))
    assert not s._cl_aside(s.d0) and s.concept_closer(s.d0)["state"] == "waiting"
    s._cl_fit()
    assert s._cl_state()["concepts"] == {s.dn: {"off": True}} and not (s._cl_dir() / "maps").exists()          # what you turned off stays off


@flat
def test_stops_and_carries_on(two):
    s = two
    s.concept_closer_set(s.dn, False)
    assert s.run_closer(Job(stop_at=90)).get("stopped") and not s._cl_aside(s.d0)
    had = kept(s)
    s.looked.clear()
    assert s.run_closer(Job())["helps"] == 1 and s._cl_aside(s.d0)
    assert had and not again(s, had)                                            # what it had read isn't read again


@flat
def test_without_the_model_nothing_is_set_aside(two, monkeypatch):
    s = two
    was = s.concept_found(s.d0, top_k=500)

    def none(which):
        raise RuntimeError("the model can't be had")
    monkeypatch.setattr(s, "_ey_model", none)
    with pytest.raises(RuntimeError, match="can't be had"):
        s.run_closer(Job())
    assert s.concept_found(s.d0, top_k=500) == was and "can't be had" in s.concept_closer(s.d0)["error"]


@flat
def test_what_the_test_said_no_to_waits_until_theres_more(two):
    s = two
    n = s._cx_store().counts(s.dn)
    s._sl_edit(lambda d: d.update(model=s._model_name(), clip=s._cx_clip_name(), result={"concepts": [
        {"slug": s.dn, "name": "Dn", "yes": n[0], "no": n[1], "today": .5, "right": {"v3": .5}, "used": {"v3": False}},
        {"slug": s.d0, "name": "D0", "yes": 70, "no": 70, "today": .6, "right": {"v3": .9}, "used": {"v3": True}}]}))
    assert s._cl_todo() == [(s.d0, "ask")] and s.concept_closer(s.dn)["state"] == "no"


@flat
def test_not_while_youre_teaching(two, monkeypatch):
    monkeypatch.setattr(C, "QUIET", 300.0)
    assert not two.closer_due() and 200 < two.closer_after - time.time() <= 300        # and it knows when to look again
    now = time.time
    monkeypatch.setattr(C.time, "time", lambda: now() + 400)
    assert two.closer_due() and not two.closer_after


@flat
def test_new_scenes_that_change_nothing_cost_nothing(two, monkeypatch):
    s = two
    s.run_closer(Job())
    n = s._cl_aside(s.d0)
    job = s.run_closer
    monkeypatch.setattr(C.sl, "Study", None)
    for was in ({"lib": "as it was before new scenes"}, {"lib": None, "sig": "from before the two were apart"}):
        s._cl_edit(lambda d: d["concepts"][s.d0].update(was))
        if was["lib"] is None:
            s._cl_edit(lambda d: d["concepts"][s.d0].pop("lib"))
        s.looked.clear()
        assert not s.closer_due() and s.closer_after > time.time()          # it checks first, and asks again
        for t in threading.enumerate():
            if t.name == "peaks-closer-check":
                t.join()
        assert not s.closer_due() and not s.closer_after and not s._cl_ahead()[1]      # nothing for the job
        assert s._cl_aside(s.d0) == n and not s.looked
    s._cl_edit(lambda d: d["concepts"][s.d0].update(lib="", new=s._cl_lib()))         # …and the job, asked anyway, does nothing either
    assert s.closer_due() and job(Job())["helps"] == 1 and s._cl_aside(s.d0) == n and not s.looked and not s.closer_due()


@flat
def test_a_new_scene_among_the_best_reads_only_its_own_frames(two, monkeypatch):
    s = two
    s.run_closer(Job())
    had, idx = kept(s), s.index()
    k = s._cl_finds(s.d0)[0].key
    whole = s._cl_finds
    # as if the best scene had only just come
    s._cl_edit(lambda d: d["concepts"][s.d0].update(lib="before", finds=s._cl_fsig([h for h in whole(s.d0) if h.key != k])))
    mine = {f.name for f in (s._cl_dir() / "maps" / s.d0).glob("*.npy") if f.name in {s._cl_file(s.d0, k, float(t)).name for t in idx.times[slice(*idx._key_rows[k])]}}
    for f in mine:
        (s._cl_dir() / "maps" / s.d0 / f).unlink()
    s.looked.clear()
    assert s._cl_todo() == [] and s.closer_check() == 1 and s.closer_due()
    aside = s._cl_aside(s.d0)
    s.run_closer(Job())
    assert {f"k{i}" for _, i, _ in s.looked} == {k} and kept(s) == had and s._cl_aside(s.d0) == aside and not s.closer_due()


@flat
def test_teaching_and_the_slider_are_asked_as_before(two):
    s = two
    s.run_closer(Job())
    s.concept_strict(s.d0, 2)
    assert s._cl_todo() == [(s.d0, "again")]


@flat
def test_over_http(two, monkeypatch):
    from fastapi.testclient import TestClient

    from peaks.web import app as app_mod

    s = two
    s.run_closer(Job())
    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: s)
    with TestClient(app_mod.create_app(s.cfg)) as c:
        d = c.get(f"/api/concepts/{s.d0}/closer").json()
        assert d["state"] == "on" and d["running"] is None
        main = c.get("/api/search/text", params={"q": "D0", "concept": s.d0, "top_k": 500}).json()
        aside = c.get("/api/search/text", params={"q": "D0", "concept": s.d0, "aside": True}).json()
        assert main["found"]["aside"] and aside["found"]["moments"] == d["aside"] and aside["items"][0]["cx"] == s.d0
        assert c.get("/api/concepts/nothing/closer").status_code == 404
        assert c.post(f"/api/concepts/{s.d0}/closer", json={"on": False}).json()["state"] == "off"
        assert "aside" not in c.get("/api/search/text", params={"q": "D0", "concept": s.d0, "top_k": 500}).json()["found"]


def test_starts_by_itself_when_nothing_else_runs(monkeypatch):
    from peaks.web import app as A

    class Jobs:
        busy, stopped, started = set(), False, []
        running = lambda self, k: k in self.busy or None  # noqa: E731
        stopped_by_you = lambda self, k: self.stopped  # noqa: E731
        paused_snapshot = lambda self: {}  # noqa: E731
        pause_pop = lambda self, k: None  # noqa: E731

        def start(self, kind, fn, blockers=()):
            assert {"embed", "ingest", "secondlook", "faces"} <= set(blockers) and kind not in blockers
            self.started.append(kind)
            return kind

    class S:
        due, _cl_error, run_closer, closer_after = True, None, None, 0.0
        index_loaded = lambda self: True  # noqa: E731
        closer_due = lambda self: self.due  # noqa: E731
    j, s, now = Jobs(), S(), [1e9]
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(A, "_closer_next", {"at": 0.0})
    for busy in ("embed", "faces", "zoom", "ingest"):                          # library work and the rest of the lane first
        j.busy = {busy}
        assert A._start_closer(s, j) is None
    j.busy, j.stopped = set(), True
    assert A._start_closer(s, j) is None
    j.stopped = False
    assert A._start_closer(s, j) == "closer" and A._start_closer(s, j) is None  # not again for ten minutes
    now[0] += 601
    s.due = False
    assert A._start_closer(s, j) is None and not A._closer_next["missed"]       # nothing to do: it doesn't ask again by itself
    now[0] += 601
    s.closer_after = now[0] + 120
    assert A._start_closer(s, j) is None and A._closer_next == {"at": now[0] + 120, "missed": True}
    s.due, s._cl_error = True, "no"
    now[0] += 121
    assert A._start_closer(s, j) == "closer" and A._closer_next["at"] == now[0] + 3600


@flat
def test_vr_concepts_have_no_part_in_it(two):
    """Taught on VR frames (its id says so): not looked at, nothing set aside, and what was goes."""
    s = two
    s.run_closer(Job())
    vr = s.d0 + "--vr"
    with s._cx_lock():
        reg = s._cx_reg()
        reg[vr] = dict(reg[s.d0])
        s._cx_save_reg(reg)
    s._cl_edit(lambda d: d["concepts"].__setitem__(vr, dict(d["concepts"][s.d0])))
    (s._cl_dir() / "maps" / vr).mkdir()
    assert s._cl_recs()[vr]["aside"] and s._cl_aside(vr) == set() and s._cl_aside(s.d0)
    assert vr not in [slug for slug, _ in s._cl_todo()]
    s.run_closer(Job())
    assert vr not in s._cl_recs() and not (s._cl_dir() / "maps" / vr).exists() and s._cl_aside(s.d0)
    mine = {c["slug"]: c["vr"] for c in s._ey_marks()}
    assert not any(v for k, v in mine.items() if not s._cx_is_vr(k)) and all(v for k, v in mine.items() if s._cx_is_vr(k))
