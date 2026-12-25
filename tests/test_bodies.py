"""The body check: Positions batches where the bodies are placed alike come first (peaks.web.bodies)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from PIL import Image  # noqa: E402
from test_concept_own_lists import lib as _lib  # noqa: E402,F401
from test_posetrial import *  # noqa: E402,F401,F403 — nothing of its own is run here

for _n in [n for n in globals() if n.startswith("test_")]:
    del globals()[_n]

from peaks.web import bodies  # noqa: E402

R = np.random.default_rng(0)
SHAPES = [np.concatenate([R.random((17, 2)) * 300 + 100, np.full((17, 1), .9)], 1).astype(np.float32) for _ in range(40)]


class Finder:
    """Knows what each picture shows by its colour: a shape number, or nobody (255)."""

    device = "cpu"

    def people(self, img):
        k = img.getpixel((0, 0))[0]
        if k == 255:
            return np.zeros((0, 5), np.float32), np.zeros((0, 17, 3), np.float32)
        j = SHAPES[k % 40] + np.concatenate([np.random.default_rng(1).normal(0, 3, (17, 2)), np.zeros((17, 1))], 1).astype(np.float32)
        x0, y0, x1, y1 = *j[:, :2].min(0), *j[:, :2].max(0)
        return np.array([[x0, y0, x1, y1, .4 if k == 254 else .9]], np.float32), j[None]


@pytest.fixture
def lib(tmp_path, monkeypatch):
    class Side:
        param = ""
    s = _lib.__wrapped__(Side, tmp_path, monkeypatch) if hasattr(_lib, "__wrapped__") else _lib._get_wrapped_function()(Side, tmp_path, monkeypatch)
    rows = {str(i): {"scene_id": str(i), "path": f"/{i}.mp4", "tier": "exceptional", "performer_ids": [f"p{i}"], "studio": None} for i in range(480)}
    s.shows, s.reads = {}, []
    monkeypatch.setattr(type(s), "_cg_side", lambda self, idx, vr: rows)
    monkeypatch.setattr(type(s), "_pt_finder", lambda self, log: Finder())

    def frame(self, path, t):
        s.reads.append((path, t))
        k = s.shows[path]
        if k is None:
            raise OSError("can't read it")
        return Image.new("RGB", (600, 600), (k, 0, 0))
    monkeypatch.setattr(type(s), "_pt_frame", frame)
    return s


def put(s, kinds, bank="acts"):
    """Batches of 16, each from its own scenes: 'same', 'mixed', 'nobody' or 'broken'."""
    groups, n = [], 0
    for g, kind in enumerate(kinds):
        items = []
        for i in range(16):
            s.shows[f"/{n}.mp4"] = {"same": g % 40, "mixed": (g * 7 + i) % 40, "strays": 39 if i % 3 else (g + i) % 38, "nobody": 255, "blurry": 254, "broken": None}[kind]
            items.append([f"k{n}", 4.0, str(n)])
            n += 1
        groups.append({"id": f"{kind}{g}", "items": items, "edge": [], "far": [], "centre": [1.0], "scenes": 16, "why": None, "names": [], "again": False, "place": 0.0})
    with s._cg_lock():
        s._cg_state(bank).update(groups=groups)
        s._cg_save(bank)


def order(s):
    return [g["id"].rstrip("0123456789") for g in s._cg_state("acts")["groups"]]


def test_same_positions_come_first_and_batches_with_nobody_last(lib):
    put(lib, ["nobody", "mixed", "same", "mixed", "broken", "same", "nobody", "mixed", "same"])
    assert lib.body_check_left() == 9
    out = lib.run_body_check()
    now = order(lib)
    assert now[:3] == ["same"] * 3 and now[-2:] == ["nobody"] * 2 and sorted(now) == sorted(["nobody"] * 2 + ["mixed"] * 3 + ["same"] * 3 + ["broken"])
    G = {g["id"]: g for g in lib._cg_state("acts")["groups"]}
    assert G["nobody0"]["why"] == bodies.NOBODY and G["same2"]["why"] is None and G["same2"]["looked"] == 16
    assert out["checked"] and lib.body_check_left() == 0


def test_the_next_check_reads_nothing_twice(lib):
    put(lib, ["mixed", "same", "mixed", "same"])
    lib.run_body_check()
    n = len(lib.reads)
    assert 0 < n <= 4 * 16 and len(set(lib.reads)) == n
    for g in lib._cg_state("acts")["groups"]:
        g.pop("bodies"), g.pop("looked")
    lib.run_body_check()
    assert len(lib.reads) == n and order(lib)[:2] == ["same"] * 2


def test_stopping_keeps_what_was_checked_and_it_carries_on(lib, monkeypatch):
    put(lib, ["mixed", "same"] * 5)

    class Job:
        progress, log = None, staticmethod(lambda *_: None)
        cancelled = property(lambda self: len(lib.reads) >= 3 * bodies.FEW)
    lib.run_body_check(Job())
    left = lib.body_check_left()
    assert 0 < left < 10
    lib.run_body_check()
    assert lib.body_check_left() == 0 and order(lib)[:5] == ["same"] * 5 and len(set(lib.reads)) == len(lib.reads)


def test_batches_you_asked_for_or_passed_on_keep_their_places(lib):
    put(lib, ["mixed", "mixed", "same", "same", "mixed"])
    G = lib._cg_state("acts")["groups"]
    G[0]["like"], G[2]["again"] = "acts", True
    lib.run_body_check()
    now = [g["id"] for g in lib._cg_state("acts")["groups"]]
    assert now[0] == "mixed0" and now[1] == "same3" and now[-1] == "same2"


def test_a_batch_named_meanwhile_stays_gone(lib):
    put(lib, ["mixed", "same", "same"])

    class Job:
        progress, cancelled, log = None, False, staticmethod(lambda *_: None)

        def __setattr__(self, k, v):
            lib._cg_state("acts")["groups"][:] = [g for g in lib._cg_state("acts")["groups"] if g["id"] != "same1"]
    lib.run_body_check(Job())
    assert "same1" not in [g["id"] for g in lib._cg_state("acts")["groups"]] and len(order(lib)) == 2


def test_places_alike_count_a_little():
    g = [{"id": "a", "bodies": .5, "place": .9}, {"id": "b", "bodies": .5, "place": .1}, {"id": "c", "bodies": .9, "place": .9}, {"id": "d", "bodies": .1, "place": .1}, {"id": "e"}]
    got = [x["id"] for x in bodies.in_order(g)]
    assert got[0] == "c" and got.index("b") < got.index("a") and got[-2:] == ["d", "e"]      # one not checked yet waits behind those that were


def test_look_again_in_positions_starts_the_check(lib, monkeypatch):
    import time

    from fastapi.testclient import TestClient

    import peaks.web.app as A

    done = []
    monkeypatch.setattr(A, "Service", lambda *a, **k: lib, raising=False)
    monkeypatch.setattr(type(lib), "run_concept_groups", lambda self, job=None, wait_on=None, bank="", like=None, skip="": {"groups": 1})
    monkeypatch.setattr(type(lib), "run_body_check", lambda self, job=None, first="acts": done.append(first) or {})
    app = A.create_app(lib.cfg)
    c = TestClient(app)
    for bank, n in (("", 0), ("wear", 1), ("acts", 2), ("body", 3), ("all", 4), ("wearvr", 4)):
        for _ in range(100):
            r = c.post("/api/concept-groups/find", json={"bank": bank})
            if r.status_code == 200:
                break
            time.sleep(.05)
        for _ in range(100):
            if len(done) >= n and not any(j["status"] == "running" for j in c.get("/api/jobs").json()):
                break
            time.sleep(.05)
        assert len(done) == n
    assert done == ["wear", "acts", "body", "acts"]                  # what you looked for comes first


def test_strays_go_to_the_end_of_a_batch_and_nothing_is_lost(lib):
    put(lib, ["strays", "mixed", "mixed"])
    was = lib._cg_state("acts")["groups"][0]["items"][:]
    lib.run_body_check()
    now = next(g for g in lib._cg_state("acts")["groups"] if g["id"] == "strays0")
    kinds = [lib.shows[f"/{x[2]}.mp4"] for x in now["items"]]
    assert kinds[:10] == [39] * 10 and 39 not in kinds[10:] and sorted(now["items"]) == sorted(was)
    assert order(lib)[0] == "strays"


def test_performers_still_take_turns_among_those_that_belong():
    p = [SHAPES[0][None]] * 13 + [SHAPES[k][None] for k in range(5, 10)]
    casts = [("a",)] * 6 + [(f"b{i}",) for i in range(12)]
    got = bodies.tidy(p, casts, list(range(18)), np.eye(18))
    assert sorted(got) == list(range(18)) and set(got[13:]) == set(range(13, 18))
    assert len({casts[i] for i in got[:8]}) == 8                     # her five others wait, but still come before the strays


def test_a_batch_only_partly_the_same_comes_behind_one_that_is(lib):
    put(lib, ["strays", "same", "strays", "same"])
    lib.run_body_check()
    assert order(lib) == ["same", "same", "strays", "strays"]


def test_saving_marks_what_was_on_your_screen_even_if_the_order_changed(lib):
    put(lib, ["strays", "mixed"])
    g = lib.concept_groups(bank="acts", n=6)["group"]
    seen = [(x["key"], x["t"]) for x in g["items"]]
    lib.run_body_check()
    after = next(x for x in lib._cg_state("acts")["groups"] if x["id"] == g["id"])["items"][:6]
    assert [(x[0], x[1]) for x in after] != seen
    lib.concept_group_name(g["id"], "mine", no=[list(seen[0])], n=6, bank="acts", shown=[list(x) for x in seen])
    slug = lib.concepts()[0]["slug"]
    marks = {(x.key, round(x.time, 2)): x.label for x in lib._cx_store().for_profile(slug)}
    assert set(marks) == set(seen) and marks[seen[0]] == 0 and sum(marks.values()) == 5


def test_copies_of_a_picture_count_once_and_go_last(lib):
    eye = np.eye(20)
    p = [SHAPES[0][None]] * 14 + [SHAPES[k][None] for k in range(5, 11)]
    p = [x / np.array([600, 600, 1], np.float32) for x in p]
    looks = eye.copy()
    looks[1:7] = eye[0]                                              # 0 to 6 are one picture
    got = bodies.tidy(p, [(f"p{i}",) for i in range(20)], list(range(20)), looks)
    assert sorted(got) == list(range(20)) and got[-6:] == [1, 2, 3, 4, 5, 6] and set(got[:8]) == {0, *range(7, 14)}
    # not quite the same look (faded, cropped): a copy only when every joint is in the same spot too
    near = np.stack([[1, 0, 0], [.9, np.sqrt(1 - .81), 0]])
    a = p[0]
    assert bodies.firsts([a, a], near).tolist() == [True, False]
    assert bodies.firsts([a, a + np.array([.1, 0, 0], np.float32)], near).tolist() == [True, True]
    assert bodies.firsts([a, a], np.eye(3)[:2]).tolist() == [True, True]      # the same position elsewhere isn't a copy


def test_a_batch_of_copies_goes_behind(lib):
    put(lib, ["same", "mixed", "same", "mixed"])
    idx = lib.index()
    for x in lib._cg_state("acts")["groups"][0]["items"]:             # one picture, in sixteen scenes
        a, _ = idx._key_rows[x[0]]
        idx.matrix[a + 2] = idx.matrix[2]
    lib.run_body_check()
    G = lib._cg_state("acts")["groups"]
    assert G[0]["id"] == "same2" and G[-1]["id"] == "same0" and G[-1]["why"] == bodies.COPIES


def passed(s, *ids):
    for g in ids:
        s.concept_group_later(g, bank="acts")


def test_one_you_passed_on_comes_back_when_tidying_made_it_good(lib):
    put(lib, ["strays", "mixed", "mixed", "mixed", "mixed", "mixed", "mixed"])
    G = lib._cg_state("acts")["groups"][0]
    G["items"] = sorted(G["items"], key=lambda x: lib.shows[f"/{x[2]}.mp4"] == 39)      # its strays were what you saw
    passed(lib, "strays0", "mixed1")
    lib.run_body_check()
    G = {g["id"]: g for g in lib._cg_state("acts")["groups"]}
    assert not G["strays0"]["again"] and G["strays0"]["second"] and G["mixed1"]["again"]
    assert next(iter(G)) == "strays0" and lib.concept_groups(bank="acts")["group"]["second"]
    passed(lib, "strays0")                                          # passed on again, tidy: that's final
    lib.run_body_check()
    G = {g["id"]: g for g in lib._cg_state("acts")["groups"]}
    assert G["strays0"]["again"] and [x.get("tidy", False) for x in lib._cg_state("acts")["later"]] == [False, False, True]


def test_undo_of_a_pass_still_works(lib):
    put(lib, ["same", "mixed"])
    lib.run_body_check()
    first = lib._cg_state("acts")["groups"][0]["id"]
    passed(lib, first)
    lib.concept_group_undo(bank="acts")
    assert lib.concept_groups(bank="acts")["group"]["id"] == first and lib._cg_state("acts")["later"] == []


def test_a_blurry_backdrop_isnt_somebody(lib):
    put(lib, ["blurry", "mixed", "mixed", "blurry"])
    lib.run_body_check()
    G = lib._cg_state("acts")["groups"]
    assert [g["why"] for g in G] == [None, None, bodies.NOBODY, bodies.NOBODY]


def one_picture(s, bank, gid, which):
    idx, xs = s.index(), next(g for g in s._cg_state(bank)["groups"] if g["id"] == gid)["items"]
    a, _ = idx._key_rows[xs[which[0]][0]]
    for i in which[1:]:
        b, _ = idx._key_rows[xs[i][0]]
        idx.matrix[b + 2] = idx.matrix[a + 2]
    return [xs[i] for i in which[1:]]


@pytest.mark.parametrize("bank", ["wear", "body"])
def test_outfits_and_attributes_lose_their_copies_and_empty_batches(lib, bank):
    put(lib, ["nobody", "mixed", "same", "mixed", "blurry", "mixed"], bank)
    copies = one_picture(lib, bank, "mixed3", [0, 2, 5])
    one_picture(lib, bank, "mixed5", list(range(12)))
    before = {g["id"]: [tuple(x) for x in g["items"]] for g in lib._cg_state(bank)["groups"]}
    lib.run_body_check(first=bank)
    G = lib._cg_state(bank)["groups"]
    # the order they were found in, not by position; what's nothing to look at goes behind
    assert [g["id"] for g in G] == ["mixed1", "same2", "mixed3", "nobody0", "blurry4", "mixed5"]
    assert [g["why"] for g in G] == [None] * 3 + [bodies.NOBODY] * 2 + [bodies.COPIES]
    assert {g["id"]: sorted(map(tuple, g["items"])) for g in G} == {k: sorted(v) for k, v in before.items()}      # nothing is lost
    assert sorted(G[2]["items"][-2:]) == sorted(copies)
    assert [tuple(x) for x in G[0]["items"]] == before["mixed1"]     # one without copies is as it was
    n = len(lib.reads)
    lib.run_body_check()
    assert len(lib.reads) == n and [g["id"] for g in lib._cg_state(bank)["groups"]] == [g["id"] for g in G]


@pytest.mark.parametrize("bank", ["wear", "body"])
def test_an_outfit_you_passed_on_comes_back_once_if_it_was_mostly_copies(lib, bank, monkeypatch):
    monkeypatch.setattr(bodies, "PAGE", 6)
    put(lib, ["mixed", "mixed", "mixed"], bank)
    one_picture(lib, bank, "mixed0", [0, 1, 2, 3])                   # four of the six you saw were one picture
    for g in ("mixed0", "mixed1"):
        lib.concept_group_later(g, bank=bank)
    lib.run_body_check(first=bank)
    G = {g["id"]: g for g in lib._cg_state(bank)["groups"]}
    assert list(G) == ["mixed2", "mixed0", "mixed1"] or list(G) == ["mixed0", "mixed2", "mixed1"]
    assert G["mixed0"]["second"] and not G["mixed0"]["again"] and G["mixed1"]["again"]
    lib.concept_group_later("mixed0", bank=bank)
    lib.run_body_check(first=bank)
    assert {g["id"]: g["again"] for g in lib._cg_state(bank)["groups"]}["mixed0"]                 # that was the one chance


def test_the_list_you_looked_at_is_done_first(lib):
    put(lib, ["mixed"] * 3)
    put(lib, ["mixed"] * 2, "wear")
    said = []

    class Job:
        cancelled, log = False, staticmethod(lambda *_: None)

        def __setattr__(self, k, v):
            said.append(v.get("bank"))
    lib.run_body_check(Job(), first="wear")
    got = [b for b in said if b]
    assert got[0] == "wear" and got[-1] == "acts"
