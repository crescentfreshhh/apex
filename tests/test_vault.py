"""The vault: the best scenes come out on top, blind both ways, and your place, the % and the size hold."""

import json
import sys
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from peaks import vault as vt  # noqa: E402
from test_highlights import _sc  # noqa: E402
from test_perf_review import FakeStash  # noqa: E402

EXC, LEG, MER, NONE, REJ = (100, 17), (100, 18), (100, 19), (None, 0), (20, 0)
F = 300


# --- the scoring ------------------------------------------------------------------------------

def test_moments_are_apart_and_not_one_long_stretch():
    t = np.arange(300) * 2.0
    s = np.full(300, 0.1)
    s[50:60] = 0.9                                                  # 20 seconds of it
    m = vt.moments(t, s, 0.8)
    assert m["n"] == 1 and m["spread"] == 0.2 and 100 <= m["at"][0] <= 120 and len(m["at"]) == vt.BEST
    for k in (10, 130, 250):
        s[k] = 0.95
    m = vt.moments(t, s, 0.8)
    assert m["n"] == 4 and m["spread"] >= 0.6
    assert min(abs(a - b) for i, a in enumerate(m["at"]) for b in m["at"][:i]) >= vt.GAP


def _made_up(seed, n=600):
    """Scenes that are truly good or not, in every area; grades follow that loosely, length not at all."""
    r = np.random.default_rng(seed)
    good, length = r.standard_normal(n), r.uniform(600, 4200, n)
    J = 40
    H = (r.random((n, J)) < 1 / (1 + np.exp(1.6 - (0.9 * good[:, None] * (np.arange(J) < 20)) - (length[:, None] - 2400) / 2400))).astype(float)
    who = [[f"p{x}"] for x in r.integers(0, n // 12, n)]
    grade = good + 1.2 * r.standard_normal(n)
    top, rest = grade > 0.6, grade < -0.2
    w = vt.Worth(H, top, rest, who)
    c, _, _ = vt.concepts(H, np.where(H > 0, 0.7, np.nan), ["looks", "action"] * (J // 2), w, who, length)
    m, _ = vt.great_moments(np.maximum(0, 6 + 3 * good + length / 600 + 2 * r.standard_normal(n)).round(), good + 0.8 * r.standard_normal(n), np.clip(0.5 + 0.2 * good, 0, 1), length)
    p, _ = vt.performer(good + r.standard_normal(n), np.full(n, 0.5), 0.2 * good, np.ones(n))
    q, _ = vt.picture(good + 1.5 * r.standard_normal(n), np.full(n, np.nan))
    return good, length, grade, np.stack([c, m, p, q], axis=1), who


def test_the_best_come_out_on_top():
    def share(v, good):
        return len(set(np.argsort(-v)[:60]) & set(np.argsort(-good)[:60])) / 60

    got = []
    for s in range(8):
        good, length, grade, P, _ = _made_up(s)
        got.append([share(vt.total(P, None), good), share(grade, good), share(length, good), np.corrcoef(vt.total(P, None), length)[0, 1]])
    ours, by_grade, by_length, lean = np.mean(got, axis=0)
    assert ours > by_grade + 0.15 and ours > by_length + 0.4 and abs(lean) < 0.25


def test_no_area_carries_a_scene_alone():
    assert vt.total([[1, 0.2, 0.2, 0.2]], None)[0] < vt.total([[0.6, 0.6, 0.6, 0.6]], None)[0]


def test_unknown_is_the_middle():
    a, known = vt.picture(np.array([10.0, 90.0, np.nan, 50.0]), np.full(4, np.nan))
    assert a[0] < a[2] < a[1] and known[2] == 0 and a[2] == 0.5


def test_a_performer_does_not_judge_their_own_concepts():
    r = np.random.default_rng(0)
    H = np.zeros((200, 2))
    who = [[f"p{i % 40}"] for i in range(200)]
    top = r.random(200) < 0.5
    mine = np.array([w == ["p0"] for w in who])
    H[mine & top, 0] = 1
    w = vt.Worth(H, top, ~top, who)
    assert w.without(["p0"])[0] == pytest.approx(w.without(["p0"])[1])                  # only theirs: nothing's known without them
    assert vt.WORTH[0] <= w.without(["p1"])[0] < 1.6                                     # and one voice makes little of it


def test_another_balance_only_when_your_answers_say_so():
    def run(seed, n, plant):
        r = np.random.default_rng(seed)
        P, who = np.clip(r.normal(0.6, 0.15, (n, 4)), 0, 1), r.integers(0, 24, n).astype(str)
        z = P[:, 2]
        yes = r.random(n) < (1 / (1 + np.exp(-2.5 * (z - z.mean()) / z.std())) if plant else 0.5)
        return vt.suggest(P, yes, who, None)

    got = [run(s, 120, True) for s in range(20)]
    assert sum(g is not None for g in got) >= 17 and all(g["balance"]["performer"] > 25 and sum(g["balance"].values()) == 100 for g in got if g)
    assert sum(run(s, n, False) is not None for s in range(40) for n in (40, 120)) <= 4
    assert run(1, 25, True) is None


# --- in Peaks ----------------------------------------------------------------------------------

class Lib:
    def __init__(self, tmp_path, monkeypatch, scenes, good):
        import peaks.web.service as svc_mod
        from peaks.config import Config

        self.stash, self.good, self.svc_mod = FakeStash(scenes), good, svc_mod
        self.cfg = Config()
        self.cfg.embedding.cache_dir, self.cfg.modeling.dir = str(tmp_path / "cache"), str(tmp_path / "models")
        monkeypatch.setattr(svc_mod.Service, "client", lambda s: self.stash)
        monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda s: self.stash)
        self.index()
        monkeypatch.setattr(svc_mod.Service, "_hl_loaded", lambda s, m: self.idx)
        monkeypatch.setattr(svc_mod.Service, "index", lambda s, m=None: self.idx)
        monkeypatch.setattr(svc_mod.Service, "_taste_scores", lambda s, m, profile=None, wait=True: (self.taste, "classifier"))
        self.s = svc_mod.Service(self.cfg)

    def index(self):
        """Every scene's frames; how many stand out follows how good it is."""
        from peaks.search import SearchIndex

        sids = list(self.stash.s)
        idx = SearchIndex(None, "m")
        idx.matrix, idx.times = np.ones((F * len(sids), 2), np.float32), np.tile(np.arange(F, dtype=np.float32) * 6.0, len(sids))
        idx.keys, idx.scene_ids = [f"k{x}" for x in sids for _ in range(F)], [x for x in sids for _ in range(F)]
        idx._key_rows = {f"k{x}": (i * F, (i + 1) * F) for i, x in enumerate(sids)}
        idx.key_meta = {f"k{x}": {"scene_id": x} for x in sids}
        t = []
        for x in sids:
            r = np.random.default_rng(sum(map(ord, x)))
            v = r.uniform(0.05, 0.4, F)
            v[r.choice(F, int(4 + 40 * self.good[x]), replace=False)] = 0.6 + 0.39 * self.good[x]
            t.append(v)
        self.idx, self.taste = idx, np.concatenate(t).astype(np.float32)

    def again(self):
        """The server started afresh."""
        self.s = self.svc_mod.Service(self.cfg)
        return self.s

    def add(self, sid, scene, good):
        self.stash.s[sid] = {"tag_ids": [], **scene}
        self.good[sid] = good
        self.index()
        self.s._catalogue_all(refresh=True)
        self.s.vault_run()


@pytest.fixture
def lib(tmp_path, monkeypatch):
    """6 performers with 14 scenes each and one with 4; how good a scene is has nothing to do with its grade."""
    r = np.random.default_rng(3)
    sc, good = {}, {}
    for p in range(7):
        for k in range(14 if p < 6 else 4):
            sid = f"s{p}x{k}"
            sc[sid] = {**_sc((NONE, EXC, LEG, LEG)[k % 4], [(f"p{p}", f"Name {p}")], studio=f"S{k % 3}"), "duration": 1800, "size": 10 ** 9 * (k + 1), "path": f"/lib/GRADEFOLDER/{sid}.mp4"}
            good[sid] = float(r.random()) * (0.35 if p == 5 else 1.0)
    sc["duo"] = {**_sc(LEG, [("p0", "Name 0"), ("p1", "Name 1")]), "duration": 1800, "size": 5 * 10 ** 9}
    sc["trio"] = {**_sc(LEG, [("p0", "Name 0"), ("p1", "Name 1"), ("p2", "Name 2")]), "duration": 1800, "size": 5 * 10 ** 9}
    sc["bad"] = {**_sc(REJ, [("p0", "Name 0")]), "duration": 1800}
    sc["vr"] = {**_sc(LEG, [("p0", "Name 0")], tags=["Virtual Reality"]), "duration": 1800}
    good.update(duo=1.0, trio=1.0, bad=1.0, vr=1.0)
    lb = Lib(tmp_path, monkeypatch, sc, good)
    assert lb.s.vault_run() and not lb.s.vault_run()
    return lb


def _open(s, pid):
    return [x["scene_id"] for x in s.vault_of(pid)["items"] if not x["say"]]


def test_everything_the_best_ten_first(lib):
    s = lib.s
    d = s.vault()
    assert d["ready"] and d["pct"] == 0 and d["size"]["n"] == 0
    for p in "1234":
        mine = {x: g for x, g in lib.good.items() if x.startswith(f"s{p}x")}
        best = sorted(mine, key=mine.get, reverse=True)
        assert len(set(best[:8]) & set(_open(s, f"p{p}")[:10])) >= 7 and set(mine) <= set(_open(s, f"p{p}"))
    assert len(_open(s, "p6")) == 4                                                        # all there is
    every = {x for i in range(7) for x in _open(s, f"p{i}")}
    assert not every & {"bad", "vr", "trio"} and "duo" in _open(s, "p0") and "duo" in _open(s, "p1")
    assert _open(s, "group") == ["trio"] and d["group"]["n"] == 1
    assert all(x["counts"] for x in d["list"]) and d["performers"] == len(d["list"]) and d["total"] == len(every)      # everyone, whatever their best is


def test_everyone_with_a_scene_counts_and_so_does_who_comes_later(lib):
    s = lib.s
    s.store().map_set("vault_set", "counted", ["p1"])                                        # (it used to be fixed at your first answer)
    s.vault_answer("p1", _open(s, "p1")[0], "no")
    was = s.vault()
    assert was["performers"] == len(was["list"]) > 5 and 0 < was["pct"] < 100
    lib.add("late", {**_sc(NONE, [("p77", "Name 77")]), "duration": 1800}, 0.0)               # nothing special, by someone new
    d = s.vault()
    assert (d["performers"], d["total"], d["judged"], d["done"]) == (was["performers"] + 1, was["total"] + 1, was["judged"], was["done"])
    assert next(x for x in d["list"] if x["id"] == "p77")["state"] == "fresh" and d["new"] == was["new"]
    s.grade_scene("late", "merveilleuse")                                                     # in by another way: nothing left to ask
    d = s.vault()
    assert (d["performers"], d["total"], d["done"]) == (was["performers"] + 1, was["total"], was["done"] + 1)
    assert next(x for x in d["list"] if x["id"] == "p77")["state"] == "done"
    s.grade_scene("late", "reject")
    assert s.vault()["performers"] == was["performers"]


def test_who_is_still_to_come_is_counted_until_their_scene_is_scored(lib, monkeypatch):
    s = lib.s
    assert s.vault()["waiting"] == 0
    monkeypatch.setattr(type(s), "_vault_men", lambda self: {"m1"})
    for sid, tier, who, tags in (("w1", NONE, ["p80", "m1"], []), ("w2", LEG, ["p80", "p1"], []), ("w3", REJ, ["p81"], []),
                                 ("w4", LEG, ["p82"], ["Virtual Reality"]), ("w5", LEG, ["p83", "p84", "p85"], [])):
        lib.stash.s[sid] = {**_sc(tier, [(p, p.upper()) for p in who], tags=tags), "tag_ids": [], "duration": 1800}
    s._catalogue_all(refresh=True)                                                            # there, but no frames yet
    d = s.vault()
    assert d["waiting"] == 1 and "p80" not in [x["id"] for x in d["list"]]                    # not a man, a reject's, VR's, a group's, or someone on the list
    lib.good.update(dict.fromkeys(("w2", "w3", "w4", "w5"), 0.0))
    lib.add("w1", lib.stash.s["w1"], 0.0)
    d = s.vault()
    assert d["waiting"] == 0 and next(x for x in d["list"] if x["id"] == "p80")["state"] == "fresh"


def test_men_do_not_count(lib, monkeypatch):
    s = lib.s
    monkeypatch.setattr(type(s), "_vault_men", lambda self: {"p2"})
    s.store().map_set("top_stays", "nothing", {"at": 0})
    d = json.loads(s._vault_path().read_text())
    s._vault_path().write_text(json.dumps({**d, "sig": "before"}))
    s.vault_run()
    d = s.vault()
    assert [x["id"] for x in d["list"] if not x["counts"]] == ["p2"] and d["performers"] == len(d["list"]) - 1


def test_a_card_says_what_the_file_is(lib):
    s = lib.s
    a, b = _open(s, "p1")[:2]
    lib.stash.s[a].update(width=1920, height=1080)
    lib.stash.s[b].update(width=None, height=None)
    s._catalogue_all(refresh=True)
    got = {x["scene_id"]: x["res"] for x in s.vault_of("p1")["items"]}
    assert got[a] == "1080p" and got[b] is None


def test_every_file_says_how_good_its_picture_is(lib, monkeypatch):
    s = lib.s
    monkeypatch.setattr(type(s), "picture_scores", lambda self: {"s1x0": {"score": 81.6}, "s1x1": {"score": None}})
    d = {x["scene_id"]: x for x in s.vault_of("p1")["items"]}
    assert d["s1x0"]["pic"] == 82 and d["s1x1"]["pic"] is None and d["s1x2"]["pic"] is None and "seen" not in d["s1x0"]
    r = s.vault_answer("p1", "s1x0", "no")["item"]
    assert r["pic"] == 82 and "Picture" not in " ".join(r["seen"]["why"])
    assert [x["pic"] for x in s.vault_out()["items"]] == [82]


def test_all_there_is_to_judge_gets_its_picture_measured(lib, monkeypatch):
    s = lib.s
    s.vault_answer("p5", _open(s, "p5")[0], "no")                                              # the weakest, but you've started
    ids, left = s.vault_picture_ids(), {x for p in s._vault_lists()["who"].values() for x in p["open"]}
    n = len(_open(s, "p5"))
    assert set(ids[:n]) == set(_open(s, "p5")) and set(ids[:len(left)]) == left and not {"bad", "vr"} & set(ids)
    top = s._vault_lists()["tot"]
    rest = [max(top[x].values()) for x in ids[n:len(left)]]
    assert rest == sorted(rest, reverse=True) and ids[len(left):] == [x for x in s.vault_measure_ids() if x not in left]
    monkeypatch.setattr(type(s), "_pic_needs", lambda self, r: r["scene_id"] != ids[0])
    owed, rest = s._pic_todo_raw(s._catalogue_all())
    got = [r["scene_id"] for r in owed if not r.get("vr")]
    assert got == ids[1:] and rest == [] and "bad" not in got


def test_a_grade_does_not_move_a_score(lib):
    s = lib.s
    was = s._vault_read()["scenes"]["s1x0"]
    s.grade_scene("s1x0", "legendaire")
    assert s.vault_run()
    assert s._vault_read()["scenes"]["s1x0"] == was


SECRETS = ("tier", "rating", "o_counter", "legendaire", "exceptionnelle", "unreviewed", "gradefolder", "path", '"tags"', "organized", "prev")


def _blind(d):
    text = json.dumps(d, ensure_ascii=False).lower().replace("é", "e")
    assert not [w for w in SECRETS if w in text]
    for x in d.get("items", [d["item"]] if "item" in d else []):
        assert ("seen" in x) == bool(x["say"]), x
        assert not {"score", "above", "parts", "why"} & set(x)
    assert "score" not in json.dumps([x for x in d.get("items", []) if not x["say"]])


def test_nothing_gives_the_grade_away(lib):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    s = lib.s
    app_mod_service = app_mod.Service
    app_mod.Service = lambda *a, **k: s
    try:
        with TestClient(app_mod.create_app(None)) as c:
            _blind(c.get("/api/vault").json())
            a, b = _open(s, "p1")[:2]
            _blind(c.get("/api/vault/p1").json())
            for body in ({"scene_id": a, "say": "yes"}, {"scene_id": b, "say": "no"}, {"scene_id": a, "say": "undo"}):
                r = c.post("/api/vault/answer", json={"pid": "p1", **body})
                assert r.status_code == 200
                _blind(r.json())
                _blind(c.get("/api/vault/p1").json())
            _blind(c.get("/api/vault").json())
            assert c.post("/api/vault/answer", json={"pid": "p1", "scene_id": "bad", "say": "yes"}).status_code == 404
            assert c.post("/api/vault/answer", json={"pid": "p1", "scene_id": b, "say": "maybe"}).status_code == 400
            assert c.post("/api/vault/what", json={}).status_code == 404 and c.get("/api/vault/nope").status_code == 404
            assert c.post("/api/vault/balance", json={"balance": {"concepts": 1}}).status_code == 400
    finally:
        app_mod.Service = app_mod_service


def test_the_order_says_nothing_until_it_is_done(lib):
    s = lib.s
    open_ = _open(s, "p2")
    assert open_ == _open(s, "p2")
    by = sorted(open_, key=lambda x: -max(s._vault_totals(s._vault_read(), x).values()))
    assert open_ != by and open_[:10] != by[:10] and set(open_[:10]) == set(by[:10])                 # the best ten first, in no order
    for x in open_:
        assert "agreed" not in s.vault_of("p2")
        s.vault_answer("p2", x, "no")
    d = s.vault_of("p2")
    assert d["done"] and [x["scene_id"] for x in d["items"]] == by and d["of"] == len(open_) and 0 <= d["agreed"] <= d["of"] and d["line"] > 0


def test_admit_undo_and_the_size(lib):
    s = lib.s
    a = _open(s, "p1")[0]
    was = {k: lib.stash.s[a].get(k) for k in ("rating100", "o_counter", "tag_ids", "organized")}
    r = s.vault_answer("p1", a, "yes")
    assert r["item"]["say"] == "yes" and r["item"]["seen"]["score"] >= 0 and s._cat_update_row(a)["tier"] == "merveilleuse"
    assert r["progress"]["size"]["n"] == 1 and r["progress"]["size"]["bytes"] == lib.stash.s[a]["size"] and r["progress"]["judged"] == 1
    assert r["progress"]["size"]["grew"] == lib.stash.s[a]["size"]
    first = s.store().map_get("vault_say", a)["first"]
    r = s.vault_answer("p1", a, "undo")
    assert r["item"]["say"] is None and r["progress"]["size"]["n"] == 0 and r["progress"]["judged"] == 0 and a in _open(s, "p1")
    now = {k: lib.stash.s[a].get(k) for k in was}
    assert (now["rating100"] or None, now["o_counter"]) == (was["rating100"] or None, was["o_counter"])
    s.vault_answer("p1", a, "no")
    assert first == "yes" == s.store().map_get("vault_say", a)["first"]                       # what you said before you saw the score
    # graded elsewhere: it's in the size, and settled
    b = _open(s, "p1")[0]
    s.grade_scene(b, "merveilleuse")
    p = s._vault_progress()
    assert p["size"]["n"] == 1 and p["judged"] == 2 and b not in _open(s, "p1")
    assert b not in json.dumps(s.vault_of("p1")["items"])                                      # and nothing says why


def test_a_failed_grade_keeps_nothing(lib, monkeypatch):
    s = lib.s
    a = _open(s, "p1")[0]
    monkeypatch.setattr(type(s), "grade_scene", lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("Stash is down")))
    with pytest.raises(RuntimeError):
        s.vault_answer("p1", a, "yes")
    assert s.store().map_all("vault_say") == {} and s.store().map_all("vault_round") == {} and s.vault()["pct"] == 0


def test_the_list_holds_still_and_100_is_reached(lib):
    s = lib.s
    s.vault_answer("p1", _open(s, "p1")[0], "no")
    ids, total = s.vault_of("p1"), s.vault()["total"]
    have = sorted(x["scene_id"] for x in ids["items"])
    s.vault_set_balance({"concepts": 0, "moments": 100, "performer": 0, "picture": 0})
    lib.taste[:] = lib.taste[::-1]                                                              # everything's score is another
    s.__dict__["_taste_v"] = 1
    s.store().map_set("top_stays", "nothing", {"at": 0})
    s.vault_run()
    assert sorted(x["scene_id"] for x in s.vault_of("p1")["items"]) == have
    last, n = 0, 0
    while (nx := s.vault()["next"]):
        r = s.vault_answer(nx["pid"], nx["scene_id"], "yes" if n % 3 else "no")
        assert r["progress"]["pct"] >= last
        last, n = r["progress"]["pct"], n + 1
        assert n < 200
    d = s.vault()
    assert d["pct"] == 100 and d["judged"] == d["total"] and abs(d["total"] - total) <= 2 and d["done"] == d["performers"]
    a = next(x["scene_id"] for x in s.vault_of("p1")["items"])
    assert s.vault_answer("p1", a, "undo")["progress"]["pct"] < 100 and s.vault()["pct"] < 100


def test_a_shared_scene_counts_once(lib):
    s = lib.s
    n = len(_open(s, "p1"))
    r = s.vault_answer("p0", "duo", "no")
    assert r["progress"]["judged"] == 1
    d = {x["id"]: x for x in s.vault()["list"]}
    assert d["p0"]["judged"] == d["p1"]["judged"] == 1 and d["p1"]["n"] == n and "duo" not in _open(s, "p1")


def test_carry_on_where_you_were(lib):
    s = lib.s
    assert not s.vault()["next"]["again"]
    ids = _open(s, "p3")
    s.vault_place("p3", ids[4], 812.34)
    s = lib.again()                                                                             # another device, the server restarted
    n = s.vault()["next"]
    assert (n["pid"], n["scene_id"], n["t"], n["again"]) == ("p3", ids[4], 812.3, True)
    while s.__dict__.get("_cat_refreshing"):                                                    # (its first read of Stash, from before the delete)
        time.sleep(0.01)
    del lib.stash.s[ids[4]]                                                                 # and it was deleted meanwhile
    s._catalogue_all(refresh=True)
    n = s.vault()["next"]
    assert n["pid"] == "p3" and n["scene_id"] in _open(s, "p3") and n["t"] is None and ids[4] not in _open(s, "p3")


def test_a_place_to_go_back_to_or_only_who_is_next(lib):
    s = lib.s
    n = s.vault()["next"]
    assert not n["here"] and n["after"] is None
    s.vault_place("p3", _open(s, "p3")[1], 5.0)
    assert s.vault()["next"]["here"]
    for x in _open(s, "p3"):
        s.vault_answer("p3", x, "no")
    n = s.vault()["next"]
    assert not n["here"] and n["after"] == "p3" and n["pid"] != "p3"


def test_later_goes_to_the_end(lib):
    s = lib.s
    ids = _open(s, "p4")
    s.vault_later("p4", ids[0])
    assert _open(s, "p4") == [*ids[1:], ids[0]] and len(ids) == 14


def test_a_list_started_when_it_was_ten_gets_the_rest(lib):
    s = lib.s
    ids = _open(s, "p4")
    s.store().map_set("vault_round", "p4", {"ids": ids[:10], "more": [], "new": [], "later": [], "at": time.time()})
    s.store().map_set_many("vault_say", {x: {"say": "no", "first": "no", "pid": "p4", "at": time.time()} for x in ids[:10]})
    d = s.vault()
    assert next(x for x in d["list"] if x["id"] == "p4")["state"] == "going" and d["new"] == 0
    assert _open(s, "p4") and set(_open(s, "p4")) == set(ids[10:]) and not s.vault_of("p4")["done"]
    for x in ids[10:]:
        s.vault_answer("p4", x, "no")
    assert s.vault_of("p4")["done"] and s.vault_of("p4")["of"] == 14


def test_a_new_scene_speaks_up_once(lib):
    s = lib.s
    for x in _open(s, "p1"):
        s.vault_answer("p1", x, "no")
    assert s.vault()["new"] == 0
    new = {**_sc(NONE, [("p1", "Name 1")]), "duration": 1800, "size": 10 ** 9}
    lib.add("strong", dict(new), 0.0)                                                           # however good it is
    d = s.vault()
    assert d["new"] == 1 and next(x for x in d["list"] if x["id"] == "p1")["state"] == "going"
    assert [x["scene_id"] for x in s.vault_of("new")["items"]] == ["strong"] and _open(s, "p1") == ["strong"]
    s.vault_run()
    assert s.vault()["new"] == 1
    s.vault_answer("p1", "strong", "no")
    assert s.vault()["new"] == 0 and s.vault_of("p1")["done"]
    lib.add("many", {**_sc(NONE, [("p1", "Name 1"), ("p2", "x"), ("p3", "y")]), "duration": 1800}, 1.0)
    assert s.vault()["new"] == 0 and "many" in _open(s, "group")


def test_credits_changed(lib):
    s = lib.s
    s.vault_answer("p0", next(x for x in _open(s, "p0") if x != "duo"), "no")
    assert "duo" in _open(s, "p0")
    lib.stash.s["duo"].update({k: v for k, v in lib.stash.s["trio"].items() if k.startswith("performers")})
    s._catalogue_all(refresh=True)
    s.vault_run()
    assert "duo" not in _open(s, "p0") and set(_open(s, "group")) == {"duo", "trio"}


def test_stays_legendaire_is_a_no_here(lib):
    s = lib.s
    a, n = next(x for x in _open(s, "p1") if s._cat_update_row(x)["tier"] == "legendaire"), len(_open(s, "p1"))
    s.topshelf_stays(a)
    assert a not in _open(s, "p1") and len(_open(s, "p1")) == n - 1


def test_reading_writes_nothing(lib):
    s = lib.s
    s.vault_answer("p1", _open(s, "p1")[0], "no")
    s.vault_run()
    before = {n: json.dumps(s.store().map_all(n)) for n in ("vault_say", "vault_round", "vault_set", "vault_days")}, s._vault_path().stat().st_mtime_ns
    s.vault(), s.vault_of("p2"), s.vault_of("group"), s.vault_of("new"), s.vault_measure_ids(), s.vault_picture_ids()
    assert not s.vault_run()
    assert before == ({n: json.dumps(s.store().map_all(n)) for n in before[0]}, s._vault_path().stat().st_mtime_ns)


def test_what_is_near_the_line_is_measured_first(lib):
    s = lib.s
    near = s.vault_measure_ids()
    assert near and not {"bad", "vr"} & set(near)
    assert "s5x0" not in near or lib.good["s5x0"] > 0.2


def test_admitting_while_the_library_is_checked(lib, monkeypatch):
    """The library check is halfway when a grade clears what Peaks knew of the scene, to read it back."""
    s, T = lib.s, type(lib.s)
    s.cfg.library.path = "/lib"
    for x, v in lib.stash.s.items():
        v["path"] = v.get("path") or f"/lib/{x}.mp4"
    s._catalogue_all(refresh=True)
    n, a, back = len(s._catalogue_all()), _open(s, "p1")[0], T._cat_update_row
    monkeypatch.setattr(T, "_changed_in_stash_since", lambda self, t: (self.invalidate_meta(a), {"s2x0"})[1])
    known = dict(s._meta[a])
    monkeypatch.setattr(T, "_cat_update_row", lambda self, sid: (self._meta.setdefault(sid, known), self._catalogue_fetch(), back(self, sid))[2])
    r = s.vault_answer("p1", a, "yes")
    assert r["item"]["say"] == "yes" and r["item"]["seen"] and r["progress"]["size"]["n"] == 1
    assert len(s._catalogue_all()) == n and next(x for x in s._catalogue_all() if x["scene_id"] == a)["tier"] == "merveilleuse"


def test_a_grade_saved_while_the_list_is_being_made(lib, monkeypatch):
    s = lib.s
    a, T = _open(s, "p1")[0], type(lib.s)
    real = T._sync_hidden_from_ratings

    def between(self, rows):                                                  # the rows are made, the list isn't in place yet
        monkeypatch.setattr(T, "_sync_hidden_from_ratings", real)
        self.grade_scene(a, "merveilleuse")
        return real(self, rows)
    monkeypatch.setattr(T, "_sync_hidden_from_ratings", between)
    s._catalogue_fetch()
    assert next(x for x in s._catalogue_all() if x["scene_id"] == a)["tier"] == "merveilleuse"


def test_a_scene_missing_from_the_list_still_gets_its_answer(lib, monkeypatch):
    s = lib.s
    a, T = _open(s, "p1")[0], type(lib.s)
    real = T.grade_scene

    def drops(self, sid, *x, **k):
        out = real(self, sid, *x, **k)
        self._cat_cache = (self._cat_cache[0], [r for r in self._cat_cache[1] if r["scene_id"] != sid])
        return out
    monkeypatch.setattr(T, "grade_scene", drops)
    r = s.vault_answer("p1", a, "yes")
    assert r["item"]["say"] == "yes" and r["item"]["title"]


# --- names that are really tags ---------------------------------------------------------------------------

UP = ("up", "Upscale")


def _credit(lib, sid, *who):
    lib.stash.s[sid].update({k: v for k, v in _sc(LEG, list(who)).items() if k.startswith("performers")})


def test_upscale_is_not_a_person(lib):
    s = lib.s
    names = {f"p{i}": (f"p{i}", f"Name {i}") for i in range(7)}
    was = s._vault_read()["scenes"]
    _credit(lib, "duo", names["p0"], names["p1"], UP)
    _credit(lib, "trio", names["p0"], names["p1"], names["p2"], ("up", "UPSCALE "))
    _credit(lib, "s1x0", UP, names["p1"])
    s._catalogue_all(refresh=True)
    s.vault_run()
    now = s._vault_read()["scenes"]
    assert all(now[x] == was[x] for x in ("duo", "trio", "s1x0"))                        # scored as if it weren't there
    assert "duo" in _open(s, "p0") and "duo" in _open(s, "p1") and _open(s, "group") == ["trio"]
    for x in ("p0", "p1", "group"):
        assert "upscale" not in json.dumps(s.vault_of(x)).lower()
    d = s.vault()
    assert "upscale" not in json.dumps(d).lower() and "up" not in {x["id"] for x in d["list"]} and d["unnamed"] == 0


def test_only_upscale_has_to_be_named(lib):
    s = lib.s
    a = _open(s, "p1")[0]
    _credit(lib, a, UP)
    s._catalogue_all(refresh=True)
    s.vault_run()
    assert s.vault()["unnamed"] == 1 and not any(a in _open(s, f"p{i}") for i in range(7)) and s._is_orphan(s._cat_update_row(a))
    _credit(lib, a, UP, ("p1", "Name 1"))
    s._catalogue_all(refresh=True)
    s.vault_run()
    assert s.vault()["unnamed"] == 0 and a in _open(s, "p1")


def test_what_was_judged_before_stays(lib, monkeypatch):
    s = lib.s
    monkeypatch.setattr(type(s), "_excluded_performers", lambda self: set())              # as it was: Upscale made three
    _credit(lib, "duo", ("p0", "Name 0"), ("p1", "Name 1"), UP)
    s._catalogue_all(refresh=True)
    s.vault_run()
    assert set(_open(s, "group")) == {"duo", "trio"}
    s.vault_answer("p1", _open(s, "p1")[0], "no")
    s.vault_answer("group", "trio", "no")
    fixed = sorted(x["scene_id"] for x in s.vault_of("p1")["items"])
    monkeypatch.setattr(type(s), "_excluded_performers", lambda self: {"upscale"})
    assert s.vault_run()
    assert sorted(x["scene_id"] for x in s.vault_of("p1")["items"]) == sorted([*fixed, "duo"])           # what's theirs now comes along
    assert "duo" in _open(s, "p0") and "duo" not in _open(s, "group") and s.vault()["new"] == 0
    assert [x["scene_id"] for x in s.vault_of("group")["items"] if x["say"] == "no"] == ["trio"]


# --- naming a scene ------------------------------------------------------------------------------------------

def _finish(s, pid):
    for x in _open(s, pid):
        s.vault_answer(pid, x, "no")


def _name(lib, sid, *who):
    _credit(lib, sid, *who)
    lib.s._catalogue_all(refresh=True)
    lib.s.vault_run()


@pytest.mark.parametrize("before", [(), (UP,)], ids=["nobody", "only Upscale"])
def test_a_named_orphan_is_new_once(lib, before):
    s, p1 = lib.s, ("p1", "Name 1")
    lib.stash.s["strong"] = {"tag_ids": [], **_sc(NONE, list(before)), "duration": 1800, "size": 10 ** 9}
    lib.good["strong"] = 0.5
    lib.index()
    s._catalogue_all(refresh=True)
    s.vault_run()
    _finish(s, "p1")
    assert s.vault()["new"] == 0 and s.vault()["unnamed"] == 1
    _name(lib, "strong", *before, p1)
    assert s.vault()["new"] == 1 and _open(s, "p1") == ["strong"]
    _name(lib, "strong", *before)                                                             # undone
    assert s.vault()["new"] == 0 and not _open(s, "p1")
    _name(lib, "strong", *before, p1)
    assert s.vault()["new"] == 1 and _open(s, "p1") == ["strong"]
    s.vault_answer("p1", "strong", "no")
    s.vault_run()
    assert s.vault()["new"] == 0 and s.vault_of("p1")["done"]


def test_a_second_name_is_new_to_them_only(lib):
    s = lib.s
    _finish(s, "p1"), _finish(s, "p2")
    lib.add("one", {**_sc(NONE, [("p1", "Name 1")]), "duration": 1800}, 1.0)
    assert _open(s, "p1") == ["one"]
    before = s.store().map_get("vault_round", "p1")
    _name(lib, "one", ("p1", "Name 1"), ("p2", "Name 2"))
    assert _open(s, "p2") == ["one"] and s.store().map_get("vault_round", "p1") == before and s.vault()["new"] == 1
    s.vault_answer("p2", "one", "yes")
    assert s.vault()["new"] == 0 and not _open(s, "p1")


def test_the_update_is_quiet_but_for_orphans_named_since(lib):
    """What's seen used to be kept by scene."""
    s = lib.s
    for x in ("named", "older"):
        lib.stash.s[x] = {"tag_ids": [], **_sc(NONE, [UP]), "duration": 1800, "size": 10 ** 9}
        lib.good[x] = 1.0
    lib.index()
    s._catalogue_all(refresh=True)
    s.vault_run()
    _finish(s, "p1")
    d = json.loads(s._vault_path().read_text())
    d["seen"], d["sig"] = {k: 0.0 for k in [*d["scenes"], "named", "older"]}, "before"
    s._vault_path().write_text(json.dumps(d))
    r = s.store().map_get("vault_round", "p1")
    s.store().map_set("vault_round", "p1", {**r, "at": r["at"] - 60})
    s._log_scene("performers", {"scene_id": "named"}, source="orphans", before=["up"], after=["up", "p1"])
    for x in ("named", "older"):
        _credit(lib, x, UP, ("p1", "Name 1"))
    s._catalogue_all(refresh=True)
    s.vault_run()
    assert _open(s, "p1") == ["named", "older"] and s.vault()["new"] == 1                    # (both are asked about; you're told of one)
    s.store().map_set("top_stays", "nothing", {"at": 0})
    assert s.vault_run() and s.vault()["new"] == 1


def test_naming_many_is_one_look(lib, monkeypatch):
    import peaks.web.concepts as cx

    s, looks = lib.s, []

    def highlights_warm(self, wait=False):
        looks.append(1)
    monkeypatch.setattr(type(s), "highlights_warm", highlights_warm)
    monkeypatch.setattr(cx, "WARM_AFTER", 0.3)
    lib.stash.performers = [{"id": "p1", "name": "Name 1"}, {"id": "p9", "name": "Name 9"}]
    for x in ("s2x0", "s2x1", "s2x2", "s2x3"):
        s.add_performer(x, "p9")
    assert not looks
    time.sleep(0.8)
    assert looks == [1]


# --- nothing in it goes without asking ---------------------------------------------------------------

def test_a_vault_scene_is_not_deleted_unasked(lib, monkeypatch, tmp_path):
    from peaks.web.library import VaultHeld

    s = lib.s
    s.grade_scene("s1x1", "merveilleuse")
    gone = []
    monkeypatch.setattr(type(s), "require_op", lambda self, op: None)
    monkeypatch.setattr(type(s), "_not_on_disk", staticmethod(lambda *a: None))
    monkeypatch.setattr(lib.stash, "destroy_scenes", lambda ids, **k: gone.extend(map(str, ids)))
    r = s.delete_scenes(None, ["s1x1", "s1x2"], confirm=True, reason="duplicate")
    assert gone == ["s1x2"] and r["refused"][0]["scene_id"] == "s1x1"
    with pytest.raises(VaultHeld, match="vault"):
        s.resolve_duplicate(None, "s1x3", ["s1x1"], confirm=True)
    assert s._cat_update_row("s1x3")["tier"] != "merveilleuse"                                     # nothing had been moved over either
    with pytest.raises(VaultHeld):
        s.dupe_queue_add("s1x3", ["s1x1"])
    s._dupe_cache = {"groups": [{"kind": "same", "keep": "s1x3", "reclaim": 1, "scenes": [{"scene_id": x, "size": 1} for x in ("s1x3", "s1x1")]}]}
    out = s.dupe_queue_add_recommended()
    assert out["vault"] == 1 and out["added"] == 0
    assert s.dupe_queue_add("s1x3", ["s1x1"], vault_ok=["s1x1"])
    r = s.resolve_duplicate(None, "s1x3", ["s1x1"], confirm=True, vault_ok=["s1x1"])
    assert "s1x1" in gone and s._cat_update_row("s1x3")["tier"] == "merveilleuse"


def test_a_better_copy_keeps_your_answer(lib):
    s = lib.s
    a = _open(s, "p1")[0]
    s.vault_answer("p1", a, "no")
    lib.stash.s["copy"] = dict(lib.stash.s[a])
    s.vault_carry([a], "copy")
    del lib.stash.s[a]
    lib.add("copy", lib.stash.s["copy"], lib.good[a])
    d = s.vault()
    assert d["new"] == 0 and d["judged"] == 1 and "copy" not in _open(s, "p1") and any(x["scene_id"] == "copy" for x in s.vault_of("p1")["items"])


def test_extra_files_of_a_vault_scene_are_left(lib, monkeypatch):
    s = lib.s
    plan = lambda sid, tier: {"scene_id": sid, "title": sid, "tier": tier, "size": 5, "keep": {"id": "1", "path": "/a", "primary": True}, "delete": [{"id": "2", "path": "/b"}], "why": "x"}  # noqa: E731
    monkeypatch.setattr(type(s), "find_file_copies", lambda self: {"plans": [plan("v", "merveilleuse"), plan("l", "legendaire")], "needs_look": [], "versions": [], "files": 2, "bytes": 10})
    r = s.remove_file_copies()
    assert [p["scene_id"] for p in r["plans"]] == ["l"] and r["files"] == 1 and r["bytes"] == 5 and [v["scene_id"] for v in r["vault"]] == ["v"]
    assert len(s.remove_file_copies(vault_ok=True)["plans"]) == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
