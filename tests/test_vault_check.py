"""The desktop check: a random few of what was admitted on a phone, and each answer can be taken back."""

import copy
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from test_upgrades import FakeProwlarr, _rel  # noqa: E402
from test_vault import _open, lib  # noqa: E402,F401


@pytest.fixture
def ck(lib, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("PEAKS_SETTINGS", str(tmp_path / "settings.json"))
    lib.before = copy.deepcopy(lib.stash.s)
    lib.phone, lib.desk, lib.old = _open(lib.s, "p1")[:3], _open(lib.s, "p2")[:3], _open(lib.s, "p3")[:2]
    for p, ids, by in (("p1", lib.phone, "phone"), ("p2", lib.desk, "desk"), ("p3", lib.old, None)):
        for x in ids:
            lib.s.vault_answer(p, x, "yes", by)
    return lib


def _ids(s, n=50):
    return {x["scene_id"] for x in s.vault_check(n)["items"]}


def _grade(lib, sid):  # noqa: F811
    x = lib.stash.s[sid]
    return x.get("rating100"), x.get("o_counter"), sorted(x.get("tag_ids") or []), bool(x.get("organized"))


def _was(lib, sid):  # noqa: F811
    x = lib.before[sid]
    return x.get("rating100"), x.get("o_counter"), sorted(x.get("tag_ids") or []), bool(x.get("organized"))


def test_only_phone_and_unknown_ones_in_no_order(ck):
    s = ck.s
    assert _ids(s) == {*ck.phone, *ck.old} and s.vault()["check"]["left"] == 5
    d = s.vault_check()
    assert {x["scene_id"] for x in d["items"] if x["phone"]} == set(ck.phone) and all(x["say"] is None and "seen" not in x for x in d["items"])
    got = [tuple(x["scene_id"] for x in s.vault_check(2)["items"]) for _ in range(60)]
    assert all(len(set(g)) == 2 for g in got) and {x for g in got for x in g} == {*ck.phone, *ck.old}
    s.vault_answer("p1", ck.phone[0], "undo")                                    # not in the vault any more
    assert ck.phone[0] not in _ids(s)
    s.vault_answer("p1", ck.phone[0], "yes", "desk")
    assert ck.phone[0] not in _ids(s)
    s.grade_scene(ck.phone[1], "legendaire")                                     # graded otherwise since
    assert ck.phone[1] not in _ids(s)


def test_it_is_blind_and_looking_writes_nothing(ck):
    v = [ck.s.store().version(k) for k in ("vault_say", "vault_check", "vault_round", "vault_set")]
    text = json.dumps(ck.s.vault_check()["items"]).lower()
    assert not any(w in text for w in ("tier", "rating", "o_counter", "tag", "prev", "gradefolder", "legendaire", "score"))
    assert v == [ck.s.store().version(k) for k in ("vault_say", "vault_check", "vault_round", "vault_set")]


def test_looks_good_and_back(ck):
    s, a = ck.s, ck.phone[0]
    r = s.vault_check_good("p1", a)
    assert r["check"] == {"left": 4, "n": 1, "good": 1, "better": 0, "out": 0} and a not in _ids(s) 
    ck.again()._catalogue_all(refresh=True)
    assert _ids(ck.s) and a not in _ids(ck.s)                                  # kept over a restart
    ck.s.vault_check_good("p1", a, False)
    assert a in _ids(ck.s) and ck.s.vault()["check"]["n"] == 0


def test_taking_one_out_gives_the_old_grade_back(ck):
    s = ck.s
    for p, a in (("p1", ck.phone[0]), ("p1", ck.phone[1]), ("p3", ck.old[0])):
        now = _grade(ck, a)
        assert now[1] == 19
        s.vault_check_say(p, a, "out")
        assert _grade(ck, a) == _was(ck, a) and a not in _ids(s)
        assert a in {x[0] for x in s.vault_out()["ids"]} and a in ck.stash.s
        s.vault_check_say(p, a, None)
        assert _grade(ck, a) == now and a in _ids(s) and a not in {x[0] for x in s.vault_out()["ids"]}
        s.vault_check_say(p, a, "out")
        assert _grade(ck, a) == _was(ck, a)
    assert s.store().map_get("vault_say", ck.phone[0])["first"] == "yes"         # its picture, not the scene: nothing learned from it
    s.vault_answer("p1", ck.phone[0], "yes", "phone")                            # admitted once more: to look at once more
    assert ck.phone[0] in _ids(s)


def test_a_stash_error_keeps_nothing(ck, monkeypatch):
    a = ck.phone[0]
    monkeypatch.setattr(ck.stash, "update_scene", lambda *x, **k: (_ for _ in ()).throw(RuntimeError("down")))
    with pytest.raises(RuntimeError):
        ck.s.vault_check_say("p1", a, "out")
    assert ck.s.vault()["check"]["n"] == 0 and ck.s.store().map_get("vault_say", a)["say"] == "yes"


def test_a_better_copy_is_asked_for_first(ck):
    s, a = ck.s, ck.phone[0]
    ck.stash.s[a].update(width=3840, height=2160, title="Sunset Dreams", date="2023-05-14", performers=["Name 1"])
    s._catalogue_all(refresh=True)
    s.save_upgrade_settings({"excluded_studios": [ck.stash.s[a].get("studio") or ""]})
    assert a not in {w["row"]["scene_id"] for w in s.upgrade_wanted()}            # 4K, and a studio you left out
    s.upgrade_dismiss(a)
    s.vault_check_say("p1", a, "better")
    w = s.upgrade_wanted()[0]
    assert w["row"]["scene_id"] == a and w["reasons"][0] == "didn't look good on desktop"
    up = s.upgrades()
    assert up["wanted"][0]["scene_id"] == a and not up["grabbed"] and _grade(ck, a)[1] == 19 and a not in _ids(s)
    size, st = ck.stash.s[a]["size"], ck.stash.s[a].get("studio")
    fake = FakeProwlarr([_rel(f"{st}.23.05.14.Name.1.Sunset.Dreams.2160p", size=2 * size, guid="big"), _rel(f"{st}.23.05.14.Name.1.Sunset.Dreams.2160p.X", size=size, guid="same")])
    assert s.run_upgrade_pass(client=fake, sleep=lambda *_: None)["searched"] and not fake.grabs
    assert [c["guid"] for c in s.upgrades()["found"][0]["found"]] == ["big"]
    s.vault_check_say("p1", a, None)
    assert a not in {w["row"]["scene_id"] for w in s.upgrade_wanted()} and s._upg_load()["scenes"][a]["state"] == "dismissed"


def test_undo_leaves_upgrades_as_it_was(ck):
    s, a = ck.s, ck.phone[0]
    was = copy.deepcopy(s._upg_load()["scenes"])
    s.vault_check_say("p1", a, "better")
    s.vault_check_say("p1", a, None)
    assert s._upg_load()["scenes"] == was
    s.vault_check_say("p1", a, "better")
    s.vault_check_say("p1", a, "out")                                            # out of the vault: not wanted either
    assert s.vault_better() == set() and s._upg_load()["scenes"] == was


def test_another_file_comes_up_again(ck):
    s, a, b = ck.s, ck.phone[0], ck.phone[1]
    s.vault_check_say("p1", a, "better")
    ck.stash.s[a]["size"] = 77 * 10 ** 9                                         # the same scene, a new file
    s._catalogue_all(refresh=True)
    assert a in _ids(s) and a not in s.vault_better()
    s.vault_check_good("p1", b)
    ck.stash.s["copy"] = copy.deepcopy(ck.stash.s[b])                            # a better copy took its place
    s.vault_carry([b], "copy")
    del ck.stash.s[b]
    ck.add("copy", ck.stash.s["copy"], ck.good[b])
    assert "copy" in _ids(s)
    s.vault_check_say("p1", "copy", "out")
    from peaks.tiers import tier_of

    now, was = _grade(ck, "copy"), _was(ck, b)
    tag = s._tier_tag_ids().get(tier_of(*was[:2]))
    assert now[:2] == was[:2] and now[2] == ([tag] if tag else []) and now[3] == was[3]        # that tier's own tag, no other


def test_over_the_web(ck):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    a = ck.phone[0]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(app_mod, "Service", lambda *x, **k: ck.s)
        mp.setenv("PEAKS_SCHEDULER", "0")
        c = TestClient(app_mod.create_app(ck.cfg))
        assert len(c.get("/api/vault/check?n=2").json()["items"]) == 2
        do = lambda what, **b: c.post(f"/api/vault/{what}", json={"pid": "p1", "scene_id": a, **b})  # noqa: E731
        assert do("good").json()["check"]["good"] == 1 and do("good", good=False).json()["check"]["n"] == 0
        assert do("check", say="nonsense").status_code == 400 and do("check", say="out").json()["check"]["out"] == 1
        assert do("good").status_code == 400                                     # the light one never changes a grade
        assert do("check", say="undo").json()["check"]["n"] == 0
        n = _open(ck.s, "p1")[0]
        c.post("/api/vault/answer", json={"pid": "p1", "scene_id": n, "say": "yes", "by": "phone"})
        assert ck.s.store().map_get("vault_say", n)["by"] == "phone"
