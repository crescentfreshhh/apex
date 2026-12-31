"""Duplicates: groups told from the footage (tests/test_same_footage.py), laid out by file
quality, a recommended keeper, 'keep this' carries the best grade to the kept copy BEFORE deleting the
others (never recorded as rejects), and 'not duplicates' is remembered."""

import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from fakestash import FakeStash, on_disk  # noqa: E402
from peaks.config import Config  # noqa: E402


@pytest.fixture
def stash():
    s = FakeStash({
        # group A: a 4K Légendaire-graded low-bitrate copy vs an ungraded 4K high-bitrate one
        "1": {"width": 3840, "height": 2160, "bit_rate": 20e6, "size": 4_000_000_000,
              "rating100": 100, "o_counter": 18, "tag_ids": ["11"], "organized": True},
        "2": {"width": 3840, "height": 2160, "bit_rate": 60e6, "size": 9_000_000_000},
        "3": {"width": 1920, "height": 1080, "bit_rate": 8e6, "size": 1_500_000_000,
              "rating100": 20},
        # group B: two ungraded copies
        "4": {"width": 1920, "height": 1080, "bit_rate": 9e6, "size": 2_000_000_000},
        "5": {"width": 1920, "height": 1080, "bit_rate": 9e6, "size": 2_100_000_000},
        "6": {"width": 1280, "height": 720, "bit_rate": 3e6, "size": 500_000_000},
    }, tags={"11": "legendaire"})
    s.dupes = [["1", "2", "3"], ["4", "5"]]
    return s


@pytest.fixture
def svc(tmp_path, stash, monkeypatch):
    import peaks.web.service as svc_mod

    on_disk(stash, tmp_path)
    cfg = Config()
    cfg.embedding.cache_dir = str(tmp_path / "cache")
    cfg.modeling.dir = str(tmp_path / "models")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    s = svc_mod.Service(cfg)
    for sid, film in dict(zip("1234567", "aaabbcc")).items():      # scanned: every group is one film
        scan(s, sid, film)
    return s


def scan(svc, sid, film, a=0, b=600):
    """Store frames of `film` (from a to b) for a scene, as a scan would: its own times, a little noise."""
    from peaks.cache import EmbeddingCache

    seed = int(sid) if str(sid).isdigit() else 99
    r, f = np.random.default_rng(seed), np.random.default_rng(sum(map(ord, film)))
    knots = f.standard_normal((61, 64)) + 2 * f.standard_normal(64)          # something new every 10 seconds
    t = np.sort(r.uniform(a, b, int((b - a) / 2)))
    v = np.stack([np.interp(t, np.arange(61) * 10.0, knots[:, i]) for i in range(64)], axis=1) + 0.1 * r.standard_normal((len(t), 64))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    EmbeddingCache(svc.cfg.embedding.cache_dir).save(f"fp{sid}", svc._model_name(), (t - a).astype(np.float32), v.astype(np.float32),
                                                         meta={"scene_id": str(sid)})


def _api(svc, monkeypatch):
    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)
    return TestClient(app_mod.create_app(svc.cfg))


def _wait(client, job):
    for _ in range(300):
        j = client.get(f"/api/jobs/{job['id']}").json()
        if j["status"] != "running":
            return j
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_groups_with_keeper_and_reclaimable_space(svc, stash, monkeypatch):
    client = _api(svc, monkeypatch)
    j = _wait(client, client.post("/api/duplicates/scan").json())
    assert [c for c in stash.calls if c[0] == "dupes"] == [("dupes", 0, -1.0), ("dupes", 10, -1.0)]      # sure, then loose
    d = client.get("/api/duplicates").json()
    a, b = d["groups"]                                       # biggest reclaim first
    assert a["keep"] == "2" and a["best_grade"] == "legendaire"
    assert a["reclaim"] == 5_500_000_000
    assert b["keep"] == "5" and b["best_grade"] is None     # same quality → bigger file
    assert {g["kind"] for g in d["groups"]} == {"same"} and "of the footage matches" in a["why"]
    assert j["status"] == "done"


def test_keep_carries_the_grade_first_then_deletes_others(svc, stash, monkeypatch):
    client = _api(svc, monkeypatch)
    _wait(client, client.post("/api/duplicates/scan").json())
    assert client.post("/api/duplicates/resolve", json={"keep": "2", "delete": ["1", "3"]}).status_code == 409
    j = _wait(client, client.post("/api/duplicates/resolve",
                                  json={"keep": "2", "delete": ["1", "3", "2"], "confirm": True}).json())
    r = j["result"]
    assert r["deleted"] == 2 and r["carried_grade"] == "legendaire", j
    # order: the kept copy is graded (O moves, one tagged update) BEFORE the destroy
    kinds = [c[0] for c in stash.calls]
    assert kinds.index("update") < kinds.index("destroy")
    assert stash.calls[kinds.index("destroy")][1] == ("1", "3")
    assert stash.s["2"]["o_counter"] == 18 and stash.s["2"]["tag_ids"] == ["11"]
    assert "1" not in stash.s and "3" not in stash.s
    # duplicates are not rejects: nothing remembered, logged as duplicate deletions
    assert len(svc.reject_memory()) == 0
    dels = [e for e in svc.history() if e["action"] == "delete"]
    assert {e["reason"] for e in dels} == {"duplicate"}
    assert any(e["action"] == "duplicate" and e["scene_id"] == "2" for e in svc.history())
    # the resolved group is gone from the cached view
    assert [g["keep"] for g in client.get("/api/duplicates").json()["groups"]] == ["5"]


def test_keep_never_downgrades_the_kept_copy(svc, stash, monkeypatch):
    stash.s["2"].update(rating100=100, o_counter=18, tag_ids=["11"], organized=True)  # already Légendaire, tagged
    stash.s["1"].update(o_counter=17)                       # the other is only Exceptionnelle
    client = _api(svc, monkeypatch)
    j = _wait(client, client.post("/api/duplicates/resolve",
                                  json={"keep": "2", "delete": ["1"], "confirm": True}).json())
    assert j["result"]["carried_grade"] is None
    assert stash.s["2"]["o_counter"] == 18


def test_not_duplicates_is_remembered(svc, stash, monkeypatch):
    client = _api(svc, monkeypatch)
    assert client.post("/api/duplicates/ignore", json={"scene_ids": ["4"]}).status_code == 400
    client.post("/api/duplicates/ignore", json={"scene_ids": ["5", "4"]})
    _wait(client, client.post("/api/duplicates/scan").json())
    d = client.get("/api/duplicates").json()
    assert [g["keep"] for g in d["groups"]] == ["2"] and d["ignored"] == 1
    stash.dupes[1].append("6")                              # a new copy → a new group, shown again
    _wait(client, client.post("/api/duplicates/scan").json())
    assert len(client.get("/api/duplicates").json()["groups"]) == 2


def test_only_ids_limits_to_groups_with_new_scenes(svc):
    got = svc.find_duplicates(only_ids={"5"})
    assert [g["keep"] for g in got["groups"]] == ["5"]
    assert svc.cached_duplicates() is None                  # a scoped check alone does not fill the view


def test_keeper_prefers_more_pixels_8k_vr_over_4k(svc):
    from peaks.tiers import quality_of
    rows = [{"scene_id": "a", "tier": "unreviewed", "size": 9e9,
             "quality": quality_of({"width": 3840, "height": 2160, "bit_rate": 60e6})},
            {"scene_id": "b", "tier": "unreviewed", "size": 7e9,
             "quality": quality_of({"width": 8192, "height": 4096, "bit_rate": 45e6})}]
    assert rows[1]["quality"]["res"] == "8K"
    assert svc.dupe_keeper(rows) == "b"


def test_resolve_can_keep_the_other_files(svc, stash, monkeypatch):
    client = _api(svc, monkeypatch)
    j = _wait(client, client.post("/api/duplicates/resolve",
                                  json={"keep": "5", "delete": ["4"], "confirm": True, "delete_file": False}).json())
    assert ("destroy", ("4",), False, True) in stash.calls and j["result"]["freed_bytes"] == 0


# --- the winner takes the group's highest tier, tier TAGS included ------------------

def _tags(stash, sid):
    return sorted(stash.tags[t] for t in stash.s[sid]["tag_ids"])


@pytest.fixture
def tagged(stash):
    stash.tags.update({"12": "exceptionnelle", "13": "merveilleuse", "14": "blonde"})
    return stash


def test_a_tier_tag_on_a_deleted_copy_carries_to_the_keeper(svc, tagged):
    tagged.s["5"]["tag_ids"] = ["12"]                       # ungraded, but tagged exceptionnelle
    tagged.s["4"]["tag_ids"] = ["14"]                       # keeper: unreviewed, a normal tag
    r = svc.resolve_duplicate(None, "4", ["5"], confirm=True)
    assert r["carried_grade"] == "exceptionnelle"
    kinds = [c[0] for c in tagged.calls]
    assert kinds.index("update") < kinds.index("destroy")
    assert tagged.s["4"]["rating100"] == 100 and tagged.s["4"]["o_counter"] == 17
    assert _tags(tagged, "4") == ["blonde", "exceptionnelle"] and tagged.s["4"]["organized"]
    assert any("highest tag" in (e.get("detail") or "") for e in svc.history() if e["action"] == "duplicate")


def test_disagreeing_tags_the_higher_one_wins_and_the_lower_goes(svc, tagged):
    tagged.s["4"].update(rating100=100, o_counter=17, tag_ids=["12"], organized=True)   # Exceptionnelle
    tagged.s["5"]["tag_ids"] = ["11"]                                                    # tagged légendaire
    r = svc.resolve_duplicate(None, "4", ["5"], confirm=True)
    assert r["carried_grade"] == "legendaire"
    assert tagged.s["4"]["o_counter"] == 18 and _tags(tagged, "4") == ["legendaire"]


def test_merveilleuse_carries_from_a_grade_but_never_from_a_leftover_tag(svc, tagged):
    tagged.s["5"]["tag_ids"] = ["13"]                       # an old tag, no grade
    assert svc.resolve_duplicate(None, "4", ["5"], confirm=True)["carried_grade"] is None
    assert tagged.s["4"]["o_counter"] == 0
    tagged.s["1"].update(o_counter=18, tag_ids=["11"], organized=True)
    tagged.s["2"].update(rating100=100, o_counter=19, tag_ids=["13"], organized=True)
    assert svc.resolve_duplicate(None, "1", ["2"], confirm=True, vault_ok=["2"])["carried_grade"] == "merveilleuse"
    assert tagged.s["1"]["o_counter"] == 19 and _tags(tagged, "1") == ["merveilleuse"]


def test_keeper_already_highest_and_tagged_is_left_alone(svc, tagged):
    tagged.s["1"]["tag_ids"] = ["11"]
    tagged.s["2"].update(tag_ids=["12"])                    # the other copy: tagged exceptionnelle
    r = svc.resolve_duplicate(None, "1", ["2"], confirm=True)
    assert r["carried_grade"] is None and tagged.s["1"]["o_counter"] == 18
    assert not [c for c in tagged.calls if c[0] == "update"]


def test_keeper_missing_its_own_tier_tag_gets_it(svc, tagged):
    tagged.s["4"].update(rating100=100, o_counter=17, organized=False)                  # Exceptionnelle, untagged
    r = svc.resolve_duplicate(None, "4", ["5"], confirm=True)
    assert r["carried_grade"] == "exceptionnelle" and _tags(tagged, "4") == ["exceptionnelle"]
    assert tagged.s["4"]["organized"]


def test_keeping_a_copy_of_a_scene_you_rejected_carries_the_reject(svc, tagged):
    """You rejected one copy and no copy is a keeper: the kept copy is graded 1★
    first — never left unreviewed, where it could slip back in."""
    tagged.s["5"].update(rating100=20)                      # a reject
    r = svc.resolve_duplicate(None, "4", ["5"], confirm=True)
    assert r["carried_grade"] == "reject" and tagged.s["4"]["rating100"] == 20


def test_unreviewed_copies_alone_set_nothing(svc, tagged):
    r = svc.resolve_duplicate(None, "4", ["5"], confirm=True)
    assert r["carried_grade"] is None and tagged.s["4"]["rating100"] is None


def test_custom_tier_tag_names_are_honoured(svc, tagged):
    svc.save_tier_tags({"exceptionnelle": "Tier 2"})
    tagged.tags["15"] = "Tier 2"
    tagged.s["5"]["tag_ids"] = ["15"]
    r = svc.resolve_duplicate(None, "4", ["5"], confirm=True)
    assert r["carried_grade"] == "exceptionnelle" and _tags(tagged, "4") == ["Tier 2"]


def test_group_label_counts_tags(svc, tagged, monkeypatch):
    tagged.s["5"]["tag_ids"] = ["12"]
    client = _api(svc, monkeypatch)
    _wait(client, client.post("/api/duplicates/scan").json())
    b = next(g for g in client.get("/api/duplicates").json()["groups"] if g["keep"] in ("4", "5"))
    assert b["best_grade"] == "exceptionnelle"


# --- batches: decisions queue, deletions run in the background ------------------------

@pytest.fixture
def queued(svc, stash, monkeypatch):
    import peaks.web.dupequeue as dq

    monkeypatch.setattr(dq, "UNDO_SECONDS", 0.0)
    stash.dupes = [["1", "2", "3"], ["4", "5"], ["6", "7"]]
    stash.s["7"] = dict(stash.s["6"], fingerprint="fp7", size=400_000_000)
    svc.find_duplicates(None)
    return svc


def test_queue_returns_at_once_then_the_worker_resolves_in_order(queued, stash):
    svc = queued
    svc.dupe_queue_add("2", ["1", "3"])
    svc.dupe_queue_add("5", ["4"])
    svc.dupe_queue_add("6", ["7"], delete_file=False)
    assert not [c for c in stash.calls if c[0] == "destroy"]               # nothing deleted yet
    assert svc.cached_duplicates()["groups"] == []                          # all three left the view
    assert len(svc.dupe_queue_status()["queued"]) == 3
    r = svc.drain_dupe_queue(None, sleep=lambda s: None)
    assert r == {"resolved": 3, "failed": 0}
    destroys = [c for c in stash.calls if c[0] == "destroy"]
    assert [d[1] for d in destroys] == [("1", "3"), ("4",), ("7",)]
    assert destroys[2][2] is False                                          # files kept for that one
    assert stash.s["2"]["o_counter"] == 18                                  # tier carried first
    st = svc.dupe_queue_status()
    assert len(st["done"]) == 3 and st["queued"] == [] and st["freed"] > 0


def test_undo_before_it_starts_puts_the_group_back(svc, stash, monkeypatch):
    svc.find_duplicates(None)
    it = svc.dupe_queue_add("5", ["4"])                                     # 5 s undo window
    assert svc.drain_dupe_queue(None, sleep=lambda s: svc.dupe_queue_undo(it["id"])) == {"resolved": 0, "failed": 0}
    assert not [c for c in stash.calls if c[0] == "destroy"]
    assert any(g["keep"] == "5" for g in svc.cached_duplicates()["groups"])


def test_overlapping_group_is_refused(queued):
    queued.dupe_queue_add("2", ["1", "3"])
    with pytest.raises(ValueError, match="overlap"):
        queued.dupe_queue_add("1", ["2"])


def test_a_failure_is_listed_the_rest_run_and_retry_requeues(queued, stash):
    svc = queued
    svc.dupe_queue_add("2", ["1", "3"])
    svc.dupe_queue_add("5", ["4"])
    del stash.s["2"]                                                        # the keeper vanished meanwhile
    r = svc.drain_dupe_queue(None, sleep=lambda s: None)
    assert r == {"resolved": 1, "failed": 1} and "4" not in stash.s
    st = svc.dupe_queue_status()
    bad = st["failed"][0]
    assert "no longer in Stash" in bad["error"]
    svc.dupe_queue_retry(bad["id"])
    assert len(svc.dupe_queue_status()["queued"]) == 1
    svc.dupe_queue_dismiss(svc.drain_dupe_queue(None, sleep=lambda s: None) and svc.dupe_queue_status()["failed"][0]["id"])
    assert svc.dupe_queue_status()["failed"] == []


def test_stop_pauses_after_the_current_group_and_resume_continues(queued, stash):
    svc = queued
    svc.dupe_queue_add("2", ["1", "3"])
    svc.dupe_queue_add("5", ["4"])
    real = svc.resolve_duplicate

    def once_then_stop(*a, **k):
        out = real(*a, **k)
        svc.dupe_queue_pause(True)                                          # Stop pressed mid-run
        return out

    svc.resolve_duplicate = once_then_stop
    assert svc.drain_dupe_queue(None, sleep=lambda s: None)["resolved"] == 1
    assert len(svc.dupe_queue_status()["queued"]) == 1 and not svc.dupe_queue_pending()
    svc.resolve_duplicate = real
    svc.dupe_queue_pause(False)
    assert svc.drain_dupe_queue(None, sleep=lambda s: None)["resolved"] == 1


def test_queue_survives_a_restart_and_a_mid_delete_item_reruns(queued, stash, tmp_path):
    import peaks.web.service as svc_mod

    svc = queued
    it = svc.dupe_queue_add("5", ["4"])
    svc._dq()["items"][0]["status"] = "running"                            # the container died mid-delete
    svc._dq_save()
    fresh = svc_mod.Service(svc.cfg)
    assert fresh.dupe_queue_status()["queued"][0]["id"] == it["id"]
    assert fresh.drain_dupe_queue(None, sleep=lambda s: None)["resolved"] == 1 and "4" not in stash.s


def test_recommended_in_every_group_skips_ignored(queued, stash):
    svc = queued
    svc.ignore_duplicate_group(["6", "7"])
    svc.find_duplicates(None)
    r = svc.dupe_queue_add_recommended()
    assert r["added"] == 2
    assert sorted(x["keep"] for x in r["queued"]) == ["2", "5"]
    svc.find_duplicates(None)                                               # a re-scan hides queued groups
    assert svc.cached_duplicates()["groups"] == []


def test_queue_api_starts_the_worker(queued, stash, monkeypatch):
    import peaks.web.dupequeue as dq

    monkeypatch.setattr(dq, "UNDO_SECONDS", 0.5)
    client = _api(queued, monkeypatch)
    r = client.post("/api/duplicates/queue", json={"keep": "5", "delete": ["4"]})
    assert r.status_code == 200 and r.json()["item"]["keep"] == "5"
    assert client.post("/api/duplicates/queue", json={"keep": "4", "delete": ["5"]}).status_code == 409
    for _ in range(300):
        st = client.get("/api/duplicates/queue").json()
        if st["done"]:
            break
        time.sleep(0.02)
    assert st["done"][0]["keep"] == "5" and "4" not in stash.s
    assert client.post("/api/duplicates/queue/nope/undo").status_code == 404
    assert client.post("/api/duplicates/queue/stop").json()["paused"] is True
    assert client.post("/api/duplicates/queue/resume").json()["paused"] is False



# --- the page shows today's grades, and a scene you rejected goes whole ------------------

def test_the_page_rereads_grades_and_drops_deleted_copies(svc, stash, monkeypatch):
    client = _api(svc, monkeypatch)
    _wait(client, client.post("/api/duplicates/scan").json())
    b = next(g for g in client.get("/api/duplicates").json()["groups"] if g["keep"] in ("4", "5"))
    assert all(r["tier"] == "unreviewed" for r in b["scenes"])
    stash.s["4"].update(rating100=100, o_counter=17)          # graded after the scan…
    b = next(g for g in client.get("/api/duplicates").json()["groups"] if "4" in {r["scene_id"] for r in g["scenes"]})
    assert {r["scene_id"]: r["tier"] for r in b["scenes"]}["4"] == "exceptionnelle"   # …and it shows
    assert b["best_grade"] == "exceptionnelle"
    del stash.s["5"]                                           # a copy deleted elsewhere
    groups = client.get("/api/duplicates").json()["groups"]
    assert not any("4" in {r["scene_id"] for r in g["scenes"]} for g in groups)       # a group of one is gone


def test_a_rejected_copy_with_no_keeper_grade_means_delete_all(svc, stash, monkeypatch):
    client = _api(svc, monkeypatch)
    _wait(client, client.post("/api/duplicates/scan").json())
    stash.s["5"].update(rating100=20)                          # you rejected one copy since
    d = client.get("/api/duplicates").json()
    b = next(g for g in d["groups"] if "5" in {r["scene_id"] for r in g["scenes"]})
    assert b["action"] == "delete_all" and b["keep"] is None and b["rejected"] == ["5"]
    assert b["reclaim"] == 4_100_000_000 and "rejected scene 5" in b["keep_why"]
    a = next(g for g in d["groups"] if "1" in {r["scene_id"] for r in g["scenes"]})
    assert a["action"] == "keep" and a["keep"] == "2"         # a Légendaire copy: kept as before, the reject only goes


def test_delete_all_through_the_queue(queued, stash):
    svc = queued
    stash.s["5"].update(rating100=20)
    svc.refresh_duplicate_picks()
    svc.dupe_queue_add(None, ["4", "5"])
    r = svc.drain_dupe_queue(None, sleep=lambda s: None)
    assert r == {"resolved": 1, "failed": 0}
    assert "4" not in stash.s and "5" not in stash.s
    assert len(svc.reject_memory()) == 0                      # deleted as duplicates, not remembered rejects


def test_delete_all_refuses_when_a_copy_was_regraded_since(queued, stash):
    svc = queued
    stash.s["5"].update(rating100=20)
    svc.refresh_duplicate_picks()
    svc.dupe_queue_add(None, ["4", "5"])
    stash.s["5"].update(rating100=100, o_counter=17)          # changed your mind before it ran
    r = svc.drain_dupe_queue(None, sleep=lambda s: None)
    assert r == {"resolved": 0, "failed": 1}
    assert "4" in stash.s and "5" in stash.s
    assert "re-graded since" in svc.dupe_queue_status()["failed"][0]["error"]


def test_the_page_falls_back_when_stash_is_down(svc, stash, monkeypatch):
    client = _api(svc, monkeypatch)
    _wait(client, client.post("/api/duplicates/scan").json())

    def down(ids):
        raise ConnectionError("Stash unreachable")
    monkeypatch.setattr(stash, "scene_details", down)
    d = client.get("/api/duplicates").json()
    assert d["stale"] is True and len(d["groups"]) == 2


def _copy(sid, tier, w, h, mbps, size):
    from peaks.tiers import quality_of
    return {"scene_id": sid, "tier": tier, "size": size,
            "quality": quality_of({"width": w, "height": h, "bit_rate": mbps * 1e6})}


def test_same_file_keeps_the_copy_you_graded(svc):
    rows = [_copy("new", "unreviewed", 3840, 2160, 40.2, 5.05e9),       # a hair bigger, never graded
            _copy("old", "exceptionnelle", 3840, 2160, 40.0, 5.0e9)]
    assert svc.dupe_keeper(rows) == "old"
    keep, by, why = svc._dupe_keeper_why(rows)
    assert keep == "old" and "kept the copy you graded" in why and "Exceptionnelle" in why


def test_a_clearly_better_file_still_beats_the_grade(svc):
    sharper = [_copy("new", "unreviewed", 3840, 2160, 40, 5e9), _copy("old", "legendaire", 1920, 1080, 40, 5e9)]
    assert svc.dupe_keeper(sharper) == "new"
    richer = [_copy("new", "unreviewed", 3840, 2160, 44, 5.5e9), _copy("old", "legendaire", 3840, 2160, 40, 5e9)]
    assert svc.dupe_keeper(richer) == "new"
    assert "graded" not in svc._dupe_keeper_why(richer)[2]


def test_on_a_tie_the_higher_grade_wins(svc):
    assert svc.dupe_keeper([_copy("a", "unreviewed", 3840, 2160, 40, 5e9),
                            _copy("b", "anomaly", 3840, 2160, 40, 4.95e9)]) == "b"
    assert svc.dupe_keeper([_copy("a", "legendaire", 3840, 2160, 40, 5e9),
                            _copy("b", "merveilleuse", 3840, 2160, 40, 4.95e9)]) == "b"


# --- never the last copy, never a file you weren't shown --------------------------------

def test_the_copies_stay_when_the_kept_file_isnt_on_disk(svc, stash):
    import os

    os.remove(stash.s["1"]["path"])
    with pytest.raises(RuntimeError, match="nothing deleted"):
        svc.resolve_duplicate(None, "1", ["2"], confirm=True)
    assert not [c for c in stash.calls if c[0] in ("destroy", "update")]
    svc.resolve_duplicate(None, "1", ["2"], confirm=True, delete_file=False)     # no file goes: nothing to lose
    assert [c for c in stash.calls if c[0] == "destroy"][0][2] is False


def test_a_scene_with_several_files_says_so_and_is_left_out_of_keep_all(svc, stash, monkeypatch):
    more = [{"path": "/data/other version.mp4", "size": 7_000_000_000}]
    stash.s["4"]["more_files"] = more
    stash.s["3"]["more_files"] = more                                            # a reject
    p = svc.delete_preview(["3"])
    assert p["count"] == 1 and p["files"] == 2 and p["bytes"] == 8_500_000_000
    assert p["items"][0]["more"] == ["/data/other version.mp4"]
    svc.find_duplicates(None)
    g = next(g for g in svc.cached_duplicates()["groups"] if g["keep"] == "5")
    assert g["reclaim"] == 9_000_000_000 and next(r for r in g["scenes"] if r["scene_id"] == "4")["more_files"] == more
    client = _api(svc, monkeypatch)
    assert client.post("/api/duplicates/queue/recommended").status_code == 409   # nothing without a yes
    monkeypatch.setattr("peaks.web.app._start_dupe_drain", lambda *a: None)
    r = client.post("/api/duplicates/queue/recommended", json={"confirm": True}).json()
    assert r["several_files"] == 2 and r["added"] == 0                           # both groups: yours to decide
    out = svc.delete_scenes(None, ["3"], confirm=True)
    assert out["freed_bytes"] == 8_500_000_000
    assert next(e for e in svc.history(20) if e["action"] == "delete")["more_files"] == ["/data/other version.mp4"]


def test_a_leftover_tag_on_a_rejected_copy_doesnt_grade_the_kept_one(svc, tagged):
    tagged.s["5"].update(rating100=20, tag_ids=["11"])                    # once Légendaire, rejected since: the tag stays
    assert svc.resolve_duplicate(None, "4", ["5"], confirm=True)["carried_grade"] == "reject"
    tagged.s["1"].update(rating100=20)                                   # …and its group can go as a whole
    assert svc.delete_duplicate_group(None, ["1", "3"], confirm=True)["deleted"] == 2


def test_a_delete_that_got_no_answer_is_looked_up(svc, stash):
    from peaks.stash_client import StashUnsure

    real = stash.destroy_scenes

    def slow(ids, **kw):
        real([ids[0]], **kw)                                              # the first went, then the line dropped
        raise StashUnsure("timed out")
    stash.destroy_scenes = slow
    stash.s["2"].update(rating100=20)
    r = svc.delete_scenes(None, ["2", "3"], confirm=True)
    assert r["ids"] == ["2"] and [f["scene_id"] for f in r["failed"]] == ["3"]


# --- told from the footage ------------------------------------------------------------------

def _found(svc):
    svc.find_duplicates(None)
    return {frozenset(r["scene_id"] for r in g["scenes"]): g for g in svc.cached_duplicates()["groups"]}


def test_copies_stash_never_mentioned_are_found(svc, stash):
    stash.dupes = []
    got = _found(svc)
    assert {k: g["kind"] for k, g in got.items()} == {frozenset("123"): "same", frozenset("45"): "same"}


def test_a_clip_is_a_different_length_and_nothing_is_suggested(svc, stash):
    stash.dupes = []
    scan(svc, "6", "b", 200, 420)                                       # out of 4 and 5
    got = _found(svc)
    part = [g for g in got.values() if g["kind"] == "part"]
    assert len(part) == 1 and got[frozenset("45")]["kind"] == "same"    # one of the copies is enough
    g = part[0]
    assert g["keep"] is None and g["action"] == "choose" and g["reclaim"] == 0
    assert g["shared"]["6"] >= 95 and "in the longer one, from 3:" in g["why"]
    big = next(r["scene_id"] for r in g["scenes"] if r["scene_id"] != "6")
    k, c = g["line"][big]
    k6, c6 = g["line"]["6"]
    assert abs(((0 - c6) / k6) * k + c - 200) < 5                       # the clip's start, in the long one
    svc.refresh_duplicate_picks()                                       # the page: still so
    assert [g["keep"] for g in svc.cached_duplicates()["groups"] if g["kind"] == "part"] == [None]
    r = svc.dupe_queue_add_recommended()
    assert r["added"] == 2 and not any("6" in x["delete"] or x["keep"] == "6" for x in r["queued"])
    assert svc.duplicate_count() == 0


def test_turning_down_a_clip_says_nothing_about_the_whole(svc, stash, monkeypatch):
    import peaks.web.dupequeue as dq

    monkeypatch.setattr(dq, "UNDO_SECONDS", 0.0)
    stash.dupes = []
    scan(svc, "6", "b", 200, 420)
    stash.s["6"].update(rating100=20)
    svc.find_duplicates(None)
    g = next(g for g in svc.cached_duplicates()["groups"] if g["kind"] == "part")
    big = next(r["scene_id"] for r in g["scenes"] if r["scene_id"] != "6")
    svc.dupe_queue_add(big, ["6"])
    assert svc.drain_dupe_queue(None, sleep=lambda s: None)["resolved"] == 1
    assert "6" not in stash.s and stash.s[big]["rating100"] is None
    assert any(g["kind"] == "same" for g in svc.cached_duplicates()["groups"])       # its own copies are still listed


def test_stash_is_sure_but_not_scanned_shows_as_not_checked(svc, stash):
    stash.s["8"] = dict(stash.s["6"], fingerprint="fp8", rating100=None)
    stash.dupes = [["6", "8"]]
    g = _found(svc)[frozenset("68")]
    assert g["kind"] == "unchecked" and "hasn't scanned one of them" in g["why"]
    scan(svc, "8", "z")                                                  # scanned, and it's another film
    s2 = type(svc)(svc.cfg)
    g = _found(s2)[frozenset("68")]
    assert g["kind"] == "unchecked" and "doesn't line up" in g["why"]
    assert not any("6" in x["delete"] + [x["keep"]] for x in s2.dupe_queue_add_recommended()["queued"])


def test_what_was_found_survives_a_restart(svc, stash):
    svc.find_duplicates(None)
    n = len(stash.calls)
    s2 = type(svc)(svc.cfg)
    assert s2.duplicate_count() == 2 and len(stash.calls) == n             # read from its file, Stash isn't asked
    s2.ignore_duplicate_group(["4", "5"])
    assert type(svc)(svc.cfg).duplicate_count() == 1


def test_a_broken_file_is_no_groups(svc):
    svc.find_duplicates(None)
    svc._dupe_found_path().write_text("{nope")
    s2 = type(svc)(svc.cfg)
    assert s2.duplicate_count() is None and s2.cached_duplicates() is None


def test_not_duplicates_also_holds_for_the_footage(svc, stash):
    stash.dupes = []
    svc.ignore_duplicate_group(["4", "5"])
    assert set(_found(svc)) == {frozenset("123")}


def test_vr_and_flat_are_never_matched(svc, stash, monkeypatch):
    stash.dupes = []
    real = type(svc)._cat_row

    def row(self, sid, m, *a, **k):
        return {**real(self, sid, m, *a, **k), "vr": sid == "5"}
    monkeypatch.setattr(type(svc), "_cat_row", row)
    assert set(_found(svc)) == {frozenset("123")}


def test_stopping_keeps_what_was_found_before(svc):
    svc.find_duplicates(None)

    class Job:
        cancelled, progress = True, {}
        log = staticmethod(lambda *_: None)
    assert svc.find_duplicates(Job())["stopped"] and svc.duplicate_count() == 2


def test_titles_without_what_differs_between_copies():
    from peaks.web.dupefind import title_key

    assert title_key("Some.Long.Title.2160p.H.265-WEB") == title_key("Some Long Title (1080p) x264")


def test_the_page_never_writes(svc, stash, monkeypatch):
    client = _api(svc, monkeypatch)
    svc.find_duplicates(None)
    before = svc._dupe_found_path().stat().st_mtime_ns
    d = client.get("/api/duplicates").json()
    assert svc._dupe_found_path().stat().st_mtime_ns == before and "held" not in d
