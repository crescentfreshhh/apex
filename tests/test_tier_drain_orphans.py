"""Merveilleuse, once the lowest keeper and now the top grade — and orphans (no performer)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_catalogue import _triage_svc  # noqa: E402

from peaks import tiers  # noqa: E402
from peaks.tier_model import live_ordinal, train_class  # noqa: E402


# --- the scheme ------------------------------------------------------------------------

@pytest.mark.parametrize("saved", [{"retired_tiers": ["merveilleuse"], "draining_tiers": []},
                                   {"draining_tiers": ["merveilleuse"]}, {}])
def test_merveilleuse_is_the_top_grade_whatever_was_saved(tmp_path, monkeypatch, saved):
    """It was the lowest keeper once, and retired: settings that still say so change nothing."""
    svc, stash = _triage_svc(tmp_path, monkeypatch, settings=saved)
    svc._settings()
    assert tiers.keeper_tiers() == ("exceptionnelle", "legendaire", "merveilleuse")
    assert tiers.tier_of(100, 19) == "merveilleuse" and tiers.tier_of(100, 16) == "anomaly"
    st = svc.tier_state()
    assert st["retired"] == [] and st["draining"] == [] and st["retired_note"] is None
    svc.catalogue(refresh=True)
    assert svc.tier_state()["retired"] == []                       # and nothing retires it again
    r = svc.grade_scene("u1", "merveilleuse")
    assert r["scene"]["tier"] == "merveilleuse" and stash.s["u1"]["o_counter"] == 19
    first = svc.catalogue(sort="tier", limit=200)["items"][0]
    assert first["tier"] == "merveilleuse"


def test_it_is_learned_from_as_legendaire(tmp_path, monkeypatch):
    """Promoting Légendaires changes nothing Peaks learns or guesses."""
    assert train_class("merveilleuse") == "legendaire" and train_class("anomaly") is None
    svc, stash = _triage_svc(tmp_path, monkeypatch)
    for v in stash.s.values():
        v["o_counter"] = 18 if v["o_counter"] == 19 else v["o_counter"]
    one = svc.train_tier_model()
    before = {s: p["probs"] for s, p in svc._tier_predictions(svc._catalogue_all(refresh=True)).items()}
    up = [s for s, v in stash.s.items() if v["o_counter"] == 18][:9]
    for sid in up:
        svc.grade_scene(sid, "merveilleuse")
    assert not svc.__dict__.get("_quick_head")                     # not learned a second time either
    two = svc.train_tier_model()
    after = {s: p["probs"] for s, p in svc._tier_predictions(svc._catalogue_all(refresh=True)).items()}
    assert one["counts"] == two["counts"] and one["classes"] == two["classes"] and before == after


def test_nothing_talks_it_down(tmp_path, monkeypatch):
    svc, stash = _triage_svc(tmp_path, monkeypatch)
    rows = svc._catalogue_all()
    row = next(r for r in rows if r["tier"] == "merveilleuse")
    sid = row["scene_id"]
    low = {"tier": "reject", "probs": {"reject": .9, "exceptionnelle": .1, "legendaire": 0}, "conf": .9, "expected": 0, "keeper": .1}
    svc._best_q25, svc._best_q50 = .5, .6
    for sig in ({"saves": 0, "best": .1, "passed": True, "showings": 30, "shown_days": 9}, {"saves": 4, "best": .1}):
        for view in ("promote", "second", "trim", "passed", "saved", "drain"):
            assert not svc._triage(view, [row], {sid: low}, {}, {sid: sig}), view
        assert svc._recommend(row, low, sig) is None
    monkeypatch.setattr(type(svc), "curation_settings", lambda self: {"auto_legendaire_on_save": True})
    assert svc.promote_on_save(sid) is None and stash.s[sid]["o_counter"] == 19      # saving a moment leaves it


def test_no_gap_where_the_old_step_was():
    assert live_ordinal(["reject", "exceptionnelle", "legendaire"]) == {
        "reject": 0, "exceptionnelle": 1, "legendaire": 2}


def test_promotion_is_exceptionnelle_to_legendaire(tmp_path, monkeypatch):
    import peaks.web.service as svc_mod
    from fakestash import FakeStash
    from peaks.config import Config

    stash = FakeStash({"1": {"rating100": 100, "o_counter": 17}, "2": {"rating100": 100, "o_counter": 17},
                       "3": {"rating100": 100, "o_counter": 17}, "4": {"rating100": 100, "o_counter": 18}})
    cfg = Config()
    cfg.embedding.cache_dir = str(tmp_path / "cache")
    cfg.modeling.dir = str(tmp_path / "models")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    svc = svc_mod.Service(cfg)
    svc._settings()

    def pred(tier, p_leg):
        probs = {"reject": 0.0, "exceptionnelle": 1 - p_leg, "legendaire": p_leg}
        return {"tier": tier, "probs": probs, "conf": max(p_leg, 1 - p_leg), "expected": 1.5, "keeper": 1.0}

    rows = [svc._cat_update_row(s) for s in ("1", "2", "3", "4")]
    preds = {"1": pred("legendaire", 0.7), "2": pred("legendaire", 0.95), "3": pred("exceptionnelle", 0.2),
             "4": pred("legendaire", 0.9)}
    ids = lambda: [r["scene_id"] for r in svc._triage("promote", rows, preds, {}, {})]  # noqa: E731
    assert ids() == ["2", "1"]                       # Exceptionnelle that looks Légendaire, likeliest first
    assert [r["scene_id"] for r in svc._triage("drain", rows, preds, {}, {})] == []
    svc.keep_as_is("2")                              # your answer: it stays Exceptionnelle
    assert ids() == ["1"]
    preds["2"] = pred("legendaire", 0.99)            # retraining alone never brings it back
    assert ids() == ["1"]


# --- orphans -------------------------------------------------------------------------------

def _orphan_svc(tmp_path, monkeypatch):
    svc, stash = _triage_svc(tmp_path, monkeypatch)
    stash.performers = [{"id": "1", "name": "Ava"}, {"id": "2", "name": "Bea"}, {"id": "3", "name": "Cleo"},
                        {"id": "9", "name": "upscale"}]
    who = {17: ("1", "Ava"), 18: ("2", "Bea"), 19: ("3", "Cleo")}
    for sid, v in stash.s.items():
        if v["rating100"] == 100 and v["o_counter"] in who:
            pid, name = who[v["o_counter"]]
            v["performers_detail"] = [{"id": pid, "name": name}]
            v["performers"] = [name]
        else:
            v["performers_detail"], v["performers"] = [], []
    stash.s["u2"]["performers_detail"] = [{"id": "9", "name": "upscale"}]   # junk only: still an orphan
    stash.s["u2"]["performers"] = ["upscale"]
    stash.s["u3"]["rating100"] = 20                     # a reject: not an orphan
    return svc, stash


def test_orphans_view_and_suggestions(tmp_path, monkeypatch):
    svc, stash = _orphan_svc(tmp_path, monkeypatch)
    d = svc.catalogue(view="orphans", limit=50, refresh=True)
    ids = [r["scene_id"] for r in d["items"]]
    assert set(ids) == {"u1", "u2", "a1"}               # no performer, or only junk; rejects left out
    assert ids[0] == "a1"                               # keepers / graded first
    assert d["views"]["orphans"] == 3

    s1 = svc.orphan_suggestions("u1")["suggestions"]    # looks like the Légendaire scenes → Bea
    assert s1[0]["name"] == "Bea" and s1[0]["via"]["scene_id"] in stash.s
    s2 = svc.orphan_suggestions("u2")["suggestions"]
    assert s2[0]["name"] == "Ava"
    assert all(x["name"] != "upscale" for x in s1 + s2)

    svc.orphan_not_them("u1", "2")                      # remembered
    assert all(x["id"] != "2" for x in svc.orphan_suggestions("u1")["suggestions"])


def test_add_performer_merges_and_undoes(tmp_path, monkeypatch):
    svc, stash = _orphan_svc(tmp_path, monkeypatch)
    stash.s["u2"]["performers_detail"] = [{"id": "9", "name": "upscale"}]
    r = svc.add_performer("u2", "1")
    assert r["previous"] == ["9"]
    assert [p["id"] for p in stash.s["u2"]["performers_detail"]] == ["9", "1"]      # merged, not replaced
    assert ("update", "u2", {"performer_ids": ["9", "1"]}) in stash.calls
    assert r["scene"]["performers"] == ["upscale", "Ava"]
    assert "u2" not in {x["scene_id"] for x in svc.catalogue(view="orphans", limit=50)["items"]}
    svc.add_performer("u2", "1")                         # adding twice changes nothing
    assert [p["id"] for p in stash.s["u2"]["performers_detail"]] == ["9", "1"]
    svc.set_scene_performers("u2", r["previous"])        # the undo
    assert [p["id"] for p in stash.s["u2"]["performers_detail"]] == ["9"]
    log = svc.history(10)
    assert any(e["action"] == "performers" and e["after"] == ["9", "1"] for e in log)


def test_a_name_not_in_stash_is_created_once_and_added(tmp_path, monkeypatch):
    svc, stash = _orphan_svc(tmp_path, monkeypatch)
    r = svc.orphan_create_performer("u1", "  Dana   Rose ")
    assert r["created"] and r["performer"]["name"] == "Dana Rose" and r["previous"] == []
    pid = r["performer"]["id"]
    assert [p["id"] for p in stash.s["u1"]["performers_detail"]] == [pid]
    assert "u1" not in {x["scene_id"] for x in svc.catalogue(view="orphans", limit=50)["items"]}
    assert any(e["action"] == "performer-created" and e["name"] == "Dana Rose" for e in svc.history(10))
    again = svc.orphan_create_performer("a1", "dana  ROSE")                  # case / spacing: the same person
    assert not again["created"] and again["performer"]["id"] == pid
    assert [c for c in stash.calls if c[0] == "performer-create"] == [("performer-create", "Dana Rose")]
    assert not svc.orphan_create_performer("u2", "ava")["created"]          # an existing performer is reused
    svc.set_scene_performers("u1", r["previous"])                          # undo: off the scene, still in Stash
    assert stash.s["u1"]["performers_detail"] == [] and any(p["id"] == pid for p in stash.performers)


def test_the_create_performer_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    svc, stash = _orphan_svc(tmp_path, monkeypatch)
    c = TestClient(app_mod.create_app(svc.cfg))
    assert c.post("/api/orphans/u1/create-performer", json={"name": " "}).status_code == 400
    assert c.post("/api/orphans/nope/create-performer", json={"name": "Eve"}).status_code == 404
    d = c.post("/api/orphans/u1/create-performer", json={"name": "Eve (II)"}).json()
    assert d["created"] and d["scene"]["performers"] == ["Eve (II)"]
    assert not c.post("/api/orphans/a1/create-performer", json={"name": "eve (ii)"}).json()["created"]


def test_an_ingest_never_marks_an_unreviewed_scene_organized_on_its_own():
    """A new unreviewed scene that picked up a retired tier tag (Stash auto-tag)
    needs a tag sync — but Peaks doesn't grade it, so the ingest leaves it alone."""
    from peaks.web.library import LibraryMixin

    writes = []

    class Lib(LibraryMixin):
        def _meta_client(self):
            return type("C", (), {"scene_details": lambda _s, ids: {i: {"tag_ids": ["9"]} for i in ids}})()

        def client(self):
            return type("C", (), {"update_scene": lambda _s, sid, **k: writes.append((sid, k))})()

        def _cat_put_row(self, sid, m):
            tier = {"u1": "unreviewed", "k1": "exceptionnelle"}[sid]
            return {"tier": tier, "path": "/x", "tag_state": {"needs_sync": True}}

        def tier_tag_names(self):
            return {"exceptionnelle": "Exc", "legendaire": "Leg"}

        def _tier_tag_list(self, ids, tier):
            return ["1"] if tier in self.tier_tag_names() else None

        def invalidate_meta(self, sid):
            pass

        def _cat_update_row(self, sid):
            return {"tier": "exceptionnelle", "path": "/x"}

        def _watch_path(self, *a):
            pass

        def _log_scene(self, *a, **k):
            pass

        _cat_cache = None

    Lib()._repair_new_tier_tags(["u1", "k1"], print)
    assert [w[0] for w in writes] == ["k1"]                    # the keeper is repaired; the unreviewed one isn't touched
