"""Peaks in HereSphere, through stash-vr: saved filters as sections, hidden
helper tags, opt-in verdict tags, moments saved in the headset, and VR
deleted in the headset remembered as rejects."""

import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(__file__))

pytest.importorskip("fastapi")

from test_ingest import stash, svc  # noqa: E402,F401


def _vr(stash, sid):
    stash.s[sid] = {"rating100": None, "o_counter": 0, "tag_ids": [], "organized": False,
                    "fingerprint": f"fp{sid}", "path": f"/data/#VR/{sid}.mp4", "studio": f"Studio{sid}"}


def _settle(svc):
    for _ in range(100):                                    # a listing may have started a background refresh
        if not getattr(svc, "_cat_refreshing", False):
            return
        time.sleep(0.05)


def _tid(stash, name):
    return next((t for t, n in stash.tags.items() if n == name), None)


def test_sections_are_saved_filters_over_hidden_tags_and_come_off_when_switched_off(svc, stash):
    for sid in ("50", "51", "52"):
        _vr(stash, sid)
    svc._catalogue_all(refresh=True)
    _settle(svc)
    svc.sync_headset(force=True)
    names = {f["name"] for f in stash.saved_scene_filters()}
    assert names == {"Peaks · Teach me", "Peaks · Meets your VR bar", "Peaks · Likely Légendaire"}
    teach = _tid(stash, "Peaks · teach me")
    assert all(teach in stash.s[s]["tag_ids"] for s in ("50", "51", "52"))
    assert stash.sort_names[teach] == "hidden"              # stash-vr leaves it out of the tag list
    f = next(f for f in stash.filters.values() if f["name"] == "Peaks · Teach me")
    assert f["object_filter"]["tags"]["value"]["items"] == [{"id": teach, "label": "Peaks · teach me"}]
    saves = [c for c in stash.calls if c[0] == "filter_save"]
    assert svc.sync_headset(force=True) == {"added": 0, "removed": 0}
    assert [c for c in stash.calls if c[0] == "filter_save"] == saves      # once each
    assert svc.sync_headset() == {"added": 0, "removed": 0}               # nothing changed: skipped

    svc.save_headset(on=False)
    svc.sync_headset(force=True)
    assert stash.saved_scene_filters() == []
    assert not any(teach in v["tag_ids"] for v in stash.s.values())


def test_a_section_filter_deleted_in_stash_comes_back(svc, stash):
    _vr(stash, "50")
    svc._catalogue_all(refresh=True)
    _settle(svc)
    svc.sync_headset(force=True)
    stash.filters.clear()                                   # someone deleted them in Stash
    svc.__dict__.pop("_hs_seen", None)                      # (looked at hourly)
    svc.sync_headset(force=True)
    assert len(stash.saved_scene_filters()) == 3


def test_verdict_tags_only_when_asked_and_likely_legendaire(svc, stash):
    stash.s["60"] = {"rating100": None, "o_counter": 0, "tag_ids": [], "organized": False, "fingerprint": "fp60"}
    svc._catalogue_all(refresh=True)
    _settle(svc)
    svc._tier_preds = (None, {"60": {"tier": "legendaire", "conf": 0.9,
                                     "probs": {"legendaire": 0.9, "exceptionnelle": 0.1}}})
    svc.sync_headset(force=True)
    leg = _tid(stash, "Peaks · likely Légendaire")
    assert leg in stash.s["60"]["tag_ids"]                  # flat scenes have sections too
    assert _tid(stash, "Peaks says · Légendaire") is None   # verdict tags are opt-in
    preds = svc._tier_preds
    svc.save_headset(verdicts=True)                         # (a settings save drops the predictions …)
    svc.sync_headset(force=True)
    assert leg in stash.s["60"]["tag_ids"]                  # … the flat sections wait for them
    svc._tier_preds = preds
    svc.sync_headset(force=True)
    says = _tid(stash, "Peaks says · Légendaire")
    assert says in stash.s["60"]["tag_ids"]
    assert stash.__dict__.get("sort_names", {}).get(says) != "hidden"      # meant to be seen
    svc.save_headset(verdicts=False)
    svc._tier_preds = preds
    svc.sync_headset(force=True)
    assert says not in stash.s["60"]["tag_ids"]


def test_a_moment_marked_in_the_headset_is_a_save_once(svc, stash, monkeypatch):
    stash.s["70"] = {"rating100": None, "o_counter": 0, "tag_ids": [], "organized": False, "fingerprint": "fp70"}
    seen = []
    monkeypatch.setattr(svc, "moment_check_on_save", lambda sid, t: seen.append(("check", sid, t)), raising=False)
    monkeypatch.setattr(svc, "_label_apex_as_taste", lambda sid, t, tag: seen.append(("taste", sid, t)),
                        raising=False)
    assert svc.absorb_headset_saves() == 0                  # first look: what's there is history
    stash.markers.append({"marker_id": "m1", "scene_id": "70", "seconds": 42.0, "created": time.time() + 1})
    stash.markers.append({"marker_id": "m2", "scene_id": "70", "seconds": 90.0, "created": time.time() + 1})
    svc.note_peaks_marker("m2")                             # Peaks made this one
    assert svc.absorb_headset_saves() == 1
    assert seen == [("check", "70", 42.0), ("taste", "70", 42.0)]
    assert svc.absorb_headset_saves() == 0                  # once


def test_vr_deleted_outside_peaks_is_remembered_as_a_reject(svc, stash):
    _vr(stash, "80")
    _vr(stash, "81")
    stash.s["81"].update(rating100=80, organized=True)      # a keeper
    svc._catalogue_all(refresh=True)
    _settle(svc)
    del stash.s["80"], stash.s["81"]                        # deleted in the headset
    svc._catalogue_fetch()
    rej = svc.store().map_all("vr_rejects")
    assert set(rej) == {"fp80"} and rej["fp80"]["via"] == "deleted outside Peaks"


def test_the_client_saves_a_filter_in_the_shape_stash_vr_reads():
    from peaks.stash_client import StashClient, StashError

    c = StashClient(url="http://stash.invalid/graphql")
    sent = {}
    schema = {"SaveFilterInput": ["id", "mode", "name", "find_filter", "object_filter", "ui_options"],
              "FindFilterType": ["sort", "direction", "per_page"]}

    def execute(q, v=None):
        if "__type" in q:
            fields = schema.get(v["name"])
            return {"__type": None if fields is None else {"inputFields": [
                {"name": f, "type": {"kind": "INPUT_OBJECT", "name": "FindFilterType"} if f == "find_filter"
                 else {"kind": "SCALAR", "name": "String"}} for f in fields]}}
        sent.update(q=q, v=v)
        return {"saveFilter": {"id": "9", "name": v["input"]["name"]}}
    c.execute = execute
    assert c.save_tag_filter("Peaks · Teach me", "12", "Peaks · teach me") == {"id": "9", "name": "Peaks · Teach me"}
    inp = sent["v"]["input"]
    assert inp["mode"] == "SCENES" and inp["find_filter"]["sort"] == "date"
    assert inp["object_filter"] == {"tags": {"modifier": "INCLUDES", "value": {
        "items": [{"id": "12", "label": "Peaks · teach me"}], "excluded": [], "depth": 0}}}
    schema["SaveFilterInput"].remove("object_filter")       # an old Stash
    c.__dict__.pop("_type_cache", None)
    with pytest.raises(StashError):
        c.save_tag_filter("x", "1", "x")
