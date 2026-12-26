"""Ingest: scan (phashes forced on) → identify → auto tag, each with Stash's
saved task defaults and waited on, then a Peaks embed of just the new scenes and
a duplicate check on them. The Stash client builds its queries/inputs from
schema introspection, tested against a canned GraphQL schema."""

import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from fakestash import FakeStash  # noqa: E402
from peaks.config import Config  # noqa: E402
from peaks.stash_client import StashClient  # noqa: E402


@pytest.fixture
def stash():
    s = FakeStash({"1": {"rating100": 100, "o_counter": 18, "width": 3840, "height": 2160},
                   "2": {}})
    s.arriving = {"10": {"width": 3840, "height": 2160, "bit_rate": 50e6},
                  "11": {"width": 1920, "height": 1080}}
    s.defaults = {"scan": {"scanGenerateCovers": True, "scanGeneratePhashes": False},
                  "identify": {"sources": [{"source": {"stash_box_endpoint": "https://stashdb.org/graphql"}}],
                               "options": {"setOrganized": False}, "paths": ["/x"]},
                  "autoTag": None}
    s.dupes = [["1", "10"]]
    return s


@pytest.fixture
def svc(tmp_path, stash, monkeypatch):
    import peaks.web.service as svc_mod

    cfg = Config()
    cfg.embedding.cache_dir = str(tmp_path / "cache")
    cfg.modeling.dir = str(tmp_path / "models")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "INGEST_POLL", 0.0)
    embedded = []
    def fake_embed(self, job=None, **kw):
        embedded.append(kw.get("scene_ids"))
        stash.calls.append(("embed", sorted(kw.get("scene_ids") or [])))
        return {"embedded": len(kw.get("scene_ids") or []), "failed": 0}
    monkeypatch.setattr(svc_mod.Service, "run_embed", fake_embed)
    return svc_mod.Service(cfg)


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


def _kinds(stash):
    return [c[0] for c in stash.calls if c[0] in ("scan", "identify", "auto_tag", "embed", "dupes")]


def test_full_ingest_order_and_inputs(svc, stash, monkeypatch):
    client = _api(svc, monkeypatch)
    j = _wait(client, client.post("/api/ingest").json())
    assert j["status"] == "done", j
    assert _kinds(stash) == ["scan", "identify", "auto_tag", "embed", "dupes"]
    calls = {c[0]: c for c in stash.calls}
    # the user's scan settings (covers + video phashes, nothing else), not Stash's saved ones
    assert calls["scan"][1] == {**{k: False for k in svc.INGEST_SCAN_FIELDS},
                                "scanGenerateCovers": True, "scanGeneratePhashes": True}
    ident = calls["identify"][1]
    assert ident["sceneIDs"] == ["10", "11"] and "paths" not in ident                      # new scenes only
    assert ident["sources"][0]["source"]["stash_box_endpoint"].startswith("https://stashdb")
    at = calls["auto_tag"][1]
    assert at["performers"] == ["*"] and at["studios"] == ["*"] and at["tags"] == ["*"]    # nothing saved → all
    assert at["paths"] == ["/data/10.mp4", "/data/11.mp4"]
    assert calls["embed"][1] == ["10", "11"]
    r = j["result"]
    assert r["new"] == 2 and r["duplicates"] == 1

    # the catalogue's New filter shows exactly the ingested scenes, dupes flagged
    d = client.get("/api/catalogue", params={"new": True, "tier": ""}).json()
    assert sorted(i["scene_id"] for i in d["items"]) == ["10", "11"]
    assert {i["scene_id"]: i["dupe"] for i in d["items"]} == {"10": True, "11": False}
    assert client.get("/api/ingest").json()["last"]["new"] == ["10", "11"]
    assert any(e["action"] == "ingest" for e in svc.history())
    # the duplicate found during ingest is already in the Duplicates view
    assert [g["keep"] for g in client.get("/api/duplicates").json()["groups"]] == ["10"]


def test_saved_auto_tag_choice_is_respected_and_identify_skipped_without_sources(svc, stash):
    stash.defaults = {"scan": None, "identify": {"sources": []}, "autoTag": {"performers": ["*"], "studios": [], "tags": None}}
    out = svc.run_ingest()
    assert _kinds(stash) == ["scan", "auto_tag", "embed", "dupes"]
    at = next(c[1] for c in stash.calls if c[0] == "auto_tag")
    assert at["performers"] == ["*"] and "studios" not in at and "tags" not in at
    assert out["stages"]["identify"].startswith("skipped")


def test_a_failed_stage_stops_the_chain(svc, stash, monkeypatch):
    stash.job_outcome = {"identify": "FAILED"}
    client = _api(svc, monkeypatch)
    j = _wait(client, client.post("/api/ingest").json())
    assert j["status"] == "error" and "identify failed" in j["error"]
    assert _kinds(stash) == ["scan", "identify"]


def test_nothing_new_runs_only_the_scan(svc, stash):
    stash.arriving = {}
    out = svc.run_ingest()
    assert _kinds(stash) == ["scan"] and out["new"] == 0


def test_embed_skipped_while_an_embed_pass_runs(svc, stash):
    out = svc.run_ingest(embed_busy=lambda: True)
    assert "embed" not in _kinds(stash) and out["stages"]["embed"].startswith("deferred")
    assert svc.embed_followup() == sorted(svc.last_ingest()["new"], key=int)   # owed, not dropped


def test_ingest_refused_without_scan_support(svc, stash, monkeypatch):
    stash.caps["metadataScan"] = False
    assert _api(svc, monkeypatch).post("/api/ingest").status_code == 501


# --- the client's introspection-driven queries --------------------------------------

def _t(kind, name=None, of=None):
    return {"kind": kind, "name": name, "ofType": of}


SCHEMA = {
    "ConfigDefaultSettingsResult": {"fields": [
        {"name": "scan", "type": _t("OBJECT", "ScanMetadataOptions")},
        {"name": "autoTag", "type": _t("OBJECT", "AutoTagMetadataOptions")},
        {"name": "deleteFile", "type": _t("SCALAR", "Boolean")}]},
    "ScanMetadataOptions": {"fields": [
        {"name": "scanGenerateCovers", "type": _t("NON_NULL", None, _t("SCALAR", "Boolean"))},
        {"name": "scanGeneratePhashes", "type": _t("SCALAR", "Boolean")}]},
    "AutoTagMetadataOptions": {"fields": [
        {"name": "performers", "type": _t("LIST", None, _t("NON_NULL", None, _t("SCALAR", "String")))}]},
    "IdentifyMetadataInput": {"inputFields": [
        {"name": "sources", "type": _t("LIST", None, _t("INPUT_OBJECT", "IdentifySourceInput"))},
        {"name": "sceneIDs", "type": _t("LIST", None, _t("SCALAR", "ID"))}]},
    "IdentifySourceInput": {"inputFields": [
        {"name": "source", "type": _t("INPUT_OBJECT", "ScraperSourceInput")}]},
    "ScraperSourceInput": {"inputFields": [
        {"name": "stash_box_endpoint", "type": _t("SCALAR", "String")}]},
    "Job": {"fields": [{"name": n, "type": _t("SCALAR", "String")} for n in ("id", "status", "progress")]},
}


class _Schema(StashClient):
    def __init__(self):
        super().__init__(url="http://stash.test")
        self.queries = []

    def execute(self, query, variables=None):
        self.queries.append(query)
        if "__type" in query:
            return {"__type": SCHEMA.get(variables["name"])}
        if "configuration" in query:
            return {"configuration": {"defaults": {"scan": {"scanGenerateCovers": True},
                                                   "autoTag": {"performers": ["*"]}}}}
        if "findJob" in query:
            return {"findJob": {"id": "7", "status": "RUNNING", "progress": 0.3}}
        raise AssertionError(query)


def test_client_builds_queries_and_inputs_from_the_schema():
    c = _Schema()
    d = c.config_defaults()
    assert d == {"scan": {"scanGenerateCovers": True}, "identify": None, "autoTag": {"performers": ["*"]}}
    q = c.queries[-1]
    assert "scan { scanGenerateCovers scanGeneratePhashes }" in q and "deleteFile" not in q
    # output-only / renamed fields are dropped; nested inputs are reshaped
    fitted = c.fit_input({"sources": [{"source": {"stash_box_endpoint": "e", "name": "StashDB"},
                                       "extra": 1}], "paths": None, "bogus": 3}, "IdentifyMetadataInput")
    assert fitted == {"sources": [{"source": {"stash_box_endpoint": "e"}}]}
    j = c.find_job("7")
    assert j["status"] == "RUNNING" and "error" not in c.queries[-1]       # this Stash has no Job.error


def test_scan_options_saved_locked_and_fitted_to_the_schema(svc, stash, monkeypatch):
    client = _api(svc, monkeypatch)
    got = client.post("/api/ingest/scan-options", json={"options": {
        "scanGenerateSprites": True, "scanGeneratePhashes": False,      # phashes can't go off
        "scanGenerateImagePreviews": True, "bogus": True}}).json()["options"]
    assert got["scanGenerateSprites"] and got["scanGeneratePhashes"]
    assert got["scanGenerateImagePreviews"] is False                    # previews are off
    assert "bogus" not in got
    assert client.get("/api/ingest/scan-options").json()["labels"]["rescan"] == "rescan files"
    # an older Stash without image phashes: that field is left out of the input
    monkeypatch.setattr(stash, "input_has", lambda t, f: f != "scanGenerateImagePhashes", raising=False)
    svc.run_ingest()
    scan = next(c[1] for c in stash.calls if c[0] == "scan")
    assert "scanGenerateImagePhashes" not in scan
    assert scan["scanGenerateSprites"] and scan["scanGenerateCovers"] and scan["scanGeneratePhashes"]


# --- reviewing while the ingest runs ------------------------------------------------

def test_new_scenes_are_published_right_after_the_scan(svc, stash, monkeypatch):
    client = _api(svc, monkeypatch)
    seen = {}
    real = stash.metadata_identify

    def identify(inp):
        # mid-ingest: the new scenes are already listed and reviewable
        seen["ingest"] = svc.last_ingest()
        seen["listing"] = [i["scene_id"] for i in
                           client.get("/api/catalogue", params={"new": True, "tier": ""}).json()["items"]]
        return real(inp)
    monkeypatch.setattr(stash, "metadata_identify", identify)
    svc.run_ingest()
    assert seen["ingest"]["running"] is True and seen["ingest"]["new"] == ["10", "11"]
    assert seen["ingest"]["stage"] == "identify"
    assert sorted(seen["listing"]) == ["10", "11"]
    final = svc.last_ingest()
    assert final["running"] is False and final["stage"] == "done" and final["new"] == ["10", "11"]


def test_a_grade_made_mid_ingest_survives_identify_and_a_move(svc, stash, monkeypatch):
    real_identify, real_auto = stash.metadata_identify, stash.metadata_auto_tag

    def identify(inp):
        # the user grades scene 10 Légendaire while Stash identifies…
        svc.grade_scene("10", "legendaire")
        # …the renamer moves it, and identify (tags: overwrite) wipes its tags
        stash.s["10"]["path"] = "/library/legendaire/10.mp4"
        jid = real_identify(inp)
        stash.s["10"]["tag_ids"] = []
        return jid

    def auto_tag(inp):
        auto_tag.paths = inp["paths"]
        return real_auto(inp)
    monkeypatch.setattr(stash, "metadata_identify", identify)
    monkeypatch.setattr(stash, "metadata_auto_tag", auto_tag)
    svc.run_ingest()
    tag = stash.find_tag_by_name("legendaire")
    assert stash.s["10"]["tag_ids"] == [tag.id] and stash.s["10"]["organized"]   # re-tagged
    assert "/library/legendaire/10.mp4" in auto_tag.paths                         # new path used
    assert any(e["action"] == "tag-sync" and e.get("source") == "ingest" for e in svc.history())


def test_a_failed_stage_still_leaves_a_finished_record(svc, stash):
    stash.job_outcome = {"auto_tag": "FAILED"}
    with pytest.raises(RuntimeError):
        svc.run_ingest()
    rec = svc.last_ingest()
    assert rec["running"] is False and rec["new"] == ["10", "11"]


# --- memory: Peaks steps aside while Stash scans ---------------------------------------

def test_ingest_keeps_the_index_and_page_data_when_memory_is_fine(svc, stash, monkeypatch):
    """The index lives on the SSD now: an ordinary ingest only lets idle caches
    go, and pages keep their moments while Stash scans."""
    import peaks.web.service as svc_mod
    from peaks.web import memwatch

    monkeypatch.setattr(memwatch, "soft_limit_bytes", lambda: 20 * 2**30)
    monkeypatch.setattr(memwatch, "rss_bytes", lambda: 4 * 2**30)        # real memory: fine
    calls = []
    monkeypatch.setattr(svc_mod.Service, "shed_memory",
                        lambda self, drop_indexes=True, keep_hot=False: calls.append(("shed", drop_indexes, keep_hot)) or {})
    monkeypatch.setattr(svc_mod.Service, "invalidate_index",
                        lambda self, model=None: calls.append(("invalidate", model)))
    real_scan = stash.metadata_scan

    def scan(inp):
        calls.append(("scan",))
        assert svc._ingest_stash_lean is False
        return real_scan(inp)
    monkeypatch.setattr(stash, "metadata_scan", scan)
    svc.run_ingest()
    assert calls[:2] == [("shed", False, True), ("scan",)]                  # light, and no index unload
    assert ("invalidate", None) not in calls


def test_index_is_released_and_not_reloaded_during_stash_stages_when_memory_is_high(svc, stash, monkeypatch):
    import peaks.web.service as svc_mod
    from peaks.web import memwatch

    monkeypatch.setattr(memwatch, "soft_limit_bytes", lambda: 20 * 2**30)
    monkeypatch.setattr(memwatch, "rss_bytes", lambda: 16 * 2**30)       # 80%: step fully aside
    calls = []
    monkeypatch.setattr(svc_mod.Service, "shed_memory",
                        lambda self, drop_indexes=True, keep_hot=False: calls.append(("shed", drop_indexes)) or {})
    monkeypatch.setattr(svc_mod.Service, "invalidate_index",
                        lambda self, model=None: calls.append(("invalidate", model)))
    real_scan = stash.metadata_scan

    def scan(inp):
        calls.append(("scan",))
        return real_scan(inp)
    monkeypatch.setattr(stash, "metadata_scan", scan)

    def no_index(self, model=None, rebuild=False):
        raise AssertionError("the index must not load while Stash's stages run")
    real_identify = stash.metadata_identify

    def identify(inp):
        real_index = svc_mod.Service.index
        svc_mod.Service.index = no_index
        try:
            listing = svc.catalogue(new=True)          # the Review queue polling mid-ingest
        finally:
            svc_mod.Service.index = real_index
        assert listing["items"] and all(i["moments"] == [] for i in listing["items"])
        return real_identify(inp)
    monkeypatch.setattr(stash, "metadata_identify", identify)
    svc.run_ingest()
    assert calls[:3] == [("invalidate", None), ("shed", True), ("scan",)]   # freed BEFORE the scan
    assert svc._ingest_stash_busy is False and svc._ingest_stash_lean is False


def test_index_kept_when_an_embed_pass_is_using_it(svc, monkeypatch):
    import peaks.web.service as svc_mod

    seen = []
    monkeypatch.setattr(svc_mod.Service, "invalidate_index", lambda self, model=None: seen.append(model))
    monkeypatch.setattr(svc_mod.Service, "shed_memory", lambda self, drop_indexes=True, keep_hot=False: {})
    from peaks.web import memwatch
    monkeypatch.setattr(memwatch, "soft_limit_bytes", lambda: 20 * 2**30)
    monkeypatch.setattr(memwatch, "rss_bytes", lambda: 16 * 2**30)       # high: would unload — but an embed uses it
    svc.run_ingest(embed_busy=lambda: True)
    assert seen == []


def test_ingest_asks_first_while_an_embed_runs(svc, monkeypatch):
    import threading

    client = _api(svc, monkeypatch)
    gate = threading.Event()
    jm = client.app.state.jobs
    jm.start("embed", lambda j: gate.wait(5))
    try:
        r = client.post("/api/ingest")
        assert r.status_code == 409 and r.json()["detail"]["needs_confirm"]
        assert "compete" in r.json()["detail"]["message"]
        j = client.post("/api/ingest", params={"confirm": True})
        assert j.status_code == 200
        _wait(client, j.json())
    finally:
        gate.set()


def test_ingest_ends_by_removing_approved_same_file_copies(svc, stash, tmp_path):
    stash.arriving = {}
    stash.s["1"]["files"] = [{"id": "a", "path": "/data/x/None_2.mp4", "size": 7, "oshash": "h"},
                             {"id": "b", "path": "/data/x/Clip.mp4", "size": 7, "oshash": "h"}]
    from fakestash import on_disk

    on_disk(stash, tmp_path / "disk")                    # the one that's kept has to be there
    out = svc.run_ingest()
    assert out["stages"]["same-file copies"] == "1 found — awaiting approval" and len(stash.s["1"]["files"]) == 2
    svc.save_copies_settings(approved=True)
    out = svc.run_ingest()
    assert out["stages"]["same-file copies"] == "removed 1"
    assert [f["id"] for f in stash.s["1"]["files"]] == ["b"] and "1" in stash.s


# --- the hands-off pipeline: CLIP, scope, owed embeds ----------------------------------

def _models(stash):
    return [c for c in stash.calls if c[0] == "embed"]


def test_automatic_embeds_use_the_main_model_only_even_with_a_clip_index(svc, stash, monkeypatch):
    import peaks.web.app as app_mod
    import peaks.web.service as svc_mod

    seen = []
    monkeypatch.setattr(svc_mod.Service, "run_embed",
                        lambda self, job=None, **kw: seen.append(kw.get("model"))
                        or {"embedded": len(kw.get("scene_ids") or []), "failed": 0})
    monkeypatch.setattr(svc_mod.Service, "has_clip_index", lambda self: True)
    out = svc.run_ingest()                                  # the ingest's embed step
    assert seen == [None] and out["stages"]["embed"] == "2 embedded, 0 failed"
    svc.add_embed_followup(["10"])                          # an owed embed
    svc.run_embed_followup()
    assert seen == [None, None]
    monkeypatch.setattr(svc_mod.Service, "run_sync", lambda self, job=None, **kw: {})
    job = type("J", (), {"cancelled": False, "log": lambda self, *a: None})()
    app_mod._scheduled_embed_pass(svc, job)                 # the hourly pass
    assert seen == [None, None, None]                       # never a CLIP backfill


def test_library_path_that_excludes_the_new_files_is_called_out(svc, stash):
    svc.cfg.library.path = "/data/Elsewhere"
    out = svc.run_ingest(trigger="watch")
    assert "embed" not in _kinds(stash)
    assert out["stages"]["embed"].startswith("0 in scope") and "/data/Elsewhere" in out["stages"]["embed"]
    w = svc.ingest_warnings(svc.last_ingest())
    assert any("0 in scope" in x for x in w)


def test_identify_without_sources_is_a_warning(svc, stash):
    stash.defaults = {"scan": None, "identify": None, "autoTag": None}
    svc.run_ingest(trigger="watch")
    assert any("identify was skipped" in x for x in svc.ingest_warnings(svc.last_ingest()))


def test_owed_embeds_run_later_and_survive_a_restart(svc, stash):
    import peaks.web.service as svc_mod

    svc.run_ingest(embed_busy=lambda: True)                 # an embed pass was running
    assert svc.embed_followup() == ["10", "11"]
    fresh = svc_mod.Service(svc.cfg)                         # container restarted meanwhile
    assert fresh.embed_followup() == ["10", "11"]
    st = fresh.run_embed_followup()
    assert st["embedded"] == 2 and fresh.embed_followup() == []
    assert _models(stash)[-1] == ("embed", ["10", "11"])


def test_a_scene_rejected_during_the_ingest_drops_out_of_what_follows(svc, stash, monkeypatch):
    """Graded while identify ran: past the 5 s undo window, a reject isn't auto
    tagged, embedded or duplicate-checked."""
    real_identify = type(stash).metadata_identify

    def identify_while_you_grade(self, inp):
        svc.__dict__.setdefault("_rejected_at", {})["11"] = time.time() - 10     # you rejected it a while ago
        return real_identify(self, inp)
    monkeypatch.setattr(type(stash), "metadata_identify", identify_while_you_grade)
    seen = {}
    real_dupes = type(svc).find_duplicates

    def dupes(self, job=None, **kw):
        seen["only"] = sorted(kw.get("only_ids") or [])
        return real_dupes(self, job, **kw)
    monkeypatch.setattr(type(svc), "find_duplicates", dupes)
    out = svc.run_ingest()
    at = next(c[1] for c in stash.calls if c[0] == "auto_tag")
    assert at["paths"] == ["/data/10.mp4"]
    assert out["stages"]["auto tag"] == "done · 1 reject left out"
    assert seen["only"] == ["10"]
