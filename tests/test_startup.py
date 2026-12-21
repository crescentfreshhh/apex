"""Start-up: the timeline of the first minutes, the quiet start that holds heavy
jobs back, and what's kept on disk so a restart doesn't redo it — the Review
predictions, the slow pages' figures, the performer leaderboard."""

import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")

from test_ingest import stash, svc  # noqa: E402,F401


def test_the_timeline_records_jobs_and_slow_pages(svc, monkeypatch):
    from test_ingest import _api

    from peaks.web import startup

    c = _api(svc, monkeypatch)
    startup.note("stage", "Loading your scene list", dur=1.5)
    monkeypatch.setattr(type(svc), "statistics", lambda self: (time.sleep(1.05), {"n": 1})[1], raising=False)
    c.get("/api/statistics")
    d = c.get("/api/perf/startup").json()
    ev = d["current"]["events"]
    assert any(e["kind"] == "stage" and e["text"] == "Loading your scene list" and e["dur"] == 1.5 for e in ev)
    assert any(e["kind"] == "page" and e["text"] == "/api/statistics" and e["dur"] >= 1.0 for e in ev)
    assert d["current"]["recording"] and d["quiet"]["minutes"] == 0


def test_job_starts_and_ends_land_on_the_timeline():
    from peaks.web import startup
    from peaks.web.jobs import JobManager

    startup.begin(None)
    jm = JobManager()
    jm.on_start = lambda job: startup.note("job", f"{job.kind} started")
    jm.on_finish = lambda job: startup.note("job", f"{job.kind} {job.status}", dur=(job.finished or time.time()) - job.started)
    j = jm.start("sync", lambda job: {"ok": True})
    for _ in range(100):
        if j.status != "running":
            break
        time.sleep(0.02)
    time.sleep(0.05)
    texts = [e["text"] for e in startup.current()["events"]]
    assert "sync started" in texts and "sync done" in texts


def test_the_quiet_start_holds_heavy_jobs_then_lets_them_go_one_a_minute(svc, monkeypatch):
    import peaks.web.app as app_mod
    from peaks.web.jobs import JobManager

    monkeypatch.setenv("PEAKS_QUIET_START_MIN", "5")
    jm = JobManager()
    started = []

    def heavy(kind):
        def fn():
            started.append(kind)
            jm.start(kind, lambda job: time.sleep(0.3))
        return fn
    svc._started_at = time.time()
    a = app_mod._quiet_gate(svc, jm, "picture", heavy("picture"))
    b = app_mod._quiet_gate(svc, jm, "hear", heavy("hear"))
    a(); b()
    assert started == [] and app_mod._quiet_status(svc, jm)["held"] == ["picture", "hear"]
    now = time.time()
    assert app_mod._quiet_deadline(svc, jm, now) == pytest.approx(svc._started_at + 300, abs=1)
    svc._started_at = time.time() - 301                     # five minutes on
    a(); b()
    assert started == ["picture"]                           # one now…
    assert app_mod._quiet_status(svc, jm)["held"] == ["hear"]
    assert app_mod._quiet_deadline(svc, jm, time.time()) == pytest.approx(svc._quiet["last_start"] + 60, abs=1)
    svc._quiet["last_start"] -= 61                          # …the next a minute later
    b()
    assert started == ["picture", "hear"] and app_mod._quiet_status(svc, jm)["held"] == []


def test_review_predictions_come_back_from_disk_after_a_restart(svc, monkeypatch, tmp_path):
    import peaks.web.service as svc_mod
    from peaks import index_snapshot as snap
    from peaks.cache import EmbeddingCache

    svc._tier_model_path().parent.mkdir(parents=True, exist_ok=True)
    svc._tier_model_path().write_bytes(b"model")
    man = snap.snap_dir(EmbeddingCache(svc.cfg.embedding.cache_dir), svc._model_name()) / "manifest.json"
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text("{}")
    rows = svc._catalogue_all()
    st = {"model": object()}
    sig = svc._preds_disk_sig(rows, st)
    assert sig and sig == svc._preds_disk_sig(rows, st)
    svc._preds_disk_save(sig, {"1": {"tier": "legendaire", "conf": 0.9}})

    fresh = svc_mod.Service(svc.cfg)                          # a restart
    monkeypatch.setattr(svc_mod.Service, "_tier_model_state", lambda self: st)
    monkeypatch.setattr(svc_mod.Service, "_tier_predictions_compute",
                        lambda self, *a: (_ for _ in ()).throw(AssertionError("recomputed")))
    monkeypatch.setattr(svc_mod.Service, "index", lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("index loaded")))
    rows2 = fresh._catalogue_all()
    assert fresh._tier_predictions(rows2) == {"1": {"tier": "legendaire", "conf": 0.9}}
    man.write_text('{"gen": 2}')                              # the index changed since: not reused
    fresh2 = svc_mod.Service(svc.cfg)
    assert fresh2._preds_disk_load(fresh2._preds_disk_sig(fresh2._catalogue_all(), st)) is None


def test_slow_pages_show_their_last_figures_right_after_a_restart(svc, monkeypatch):
    from test_ingest import _api

    calls = []

    def slow(self):
        time.sleep(1.05)
        calls.append(1)
        return {"n": len(calls)}
    monkeypatch.setattr(type(svc), "statistics", slow, raising=False)
    c = _api(svc, monkeypatch)
    assert c.get("/api/statistics").json() == {"n": 1}
    time.sleep(0.3)                                          # its copy lands on disk
    import peaks.web.service as svc_mod

    fresh = svc_mod.Service(svc.cfg)                          # a restart
    c2 = _api(fresh, monkeypatch)
    t0 = time.monotonic()
    assert c2.get("/api/statistics").json() == {"n": 1, "_updating": True}     # at once, marked as refreshing
    assert time.monotonic() - t0 < 0.8
    for _ in range(200):
        if len(calls) == 2:
            break
        time.sleep(0.02)
    time.sleep(0.05)
    assert c2.get("/api/statistics").json() == {"n": 2}


def test_the_performer_leaderboard_is_kept_for_the_next_start(svc, monkeypatch):
    import peaks.web.service as svc_mod

    svc._perf_stats_disk_save([{"id": "p1", "name": "Jane", "moments": 3}])
    fresh = svc_mod.Service(svc.cfg)
    built = []
    monkeypatch.setattr(svc_mod.Service, "performer_stats", lambda self, rebuild=False: built.append(rebuild))
    assert fresh._perf_stats_nowait() == [{"id": "p1", "name": "Jane", "moments": 3}]   # the kept one, at once
    for _ in range(50):
        if built:
            break
        time.sleep(0.02)
    assert built == [True]                                   # …and a fresh one is built behind it
