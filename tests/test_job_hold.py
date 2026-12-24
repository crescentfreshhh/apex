"""The top bar's "Pause jobs for an hour": background senses wait on the waiting
list, Ingest / Embed / Fix stop and start again afterwards, things you started that
change Stash finish, and nothing starts on its own until the pause ends (or you
carry on)."""

import threading
import time

import pytest

pytest.importorskip("fastapi")

import peaks.web.app as app_mod  # noqa: E402
from peaks.web.jobs import JobManager  # noqa: E402


def _long(job):
    while not job.cancelled:
        time.sleep(0.01)
    raise InterruptedError("stopped")


def _wait(pred, s=5.0):
    end = time.time() + s
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


class Svc:
    def __init__(self):
        self.started = []

    def run_ingest(self, job, embed_busy=None):
        self.started.append("ingest")

    def run_embed(self, job):
        self.started.append("embed")

    def run_fix(self, job):
        self.started.append("fix")

    def __getattr__(self, name):            # the scheduler's other checks: nothing due
        if name.endswith("_due") or name in ("embed_followup", "seed_ingest_waiting"):
            return lambda *a, **k: False
        if name == "schedule_settings":
            return lambda: {"embed_seconds": 0}
        raise AttributeError(name)


def test_pausing_sends_senses_to_the_waiting_list_and_stops_library_work(tmp_path):
    jobs, svc = JobManager(), Svc()
    m = jobs.start("motion", _long)
    e = jobs.start("embed", _long)
    g = jobs.start("library", _long)                     # a bulk grade you started: it finishes
    paused = app_mod._hold_jobs(svc, jobs, 60)
    assert set(paused) == {"motion", "embed"} and jobs.held()
    assert jobs.paused_snapshot()["motion"]["for"] == app_mod.HOLD_FOR
    assert jobs.held_restart == ["embed"]
    assert _wait(lambda: m.status == "paused" and e.status == "paused")
    assert not g.cancelled
    g.request_cancel()


def test_nothing_starts_while_paused_then_what_stopped_comes_back(tmp_path):
    jobs, svc = JobManager(), Svc()
    i = jobs.start("ingest", _long)
    app_mod._hold_jobs(svc, jobs, 60)
    assert _wait(lambda: i.status == "paused")
    assert app_mod._hold_tick(svc, jobs) is True                   # held: the tick starts nothing
    app_mod._scheduler_once(svc, jobs, {"last": 0.0}, lambda j: None)
    assert svc.started == [] and not app_mod._resume_paused(svc, jobs)
    jobs.hold_until = time.time() - 1                               # the hour is up
    assert app_mod._hold_tick(svc, jobs) is False
    assert _wait(lambda: svc.started == ["ingest"]) and jobs.held_restart == []


def test_the_api_counts_down_and_carrying_on_restarts_at_once(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from test_snappy import _client

    c, app = _client(tmp_path, monkeypatch, lambda: {"n": 1})
    assert c.get("/api/hold").json() == {"held": False, "until": None, "left_s": 0}
    r = c.post("/api/hold?minutes=60").json()
    assert r["held"] and 3590 <= r["left_s"] <= 3600 and r["paused"] == []
    assert c.get("/api/hold").json()["held"]
    off = c.delete("/api/hold").json()
    assert off["held"] is False and off["started"] == []


def test_what_you_started_yourself_keeps_running(tmp_path):
    jobs, svc = JobManager(), Svc()
    mine = jobs.start("embed", _long, args={"manual": True})
    zoom = jobs.start("zoom", _long, args={"manual": True})
    auto = jobs.start("upgrades", _long)
    assert app_mod._hold_jobs(svc, jobs, 60) == ["upgrades"]
    assert _wait(lambda: auto.status == "paused")
    assert not mine.cancelled and not zoom.cancelled and jobs.held_restart == []
    # the memory guard's pause stops those too
    assert set(app_mod._hold_jobs(svc, jobs, 30, why=app_mod.RUNAWAY_FOR)) == {"zoom", "embed"}
    assert _wait(lambda: mine.status == "paused" and zoom.status == "paused")
    app_mod._hold_tick(svc, jobs)
    assert jobs.running_kinds() == [] and "zoom" in jobs.paused_snapshot()


def test_what_you_ask_for_during_the_pause_takes_its_turn_and_nothing_else_does(tmp_path):
    jobs, svc = JobManager(), Svc()
    ran = []
    svc.run_motion = lambda job, **k: ran.append("motion")
    svc.run_zoom = lambda job, **k: ran.append("zoom")
    app_mod._hold_jobs(svc, jobs, 60)
    jobs.pause_put("zoom", {"for": app_mod.HOLD_FOR, "args": {}, "at": 0})                     # automatic: waits
    jobs.pause_put("motion", {"for": "Embed", "args": {"manual": True}, "at": 0, "queued": True})   # yours
    assert app_mod._hold_tick(svc, jobs) is True
    assert _wait(lambda: ran == ["motion"] and not jobs.running_kinds())
    app_mod._hold_tick(svc, jobs)
    assert ran == ["motion"] and list(jobs.paused_snapshot()) == ["zoom"]


def test_the_clock_starts_nothing_during_the_pause_and_everything_looks_again_after(tmp_path):
    from peaks.web.scheduler import Scheduler, Step

    now, held, ran = [1000.0], [True], []
    s = Scheduler([Step("hold", lambda: held[0], lambda t: 5000.0 if held[0] else None, stops_rest=True),
                   Step("watch", lambda: ran.append("watch"), every=60),
                   Step("resume", lambda: ran.append("resume")),
                   Step("library", lambda: ran.append("library"), every=300, on_event=False)], clock=lambda: now[0])
    s.run_due(event=True)
    for _ in range(10):
        now[0] += 61
        s.run_due()
        assert s.sleep_for() > 1.0                  # and it isn't spinning on what it skipped
    assert "watch" not in ran and "resume" not in ran and "library" in ran
    now[0], held[0] = 5000.0, False                 # the pause runs out by itself
    s.run_due()
    assert "watch" in ran and "resume" in ran


def test_jobs_started_from_a_button_are_yours(tmp_path, monkeypatch):
    from test_snappy import _client

    c, app = _client(tmp_path, monkeypatch, lambda: {"n": 1})
    jobs, svc = app.state.jobs, app.state.service
    monkeypatch.setattr(svc, "run_upgrade_pass", lambda job: _long(job), raising=False)
    monkeypatch.setattr(svc, "run_embed", lambda job, **k: _long(job), raising=False)
    assert c.post("/api/upgrades/run").status_code == 200 and c.post("/api/embed").status_code == 200
    r = c.post("/api/hold?minutes=60").json()
    assert r["paused"] == [] and len(r["kept"]) == 2
    for k in ("upgrades", "embed"):
        jobs.running(k).request_cancel()


def test_an_ingest_the_folder_watch_starts_is_automatic_but_check_now_is_yours(tmp_path):
    class W(Svc):
        def watch_tick(self, force=False):
            return {"files": ["a.mp4"], "paths": ["/x"]}

        def capabilities(self):
            return {"ops": {"metadataScan": True}}

        def run_ingest(self, job, **k):
            _long(job)

        def watch_started(self, files):
            pass

    for force, stopped in ((False, ["ingest"]), (True, [])):
        jobs = JobManager()
        j = app_mod._watch_go(W(), jobs, force=force)
        assert app_mod._hold_jobs(None, jobs, 60) == stopped
        j.request_cancel()
