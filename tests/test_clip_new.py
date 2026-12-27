"""New scenes get the CLIP scan too, after the main one, when you ask for it (peaks.web.watch)."""

import pytest

pytest.importorskip("fastapi")

from peaks.config import Config  # noqa: E402
from peaks.embedding import FakeEmbedder  # noqa: E402
from peaks.failures import failure_log_for  # noqa: E402


class _Scene:
    def __init__(self, sid):
        self.id = self.fingerprint = sid
        self.path, self.markers, self.title = f"/v/{sid}.mp4", [], sid


class _Job:
    def __init__(self):
        self.cancelled, self.progress = False, {}

    def log(self, *a):
        pass


class _Jobs:
    def __init__(self, running=(), stopped=()):
        self.live, self.stopped, self.started = set(running), set(stopped), []

    def running(self, k):
        return object() if k in self.live else None

    def stopped_by_you(self, k):
        return k in self.stopped

    def start(self, kind, fn, args=None):
        self.started.append((kind, getattr(fn, "__wrapped__", fn), args))


@pytest.fixture
def svc(tmp_path, monkeypatch):
    """Real caches; decoding is made up. `s.ran`: [(model, scenes)], `s.bad`: files that won't decode."""
    import numpy as np

    import peaks.pipeline as pl
    import peaks.web.service as svc_mod

    monkeypatch.setenv("PEAKS_SETTINGS", str(tmp_path / "settings.json"))
    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "cache"), str(tmp_path / "models")
    s = svc_mod.Service(cfg)
    s.lib, s.ran, s.bad, s.stop_at = [_Scene("1"), _Scene("2")], [], set(), None

    def emb(model=None):
        e = FakeEmbedder(dim=4)
        e.name = s._clip_name() if model == "clip" else s._model_name()
        return e

    def embed_library(scenes, sampler, embedder, cache, should_skip=None, should_stop=None, failure_log=None, **k):
        done = 0
        for sc in scenes:
            if s.stop_at == sc.id:
                k_job.cancelled = True
            if should_stop and should_stop():
                break
            if should_skip and should_skip(sc) == "skip":
                continue
            if sc.id in s.bad:
                continue
            cache.save(sc.fingerprint, embedder.name, np.zeros(2), np.ones((2, 4), np.float32),
                       meta={"interval": getattr(sampler, "interval_signature", sampler.interval), "scene_id": sc.id})
            done += 1
        s.ran.append((embedder.name, [x.id for x in scenes]))
        return {"embedded": done, "failed": 0, "skipped": 0, "frames": 0}

    k_job = s.job = _Job()
    s._embedder = emb
    monkeypatch.setattr(svc_mod.Service, "scenes", lambda self, limit=0: list(s.lib))
    monkeypatch.setattr(svc_mod.Service, "refresh_index_soon", lambda self, *a: None)
    monkeypatch.setattr(svc_mod.Service, "reconcile_failures", lambda self: {"dropped": 0, "reasons": {}})
    monkeypatch.setattr(svc_mod.Service, "run_sync", lambda self, job=None, **k: {})
    monkeypatch.setattr(pl, "embed_library", embed_library)
    s.run_embed(s.job)                                     # the library as it is: seen by the main model only
    s.ran.clear()
    return s


def test_off_nothing_changes(svc):
    import peaks.web.app as app_mod

    svc.lib.append(_Scene("3"))
    svc.run_embed(svc.job)
    jobs = _Jobs()
    assert svc.schedule_settings()["clip_new"] is False and svc.clip_followup() == []
    assert not svc._clip_owed_path().exists()
    assert app_mod._scheduled_embeds(svc, jobs, {"last": 0.0}, 0, "run") is None and jobs.started == []


@pytest.mark.parametrize("how", ["ingest", "schedule", "button"])
def test_new_scenes_follow_the_main_model_and_older_ones_do_not(svc, how):
    import peaks.web.app as app_mod

    svc.save_schedule(clip_new=True)
    svc.lib.append(_Scene("3"))
    if how == "ingest":
        svc.embed_new_scenes(svc.job, ["3"])
    elif how == "schedule":
        app_mod._scheduled_embed_pass(svc, svc.job)
    else:
        svc.run_embed(svc.job, model="dino")
    assert svc.ran == [(svc._model_name(), ["3"])] and svc.clip_followup() == ["3"]       # the main one first, on its own
    jobs = _Jobs(running={"ingest"})
    assert app_mod._scheduled_embeds(svc, jobs, {"last": 0.0}, 0, "run") is None
    jobs = _Jobs()
    svc.add_embed_followup(["9"])
    assert app_mod._scheduled_embeds(svc, jobs, {"last": 0.0}, 0, "run") == "followup"
    svc._save_followup([])
    assert app_mod._scheduled_embeds(svc, jobs, {"last": 0.0}, 3600, "run") == "clip"
    kind, target, args = jobs.started[-1]
    assert kind == "embed" and args == {app_mod.CLIP_NEW: True}
    target(svc.job)
    assert svc.ran[-1] == (svc._clip_name(), ["3"]) and svc.clip_followup() == [] and not svc.clip_followup_due()


def test_doing_the_library_again_at_another_sampling_is_not_new(svc):
    svc.save_schedule(clip_new=True)
    svc.run_embed(svc.job, interval=99)
    assert svc.ran == [(svc._model_name(), ["1", "2"])] and svc.clip_followup() == []


def test_both_by_hand_leaves_nothing_owed(svc):
    svc.save_schedule(clip_new=True)
    svc.lib.append(_Scene("3"))
    svc.run_embed_multi(svc.job, models=["dino", "clip"])
    assert svc.clip_followup() == [] and svc.ran[-1] == (svc._clip_name(), ["1", "2", "3"])


def test_a_stop_or_a_restart_keeps_the_rest(svc):
    import peaks.web.service as svc_mod

    svc.save_schedule(clip_new=True)
    svc.lib += [_Scene("3"), _Scene("4"), _Scene("5")]
    svc.stop_at = "5"
    svc.run_embed(svc.job)                                 # the main scan, stopped before the last one
    assert svc.clip_followup() == ["3", "4"]
    svc.job.cancelled, svc.stop_at = False, "4"
    svc.run_clip_followup(svc.job)
    assert svc.clip_followup() == ["4"] and svc_mod.Service(svc.cfg).clip_followup() == ["4"]
    svc.job.cancelled, svc.stop_at = False, None
    svc.run_embed(svc.job)
    assert svc.clip_followup() == ["4", "5"]


def test_rejects_are_dropped_and_a_bad_file_gets_one_try(svc):
    svc.save_schedule(clip_new=True)
    svc.lib += [_Scene("3"), _Scene("4")]
    svc.run_embed(svc.job)
    svc.__dict__["_rejected_at"] = {"3": 0.0}
    svc.bad.add("4")
    svc.run_clip_followup(svc.job)
    assert svc.ran[-1] == (svc._clip_name(), ["4"]) and svc.clip_followup() == []


def test_when_it_cannot_run_it_waits_before_trying_again(svc, monkeypatch):
    import peaks.web.app as app_mod
    import peaks.web.watch as w

    svc.save_schedule(clip_new=True)
    svc.add_clip_followup(["2"])
    monkeypatch.setattr(svc, "_embedder", lambda model=None: (_ for _ in ()).throw(RuntimeError("no GPU memory")))
    with pytest.raises(RuntimeError):
        svc.run_clip_followup(svc.job)
    jobs, now = _Jobs(), w.time.time()
    assert svc.clip_followup() == ["2"] and app_mod._scheduled_embeds(svc, jobs, {"last": 0.0}, 0, "run") is None
    step = next(s for s in app_mod._scheduler_steps(svc, jobs, {"last": 0.0}, None) if s.name == "embeds")
    assert now + 1700 < step.deadline(now) < now + 1900
    monkeypatch.setattr(w.time, "time", lambda: now + 1900)
    assert app_mod._scheduled_embeds(svc, jobs, {"last": 0.0}, 0, "run") == "clip"


def test_a_retry_that_works_is_owed_too(svc, tmp_path, monkeypatch):
    import peaks.pipeline as pl

    f = tmp_path / "a.mp4"
    f.write_bytes(b"x")
    svc.save_schedule(clip_new=True)
    failure_log_for(svc.cfg).record("k7", "7", str(f), error="seek")
    svc.client = lambda: type("C", (), {"existing_scene_ids": lambda self, ids: set(ids)})()
    monkeypatch.setattr(pl, "embed_library", lambda *a, **k: {"embedded": 1})
    assert svc.run_fix()["fixed"] == 1 and svc.clip_followup() == ["7"]


def test_the_page_and_stopping_it(svc, monkeypatch):
    import time

    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)
    app = app_mod.create_app(svc.cfg)
    c = TestClient(app)                                    # (no startup: the scheduler isn't running)
    assert c.get("/api/schedule").json()["clip_new"] is False
    c.post("/api/schedule", params={"embed_hours": 0, "clip_new": True})
    svc.add_clip_followup(["2"])
    d = c.get("/api/schedule").json()
    assert d["clip_new"] and d["clip_owed"] == 1 and d["embed_hours"] == 0
    c.post("/api/schedule", params={"embed_hours": 6})                     # saving something else leaves it
    assert c.get("/api/schedule").json()["clip_new"]
    jobs = app.state.jobs

    def slow(job=None):
        while not job.cancelled:
            time.sleep(.01)
    svc.run_clip_followup = slow
    assert app_mod._scheduled_embeds(svc, jobs, {"last": 0.0}, 0, "run") == "clip"
    c.post(f"/api/jobs/{jobs.running('embed').id}/cancel")
    for _ in range(300):
        if not jobs.running("embed"):
            break
        time.sleep(.01)
    assert app_mod._scheduled_embeds(svc, jobs, {"last": 0.0}, 0, "run") is None       # you stopped it: not again today
    c.post("/api/schedule", params={"clip_new": True})
    assert app_mod._scheduled_embeds(svc, jobs, {"last": 0.0}, 0, "run") == "clip"
    jobs.running("embed").request_cancel()
