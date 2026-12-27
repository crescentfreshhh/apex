"""Memory that keeps climbing after a purge (an Embed and a stuck Highlights session once
took the whole server down): Peaks writes down where every thread is — in crash.log
itself too — pauses its background jobs, and as the last resort restarts itself. And
the player's side-requests run in their own lanes, so they can never take every worker."""

import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")

from peaks.web import forensics, memwatch  # noqa: E402

G = 1024 ** 3


def test_the_runaway_steps():
    now = [0.0]
    r = memwatch.Runaway(10 * G, exit_after=60, clock=lambda: now[0])
    assert r.step(9 * G) == [] and not r.watching
    assert r.step(11 * G) == [] and r.watching                 # over once: the purge gets its chance
    assert r.step(11 * G) == ["report", "pause-jobs"]           # still over after it
    now[0] += 30
    assert r.step(12 * G) == []                                 # the jobs get time to wind down
    now[0] += 40
    assert r.step(11.1 * G) == []                               # over, but no longer climbing: wait
    assert r.step(12 * G) == ["exit"]
    r2 = memwatch.Runaway(10 * G, clock=lambda: now[0])
    r2.step(11 * G); r2.step(11 * G)
    assert r2.step(8 * G) == [] and not r2.watching             # it came back down: all clear


class _Jobs:
    def __init__(self):
        self.held_for = None
        self.held_restart = []

    def running_kinds(self):
        return ["embed"]

    def running(self, k):
        return None

    def hold(self, sec, strict=False):
        self.held_for = sec


def test_a_runaway_is_written_down_jobs_pause_and_then_peaks_restarts(tmp_path, monkeypatch):
    from peaks.web import app as app_mod

    log = tmp_path / "crash.log"
    fh = open(log, "a", buffering=1)
    monkeypatch.setitem(forensics._state, "path", log)
    monkeypatch.setitem(forensics._state, "fh", fh)
    rss = [11 * G]
    monkeypatch.setattr(memwatch, "rss_bytes", lambda: rss[0])
    now = [0.0]
    guard = memwatch.Runaway(10 * G, exit_after=60, clock=lambda: now[0])
    jobs, exited = _Jobs(), []
    stop = threading.Event()
    th = threading.Thread(target=lambda: stop.wait(5), name="peaks-holding-memory")
    th.start()
    try:
        assert app_mod.runaway_once(None, jobs, guard, exit_fn=lambda: exited.append(1)) == []
        acts = app_mod.runaway_once(None, jobs, guard, exit_fn=lambda: exited.append(1))
        assert acts == ["report", "pause-jobs"] and jobs.held_for == 30 * 60 and not exited
        text = log.read_text()
        assert "[hang] memory still 11.0 GB" in text and "jobs: embed" in text
        assert "peaks-holding-memory" in text or "thread" in text                # the stacks, in crash.log itself
        assert "test_runaway_memory.py" not in text or "×" in text
        assert "[memory] paused for 30 min" in text
        now[0] += 61
        rss[0] = 12 * G
        assert app_mod.runaway_once(None, jobs, guard, exit_fn=lambda: exited.append(1)) == ["exit"]
        assert exited == [1] and "restarting itself" in log.read_text()
    finally:
        stop.set(); th.join(); fh.close()


def test_compact_stacks_count_alike_threads_together():
    stop = threading.Event()
    ths = [threading.Thread(target=lambda: stop.wait(5), name=f"peaks-same-{i}") for i in range(5)]
    for t in ths:
        t.start()
    try:
        lines = forensics.compact_stacks()
        assert any(l.startswith("×5 threads") or l.startswith("×6 threads") for l in lines)
    finally:
        stop.set()
        for t in ths:
            t.join()


def test_slow_player_extras_never_take_every_worker(monkeypatch, tmp_path):
    """40 picks and facets requests stuck for seconds: the rest of Peaks still answers
    at once, and the extras that can't get a turn hear "busy" quickly."""
    from concurrent.futures import ThreadPoolExecutor

    from test_ingest import _api

    pytest.importorskip("httpx")
    import peaks.web.service as svc_mod
    from peaks.config import Config

    from fakestash import FakeStash

    st = FakeStash({"1": {"rating100": 100, "o_counter": 18}})
    cfg = Config()
    cfg.embedding.cache_dir = str(tmp_path / "cache")
    cfg.modeling.dir = str(tmp_path / "models")
    cfg.modeling.labels_path = str(tmp_path / "labels.json")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: st)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: st)
    s = svc_mod.Service(cfg)
    release = threading.Event()
    monkeypatch.setattr(s, "scene_picks", lambda sid: release.wait(8) and [])
    monkeypatch.setattr(s, "answered_picks", lambda sid: [])
    monkeypatch.setattr(s, "highlights_facets", lambda *a, **k: release.wait(8) and {})
    c = _api(s, monkeypatch)
    try:
        with ThreadPoolExecutor(40) as ex:
            futs = [ex.submit(c.get, f"/api/scene/{i}/picks") for i in range(20)] + \
                   [ex.submit(c.get, f"/api/highlights/facets?scene_id={i}") for i in range(20)]
            time.sleep(0.5)
            t0 = time.monotonic()
            r = c.get("/api/perf/workers")
            assert r.status_code == 200 and time.monotonic() - t0 < 1.0
            lanes = r.json()["lanes"]
            assert lanes["scene-side"]["busy"] == 6 and lanes["hl"]["busy"] == 4
            time.sleep(2.2)
            late = [f.result().status_code for f in futs if f.done()]
            assert late.count(503) >= 25                      # the ones that never got a turn: "busy", fast
            release.set()
            done = [f.result(timeout=10).status_code for f in futs]
            assert done.count(200) == 10 and done.count(503) == 30
    finally:
        release.set()


@pytest.mark.parametrize("slow", [False, True])
def test_a_scenes_concepts_come_while_the_library_is_rebuilt(monkeypatch, tmp_path, slow):
    """While an Embed's rebuild runs the library can be gone for minutes. "What made it?" waited for
    it, and a few scenes of that left no turn for their concepts. Now neither waits, whatever the picks do."""
    import asyncio

    from test_ingest import _api

    httpx = pytest.importorskip("httpx")
    import peaks.web.service as svc_mod
    from peaks.config import Config
    from peaks.web.criteria import ASPECTS

    from fakestash import FakeStash

    st = FakeStash({str(i): {"rating100": 100, "o_counter": 18} for i in range(8)})
    cfg = Config()
    cfg.embedding.cache_dir = str(tmp_path / "cache")
    cfg.modeling.dir = str(tmp_path / "models")
    cfg.modeling.labels_path = str(tmp_path / "labels.json")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: st)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: st)
    s = svc_mod.Service(cfg)
    s._catalogue_all()
    c, release = _api(s, monkeypatch), threading.Event()

    def loading(*a, **k):
        release.wait(12)
        raise RuntimeError("not loaded")

    monkeypatch.setattr(s, "index", loading)
    s._crit_last = (("before",), {a: {"labels": 0, "used": False, "scores": {}} for a in ASPECTS})      # learned earlier
    monkeypatch.setattr(s, "scene_picks", lambda sid: slow and release.wait(12) and [])

    async def run():                                         # one loop for all of them, as on the real server
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=c.app), base_url="http://testserver") as a:
            stuck = [asyncio.create_task(a.get(f"/api/scene/{i}/picks")) for i in range(8)]
            await asyncio.sleep(0.4)
            t0 = time.monotonic()
            got = await asyncio.gather(*(a.get(f"/api/scene/{i}/{k}") for k in ("criteria", "concepts") for i in range(8)))
            took, waiting = time.monotonic() - t0, sum(not t.done() for t in stuck)
            release.set()
            await asyncio.gather(*stuck, return_exceptions=True)
            return [r.status_code for r in got], took, waiting

    try:
        codes, took, waiting = asyncio.run(run())
    finally:
        release.set()
    assert codes == [200] * 16 and took < 1.5 and (waiting >= 6 or not slow)
