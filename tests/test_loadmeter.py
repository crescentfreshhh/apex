"""The load meter in the corner (peaks.web.loadmeter)."""

import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from peaks.web import floor, forensics, memwatch  # noqa: E402
from peaks.web import loadmeter as L  # noqa: E402


@pytest.fixture
def world(monkeypatch):
    """A clock and a server whose figures I choose: `cpu` and `disk` in %, memory in GB, the card in %."""
    w = {"t": 1000.0, "cpu": 10, "disk": 0, "own": 5, "mem": 4, "limit": 10, "gpu": None, "reads": 0, "ticks": [0, 0, 0], "secs": 0.0}

    def ticks():
        w["reads"] += 1
        return tuple(w["ticks"])
    monkeypatch.setattr(L.time, "monotonic", lambda: w["t"])
    monkeypatch.setattr(L, "server_ticks", ticks)
    monkeypatch.setattr(L, "own_seconds", lambda: w["secs"])
    monkeypatch.setattr(L.os, "cpu_count", lambda: 10)
    monkeypatch.setattr(L, "pages", lambda since: None)
    monkeypatch.setattr(memwatch, "rss_bytes", lambda: int(w["mem"] * 2**30))
    monkeypatch.setattr(memwatch, "soft_limit_bytes", lambda: w["limit"] and w["limit"] * 2**30)
    m = L.LoadMeter()
    m._smi = False

    def go(secs, waiting=0, **now):
        """The time passes, 3 s a look → the words shown."""
        w.update(now)
        out = []
        for _ in range(int(secs / 3)):
            w["t"] += 3
            w["ticks"] = [w["ticks"][0] + 3000, w["ticks"][1] + 30 * (100 - w["cpu"]), w["ticks"][2] + 30 * w["disk"]]
            w["secs"] += 3 * 10 * w["own"] / 100
            if w["gpu"] is not None:
                m.gpu = {"util": w["gpu"], "mem_mb": 2048, "total_mb": 8192}
            out.append((m.read(waiting) or {}).get("level"))
        return out
    w["go"], w["m"] = go, m
    return w


def test_what_it_reads(world):
    assert world["go"](6, cpu=50, disk=20, own=30, gpu=40)[0] is None        # a share of time takes two looks
    d = world["m"].read()
    assert (d["cpu"], d["cpu_own"], d["disk"]) == (50, 30, 20)
    assert (d["mem"], d["mem_gb"], d["mem_of"]) == (40, 4.0, 10.0) and (d["gpu"], d["gpu_gb"], d["gpu_of"]) == (40, 2.0, 8.0)
    assert d["level"] == "calm" and d["on"] == "cpu" and d["pct"] == 50


@pytest.mark.parametrize("now, level, on", [
    ({"cpu": 70}, "calm", "cpu"), ({"cpu": 80}, "busy", "cpu"), ({"cpu": 97}, "maxed", "cpu"),
    ({"mem": 8.5}, "busy", "mem"), ({"mem": 9.5}, "maxed", "mem"),
    ({"gpu": 100}, "busy", "gpu"), ({"gpu": 100, "cpu": 75}, "busy", "gpu"),      # the card alone never makes it Maxed
    ({"gpu": 100, "cpu": 95}, "maxed", "cpu"), ({"waiting": 3}, "maxed", "pages"),
])
def test_the_word_and_what_is_to_blame(world, now, level, on):
    assert world["go"](30, **now)[-1] == level
    assert world["m"].last["on"] == on


def test_a_late_event_loop_means_pages_wait(world):
    world["go"](30)
    for _ in range(4):
        world["m"].late(2.4), world["m"].late(.1)
        out = world["go"](3)
    d = world["m"].last
    assert d["late"] == 2.4 and d["on"] == "pages" and out != ["maxed"]        # not held for long enough yet
    world["m"].late(2.4)
    assert world["go"](3) == ["maxed"]


def test_it_goes_up_after_ten_seconds_and_down_after_twenty(world):
    go = world["go"]
    assert set(go(30)[1:]) == {"calm"}
    assert go(12, waiting=1) == ["calm"] * 4 and go(3, waiting=1) == ["maxed"]
    down = go(30)
    assert down.index("calm") in (6, 7) and set(down[:6]) == {"maxed"}
    assert set(go(9, waiting=1) + go(30)) == {"calm"}                           # a short burst doesn't show


def test_it_settles_where_it_stayed():
    lv = L.Level()
    lv.step(0, 0)
    assert [lv.step(r, t) for r, t in ((2, 3), (1, 6), (2, 9), (2, 13))] == [0, 0, 0, 1]      # over Busy the whole time, not over Maxed
    assert [lv.step(r, t) for r, t in ((2, 16), (2, 19), (1, 22), (0, 25), (0, 41), (0, 42), (0, 45))] == [1, 2, 2, 2, 2, 1, 0]      # no stop on the way down


def test_what_a_server_cannot_tell_is_left_out(world, monkeypatch):
    monkeypatch.setattr(L, "server_ticks", lambda: None)
    world["go"](9, limit=None)
    d = world["m"].last
    assert not {"cpu", "disk", "mem", "mem_of", "gpu"} & set(d) and d["cpu_own"] == 5 and d["mem_gb"] == 4.0
    assert d["level"] == "calm" and d["on"] is None
    monkeypatch.undo()
    monkeypatch.setattr(L, "_read", lambda p: None)
    assert L.server_ticks() is None and L.own_seconds() > 0


def test_every_tab_shares_a_reading_and_none_open_means_none(world):
    m = world["m"]
    world["go"](9)
    n, d = world["reads"], m.read()
    for _ in range(20):
        assert m.read() is d
    assert world["reads"] == n and not [t for t in threading.enumerate() if t.name.startswith("peaks-load")]
    world["t"] += 600                                                           # nobody looked for a while: it starts over
    assert m.read() is None and not m.history


def test_the_card_is_asked_on_the_side_and_not_often(world, monkeypatch):
    m, asked, gate = world["m"], [], threading.Event()
    m._smi = None
    monkeypatch.setattr(L.shutil, "which", lambda x: "/usr/bin/" + x)
    monkeypatch.setattr(floor, "gpu_load", lambda: asked.append(1) or gate.wait(5) and {"util": 55, "mem_mb": 1024})
    assert world["go"](30)[-1] == "calm" and len(asked) == 1 and "gpu" not in m.last        # it doesn't answer: nothing waits
    gate.set()
    for t in threading.enumerate():
        if t.name == "peaks-load-gpu":
            t.join()
    world["go"](3)
    assert m.last["gpu"] == 55 and "gpu_of" not in m.last


def test_page_times(monkeypatch):
    now = time.time()
    monkeypatch.setattr(forensics, "_timings", {"GET /a": [(now - 90, 9.0, 0)] + [(now - i, .1, 0) for i in range(19, 0, -1)], "GET /b": [(now, 2.0, 0)]})
    assert L.pages(now - 60) == {"n": 20, "mid_ms": 100, "slow_ms": 2000}
    assert L.pages(now + 5) is None


def test_the_card_says_how_much_memory_it_has(monkeypatch):
    for said, want in (("37, 2048, 24576\n", {"util": 37, "mem_mb": 2048, "total_mb": 24576}), ("37, 2048\n", {"util": 37, "mem_mb": 2048})):
        monkeypatch.setitem(floor._GPU, "at", 0)
        monkeypatch.setattr(floor.shutil, "which", lambda x: x)
        monkeypatch.setattr(floor.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": said})())
        assert floor.gpu_load() == want


def test_the_page_and_the_stream(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from test_snappy import _client

    c, app = _client(tmp_path, monkeypatch, lambda: {"n": 1})
    svc = app.state.service
    files = lambda: {p: p.stat().st_mtime_ns for p in svc._state_dir().rglob("*") if p.is_file() and p.suffix != ".log"}  # noqa: E731
    before, ver = files(), svc.__dict__.get("_data_version", 0)
    monkeypatch.setattr(L, "METER", L.LoadMeter())
    monkeypatch.setattr(L, "EVERY", 0.05)
    assert c.get("/api/perf/load").json() == {"now": None, "history": []}
    time.sleep(.2)
    d = c.get("/api/perf/load").json()
    assert d["now"]["level"] in L.LEVELS and len(d["history"]) == 1 and "cpu_own" in d["now"]
    assert files() == before and svc.__dict__.get("_data_version", 0) == ver
