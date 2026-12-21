"""When Peaks stops answering — the event loop stuck, or every worker busy too long —
the watchdog writes down where every thread is, for the Speed panel."""

import threading
import time

from peaks.web import forensics


class _Lim:
    def __init__(self, busy, of):
        self.borrowed_tokens, self.total_tokens = busy, of


def test_a_stuck_loop_leaves_a_report(tmp_path, monkeypatch):
    monkeypatch.setitem(forensics._state, "path", tmp_path / "crash.log")
    monkeypatch.setitem(forensics._state, "fh", None)
    forensics._hang.update(beat=time.monotonic() - 30, limiter=None, full_since=None, last_dump=-1e9)
    stop = threading.Event()
    th = threading.Thread(target=lambda: stop.wait(5), name="peaks-stuck-somewhere")
    th.start()
    try:
        name = forensics.check_hang()
        assert name and name.startswith("hang-")
        text = (tmp_path / "hangs" / name).read_text()
        assert "event loop hasn't moved" in text and "peaks-stuck-somewhere" in text and "stop.wait" in text
        assert forensics.check_hang() is None                         # one report per incident window
        assert forensics.hang_reports()[0]["name"] == name
    finally:
        stop.set(); th.join()


def test_a_pool_busy_too_long_leaves_a_report(tmp_path, monkeypatch):
    monkeypatch.setitem(forensics._state, "path", tmp_path / "crash.log")
    monkeypatch.setitem(forensics._state, "fh", None)
    now = time.monotonic()
    forensics._hang.update(beat=now, limiter=_Lim(80, 80), full_since=None, last_dump=-1e9)
    assert forensics.check_hang(now) is None                          # just got full
    forensics._hang["beat"] = now + 25                                # the loop is fine…
    name = forensics.check_hang(now + 25)                             # …but the pool's been full 25 s
    assert name and "every request worker" in (tmp_path / "hangs" / name).read_text()
    forensics._hang.update(limiter=_Lim(3, 80), full_since=None, last_dump=-1e9, beat=time.monotonic())
    assert forensics.check_hang() is None                             # healthy: nothing written


def test_a_slow_log_write_never_holds_up_a_request(monkeypatch):
    gate = threading.Event()

    class Stuck:
        def write(self, s):
            gate.wait(5)                                   # the disk / docker log pipe stalls

        def flush(self):
            pass
    monkeypatch.setitem(forensics._state, "fh", Stuck())
    monkeypatch.setattr(forensics.sys, "stderr", Stuck())
    try:
        t0 = time.monotonic()
        for _ in range(20):
            forensics.note_duration("GET", "/api/scene/1/picks", 5.0)   # each one "slow"
        forensics.perf_summary()
        assert time.monotonic() - t0 < 0.5
    finally:
        gate.set()
