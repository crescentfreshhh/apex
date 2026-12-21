"""Pictures never hold the page up: covers are kept small on the SSD and a slow one
answers "not yet" quickly; a missing performer photo is built in the background;
a stalled single-frame decode gives up."""

import os
import sys
import time
from io import BytesIO

import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")

from test_ingest import stash, svc  # noqa: E402,F401


def _jpeg(w=1920, h=1080):
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (w, h), (200, 50, 50)).save(buf, format="JPEG")
    return buf.getvalue()


def test_a_cover_is_fetched_once_kept_small_then_served_from_disk(svc, stash):
    from PIL import Image

    calls = []
    stash.scene_screenshot = lambda sid: calls.append(sid) or (_jpeg(), "image/jpeg")
    data, ctype = svc.scene_cover_small("1", 480)
    assert Image.open(BytesIO(data)).size[0] == 480 and ctype == "image/jpeg"
    assert svc.scene_cover_small("1", 480)[0] == data and calls == ["1"]           # the second from disk
    stash.scene_screenshot = lambda sid: None                                       # Stash down later:
    assert svc.scene_cover_small("1", 480)[0] == data                               # the kept copy still


def test_a_slow_cover_answers_not_yet_and_arrives_on_the_next_ask(svc, stash, monkeypatch):
    from test_ingest import _api

    def slow(sid):
        time.sleep(2.6)
        return _jpeg(), "image/jpeg"
    stash.scene_screenshot = slow
    c = _api(svc, monkeypatch)
    t0 = time.monotonic()
    r = c.get("/api/scene/1/cover")
    assert r.status_code == 503 and time.monotonic() - t0 < 2.5 and r.headers["retry-after"] == "3"
    time.sleep(1.0)                                                                  # it kept coming in behind
    t0 = time.monotonic()
    r = c.get("/api/scene/1/cover")
    assert r.status_code == 200 and time.monotonic() - t0 < 0.5


def test_a_missing_performer_photo_answers_at_once_and_is_built_behind(svc, monkeypatch):
    built = []

    def build(self, pid, only_face=False):
        time.sleep(0.3)
        p = self._photo_path(pid)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"jpeg")
        built.append(pid)
        return True
    monkeypatch.setattr(type(svc), "_build_performer_photo", build)
    t0 = time.monotonic()
    assert svc.performer_photo_nowait("p1") is None and time.monotonic() - t0 < 0.2
    for _ in range(100):
        if built:
            break
        time.sleep(0.02)
    assert svc.performer_photo_nowait("p1") == b"jpeg" and built == ["p1"]


def test_a_stalled_frame_decode_gives_up(monkeypatch, tmp_path):
    from peaks import sampling

    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\nsleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setattr(sampling, "GRAB_TIMEOUT", 0.5)
    s = sampling.FrameSampler(hwaccel=None)
    s.ffmpeg = str(fake)
    t0 = time.monotonic()
    with pytest.raises(sampling.SamplerError, match="gave up"):
        s.grab_frame(str(tmp_path / "x.mp4"), 1.0)
    assert time.monotonic() - t0 < 3
