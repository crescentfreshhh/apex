"""An embed lets go of a scene at once when you stop it, or reject or delete the scene: not once it's read through."""

import stat
import threading
import time

import numpy as np
import pytest

from peaks import sampling
from peaks.cache import EmbeddingCache
from peaks.models import Scene
from peaks.pipeline import embed_library
from peaks.sampling import FrameSampler, SamplerAborted
from test_reject_skip import _emb, svc  # noqa: F401


def _forever(path, interval, resize_short, crop, out_path, *a):
    """A decoder that has a long file to get through (short ones are done at once)."""
    if "long" in path:
        time.sleep(120)
    np.savez(open(out_path, "wb"), times=np.arange(2.0), frames=np.zeros((2, crop, crop, 3), np.uint8))


@pytest.fixture
def slow(tmp_path, monkeypatch):
    """Both ways to read a file, with one that takes two minutes."""
    monkeypatch.setattr(sampling, "_sparse_extract_worker", _forever)
    ff = tmp_path / "ffmpeg"
    ff.write_text("#!/bin/sh\nexec sleep 120\n")
    ff.chmod(ff.stat().st_mode | stat.S_IEXEC)
    pytest.importorskip("av")
    return lambda mode: FrameSampler(interval_seconds=2.0, mode=mode, hwaccel="", pipeline="raw", ffmpeg=str(ff), scene_timeout=100)


def _scene(id_, d="/m"):
    return Scene.from_dict({"id": id_, "title": "", "scene_markers": [],
                            "files": [{"path": f"{d}/{id_}.mp4", "fingerprints": [{"type": "oshash", "value": f"k{id_}"}]}]})


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("mode", ["sparse", "interval"])
@pytest.mark.parametrize("how", ["stop", "skip", "gone"])
def test_a_long_read_ends_at_once(tmp_path, slow, mode, workers, how):
    on, log, fails = {}, [], []

    class Fails:
        def record(self, *a, **k): fails.append(a)
        def resolve(self, *a): pass
    started = threading.Event()

    def flip():
        started.wait(20)
        time.sleep(.3)
        on["at"] = time.monotonic()
    threading.Thread(target=flip, daemon=True).start()
    ids = [f"long{i}" for i in range(8)]
    out = embed_library([_scene(i) for i in ids], slow(mode), _emb(), EmbeddingCache(tmp_path / "c"), workers=workers, total=8, log=log.append,
                        failure_log=Fails(), on_scene=lambda what, sc: started.set(),
                        should_stop=(lambda: "at" in on) if how == "stop" else (lambda: False),
                        should_skip=(lambda sc: how if "at" in on else None) if how != "stop" else None)
    assert time.monotonic() - on["at"] < 5 and not fails and out["embedded"] == out["failed"] == 0        # (it was 100 s for each three)
    if how == "stop":
        assert any("stop" in x for x in log) or workers == 3
    else:
        assert out["skipped_rejected"] == 8 and sum(x.endswith({"skip": "rejected", "gone": "deleted"}[how]) for x in log) == 8


def test_only_that_one_goes_and_the_rest_are_done(tmp_path, slow):
    t0, cache = time.monotonic(), EmbeddingCache(tmp_path / "c")
    out = embed_library([_scene(i) for i in ("a", "long", "b", "c")], slow("sparse"), _emb(), cache, workers=2, log=lambda *_: None,
                        should_skip=lambda sc: "skip" if sc.id == "long" and time.monotonic() - t0 > 2 else None)
    assert (out["embedded"], out["skipped_rejected"]) == (3, 1) and time.monotonic() - t0 < 30
    assert [cache.has(f"k{i}", "fake") for i in ("a", "long", "b", "c")] == [True, False, True, True]


def test_waiting_for_its_turn_ends_too(slow, monkeypatch):
    """While you're watching, one decoder at a time: the ones in the queue let go as well."""
    monkeypatch.setattr(sampling, "_watching", lambda: True)
    monkeypatch.setattr(sampling, "_decoders_alive", lambda: 1)
    s, t0 = slow("sparse"), time.monotonic()
    s.should_abort = lambda path: time.monotonic() - t0 > .5
    with pytest.raises(SamplerAborted):
        list(s.iter_frames_raw("/m/a.mp4", resize_short=16, crop=16))
    assert time.monotonic() - t0 < 5


def test_what_still_needs_embedding(svc, tmp_path):  # noqa: F811
    d = tmp_path / "vids"
    d.mkdir()
    (d / "1.mp4").write_bytes(b"x")
    assert svc._skip_rejected(_scene("1", str(d))) is None
    assert svc._skip_rejected(_scene("2", str(d))) == "gone"                   # its folder is there and it isn't
    assert svc._skip_rejected(_scene("2", str(tmp_path / "unmounted"))) is None        # a missing disk says nothing
    svc._drop_local([{"scene_id": "1", "path": str(d / "1.mp4"), "fingerprint": "k1"}])
    assert svc._skip_rejected(_scene("1", str(d))) == "gone" and svc._skip_rejected("1") == "gone"
    svc.set_scene_hidden("3", True)                                            # rejected before a restart
    assert svc._skip_rejected("3") is None and svc._skip_new("3") == "skip"
    svc.grade_scene("4", "reject")
    assert svc._skip_new("4") == "wait"                                        # (still undoable)


def test_every_embed_asks_and_counts_down(svc, tmp_path, monkeypatch):  # noqa: F811
    import peaks.pipeline as pl
    from peaks.web.jobs import Job

    seen = {}

    def lib(scenes, *a, should_skip=None, log=print, **k):
        seen["ask"] = should_skip
        for sc in scenes:
            log(f"  - scene {sc.id} skipped: rejected")
        return {"embedded": 0, "skipped": 0, "failed": 0, "frames": 0, "skipped_rejected": 2}
    monkeypatch.setattr(pl, "embed_library", lib)
    monkeypatch.setattr(svc, "scenes", lambda: [_scene("1"), _scene("2"), _scene("3")][:2])
    monkeypatch.setattr(svc, "_embedder", lambda model=None: _emb())
    j = Job(id="e", kind="embed")
    svc.run_embed(j)
    assert seen["ask"] == svc._skip_rejected and j.progress["total"] == 0 and j.progress["done"] == 0


def test_retrying_the_failed_ones_stops_too_and_blames_nobody(svc, tmp_path, slow, monkeypatch):  # noqa: F811
    from peaks.failures import failure_log_for
    from peaks.web.jobs import Job

    (tmp_path / "long1.mp4").write_bytes(b"x")
    flog = failure_log_for(svc.cfg)
    flog.record("klong1", "1", str(tmp_path / "long1.mp4"), error="as it was", mode="sparse", model="fake")
    before = flog.entries()
    monkeypatch.setattr(svc, "_embedder", lambda model=None: _emb())
    monkeypatch.setattr(svc.client(), "existing_scene_ids", lambda ids: set(ids), raising=False)
    j = Job(id="f", kind="fix")
    threading.Timer(1.5, j.request_cancel).start()
    t0 = time.monotonic()
    out = svc.run_fix(j)
    assert 1 < time.monotonic() - t0 < 8 and out["fixed"] == out["failed"] == 0 and flog.entries() == before
