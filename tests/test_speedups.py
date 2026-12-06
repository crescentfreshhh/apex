"""Pages that used to wait on whole-library work: snapshots served while they
refresh, embed status counted from the kept scene list, orphan scene means
topped up instead of rebuilt, and a settings save that keeps the catalogue."""

import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

pytest.importorskip("fastapi")

from test_ingest import stash, svc  # noqa: E402,F401


def test_a_write_doesnt_make_statistics_wait(svc, stash, monkeypatch):
    from test_ingest import _api

    calls = []
    def slow():                                                          # whole-library figures take a while
        time.sleep(1.0)
        calls.append(1)
        return {"n": len(calls)}
    monkeypatch.setattr(svc, "statistics", slow, raising=False)
    c = _api(svc, monkeypatch)
    assert c.get("/api/statistics").json() == {"n": 1}
    c.post("/api/headset", json={"verdicts": False})                     # any write
    r = c.get("/api/statistics").json()
    assert r == {"n": 1, "_updating": True}                              # the last figures, at once
    for _ in range(200):
        if len(calls) == 2:
            break
        time.sleep(0.02)
    time.sleep(0.05)
    assert c.get("/api/statistics").json() == {"n": 2}                   # fresh ones once they land


def test_embed_status_counts_the_kept_scene_list_not_stash(svc, stash):
    svc._catalogue_all(refresh=True)
    asked = []
    real = stash.iter_scenes
    stash.iter_scenes = lambda *a, **k: (asked.append(1), real(*a, **k))[1]
    svc.__dict__.pop("_scope_count_cache", None)
    es = svc.embed_status()
    assert es["total"] == len(svc._cat_cache[1]) and asked == []


class _Idx:
    def __init__(self, blocks, gen):
        self.gen, self._key_rows, self.key_meta, self.read = gen, {}, {}, []
        rows, at = [], 0
        for key, (sid, m) in blocks.items():
            self._key_rows[key] = (at, at + len(m))
            self.key_meta[key] = {"scene_id": sid}
            rows.append(m)
            at += len(m)
        self.m = np.vstack(rows).astype(np.float32)

    def rows(self, a, b):
        self.read.append((a, b))
        return self.m[a:b]


def test_scene_means_are_topped_up_not_rebuilt(svc, monkeypatch):
    rng = np.random.default_rng(0)
    blocks = {f"k{i}": (str(i), rng.normal(size=(5, 8))) for i in range(50)}
    idx = _Idx(blocks, gen=1)
    monkeypatch.setattr(svc, "index", lambda model=None: idx, raising=False)
    first = svc._scene_means()
    assert len(first) == 50 and len(idx.read) == 50
    blocks["k99"] = ("99", rng.normal(size=(4, 8)))                      # one new scene; the index is rebuilt
    idx2 = _Idx(blocks, gen=2)
    monkeypatch.setattr(svc, "index", lambda model=None: idx2, raising=False)
    second = svc._scene_means()
    assert len(second) == 51 and len(idx2.read) == 1                     # only the new one read
    np.testing.assert_allclose(second["3"], first["3"])
    svc.__dict__.pop("_scene_means_keyed")                               # a restart: from the file
    svc.__dict__.pop("_scene_means_cache")
    idx3 = _Idx(blocks, gen=3)
    monkeypatch.setattr(svc, "index", lambda model=None: idx3, raising=False)
    assert len(svc._scene_means()) == 51 and idx3.read == []


def test_a_settings_save_keeps_the_catalogue(svc, stash):
    rows = svc._catalogue_all(refresh=True)
    sid = rows[0]["scene_id"]
    svc.save_headset(verdicts=True)
    assert svc._cat_cache is not None and len(svc._cat_cache[1]) == len(rows)
    assert next(r for r in svc._cat_cache[1] if r["scene_id"] == sid)["tier"] == rows[0]["tier"]


def test_feeds_say_which_scenes_are_vr(svc, stash):
    from types import SimpleNamespace

    from peaks.web.app import _hit_payload

    stash.s["1"]["path"] = "/data/#VR/x.mp4"
    svc._catalogue_all(refresh=True)
    h = SimpleNamespace(scene_id="1", key="k", time=5.0, score=0.5)
    svc.clip_span = lambda key, t: (t, t + 8)
    out = _hit_payload(svc, [h])
    assert out[0]["vr"] is True
