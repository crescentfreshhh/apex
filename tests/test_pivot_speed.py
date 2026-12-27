"""Megaboard pivots: clip lengths worked out once per scene (same answers as one
at a time), a "more like this" that sends only the best it can play while still
counting every match, and an actress spread that covers all her scenes."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from peaks.search import SearchIndex, _f32_to_bf16  # noqa: E402


def _index(bf16: bool) -> SearchIndex:
    rng = np.random.default_rng(3)
    S, F, D = 12, 120, 32
    base = rng.standard_normal((S, D)).astype(np.float32)
    noise = np.repeat(rng.uniform(0.2, 2.0, (S * F // 10, 1)), 10, axis=0).astype(np.float32)
    m = np.repeat(base, F, axis=0) + rng.standard_normal((S * F, D)).astype(np.float32) * noise
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    idx = SearchIndex(None, "m")
    idx.matrix, idx._bf16 = (_f32_to_bf16(m) if bf16 else m), bf16
    idx.times = np.tile(np.arange(F, dtype=np.float32) * 2.0, S)
    idx.keys = [f"k{i}" for i in range(S) for _ in range(F)]
    idx.scene_ids = [str(i) for i in range(S) for _ in range(F)]
    idx._key_rows = {f"k{i}": (i * F, (i + 1) * F) for i in range(S)}
    return idx


@pytest.mark.parametrize("bf16", [False, True])
def test_clip_lengths_in_one_go_match_one_at_a_time(bf16):
    idx = _index(bf16)
    rng = np.random.default_rng(4)
    pairs = [(f"k{rng.integers(12)}", float(rng.uniform(-4, 250))) for _ in range(400)] + [("gone", 7.0)]
    for sim, mx in ((0.5, 30.0), (0.3, 0.0), (0.0, 30.0), (0.8, 60.0)):
        one = [idx.clip_span(k, t, similarity=sim, max_dur=mx) for k, t in pairs]
        assert idx.clip_spans(pairs, similarity=sim, max_dur=mx) == one


def _svc(n):
    from peaks.search import Hit

    hits = [Hit(scene_id=str(i % 7), key=f"k{i % 7}", time=float(i), score=1 - i / n) for i in range(n)]
    svc = SimpleNamespace(
        _meta={"3": {"tags": ["Virtual Reality"]}},
        hidden_scene_ids=lambda: set(),
        _excluded_performers=lambda: set(),
        scene_meta=lambda ids: {},
        clip_spans=lambda pairs: [(t, t + 5) for _k, t in pairs],
        clip_span=lambda k, t: (t, t + 5),
        stream_url=lambda sid, start=None: f"/s/{sid}?start={start}",
        is_vr_meta=lambda m: "Virtual Reality" in (m or {}).get("tags", []),
    )
    return svc, hits


def test_more_like_this_sends_the_best_and_counts_all():
    from peaks.web.app import _search_payload

    svc, hits = _svc(5000)
    out = _search_payload(svc, hits, enrich=10, limit=2000)
    assert out["total"] == 5000 and len(out["items"]) == 2000
    assert [i["time"] for i in out["items"][:3]] == [0.0, 1.0, 2.0]          # the best, in order
    light = out["items"][10:]
    assert all(i["end"] - i["start"] == 5 for i in light)
    assert {i["vr"] for i in light if i["scene_id"] == "3"} == {True}         # players still know VR
    assert _search_payload(svc, hits, enrich=10)["items"].__len__() == 5000  # no limit: as before


def test_actress_spread_covers_every_scene(monkeypatch):
    from peaks.web.service import Service

    svc = Service.__new__(Service)
    scenes = [str(i) for i in range(80)]
    monkeypatch.setattr(svc, "_resolve_performer", lambda *a: ("p", "Her", scenes), raising=False)
    got = {}

    def moments(sids, per_scene=6, model=None):
        got["per_scene"] = per_scene
        return [SimpleNamespace(scene_id=s) for s in sids for _ in range(per_scene)]
    monkeypatch.setattr(svc, "_moments_for_scenes", moments, raising=False)
    r = svc.performer_best(scene_id="1", count=2000, per_scene=100, spread=True)
    assert got["per_scene"] == 25                                             # 2000 / 80 scenes
    assert {h.scene_id for h in r["hits"]} == set(scenes)
