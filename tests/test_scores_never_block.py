"""A page never waits for a library-wide taste pass: a scene's moments answer at
once (spread evenly until the scores are ready); after new embeds only the new
scenes are scored, and the result equals a full pass."""

import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")

from test_ingest import stash, svc  # noqa: E402,F401


def _idx(sids, F=40, D=8, seed=0):
    from peaks.search import SearchIndex

    rng = np.random.default_rng(seed)
    idx = SearchIndex(None, "m")
    blocks = {s: rng.standard_normal((F, D)).astype(np.float32) for s in sids}
    m = np.concatenate([blocks[s] for s in sids])
    idx.matrix = m / np.linalg.norm(m, axis=1, keepdims=True)
    idx.times = np.tile(np.arange(F, dtype=np.float32) * 2.0, len(sids))
    idx.keys = [f"k{s}" for s in sids for _ in range(F)]
    idx.scene_ids = [s for s in sids for _ in range(F)]
    idx._key_rows = {f"k{s}": (i * F, (i + 1) * F) for i, s in enumerate(sids)}
    idx.key_meta = {f"k{s}": {"scene_id": s} for s in sids}
    return idx, blocks


class _Clf:
    context = 0

    def __init__(self):
        self.rows = 0

    def predict_proba(self, X):
        self.rows += len(X)
        return 1 / (1 + np.exp(-4 * X[:, 0]))


def _world(svc, monkeypatch, idx):
    box = {"idx": idx}
    model = svc._model_name()
    svc._index = {model: idx}
    monkeypatch.setattr(type(svc), "index", lambda self, m=None, **k: box["idx"])
    monkeypatch.setattr(type(svc), "index_if_loaded", lambda self, m=None: box["idx"])
    clf = _Clf()
    monkeypatch.setattr(type(svc), "_taste_model", lambda self, p, m: clf)
    monkeypatch.setattr(type(svc), "_model_sig", lambda self, p, m: "sig1")
    return box, clf, model


def test_a_scenes_moments_never_wait_for_the_library_pass(svc, monkeypatch):
    idx, _ = _idx([str(i) for i in range(6)])
    _, _, model = _world(svc, monkeypatch, idx)
    monkeypatch.setattr(type(svc), "_refresh_scores_bg", lambda self, m, p: None)
    lock = svc.__dict__.setdefault("_score_lock", threading.Lock())
    lock.acquire()                                                  # a full pass holds it
    try:
        t0 = time.monotonic()
        picks = svc.scene_picks("2")
        assert time.monotonic() - t0 < 0.5
        assert len(picks) >= 2 and all(p["score"] is None for p in picks)   # spread, not ranked yet
    finally:
        lock.release()


def test_with_scores_ready_the_moments_are_the_taste_picks(svc, monkeypatch):
    idx, _ = _idx([str(i) for i in range(6)])
    _, _, model = _world(svc, monkeypatch, idx)
    scores = np.zeros(idx.size, np.float32)
    a, b = idx._key_rows["k2"]
    scores[a + 30] = 0.9
    prof = svc.cfg.markers.tag_name
    svc._board_score_cache[(model, prof)] = (scores, "classifier")
    svc._score_meta = {(model, prof): {"model_sig": "sig1", "rows_sig": svc._rows_sig(idx),
                                       "key_rows": dict(idx._key_rows), "stale": False}}
    assert svc.scene_picks("2")[0]["t"] == 60.0


def test_after_new_embeds_only_the_new_scenes_are_scored(svc, monkeypatch):
    old_sids = [str(i) for i in range(50)]
    idx0, blocks = _idx(old_sids)
    box, clf, model = _world(svc, monkeypatch, idx0)
    prof = svc.cfg.markers.tag_name
    ckey = (model, prof)
    svc._compute_taste_scores(model, prof, ckey)                   # the full pass, once
    assert clf.rows == idx0.size
    # two scenes land in the middle: every later scene's rows move
    new_sids = old_sids[:20] + ["n1", "n2"] + old_sids[20:]
    idx1, _ = _idx(new_sids, seed=0)
    for s in old_sids:                                              # the old scenes' frames are unchanged
        a, b = idx1._key_rows[f"k{s}"]
        idx1.matrix[a:b] = blocks[s] / np.linalg.norm(blocks[s], axis=1, keepdims=True)
    box["idx"] = idx1
    svc._index = {model: idx1}
    monkeypatch.setattr(type(svc), "_refresh_scores_bg", lambda self, m, p: None)
    scores, _ = svc._taste_scores(model, prof)                      # carried over, the new two at 0
    assert scores.shape[0] == idx1.size
    clf.rows = 0
    assert svc._rescore_new_only(model, prof, ckey)
    assert clf.rows == 2 * 40                                       # only the new scenes were scored
    full = _Clf().predict_proba(idx1.rows(0, idx1.size))
    assert np.allclose(svc._board_score_cache[ckey][0], full, atol=1e-6)   # = a full pass
    assert svc._score_meta[ckey]["stale"] is False


def test_a_new_taste_model_still_gets_the_full_pass(svc, monkeypatch):
    idx0, _ = _idx([str(i) for i in range(10)])
    box, clf, model = _world(svc, monkeypatch, idx0)
    prof = svc.cfg.markers.tag_name
    ckey = (model, prof)
    svc._compute_taste_scores(model, prof, ckey)
    svc._score_meta[ckey] = {**svc._score_meta[ckey], "stale": True, "missing": set()}
    monkeypatch.setattr(type(svc), "_model_sig", lambda self, p, m: "sig2")   # retrained
    assert not svc._rescore_new_only(model, prof, ckey)
