"""The slider's count: worked out in one go for all its notches, and the same as each notch by itself."""
import types

import numpy as np
import pytest

from peaks.web.cxcheckup import STRICT, shown
from peaks.web.service import Service

N, F = 40, 30


@pytest.fixture
def lib():
    r = np.random.default_rng(3)
    s = Service.__new__(Service)
    idx = types.SimpleNamespace(gen=1, size=N * F, times=np.tile(np.arange(F) * 2.0, N).astype(np.float32),
                                _key_rows={f"k{i}": (i * F, i * F + F) for i in range(N)})
    p = (1 / (1 + np.exp(-(r.normal(-1, 1, (N, 1)) + r.normal(0, 1.5, (N, F)))))).astype(np.float32).ravel()
    aside = np.sort(r.choice(np.flatnonzero(p > .6), 25, replace=False))
    return s, idx, p, aside


@pytest.mark.parametrize("secs", [0, 10])
def test_every_notch_counts_what_the_concept_would(lib, monkeypatch, secs):
    s, idx, p, aside = lib
    usable = np.ones(idx.size, bool)
    usable[5 * F:6 * F] = False
    for k, v in dict(_cx_slug_of=lambda x: x, _cx_probe=lambda x: 1, _hl_loaded=lambda m: idx, _model_name=lambda: "m", _rcp_probs=lambda x: p,
                     _cx_usable=lambda *a: usable, _cx_secs=lambda *a: secs, _cl_aside=lambda *a: [], _cl_rows=lambda *a: aside,
                     _cx_strict=lambda *a: 0).items():
        monkeypatch.setattr(s, k, v, raising=False)
    steps = s.concept_strict_look("a")["steps"]
    assert [x["v"] for x in steps] == list(range(-STRICT, STRICT + 1))
    alone = [len(s._cx_scenes_of(idx, s._cx_rows("a", idx, p, usable, v, secs, aside))) for v in range(-STRICT, STRICT + 1)]
    assert [x["scenes"] for x in steps] == alone and alone[0] > alone[-1]


@pytest.mark.parametrize("secs", [0, 10])
def test_the_order_scenes_come_in_doesnt_matter(lib, secs):
    s, idx, p, aside = lib
    rows = np.arange(idx.size)
    want = s._cx_counts(idx, rows, shown(p, 0), secs, aside)
    mixed = np.concatenate([np.arange(k * F, k * F + F) for k in np.random.default_rng(5).permutation(N)])
    assert 0 < want.sum() < (p > .5).sum()
    assert np.array_equal(s._cx_counts(idx, mixed, shown(p, 0)[mixed], secs, aside), want[mixed])
