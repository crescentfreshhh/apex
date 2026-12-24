"""The cores, shared (peaks.cores): in order, bounded, pages first, and the same answers however many."""

import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from peaks import cores  # noqa: E402


@pytest.fixture
def six(monkeypatch):
    monkeypatch.setenv("PEAKS_CORES", "6")


def test_leaves_two_free_and_can_be_set(monkeypatch):
    monkeypatch.delenv("PEAKS_CORES", raising=False)
    monkeypatch.setattr(cores, "allowed", lambda: 20)
    assert cores.count() == 18
    monkeypatch.setattr(cores, "allowed", lambda: 2)
    assert cores.count() == 1
    monkeypatch.setenv("PEAKS_CORES", "5")
    assert cores.count() == 5
    monkeypatch.setenv("PEAKS_CORES", "many")
    assert cores.count() == 1


def test_in_order_and_never_far_ahead(six):
    asked, back, far = [0], [0], [0]

    def items():
        for i in range(200):
            asked[0] += 1
            far[0] = max(far[0], asked[0] - back[0])
            yield i

    def slow(i):
        time.sleep(0.001 * (i % 5))
        return i * i
    out = []
    for x in cores.each(slow, items()):
        out.append(x)
        back[0] += 1
    assert out == [i * i for i in range(200)] and far[0] <= 9
    assert list(cores.each(slow, [])) == []


def test_a_failure_comes_back_and_stopping_drops_the_rest(six):
    ran = []

    def f(i):
        ran.append(i)
        time.sleep(0.005)
        if i == 7:
            raise ValueError("seven")
        return i
    with pytest.raises(ValueError, match="seven"):
        list(cores.each(f, range(1000)))
    assert len(ran) < 30
    ran.clear()
    for x in cores.each(f, range(100, 1100)):
        if x == 103:
            break
    n = len(ran)
    time.sleep(0.05)
    assert len(ran) == n < 30                          # nothing still running behind it


def test_work_inside_a_block_doesnt_wait_for_itself(six):
    got = list(cores.each(lambda i: sum(cores.each(lambda j: i * j, range(20))), range(50)))
    assert got == [190 * i for i in range(50)]


def test_a_page_goes_ahead_of_a_job(monkeypatch):
    monkeypatch.setenv("PEAKS_CORES", "3")
    done, go = [], threading.Event()

    def job():
        for _ in cores.each(lambda i: (go.set(), time.sleep(0.02), done.append("job")), range(60)):
            pass
    t = threading.Thread(target=job, name="job-x-1")
    t.start()
    go.wait(5)
    for _ in cores.each(lambda i: done.append("page"), range(5)):
        pass
    assert done.count("job") < 15
    t.join()
    assert done.count("job") == 60


def test_jobs_keep_to_half_while_you_watch(monkeypatch, six):
    from peaks import sampling

    def most(name):
        now, peak, lk = [0], [0], threading.Lock()

        def f(_):
            with lk:
                now[0] += 1
                peak[0] = max(peak[0], now[0])
            time.sleep(0.004)
            with lk:
                now[0] -= 1
        t = threading.Thread(target=lambda: list(cores.each(f, range(80))), name=name)
        t.start()
        t.join()
        return peak[0]
    monkeypatch.setattr(sampling, "_watching", lambda: True)
    assert most("job-x-1") <= 5 < most("AnyIO worker thread")
    monkeypatch.setattr(sampling, "_watching", lambda: False)
    assert most("job-x-1") == 6


@pytest.mark.parametrize("bf16", [True, False])
def test_searches_are_the_same_on_one_core_and_on_many(monkeypatch, bf16):
    from peaks.search import SearchIndex, _f32_to_bf16
    from peaks.sketch import Sketch

    r = np.random.default_rng(3)
    S, F, D = 500, 60, 64
    m = r.standard_normal((S * F, D), dtype=np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    x = SearchIndex(None, "m")
    x.matrix, x._bf16 = (_f32_to_bf16(m), True) if bf16 else (m, False)
    x.times = np.tile(np.arange(F, dtype=np.float32), S)
    x.keys, x.scene_ids = [f"k{i}" for i in range(S) for _ in range(F)], [str(i) for i in range(S) for _ in range(F)]
    x._key_rows, x.key_meta = {f"k{i}": (i * F, i * F + F) for i in range(S)}, {f"k{i}": {"scene_id": str(i)} for i in range(S)}
    q = m[77]

    def run(n):
        monkeypatch.setenv("PEAKS_CORES", str(n))
        sk = Sketch.build(x, "s")
        return x.dot(q), x.dot(m[:3].T), sk.vecs, sk.scale, [h.key for h in x.search(q, top_k=30)], sk.best_per_scene(x, q, [str(i) for i in range(S)])
    one = run(1)
    for n in (4, 18):
        for a, b in zip(one, run(n)):
            assert np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b


def test_batches_are_checked_against_concepts_with_each_scene_file_read_once(monkeypatch, tmp_path, six):
    from peaks.cache import EmbeddingCache
    from peaks.config import Config
    from peaks.web import service as M

    r, S, F, D = np.random.default_rng(5), 30, 20, 16
    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "c"), str(tmp_path / "m")
    svc, cache = M.Service(cfg), EmbeddingCache(str(tmp_path / "c"))
    shape = r.standard_normal((S * F, D)).astype(np.float32)
    text = r.standard_normal((S, F, D)).astype(np.float32)
    for i in range(S - 2):                              # two scenes the text-search model hasn't looked at
        cache.save(f"k{i}", "clip", np.arange(F, dtype=np.float32) * 2, text[i])
    from peaks.search import SearchIndex
    x = SearchIndex(None, "m")
    x.matrix, x._bf16, x.times = shape, False, np.tile(np.arange(F, dtype=np.float32) * 2, S)
    x.keys, x.scene_ids = [f"k{i}" for i in range(S) for _ in range(F)], [str(i) for i in range(S) for _ in range(F)]
    x._key_rows, x.key_meta = {f"k{i}": (i * F, i * F + F) for i in range(S)}, {f"k{i}": {"scene_id": str(i)} for i in range(S)}
    svc._index = {svc._model_name(): x}
    w = r.standard_normal((4, D)).astype(np.float32)
    more = {"a": {"ws": w[0], "wd": w[1], "b": 0.0}, "b": {"ws": w[2], "wd": w[3], "b": 0.5}}
    monkeypatch.setattr(svc, "_cx_clip_name", lambda: "clip")
    monkeypatch.setattr(svc, "_cx_probe", lambda slug: (w[0], 0.1))
    monkeypatch.setattr(svc, "_cx_more", more.get)
    monkeypatch.setattr(svc, "trained_concepts", lambda vr=None: [("a", "A"), ("plain", "Plain"), ("b", "B")])
    found = lambda: [{"items": [[f"k{i}", float(2 * r2.integers(F)), str(i)] for i in r2.integers(S, size=10)], "why": None, "names": []} for _ in range(60)]
    r2 = np.random.default_rng(6)
    mine = found()
    want = []                                           # one picture at a time, as it was
    for f in mine:
        at = [(k, t) for k, t, _ in f["items"][:8]]
        want.append(next((nm for slug, nm in svc.trained_concepts() if (svc._cx_says(slug, at) > 0.5).mean() >= M.ConceptGroupsMixin._cg_covered.__globals__["COVERED"]), None))
    svc._cx_vecs = {}
    read, real = [], EmbeddingCache.load_near
    monkeypatch.setattr(EmbeddingCache, "load_near", lambda self, key, m, at: (read.append(key), real(self, key, m, at))[1])
    svc._cg_covered(mine, False)
    assert [f["names"][0] if f.get("covered") else None for f in mine] == want and any(want) and None in want
    assert len(read) == len(set(read)) <= S
    svc._cx_vecs, r2 = {}, np.random.default_rng(6)
    read.clear()
    svc._cg_covered(found(), False, stopped=lambda: True)
    assert len(read) <= 9


def test_one_frame_is_read_without_its_whole_scene(tmp_path):
    from peaks.cache import EmbeddingCache

    r, at = np.random.default_rng(1), [0.0, 9.1, 500.0, 9.1]
    for dtype in ("float16", "float32"):
        c = EmbeddingCache(str(tmp_path / dtype), dtype)
        p = c.save("k", "m", np.arange(40) * 2.0, r.standard_normal((40, 24)), {"scene_id": "1"})
        times, vecs, _ = c.load("k", "m")
        j = [0, 5, 39, 5]
        for squeezed in (False, True):                  # (a packed file is read whole)
            if squeezed:
                with np.load(p) as f:
                    np.savez_compressed(p, **{k: f[k] for k in f.files})
            t, v = c.load_near("k", "m", at)
            assert np.array_equal(t, times[j]) and np.array_equal(v, vecs[j]) and v.dtype == np.float32
        c.save("none", "m", np.zeros(0), np.zeros((0, 24)))
        assert len(c.load_near("none", "m", at)[0]) == 0
    with pytest.raises(FileNotFoundError):
        c.load_near("gone", "m", at)
