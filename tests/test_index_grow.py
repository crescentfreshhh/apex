"""The search index's file grows in place (peaks.index_snapshot.grow): new scenes are added at its end, scenes that
are gone leave a gap that's skipped, and what comes out is what a build from the scenes' own files gives."""

import json
import os
import threading

import numpy as np
import pytest

import peaks.index_snapshot as snap
from peaks.cache import EmbeddingCache
from peaks.search import SearchIndex
from peaks.sketch import Sketch

M, DIM = "dinov2", 32


class Lib:
    def __init__(self, root):
        self.cache, self.r, self.t = EmbeddingCache(root / "cache"), np.random.default_rng(3), 10**18
        self.dir = snap.snap_dir(self.cache, M)

    def put(self, k, n=None):
        n = n or int(self.r.integers(20, 40))
        v = self.r.standard_normal((n, DIM)).astype(np.float32)
        self.cache.save(k, M, np.arange(n, dtype=np.float32) * 2, v / np.linalg.norm(v, axis=1, keepdims=True), meta={"scene_id": f"s{k}", "path": f"/d/{k}"})
        self.t += 10**9
        os.utime(self.cache._file(k, M), ns=(self.t, self.t))

    def drop(self, *ks):
        for k in ks:
            self.cache.delete(k, M)

    def build(self):
        return SearchIndex(self.cache, M).build(sorted(self.cache.keys(M)))

    def files(self):
        return {f.name: f.stat().st_size for f in self.dir.glob("*.npy*")}

    @property
    def matrix(self):
        return next(self.dir.glob("matrix-*.npy"))

    @property
    def man(self):
        return json.loads((self.dir / "manifest.json").read_text())


@pytest.fixture(params=["float32", "bfloat16"])
def lib(request, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKS_INDEX_DTYPE", request.param)
    x = Lib(tmp_path)
    for i in range(40):
        x.put(f"k{i:02d}")
    x.idx = x.build()
    return x


def right(x, idx, keys=None):
    """Every row is what the scenes' own files say, whichever way it's read."""
    fresh = SearchIndex(x.cache, M)._build_full(sorted(keys or x.cache.keys(M)))
    assert set(idx._key_rows) == set(fresh._key_rows) and idx.size == fresh.size == len(idx.keys) == len(idx.times) == len(idx.scene_ids)
    whole = idx.take(np.arange(idx.size))
    end = 0
    for k, (a, b) in sorted(idx._key_rows.items(), key=lambda x: x[1]):
        c, d = fresh._key_rows[k]
        assert a == end and idx.keys[a:b] == [k] * (b - a) and set(idx.scene_ids[a:b]) == {f"s{k}"}
        assert np.array_equal(idx.rows(a, b), fresh.rows(c, d)) and np.array_equal(whole[a:b], fresh.rows(c, d))
        assert np.array_equal(idx.times[a:b], fresh.times[c:d]) and idx.key_meta[k] == fresh.key_meta[k]
        end = b
    q = whole[:3].mean(axis=0)
    assert np.allclose(idx.dot(q), whole @ q, atol=1e-6)
    for a, b in x.r.integers(0, idx.size, (30, 2)):
        assert np.array_equal(idx.rows(a, b), whole[a:b])
    some = x.r.integers(-idx.size, idx.size, 50)
    assert np.array_equal(idx.take(some), whole[some]) and np.array_equal(idx.take(idx.times > 9), whole[idx.times > 9])
    hits = lambda i: sorted((h.key, round(h.time, 2), round(h.score, 4)) for h in i.search(q, top_k=25))  # noqa: E731
    assert hits(idx) == hits(fresh) and idx.on_disk
    return idx


def test_a_new_scene_writes_only_its_own_rows(lib):
    x, f, was = lib, lib.matrix, lib.matrix.read_bytes()
    x.put("new", 25)
    right(x, x.build())
    row = DIM * lib.idx.matrix.itemsize
    now = f.read_bytes()
    assert x.matrix == f and now[:len(was)] == was and len(now) == len(was) + 25 * row
    x.drop("k03", "k04")                                          # gone: nothing's written there at all
    st = os.stat(f)
    idx = right(x, x.build())
    assert os.stat(f).st_mtime_ns == st.st_mtime_ns and isinstance(idx.matrix, snap.Rows)
    man = (x.dir / "manifest.json").stat().st_mtime_ns
    right(x, x.build())                                           # nothing changed: nothing's written
    assert (x.dir / "manifest.json").stat().st_mtime_ns == man and len(x.files()) == 2


def test_whatever_happens_in_a_row_it_stays_right(lib):
    x, first, seen = lib, lib.matrix, set()
    for turn in range(25):
        ks = sorted(x.cache.keys(M))
        for k in x.r.choice(ks, x.r.integers(0, 3), replace=False):
            x.drop(k) if x.r.random() < 0.6 else x.put(k)
        if x.r.random() < 0.7:
            x.put(f"n{turn}")
        right(x, x.build())
        man = x.man
        live = sum(b - a for a, b in (s["rows"] for s in man["scenes"].values()))
        assert man.get("filled", live) - live <= snap.GAPS * man.get("filled", live) and len(x.files()) == 2
        seen.add(x.matrix.name)
    assert len(seen) > 1 and first.name in seen                   # it was tidied up along the way


def test_pages_go_on_reading_while_it_grows(lib):
    x, idx = lib, lib.idx
    want, bad, stop = idx.take(np.arange(idx.size)), [], threading.Event()

    def read():
        while not stop.is_set():
            if not np.array_equal(idx.take(np.arange(idx.size)), want):
                bad.append(1)
    t = threading.Thread(target=read)
    t.start()
    for i in range(12):
        x.put(f"n{i}")
        x.drop(f"k{i:02d}")
        x.build()
    stop.set(), t.join()
    assert not bad and np.array_equal(idx.take(np.arange(idx.size)), want)


def test_two_at_once_never_write_over_each_other(lib):
    x = lib
    s = snap.read(x.cache, M)
    x.put("one")
    a = x.build()
    real, x.t = snap.read, x.t + 10**9
    x.put("two")
    once = []

    def late(cache, model):                                       # it read before the other one saved
        if once:
            return real(cache, model)
        once.append(1)
        return s
    snap.read = late
    try:
        b = x.build()
    finally:
        snap.read = real
    assert "two" in b._key_rows and "one" in b._key_rows
    right(x, b)
    c, d = a._key_rows["one"]
    assert np.array_equal(a.rows(c, d), b.rows(*b._key_rows["one"]))


@pytest.mark.parametrize("where", ["rows", "times", "manifest", "sync"])
def test_no_room_or_a_crash_goes_on_with_what_there_was(lib, monkeypatch, where):
    x, before, size = lib, lib.man, lib.matrix.stat().st_size
    x.put("new")

    def full(*a, **k):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        if where == "rows":
            put = os.pwrite
            m.setattr(snap.os, "pwrite", lambda fd, b, at: put(fd, b[:100], at) if len(b) > 1000 and at == snap.read(x.cache, M)["matrix"].offset + size else full())
        elif where == "sync":
            m.setattr(snap.os, "fsync", full)
        else:
            m.setattr(snap, "_save_flushed" if where == "times" else "_commit", full)
        idx = x.build()
    assert idx.missed == 1 and "new" not in idx._key_rows and x.man == before and x.matrix.stat().st_size == size
    right(x, idx, keys=[k for k in x.cache.keys(M) if k != "new"])
    assert "new" in right(x, x.build())._key_rows                 # with room again


def test_killed_halfway_the_next_one_writes_over_it(lib):
    x = lib
    with open(x.matrix, "ab") as fh:                              # what a kill leaves: rows nobody counts
        fh.write(b"\x55" * 5000)
    right(x, x.build())
    x.put("new", 21)
    right(x, x.build())


def test_a_cut_off_file_is_made_again(lib):
    x = lib
    x.put("new")
    x.build()
    os.truncate(x.matrix, x.matrix.stat().st_size - 200)
    assert snap.read(x.cache, M) is None
    right(x, x.build())


def test_a_peaks_from_before_does_not_misread_it(lib):
    x = lib
    x.put("new")
    x.build()
    assert not isinstance(x.man.get("total"), int)                # what it looks for, or it builds its own


def test_no_room_to_tidy_up_it_goes_on_with_the_gaps(lib, monkeypatch):
    import shutil
    from types import SimpleNamespace

    x, f = lib, lib.matrix
    x.drop(*[f"k{i:02d}" for i in range(0, 40, 3)])
    with monkeypatch.context() as m:
        m.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=100))
        right(x, x.build())
        assert x.matrix == f
    x.put("new")
    right(x, x.build())
    assert x.matrix != f and x.man["total"] == x.build().size


def test_the_quick_search_reads_new_scenes_only(lib, tmp_path):
    x = lib
    sk = Sketch.build(x.idx, "a")
    sk.save(tmp_path / "sketch-a.npz")
    kept = Sketch.load(tmp_path / "sketch-a.npz", None)
    x.put("new", 30)
    x.put("k05")
    x.drop("k09")
    idx, read = x.build(), []
    take = idx.take
    idx.take = lambda i: (read.extend(np.asarray(i).tolist()), take(i))[1]
    got = Sketch.build(idx, "b", was=kept)
    assert {idx.keys[i] for i in read} == {"new", "k05"}
    want = Sketch.build(idx, "b")
    assert np.array_equal(got.rows, want.rows) and got.of == want.of
    assert (np.abs(got.vecs.astype(int) - want.vecs) <= 1).all() and np.allclose(got.scale, want.scale, rtol=2e-3)
    q = idx.rows(3, 4)[0]
    a, b = (s.best_per_scene(idx, q, set(idx.scene_ids)) for s in (got, want))
    assert [(x, round(y, 4), z) for x, y, z in a] == [(x, round(y, 4), z) for x, y, z in b]
