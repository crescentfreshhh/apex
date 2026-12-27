"""Pages while a long embed runs: a scene's concepts come from its own file until the loaded
library has it, and that library is never let go of to bring it up to date."""

import threading
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from peaks.cache import EmbeddingCache, path_key  # noqa: E402
from peaks.search import SearchIndex  # noqa: E402
from test_clip_new import svc as emb  # noqa: E402, F401
from test_concept_sides import _files, _teach, svc  # noqa: E402, F401
from test_index_memory import GB, MODEL, _limit, _vecs  # noqa: E402
from test_index_memory import svc as lib  # noqa: E402, F401


def _own_file(svc, sid):  # noqa: F811
    """The scene as just scanned: its file is there, the loaded library doesn't have it."""
    model = svc._model_name()
    idx = svc._index[model]
    a, b = idx._key_rows.pop(f"k{sid}")
    del idx.key_meta[f"k{sid}"]
    idx._sid_key = None
    row = next(r for r in svc._catalogue_all() if r["scene_id"] == sid)
    key = row.get("fingerprint") or path_key(row["path"])
    EmbeddingCache(svc.cfg.embedding.cache_dir).save(key, model, idx.times[a:b], idx.matrix[a:b], meta={"scene_id": sid})
    return key


def test_a_scene_scanned_since_shows_its_concepts_from_its_own_file(svc, monkeypatch):  # noqa: F811
    slug = _teach(svc, "From above", False, 1)
    want = svc.scene_concepts("f20")
    key = _own_file(svc, "f20")
    before = _files(svc._state_dir())
    monkeypatch.setattr(type(svc), "index", lambda *a, **k: pytest.fail("never loads the library"))
    for loaded in (True, False):
        if not loaded:
            svc._index = {}
        got = svc.scene_concepts("f20")
        assert got["ready"] and got["key"] == key and got["times"] == want["times"]
        (s,), (w,) = got["strips"], want["strips"]
        assert s["slug"] == slug and [x[:3] for x in s["spans"]] == [x[:3] for x in w["spans"]] and abs(s["score"] - w["score"]) < 0.01
    assert _files(svc._state_dir()) == before and len(svc._cx_own) == 1
    EmbeddingCache(svc.cfg.embedding.cache_dir)._file(key, svc._model_name()).write_bytes(b"half a file")
    assert svc.scene_concepts("f20")["times"] == []                                 # being written: not yet


def test_a_mark_there_teaches(svc, monkeypatch):  # noqa: F811
    slug = _teach(svc, "From above", False, 1)
    key = _own_file(svc, "f20")
    monkeypatch.setattr(type(svc), "index", lambda *a, **k: pytest.fail("never loads the library"))
    r = svc.scene_concept_mark("f20", "From above", 25.2, 1)
    assert r["undo"]["key"] == key and r["t"] in (24.0, 26.0) and r["yes"] == 7
    assert svc._cx_reg()[slug]["report"]["yes"] == 7                                # its frame was found, and counted
    assert svc.scene_concept_undo("f20", r["undo"])["yes"] == 6
    with pytest.raises(LookupError):
        svc.scene_concept_mark("nobody", "From above", 1, 1)


def _more(svc, n=1):  # noqa: F811
    c = EmbeddingCache(svc.cfg.embedding.cache_dir)
    for i in range(n):
        p = f"/data/new{time.monotonic_ns()}-{i}.mp4"
        c.save(path_key(p), MODEL, np.arange(6, dtype=np.float32), _vecs(np.random.default_rng(i), 6), meta={"scene_id": p, "path": p})


def _wait(ok):
    end = time.monotonic() + 10
    while not ok() and time.monotonic() < end:
        time.sleep(0.01)
    assert ok()


def test_the_trainer_gets_new_scenes_without_letting_the_library_go(lib, monkeypatch):  # noqa: F811
    old = lib.index()
    _more(lib)
    gate, build = threading.Event(), SearchIndex.build
    monkeypatch.setattr(SearchIndex, "build", lambda self, *a, **k: (gate.wait(10), build(self, *a, **k))[1])
    lib._index_grown = float("-inf")
    assert lib.index(refresh=True) is old and lib._index[MODEL] is old              # at once, though the new one isn't built
    assert lib.index() is old
    gate.set()
    _wait(lambda: lib._index[MODEL] is not old)
    assert lib._index[MODEL].size == old.size + 6 and lib.index_state() == "warm"
    now = lib._index[MODEL]
    _more(lib)
    assert lib.index(refresh=True) is now and lib.index_state() == "warm"           # so soon after: not again


def test_no_room_keeps_the_old_one_until_the_embed_is_through(lib, monkeypatch):  # noqa: F811
    old = lib.index()
    _more(lib)
    lib._index_stale.add(MODEL)
    _limit(monkeypatch, 10 * GB, 9.9 * GB)
    lib._embed_live = True
    assert lib.rebuild_stale_index() == {"rebuilt": False, "reason": "embed"}
    assert lib._index[MODEL] is old and lib.index_state() == "stale"
    lib._embed_live = False
    _limit(monkeypatch, 10 * GB, 1 * GB)
    assert lib.rebuild_stale_index()["rebuilt"] and lib._index[MODEL].size == old.size + 6


def test_how_often_goes_by_how_long_it_takes(lib, monkeypatch):  # noqa: F811
    said = []
    monkeypatch.setattr(lib, "refresh_index_soon", said.append)
    assert not lib._grow_index(MODEL)                                               # nothing loaded: nothing to bring up to date
    lib.index()
    now = time.monotonic()
    for took, waits in ((0.1, 300), (20, 600), (130, 3600)):
        lib._index_took = took
        lib._index_grown = now - waits + 30
        assert not lib._grow_index(MODEL)
        lib._index_grown = now - waits - 30
        assert lib._grow_index(MODEL) and not lib._grow_index(MODEL)                # once, not for every scene
    assert said == [MODEL] * 3 and not lib._grow_index("clip")


@pytest.mark.parametrize("model", ["dino", "clip"])
def test_a_long_pass_shows_what_is_done_so_far(emb, monkeypatch, model):  # noqa: F811
    import peaks.pipeline as pl

    was, said = pl.embed_library, []

    def embed_library(scenes, *a, log=None, **k):
        for sc in scenes:
            assert emb._embed_live
            log(f"  + {sc.title}")
        log("  ! one that failed")
        return was(scenes, *a, **k)

    monkeypatch.setattr(pl, "embed_library", embed_library)
    monkeypatch.setattr(emb, "_grow_index", said.append)
    emb.lib.append(type(emb.lib[0])("3"))
    emb.run_embed(emb.job, model=model)
    assert len(said) == (emb.job.progress["done"] if model == "dino" else 0) and (said or model == "clip")
    assert not emb._embed_live


def test_a_start_with_no_memory_is_remembered(lib, monkeypatch):  # noqa: F811
    from peaks.web.service import IndexMemoryError

    _limit(monkeypatch, 10 * GB, 9.9 * GB)
    monkeypatch.setattr(lib, "_catalogue_all", lambda: [])
    with pytest.raises(IndexMemoryError):
        lib.warm_up()
    assert time.monotonic() - lib._warm_no_room < 60
