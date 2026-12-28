"""Frames you taught a concept with still count when their scene is deleted (peaks.web.cxkeep)."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("httpx")

from test_concept_sides import D, _marks, _teach, svc  # noqa: E402,F401
from test_find_picks import page  # noqa: E402,F401

from peaks.cache import EmbeddingCache  # noqa: E402

CLIP = "clip-x"


@pytest.fixture
def lib(svc, monkeypatch):  # noqa: F811
    """The same library with a file for every scene, by both picture models."""
    s, idx, T = svc, svc.index(), type(svc)
    monkeypatch.setattr(T, "_cx_clip_name", lambda self: CLIP)
    cache, turn = EmbeddingCache(s.cfg.embedding.cache_dir), np.random.default_rng(5).standard_normal((D, D))
    for k, (a, b) in idx._key_rows.items():
        X = idx.matrix[a:b]
        Y = X @ turn
        cache.save(k, s._model_name(), idx.times[a:b], X, {"scene_id": k[1:]})
        cache.save(k, CLIP, idx.times[a:b], Y / np.linalg.norm(Y, axis=1, keepdims=True), {"scene_id": k[1:]})
    for x, v in s.client().s.items():
        v.update(fingerprint=f"k{x}", path=f"/lib/{x}.mp4")
    monkeypatch.setattr(T, "highlights_warm", lambda self, wait=False: None)
    monkeypatch.setattr(T, "frame_jpeg", lambda self, path, t, size=320: f"{path}@{t:g}".encode())
    s._catalogue_all(refresh=True)
    s.cache = cache
    return s


def _forget(s, *sids):
    """The library as it's loaded next time: without these."""
    idx = s.index()
    for x in sids:
        idx._key_rows.pop(f"k{x}", None), idx.key_meta.pop(f"k{x}", None), idx.sid_key.pop(x, None)
    s.__dict__.pop("_cx_vecs", None), s.__dict__.pop("_cx_look", None)


def _learned(s, slug):
    s.concept_train(slug)
    with np.load(s._cx_dir() / f"{slug}.npz") as z:
        return {k: z[k].copy() for k in z.files}


def _same(a, b):
    assert set(a) == set(b)
    for k in a:
        assert np.allclose(a[k], b[k], atol=2e-3) if a[k].dtype.kind == "f" else a[k] == b[k], k


def _reject(s, *sids):
    for x in sids:
        s.grade_scene(x, "reject")
    out = s.delete_scenes(None, list(sids), confirm=True)
    assert sorted(out["deleted"]) == sorted(sids) if isinstance(out.get("deleted"), list) else True
    assert not any(x in s.client().s for x in sids)
    _forget(s, *sids)


@pytest.mark.parametrize("vr", [False, True], ids=["flat", "vr"])
def test_it_learns_the_same_without_the_scenes(lib, vr):
    s, side = lib, "v" if vr else "f"
    slug = _teach(s, "Look", vr)
    was, n = _learned(s, slug), s._cx_reg()[slug]["report"]
    _reject(s, *(f"{side}{i}" for i in (0, 1, 2, 6, 7, 8)))                       # three of each are left: enough to learn, but not the same
    assert not s.cache.has(f"k{side}0", s._model_name()) and not s.cache.has(f"k{side}0", CLIP)
    _same(was, _learned(s, slug))
    r = s._cx_reg()[slug]["report"]
    assert (r["yes"], r["no"], r.get("unseen")) == (n["yes"], n["no"], n.get("unseen")) == (6, 6, 0)
    c = next(x for x in s._visual_concepts() if x["slug"] == slug)
    assert (c["gone"], c["lost"], c["yes"], c["no"]) == (6, 0, 6, 6)


def test_a_sync_clears_them_out_and_they_count(lib, monkeypatch):
    s = lib
    slug = _teach(s, "Look", False)
    was = _learned(s, slug)
    gone = {"f0", "f1", "f6"}
    for x in gone:
        del s.client().s[x]                                                       # deleted in Stash

    monkeypatch.setattr(type(s.client()), "iter_scenes", lambda self, path_prefix=None: iter(
        [SimpleNamespace(id=x, path=f"/lib/{x}.mp4", fingerprint=f"k{x}") for x in self.s]))
    monkeypatch.setattr(type(s), "refresh_index_soon", lambda self, m=None: None)
    assert s.run_sync()["pruned"] == 6 and not s.cache.has("kf0", CLIP)             # three files, two models
    _forget(s, *gone)
    _same(was, _learned(s, slug))
    c = next(x for x in s._visual_concepts() if x["slug"] == slug)
    assert (c["gone"], c["lost"]) == (3, 0)


def test_what_it_learned_stays_when_too_few_can_be_used(lib):
    s = lib
    slug = _teach(s, "Look", False)
    was = _learned(s, slug)
    for i in range(5):                                                            # deleted before anything was kept
        s.cache.delete(f"kf{i}", s._model_name()), s.cache.delete(f"kf{i}", CLIP)
    _forget(s, *(f"f{i}" for i in range(5)))
    s.concept_frames_keep()
    assert s.concept_train(slug)["trained"]
    with np.load(s._cx_dir() / f"{slug}.npz") as z:
        _same(was, {k: z[k] for k in z.files})
    c = next(x for x in s._visual_concepts() if x["slug"] == slug)
    assert c["trained"] and (c["gone"], c["lost"]) == (5, 5)
    for i in range(4):                                                            # taking your own marks back is another matter
        s.concept_label(slug, f"kf{i}", (10 + i) * 2.0, None)
    assert not s._cx_reg()[slug]["report"]["trained"] and not (s._cx_dir() / f"{slug}.npz").exists()


def test_lost_ones_come_back_from_a_backup(lib, tmp_path, monkeypatch):
    s, root = lib, tmp_path / "backups"
    slug = _teach(s, "Look", False)
    was, looked = _learned(s, slug), []
    old = EmbeddingCache(root / "peaks-1" / "embeddings")
    for m in s.cache.models():
        for i in range(4):
            t, v, meta = s.cache.load(f"kf{i}", m)
            if i < 3:
                old.save(f"kf{i}", m, t, v, meta)
            s.cache.delete(f"kf{i}", m)
    _forget(s, *(f"f{i}" for i in range(4)))
    s.concept_train(slug)
    assert s._cx_reg()[slug]["report"]["yes"] == 2 or s._cx_reg()[slug]["report"]["trained"]
    reg = s._cx_reg()
    reg[slug]["report"].update(yes=2)                                             # (learned without them, once)
    s._cx_save_reg(reg)
    monkeypatch.setattr(type(s), "backup_root", lambda self: root)
    monkeypatch.setattr(type(s), "list_snapshots", lambda self: looked.append(1) or [{"name": "peaks-1"}])
    r = s.concept_frames_keep()
    assert r["back"] == 3 and s._cx_reg()[slug]["relearn"] is True                 # it learns from them again
    c = next(x for x in s._visual_concepts() if x["slug"] == slug)
    assert (c["gone"], c["lost"]) == (4, 1)
    n = len(looked)
    assert s.concept_frames_keep() == {"added": 0, "back": 0} and len(looked) == n  # looked for once
    s.concept_label(slug, "kf3", 26.0, None)                                       # without the one that's lost for good:
    _marks(s, slug, "f", 1, [3], 1)
    assert was and s.concept_train(slug)["yes"] == 5


def test_it_keeps_what_is_marked_and_nothing_else(lib):
    s = lib
    slug = _teach(s, "Look", False)
    s.concept_frames_keep()
    p = s._ck_path()
    at = p.stat().st_mtime_ns
    assert {len(x[0]) for x in s._ck_read()["of"].values()} == {12} and set(s._ck_read()["of"]) == {s._model_name(), CLIP}
    s.concept_frames_keep()
    s.concepts(), s.concept_yes_frames(slug), s._cx_looks(slug, s.index())
    assert p.stat().st_mtime_ns == at                                             # nothing to do, nothing written
    s.concept_label(slug, "kf0", 20.0, None)
    s.concept_frames_keep()
    assert {len(x[0]) for x in s._ck_read()["of"].values()} == {11} and s._ck_vector(CLIP, "kf0", 20.0) is None
    assert p in [f for f, _ in s._part_files("state")]                              # it's in the backups


def test_you_can_still_see_them(page, lib):  # noqa: F811
    s, c = page
    slug = _teach(s, "Look", False)
    _reject(s, "f0")
    s.index().key_meta.pop("kf0", None)
    r = c.get(f"/api/concepts/{slug}/yes").json()["frames"]
    x = next(x for x in r if x["scene_id"] == "f0")
    assert x["gone"] and not any(y.get("gone") for y in r if y is not x)
    got = c.get(x["thumb"])
    assert got.status_code == 200 and got.content == b"/lib/f0.mp4@20"
    s.concept_label(slug, "kf0", 20.0, None)
    s.concept_frames_keep()
    assert s.concept_still("kf0", 20.0) is None                                    # not one of yours any more


def test_nothing_here_stops_a_delete(lib, monkeypatch):
    s = lib
    _teach(s, "Look", False)

    def broken(self, *a, **k):
        raise OSError("the disk is full")
    monkeypatch.setattr(type(s), "_ck_write", broken)
    _reject(s, "f0", "f1")


def test_a_damaged_file_is_made_again(lib):
    s = lib
    _teach(s, "Look", False)
    s.concept_frames_keep()
    s._ck_path().write_bytes(b"half a file")
    assert s._ck_vector(CLIP, "kf0", 20.0) is None and s.concepts()
    s.concept_frames_keep()
    assert s._ck_vector(CLIP, "kf0", 20.0) is not None


def test_the_looks_count_them_too(lib):
    s = lib
    slug = _teach(s, "Look", False)
    a = s._cx_looks(slug, s.index())[0]
    _reject(s, "f0", "f1", "f2", "f3", "f4", "f5")                                 # every yes there was
    b, taught = s._cx_looks(slug, s.index())
    assert taught and b is not None and np.corrcoef(a["sim"], b["sim"])[0, 1] > 0.999
