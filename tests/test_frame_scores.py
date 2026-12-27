"""Every concept's scores are kept on disk (peaks.frame_scores): only what's new gets scored, and the answers are
the same as when everything is scored anew."""

import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("sklearn")

from peaks.cache import EmbeddingCache  # noqa: E402
from peaks.search import SearchIndex  # noqa: E402

N, F, D = 48, 24, 24


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Lib:
    """Real frame files for both picture models. Three things in the frames: one the first model sees, one only
    the second sees, and one taught on VR."""

    def __init__(self, tmp_path, monkeypatch):
        import peaks.web.service as svc_mod
        from peaks.config import Config
        from test_catalogue import FakeStash
        from test_concept_own_lists import EXC, LEG, _sc

        r = self.r = np.random.default_rng(1)
        self.look, self.room = _unit(r.standard_normal((3, D))), _unit(r.standard_normal((9, D)))
        self.has = {str(i): r.random((3, F)) < (0.6 if i % 3 else 0.05) for i in range(N + 4)}
        sc = {str(i): _sc(LEG if i % 2 else EXC, [(f"p{i % 7}", f"N{i % 7}")], studio=f"S{i % 5}", **({"tags": ["Virtual Reality"]} if i % 4 == 3 else {})) for i in range(N + 4)}
        self.cfg = Config()
        self.cfg.embedding.cache_dir, self.cfg.modeling.dir = str(tmp_path / "cache"), str(tmp_path / "models")
        self.cache = EmbeddingCache(self.cfg.embedding.cache_dir)
        stash = FakeStash(sc)
        monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
        monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
        monkeypatch.setattr(svc_mod.Service, "_cx_warm_soon", lambda self: None)
        self.make = lambda: svc_mod.Service(self.cfg)
        self.s = self.make()
        self.m, self.c = self.s._model_name(), self.s._clip_name()
        for i in range(N):
            self.embed(i)
        self.load()

    def embed(self, i, n=F, clip=True, seed=None):
        r = np.random.default_rng(1000 + i if seed is None else seed)
        on, base = self.has[str(i)][:, :n], self.room[i % 9]
        t = np.arange(n, dtype=np.float32) * 2
        a = base + 1.2 * on[0][:, None] * self.look[0] + 1.2 * on[2][:, None] * self.look[2] + 0.12 * r.standard_normal((n, D))
        b = base[::-1] + 1.4 * on[1][:, None] * self.look[1] + 0.12 * r.standard_normal((n, D))
        self.cache.save(f"k{i}", self.m, t, _unit(a), meta={"scene_id": str(i)})
        if clip:
            self.cache.save(f"k{i}", self.c, t + 0.4, _unit(b), meta={"scene_id": str(i)})

    def load(self, clip=True):
        """The library as it is on disk now, as a rebuild puts it in memory."""
        s = self.s
        s._index = {m: SearchIndex(self.cache, m).build(sorted(self.cache.keys(m))) for m in ([self.m, self.c] if clip else [self.m])}
        s.__dict__.pop("_all_rows", None)

    def restart(self, clip=True):
        self.s = self.make()
        self.load(clip)
        return self.s

    def teach(self, name, which, vr=False, n=30, seed=0):
        r = np.random.default_rng(seed)
        its = [(i, j) for i in range(N) for j in range(F) if (i % 4 == 3) == vr]
        yes, no = [[x for x in its if self.has[str(x[0])][which, x[1]] == v] for v in (True, False)]
        marks = [{"key": f"k{i}", "t": 2.0 * j, "scene_id": str(i), "label": v} for v, w in ((1, yes), (0, no)) for i, j in [w[k] for k in r.choice(len(w), n, replace=False)]]
        self.s.concept_label_many(name, marks, vr=vr)
        return next(c["slug"] for c in self.s._visual_concepts() if c["name"] == name)


@pytest.fixture
def lib(tmp_path, monkeypatch):
    x = Lib(tmp_path, monkeypatch)
    x.slugs = [x.teach("Seen", 0), x.teach("Colour", 1), x.teach("VR thing", 2, vr=True)]
    reads = x.reads = []
    dot, rows = SearchIndex.dot, SearchIndex.rows
    monkeypatch.setattr(SearchIndex, "dot", lambda self, q: (reads.append(("all", self.model_name, 1 if np.ndim(q) == 1 else np.shape(q)[1])), dot(self, q))[1])
    monkeypatch.setattr(SearchIndex, "rows", lambda self, a, b: (reads.append(("some", self.model_name, b - a)), rows(self, a, b))[1])
    return x


def scratch(x, slug):
    """A concept's scores worked out plainly, from the library in memory."""
    s, a, c = x.s, x.s._index[x.m], x.s._index[x.c]
    w, b = s._cx_probe(slug)
    q, more = a.take(np.arange(a.size)) @ w + b, s._cx_more(slug)
    if more is not None:
        row = s._cx_pairs(a, c)
        C = c.take(np.maximum(row, 0))
        q = np.where(row >= 0, a.take(np.arange(a.size)) @ more["ws"] + C @ more["wd"] + more["b"], q)
    return 1 / (1 + np.exp(-q))


def answers(s, slugs):
    """What the pages show of them."""
    s.concepts_in_run()
    s.concept_grades_run()
    at = {i: k for i, k in enumerate(s._index[s._model_name()].scene_ids)}
    return {"in": s.concepts_in(), "scores": {x: s.concept_scene_scores(x) for x in slugs},
            "finds": {x: [(h.scene_id, round(h.time, 2), round(h.score, 4)) for h in s.concept_found(x)[0]] for x in slugs},
            "grades": {x: {k: round(float(v), 4) for k, v in zip(sorted(set(at.values())), s._cxg_rows([x], sorted(set(at.values())))[:, 0]) if np.isfinite(v)} for x in slugs},
            "slider": {x: s.concept_strict_look(x) for x in slugs}}


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return abs(a - b) < 2e-4 if isinstance(a, float) else a == b


def anew(x):
    """The same, with nothing kept from before."""
    s = x.s
    was, x.s = s, x.make()
    x.s._index = s._index
    kept = [s._cx_scores().root, s._cxn_path(), s._cxg_path()]
    aside = [p.with_name(p.name + ".aside") for p in kept]
    for p, q in zip(kept, aside):
        if p.exists():
            p.rename(q)
    out = answers(x.s, x.slugs)
    for p, q in zip(kept, aside):
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        if q.exists():
            q.rename(p)
    x.s = was
    return out


def check(x, kept=True):
    s = x.s
    s.concept_scores_run()
    got = answers(s, x.slugs)
    for slug in x.slugs:
        assert np.allclose(s._cx_frame_probs(slug), scratch(x, slug), atol=1e-5)
    assert same(got, anew(x))
    return got


def test_the_lists_go_by_both_models(lib):
    s = lib.s
    assert s._cx_more(lib.slugs[1]) is not None and s._cx_more(lib.slugs[0]) is None      # …or the rest here proves little
    got = check(lib)
    assert all(got["finds"].values()) and any(got["in"].values())


def test_same_answers_whatever_happens_to_the_library(lib):
    was = check(lib)
    lib.embed(N)                                                    # new scenes, one the second model hasn't seen yet
    lib.embed(N + 1, clip=False)
    lib.load()
    assert set(check(lib)["in"]) == set(was["in"]) | {str(N), str(N + 1)}
    lib.embed(N + 1)                                                # …now it has
    lib.load()
    check(lib)
    lib.has["5"] = lib.has["5"][:, ::-1]                             # embedded again, with as many frames as before
    lib.embed(5, seed=77)
    lib.load()
    check(lib)
    lib.embed(6, n=F - 5)
    for m in (lib.m, lib.c):
        lib.cache._file("k7", m).unlink()                            # gone
    lib.load()
    assert "7" not in check(lib)["in"]
    lib.restart()
    check(lib)
    lib.teach("Seen", 0, seed=5)
    lib.s.concept_strict(lib.slugs[1], 2)
    check(lib)


def test_only_what_is_new_is_scored(lib):
    s = lib.s
    assert s.concept_scores_run() == 3 and [x for x in lib.reads if x[0] == "all"]
    s.concepts_in_run(), s.concept_grades_run()
    lib.reads.clear()
    assert s.concept_scores_run() == 0 and not s.concepts_in_run() and not s.concept_grades_run() and not lib.reads
    lib.restart()                                                    # nothing's scored after a restart
    lib.reads.clear()
    s = lib.s
    assert s.concept_scores_run() == 0 and all(s._rcp_probs(x) is not None for x in lib.slugs)
    answers(s, lib.slugs)
    assert not lib.reads
    files = {f.name: f.stat().st_size for f in s._cx_scores().root.glob("*.f32")}
    lib.embed(N)                                                     # one more scene: only its frames, on its concepts
    lib.load()
    lib.reads.clear()
    assert s.concept_scores_run() == 3
    assert lib.reads and all(k == "some" and n == F for k, _, n in lib.reads)
    assert {f.name: f.stat().st_size - files[f.name] for f in s._cx_scores().root.glob("*.f32")} == {n: F * 4 for n in files}
    lib.teach("Seen", 0, seed=9)                                      # teaching one: that one
    lib.reads.clear()
    assert s.concept_scores_run() == 1 and [x[0] for x in lib.reads] == ["all"]


def test_a_page_never_writes_and_the_other_half_can_be_missing(lib, monkeypatch):
    s = lib.s
    monkeypatch.setattr(type(s), "_cx_load_clip", lambda self, clip: False)
    s.concept_scores_run()
    want = {x: s._cx_frame_probs(x).copy() for x in lib.slugs}
    lib.embed(N)
    s = lib.restart(clip=False)                                       # the second model's frames aren't in memory
    root = s._cx_scores().root
    was = {f.name: (f.stat().st_mtime_ns, f.stat().st_size) for f in root.iterdir()}
    n = s._index[lib.m]._key_rows[f"k{N}"][0]
    old = np.r_[np.arange(n), np.arange(n + F, s._index[lib.m].size)]
    for x in lib.slugs:
        assert np.allclose(s._cx_frame_probs(x)[old], want[x], atol=1e-6)      # …what was scored with them stands
        s.concept_found(x), s.concept_candidates(x), s.concept_scene_scores(x)
    assert not s._cx_final(lib.slugs[1])                              # (one scene by half of what it learned)
    assert {f.name: (f.stat().st_mtime_ns, f.stat().st_size) for f in root.iterdir()} == was


def test_a_damaged_file_or_a_full_disk_only_means_scoring_again(lib, monkeypatch):
    import peaks.frame_scores as fs_mod

    s, slug = lib.s, lib.slugs[0]
    s.concept_scores_run()
    fs = s._cx_scores()
    f = next(fs.root.glob(f"{slug}-*.f32"))
    for spoil in (lambda: f.write_bytes(f.read_bytes()[:-50]), lambda: f.unlink(), lambda: fs._map(slug).write_bytes(b"PK rubbish"),
                  lambda: fs._map(slug).write_bytes(fs._map(slug).read_bytes()[:300])):
        spoil()
        s._cx_cache.clear()
        assert np.allclose(s._cx_frame_probs(slug), scratch(lib, slug), atol=1e-5)
        assert s.concept_scores_run() == 1
        f = next(fs.root.glob(f"{slug}-*.f32"))
        assert len(list(fs.root.glob(f"{slug}-*.f32"))) == 1 and f.stat().st_size == s.index().size * 4

    def full(*a, **k):
        raise OSError(28, "No space left on device")
    lib.embed(N)
    lib.load()
    with monkeypatch.context() as m:                                  # it stops between the scores and what points at them
        m.setattr(fs_mod.FrameScores, "_point", full)
        s.concept_scores_run()
    size = f.stat().st_size
    assert np.allclose(s._cx_frame_probs(slug), scratch(lib, slug), atol=1e-5) and size > (s.index().size - F) * 4
    s = lib.restart()
    assert np.allclose(s._cx_frame_probs(slug), scratch(lib, slug), atol=1e-5)
    s.concept_scores_run()
    assert f.stat().st_size == s.index().size * 4                      # (the loose end was written over)
    check(lib)


def test_taught_while_it_was_saving(lib, monkeypatch):
    s, slug = lib.s, lib.slugs[0]
    real, once = type(s)._cx_score_all, []

    def slow(self, *a):
        out = real(self, *a)
        if not once:
            once.append(1)
            lib.teach("Seen", 0, seed=3)
        return out
    monkeypatch.setattr(type(s), "_cx_score_all", slow)
    s.concept_scores_run()
    assert once and s._cx_scores().kept(slug, s._cx_learned_sig(slug)) is None     # yesterday's scores aren't kept
    s.concept_scores_run()
    check(lib)


def test_gone_concepts_go_and_gaps_are_closed(lib):
    s, slug = lib.s, lib.slugs[0]
    s.concept_scores_run()
    root = s._cx_scores().root
    s.concept_delete(lib.slugs.pop())
    assert len(list(root.glob("*.f32"))) == 2 == len(list(root.glob("*.npz")))
    for i in range(0, 20):
        for m in (lib.m, lib.c):
            lib.cache._file(f"k{i}", m).unlink()
    lib.load()
    s.concept_scores_run()
    assert next(root.glob(f"{slug}-*.f32")).stat().st_size == s.index().size * 4
    check(lib)


def test_only_the_latest_few_stay_in_memory(lib, monkeypatch):
    import peaks.web.concepts as cm

    s = lib.s
    s.concept_scores_run()
    monkeypatch.setattr(cm, "HOLD_BYTES", s.index().size * 4 * 2)
    for x in lib.slugs * 2:
        s._cx_frame_probs(x)
    assert list(s._cx_cache) == lib.slugs[1:]
