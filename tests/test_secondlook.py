"""The second look test (peaks.web.secondlook): would looking closely at a concept's finds sort
the wrong ones out? On the marks there already are, without touching anything else."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")
Image = pytest.importorskip("PIL.Image")

from peaks.web import secondlook as L  # noqa: E402
from test_concept_own_lists import F, _unit, lib  # noqa: E402,F401
from test_eyetest import Eyes, files, ready  # noqa: E402,F401
from test_posetrial import Job as PoseJob  # noqa: E402

flat = pytest.mark.parametrize("lib", [""], indirect=True)


class Job(PoseJob):
    kind = "secondlook"


# --- the map -----------------------------------------------------------------------------------

def test_the_map_lines_up_with_the_picture():
    torch = pytest.importorskip("torch")
    from peaks.embedding import DinoV2Embedder

    m = DinoV2Embedder.__new__(DinoV2Embedder)
    m._torch, m.device, m.name, m.dim = torch, "cpu", "x", 3
    m._mean_t, m._std_t = (torch.tensor(v).view(1, 3, 1, 1) for v in (m._MEAN, m._STD))

    class Net:
        def forward_features(self, t):
            return {"x_norm_patchtokens": torch.nn.functional.avg_pool2d(t, 14).flatten(2).transpose(1, 2)}
    m.model = Net()
    a = Image.new("RGB", (960, 540), (120, 115, 105))
    a.paste((255, 0, 0), (720, 0, 960, 135))                               # red, top right
    wide, tall = m.embed_map([a, a.resize((540, 960))], 364)
    assert wide.shape == (26, 46, 3) and tall.shape == (46, 26, 3)
    red = wide @ _unit(wide[0, -1]) > .95
    assert red[:6, 36:].all() and not red[8:].any() and not red[:, :33].any()
    assert np.allclose(np.linalg.norm(wide, axis=-1), 1, atol=1e-3)


# --- learning where to look ----------------------------------------------------------------------

def scenes(seed=0, n=140, small=True, C=32):
    """Frames of 60 squares. The yes ones have something small in one or two of them (or don't);
    the summary knows a little of it."""
    r = np.random.default_rng(seed)
    y, it = np.arange(n) % 2, _unit(r.standard_normal(C))
    maps = []
    for v in y:
        m = r.standard_normal((60, C)) * .5
        if v and small:
            m[r.choice(60, 2, replace=False)] += 3 * it
        maps.append(_unit(m).astype(np.float32))
    X = r.standard_normal((n, 16)).astype(np.float32)
    X[:, 0] += 1.2 * (2 * y - 1)
    return _unit(X), maps, y, np.array([f"s{i}" for i in r.integers(0, 60, n)])


def test_finds_a_small_thing_nobody_pointed_at():
    X, maps, y, _ = scenes()
    f = L.look_for(maps[:100], y[:100])
    assert ((f(maps[100:]) > 0) == (y[100:] == 1)).mean() > .95
    assert ((f([m[np.random.default_rng(0).permutation(60)] for m in maps[100:]]) > 0) == (y[100:] == 1)).mean() > .95      # wherever it is


def judged(rows):
    return L.judge([{**L.one_concept(X, None, {"dino": m}, y, g), "y": y, "scene": np.char.add(f"{i}", g), "name": f"C{i}"} for i, (X, m, y, g) in enumerate(rows)], {"dino": .1})


def test_it_passes_when_it_helps_and_not_when_there_is_nothing_to_see():
    out = judged([scenes(i) for i in range(6)])
    t = out["options"]["dino"]
    assert out["best"] == "dino" and t["used"] == 6 and t["removed"] > .5 and t["kept"] >= .95 and t["seconds"] == pytest.approx(300)
    out = judged([scenes(i, small=False) for i in range(6)])
    assert out["best"] is None and out["options"]["dino"]["why"] and out["options"]["dino"]["used"] <= 1
    few = judged([scenes(i) for i in range(3)])
    assert few["few"] and few["best"] is None


def test_marks_that_mean_nothing_never_pass():
    r = np.random.default_rng(1)
    for s in range(3):
        rows = [(X, m, r.permutation(y), g) for X, m, y, g in (scenes(10 * s + i, small=False) for i in range(5))]
        assert judged(rows)["best"] is None


def test_no_scene_is_learned_from_and_judged(monkeypatch):
    X, maps, y, g = scenes()
    of, learned = {id(m): s for m, s in zip(maps, g)}, []
    real = L.look_for

    def spy(ms, yy):
        f, own = real(ms, yy), {of[id(m)] for m in ms}
        return lambda q: (learned.append(not own & {of[id(m)] for m in q}), f(q))[1]
    monkeypatch.setattr(L, "look_for", spy)
    L.one_concept(X, None, {"dino": maps}, y, g)
    assert len(learned) >= 25 and all(learned)


def test_one_that_gets_worse_is_held_against_it():
    y = np.repeat([1, 0], 60)
    row = lambda bad, name: {"today": np.arange(120) % 60 > 4, "found": y == 1, "y": y, "scene": np.arange(120).astype(str), "name": name, "options": {"dino": {  # noqa: E731
        "hit": np.arange(120) % 60 > (20 if bad else -1), "keep": np.ones(120, bool), "used": True}}}
    rows = [row(i == 0, f"C{i}") for i in range(8)]
    assert any("C0" in w for w in L.judge(rows, {})["options"]["dino"]["why"])


# --- the whole run ----------------------------------------------------------------------------------

@pytest.fixture
def close(ready, monkeypatch):  # noqa: F811
    """Five concepts of something small, that only the maps show (DINOv3's clearer)."""
    s, r = ready, np.random.default_rng(3)
    s.small = r.random((5, 482, F)) < .4
    basis, its = _unit(r.standard_normal((20, 512))), _unit(r.standard_normal((5, 512)))
    s.concept_delete("Small")
    for p in range(5):
        s.concept_delete(f"C{p}")
        for v in (1, 0):
            w = np.argwhere(s.small[p, :300] == bool(v))
            s.concept_label_many(f"D{p}", [{"key": f"k{i}", "t": float(j * 2), "scene_id": str(i), "label": v} for i, j in w[r.choice(len(w), 70, replace=False)]])

    def embed_map(self, ims, short):
        out = []
        for im in ims:
            self.look([im], False, 1)
            _, i, j = self.s.looked[-1]
            q = np.random.default_rng(i * 100 + j)
            m = q.standard_normal((24, 20)) @ basis
            for p in np.flatnonzero(self.s.small[:, i, j]):
                m[q.integers(24)] += 9 * its[p]
            out.append(_unit(m).reshape(4, 6, 512).astype(np.float32))
        return out
    monkeypatch.setattr(Eyes, "embed_map", embed_map, raising=False)
    monkeypatch.setattr(L, "RANDOM", 60)
    monkeypatch.setattr(L, "DIM", 32)
    s.looked.clear()
    return s


def others(s):
    return {k: v for k, v in files(s._state_dir()).items() if not k.startswith("secondlook")}


@flat
def test_the_whole_run_changes_nothing_else(close):
    s = close
    d = s.second_look()
    assert (d["concepts"], d["result"], d["started"]) == (5, None, False) and d["gb"] > 0 and not s._sl_dir().exists()      # looking writes nothing
    before = others(s)
    assert s.run_second_look(Job())["best"] in ("dino", "v3")
    assert others(s) == before
    r = s.second_look()["result"]
    assert set(r["options"]) == {"dino", "v3"} and r["today"] < .7 and r["options"][r["best"]]["right"] > .9
    assert len(r["concepts"]) == 5 and all(c["used"][r["best"]] and c["yes"] == 70 for c in r["concepts"])
    assert sorted(p.name for p in s._sl_dir().iterdir() if not p.name.endswith(".lock")) == ["test.json"]                 # the frames and maps are gone
    with pytest.raises(RuntimeError, match="done"):
        s.run_second_look(Job())
    s.second_look_delete()
    assert not s._sl_dir().exists() and others(s) == before


@flat
def test_stops_and_carries_on(close):
    s = close
    assert s.run_second_look(Job(stop_at=60)) == {"stopped": True}
    plan = s._sl_state()["frames"]
    s.concept_label_many("D0", [{"key": "k400", "t": 0.0, "scene_id": "400", "label": 1}])           # a mark meanwhile doesn't move it

    class Mid(Job):
        progress = property(lambda self: self._p, lambda self, p: (setattr(self, "_p", p), setattr(self, "cancelled", p.get("model") == "v3" and p.get("done", 0) >= 2)))
    assert s.run_second_look(Mid()) == {"stopped": True}

    class Late(Job):
        progress = property(lambda self: self._p, lambda self, p: (setattr(self, "_p", p), setattr(self, "cancelled", p.get("stage") == "comparing" and p.get("done", 0) >= 1)))
    looked = len(s.looked)
    assert s.run_second_look(Late()) == {"stopped": True}
    assert len(s.looked) - looked < len(plan) and len(s.grabs) == len(set(s.grabs))                  # what was done isn't done again
    looked = len(s.looked)
    s.run_second_look(Job())
    assert len(s.looked) == looked and s._sl_state()["frames"] == plan and s.second_look()["result"]["best"]


@flat
def test_goes_on_without_dinov3_and_without_some_videos(close):
    s = close
    s.none = {"v3": "DINOv3 is gated: accept the licence"}
    s.broken = {"3", "50", "120"}
    s.run_second_look(Job())
    r = s.second_look()["result"]
    assert set(r["options"]) == {"dino"} and "licence" in r["skipped"]["v3"] and r["best"] == "dino" and r["bad"] >= 1


@flat
def test_stops_when_the_frames_are_not_the_librarys(close, monkeypatch):
    s = close
    monkeypatch.setattr(Eyes, "embed_images", lambda self, ims: _unit(np.random.default_rng(len(ims)).standard_normal((len(ims), 512))).astype(np.float32))
    with pytest.raises(RuntimeError, match="don't match"):
        s.run_second_look(Job())
    assert "don't match" in s.second_look()["error"]


@flat
def test_a_small_graphics_card_gets_fewer_at_a_time(close, monkeypatch):
    s, sizes, real = close, [], Eyes.embed_map

    def embed(self, ims, short):
        sizes.append(len(ims))
        if len(ims) > 3:
            raise RuntimeError("CUDA out of memory")
        return real(self, ims, short)
    monkeypatch.setattr(Eyes, "embed_map", embed)
    s.run_second_look(Job())
    assert s.second_look()["result"]["best"] and sizes.count(8) == 2 and max(sizes[2:20]) <= 8


@flat
def test_needs_enough_marks(ready):  # noqa: F811
    assert ready.second_look()["concepts"] == 0
    with pytest.raises(RuntimeError, match="60 yes and 60 no"):
        ready.run_second_look(Job())


@flat
def test_over_http(close, monkeypatch):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: close)
    c = TestClient(app_mod.create_app(close.cfg))
    d = c.get("/api/second-look").json()
    assert d["concepts"] == 5 and d["running"] is None and d["waiting"] is None and not close._sl_dir().exists()
    close.run_second_look(Job())
    assert c.get("/api/second-look").json()["result"]["best"] and c.post("/api/second-look/run").status_code == 409
    assert c.delete("/api/second-look").json()["deleted"] and c.get("/api/second-look").json()["result"] is None


def test_never_starts_by_itself_and_gives_way():
    import inspect

    import peaks.web.app as app_mod
    from peaks import health

    assert all("secondlook" in x for x in (app_mod.PAUSABLE, app_mod.GPU_JOBS, app_mod.RESUME_ORDER, app_mod._BG_TARGETS, app_mod.JOB_LABELS, app_mod.JOB_FAMILY))
    assert "secondlook" in inspect.getsource(health)
    src = inspect.getsource(app_mod)
    assert src.count('"secondlook", service.run_second_look') == 1 and 'jobs.start("secondlook"' not in src
