"""The eye test (peaks.web.eyetest): which picture model learns your concepts best, on the
marks there already are, without touching anything else."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")
Image = pytest.importorskip("PIL.Image")

from peaks.embedding import whole_size  # noqa: E402
from peaks.web import eyetest as E  # noqa: E402
from test_concept_own_lists import F, _unit, lib  # noqa: E402,F401
from test_posetrial import Job as PoseJob  # noqa: E402

flat = pytest.mark.parametrize("lib", [""], indirect=True)


class Job(PoseJob):
    kind = "eyetest"


# --- the whole frame ---------------------------------------------------------------------------

def test_a_whole_frame_keeps_its_shape():
    assert whole_size(960, 540, 252, 14) == (448, 252) and whole_size(960, 540, 416, 16) == (736, 416)
    assert whole_size(540, 960, 252, 14) == (252, 448) and whole_size(500, 500, 224, 14) == (224, 224)
    for w, h in ((960, 402), (960, 100), (333, 777), (1, 1)):
        a, b = whole_size(w, h, 416, 16)
        assert a % 16 == b % 16 == 0 and max(a, b) <= 416 * 2.4 + 16 and min(a, b) == 416


def test_the_edge_of_the_frame_reaches_the_model_only_when_it_sees_it_whole():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from peaks.embedding import DinoV2Embedder

    m = DinoV2Embedder.__new__(DinoV2Embedder)
    m._torch, m.device, m.name, m.dim = torch, "cpu", "x", 12
    m._mean_t, m._std_t = (torch.tensor(v).view(1, 3, 1, 1) for v in (m._MEAN, m._STD))
    m._build_transform()
    m.model = lambda t: torch.nn.functional.adaptive_avg_pool2d(t, (1, 4)).flatten(1)
    a = Image.new("RGB", (960, 540), (90, 120, 60))
    b = a.copy()
    b.paste((250, 20, 20), (0, 0, 150, 540))
    assert np.allclose(*m.embed_images([a, b]), atol=1e-5)
    va, vb = m.embed_whole([a, b], 252)
    assert va @ vb < .95 and np.allclose(np.linalg.norm([va, vb], axis=1), 1)
    mixed = m.embed_whole([a, b.resize((540, 960)), b], 252)                # other shapes among them: still in order
    assert np.allclose(mixed[[0, 2]], [va, vb], atol=1e-5)


# --- the scoring ----------------------------------------------------------------------------------

def test_no_scene_is_learned_from_and_scored():
    r = np.random.default_rng(0)
    y, g = r.integers(0, 2, 90), r.integers(0, 25, 90).astype(str)
    fs = E.folds(y, g)
    assert all(not set(g[tr]) & set(g[te]) for tr, te in fs)
    assert sorted(i for _, te in fs for i in te) == list(range(90))


def rows_of(better=0.0, concepts=8, seed=0):
    """Concepts judged by options that all see the same, but for `sharp`, which sees it clearer."""
    r, out = np.random.default_rng(seed), []
    for c in range(concepts):
        y, g = np.repeat([1, 0], 25), np.array([f"{c}-{i}" for i in r.integers(0, 30, 50)])
        d = _unit(r.standard_normal(16))
        X = r.standard_normal((250, 16))
        row = {"right": {}, "above": {}, "hit": {}, "y": y, "scene": g}
        for o in ("today", "whole", "sharp"):
            V = X + .3 * r.standard_normal(X.shape)
            V[:25] += d * (1.6 + better * (o == "sharp"))
            V = _unit(V)
            row["right"][o], row["above"][o], row["hit"][o] = E.score(V[:50], None, y, g, V[50:], None)
        out.append(row)
    return out


def test_a_better_model_wins_and_the_same_one_does_not():
    assert E.judge(rows_of(2.0), {})["best"] == "sharp"
    assert [E.judge(rows_of(0.0, seed=i), {})["best"] for i in range(4)] == [None] * 4


def test_marks_that_mean_nothing_hardly_ever_make_a_winner():
    r, won = np.random.default_rng(5), 0
    rows = rows_of(2.0)
    for _ in range(60):                                                   # the marks: a coin flip each. 1 in 20 is what it's built to allow
        for x in rows:
            x["hit"] = {o: r.random(50) < .5 for o in x["hit"]}
            x["right"] = {o: float((h[:25].mean() + h[25:].mean()) / 2) for o, h in x["hit"].items()}
        won += E.judge(rows, {})["best"] is not None
    assert won <= 6, won


def test_five_concepts_are_enough_for_a_big_difference():
    r, rows = np.random.default_rng(0), []
    for c in range(5):                                                    # one far better on all, by more on some; the rest differ by a mark or two
        y, hit = np.repeat([1, 0], 25), {"today": np.arange(50) % 5 > 0}
        hit |= {f"o{i}": hit["today"] ^ (np.arange(50) == r.integers(50)) for i in range(6)}
        hit["far"] = hit["today"] | (np.arange(50) % 10 < 5) | (np.arange(50) < 10 * c)
        rows.append({"y": y, "scene": np.array([f"{c}-{i}" for i in range(50)]), "hit": hit, "above": dict.fromkeys(hit, .9),
                     "right": {o: float((h[:25].mean() + h[25:].mean()) / 2) for o, h in hit.items()}})
    assert E.judge(rows, {})["best"] == "far"


def test_what_it_takes_to_win():
    rows = rows_of(2.0)
    few = E.judge(rows[:4], {})
    assert few["best"] is None and few["few"]
    for x in rows:
        x["hit"]["whole"], x["right"]["whole"], x["above"]["whole"] = x["hit"]["sharp"], x["right"]["sharp"], x["above"]["sharp"]
    assert E.judge(rows, {"whole": 1, "sharp": 2})["best"] == "whole" and E.judge(rows, {"whole": 3, "sharp": 2})["best"] == "sharp"
    for x in rows:
        x["above"]["sharp"] = x["above"]["whole"] = x["above"]["today"] - .05      # finds them worse: no win
    assert E.judge(rows, {})["best"] is None


# --- the whole run ----------------------------------------------------------------------------------

class Eyes:
    """A model that reads which frame it's shown off the picture: the library's own view of it,
    or, for the good one, with the position standing out."""

    def __init__(self, s, good):
        self.s, self.good, self.dim = s, good, 512
        self.unguarded = self

    def look(self, ims, good, seed):
        r, out = np.random.default_rng(seed), []
        for im in ims:
            a = np.asarray(im.resize((8, 1), Image.BOX)).astype(int)[0, :, 0]
            i, j = [sum(((v + 8) // 16) * 14 ** k for k, v in enumerate(p)) for p in (a[:4], a[4:])]
            v = self.s.index().matrix[i * F + j] + .012 * r.standard_normal(512)
            if good:
                v = v + 1.2 * self.s.posv[self.s.pos[i, j]]
            out.append(_unit(v))
            self.s.looked.append((self.good, i, j))
        return np.array(out, np.float32)

    def embed_images(self, ims): return self.look(ims, False, 1)
    def embed_whole(self, ims, short): return self.look(ims, self.good, short)


@pytest.fixture
def ready(lib, tmp_path, monkeypatch):  # noqa: F811
    import peaks.web.service as svc_mod

    s = lib
    for sid, v in s._meta_client().s.items():
        v["path"] = f"/data/{sid}.mp4"
    s.grabs, s.looked, s.broken, s.none, s.posv = [], [], set(), {}, _unit(np.random.default_rng(9).standard_normal((5, 512)))
    r = np.random.default_rng(2)
    for p in range(5):                                                   # five concepts: a position each
        yes, no = (np.argwhere((s.pos[:300] == p) == v) for v in (True, False))
        its = [(i, j, v) for w, v in ((yes, 1), (no, 0)) for i, j in w[r.choice(len(w), 30, replace=False)]]
        for v in (1, 0):
            s.concept_label_many(f"C{p}", [{"key": f"k{i}", "t": float(j * 2), "scene_id": str(i), "label": v} for i, j, w in its if w == v])
    s.concept_label_many("Small", [{"key": f"k{i}", "t": 2.0, "scene_id": str(i), "label": 1} for i in range(20)])

    def frame(self, path, t):
        sid = path.rsplit("/", 1)[-1][:-4]
        self.grabs.append((sid, t))
        if sid in self.broken:
            raise OSError("bad file")
        digits = [int(n) // 14 ** k % 14 * 16 for n in (int(sid), t // 2) for k in range(4)]
        return Image.fromarray(np.repeat(np.array([digits], np.uint8), 45, 0)).convert("RGB").resize((960, 45), Image.NEAREST)
    monkeypatch.setattr(svc_mod.Service, "_ey_frame", frame)

    def model(self, which):
        if which in self.none:
            raise RuntimeError(self.none[which])
        return Eyes(self, which == "radio")
    monkeypatch.setattr(svc_mod.Service, "_ey_model", model)
    monkeypatch.setattr(E, "RANDOM", 120)
    from peaks.web import concepts as cm

    monkeypatch.setattr(cm, "WARM_AFTER", 1e6)                            # the refresh a minute after teaching would save its own files mid-test
    if s.__dict__.get("_cx_warm_t") is not None:
        s._cx_warm_t.cancel()
    return s


def files(d):
    """All that's saved, but for what Peaks keeps by itself whenever grades are read."""
    return {str(f.relative_to(d)): f.read_bytes() for f in d.rglob("*") if f.is_file() and "eyetest" not in f.parts and not f.name.endswith((".lock", ".tmp")) and not f.name.startswith(("catalogue_cache", "grades-backup"))}


@flat
def test_finds_the_better_model_and_changes_nothing(ready):
    s = ready
    d = s.eye_test()
    assert (d["concepts"], d["vr"], d["taught"], d["result"]) == (5, 0, 6, None) and not s._ey_dir().exists()       # looking writes nothing
    before = files(s._state_dir())
    assert s.run_eye_test(Job())["best"] == "radio"
    assert files(s._state_dir()) == before
    r = s.eye_test()["result"]
    assert set(r["options"]) == set(E.OPTIONS)
    assert r["options"]["radio"]["gain"] > .03 and all(not t.get("win") for o, t in r["options"].items() if "radio" not in o)
    assert r["same"] > .9 and len(r["concepts"]) == 5 and r["concepts"][0]["yes"] == 30 and "hit" not in r["concepts"][0]
    assert not (s._ey_dir() / "frames").exists() and len(s.grabs) == len(set(s.grabs))        # each frame read once, for all of them
    with pytest.raises(RuntimeError, match="done"):
        s.run_eye_test(Job())
    s.eye_test_delete()
    assert not s._ey_dir().exists() and files(s._state_dir()) == before and not s.eye_test()["started"]


@flat
def test_goes_on_without_a_model_it_cannot_have(ready):
    s = ready
    s.none = {"v3": "DINOv3 is gated: accept the licence", "radio": "download failed"}
    s.run_eye_test(Job())
    r = s.eye_test()["result"]
    assert set(r["options"]) == {"today", "whole", "sharp", "sharp+"} and r["best"] is None and "licence" in r["skipped"]["v3"]


@flat
def test_stops_and_carries_on_where_it_was(ready):
    s = ready
    assert s.run_eye_test(Job(stop_at=60)) == {"stopped": True}
    first, plan = list(s.grabs), s._ey_state()["frames"]
    assert s.eye_test()["started"] and len(first) < 100
    s.concept_label_many("C0", [{"key": "k400", "t": 0.0, "scene_id": "400", "label": 1}])           # a mark meanwhile doesn't move it

    class Mid(Job):                                                        # …and once more, among the models
        progress = property(lambda self: self._p, lambda self, p: (setattr(self, "_p", p), setattr(self, "cancelled", p.get("model") == "radio" and p.get("done", 0) >= 1)))
    assert s.run_eye_test(Mid()) == {"stopped": True}
    looked = len(s.looked)
    s.run_eye_test(Job())
    assert s._ey_state()["frames"] == plan and len(s.grabs) == len(set(s.grabs)) == len(plan)
    assert len(s.looked) - looked < len(plan) and s.eye_test()["result"]["best"] == "radio"


@flat
def test_bad_videos_are_left_out(ready):
    s = ready
    used = sorted({m.key[1:] for c in s._ey_marks() for m in c["marks"]})
    s.broken = set(used[::25])
    s.run_eye_test(Job())
    r = s.eye_test()["result"]
    assert r["bad"] >= len(s.broken) and r["best"] == "radio" and sum(c["yes"] + c["no"] for c in r["concepts"]) < 300


@flat
def test_a_library_without_the_colour_model(ready, monkeypatch):
    monkeypatch.setattr(type(ready), "_cx_clip_name", lambda self: None)
    ready.none = {"clip": "must not be asked for"}
    ready.run_eye_test(Job())
    r = ready.eye_test()["result"]
    assert set(r["options"]) == {"today", "whole", "sharp", "v3", "radio"} and r["best"] == "radio"


@flat
def test_stops_when_the_frames_are_not_the_librarys(ready, monkeypatch):
    s = ready
    monkeypatch.setattr(Eyes, "embed_images", lambda self, ims: _unit(np.random.default_rng(len(ims)).standard_normal((len(ims), 512))).astype(np.float32))
    for _ in range(2):                                                     # said again when it's carried on
        with pytest.raises(RuntimeError, match="don't match"):
            s.run_eye_test(Job())
    assert "don't match" in s.eye_test()["error"] and s.eye_test()["result"] is None


@flat
def test_a_small_graphics_card_gets_fewer_at_a_time(ready, monkeypatch):
    s, sizes, whole = ready, [], Eyes.embed_whole

    def embed(self, ims, short):
        sizes.append(len(ims))
        if len(ims) > 5:
            raise RuntimeError("CUDA out of memory")
        return whole(self, ims, short)
    monkeypatch.setattr(Eyes, "embed_whole", embed)
    s.run_eye_test(Job())
    assert s.eye_test()["result"]["best"] == "radio" and sizes.count(16) <= 5


@flat
def test_waits_while_you_watch(ready, monkeypatch):
    from peaks import sampling

    left, asked = [2], []
    monkeypatch.setattr(sampling, "_watching", lambda: (asked.append(len(ready.grabs)), left.__setitem__(0, left[0] - 1), left[0] >= 0)[-1])
    monkeypatch.setattr(E.time, "sleep", lambda s: None)
    ready.run_eye_test(Job(stop_at=1))
    assert asked[:3] == [0, 0, 0] and ready.grabs


@flat
def test_over_http(ready, monkeypatch):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: ready)
    c = TestClient(app_mod.create_app(ready.cfg))
    d = c.get("/api/eye-test").json()
    assert d["concepts"] == 5 and d["running"] is None and d["waiting"] is None and not ready._ey_dir().exists()
    ready.run_eye_test(Job())
    assert c.get("/api/eye-test").json()["result"]["best"] == "radio" and c.post("/api/eye-test/run").status_code == 409
    assert c.delete("/api/eye-test").json()["deleted"] and c.get("/api/eye-test").json()["result"] is None


def test_never_starts_by_itself_and_gives_way():
    import inspect

    import peaks.web.app as app_mod
    from peaks import health

    assert all("eyetest" in x for x in (app_mod.PAUSABLE, app_mod.GPU_JOBS, app_mod.RESUME_ORDER, app_mod._BG_TARGETS, app_mod.JOB_LABELS, app_mod.JOB_FAMILY))
    assert "eyetest" in inspect.getsource(health)
    src = inspect.getsource(app_mod)
    assert src.count('"eyetest", service.run_eye_test') == 1 and 'jobs.start("eyetest"' not in src
