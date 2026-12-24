"""The pose test (peaks.pose, peaks.web.posetrial): positions from joints, against today's
Positions, on the same frames and by the same rules."""

import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from peaks import pose  # noqa: E402
from test_concept_own_lists import POS, lib  # noqa: E402,F401

flat = pytest.mark.parametrize("lib", [""], indirect=True)
R = np.random.default_rng(3)
SHAPES = R.uniform(0, 1, (POS, 2, 17, 2)) * [200, 400] + [100, 60]       # who is where, in each position


def body(k, sure=.9):
    return np.c_[k, np.full(len(k), sure)].astype(np.float32)


# --- positions from joints -----------------------------------------------------------------

def test_the_same_position_moved_sized_mirrored_or_the_other_way_round():
    a, b, c = (body(SHAPES[i // 2, i % 2]) for i in (0, 1, 2))
    two = np.stack([a, b])
    big = two * [1.7, 1.7, 1] + [40, -20, 0]
    mirrored = (two * [-1, 1, 1] + [900, 0, 0])[:, pose.FLIP]
    P = pose.Poses([two, big, mirrored, two[::-1], np.stack([a, c]), a[None]])
    s = pose.alike(P, [0])[0]
    assert (s[:4] > .99).all() and s[4] < .9 and s[5] == -1              # one person is never the same as two
    apart = np.stack([a, b + np.array([300, 0, 0], np.float32)])          # the same two poses, placed otherwise
    assert pose.alike(P, [0], pose.Poses([apart]))[0, 0] < .9
    hidden = a.copy()
    hidden[:8, 2] = 0
    Q = pose.Poses([a[None], hidden[None]])
    assert pose.alike(Q, [0])[0, 1] < pose.alike(Q, [0])[0, 0]
    many = pose.Poses([body(SHAPES[i % 5, 0] + R.normal(0, 25, (17, 2)))[None] for i in range(200)])
    every, some = pose.alike(many, np.arange(200)), pose.alike(many, np.arange(200), most=80)
    best = np.argsort(-every, axis=1)[:, :10]
    assert (np.take_along_axis(some, best, 1) > 0).mean() > .98 and np.allclose(some[some >= 0], every[some >= 0])


def test_who_a_frame_is_about():
    k = np.stack([body(SHAPES[0, 0])] * 4)
    box = lambda x, y, w, h: [x, y, x + w, y + h, .9]  # noqa: E731
    boxes = np.array([box(0, 0, 300, 400), box(250, 50, 200, 300), box(900, 0, 280, 390), box(0, 0, 20, 30)], np.float32)
    assert len(pose.main_people(boxes, k, (1280, 720))) == 2             # the two together, not the one across the room
    assert len(pose.main_people(boxes[[0, 2]], k[:2], (1280, 720))) == 1
    assert len(pose.main_people(boxes[3:], k[:1], (1280, 720))) == 0     # too small
    k[0, 5:, 2] = 0
    assert len(pose.main_people(boxes[:1], k[:1], (1280, 720))) == 0     # a close-up of a face
    assert len(pose.main_people(boxes[:0], k[:0], (1280, 720))) == 0


def test_half_a_download_is_never_a_model(tmp_path, monkeypatch):
    import requests

    monkeypatch.setenv("PEAKS_POSE_MODELS", str(tmp_path / "m"))

    class Cut:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def raise_for_status(self): pass
        def iter_content(self, n):
            yield b"PK"
            raise OSError("cut off")
    monkeypatch.setattr(requests, "get", lambda *a, **k: Cut())
    with pytest.raises(OSError):
        pose.ensure_model(lambda s: None)
    assert not list((tmp_path / "m").iterdir())


# --- which scenes, which batches -------------------------------------------------------------

def test_performers_take_turns():
    from peaks.web.posetrial import pick_scenes

    who = {str(i): {"a"} if i < 50 else {f"p{i}"} for i in range(80)}
    who["79"] = set()
    rows = [{"scene_id": s} for s in who]
    got = pick_scenes(rows, who, 31)
    assert len(set(got)) == 31 and sum("a" in who[s] for s in got) == 1
    assert sum("a" in who[s] for s in pick_scenes(rows, who, 40)) == 10 and len(pick_scenes(rows, who, 500)) == 80
    assert pick_scenes(rows, who, 31) == got


def test_batches_keep_to_the_rules():
    from peaks.web.posetrial import make_batches

    r = np.random.default_rng(0)
    c = r.standard_normal((4, 16)) * 2
    scene, kind = np.repeat(np.arange(60), 4), np.tile(np.arange(4), 60)
    X = c[kind] + .4 * r.standard_normal((240, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    apart = ~np.eye(60, dtype=bool)
    apart[:30, :30] = False                                              # these thirty share a performer
    got = make_batches((X @ X.T).astype(np.float32), scene, apart)
    assert len(got) == 4 and {frozenset(kind[g]) for g in got} == {frozenset([i]) for i in range(4)}      # four positions: four batches, not ten
    every = [int(scene[i]) for g in got for i in g]
    assert len(set(every)) == len(every) and all(sum(scene[i] < 30 for i in g) <= 1 for g in got)
    assert make_batches(np.ones((3, 3), np.float32), np.arange(3), ~np.eye(3, dtype=bool)) == []


# --- the whole run ----------------------------------------------------------------------------

class Finder:
    """Sees the position planted in a frame, a little off."""
    device = "cpu"

    def __init__(self, s):
        self.s, self.r = s, np.random.default_rng(1)

    def people(self, img):
        sid, t = img.at
        k = SHAPES[self.s.pos[int(sid), int(t // 2)]] + self.r.normal(0, 6, (2, 17, 2))
        if int(sid) % 10 == 0 and t > 40:                               # nobody clear in some
            return np.zeros((0, 5), np.float32), np.zeros((0, 17, 3), np.float32)
        return np.array([[*a.min(0), *a.max(0), .9] for a in k], np.float32), np.stack([body(a) for a in k])


@pytest.fixture
def ready(lib, tmp_path, monkeypatch):  # noqa: F811
    import peaks.web.service as svc_mod

    monkeypatch.setenv("PEAKS_POSE_MODELS", str(tmp_path / "pose"))
    for sid, v in lib._meta_client().s.items():
        v["path"] = f"/data/{sid}.mp4"
    lib.grabs = []

    def frame(self, path, t):
        sid = path.rsplit("/", 1)[-1][:-4]
        self.grabs.append((sid, t))
        if sid in getattr(self, "broken", ()):
            raise OSError("bad file")
        return types.SimpleNamespace(at=(sid, t), size=(640, 480), width=640, height=480)
    monkeypatch.setattr(svc_mod.Service, "_pt_frame", frame)
    monkeypatch.setattr(svc_mod.Service, "_pt_finder", lambda self, log: Finder(self))
    monkeypatch.setattr("peaks.web.posetrial.SCENES", 100)
    return lib


class Job:
    kind, cancelled, paused_for = "posetest", False, None

    def __init__(self, stop_at=None):
        self.stop_at, self.lines = stop_at, []

    log = lambda self, s: self.lines.append(s)  # noqa: E731

    @property
    def progress(self): return self._p

    @progress.setter
    def progress(self, p):
        self._p = p
        if self.stop_at is not None and p.get("done", 0) >= self.stop_at:
            self.cancelled = True


@flat
def test_pose_finds_positions_and_nothing_tells_which_is_which(ready):
    import json

    s = ready
    assert s.pose_trial()["batches"] is None and not s._pt_path().exists()       # looking writes nothing
    s.run_pose_trial(Job())
    st, d = s._pt_state(), s.pose_trial()
    ways = {b["id"]: b["way"] for b in st["batches"]}
    assert set(ways.values()) == {"today", "pose"} and all(len(b["items"]) == 6 for b in d["batches"])
    assert "way" not in json.dumps(d) and "facts" not in d and not d["told"]
    where = lambda b: [int(s.pos[int(x[2]), int(x[1] // 2)]) for x in b["items"]]  # noqa: E731
    pure = [len(set(where(b))) == 1 for b in st["batches"] if b["way"] == "pose"]
    assert len(pure) >= 4 and np.mean(pure) > .8
    who = {i: s._pt_who(i, r) for i, r in s._pt_pool(s.index()).items()}
    for b in st["batches"]:
        names = [who[x[2]] for x in b["items"]]
        assert sum(map(len, names)) == len(set().union(*names))                  # nobody twice
    times = {(x[2], x[1]) for b in st["batches"] for x in b["items"]}
    assert times <= {(a, round(t, 2)) for a, t in s.grabs}                       # both ways: only frames the test looked at

    first = d["batches"][0]["id"]
    assert s.pose_trial_mark(first, True)["batches"][0]["mark"] is True
    assert s.pose_trial_mark(first, None)["batches"][0]["mark"] is None
    with pytest.raises(KeyError):
        s.pose_trial_mark("nope", True)
    with pytest.raises(ValueError):
        s.pose_trial_mark(first, "yes")
    for i, w in ways.items():
        out = s.pose_trial_mark(i, w == "pose")
    n = sum(w == "pose" for w in ways.values())
    assert out["told"] and out["score"]["pose"] == {"batches": n, "good": n, "judged": n} and out["score"]["today"]["good"] == 0
    assert out["verdict"] == ("better" if n >= 6 else "unproven") and out["facts"]["scenes"] == 100 and out["facts"]["two"] == out["facts"]["used"]
    with pytest.raises(RuntimeError, match="done"):
        s.run_pose_trial(Job())


@flat
def test_the_two_performers_apart_even_with_other_co_stars(ready):
    row = {"performer_ids": ["1", "9"]}
    ready._meta = {**dict(ready._meta), "x": {"performers_detail": [{"id": "9", "gender": "MALE"}, {"id": "1", "gender": "FEMALE"}]}} if hasattr(ready, "_meta") else {}
    assert ready._pt_who("x", row) == {"1"}
    assert ready._pt_who("y", {"performer_ids": ["1", "2"]}) & ready._pt_who("z", {"performer_ids": ["1", "3"]})


@flat
def test_stops_and_carries_on_and_a_bad_video_is_only_one(ready):
    s = ready
    assert s.run_pose_trial(Job(stop_at=40)) == {"stopped": True}
    assert s.pose_trial()["started"] and s.pose_trial()["batches"] is None
    before, picked = {a for a, _ in s.grabs}, s._pt_state()["scenes"]
    assert len(before) == 40
    s.broken, s.grabs = {next(x for x in picked if x not in before)}, []
    s.run_pose_trial(Job())
    assert not before & {a for a, _ in s.grabs} and s._pt_state()["scenes"] == picked       # nothing looked at twice
    out = s.pose_trial_show()
    assert out["told"] and out["verdict"] is None and out["facts"]["bad"] == 1 and out["facts"]["scenes"] == 99


@flat
def test_leaves_out_rejects_and_vr_and_says_what_is_wrong(ready, monkeypatch):
    s = ready
    pool = s._pt_pool(s.index())
    assert "480" not in pool and "481" not in pool                              # the two VR ones
    rows = [{**r, "tier": "rejected"} if str(r["scene_id"]) == "5" else r for r in s._catalogue_all()]
    monkeypatch.setattr(type(s), "_catalogue_all", lambda self: rows)
    assert "5" not in s._pt_pool(s.index()) and len(s._pt_pool(s.index())) == len(pool) - 1
    s.broken = set(pool)
    with pytest.raises(RuntimeError, match="every scene failed"):
        s.run_pose_trial(Job())
    assert "bad file" in s.pose_trial()["error"]
    s.broken = set()
    s.run_pose_trial(Job())
    assert s.pose_trial()["error"] is None


@flat
def test_delete_takes_only_what_the_test_saved(ready):
    from peaks.web.posetrial import POSE_NS

    s = ready
    cache = s._face_cache()
    cache.save("k1", "arcface@faces", np.zeros(1), np.zeros((1, 4)))
    s.run_pose_trial(Job())
    pose.model_path().parent.mkdir(parents=True)
    pose.model_path().write_bytes(b"x")
    assert s.pose_trial_delete()["scenes"] == 100
    assert not cache.keys(POSE_NS) and not s._pt_path().exists() and not pose.model_path().exists()
    assert cache.has("k1", "arcface@faces") and not s.pose_trial()["started"]


@flat
def test_over_http(ready, monkeypatch):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: ready)
    c = TestClient(app_mod.create_app(ready.cfg))
    assert c.get("/api/pose-test").json()["batches"] is None
    assert c.post("/api/pose-test/show").status_code == 409 and c.post("/api/pose-test/mark", json={"id": "x", "ok": True}).status_code == 404
    ready.run_pose_trial(Job())
    d = c.get("/api/pose-test").json()
    assert d["running"] is None and d["waiting"] is None and not d["told"]
    assert c.post("/api/pose-test/run").status_code == 409
    assert c.post("/api/pose-test/mark", json={"id": d["batches"][0]["id"], "ok": False}).json()["batches"][0]["mark"] is False
    assert c.post("/api/pose-test/mark", json={"id": d["batches"][0]["id"], "ok": "no"}).status_code == 400
    assert c.post("/api/pose-test/show").json()["told"]
    assert c.delete("/api/pose-test").json()["scenes"] == 100


def test_never_starts_by_itself_and_gives_way():
    import inspect

    import peaks.web.app as app_mod

    assert all("posetest" in x for x in (app_mod.PAUSABLE, app_mod.GPU_JOBS, app_mod.RESUME_ORDER, app_mod._BG_TARGETS, app_mod.JOB_LABELS, app_mod.JOB_FAMILY))
    src = inspect.getsource(app_mod)
    assert src.count('"posetest", service.run_pose_trial') == 1 and 'jobs.start("posetest"' not in src


@flat
def test_waits_while_you_watch(ready, monkeypatch):
    from peaks import sampling

    left, asked = [2], []

    def watching():
        asked.append(len(ready.grabs))
        left[0] -= 1
        return left[0] >= 0
    monkeypatch.setattr(sampling, "_watching", watching)
    monkeypatch.setattr("peaks.web.posetrial.time.sleep", lambda s: None)
    ready.run_pose_trial(Job(stop_at=1))
    assert asked[:3] == [0, 0, 0] and len(ready.grabs)                          # nothing read until you stopped


@flat
def test_the_same_picture_is_never_in_a_batch_twice(ready, monkeypatch):
    monkeypatch.setattr("peaks.web.posetrial.PLACES", 1e-4)                      # not caught as the same kind of place
    s = ready
    m, a = s.index().matrix, np.array([[int(x)] for x in s._pt_pool(s.index())]).ravel()
    for i in range(len(a)):                                                      # half of every scene is a copy of one of eight
        m[a[i] * 24 + 12:(a[i] + 1) * 24] = m[a[i % 8] * 24 + 12:(a[i % 8] + 1) * 24]
        s.pos[a[i], 12:] = s.pos[a[i % 8], 12:]
    s.run_pose_trial(Job())
    batches = s._pt_state()["batches"]
    at = lambda x: int(x[2]) * 24 + int(x[1] // 2)  # noqa: E731
    for b in batches:
        V = m[[at(x) for x in b["items"]]]
        assert np.triu(V @ V.T, 1).max() < .99
