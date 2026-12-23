"""Flat and VR concepts stay apart: what's offered, learned, scored and found (peaks.web.concepts)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from fakestash import FakeStash  # noqa: E402
from test_highlights import EXC, LEG, _sc  # noqa: E402

LOOKS, D, F, N = 4, 32, 40, 30


@pytest.fixture
def svc(tmp_path, monkeypatch):
    """30 flat scenes and 30 VR ones; each quarter of a scene is one of four looks,
    and VR frames are shifted: the same look isn't in the same place."""
    import peaks.web.service as svc_mod
    from peaks.config import Config
    from peaks.search import SearchIndex

    sc = {f"f{i}": _sc(LEG if i % 2 else EXC, [(f"p{i}", f"N{i}")], studio=f"S{i % 9}") for i in range(N)}
    sc.update({f"v{i}": _sc(LEG if i % 2 else EXC, [(f"q{i}", f"M{i}")], studio=f"T{i % 9}", tags=["Virtual Reality"]) for i in range(N)})
    stash = FakeStash(sc)
    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "cache"), str(tmp_path / "models")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    s = svc_mod.Service(cfg)
    rng = np.random.default_rng(1)
    look, warp = rng.standard_normal((LOOKS, D)) * 1.5, rng.standard_normal(D) * 1.5
    sids = list(sc)
    m = np.concatenate([look[np.arange(F) * LOOKS // F] + warp * x.startswith("v") + 0.45 * rng.standard_normal((F, D)) for x in sids])
    idx = SearchIndex(None, "m")
    idx.matrix, idx.times = (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32), np.tile(np.arange(F, dtype=np.float32) * 2.0, len(sids))
    idx.keys, idx.scene_ids = [f"k{x}" for x in sids for _ in range(F)], [x for x in sids for _ in range(F)]
    idx._key_rows = {f"k{x}": (i * F, (i + 1) * F) for i, x in enumerate(sids)}
    idx.key_meta = {f"k{x}": {"scene_id": x} for x in sids}
    s._index = {s._model_name(): idx}
    monkeypatch.setattr(svc_mod.Service, "index", lambda self, model=None: idx)
    monkeypatch.setattr(svc_mod.Service, "has_clip_index", lambda self: False)
    monkeypatch.setattr("peaks.web.cxgroups.FRAMES_PER_GROUP", 100)
    return s


def look_of(x):
    return int(x["t"] // 2) * LOOKS // F


def _marks(svc, slug, side, look, scenes, label):
    """Marks straight into the file, as they'd been kept before the split."""
    from peaks.labels import LabelStore

    with LabelStore.editing(svc._cx_labels_path()) as s:
        for i in scenes:
            s.add(f"k{side}{i}", (look * F // LOOKS + i % 10) * 2.0, label, slug, scene_id=f"{side}{i}")


def _teach(svc, name, vr, look=1):
    slug = svc.concept_create(name, vr=vr)["slug"]
    side = "v" if vr else "f"
    _marks(svc, slug, side, look, range(6), 1)
    _marks(svc, slug, side, (look + 2) % 4, range(6, 12), 0)
    svc.concept_train(slug)
    return slug


@pytest.mark.parametrize("vr", [False, True])
def test_a_concept_only_ever_meets_its_own_side(svc, vr):
    side = "v" if vr else "f"
    own = lambda xs: xs and all(str(x["scene_id"] if isinstance(x, dict) else x.scene_id).startswith(side) for x in xs)
    slug = svc.concept_create("From above", vr=vr)["slug"]
    assert own(svc.concept_candidates(slug, 12))                      # nothing known yet: varied frames
    _marks(svc, slug, side, 1, range(3), 1)
    assert own(svc.concept_candidates(slug, 12))                      # following the look
    slug = _teach(svc, "From above", vr)
    shown = []
    for _ in range(3):
        fr = svc.concept_candidates(slug, 9, skip=[x["scene_id"] for x in shown])
        assert own(fr)
        shown += fr
    assert len(shown) == 27 and any(x["check"] for x in shown)
    assert set(svc.concept_scene_scores(slug)) == {f"{side}{i}" for i in range(N)}
    assert len(svc.concept_search(slug, top_k=500, per_scene=None)) == 500 and own(svc.concept_search(slug, top_k=500, per_scene=None))
    assert own(svc.concept_random_frames(20, vr=vr)) and len(svc.concept_random_frames(20, vr=vr)) == 20


def test_a_detail_seen_in_every_look_stays_on_its_side_too(svc, monkeypatch):
    slug = _teach(svc, "Red hair", True)
    monkeypatch.setattr(type(svc), "_cx_looks", lambda self, *a: (None, True))
    fr = svc.concept_candidates(slug, 12)
    assert len(fr) == 12 and all(x["scene_id"].startswith("v") for x in fr)


def test_one_name_is_two_concepts(svc):
    a, b = _teach(svc, "From above", False, 1), _teach(svc, "From above", True, 2)
    assert a != b and svc._cx_slug_of(a) == a and svc._cx_slug_of(b) == b and svc._cx_slug_of("From above") == a
    assert [(c["name"], c["vr"]) for c in svc.concepts()] == [("From above", False), ("From above", True)]
    assert svc.trained_concepts(vr=False) == [(a, "From above")] and svc.trained_concepts(vr=True) == [(b, "From above")]
    assert svc.concept_create("From above VR")["slug"] not in (a, b)     # a name that says VR is still its own concept
    top = lambda s: {int(h.time // 2) * LOOKS // F for h in svc.concept_search(s, top_k=20)}
    assert top(a) == {1} and top(b) == {2}
    svc.concept_delete(b)
    assert svc._cx_probe(a) is not None and len(svc._cx_store().for_profile(a)) == 12


def test_marks_from_before_go_to_their_own_side(svc):
    both = svc.concept_create("Both")["slug"]
    _marks(svc, both, "f", 1, range(6), 1)
    _marks(svc, both, "f", 3, range(6, 12), 0)
    _marks(svc, both, "v", 1, range(4), 1)
    _marks(svc, both, "v", 3, range(4, 8), 0)
    only = svc.concept_create("Only VR")["slug"]
    _marks(svc, only, "v", 2, range(5), 1)
    flat = _teach(svc, "Only flat", False)
    for s in (both, only):
        svc.concept_train(s)
    reg = svc._cx_reg()
    for s in (both, flat):
        reg[s].update(checks=[{"key": "kf1", "t": 0.0, "yes": 1, "rank": 1}] * 14, checks_model=svc._cx_eyes_model(reg[s]["report"]), score={"right": 0.9, "scenes": 20})
    svc._cx_save_reg(reg)
    before = {(x.key, x.time, x.label, x.ts) for x in svc._cx_store()}
    old = svc._cx_labels_path().read_bytes()

    assert svc.concepts_split() == 13 and svc.concepts_split() == 0       # once
    svc.concepts_relearn()
    assert {(x.key, x.time, x.label, x.ts) for x in svc._cx_store()} == before       # every mark kept, as it was
    assert all(x.profile.endswith("--vr") == x.scene_id.startswith("v") for x in svc._cx_store())
    c = {(x["name"], x["vr"]): x for x in svc.concepts()}
    assert set(c) == {("Both", False), ("Both", True), ("Only VR", True), ("Only flat", False)}
    assert (c["Both", False]["yes"], c["Both", False]["no"], c["Both", True]["yes"], c["Both", True]["no"]) == (6, 6, 4, 4)
    assert c["Both", False]["trained"] and c["Both", True]["trained"] and not c["Only VR", True]["trained"]
    assert c["Both", False]["accuracy"] is None and c["Both", False]["checks"] == 0      # it learned again: a new test
    assert c["Only flat", False]["accuracy"] == 0.9                       # no VR marks: nothing changed
    assert (svc._state_dir() / "concepts-before-vr-split" / "concept_labels.json").read_bytes() == old
    assert not any(v.get("relearn") for v in svc._cx_reg().values())


def test_a_split_cut_short_is_finished_next_time(svc, monkeypatch):
    from peaks.labels import LabelStore

    both = svc.concept_create("Both")["slug"]
    _marks(svc, both, "f", 1, range(6), 1)
    _marks(svc, both, "f", 3, range(6, 12), 0)
    _marks(svc, both, "v", 1, range(4), 1)
    svc.concept_train(both)
    n, move = len(svc._cx_store()), LabelStore.move
    monkeypatch.setattr(LabelStore, "move", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        svc.concepts_split()
    assert len(svc._cx_store()) == n
    monkeypatch.setattr(LabelStore, "move", move)
    assert svc.concepts_split() == 4 and len(svc._cx_store()) == n
    assert svc.concepts_relearn() == 2 and len(svc._cx_store().for_profile(both)) == 12


def test_a_lost_setting_never_mixes_them_again(svc, monkeypatch):
    _teach(svc, "From above", True)
    monkeypatch.setattr(type(svc), "_cx_vr_scenes", lambda self: frozenset())
    before = svc._cx_labels_path().read_bytes()
    assert svc.concepts_split() == 0 and svc._cx_labels_path().read_bytes() == before


def test_each_side_has_its_own_patterns(svc):
    svc.run_concept_groups(bank="vr")
    assert svc.concept_groups()["at"] is None                             # the flat list wasn't touched
    g = svc.concept_groups(bank="vr")["group"]
    assert all(x["scene_id"].startswith("v") for x in g["items"])
    svc.run_concept_groups()
    f = svc.concept_groups()["group"]
    assert all(x["scene_id"].startswith("f") for x in f["items"])
    out = svc.concept_group_name(g["id"], "Close", bank="vr")
    assert out["slug"] == "close--vr" and svc.concept_groups()["group"]["id"] == f["id"]
    assert all(x["scene_id"].startswith("v") for x in out["round"])
    svc.concept_group_undo(bank="vr")
    assert svc.concepts() == [] and svc.concept_groups(bank="vr")["group"]["id"] == g["id"]
    late = f["items"][0]["scene_id"]                                  # tagged VR after the patterns were found
    svc._cx_vr_scenes = lambda: frozenset([late, *(f"v{i}" for i in range(N))])
    now = svc.concept_groups()["group"]
    assert now["id"] == f["id"] and late not in {x["scene_id"] for x in now["items"]}
    svc.concept_group_name(f["id"], "Close")
    assert late not in {x.scene_id for x in svc._cx_store()}
    with pytest.raises(ValueError):
        svc._cg_bank("../x")


def test_explanations_use_the_scenes_own_side(svc):
    a, b = _teach(svc, "Flat one", False), _teach(svc, "VR one", True)
    rows = svc._catalogue_all()
    names, pos, Z = svc._arb_concept_table(rows)
    assert names == ["Flat one"] and set(pos) == {f"f{i}" for i in range(N)}
    names, pos, _ = svc._arb_concept_table(rows, vr=True)
    assert names == ["VR one"] and set(pos) == {f"v{i}" for i in range(N)}
    assert [s for s, _ in svc._hl_concepts()] == [a] and b not in svc.concept_scene_scores(a)


def test_the_routes_know_the_side(svc, monkeypatch):
    from fastapi.testclient import TestClient
    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)

    c = TestClient(app_mod.create_app(svc.cfg))
    r = c.post("/api/concepts", json={"name": "Close", "vr": True}).json()
    assert r["vr"] and r["slug"] == "close--vr"
    assert all(x["scene_id"].startswith("v") for x in c.get("/api/concepts-random?n=8&vr=true").json())
    assert all(x["scene_id"].startswith("v") for x in c.get("/api/concepts/close--vr/teach?n=6").json())
    assert c.get("/api/concept-groups?bank=nope").status_code == 400
    assert c.delete("/api/concepts/close--vr").json() == {"deleted": "close--vr"}


# --- in the player -------------------------------------------------------------------------

def _files(d):
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in d.rglob("*") if p.is_file() and "concept" in str(p.relative_to(d))}


def test_a_scenes_strips_show_where_its_concepts_are(svc, monkeypatch):
    a, b = _teach(svc, "From above", False, 1), _teach(svc, "From above", True, 2)
    before = _files(svc._state_dir())
    monkeypatch.setattr(type(svc), "index", lambda *a, **k: pytest.fail("a scene's strips never load the library"))
    for sid, slug, look in (("f20", a, 1), ("v20", b, 2)):
        d = svc.scene_concepts(sid)
        assert d["ready"] and d["vr"] == sid.startswith("v") and d["key"] == f"k{sid}" and len(d["times"]) == F
        assert [s["slug"] for s in d["strips"]] == [slug]                  # its own side's only
        (frm, to, best, sure), = d["strips"][0]["spans"]
        assert abs(frm - look * 20) <= 6 and abs(to - (look + 1) * 20) <= 6 and frm <= best <= to and sure > 0.6
    assert _files(svc._state_dir()) == before
    svc._index = {}
    assert svc.scene_concepts("f20") == {"ready": False, "vr": False, "key": None, "times": [], "strips": []}


def test_only_the_strongest_and_none_that_need_more_examples(svc, monkeypatch):
    for i in range(7):
        _teach(svc, f"Look {i}", False, 1)
    svc.concept_create("Untaught")
    assert len(svc.scene_concepts("f20")["strips"]) == 5
    monkeypatch.setattr("peaks.web.concepts.reliability", lambda *a, **k: "needs more examples")
    assert svc.scene_concepts("f20")["strips"] == []


def test_a_stretch_survives_a_dip_but_not_a_doubtful_lone_frame():
    from peaks.web.concepts import _stretches

    t = np.arange(12) * 8.0
    p = np.array([0, 0, .9, .9, .3, .9, .9, 0, 0, 0, .7, 0])
    assert [(a, b) for a, b, *_ in _stretches(t, p)] == [(12.0, 52.0)]
    assert _stretches(t, np.zeros(12)) == [] and _stretches(t[:1], np.array([.95]))[0][2] == 0.0


def test_a_mark_from_the_player_lands_on_the_frame_and_side_and_undo_restores(svc, monkeypatch):
    from fastapi.testclient import TestClient
    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)
    c = TestClient(app_mod.create_app(svc.cfg))
    say = lambda sid, **k: c.post(f"/api/scene/{sid}/concept-mark", json=k)
    marks = lambda: {(x.profile, x.key, x.time): x.label for x in svc._cx_store()}
    a = say("v3", name="Close up", t=21.2, label=1).json()
    assert a["vr"] and a["t"] == 22.0 and marks() == {("close-up--vr", "kv3", 22.0): 1}
    b = say("f3", name="Close up", t=0, label=0).json()
    assert not b["vr"] and marks()[("close-up", "kf3", 0.0)] == 0
    again = say("v3", name="close up", t=21.9, label=0).json()              # you changed your mind …
    assert marks()[("close-up--vr", "kv3", 22.0)] == 0 and not again["undo"]["made"]
    say("v3", undo=again["undo"])                                        # … and back
    assert marks()[("close-up--vr", "kv3", 22.0)] == 1
    say("v3", undo=a["undo"])
    assert [x["slug"] for x in svc.concepts()] == ["close-up"]           # the concept it made goes with its only mark
    assert say("nope", name="x", t=0, label=1).status_code == 404 and say("v3", name=" ", t=0, label=1).status_code == 400
    assert say("v3", name="x", t=0, label=5).status_code == 400 and [x["slug"] for x in svc.concepts()] == ["close-up"]
    assert len(c.get("/api/scene/v3/concepts").json()["times"]) == F
