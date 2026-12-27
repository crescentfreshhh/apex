"""Discover's Positions, Outfits and Body types: the room played down (peaks.web.cxgroups)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from fakestash import FakeStash  # noqa: E402
from test_highlights import EXC, LEG, _sc  # noqa: E402

N, F, D = 480, 24, 512
POS, WORN, BUILDS = 5, list(range(6)), list(range(3))


def _unit(m):
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


@pytest.fixture(params=["", "vr"])
def lib(request, tmp_path, monkeypatch):
    """480 scenes, each in a room of its own that's far stronger than the position, the
    outfit or the build in it. Two scenes of the other side must never turn up."""
    import peaks.web.service as svc_mod
    from peaks.config import Config
    from peaks.search import SearchIndex

    side = request.param
    who = lambda i: 100 * (i % 3) + i // 3 % 41  # noqa: E731 — builds go by performer; each has a few scenes
    tags = lambda vr: {"tags": ["Virtual Reality"]} if vr else {}  # noqa: E731
    sc = {str(i): _sc(LEG if i % 2 else EXC, [(f"p{who(i)}", f"N{who(i)}")], studio=f"S{i % 9}", **tags(bool(side) == (i < N))) for i in range(N + 2)}
    stash = FakeStash(sc)
    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "cache"), str(tmp_path / "models")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    s = svc_mod.Service(cfg)
    r = np.random.default_rng(4)
    g = lambda *n: _unit(r.standard_normal((*n, D)))  # noqa: E731
    pos, rooms = g(POS), g(24)
    s.pos = np.stack([np.repeat(r.choice(POS, 4, replace=False), F // 4) for _ in sc])           # which position, when
    s.worn, s.build = np.arange(len(sc)) // 3 % len(WORN), np.arange(len(sc)) % 3
    s.room = r.integers(24, size=len(sc))
    shape = _unit(np.random.default_rng(8).standard_normal((3, D)))
    cloth = _unit(np.random.default_rng(7).standard_normal((len(WORN), D)))
    main = np.concatenate([2.5 * rooms[s.room[i]] + g() + 0.5 * cloth[s.worn[i]] * (np.arange(F) < 16)[:, None] + 0.7 * shape[s.build[i]] + 0.7 * pos[s.pos[i]] + 0.4 * g(F) for i in range(len(sc))])
    def index(name, m, late):
        idx = SearchIndex(None, name)
        idx.matrix = _unit(m).astype(np.float32)
        idx.times = np.tile(np.arange(F, dtype=np.float32) * 2.0 + late, len(sc))
        idx.keys, idx.scene_ids = [f"k{x}" for x in sc for _ in range(F)], [x for x in sc for _ in range(F)]
        idx._key_rows = {f"k{x}": (i * F, (i + 1) * F) for i, x in enumerate(sc)}
        idx.key_meta = {f"k{x}": {"scene_id": x} for x in sc}
        return idx

    a = index("m", main, 0.0)
    s._index = {s._model_name(): a}                    # no text-search model: none of these lists needs it
    monkeypatch.setattr(svc_mod.Service, "index", lambda self, model=None: a)
    monkeypatch.setattr(svc_mod.Service, "_clip_name", lambda self: "c")
    monkeypatch.setattr(svc_mod.Service, "has_clip_index", lambda self: False)
    s.side = side
    return s


def position(s, x):
    return int(s.pos[int(x["scene_id"]), int(x["t"] // 2)])


TRUTH = {"acts": (position, POS), "wear": (lambda s, x: int(s.worn[int(x["scene_id"])]) if x["t"] < 32 else len(WORN), len(WORN)), "body": (lambda s, x: int(s.build[int(x["scene_id"])]), len(BUILDS))}


def clear(s, bank, of):
    """What has a batch of its own: at least 8 in 10 of what it shows, from many rooms."""
    out = []
    for g in s._cg_state(bank)["groups"]:
        n = np.bincount([of(s, x) for x in s._cg_frames(g["items"][:24])])
        if n.max() >= 0.8 * n.sum() and len({int(s.room[int(x[2])]) for x in g["items"][:24]}) >= 8:
            out.append(int(n.argmax()))
    return out


@pytest.mark.parametrize("src", list(TRUTH))
def test_each_list_finds_what_the_room_drowns_out(lib, src):
    of, many = TRUTH[src]
    lib.run_concept_groups(bank=lib.side)
    lib.run_concept_groups(bank=src + lib.side)
    assert set(clear(lib, src + lib.side, of)) - {many} == set(range(many)) > set(clear(lib, lib.side, of))
    for g in lib._cg_state(src + lib.side)["groups"]:
        sids = [x[2] for x in g["items"]]
        assert len(set(sids)) == len(sids) and max(map(int, sids)) < N          # one a scene, this side only


@pytest.mark.parametrize("src", list(TRUTH))
def test_named_and_blacklisted_stay_gone_here_and_undo_brings_them_back(lib, src):
    bank, (of, _) = src + lib.side, TRUTH[src]
    lib.run_concept_groups(bank=bank)
    before = clear(lib, bank, of)
    a = lib.concept_groups(bank=bank)["group"]
    lib.concept_group_name(a["id"], "one", bank=bank)
    b = lib.concept_groups(bank=bank)["group"]
    lib.concept_group_blacklist(b["id"], bank=bank)
    lib.concept_group_undo(bank=bank)
    assert lib.concept_groups(bank=bank)["group"]["id"] == b["id"]
    lib.concept_group_blacklist(b["id"], bank=bank)
    lib.run_concept_groups(bank=bank)
    gone, after = {of(lib, a["items"][3]), of(lib, b["items"][3])}, clear(lib, bank, of)
    assert before and not gone & set(after)


@pytest.mark.parametrize("src", list(TRUTH))
def test_a_frame_you_point_at_starts_a_batch_from_other_scenes(lib, src):
    bank, (of, _) = src + lib.side, TRUTH[src]
    lib.run_concept_groups(bank=bank)
    before = lib.concept_groups(bank=bank)
    me = {"scene_id": "7", "t": 20.0}
    lib.run_concept_groups(bank=bank, like=("7", 20.0))
    now = lib.concept_groups(bank=bank)
    g = now["group"]
    assert now["left"] == before["left"] + 1 and g["like"] == src and lib.concepts() == []       # nothing marked
    assert np.mean([of(lib, x) == of(lib, me) for x in g["items"]]) >= 0.8
    assert len({x["scene_id"] for x in g["items"]}) == len(g["items"])
    lib.run_concept_groups(bank=bank)
    assert lib.concept_groups(bank=bank)["group"]["id"] == g["id"]                               # still first
    lib.concept_group_name(g["id"], "pointed at", bank=bank)
    assert [(c["name"], c["bucket"]) for c in lib.concepts()] == [("pointed at", {"acts": "action", "wear": "outfit", "body": "looks"}[src])]
    lib.concept_bucket("pointed at", None)                                                        # one you have already keeps what you said
    g = lib.concept_groups(bank=bank)["group"]
    lib.concept_group_name(g["id"], "pointed at", bank=bank)
    assert lib.concepts()[0]["bucket"] is None


def test_every_frame_of_every_scene_and_every_moment_counts(lib, monkeypatch):
    """The best frame wins even if the groups weren't learned from it, and a moment you
    liked or saved is always among those they are learned from."""
    seen, kept = {}, type(lib)._cg_every_frame
    monkeypatch.setattr("peaks.web.cxgroups.SAMPLE_ALL", N * 2)
    monkeypatch.setattr(type(lib), "_saved_markers", lambda self, name: [{"scene_id": "5", "seconds": 21.0}])
    apart = type(lib)._cg_apart

    def look(idx, sk, raw, which, *a):
        seen["learned"] = [(int(w), tuple(np.round(v[:4], 3))) for w, v in zip(which, raw)]
        return apart(idx, sk, raw, which, *a)

    def every(self, view, C, scenes, spans, *a, **k):
        x, see = view
        seen["read"] = []

        def count(M, w):
            seen["read"].append(len(M))                    # (from several threads)
            return see(M, w)
        out = kept(self, (x, count), C, scenes, spans, *a, **k)
        seen["read_all"] = sum(seen["read"])
        return out
    monkeypatch.setattr(type(lib), "_cg_apart", staticmethod(look))
    monkeypatch.setattr(type(lib), "_cg_every_frame", every)
    lib.run_concept_groups(bank="acts" + lib.side)
    assert seen["read_all"] == N * F
    assert sum(w == 5 for w, _ in seen["learned"]) == 3                # two of its own, and the moment


@pytest.mark.parametrize("src", list(TRUTH))
def test_scenes_already_marked_for_the_concept_are_left_out(lib, src):
    from peaks.labels import LabelStore

    bank = src + lib.side
    lib.run_concept_groups(bank=bank, like=("7", 20.0))
    first = lib._cg_state(bank)["groups"][0]
    lib.run_concept_groups(bank=bank, like=("7", 20.0), skip="nothing-marked")
    assert lib._cg_state(bank)["groups"][0]["items"] == first["items"]               # no marks: the same batch
    done = first["items"][:30]
    with LabelStore.editing(lib._cx_labels_path()) as s:
        for n, (key, t, sid) in enumerate(done):
            s.add(key, t, n % 2, "mine", scene_id=sid)
    lib.run_concept_groups(bank=bank, like=("7", 20.0), skip="mine")
    g = lib._cg_state(bank)["groups"][0]
    assert len(g["items"]) >= 12 and not {x[2] for x in done} & {x[2] for k in ("items", "edge", "far") for x in g[k]}
    before = len(lib._cg_state(bank)["groups"])
    with LabelStore.editing(lib._cx_labels_path()) as s:
        for i in range(N - 5):
            s.add(f"k{i}", 0.0, 1, "mine", scene_id=str(i))
    with pytest.raises(RuntimeError, match="haven't marked"):
        lib.run_concept_groups(bank=bank, like=("7", 20.0), skip="mine")
    assert len(lib._cg_state(bank)["groups"]) == before


def test_look_again_learns_from_other_frames(lib, monkeypatch):
    drawn, sample = [], type(lib)._cg_sample

    def look(*a):
        out = sample(*a)
        drawn.append(set(out[0].tolist()))
        return out
    monkeypatch.setattr("peaks.web.cxgroups.SAMPLE_ALL", N * 2)
    monkeypatch.setattr(type(lib), "_cg_sample", staticmethod(look))
    for bank in (lib.side, "acts" + lib.side):
        for _ in range(3):
            lib.run_concept_groups(bank=bank)
        a, b, c = drawn[-3:]
        assert a != b != c != a


def test_the_page_starts_it_and_reading_changes_nothing(lib, monkeypatch):
    import time

    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: lib)
    c = TestClient(app_mod.create_app(lib.cfg))
    bank = "acts" + lib.side
    assert c.get(f"/api/concept-groups?bank={bank}").json()["group"] is None and not lib._cg_path(bank).exists()
    assert c.post("/api/concept-groups/like", json={"t": 3}).status_code == 400
    assert c.post("/api/concept-groups/more", json={"id": "gone", "bank": bank}).status_code == 404
    assert c.post("/api/concept-groups/like", json={"scene_id": "7", "t": 30, "bank": "nope"}).status_code == 400
    assert c.post("/api/concept-groups/like", json={"scene_id": "7", "t": 30, "bank": bank}).status_code == 200
    for _ in range(100):
        d = c.get(f"/api/concept-groups?bank={bank}").json()
        if d["job"]["status"] != "running":
            break
        time.sleep(0.1)
    assert d["group"] and d["group"]["like"] == "acts", d["job"]


def test_a_big_library_gets_more_than_a_hundred_positions_rare_ones_too():
    from peaks.web import cxgroups as G

    r = np.random.default_rng(5)
    g = lambda *n: _unit(r.standard_normal((*n, 128)))  # noqa: E731
    many, scenes = 140, 3000
    often = 1 / np.arange(1, many + 1)
    is_ = np.stack([r.choice(many, 3, replace=False, p=often / often.sum()) for _ in range(scenes)])
    what, which = np.repeat(is_.ravel(), 5), np.repeat(np.arange(scenes), 15)
    X = _unit(g(many)[what] + 0.7 * g(len(what))).astype(np.float32)
    rare = [p for p in range(many) if 12 <= (is_ == p).any(axis=1).sum() < 40]
    assert len(rare) >= 20

    def found(k):
        groups = G.ConceptGroupsMixin._cg_apart_groups(X, which, k, 0, G.OWN_SAME["acts"])
        n = [np.bincount(what[m], minlength=many) for m in groups]
        return {int(b.argmax()) for b in n if b.max() >= 0.8 * b.sum()}, len(groups)

    few, _ = found(100)
    lots, n = found(int(np.clip(10_000 // G.SCENES_PER_MORE["acts"], *G.OWN["acts"])))
    assert len(few) < 100 < 125 <= len(lots) and n <= 1.5 * many
    assert len(lots & set(rare)) >= 0.8 * len(rare)
    assert {k: int(np.clip(500 // G.SCENES_PER_MORE[k], *G.OWN[k])) for k in ("acts", "wear")} == {"acts": 100, "wear": 100}


@pytest.mark.parametrize("src", list(TRUTH))
def test_it_says_how_many_moments_it_read(lib, src):
    bank = src + lib.side
    assert lib.concept_groups(bank=bank)["read"] is None
    lib.run_concept_groups(bank=bank)
    assert lib.concept_groups(bank=bank)["read"] == {"frames": N * F, "scenes": N}            # this side only


def test_a_position_that_fills_a_scene_isnt_taken_for_its_room():
    from peaks.web.cxgroups import _room

    r = np.random.default_rng(2)
    room, a, b = _unit(r.standard_normal((3, 256)))
    for long in (12, 32, 52):                          # of 64 frames
        M = room + 0.6 * np.where(np.arange(64)[:, None] < long, a, b) + 0.3 * _unit(r.standard_normal((64, 256)))
        M[[3, 40]] = 3 * _unit(r.standard_normal((2, 256)))              # a title, a black frame
        left = M[0] - _room(M)
        assert left @ a > 0.2 and left @ b < -0.2      # either one, however long it lasts
    M = np.repeat(room[None], 30, axis=0) + 0.01 * r.standard_normal((30, 256))
    M[7] = 5 * a
    assert abs((_room(M) - M.mean(axis=0)) @ a) < 0.1  # one odd frame isn't half a scene
    assert np.allclose(_room(M[:3]), M[:3].mean(axis=0))


def test_only_frames_that_fit_are_in_a_position(lib):
    bank = "acts" + lib.side
    lib.run_concept_groups(bank=bank)
    both = 0
    for g in lib._cg_state(bank)["groups"]:
        p = [position(lib, {"scene_id": x[2], "t": x[1]}) for x in g["items"]]
        main = np.bincount(p).argmax()
        assert np.mean([x == main for x in p]) >= 0.9
        both += {x[1] < 32 for x in g["items"]} == {True, False}
    assert both                                        # with clothes on and off alike


def test_positions_you_named_before_stay_gone(lib):
    """They were kept as frames less their scene's plain average."""
    bank = "acts" + lib.side
    m = lib.index("m").matrix.reshape(-1, F, D)[:N]
    sk = lib._hl_sketch_build(lib._model_name(), wait=True)
    low = _unit(m @ sk.proj)
    old = low - low.mean(axis=1, keepdims=True)
    st = lib._cg_state(bank)
    st["seen"] = [{"id": "old-0", "slug": "x", "at": 1.0, "centre": _unit(old[lib.pos[:N] == 1].mean(axis=0)).tolist()}]
    lib.run_concept_groups(bank=bank)
    left = set(clear(lib, bank, position))
    assert 1 not in left and len(left) >= POS - 1
    was = list(st["seen"][0]["centre"])
    lib.run_concept_groups(bank=bank)                  # once is enough
    assert st["seen"][0]["centre"] == was


# --- All patterns: four lists taking turns ---------------------------------------------------------

def test_all_patterns_takes_turns_between_four_kinds(lib):
    bank = "all" + lib.side
    assert lib.concept_groups(bank=bank)["group"] is None
    lib.run_concept_groups(bank=bank)
    parts = ["acts", "wear", "", "body"]
    count = lambda: {b: len(lib._cg_state(b + lib.side)["groups"]) for b in parts}  # noqa: E731
    was = count()
    d = lib.concept_groups(bank=bank)
    assert all(was.values()) and d["left"] == sum(was.values()) and d["read"]["frames"] == N * F and d["at"]
    kinds = []
    for _ in range(8):
        g = lib.concept_groups(bank=bank)["group"]
        kinds.append(g["kind"])
        lib.concept_group_blacklist(g["id"], bank=bank)
    assert kinds == ["acts", "wear", "look", "body"] * 2
    assert count() == {b: n - 2 for b, n in was.items()}                        # each from its own list


def test_every_button_in_all_patterns_acts_on_the_batchs_own_list(lib):
    bank = "all" + lib.side
    lib.run_concept_groups(bank=bank)
    a = lib.concept_groups(bank=bank)["group"]                                  # a position
    lib.concept_group_later(a["id"], bank=bank)
    assert lib._cg_state("acts" + lib.side)["groups"][-1]["id"] == a["id"]
    b = lib.concept_groups(bank=bank)
    assert b["group"]["kind"] == "wear" and b["undo"] == "new batch"
    r = lib.concept_group_name(b["group"]["id"], "stripes", bank=bank)
    seen = lib._cg_state("wear" + lib.side)["seen"]
    assert [s["slug"] for s in seen] == [r["slug"]] and r["yes"] == len(b["group"]["items"])
    assert r["round"]
    lib.concept_group_round(r["slug"], [{**x, "label": 0} for x in r["round"]], bank=bank)
    lib.concept_group_undo(bank=bank)                                           # the name and the round after it
    now = lib.concept_groups(bank=bank)
    assert now["group"]["id"] == b["group"]["id"] and now["undo"] is None
    assert not lib._cg_state("wear" + lib.side)["seen"] and not lib._cx_store().for_profile(r["slug"])
    with pytest.raises(LookupError):
        lib.concept_group_undo(bank=bank)
    with pytest.raises(LookupError):
        lib.concept_group_later("gone", bank=bank)


def test_looking_at_all_patterns_writes_nothing(lib):
    bank = "all" + lib.side
    lib.run_concept_groups(bank=bank)
    files = lambda: {p.name: p.stat().st_mtime_ns for p in lib._state_dir().glob("concept_groups*")}  # noqa: E731
    was = files()
    a, b = lib.concept_groups(bank=bank), lib.concept_groups(bank=bank)
    assert a == b and files() == was


def test_a_big_library_gets_more_whole_looks():
    from peaks.web import cxgroups as G

    r = np.random.default_rng(3)
    looks, k = _unit(r.standard_normal((450, 192))), np.repeat(np.arange(450), 40)
    X = _unit(looks[k] + 0.6 * _unit(r.standard_normal((len(k), 192)))).astype(np.float32)
    which, o = np.arange(len(k)) % 1200, np.argsort(np.arange(len(k)) % 1200, kind="stable")
    got = G.ConceptGroupsMixin._cg_apart_groups(X[o], which[o], int(np.clip(3600 // G.SCENES_PER_LOOK, *G.GROUPS)), 0, G.LOOK_SAME)
    assert len({int(np.bincount(k[o][m]).argmax()) for m in got if np.bincount(k[o][m]).max() >= 0.7 * len(m)}) > 400


# --- the wall ------------------------------------------------------------------------------------------

def test_the_wall_is_varied_one_a_scene_and_has_what_no_batch_shows(lib, monkeypatch):
    vr = lib.side == "vr"
    assert lib.concept_wall(24, vr=vr) == []                                     # nothing to pick from yet: it doesn't start any work
    lib._hl_sketch_build(lib._model_name(), wait=True)
    first = lib.concept_wall(24, vr=vr)
    assert len(first) == 24 and not any(x["odd"] for x in first)                 # no batches yet
    lib.run_concept_groups(bank="acts" + lib.side)
    # as if the last position had never had a batch
    st, gone = lib._cg_state("acts" + lib.side), POS - 1
    st["groups"] = [g for g in st["groups"] if np.bincount([position(lib, {"scene_id": x[2], "t": x[1]}) for x in g["items"]]).argmax() != gone]
    files = {p.name: p.stat().st_mtime_ns for p in lib._state_dir().glob("concept_groups*")}
    odd, rest = [], []
    for _ in range(6):
        w = lib.concept_wall(24, vr=vr)
        assert len({x["scene_id"] for x in w}) == len(w) == 24 and all(int(x["scene_id"]) < N for x in w)
        assert sum(x["odd"] for x in w) == 8 and any(x["odd"] for x in w[:3])     # a third, also of the first few
        for x in w:
            (odd if x["odd"] else rest).append(position(lib, x) == gone)
    assert np.mean(odd) > 2 * max(np.mean(rest), 1 / POS)
    assert {p.name: p.stat().st_mtime_ns for p in lib._state_dir().glob("concept_groups*")} == files
    assert {x["scene_id"] for x in lib.concept_wall(24, vr=vr)} != {x["scene_id"] for x in w}      # a fresh set each time

    m, at = lib.index("m"), lambda w: np.stack([m.matrix[int(x["scene_id"]) * F + int(x["t"] // 2)] for x in w])  # noqa: E731
    alike = lambda X: float((X @ X.T)[np.triu_indices(len(X), 1)].mean())  # noqa: E731
    r = np.random.default_rng(1)
    any24 = [alike(m.matrix[r.choice(N, 24, replace=False) * F + r.integers(F, size=24)]) for _ in range(20)]
    assert np.mean([alike(at(lib.concept_wall(24, vr=vr))) for _ in range(10)]) < np.mean(any24)


def test_what_one_of_them_has_is_a_batch_from_pictures_alone(lib):
    bank = "body" + lib.side
    lib.run_concept_groups(bank=bank)
    for g in lib._cg_state(bank)["groups"]:
        whose = [int(x[2]) for x in g["items"]]
        assert max(np.bincount([100 * (i % 3) + i // 3 % 41 for i in whose])) <= 2       # two scenes of hers at most
        assert g["names"] == []                                                         # nothing is suggested but what you named


def test_attributes_need_performers_named_in_stash_and_the_other_lists_dont(lib, monkeypatch):
    monkeypatch.setattr(type(lib), "_cg_who", lambda self, s, pool: (f"scene {s}",))
    with pytest.raises(RuntimeError, match="named in Stash"):
        lib.run_concept_groups(bank="body" + lib.side)
    bank = "all" + lib.side
    lib.run_concept_groups(bank=bank)
    lib._cg_state("wear" + lib.side)["groups"].clear()
    kinds = []
    for _ in range(4):
        g = lib.concept_groups(bank=bank)["group"]
        kinds.append(g["kind"])
        lib.concept_group_later(g["id"], bank=bank)
    assert kinds == ["acts", "look"] * 2


@pytest.mark.parametrize("src", ["wear", "body"])
def test_what_you_named_when_a_list_went_by_words_stays_gone(lib, src):
    from peaks.labels import LabelStore

    bank, (of, many) = src + lib.side, TRUTH[src]
    slug = lib.concept_create("mine", bool(lib.side))["slug"]
    with LabelStore.editing(lib._cx_labels_path()) as s:
        for i in [i for i in range(N) if of(lib, {"scene_id": str(i), "t": 4.0}) == 1][:20]:
            s.add(f"k{i}", 4.0, 1, slug, scene_id=str(i))
    st = lib._cg_state(bank)
    st["seen"] = [{"id": "old-1", "slug": slug, "at": 1.0, "centre": [0.0, 1.0, 0.0]}]
    lib.run_concept_groups(bank=bank)
    assert set(clear(lib, bank, of)) - {many} == set(range(many)) - {1}
    assert st["seen"][0]["slug"] == slug


def test_batches_and_names_made_from_words_are_gone_before_you_look_again(lib):
    import json

    bank = "body" + lib.side
    old = {"id": "a-1", "scenes": 20, "why": None, "names": ["blonde woman"], "items": [["k1", 2.0, "1"]], "edge": [], "far": [], "centre": [1.0, 0.0]}
    for b in (bank, "acts" + lib.side):
        p = lib._cg_path(b)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"at": 5.0, "groups": [old], "seen": [{"id": "x", "slug": "mine", "centre": [1.0]}, {"id": "y", "black": True, "centre": [1.0]}]}))
    was = lib._cg_path(bank).read_bytes()
    d = lib.concept_groups(bank=bank)
    assert d["group"] is None and d["at"] is None and lib._cg_path(bank).read_bytes() == was
    assert [s["id"] for s in lib._cg_state(bank)["seen"]] == ["x"]
    g = lib.concept_groups(bank="acts" + lib.side)["group"]
    assert g["id"] == "a-1" and g["names"] == []                   # the batch is fine; the name wasn't yours
    lib.concept_create("Blonde woman", bool(lib.side))
    assert lib.concept_groups(bank="acts" + lib.side)["group"]["names"] == ["blonde woman"]


# --- your own words, to look at -----------------------------------------------------------------------

def test_typing_shows_frames_and_saves_nothing(lib, monkeypatch):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    clip, asked = lib.index(), []
    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: lib)
    monkeypatch.setattr(type(lib), "_cx_load_clip", lambda self, c: False)
    c = TestClient(app_mod.create_app(lib.cfg))
    at = {"vr": str(bool(lib.side)).lower()}
    d = c.get("/api/concepts-try", params={"q": "red heels", **at}).json()
    assert d["items"] == [] and "CLIP" in d["why"]                                 # it says what's missing
    lib._index["c"] = clip
    want = _unit(clip.matrix.reshape(-1, F, D)[:N][lib.pos[:N] == 2].mean(axis=0) - clip.matrix[:N * F].mean(axis=0))

    def words(self, text, neg_weight=0.5, template=False):
        asked.append(text)
        return want
    monkeypatch.setattr(type(lib), "_clip_query_vector", words)
    before = sorted(p.name for p in lib._cg_path("").parent.glob("concept*"))
    d = c.get("/api/concepts-try", params={"q": " red  heels -blue ", "n": 24, **at}).json()
    more = c.get("/api/concepts-try", params={"q": "red heels", "n": 24, "skip": 24, **at}).json()
    sids = [x["scene_id"] for x in d["items"] + more["items"]]
    assert asked[0] == "red heels -blue" and d["more"] and d["of"] == [N, N]
    assert len(set(sids)) == 48 and max(map(int, sids)) < N                         # one a scene, this side only
    assert np.mean([position(lib, x) == 2 for x in d["items"]]) >= 0.9 and all(x["thumb"] for x in d["items"])
    assert lib.concepts() == [] and sorted(p.name for p in lib._cg_path("").parent.glob("concept*")) == before
    assert c.get("/api/concepts-try", params={"q": "  "}).status_code == 400


def test_no_list_of_words_is_left():
    import pathlib

    import peaks

    src = pathlib.Path(peaks.__file__).parent
    assert not (src / "vocab.py").exists()
    for p in src.rglob("*.py"):
        assert "DEFAULT_VOCAB" not in p.read_text() and "vocab.txt" not in p.read_text(), p


@pytest.mark.parametrize("src", ["acts", "wear", "", "body"])
def test_the_same_batches_on_one_core_and_on_many_and_how_long_each_step_took(lib, monkeypatch, src):
    bank, was = src + lib.side, None
    for n in ("1", "4", "18"):
        monkeypatch.setenv("PEAKS_CORES", n)
        lib._cg_state(bank).update(groups=[], turn=0, later=[])
        lib.run_concept_groups(bank=bank)
        got = [{k: v for k, v in g.items() if k != "id"} for g in lib._cg_state(bank)["groups"]]
        assert got and (was is None or got == was)
        was = got
    took = lib.concept_groups(bank=bank)["took"]
    assert took["cores"] == 18 and 0 <= took["read"] <= 1 and took["steps"]
    assert abs(sum(took["steps"].values()) - took["s"]) <= 0.1 * len(took["steps"]) + 0.5
    if src == "acts":
        both = lib.concept_groups(bank="all" + lib.side)["took"]
        assert [x["what"] for x in both["lists"]] == ["positions"] and both["s"] == took["s"]


@pytest.mark.parametrize("src", list(TRUTH))
def test_more_like_it_goes_on_through_the_scenes_a_screen_at_a_time(lib, src):
    from peaks.web import cxgroups

    bank = src + lib.side
    lib.run_concept_groups(bank=bank)
    usual = lib.concept_groups(bank=bank)["group"]
    assert usual["ahead"] is None and usual["past"] == 0
    with pytest.raises(ValueError):
        lib.concept_group_more(usual["id"], 24, bank=bank)                    # only from a frame you pointed at
    lib.run_concept_groups(bank=bank, like=("7", 20.0))
    whole = [tuple(x[:2]) for x in lib._cg_state(bank)["groups"][0]["items"]]
    assert len({k for k, _ in whole}) == len(whole) <= cxgroups.KEEP_LIKE and (src == "body" or len(whole) > cxgroups.KEEP_FRAMES)
    g = lib.concept_groups(9, bank=bank)["group"]
    screens = [g]
    while g["ahead"] > 9:
        lib.concept_group_more(g["id"], 9, bank=bank)
        g = lib.concept_groups(9, bank=bank)["group"]
        assert g["id"] == screens[0]["id"] and g["past"] + g["ahead"] == len(whole)
        screens.append(g)
    assert [(x["key"], x["t"]) for s in screens for x in s["items"]] == whole and len(screens) > 3
    with pytest.raises(ValueError):
        lib.concept_group_more(g["id"], 9, bank=bank)
    for s in screens[-2:1:-1]:                                                # Undo: a screen back each time
        assert lib.concept_groups(bank=bank)["undo"] == "more like this"
        lib.concept_group_undo(bank=bank)
        assert lib.concept_groups(9, bank=bank)["group"] == s
    lib.run_concept_groups(bank=bank)                                         # looking again leaves you where you were
    assert lib.concept_groups(9, bank=bank)["group"] == screens[2]
    lib.concept_group_later(g["id"], bank=bank)
    assert lib.concept_groups(bank=bank)["group"]["id"] != g["id"]
    lib.concept_group_undo(bank=bank)
    out = lib.concept_group_name(g["id"], "third", n=9, bank=bank)            # only what's on screen
    marked = {(x.key, x.time) for x in lib._cx_store().for_profile(out["slug"]) if x.label}
    assert marked == {(x["key"], x["t"]) for x in screens[2]["items"]}
    lib.concept_group_undo(bank=bank)
    assert lib.concept_groups(9, bank=bank)["group"] == screens[2] and lib.concepts() == []


def test_more_like_it_in_all_patterns_stays_with_that_batch(lib):
    every = "all" + lib.side
    lib.run_concept_groups(bank="acts" + lib.side)
    lib.run_concept_groups(bank="wear" + lib.side)
    lib.run_concept_groups(bank="wear" + lib.side, like=("7", 20.0))
    lib._cg_state(every)["turn"] = 1
    g = lib.concept_groups(9, bank=every)["group"]
    assert g["like"] == "wear"
    for past in (9, 18):
        lib.concept_group_more(g["id"], 9, bank=every)
        now = lib.concept_groups(9, bank=every)["group"]
        assert now["id"] == g["id"] and now["past"] == past
    for past in (9, 0):
        lib.concept_group_undo(bank=every)
        now = lib.concept_groups(9, bank=every)["group"]
        assert now["id"] == g["id"] and now["past"] == past
    assert now == g and lib.concept_groups(bank=every)["undo"] is None


# --- who and where take turns in a batch ------------------------------------------------------

def test_nobody_twice_while_somebody_new_is_left():
    from peaks.web.cxgroups import take_turns

    casts = [("a", "x"), ("a", "y"), ("a",), ("b",), ("c", "a"), ("d",), ("e",), ("b", "d")]
    got = take_turns(casts).tolist()
    assert got[:4] == [0, 3, 5, 6] and sorted(got) == list(range(8))              # other co-stars don't make her someone new
    near = np.zeros((8, 8), bool)
    near[0, 3] = near[3, 0] = True
    got = take_turns(casts, near).tolist()
    assert got[:4] == [0, 5, 6, 3]                                                # the same place comes later, but before anyone's second
    assert take_turns([("a",)] * 5).tolist() == list(range(5))                    # one performer: all still there, clearest first
    long = take_turns([(f"p{i % 7}",) for i in range(300)], np.eye(300, dtype=bool))
    assert sorted(long.tolist()) == list(range(300)) and len({i % 7 for i in long[:7].tolist()}) == 7


@pytest.mark.parametrize("src", list(TRUTH))
def test_a_page_shows_as_many_performers_as_it_can(lib, src):
    bank = src + lib.side
    lib.run_concept_groups(bank=bank)
    rows = lib._cg_side(lib.index(), bool(lib.side))
    for g in lib._cg_state(bank)["groups"]:
        cast = [frozenset(lib._cg_who(x[2], rows)) for x in g["items"]]
        new = len(set(cast))
        first = cast[:min(24, new)]
        assert len(set(first)) == len(first)


def test_the_first_half_minute_is_the_start_of_a_scene_in_positions(lib, monkeypatch):
    got = {}
    kept = type(lib)._cg_doubt

    def doubt(show, sids, which, pool, ends, raw):
        got.setdefault("ends", ends.mean())
        return kept(show, sids, which, pool, ends, raw)
    monkeypatch.setattr(type(lib), "_cg_doubt", staticmethod(doubt))
    ends = {}
    for b in ("acts", "wear"):
        got.clear()
        lib.run_concept_groups(bank=b + lib.side)
        ends[b] = got["ends"]
    assert ends["acts"] > ends["wear"] > 0


def test_positions_from_all_sorts_of_places_come_first(lib):
    lib.run_concept_groups(bank="acts" + lib.side)
    g = [x for x in lib._cg_state("acts" + lib.side)["groups"] if not x["why"]]
    assert g and g[0]["place"] == min(x["place"] for x in g)


def test_a_position_batch_knows_which_of_its_places_are_alike(lib):
    lib.run_concept_groups(bank="acts" + lib.side)
    for g in lib._cg_state("acts" + lib.side)["groups"]:
        assert len(g["spots"]) == len(g["items"])
        rooms = [int(lib.room[int(x[2])]) for x in g["items"]]
        by = {}
        for s, r in zip(g["spots"], rooms):
            by.setdefault(s, []).append(r)
        assert np.mean([max(v.count(x) for x in v) / len(v) for v in by.values()]) > .85          # (by chance: half of that or so)


def test_a_position_you_passed_on_tidied_gets_no_second_chance(lib):
    bank = "acts" + lib.side
    lib.run_concept_groups(bank=bank)
    a, b = [g["id"] for g in lib._cg_state(bank)["groups"][:2]]
    lib._cg_get(a, bank)[1]["few"] = .5                              # as one that was tidied has
    for g in (a, b):
        lib.concept_group_later(g, bank=bank)
    for s in lib._cg_state(bank)["later"]:
        s.pop("tidy", None)                                          # as passed on before Peaks kept that
    lib.run_concept_groups(bank=bank)
    assert sorted(bool(g.get("had")) for g in lib._cg_state(bank)["groups"] if g["again"]) == [False, True]


def test_quiet_attributes_arent_drowned_out_by_loud_ones():
    """60 things performers can have, the first ones far louder: batches must be about many of them, not a few."""
    from peaks.web.cxtraits import TraitsMixin

    r, P, T, D_ = np.random.default_rng(1), 1000, 60, 256
    W = _unit(r.standard_normal((T, D_)))
    has = r.random((P, T)) < r.uniform(.03, .2, T)
    H = (has * r.uniform(.7, 1.3, (P, T)) * 4 * np.arange(1, T + 1) ** -.5) @ W + r.standard_normal((P, D_)) * .5 / np.sqrt(D_)
    H = (H - H.mean(axis=0)).astype(np.float32)

    def about(H):
        U, found = _unit(H), set()
        for _, x in TraitsMixin._cg_alike(H, U):
            lift = has[np.argsort(-(U @ x["c"]))[:24]].mean(axis=0) - has.mean(axis=0)
            if lift.max() >= .5:
                found.add(int(lift.argmax()))
        return len(found)
    chance = (r.standard_normal((P, D_)) * .5 / np.sqrt(D_)).astype(np.float32)
    assert about(H @ TraitsMixin._cg_level(H, chance)) >= 2 * about(H) >= 2


def test_attributes_you_blacklisted_before_that_stay_gone(lib):
    bank = "body" + lib.side
    lib.run_concept_groups(bank=bank)
    st = lib._cg_state(bank)
    of = TRUTH["body"][0]
    g = st["groups"][0]
    kind = np.bincount([of(lib, x) for x in lib._cg_frames(g["items"][:24])]).argmax()
    lib.concept_group_blacklist(g["id"], bank=bank)
    st["even"] = False                                               # as one from before: seen in the old way
    lib.run_concept_groups(bank=bank)
    assert st["even"] and kind not in clear(lib, bank, of)
