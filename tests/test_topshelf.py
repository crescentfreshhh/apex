"""What makes a Merveilleuse: found when it's there, nothing when it isn't, and nothing else changes."""

import sys

import numpy as np
import pytest

pytest.importorskip("sklearn")

from peaks import picture as pq  # noqa: E402
from peaks import topshelf as ts  # noqa: E402
from test_highlights import _sc  # noqa: E402
from test_perf_review import FakeStash  # noqa: E402

LEG, MER = (100, 18), (100, 19)


# --- the comparing --------------------------------------------------------------------------

def _library(seed, n_top, plant, n=700, T=120, P=220):
    """Légendaires with 30 measurements and 90 concepts; performers have habits, upgrades cluster by performer,
    longer scenes show more and are upgraded more. Planted: measurement 0 and concept 40."""
    r = np.random.default_rng(seed)
    who = np.minimum(r.geometric(0.012, n) - 1, P - 1)
    length = r.integers(600, 3600, n).astype(float)
    V = (r.standard_normal((P, T)) * 0.35)[who] + r.standard_normal((n, T)) + (length[:, None] / 3600) * r.uniform(0, 1.5, T)
    V[:, 30:] = V[:, 30:] > r.uniform(0.3, 1.8, T - 30)
    V[r.random((n, T)) < 0.1] = np.nan
    p = (length / 3600 + 0.3) * np.exp(0.6 * r.standard_normal(P))[who]
    if plant:
        p = p * np.exp(1.3 * np.nan_to_num(V[:, 0]) + 1.8 * np.nan_to_num(V[:, 40]))
    top = np.zeros(n, bool)
    top[r.choice(n, n_top, replace=False, p=p / p.sum())] = True
    st = ts.strata_of(length, top)
    X = np.stack([ts.ranks(V[:, j], top, st) for j in range(T)], axis=1)
    return X, top, who, np.ones_like(X)


def _found(seed, n_top, plant):
    X, top, who, W = _library(seed, n_top, plant)
    return ts.findings(ts.compare(X, top, who, W, seed), n_top, len(np.unique(who[top])))


def test_what_is_planted_is_found():
    at25, at60 = [_found(s, 25, True) for s in range(12)], [_found(s, 60, True) for s in range(12)]
    assert {s for s, _ in at25 + at60} == {"sure"}
    assert sum(0 in f for _, f in at25) >= 9 and sum(0 in f for _, f in at60) == 12 and sum(40 in f for _, f in at60) >= 8
    assert sum(bool(set(f) - {0, 40}) for _, f in at25 + at60) <= 4
    assert _found(1, 10, True)[0] == "early"


def test_nothing_is_found_where_there_is_nothing():
    assert sum(bool(_found(100 + s, n, False)[1]) for s in range(15) for n in (25, 60)) <= 3


def test_too_few_say_nothing():
    X, top, who, W = _library(3, 9, True)
    assert ts.findings(ts.compare(X, top, who, W), 9, 9) == ("facts", [])


def test_one_performer_cannot_make_a_finding():
    X, top, who, W = _library(5, 30, False)
    k = np.flatnonzero(top)
    who, X = who.copy(), X.copy()
    who[k[:22]] = 999                                                      # 22 of the 30, all with it
    X[k[:22], 7] = 0.5
    assert 7 not in ts.findings(ts.compare(X, top, who, W), 30, len(np.unique(who[top])))[1]


def test_what_you_said_counts():
    X, top, who, W = _library(11, 14, True)
    k = np.flatnonzero(top)
    said = W.copy()
    said[np.ix_(k, np.arange(1, X.shape[1]))] = ts.UNTOLD                  # everywhere: it was measurement 0
    z0, z1 = ts.compare(X, top, who, W)["z"], ts.compare(X, top, who, said)["z"]
    assert z1[0] == pytest.approx(z0[0])
    # said on half of them only: those weigh more
    half = W.copy()
    half[k[X[k, 0] < np.nanmedian(X[k, 0])], 0] = ts.UNTOLD
    assert ts.compare(X, top, who, half)["far"][0] > ts.compare(X, top, who, W)["far"][0]


def test_the_list_has_to_earn_it():
    ok = bad = 0
    for s in range(10):
        a, need = ts.held_out(*_library(s, 40, True), seed=s)
        ok += a >= need
        a, need = ts.held_out(*_library(200 + s, 40, False), seed=s)
        bad += a >= need
    assert ok >= 8 and bad <= 2


# --- the light -------------------------------------------------------------------------------

def _still(tint=(1, 1, 1), low=0.1, high=0.8, edge=40.0, spot=False):
    x, y = np.meshgrid(np.linspace(-1, 1, 480), np.linspace(-1, 1, 270))
    lum = low + (high - low) / (1 + np.exp(-edge * (0.45 - np.abs(x)) if spot else -edge * x))
    return np.clip(lum[..., None] * np.asarray(tint, np.float32), 0, 1).astype(np.float32)


def test_light_reads_the_right_way():
    base = pq.light_of([_still()])
    assert pq.light_of([_still((1, 0.85, 0.6))])["warm"] > base["warm"] + 0.05 > pq.light_of([_still((0.7, 0.85, 1))])["warm"] + 0.1
    assert pq.light_of([_still(high=0.3, low=0.03)])["bright"] < base["bright"] - 0.15
    assert pq.light_of([_still(low=0.4, high=0.6)])["contrast"] < base["contrast"] - 0.3
    assert pq.light_of([_still(edge=60)])["hard"] > 2 * pq.light_of([_still(edge=4)])["hard"]
    assert pq.light_of([_still(spot=True)])["stand"] > 0.3 > pq.light_of([_still()])["stand"] + 0.2
    assert pq.light_of([_still((1, 0.5, 0.2))])["colour"] > base["colour"] + 0.1
    assert pq.light_of([np.zeros((270, 480, 3), np.float32)])["warm"] is None


# --- in Peaks ----------------------------------------------------------------------------------

@pytest.fixture
def lib(tmp_path, monkeypatch):
    """120 Légendaires and 30 Merveilleuses, every one by someone else; the Merveilleuses are lit warmer."""
    import peaks.web.service as svc_mod
    from peaks.config import Config

    r = np.random.default_rng(0)
    sc = {f"s{i}": {**_sc(MER if i < 30 else LEG, [(f"p{i}", f"Name {i}")], studio=f"S{i % 9}"), "duration": int(r.integers(900, 3000)), "path": f"/x/s{i}.mp4"} for i in range(150)}
    sc["vr"] = _sc(LEG, [("p1", "Name 1")], tags=["Virtual Reality"])
    sc["ex"] = _sc((100, 17), [("p2", "Name 2")])
    stash = FakeStash(sc)
    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "cache"), str(tmp_path / "models")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    s = svc_mod.Service(cfg)
    monkeypatch.setattr(svc_mod.Service, "_hl_loaded", lambda self, m: None)
    light = {}
    for row in sorted(s._catalogue_all(), key=lambda x: x["scene_id"]):              # (ids that aren't numbers are listed in any order: the same light every run)
        i = int(row["scene_id"][1:]) if row["scene_id"][1:].isdigit() else 999
        light[s._pic_key(row)] = {"v": 1, "bright": r.random(), "contrast": r.random(), "warm": r.random() + (0.9 if i < 30 else 0), "colour": r.random(), "hard": r.random(), "stand": r.random()}
    monkeypatch.setattr(svc_mod.Service, "_light_measures", lambda self: light)
    return s, stash


def test_the_page(lib):
    s, _ = lib
    d = s.topshelf()
    assert d["stale"] and not d["ready"] and d["n"] == 30 and d["others"] == 120       # VR isn't in it
    assert s.topshelf_run() and not s.topshelf_run()
    d = s.topshelf()
    assert not d["stale"] and d["stage"] == "sure" and [f["text"].split(" than")[0] for f in d["found"]] == ["Warmer light"]
    assert len(d["found"][0]["scenes"]) == 3 and len(d["scenes"]) == 30
    assert d["held"]["right"] >= d["held"]["need"] and 0 < len(d["list"]) <= 24
    assert any(w.startswith("Warmer light") for w in d["list"][0]["because"])
    ids = [x["scene_id"] for x in d["list"]]
    assert all(int(i[1:]) >= 30 for i in ids)
    got = s.catalogue(view="topshelf")
    assert [r["scene_id"] for r in got["items"]] == ids                                  # opened in Review, in the same order


def test_stays_legendaire_sticks(lib):
    s, _ = lib
    s.topshelf_run()
    a = s.topshelf()["list"][0]["scene_id"]
    s.topshelf_stays(a)
    assert a not in s.topshelf_ids() and s.topshelf()["stale"]
    s.topshelf_run()
    assert a not in s.topshelf_ids()
    s.topshelf_stays(a, False)
    s.topshelf_run()
    assert a in s.topshelf_ids()
    with pytest.raises(ValueError):
        s.topshelf_stays("s0")                                                           # a Merveilleuse


def test_answers_count_only_while_it_is_one(lib):
    s, stash = lib
    s.topshelf_why("s0", ["light", "action"])
    d = s.topshelf()
    assert d["said"]["light"] == 1 and d["answered"] == 1 and d["scenes"][0] == {**d["scenes"][0], "scene_id": "s0", "what": ["action", "light"]}
    s.grade_scene("s0", "legendaire")
    assert s.topshelf()["answered"] == 0
    s.grade_scene("s0", "merveilleuse")
    assert s.topshelf()["answered"] == 1
    s.topshelf_why("s0", [])
    assert s.topshelf()["answered"] == 0
    for bad in (("s40", ["light"]), ("vr", ["light"]), ("s0", ["money"])):
        with pytest.raises(ValueError):
            s.topshelf_why(*bad)
    with pytest.raises(LookupError):
        s.topshelf_why("nope", ["light"])


def test_random_light_makes_no_list(lib, monkeypatch):
    s, _ = lib
    r = np.random.default_rng(4)
    flat = {k: {**v, "warm": r.random()} for k, v in s._light_measures().items()}
    monkeypatch.setattr(type(s), "_light_measures", lambda self: flat)
    s.topshelf_run()
    d = s.topshelf()
    assert d["list"] == [] and d["found"] == [] and d["held"]["right"] < d["held"]["need"]


def test_nothing_else_changes(lib):
    s, _ = lib
    before = s.catalogue(limit=500)
    s.topshelf_run()
    s.topshelf_why("s0", ["light"])
    s.topshelf_stays("s40")
    after = s.catalogue(limit=500)
    assert [(r["scene_id"], r["suggest"], r["pred"]) for r in after["items"]] == [(r["scene_id"], r["suggest"], r["pred"]) for r in before["items"]]
    assert after["views"] == before["views"] and s.criteria_reasons() == {}


def test_reading_the_page_writes_nothing(lib, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    s, _ = lib
    monkeypatch.setattr(app_mod, "Service", lambda *a, **k: s)
    with TestClient(app_mod.create_app(None)) as c:
        c.get("/api/topshelf")
        was = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("topshelf*")}
        assert c.get("/api/topshelf").status_code == 200 and {p: p.stat().st_mtime_ns for p in tmp_path.rglob("topshelf*")} == was
        assert c.post("/api/topshelf/why", json={"scene_id": "s0", "what": ["light"]}).json()["what"] == ["light"]
        assert c.post("/api/topshelf/why", json={"scene_id": "s50", "what": ["light"]}).status_code == 400
        assert c.post("/api/topshelf/stays", json={"scene_id": "zz"}).status_code == 404


def test_light_is_measured_once_for_the_best_only(tmp_path, monkeypatch):
    import peaks.web.service as svc_mod
    from peaks.config import Config

    sc = {}
    for i, g in enumerate((LEG, MER, (100, 17), LEG)):
        f = tmp_path / f"{i}.mp4"
        if i != 3:
            f.write_bytes(b"x")
        sc[f"s{i}"] = {**_sc(g, [("p", "P")]), "path": str(f)}
    stash, cfg = FakeStash(sc), Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "cache"), str(tmp_path / "models")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    s, asked = svc_mod.Service(cfg), []

    def light(path):
        asked.append(path[-5:])
        if path.endswith("0.mp4"):
            raise RuntimeError("broken")
        return {"v": 1, "warm": 0.1}
    monkeypatch.setattr(pq, "light", light)
    assert s.picture_due()
    s.run_picture()
    assert asked == ["1.mp4", "0.mp4"] and not s.picture_due()                            # Merveilleuse first; the unreadable one isn't tried again
    (tmp_path / "0.mp4").write_bytes(b"longer")
    s.__dict__.pop("_light_todo_cache")
    assert s.picture_due()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


def test_upscaled_scenes_count_for_their_performer(lib, monkeypatch):
    s, stash = lib
    s.topshelf_run()
    was = s.topshelf()
    for v in stash.s.values():
        v["performers"], v["performers_detail"] = ["Upscale", *v["performers"]], [{"id": "up", "name": "Upscale"}, *v["performers_detail"]]
    s._catalogue_all(refresh=True)
    s._top_path().unlink() if hasattr(s, "_top_path") else None
    s.topshelf_run()
    d = s.topshelf()
    assert d["voices"] == was["voices"] and [f["text"] for f in d["found"]] == [f["text"] for f in was["found"]] and d["found"]
