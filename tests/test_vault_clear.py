"""Deleting what you turned down for the vault: only what you were shown, blind, and nothing learned is lost."""

import json
import re
import time

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from peaks.cache import EmbeddingCache  # noqa: E402
from test_catalogue import _triage_svc  # noqa: E402
from test_vault import EXC, LEG, MER, NONE, REJ, _open, _sc, lib  # noqa: E402,F401


@pytest.fixture
def v(lib, monkeypatch):  # noqa: F811
    """The vault's library, each scene's file known by what it's scanned as."""
    for x, r in lib.stash.s.items():
        r["fingerprint"] = f"k{x}"
    s = lib.s
    cache = EmbeddingCache(s.cfg.embedding.cache_dir)
    for x, (a, b) in lib.idx._key_rows.items():
        cache.save(x, s._model_name(), lib.idx.times[a:b], lib.idx.matrix[a:b], {"scene_id": x[1:]})
    monkeypatch.setattr(type(s), "highlights_warm", lambda self, wait=False: None)
    monkeypatch.setattr(type(s), "frame_jpeg", lambda self, path, t, size=320: b"jpeg")
    s._catalogue_all(refresh=True)
    s.vault_run()
    return lib


def _no(s, *sids):
    for x in sids:
        s.vault_no("group" if x == "trio" else "p" + x[1], x)


def _delete(s, *sids, job=None):
    d = s.vault_out(limit=200)
    return s.vault_out_delete(job, [i[:2] for i in d["ids"] if i[0] in sids], confirm=True)


def _listed(s):
    return {i[0] for i in s.vault_out()["ids"]}


def _blind(d):
    said = json.dumps(d).lower()
    hit = re.search(r'"tier"|"rating|o_counter|gendaire|exceptionnelle|merveilleuse|gradefolder|/lib/|"tags"|"score"|"seen"|"parts"|"above"|"why"|"prev"|rejected|unreviewed', said)
    assert not hit, said[max(0, hit.start() - 80):hit.end() + 40]


# --- the list -------------------------------------------------------------------------------------

def test_the_list_is_what_you_turned_down(v):
    s = v.s
    assert s.vault_out()["n"] == 0 and s.vault()["out"] == {"n": 0, "bytes": 0}
    _no(s, "s1x0", "s1x1", "s1x2", "s1x3", "s2x1", "s2x2")
    s.vault_answer("p1", "s1x4", "yes")
    s.vault_later("p1", "s1x5")
    d = s.vault_out()
    assert _listed(s) == {"s1x0", "s1x1", "s1x2", "s1x3", "s2x1", "s2x2"} and d["n"] == 6                  # every grade, and none
    assert d["bytes"] == s.vault()["out"]["bytes"] == sum(x["size"] for x in d["items"])
    s.grade_scene("s1x1", "merveilleuse")
    s.grade_scene("s1x2", "reject")                                                                          # that has a delete of its own
    s.vault_keep("s1x3")
    s.vault_answer("p2", "s2x1", "undo")
    assert _listed(s) == {"s1x0", "s2x2"}
    s.vault_keep("s1x3", False)
    assert _listed(s) == {"s1x0", "s1x3", "s2x2"}
    with pytest.raises(LookupError):
        s.vault_keep("s1x9")
    s.vault_keep("s1x3")
    s.vault_answer("p1", "s1x3", "undo"), _no(s, "s1x3")                                                       # said again: it's asked again
    assert "s1x3" in _listed(s)


def test_the_order_and_the_pages(v):
    s = v.s
    all_ = [f"s{p}x{k}" for p in (1, 2) for k in (5, 0, 7, 3)]
    _no(s, *all_)
    sizes = [x["size"] for x in s.vault_out("size")["items"]]
    assert sizes == sorted(sizes, reverse=True)
    assert [x["scene_id"] for x in s.vault_out("when")["items"]] == all_[::-1]
    who = [x["performers"][0] for x in s.vault_out("performer")["items"]]
    assert who == sorted(who)
    a, b = s.vault_out("size", 0, 5), s.vault_out("size", 5, 5)
    assert len(a["ids"]) == len(b["ids"]) == 8 and [x["scene_id"] for x in a["items"] + b["items"]] == [i[0] for i in a["ids"]]


def _wait(c, j):
    for _ in range(500):
        j = c.get(f"/api/jobs/{j['id']}").json()
        if j["status"] != "running":
            return j
        time.sleep(0.02)
    raise AssertionError("still running")


def test_blind_from_the_list_to_the_last_word(v, monkeypatch):
    import peaks.web.app as app_mod

    s = v.s
    _no(s, "s1x0", "s1x1", "s1x2", "s1x3", "s1x6", "trio")
    monkeypatch.setattr(app_mod, "Service", lambda *a, **k: s)
    with TestClient(app_mod.create_app(None)) as c:
        d = c.get("/api/vault/out").json()
        _blind(d), _blind(c.get("/api/vault/out?sort=when").json())
        assert d["n"] == 6 and all(x["pid"] for x in d["items"])
        items = [i[:2] for i in d["ids"]]
        assert c.post("/api/vault/out/delete", json={"items": items}).status_code == 409
        assert c.post("/api/vault/out/delete", json={"items": [], "confirm": True}).status_code == 400
        assert c.post("/api/vault/keep", json={"scene_id": "s1x6"}).json()["keep"] is True
        s.grade_scene("s1x1", "merveilleuse"), s.grade_scene("s1x2", "reject")
        s.vault_answer("p1", "s1x0", "undo")
        v.stash.s["s1x3"]["fingerprint"] = "another file"
        j = _wait(c, c.post("/api/vault/out/delete", json={"items": items, "confirm": True}).json())
        _blind(j)
        r = j["result"]
        assert r["deleted"] == 1 and r["ids"] == ["trio"] and sum(n for n, _ in r["stayed"]) == 5 and not r["failed"]
        assert {x for x in v.stash.s if x in {i[0] for i in items}} == {i[0] for i in items} - {"trio"}
        v.stash.caps["scenesDestroy"] = False
        s._caps_cache = None
        assert c.post("/api/vault/out/delete", json={"items": items, "confirm": True}).status_code == 501


# --- what may go -------------------------------------------------------------------------------------

def test_nothing_without_a_yes_or_unshown(v):
    s = v.s
    _no(s, "s1x1", "s1x2")
    with pytest.raises(PermissionError):
        s.vault_out_delete(None, [i[:2] for i in s.vault_out()["ids"]])
    r = s.vault_out_delete(None, [["s1x1", "made up"], ["s3x3", "x"], ["nowhere", "x"]], confirm=True)
    assert not r["deleted"] and sum(n for n, _ in r["stayed"]) == 3 and not [c for c in v.stash.calls if c[0] == "destroy"]
    assert s.delete_scenes(None, ["s1x1"], confirm=True, reason="vault")["deleted"] == 0                      # nothing shown, nothing goes


def test_changing_your_mind_while_it_is_being_saved(v, monkeypatch):
    s = v.s
    _no(s, "s1x1", "s1x2")
    real = type(s)._vault_remember

    def slow(self, rows):
        real(self, rows)
        self.vault_answer("p1", "s1x1", "yes")
    monkeypatch.setattr(type(s), "_vault_remember", slow)
    r = _delete(s, "s1x1", "s1x2")
    assert r["deleted"] == 1 and "s1x1" in v.stash.s and "s1x2" not in v.stash.s


@pytest.mark.parametrize("step", ["_remember_graded", "_cxg_keep_rejects", "_taste_keep", "concept_frames_before_delete", "_vg_records"])
def test_what_cannot_be_kept_is_not_deleted(v, monkeypatch, step):
    s = v.s
    _no(s, "s1x1", "s1x2")

    def full(self, *a, **k):
        raise OSError("No space left on /state/GRADEFOLDER")
    monkeypatch.setattr(type(s), step, full)
    r = _delete(s, "s1x1", "s1x2")
    assert r["deleted"] == 0 and r["failed"] == r["unsaved"] == 2 and "s1x1" in v.stash.s and _listed(s) == {"s1x1", "s1x2"}
    _blind(r)


def test_stopped_halfway_and_a_stash_that_fails(v, monkeypatch):
    s = v.s
    sids = [f"s1x{k}" for k in range(14)] + [f"s2x{k}" for k in range(10)]
    _no(s, *sids)

    class Job:
        cancelled, progress, said = False, None, []

        def log(self, x):
            self.said.append(x)
    job, real = Job(), v.stash.destroy_scenes

    def one(ids, **k):
        job.cancelled = True
        return real(ids, **k)
    monkeypatch.setattr(v.stash, "destroy_scenes", one)
    r = _delete(s, *sids, job=job)
    assert r["deleted"] == 10 and _listed(s) == set(sids) - set(r["ids"]) and len(_listed(s)) == 14
    _blind(job.said)

    def down(ids, **k):
        raise RuntimeError("no answer about /lib/GRADEFOLDER")
    monkeypatch.setattr(v.stash, "destroy_scenes", down)
    before = s.vault()
    job.cancelled = False
    r = _delete(s, *sids, job=job)
    assert r["deleted"] == 0 and r["failed"] == 14 and len(_listed(s)) == 14
    _blind(r), _blind(job.said)
    after = s.vault()
    assert (after["pct"], after["total"], after["judged"]) == (before["pct"], before["total"], before["judged"])


# --- the vault goes on as if they were there ----------------------------------------------------------

def _state(s):
    d = s.vault()
    return {k: d[k] for k in ("pct", "judged", "total", "done", "performers", "new")}


def test_nothing_moves_in_the_vault(v):
    s = v.s
    theirs = _open(s, "p6")                                                       # all of someone's, and some of someone else's
    _no(s, *theirs, *[x for x in _open(s, "p1")[:6] if x.startswith("s1")], "trio")
    s.vault_run()
    was, kept, line = _state(s), s._vault_read(), s._vault_lists()["line"]
    out = _listed(s)
    assert len(out) >= 10 and any(v.stash.s[x]["o_counter"] == 18 for x in out)
    assert _delete(s, *out)["deleted"] == len(out)
    assert _state(s) == was and s.vault()["out"]["n"] == 0                          # right away
    v.index()
    assert s.vault_run()
    now = s._vault_read()
    assert _state(s) == was and s._vault_lists()["line"] == pytest.approx(line, abs=0.02)
    assert set(now["scenes"]) == set(kept["scenes"]) - out
    for x, a in now["scenes"].items():                                             # not one score moved
        assert [a[k] for k in "cmq"] == pytest.approx([kept["scenes"][x][k] for k in "cmq"], abs=2e-3), x
        assert a["p"] == pytest.approx(kept["scenes"][x]["p"], abs=2e-3)
    p6 = next(p for p in s.vault()["list"] if p["id"] == "p6")
    assert p6["state"] == "done" and p6["counts"] and p6["judged"] == p6["n"] == len(theirs) and p6["scenes"] == 0
    assert s.vault_of("p6")["done"] and s.vault_of("p6")["items"] == []
    assert not s.vault_run() and _state(v.again()) == was                             # and after a restart


def test_the_same_file_again_is_already_answered(v):
    s = v.s
    _no(s, "s1x1")
    row = dict(v.stash.s["s1x1"])
    _delete(s, "s1x1")
    was = _state(s)
    v.add("back", {**row, "rating100": None, "o_counter": 0}, 0.5)
    assert _listed(s) == {"back"} and "back" not in _open(s, "p1") and _state(s) == was and not s.store().map_all("vault_gone")
    v.add("copy", {**row, "fingerprint": "kcopy", "rating100": None, "o_counter": 0}, 0.5)
    assert "copy" in _open(s, "p1") and _state(s)["new"] == 1                          # another file is another scene


def test_reading_writes_nothing(v):
    s = v.s
    _no(s, "s1x1", "s1x2")
    s._vault_lists()
    was = {n: s.store().version(n) for n in ("vault_say", "vault_keep", "vault_gone", "vault_round", "vault_set")}
    for k in ("size", "performer", "when"):
        s.vault_out(k)
    assert was == {n: s.store().version(n) for n in was}


# --- and so does what it learned --------------------------------------------------------------------------

@pytest.fixture
def graded(tmp_path, monkeypatch):
    svc, stash = _triage_svc(tmp_path, monkeypatch)
    cache = EmbeddingCache(svc.cfg.embedding.cache_dir)
    for k in cache.keys("dinov2"):
        stash.s[cache.peek_meta(k, "dinov2")["scene_id"]].update(fingerprint=k, performers_detail=[{"id": "7", "name": "Jane"}])
    T = type(svc)
    look = np.random.default_rng(2).standard_normal(24)
    monkeypatch.setattr(T, "_taste_scores", lambda self, m, profile=None, wait=True: (self.index(m).matrix @ look, "x"))
    monkeypatch.setattr(T, "highlights_warm", lambda self, wait=False: None)
    monkeypatch.setattr(T, "_hl_loaded", lambda self, m: self.index("dinov2"))
    monkeypatch.setattr(T, "_warm_taste_scores", lambda self, m: None)
    monkeypatch.setattr(T, "frame_jpeg", lambda self, path, t, size=320: b"jpeg")
    svc._catalogue_all(refresh=True)
    return svc, stash


def _clear(svc, sids):
    svc._catalogue_all(refresh=True)
    svc.store().map_set_many("vault_say", {x: {"say": "no", "pid": "7", "at": 1.0} for x in sids})
    r = _delete(svc, *sids)
    assert r["deleted"] == len(sids), r
    svc.invalidate_index()
    return r


def test_a_deleted_scene_counts_as_the_grade_it_had(graded, monkeypatch):
    import peaks.tier_model as tm

    svc, stash = graded
    seen, real = [], tm.fit_best

    def fit(Xv, Xq, y, **k):
        seen.append(sorted((c, *np.round(np.r_[a, b, p], 3)) for c, a, b, p in zip(y, Xv, Xq, k["pic"])))
        return real(Xv, Xq, y, **k)
    monkeypatch.setattr(tm, "fit_best", fit)
    a = svc.train_tier_model()
    gone = [str(i) for i in (0, 1, 2, 24, 25, 26, 27)] + ["u1"]                          # Exceptionnelles, Légendaires, one without a grade
    _clear(svc, gone)
    b = svc.train_tier_model()
    assert b["trained"] and b["counts"] == a["counts"] and b["n"] == a["n"] == 36 and b["remembered_graded"] == 7 and b["remembered_rejects"] == 0
    assert np.allclose([x[1:] for x in seen[0]], [x[1:] for x in seen[1]], atol=5e-3) and [x[0] for x in seen[0]] == [x[0] for x in seen[1]]
    assert len(svc.reject_memory()) == 0


def test_taste_learns_from_the_same_moments(graded, monkeypatch):
    import peaks.pipeline as pl
    from peaks.classifier import TasteClassifier

    svc, stash = graded
    tag = svc.cfg.markers.tag_name
    fp = {x: r["fingerprint"] for x, r in stash.s.items()}
    labs = svc._label_store()
    for x, t, y in (("0", 30, 1), ("0", 240, 0), ("5", 60, 1), ("25", 90, 1), ("u1", 120, 0), ("u2", 150, 1)):
        labs.add(fp[x], t, y, tag, scene_id=x)
    labs.save()
    stash.markers = [{"marker_id": "1", "scene_id": "24", "seconds": 60.0, "title": ""}, {"marker_id": "2", "scene_id": "0", "seconds": 30.0, "title": ""}]
    monkeypatch.setattr(type(svc), "_quick_client", lambda self: stash)
    svc.__dict__.pop("_marker_cache", None)
    monkeypatch.setattr(pl, "sample_background_frames", lambda *a, **k: [])
    got, real = [], TasteClassifier.train

    def train(self, X, y, sample_weight=None):
        got.append(sorted((int(c), round(float(w), 3), *np.round(x, 2)) for c, w, x in zip(y, sample_weight, X)))
        return real(self, X, y, sample_weight=sample_weight)
    monkeypatch.setattr(TasteClassifier, "train", train)
    a = svc.train_taste(mode="quick")
    _clear(svc, ["0", "24", "25", "u1"])
    stash.markers = []                                                                  # gone with their scenes
    svc.__dict__.pop("_marker_cache", None)
    b = svc.train_taste(mode="quick")
    assert (a["samples"], a["positives"], a["sources"]) == (b["samples"], b["positives"], b["sources"])
    assert len(got) == 2 and np.allclose(got[0], got[1], atol=0.02)
    assert svc.train_taste(mode="full")["samples"] == a["samples"]                       # measuring needs whole scenes: without them


def test_a_scene_nobody_scanned_can_go_too(graded):
    svc, stash = graded
    stash.s["new"] = {**stash.s["24"], "fingerprint": "never", "tag_ids": []}
    assert _clear(svc, ["new"])["deleted"] == 1 and svc.graded_memory().fingerprints() == set()


def test_it_is_all_in_the_backups(graded):
    svc, stash = graded
    svc.train_tier_model()
    _clear(svc, ["0", "24"])
    names = [n for _, n in svc._part_files("models")]
    assert any(n.startswith("grade_memory") for n in names) and sum("taste_kept" in n for n in names) == 2 and sum("graded_frames" in n for n in names) == 2
