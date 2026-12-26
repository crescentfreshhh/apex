"""Concepts: Peaks learns your words — teach, probe, scores, search, the Arbiter."""

import os
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_catalogue import _triage_svc  # noqa: E402

pytest.importorskip("sklearn")


def _frames(svc, tier_o):
    """(key, t, scene_id) of every frame in scenes graded with O-count `tier_o`."""
    idx = svc.index(svc._model_name())
    rows = {r["scene_id"]: r for r in svc._catalogue_all()}
    out = []
    for i in range(idx.size):
        sid = idx.scene_ids[i]
        r = rows.get(str(sid))
        if r and r.get("o_counter") == tier_o and r.get("rating100") == 100:
            out.append((idx.keys[i], float(idx.times[i]), str(sid)))
    return out


def _teach(svc, name, yes, no):
    for k, t, sid in yes:
        svc.concept_label(name, k, t, 1, scene_id=sid)
    for k, t, sid in no:
        svc.concept_label(name, k, t, 0, scene_id=sid)


def test_a_concept_is_learned_from_a_few_marks(tmp_path, monkeypatch):
    svc, _ = _triage_svc(tmp_path, monkeypatch)
    c = svc.concept_create("Golden look")
    assert c["slug"] == "golden-look" and not c["trained"]
    assert len(svc.concept_candidates("golden look")) == 12          # seeds, one per scene
    leg, exc = _frames(svc, 18), _frames(svc, 17)
    _teach(svc, "Golden look", leg[::10][:6], exc[::10][:6])
    st = next(x for x in svc.concepts() if x["slug"] == "golden-look")
    assert st["trained"] and st["yes"] == 6 and st["no"] == 6 and st["accuracy"] is None and st["reliability"] == "checking"
    scores = svc.concept_scene_scores("Golden look")
    rows = {r["scene_id"]: r for r in svc._catalogue_all()}
    leg_s = [v for s, v in scores.items() if rows[s]["o_counter"] == 18]
    exc_s = [v for s, v in scores.items() if rows[s]["o_counter"] == 17]
    assert min(leg_s) > max(exc_s)                                   # it separates what you taught
    hits = svc.concept_search("golden-look", top_k=5, per_scene=1)
    assert all(rows[h.scene_id]["o_counter"] == 18 for h in hits) and 0.5 < hits[0].score <= 1
    # after training, teaching asks about what it's least sure of — never a frame already marked
    marked = {(k, round(t, 2)) for k, t, _ in leg[::10][:6] + exc[::10][:6]}
    assert not marked & {(c["key"], c["t"]) for c in svc.concept_candidates("golden-look")}


def test_too_few_marks_wait_and_delete_cleans_up(tmp_path, monkeypatch):
    svc, _ = _triage_svc(tmp_path, monkeypatch)
    svc.concept_create("slow build")
    k, t, sid = _frames(svc, 18)[0]
    out = svc.concept_label("slow build", k, t, 1, scene_id=sid)
    assert out["yes"] == 1 and "report" not in out
    with pytest.raises(LookupError):
        svc.concept_search("slow build")
    svc.concept_delete("slow build")
    assert svc.concepts() == []
    with pytest.raises(ValueError):
        svc.concept_create("  !!  ")


def test_concepts_argue_filter_sort_and_search(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    svc, _ = _triage_svc(tmp_path, monkeypatch)
    svc.concept_create("Golden look")
    _teach(svc, "Golden look", _frames(svc, 18)[::10][:6], _frames(svc, 17)[::10][:4] + _frames(svc, 16)[::10][:4])
    assert svc.train_tier_model()["trained"]

    # the Arbiter speaks your concept first — it really separates Légendaire from Exceptionnelle
    words = svc.arbiter_summary()["words"]
    assert words[0] == {"term": "Golden look", "d": words[0]["d"], "kind": "concept",
                        "favours": "Légendaire"} and words[0]["d"] >= 0.3
    leg_sid = next(r["scene_id"] for r in svc._catalogue_all() if r["o_counter"] == 18)
    e = svc.tier_explain(leg_sid)
    side = e["words"].get("legendaire") or []
    assert side and side[0]["kind"] == "concept" and side[0]["term"] == "Golden look"

    # the Catalogue filters and sorts by it
    scores = svc.concept_scene_scores("golden-look")
    d = svc.catalogue(concept="golden-look", concept_min=0.5, limit=100)
    assert d["items"] and all(r["concept"] >= 0.5 for r in d["items"])
    assert d["total"] == sum(1 for sid in scores if scores[sid] >= 0.5 and sid in svc.client().s)
    srt = svc.catalogue(concept="Golden look", sort="concept", limit=100)["items"]
    vals = [r["concept"] for r in srt]
    assert vals == sorted(vals, reverse=True)
    golden = {sid for sid, v in svc.client().s.items() if v["o_counter"] == 18} | {"u1", "a1"}   # u1/a1 look it
    assert {r["scene_id"] for r in srt[:12]} <= golden                # the golden-looking ones come first

    # search by its name uses the concept (no CLIP index here at all)
    c = TestClient(app_mod.create_app(svc.cfg))
    r = c.get("/api/search/text", params={"q": "golden look", "per_scene": 1, "top_k": 5})
    assert r.status_code == 200 and r.json()["concept"] == "golden look" and r.json()["items"]
    assert c.get("/api/search/text", params={"q": "something else"}).status_code == 400   # still needs CLIP
    assert [x["name"] for x in c.get("/api/concepts").json()] == ["Golden look"]


def test_a_concept_is_a_megaboard_channel(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    svc, _ = _triage_svc(tmp_path, monkeypatch)
    svc.concept_create("Golden look")
    svc.concept_create("Untaught")
    leg, exc = _frames(svc, 18), _frames(svc, 17)
    _teach(svc, "Golden look", leg[::10][:6], exc[::10][:6])
    c = TestClient(app_mod.create_app(svc.cfg))
    src = c.get("/api/board/sources").json()
    assert {"key": "golden-look", "label": "Golden look", "kind": "visual"} in src["concepts"]
    assert all(x["key"] != "untaught" for x in src["concepts"])            # only trained ones are channels
    d = c.get("/api/board/concept", params={"key": "golden-look", "per_scene": 2}).json()
    rows = {r["scene_id"]: r for r in svc._catalogue_all()}
    assert d["concept"] == "Golden look" and d["total"] > 12 and all(x["stream"] for x in d["items"])
    per = {}
    for x in d["items"]:
        per[x["scene_id"]] = per.get(x["scene_id"], 0) + 1
    assert max(per.values()) <= 2                                          # spread across scenes
    top = [x for x in d["items"][:6]]
    assert all(rows[x["scene_id"]]["o_counter"] == 18 for x in top)        # strongest first
    strong = c.get("/api/board/concept", params={"key": "golden-look", "min_score": 0.9}).json()
    assert all(x["score"] >= 0.9 for x in strong["items"]) and strong["total"] < d["total"] * 2
    assert c.get("/api/board/concept", params={"key": "untaught"}).status_code == 404
    assert c.get("/api/board/concept", params={"key": "nope"}).status_code == 404


def test_name_random_frames_to_start_a_concept(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod

    svc, stash = _triage_svc(tmp_path, monkeypatch)
    stash.s["u3"]["rating100"] = 20
    c = TestClient(app_mod.create_app(svc.cfg))
    fr = c.get("/api/concepts-random", params={"n": 20}).json()
    assert 0 < len(fr) <= 20 and len({x["scene_id"] for x in fr}) == len(fr)          # one per scene
    assert all(x["scene_id"] != "u3" and x["thumb"].startswith("/api/frame") for x in fr)  # rejects left out
    yes, no = fr[:6], fr[6:12]
    r = c.post("/api/concepts-mark", json={"name": "Golden hour",
                                           "items": [{**x, "label": 1} for x in yes] + [{**x, "label": 0} for x in no]}).json()
    assert r["slug"] == "golden-hour" and r["yes"] == 6 and r["no"] == 6 and r["report"]["trained"]
    r2 = c.post("/api/concepts-mark", json={"name": "golden hour", "items": [{**fr[12], "label": 1}]}).json()
    assert r2["slug"] == "golden-hour" and r2["yes"] == 7                               # adds to the one you have
    assert c.post("/api/concepts-mark", json={"name": "x", "items": []}).status_code == 400
    assert c.post("/api/concepts-mark", json={"name": " ", "items": [fr[0]]}).status_code == 400


def test_the_list_shows_what_you_taught_and_a_mark_can_be_taken_back(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import peaks.labels as labels
    import peaks.web.app as app_mod
    from peaks.web.concepts import MIN_EACH

    svc, _ = _triage_svc(tmp_path, monkeypatch)
    svc.concept_create("Golden look")
    svc.concept_create("Never taught")
    leg, exc = _frames(svc, 18), _frames(svc, 17)
    _teach(svc, "Golden look", leg[::10][:MIN_EACH], exc[::10][:MIN_EACH])
    c = TestClient(app_mod.create_app(svc.cfg))
    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)
    c = TestClient(app_mod.create_app(svc.cfg))
    before = svc._cx_labels_path().read_bytes()
    reads = []
    real = labels.LabelStore.load
    monkeypatch.setattr(labels.LabelStore, "load", lambda self: (reads.append(1), real(self))[1])
    d = {x["slug"]: x for x in c.get("/api/concepts").json()}
    assert len(reads) == 1                                            # one read, however many concepts
    g = d["golden-look"]
    yes = {(k, round(t, 2)) for k, t, _ in leg[::10][:MIN_EACH]}
    assert g["frames"] and {(f["key"], round(f["t"], 2)) for f in g["frames"]} <= yes   # only what you said yes to
    assert g["last"] >= d["never-taught"]["last"] > 0 and d["never-taught"]["frames"] == []
    assert svc._cx_labels_path().read_bytes() == before               # looking changes nothing

    # "More" never shows a scene you've just been shown
    first = c.get("/api/concepts/golden-look/teach?n=4").json()
    more = c.get("/api/concepts/golden-look/teach", params={"n": 4, "skip": ",".join(x["scene_id"] for x in first)}).json()
    assert more and not {x["scene_id"] for x in first} & {x["scene_id"] for x in more}

    # the same answer again takes it back; below the least it needs, it stops claiming to know
    k, t, sid = leg[0]
    r = c.post("/api/concepts/golden-look/label", json={"key": k, "t": t, "label": None, "scene_id": sid}).json()
    assert (r["yes"], r["no"]) == (MIN_EACH - 1, MIN_EACH) and not r["report"]["trained"]
    now = next(x for x in svc.concepts() if x["slug"] == "golden-look")
    assert not now["trained"] and svc._cx_probe("golden-look") is None
    assert c.post("/api/concepts/golden-look/label", json={"key": k, "t": t, "label": 3}).status_code == 400


def test_it_says_what_it_still_needs():
    from peaks.web.concepts import reliability, whats_next as nx

    assert nx(3, 1, None) == "2 more No marks and it can start learning"
    assert nx(2, 0, None) == "1 more Yes mark and 3 more No marks and it can start learning"
    assert nx(5, 5, None, 5).startswith("7 more checks to get a score")
    assert "or sooner" in nx(5, 5, None, 11) and nx(5, 5, None, 11).startswith("1 more check to")
    assert nx(20, 9, 0.78, 14) == "keep going, some of its surest are still wrong"
    assert nx(20, 9, 0.85, 14) == "taught well. More marks still help"
    assert reliability(0.85, True) == "taught well" and reliability(0.5, True, "taught well") == "needs more examples"
    assert reliability(None, True, "taught well") == "taught well" and reliability(None, True, "getting there") == "checking"
    assert reliability(None, False, "taught well") == "needs more examples"


def _taught(tmp_path, monkeypatch):
    svc, _ = _triage_svc(tmp_path, monkeypatch)
    svc.concept_create("Golden look")
    leg, exc = _frames(svc, 18), _frames(svc, 17)
    _teach(svc, "Golden look", leg[::10][:6], exc[::10][:6])
    return svc, leg, exc


def test_how_far_down_it_can_be_trusted():
    from peaks.web.concepts import trusted

    order = [str(i) for i in range(200)]
    top = [(r, 1) for r in range(0, 60, 4)]                               # 15 right answers near the top
    deep = [(r, 0) for r in range(90, 180, 6)]                            # and 15 wrong ones far down
    right, scenes = trusted(order, {}, top + deep)
    assert right >= 0.85 and 40 <= scenes <= 90                           # a miss far down doesn't pull down the top
    assert trusted(order, {}, [(r, 0) for r in range(0, 60, 4)])[0] < 0.2
    assert trusted(order, {}, top[:11]) is None                           # too few answers to say
    half = [(r, r // 4 % 2) for r in range(0, 48, 4)]
    known = {str(i): 1 for i in range(40)}
    assert trusted(order, {}, half)[0] < 0.6 and trusted(order, known, half)[0] >= 0.85        # what you've marked counts
    assert trusted(order, {str(i): 0 for i in range(40)}, top)[0] < trusted(order, {}, top)[0]
    assert trusted([], {}, []) is None


def test_a_concept_taught_before_keeps_its_name_until_it_has_a_score(tmp_path, monkeypatch):
    svc, leg, _ = _taught(tmp_path, monkeypatch)
    reg = svc._cx_reg()
    reg["golden-look"]["report"].update(accuracy=0.93, yes_right=0.9, no_right=0.96, reliability="taught well")
    svc._cx_save_reg(reg)
    c = next(x for x in svc.concepts() if x["slug"] == "golden-look")
    assert c["reliability"] == "taught well" and c["accuracy"] is None and c["checks"] == 0
    svc.concept_candidates("golden-look", 12)
    for i, f in enumerate(leg[1:25:2]):
        o = svc.concept_label("golden-look", f[0], f[1], int(i < 3), scene_id=f[2], rank=i)
        assert o["reliability"] == "taught well"
    svc.concept_candidates("golden-look", 12)                         # the next set: scored now
    f = leg[27]
    o = svc.concept_label("golden-look", f[0], f[1], 0, scene_id=f[2])
    assert o["reliability"] == "needs more examples"
    assert o["reliability"] == "needs more examples"


def test_guesses_show_only_once_it_has_learned(tmp_path, monkeypatch):
    svc, _ = _triage_svc(tmp_path, monkeypatch)
    svc.concept_create("Golden look")
    assert all(x["guess"] is None and not x["check"] for x in svc.concept_candidates("golden look"))
    leg, exc = _frames(svc, 18), _frames(svc, 17)
    _teach(svc, "Golden look", leg[::10][:6], exc[::10][:6])
    assert all(0 <= x["guess"] <= 1 for x in svc.concept_candidates("golden-look"))


def _lib(tmp_path, monkeypatch):
    return _triage_svc(tmp_path, monkeypatch)[0]


def _look(svc):
    svc.concept_create("look")
    _teach(svc, "look", _frames(svc, 18)[::10][:6], _frames(svc, 17)[::10][:6])
    return svc._cx_slug_of("look")


def _answer(svc, slug):
    k, t, sid = _frames(svc, 17)[5]
    svc.concept_label(slug, k, t, 1, scene_id=sid)


def test_scores_from_before_your_last_answer_are_never_kept(tmp_path, monkeypatch):
    """A page was still scoring every frame when the next answer trained the concept."""
    svc = _lib(tmp_path, monkeypatch)
    slug = _look(svc)
    idx = svc.index(svc._model_name())
    svc._cx_cache.pop(slug, None)
    real, once = type(idx).dot, []

    def slow(self, w):
        s = real(self, w)
        if not once:
            once.append(1)
            t = threading.Thread(target=_answer, args=(svc, slug))     # your answer lands while this one runs
            t.start(), t.join()
        return s
    monkeypatch.setattr(type(idx), "dot", slow)
    old = svc._cx_frame_probs(slug)
    now = svc._cx_frame_probs(slug)
    w, b = svc._cx_probe(slug)
    assert once and not np.allclose(old, now)
    assert np.allclose(now, 1 / (1 + np.exp(-(real(idx, w) + b))), atol=1e-4)


def test_an_older_training_never_lands_on_a_newer_one(tmp_path, monkeypatch):
    import peaks.web.concepts as cm

    svc = _lib(tmp_path, monkeypatch)
    slug = _look(svc)
    real, first = cm.learn, []

    def learn(X, y):
        out = real(X, y)
        if not first:
            first.append(len(y))
            t = threading.Thread(target=_answer, args=(svc, slug))
            t.start(), t.join()
        return out
    monkeypatch.setattr(cm, "learn", learn)
    svc.concept_train(slug)
    n = len(svc._cx_store().for_profile(slug))
    rep = svc._cx_reg()[slug]["report"]
    assert rep["yes"] + rep["no"] == n == first[0] + 1                    # it learned from your latest answer
    # deleted while it learns: nothing of it comes back
    first.clear()
    monkeypatch.setattr(cm, "learn", lambda X, y: (svc.concept_delete(slug), real(X, y))[1])
    svc.concept_train(slug)
    assert not (svc._cx_dir() / f"{slug}.npz").exists()
