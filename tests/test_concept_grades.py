"""Your concepts help suggest grades (peaks.concept_grade, peaks.web.cxgrade): only upward,
only as much as your grades say, and only once they've proved to help."""

import os
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from peaks import concept_grade as G  # noqa: E402
from peaks.web.cxgrade import GONE, strongest  # noqa: E402
from test_concept_own_lists import lib  # noqa: E402,F401

flat = pytest.mark.parametrize("lib", [""], indirect=True)
CLASSES = ["exceptionnelle", "legendaire", "reject"]
NAMES = np.array(["reject", "exceptionnelle", "legendaire"])


def world(seed=0, n=300, real=True, by_performer=False, C=30):
    """Verdicts that know something, and concepts: 0–3 go with your grades, 4 with rejects, the rest mean nothing."""
    r = np.random.default_rng(seed)
    who = r.integers(0, n // 5, n)
    g = r.integers(0, 3, who.max() + 1)[who] if by_performer else r.integers(0, 3, n)
    z = r.standard_normal((n, 3))
    z[np.arange(n), np.array([2, 0, 1])[g]] += 1
    P = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    A = r.beta(.5, 2, (who.max() + 1, C))[who] + .05 * r.standard_normal((n, C)) if by_performer else r.beta(.5, 2, (n, C))
    if real:
        A[:, :4] = A[:, :4] * .6 + .17 * g[:, None]
        A[:, 4] = A[:, 4] * .6 + .2 * (2 - g)
    return P, np.clip(A, 0, 1), NAMES[g], who.astype(str), [f"c{i}" for i in range(C)]


# --- the step --------------------------------------------------------------------------------

def test_concepts_that_go_with_your_grades_are_used():
    P, A, y, who, slugs = world()
    got, rep = G.prove(P, A, y, who, slugs, CLASSES)
    assert rep["use_concepts"] and rep["concepts_gain"] > .05 and set(rep["concepts_top"][:4]) == set(slugs[:4])
    w = got["step"].w
    assert (w >= 0).all() and w[4] == 0 and w[:4].min() > w[5:].max()          # one that's common in rejects: worth nothing
    assert rep["concepts_let_in"][1] <= rep["concepts_let_in"][0]


def test_ones_that_mean_nothing_or_are_only_her_are_not():
    used = [G.prove(*world(s, real=False), CLASSES)[1]["use_concepts"] for s in range(8)]
    used += [G.prove(*world(s, real=False, by_performer=True), CLASSES)[1]["use_concepts"] for s in range(8)]
    assert sum(used) == 0


def test_more_of_a_concept_never_lowers_a_scene():
    P, A, y, who, slugs = world()
    step = G.fit(P, A, y, who, slugs, CLASSES)
    h = np.array([1, 2, 0])
    was = step.apply(P, A)
    for c in range(len(slugs)):
        B = A.copy()
        B[:, c] = np.minimum(1, B[:, c] + .3)
        now = step.apply(P, B)
        assert (now @ h >= was @ h - 1e-9).all() and (now[:, 2] <= was[:, 2] + 1e-9).all()
    assert np.allclose(was.sum(axis=1), 1)


def test_a_look_counts_by_how_much_of_the_scene_shows_it_when_that_says_more():
    """c0 goes with your grades by its share of the scene, c1 by its strongest moments."""
    P, A, y, who, slugs = world(1, real=False)
    g, r = np.array([list(NAMES).index(v) for v in y]), np.random.default_rng(8)
    B = r.beta(.8, 3, A.shape)[:, :10]
    B[:, 0], A[:, 1] = np.clip(B[:, 0] * .5 + .18 * g, 0, 1), np.clip(A[:, 1] * .6 + .2 * g, 0, 1)
    cols = slugs + [s + G.WHOLE for s in slugs[:10]]
    got, rep = G.prove(P, np.hstack([A, B]), y, who, cols, CLASSES)
    w = dict(zip(cols, got["step"].w))
    assert w["c0" + G.WHOLE] > 1 > .5 > w["c0"] and w["c1"] > 1 > .5 > w["c1" + G.WHOLE] and min(w.values()) >= 0
    assert set(rep["concepts_top"][:2]) == {"c0", "c1"} and rep["concepts_gain"] > G.prove(P, A, y, who, slugs, CLASSES)[1]["concepts_gain"]


def test_shares_that_mean_nothing_are_not_used():
    for by in (False, True):
        P, A, y, who, slugs = world(3, real=False, by_performer=by)
        B = np.clip(A * .4 + .1 * np.random.default_rng(5).standard_normal(A.shape), 0, 1)
        assert not G.prove(P, np.hstack([A, B]), y, who, slugs + [s + G.WHOLE for s in slugs], CLASSES)[1]["use_concepts"]


def test_unknown_is_left_alone():
    P, A, y, who, slugs = world()
    step = G.fit(P, A, y, who, slugs, CLASSES)
    A[3] = np.nan
    out = step.apply(P, A)
    assert np.array_equal(out[3], P[3]) and not np.allclose(out[4], P[4])
    A[5, 0] = np.nan                                                      # one of them not known: as if it showed the usual
    B = A.copy()
    B[5, 0] = step.usual[0]
    assert np.allclose(step.apply(P, A)[5], step.apply(P, B)[5])


def test_too_few_rejects_to_learn_from_leaves_them_alone():
    P, A, y, who, slugs = world()
    k = (y != "reject") | (np.cumsum(y == "reject") <= 8)
    step = G.fit(P[k], A[k], y[k], who[k], slugs, CLASSES)
    assert step.on == ["exceptionnelle", "legendaire"]
    out = step.apply(P, A)
    assert np.allclose(out[:, 2], P[:, 2]) and not np.allclose(out, P)
    assert G.prove(P[:30], A[:30], y[:30], who[:30], slugs, CLASSES)[1]["concepts_few"]


def test_the_strongest_tenth_without_what_you_marked():
    p = np.linspace(0, .5, 40)
    p[:4] = 1.0
    assert strongest(p) == 1.0 and strongest(p, p == 1.0) < .5 and np.isnan(strongest(p, p >= 0))


# --- in Peaks ----------------------------------------------------------------------------------

@pytest.fixture
def graded(lib, monkeypatch):  # noqa: F811
    """Three positions taught. What you grade goes by the first: mostly Légendaire with it, rejected without."""
    s, r = lib, np.random.default_rng(0)
    st = s._meta_client().s
    for p in range(3):
        yes, no = (np.argwhere((s.pos[:480] == p) == v) for v in (True, False))
        s.concept_label_many(f"P{p}", [{"key": f"k{i}", "t": float(j * 2), "scene_id": str(i), "label": v}
                                       for w, v in ((yes, 1), (no, 0)) for i, j in w[r.choice(len(w), 60, replace=False)]])
    s.has0 = (s.pos == 0).any(axis=1)
    for i in range(480):
        v, liked = st[str(i)], s.has0[i] ^ (r.random() < .08)
        v["rating100"], v["o_counter"] = (None, 0) if i >= 400 else (100, 18) if liked else (20, 0)
        v["performers"], v["performers_detail"], v["fingerprint"] = [f"N{i % 90}"], [{"id": f"p{i % 90}", "name": f"N{i % 90}"}], f"fp{i}"
    s._catalogue_all(refresh=True)
    s.asked = []
    monkeypatch.setattr(type(s), "highlights_warm", lambda self, wait=False: self.asked.append("read"))
    monkeypatch.setattr(type(s), "_train_tier_quietly", lambda self: self.asked.append("train") or setattr(self, "_tier_training", False))
    return s


def look(s, sids=None):
    s._tier_preds = None
    s.__dict__.pop("_preds_sig_memo", None)
    try:
        s._preds_disk_path().unlink()
    except OSError:
        pass
    return s._tier_predictions(s._catalogue_all())


@flat
def test_unreviewed_scenes_with_it_are_suggested_higher(graded, monkeypatch):
    s = graded
    rep = s.train_tier_model()
    assert rep["trained"] and rep["concepts_waiting"] and not rep.get("use_concepts") and s.asked == ["read"]
    plain = look(s)
    assert s.concept_grades_run() and not s.concept_grades_run()             # worked out once, then only when something changed
    assert look(s) == plain                                                   # not learned from yet: suggestions exactly as before
    for t in threading.enumerate():
        if t.name == "peaks-tier-train":
            t.join()
    assert s.asked == ["read", "train"]                                       # trains by itself as soon as they can count
    from peaks import concept_grade

    seen, real = [], concept_grade.prove
    monkeypatch.setattr(concept_grade, "prove", lambda P, A, y, groups, *a: seen.append(groups) or real(P, A, y, groups, *a))
    rep = s.train_tier_model()
    assert set(seen[0]) == {f"p{i}" for i in range(90)}                       # tested by performer
    s.concept_strict("P1", 1)
    assert s.concept_grades_run() and s.asked == ["read", "train"]            # …once
    s.concept_strict("P1", 0)
    s.concept_grades_run()
    assert rep["use_concepts"] and rep["concepts_top"][0] == s._cx_slug_of("P0") and rep["concepts"] == 3
    assert s.tier_model_status()["report"]["concepts_names"][0] == "P0"
    now, new = look(s), [str(i) for i in range(400, 480)]
    truth = np.array([s.has0[int(x)] for x in new])
    right = lambda pr: np.mean([(pr[x]["tier"] == "legendaire") == t for x, t in zip(new, truth)])  # noqa: E731
    assert right(now) >= max(right(plain), .85)

    m = s._tier_model_state()["model"]                                        # the breakdown adds up, graded or not
    graded_one = next(x for x in m.oof if x in m.concepts["fold_of"])
    for sid in (new[0], graded_one):
        e = s.tier_explain(sid)
        assert "concepts" in [g["group"] for g in e["groups"]]
        assert abs(sum(g["push"] for g in e["groups"]) + e["baseline"] - e["gap"]) < .01
        assert abs(np.log(max(e["probs"][e["verdict"]], 1e-3) / max(e["probs"][e["against"]], 1e-3)) - e["gap"]) < .6 or max(e["probs"].values()) > .97


@flat
def test_reading_writes_nothing_and_a_new_table_reaches_the_suggestions(graded, monkeypatch):
    s = graded
    s.concept_grades_run()
    s.train_tier_model()
    look(s)
    for name in ("concept_grades_run", "_fnd_probs", "_cx_frame_probs"):
        monkeypatch.setattr(type(s), name, lambda *a, **k: pytest.fail("worked out inside a page"))
    stamp = s._cxg_stamp()
    s._cxg_explain("450", "legendaire", "reject", {"gap": 0.0, "groups": []}), s._tier_predictions(s._catalogue_all()), s.tier_model_status()
    assert s._cxg_stamp() == stamp
    m = s._tier_model_state()["model"]
    before = s._cxg_ver(m)
    os.utime(s._cxg_path(), ns=(1, 1))
    assert s._cxg_ver(m) != before
    s._cxg_path().unlink()                                                   # gone: exactly the grade model's own word
    P = np.array([[.2, .3, .5]])
    assert np.array_equal(s._cxg_apply(m, ["450"], P), P)


@flat
def test_quick_guesses_count_them_too(graded):
    s = graded
    s.concept_grades_run()
    s.train_tier_model()
    full = look(s)
    m = s._tier_model_state()["model"]
    from peaks.quick_head import QuickHead

    s._quick_head = QuickHead(m)
    s._quick_head.updates = 1                                                # nothing learned: it must say the same
    quick = s._quick_guesses(m, {r["scene_id"]: r for r in s._catalogue_all()})
    assert len(quick) == 80 and all(quick[x]["quick"] and abs(quick[x]["conf"] - full[x]["conf"]) < .002 for x in quick)
    assert look(s)["450"]["quick"]                                           # …and a refresh keeps them


@flat
def test_frames_you_marked_do_not_count(graded):
    s = graded
    s.concept_grades_run()
    slug, t = s._cx_slug_of("P0"), s._cxg_table()
    p = s._fnd_probs(slug)
    x = next(x for x in s._cx_store().for_profile(slug) if x.label == 1)
    a, b = s.index()._key_rows[x.key]
    near = np.abs(s.index().times[a:b, None] - np.array([m.time for m in s._cx_store().for_profile(slug) if m.key == x.key])).min(axis=1) <= 2
    assert near.sum() >= 2 and np.isclose(t["A"][t["rows"][x.scene_id], t["slugs"].index(slug)], strongest(p[a:b], near), atol=1e-5)


@flat
def test_a_deleted_reject_can_still_teach(graded, monkeypatch):
    s = graded
    s.concept_grades_run()
    was, rej = s._cxg_table(), [r for r in s._catalogue_all() if r["tier"] == "rejected"][:30]
    kept = s._cxg_keep_dir()
    s._remember_rejects(rej)
    s.catalogue(view="all")
    assert not kept.is_dir()                                                 # nothing's put aside by a page or a retrain…
    st = s._meta_client()
    monkeypatch.setattr(type(st), "scene_details", lambda self, ids: {i: self.s[i] for i in ids}, raising=False)
    monkeypatch.setattr(type(st), "destroy_scenes", lambda self, ids, **k: None, raising=False)
    monkeypatch.setattr(type(s), "client", lambda self: st)
    monkeypatch.setattr(type(s), "require_op", lambda self, op: None)
    out = s.delete_scenes(None, [r["scene_id"] for r in rej], confirm=True)
    assert out["deleted"] == 30, out                                    # …only by the delete itself
    s._catalogue_all(refresh=True)
    assert len(list(kept.glob("*.npz"))) == 30 and not s._cxg_kept()          # still in the library: read from there
    for r in rej:
        del s._meta_client().s[r["scene_id"]]
    s._catalogue_all(refresh=True)
    assert s.concept_grades_run() and len(s._cxg_kept()) == 30
    t = s._cxg_table()
    for r in rej[:5]:
        assert np.allclose(t["A"][t["rows"][GONE + r["fingerprint"]]], was["A"][was["rows"][r["scene_id"]]], atol=.03)
    rep = s.train_tier_model()
    assert rep["remembered_rejects"] == 30 and rep["concepts_scenes"] == 400
    for f in kept.glob("*.npz"):                                             # without them: left out, never "shows nothing"
        f.unlink()
    s.concept_grades_run()
    assert s.train_tier_model()["concepts_scenes"] == 370


@flat
def test_a_concept_you_delete_or_make_stricter(graded):
    s = graded
    s.concept_grades_run()
    a = s._cxg_table()
    s.concept_strict("P1", 2)
    assert s.concept_grades_run()
    b, i, j = s._cxg_table(), a["slugs"].index(s._cx_slug_of("P1")), a["slugs"].index(s._cx_slug_of("P0"))
    assert np.nanmean(b["A"][:, i]) < np.nanmean(a["A"][:, i]) and np.array_equal(a["A"][:, j], b["A"][:, j], equal_nan=True)
    s.train_tier_model()
    s.concept_delete("P2")
    assert s.concept_grades_run() and len(s._cxg_table()["slugs"]) == 2
    look(s)


@flat
def test_sorting_a_concept_offers_its_share_too(graded, monkeypatch):
    s, slug = graded, graded._cx_slug_of("P0")
    s.concept_grades_run()
    t, asked = s._cxg_table(), []
    assert t["B"].shape == t["A"].shape and (np.nan_to_num(t["B"]) <= np.nan_to_num(t["A"]) + 1e-6).all()
    monkeypatch.setattr(G, "prove", lambda P, A, y, who, cols, classes: asked.append((A, cols)) or (None, {}))
    s.train_tier_model()
    s.concept_bucket("P0", "looks")
    s.concept_bucket("P1", "action")
    assert not s.concept_grades_run()                                     # nothing to score again
    s.train_tier_model()
    assert asked[0][1] == t["slugs"] and asked[1][1] == t["slugs"] + [slug + G.WHOLE]
    assert np.array_equal(asked[0][0], asked[1][0][:, :-1], equal_nan=True) and np.isfinite(asked[1][0][:, -1]).any()


@flat
def test_a_table_from_before_shares_still_reads_and_is_made_again(graded):
    s = graded
    s.concept_grades_run()
    s.concept_bucket("P0", "looks")
    t = s._cxg_table()
    with np.load(s._cxg_path()) as z:
        old = {k: z[k] for k in z.files if k != "B"}
    np.savez(s._cxg_path(), **old)
    s.__dict__.pop("_cxg_mem")
    s.train_tier_model()
    look(s)
    assert s._cxg_table()["B"] is None and np.isnan(s._cxg_rows([t["slugs"][0] + G.WHOLE], ["0"])).all()
    assert s.concept_grades_run() and np.array_equal(s._cxg_table()["B"], t["B"], equal_nan=True)
    assert np.array_equal(s._cxg_table()["A"], t["A"], equal_nan=True)


@pytest.mark.parametrize("lib", ["vr"], indirect=True)
def test_vr_scenes_are_left_out(lib):  # noqa: F811
    r = np.random.default_rng(0)
    its = [{"key": f"k{i}", "t": float(j * 2), "scene_id": str(i), "label": int(lib.pos[i, j] == 0)} for i, j in zip(r.integers(0, 480, 200), r.integers(0, 24, 200))]
    lib.concept_label_many("V", its, vr=True)
    lib.concept_grades_run()
    t = lib._cxg_table()
    assert t["slugs"] == [] and not set(t["rows"]) & {str(i) for i in range(480)}
