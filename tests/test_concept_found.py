"""What a concept's megaboard and Find bring back: every scene that shows it, and only moments that do."""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from test_concept_sides import N, svc  # noqa: E402,F401


@pytest.fixture
def known(svc, monkeypatch):  # noqa: F811
    """A concept whose score I choose for every frame: 40 frames a scene, 2 s apart."""
    svc.concept_create("Look")
    idx, p = svc.index(), np.full(svc.index().size, 0.1, np.float32)
    monkeypatch.setattr(type(svc), "_cx_frame_probs", lambda self, s: p)
    at = lambda sid: slice(*idx._key_rows[idx.sid_key[sid]])
    return svc, p, at


def _scenes(hits):
    return {h.scene_id for h in hits}


def test_scenes_full_of_it_dont_crowd_out_the_others(known):
    s, p, at = known
    for i in range(N):
        p[at(f"f{i}")] = 0.95 - i * 0.01                                   # every frame, each scene a little weaker
    hits, found = s.concept_found("look", top_k=N, per_scene=3)
    assert len(hits) == N and _scenes(hits) == {f"f{i}" for i in range(N)}  # room for one each: everyone's best
    assert found == {"moments": 3 * N, "scenes": N}
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert len(s.concept_search("look", top_k=None, per_scene=None)) == 40 * N


def test_a_scenes_moments_are_its_strongest_and_apart(known):
    s, p, at = known
    x = p[at("f0")]
    x[:] = 0.6
    x[10:14], x[30], x[5] = (0.9, 0.99, 0.98, 0.9), 0.8, 0.7                # 20–26 s, 60 s, 10 s
    hits, _ = s.concept_found("look", per_scene=3)
    assert [h.time for h in hits] == [22.0, 60.0, 10.0]
    x[:] = 0.1
    x[10:13] = 0.9
    assert len(s.concept_search("look", top_k=None)) == 1                  # one short stretch is one moment


def test_only_moments_that_show_it(known):
    s, p, at = known
    hits, found = s.concept_found("look")
    assert (hits, found["moments"], found["scenes"]) == ([], 0, 0) and "10% sure" in found["why"]
    p[at("f3").start + 4] = 0.51
    p[at("v3")] = 0.99                                                     # a VR scene isn't this concept's
    assert [(h.scene_id, h.time) for h in s.concept_search("look", top_k=500)] == [("f3", 8.0)]
    assert s.concept_found("look", min_score=0.6)[1]["moments"] == 0
    k = s.index().sid_key["f3"]
    s.concept_label("look", k, 8.0, 0, scene_id="f3")                      # you said no
    assert not s.concept_search("look")


def test_a_scene_you_marked_for_deletion_stays_out(known, monkeypatch):
    s, p, at = known
    p[at("f1")] = p[at("f2")] = 0.9
    monkeypatch.setattr(type(s), "hidden_scene_ids", lambda self: {"f1", "gone"})
    assert _scenes(s.concept_found("look")[0]) == {"f2"}
