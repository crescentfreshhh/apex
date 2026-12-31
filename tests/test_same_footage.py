"""The same footage, told from stored frames: every kind of copy is found, and lookalikes aren't."""

import numpy as np
import pytest

from peaks import samefootage as sf

D = 96


class Film:
    """A performer and a set (the same for every film of `who`), and shots that change."""

    def __init__(self, who, seed, dur=900.0, shot=20.0, still=0.0):
        w, r = np.random.default_rng(who), np.random.default_rng(seed)
        self.base, self.dur = 3 * w.standard_normal(D), dur
        poses = w.standard_normal((8, D))                                # what this performer does on this set
        n = int(dur / shot) + 2
        self.at = np.arange(n) * shot
        self.k = (1 - still) * (poses[r.integers(0, 8, n)] + 0.6 * r.standard_normal((n, D)))

    def __call__(self, t):
        return self.base + np.stack([np.interp(t, self.at, self.k[:, i]) for i in range(D)], axis=1)


def scan(film, seed, step=2.0, a=0.0, b=None, intro=0.0, speed=1.0, noise=0.25, tint=0.0, skip=None):
    r = np.random.default_rng(seed)
    b = film.dur if b is None else b
    length = (b - a) / speed + intro
    t = np.unique(np.clip(np.arange(0, length, step) - r.uniform(0, 3, len(np.arange(0, length, step))), 0, None))
    s = a + (t - intro) * speed
    if skip:
        s = np.where(s >= skip[0], s + skip[1], s)
        t, s = t[s < b], s[s < b]
    v = film(np.clip(s, 0, film.dur))
    v[t < intro] = 5 * np.random.default_rng(77).standard_normal(D)
    v = v + tint * np.random.default_rng(5).standard_normal(D) + noise * r.standard_normal(v.shape)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return sf.changes(sf.track(t, v.astype(np.float32) @ sf.projection(D)))


@pytest.fixture(scope="module")
def film():
    return Film(1, 10)


@pytest.mark.parametrize("how", [
    dict(noise=0.5), dict(tint=1.0), dict(step=8.0), dict(intro=40.0), dict(a=40.0), dict(speed=25 / 24), dict(skip=(400.0, 60.0))])
def test_every_kind_of_copy_is_the_same_video(film, how):
    m = sf.compare(scan(film, 1), scan(film, 2, **how))
    assert m.kind == "same", m


def test_the_same_moment_in_both(film):
    m = sf.compare(scan(film, 1), scan(film, 2, intro=40.0))
    assert abs(m.shift - 40) < 3 and m.rate == 1
    m = sf.compare(scan(film, 2, a=100.0), scan(film, 1))
    assert abs(m.shift - 100) < 3
    m = sf.compare(scan(film, 1), scan(film, 2, speed=25 / 24))
    assert abs(800 * m.rate + m.shift - 800 * 24 / 25) < 6


def test_a_clip_is_part_of_the_whole_either_way_round(film):
    whole, clip = scan(film, 1), scan(film, 2, a=300.0, b=480.0)
    m, n = sf.compare(whole, clip), sf.compare(clip, whole)
    assert m.kind == n.kind == "part"
    assert m.b > 0.9 and m.a < 0.35 and abs(m.at[0] - 300) < 25
    assert (n.a, n.b) == (m.b, m.a) and abs(n.shift - 300) < 3 and abs(m.shift + 300) < 3


def test_the_same_performer_and_set_isnt_enough(film):
    for seed in range(20, 60):
        other = scan(Film(1, seed), seed)
        assert sf.compare(scan(film, 1), other).kind is None
        assert sf.compare(scan(film, 1, a=300.0, b=480.0), other).kind is None


def test_still_scenes_dont_match_by_accident():
    a, b = Film(1, 3, still=1.0), Film(1, 4, still=1.0)
    for s in range(20):
        assert sf.compare(scan(a, s, noise=0.05), scan(b, 100 + s, noise=0.05)).kind is None


def test_scenes_that_repeat_themselves_dont_match_by_accident():
    def loop(seed):
        f = Film(1, seed)
        two = f.k[:2].copy()
        f.k = two[np.random.default_rng(seed).integers(0, 2, len(f.k))]       # back and forth between two things, in no order
        f.k += 0.1 * np.random.default_rng(seed + 1).standard_normal(f.k.shape)
        return f
    base = loop(3)
    for s in range(20, 40):
        other = loop(s)
        other.k = base.k[:1] * (np.random.default_rng(s).random((len(base.k), 1)) < 0.5) + base.k[1:2] * 0.1
        assert sf.compare(scan(base, 1), scan(other, s)).kind != "same"


def test_nothing_to_go_by():
    e = np.zeros((0, sf.DIM), np.float32)
    assert sf.compare(e, e).kind is None
    assert len(sf.track(np.array([1.0]), np.ones((1, 4), np.float32))) == 0
    z = np.zeros((50, sf.DIM), np.float32)
    assert sf.compare(z, z).kind is None


def test_groups_never_chain():
    same = {frozenset("ab"): 1, frozenset("bc"): 1, frozenset("xy"): 1}
    asked = []

    def ask(a, b):
        asked.append({a, b})
        return False
    assert sorted(map(sorted, sf.groups("abcxy", same, ask))) == [["a", "b"], ["x", "y"]]
    assert {"a", "c"} in asked
    assert sorted(map(sorted, sf.groups("abcxy", same, lambda a, b: True))) == [["a", "b", "c"], ["x", "y"]]
