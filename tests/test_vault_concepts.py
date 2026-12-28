"""The vault goes by the same concepts as the rest of Peaks."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")
pytest.importorskip("sklearn")

from test_concept_count import flat, taught  # noqa: E402,F401
from test_concept_own_lists import lib  # noqa: E402,F401


@flat
def test_it_scores_by_the_concepts_a_scene_has(taught, monkeypatch):  # noqa: F811
    s, r = taught, np.random.default_rng(1)
    idx = s._hl_loaded(s._model_name())
    rows = [{**x, "performer_ids": [f"p{i % 60}"], "performers": [f"Name {i % 60}"], "tier": ("legendaire", "exceptionnelle", None)[i % 3], "duration": 1200.0}
            for i, x in enumerate(s._catalogue_all())]
    monkeypatch.setattr(type(s), "_catalogue_all", lambda self, refresh=False: rows)
    monkeypatch.setattr(type(s), "_taste_scores", lambda self, m, profile=None, wait=True: (r.random(idx.size).astype(np.float32), "classifier"))
    s.concepts_in_run(), s.concept_grades_run()
    assert s.vault_run()
    got, d, reg = s.concepts_in(), s._vault_read(), s._cx_reg()
    assert len(d["scenes"]) >= 400
    for sid, x in d["scenes"].items():
        assert {reg[c]["name"] for c in x["has"]} == set(got.get(sid, [])), sid
        assert x["ck"] == (sid in got)
    n = np.array([len(x["has"]) for x in d["scenes"].values()])
    c = np.array([x["c"] for x in d["scenes"].values()])
    assert c[n == n.max()].mean() > c[n == n.min()].mean() + 0.2 and n.max() > n.min()                                # more of what you like is worth more
    first = next(k for k, x in d["scenes"].items() if x["has"])
    p = next(iter(d["scenes"][first]["p"]))
    if first in s._vault_lists()["who"][p]["open"]:
        s.vault_no(p, first)
        why = next(x for x in s.vault_of(p)["items"] if x["scene_id"] == first)["seen"]["why"][0]
        assert why.startswith(f"{len(got[first])} of your concepts: ")
