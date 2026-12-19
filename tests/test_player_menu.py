"""Any player's right-click: the moment read on the scene's own timeline (Stash
plays some files directly, transcodes others from start=), and a 👍/👎 on a scene
Peaks hasn't processed yet kept until it has."""

import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("fastapi")

from test_ingest import stash, svc  # noqa: E402,F401


def _index(scene_ids=("1",), frames=300):
    from peaks.search import SearchIndex

    idx = SearchIndex(None, "m")
    n = frames * len(scene_ids)
    m = np.random.default_rng(0).standard_normal((n, 8)).astype(np.float32)
    idx.matrix = m / np.linalg.norm(m, axis=1, keepdims=True)
    idx.times = np.tile(np.arange(frames, dtype=np.float32) * 2.0, len(scene_ids))
    idx.keys = [f"k{s}" for s in scene_ids for _ in range(frames)]
    idx.scene_ids = [s for s in scene_ids for _ in range(frames)]
    idx._key_rows = {f"k{s}": (i * frames, (i + 1) * frames) for i, s in enumerate(scene_ids)}
    idx.key_meta = {f"k{s}": {"scene_id": s} for s in scene_ids}
    return idx


@pytest.fixture
def world(svc, monkeypatch, tmp_path):
    svc.cfg.modeling.labels_path = str(tmp_path / "labels.json")          # never the repo's
    box = {"idx": _index()}
    monkeypatch.setattr(type(svc), "index", lambda self, model=None: box["idx"])
    svc._meta["1"] = {"duration": 600.0}
    svc._meta["2"] = {"duration": 900.0}
    return box


def test_the_clock_is_read_on_the_scenes_timeline(svc, world):
    assert svc.scene_clock("1", 123.4) == {"t": 123.4, "embedded": True}                  # start=0: as is
    assert svc.scene_clock("1", 130.0, start=120, vdur=600)["t"] == 130.0                # played directly
    assert svc.scene_clock("1", 10.0, start=120, vdur=480)["t"] == 130.0                 # transcoded from 120
    assert svc.scene_clock("2", 10.0, start=120, vdur=780) == {"t": 130.0, "embedded": False}
    assert svc.scene_clock("2", 200.0, start=120)["t"] == 200.0                          # can't tell, past start


def test_a_thumb_on_an_unprocessed_scene_counts_once_it_is(svc, world):
    assert svc.add_pending_label("2", 130.0, 1)["pending"] == 1
    assert svc.add_pending_label("2", 130.2, 1)["pending"] == 1                          # same moment: once
    assert svc.apply_pending_labels() == {"applied": 0, "waiting": 1}                     # still no frames
    world["idx"] = _index(("1", "2"))                                                     # an embed later
    assert svc.apply_pending_labels() == {"applied": 1, "waiting": 0}
    labs = svc.list_labels(None)["labels"]
    assert any(str(x.get("scene_id")) == "2" and abs(x["time"] - 130.2) < 0.01 for x in labs)
    assert svc.apply_pending_labels() == {"applied": 0, "waiting": 0}                     # applied once


def test_old_pending_thumbs_are_dropped(svc, world):
    svc.add_pending_label("2", 10.0, 0)
    import json

    p = svc._pending_path()
    d = json.loads(p.read_text())
    d[0]["at"] = time.time() - 31 * 86400
    p.write_text(json.dumps(d))
    assert svc.apply_pending_labels() == {"applied": 0, "waiting": 0}


def test_the_routes(svc, world, monkeypatch):
    from test_ingest import _api

    c = _api(svc, monkeypatch)
    assert c.get("/api/scene/1/clock", params={"clock": 10, "start": 120, "vdur": 480}).json() == {"t": 130.0, "embedded": True}
    assert c.post("/api/label/pending", params={"scene_id": "2", "t": 5, "label": 1}).json() == {"pending": 1}
    assert c.delete("/api/label/pending", params={"scene_id": "2", "t": 5}).json() == {"pending": 0}
    r = c.post("/api/label/pending", params={"scene_id": "1", "t": 5, "label": 1}).json()  # has frames: a real label
    assert r["pending"] == 0
    assert c.post("/api/label/pending", params={"scene_id": "1", "t": 5, "label": 7}).status_code == 400
