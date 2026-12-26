"""Things that must not happen by accident: another website pressing Peaks' buttons, and
a Sync forgetting half the library because a disk was missing."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from fakestash import FakeStash  # noqa: E402
from peaks.cache import EmbeddingCache  # noqa: E402
from peaks.config import Config  # noqa: E402


@pytest.fixture
def svc(tmp_path, monkeypatch):
    import peaks.web.service as svc_mod

    cfg = Config()
    cfg.embedding.cache_dir = str(tmp_path / "cache")
    cfg.modeling.dir = str(tmp_path / "models")
    stash = FakeStash({"1": {}})
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    return svc_mod.Service(cfg)


def test_another_website_cant_change_anything(svc, monkeypatch):
    import peaks.web.app as app_mod

    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)
    api = TestClient(app_mod.create_app(svc.cfg), base_url="http://192.168.1.2:8800")
    go = lambda **h: api.post("/api/library/copies?action=off", headers=h).status_code  # noqa: E731
    for origin in ("http://evil.example", "null", "http://192.168.1.2.evil.example", "http://[bad"):
        assert go(Origin=origin) == 403, origin
    assert svc.copies_settings()["on"] is True
    assert api.get("/api/library/copies", headers={"Origin": "http://evil.example"}).status_code == 200   # looking is fine
    assert go(Origin="http://192.168.1.2:8800") == 200                                      # Peaks itself
    assert go() == 200                                                                    # not a web page
    assert go(**{"Origin": "https://peaks.home", "X-Forwarded-Host": "peaks.home"}) == 200     # behind a proxy
    assert go(**{"Origin": "https://peaks.home", "Sec-Fetch-Site": "same-origin"}) == 200


def test_sync_asks_before_forgetting_a_good_part_of_the_library(svc, monkeypatch):
    model, cache = svc._model_name(), EmbeddingCache(svc.cfg.embedding.cache_dir)
    for i in range(100):
        cache.save(f"k{i}", model, np.array([0.0], np.float32), np.ones((1, 4), np.float32), meta={"scene_id": str(i), "path": f"/d/{i}"})
    import peaks.pipeline as pl

    monkeypatch.setattr(pl, "scene_key", lambda s: s.key)
    here = lambda n: setattr(svc.client(), "iter_scenes", lambda *a: iter(  # noqa: E731
        [SimpleNamespace(id=str(i), key=f"k{i}", path=f"/d/{i}") for i in range(n)]))
    here(70)                                                               # a disk with 30 scenes is missing
    r = svc.run_sync()
    assert r["held_back"] == 30 and r["pruned"] == 0 and len(list(cache.keys(model))) == 100
    r = svc.run_sync(force=True)                                           # you said they're really gone
    assert r["pruned"] == 30 and "held_back" not in r
    here(65)
    assert svc.run_sync()["pruned"] == 5                                   # a few deletes: as always


def test_a_damaged_list_is_set_aside_not_overwritten(tmp_path):
    from peaks.config import Config
    from peaks.web.service import Service

    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "c"), str(tmp_path / "m")
    svc = Service(cfg)
    for path, read, empty in ((svc._orph_path(), svc._orph_no, {}), (svc._dq_path(), lambda: svc._dq()["items"], []),
                              (svc._dupe_ignore_path(), svc._dupe_ignored, set()), (svc._pr_path(), svc._pr_state, {})):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"half": ')
        assert read() == empty and [f.read_text() for f in path.parent.glob(path.name + ".damaged-*")] == ['{"half": '], path


def test_a_collection_with_a_dot_in_its_name(tmp_path):
    from peaks.config import Config
    from peaks.web.service import Service

    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "c"), str(tmp_path / "m")
    svc = Service(cfg)
    svc.save_collection("Vol. 1", [], live=True, query="a")
    svc.save_collection("Vol. 2", [], live=True, query="b")
    safe = [c["safe"] for c in svc.list_collections()]
    assert len(safe) == 2 and all(svc.load_collection(s)["name"] in ("Vol. 1", "Vol. 2") for s in safe)
    assert svc.delete_collection(safe[0])["removed"] and [c["safe"] for c in svc.list_collections()] == safe[1:]


def test_an_accented_password_works(tmp_path):
    from fastapi.testclient import TestClient

    from peaks.config import Config
    from peaks.web.app import create_app

    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "c"), str(tmp_path / "m")
    cfg.auth.password = "légendé"
    c = TestClient(create_app(cfg))
    assert c.post("/api/login", json={"password": "legende"}).status_code == 401
    assert c.post("/api/login", json={"password": "légendé"}).status_code == 200
