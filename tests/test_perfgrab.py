"""Her missing scenes in 4K: StashDB scenes of hers you don't own, one live
flat 2160p copy each from Prowlarr, grabbed into qBittorrent only on a
confirmed click — and never twice (shared with Discover)."""

import pytest

pytest.importorskip("fastapi")

from test_discover import FakeBox, _sb  # noqa: E402
from test_upgrades import FakeProwlarr, FakeQbt, _rel, stash, svc  # noqa: E402,F401

BOX = {"endpoint": "https://stashdb.org/graphql", "name": "StashDB"}


def _world(svc, monkeypatch, linked=True):
    import peaks.web.service as svc_mod

    monkeypatch.setattr(svc_mod.Service, "_disc_local", lambda self, ep: {
        "performers": {"1": "sb-jane" if linked else None}, "studios": {}, "owned": {"s-owned"}})
    monkeypatch.setattr(svc_mod.Service, "_perf_info", lambda self, pid: {"id": "1", "name": "Jane Doe"})
    svc.save_upgrade_settings({"url": "http://prowlarr", "api_key": "k"})
    j = [("sb-jane", "Jane Doe")]
    return FakeBox({"sb-jane": [
        _sb("s-owned", "Already Mine", "Vixen", j),
        _sb("s-a", "Sunset Dreams", "Vixen", j, "2023-05-14"),
        _sb("s-b", "Night Swim", "Tushy", j, "2024-01-02"),
        _sb("s-c", "Garden Party", "Blacked", j, "2022-07-08"),
    ]})


def test_find_keeps_one_live_flat_4k_copy_per_missing_scene(svc, monkeypatch):
    box = _world(svc, monkeypatch)
    fake = FakeProwlarr([
        _rel("Vixen.23.05.14.Jane.Doe.Sunset.Dreams.2160p", guid="a4k", seeders=9),
        _rel("Vixen.23.05.14.Jane.Doe.Sunset.Dreams.2160p.REPACK", guid="a4k2", seeders=40),
        _rel("Vixen.23.05.14.Jane.Doe.Sunset.Dreams.1080p", guid="a1080", seeders=99),
        _rel("Tushy.24.01.02.Jane.Doe.Night.Swim.2160p", guid="b-dead", seeders=1),          # not live
        _rel("Tushy.24.01.02.Jane.Doe.Night.Swim.VR.2160p", guid="b-vr", seeders=50),        # VR
        _rel("Blacked.22.07.08.Jane.Doe.Garden.Party.1080p", guid="c1080"),                 # no 4K
    ])
    r = svc.run_perf_grab("1", box=(box, BOX), client=fake, gap=0)
    assert r == {"unlinked": False, "missing": 3, "found": 1, "errors": 0, "broad": 4, "per_scene": 2}
    assert fake.searches[:4] == ["Jane Doe 2160p", "Blacked Jane Doe 2160p", "Tushy Jane Doe 2160p",
                                 "Vixen Jane Doe 2160p"]                     # her name, then each studio
    assert len(fake.searches) == 6                                           # then one each for the two left
    d = svc.perf_grab("1")
    by = {x["id"]: x for x in d["items"]}
    assert "s-owned" not in by
    assert by["s-a"]["state"] == "ready" and by["s-a"]["release"]["guid"] == "a4k2"   # the best seeded 4K
    assert by["s-b"]["state"] == by["s-c"]["state"] == "no4k"
    assert d["ready"] == 1 and d["ready_bytes"] == int(8e9) and d["items"][0]["id"] == "s-a"


def test_grab_adds_only_confirmed_found_copies_once(svc, monkeypatch):
    box = _world(svc, monkeypatch)
    fake, qbt = FakeProwlarr([_rel("Vixen.23.05.14.Jane.Doe.Sunset.Dreams.2160p", guid="a4k")]), FakeQbt()
    svc.run_perf_grab("1", box=(box, BOX), client=fake, gap=0)
    assert not qbt.added                                                    # finding never downloads
    with pytest.raises(LookupError):
        svc.perf_grab_go("1", ["s-c"], client=fake, qbt=qbt)                # no 4K copy found for it
    r = svc.perf_grab_go("1", ["s-a"], client=fake, qbt=qbt)
    assert r["grabbed"] == 1 and len(qbt.added) == 1
    assert svc.perf_grab("1")["items"][0]["state"] == "grabbed"
    assert svc._disc_load()["decided"]["s-a"]["state"] == "grabbed"        # Discover won't offer it either
    r = svc.perf_grab_go("1", ["s-a"], client=fake, qbt=qbt)
    assert r["grabbed"] == 0 and r["skipped"] == 1 and len(qbt.added) == 1


def test_an_unlinked_performer_says_so(svc, monkeypatch):
    box = _world(svc, monkeypatch, linked=False)
    assert svc.run_perf_grab("1", box=(box, BOX), client=FakeProwlarr([]), gap=0)["unlinked"]
    assert svc.perf_grab("1")["unlinked"] and box.calls == []


def test_the_api_needs_a_confirmation(svc, monkeypatch):
    from test_ingest import _api

    c = _api(svc, monkeypatch)
    assert c.post("/api/performer/1/grab", json={"ids": ["s-a"]}).status_code == 400
    assert c.get("/api/performer/1/grab").json()["items"] == []


def test_broad_searches_spare_the_per_scene_ones_and_results_show_mid_run(svc, monkeypatch):
    box = _world(svc, monkeypatch)
    seen_mid = []

    class Slow(FakeProwlarr):
        def search(self, query, categories=None):
            if "2160p" not in query:                                         # a per-scene search: the broad finds are saved
                seen_mid.append(svc.perf_grab("1")["ready"])
            return super().search(query, categories)
    fake = Slow([_rel("Vixen.23.05.14.Jane.Doe.Sunset.Dreams.2160p", guid="a"),
                 _rel("Tushy.24.01.02.Jane.Doe.Night.Swim.2160p", guid="b")])
    r = svc.run_perf_grab("1", box=(box, BOX), client=fake, gap=0)
    assert r["found"] == 2 and r["per_scene"] == 1                           # only Garden Party needed its own search
    assert seen_mid == [2]
    assert not svc.perf_grab("1")["partial"]


class _Paused(Exception):
    status = 429


def test_a_paused_indexer_falls_back_to_another_copy_and_is_skipped_after(svc, monkeypatch):
    box = _world(svc, monkeypatch)

    def rel(title, guid, indexer, seeders):
        return {**_rel(title, guid=guid, seeders=seeders), "indexer": indexer}

    class Fake(FakeProwlarr):
        def fetch_torrent(self, download_url, magnet_url=None):
            self.grabs.append(download_url)
            if "pA" in download_url or "pB" in download_url:
                raise _Paused("this indexer is paused by Prowlarr until 12/05/2026 18:43:46")
            return "torrent", b"d4:infod4:name3:abcee"
    fake, qbt = Fake([rel("Vixen.23.05.14.Jane.Doe.Sunset.Dreams.2160p", "pA", "Busy", 90),
                      rel("Vixen.23.05.14.Jane.Doe.Sunset.Dreams.2160p.x265", "okA", "Calm", 20),
                      rel("Tushy.24.01.02.Jane.Doe.Night.Swim.2160p", "pB", "Busy", 50)]), FakeQbt()
    svc.run_perf_grab("1", box=(box, BOX), client=fake, gap=0)
    by = {x["id"]: x for x in svc.perf_grab("1")["items"]}
    assert by["s-a"]["release"]["guid"] == "pA" and by["s-a"]["alts"][0]["guid"] == "okA"
    fake.grabs.clear()
    r = svc.perf_grab_go("1", ["s-a", "s-b"], client=fake, qbt=qbt)
    assert r["grabbed"] == 1 and len(qbt.added) == 1                       # s-a from the other indexer
    assert [f["id"] for f in r["failed"]] == ["s-b"] and "paused" in r["failed"][0]["error"]
    assert sum("pB" in g for g in fake.grabs) == 0                          # the paused indexer isn't asked again
    assert {x["id"]: x["state"] for x in svc.perf_grab("1")["items"]}["s-b"] == "ready"   # still there to retry


def test_prowlarr_says_plainly_when_an_indexer_is_paused():
    from peaks.prowlarr import ProwlarrClient, ProwlarrError

    class R:
        status_code, headers, content = 429, {}, b"<?xml"
        text = ('<?xml version="1.0" encoding="UTF-8"?> <error code="429" description="Indexer is disabled till '
                '12/05/2026 18:43:46 due to recent failures." />')

        def json(self):
            raise ValueError
    c = ProwlarrClient("http://prowlarr:9696", "k")
    c.s.get = lambda *a, **k: R()
    with pytest.raises(ProwlarrError) as e:
        c.fetch_torrent("http://prowlarr:9696/3/download?link=x")
    assert e.value.status == 429
    assert str(e.value) == ("this indexer is paused by Prowlarr until 12/05/2026 18:43:46 after recent failures "
                            "— try again after that")
