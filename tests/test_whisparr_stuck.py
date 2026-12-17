"""Whisparr's "needs help importing": its stuck queue items grouped into plain
reasons, Peaks' own downloads recognised by info-hash, a category clash
reported, and a plain message when Whisparr can't be asked. Read-only."""

import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from peaks import whisparr as wh  # noqa: E402


def _rec(title, msg, h="", state="importPending", status="warning", size=1e9):
    return {"title": title, "downloadId": h, "size": size, "trackedDownloadState": state,
            "trackedDownloadStatus": status, "statusMessages": [{"title": title, "messages": [msg]}]}


QUEUE = [
    _rec("A.2160p", "Not an upgrade for existing scene file(s)", h="aa"),
    _rec("B.2160p", "Unknown Scene", h="bb"),
    _rec("C.2160p", "Scene match is not close enough: 62.3% vs 80%. Manual Import required", h="cc"),
    _rec("D", "No files found are eligible for import in /downloads/d", h="dd"),
    _rec("E", "Sample", h="ee"),
    _rec("F", "Import failed, path does not exist or is not accessible by Whisparr: /data/x"),
    {"title": "G downloading", "downloadId": "gg", "trackedDownloadState": "downloading",
     "trackedDownloadStatus": "ok", "statusMessages": []},
]


def test_stuck_items_are_grouped_by_plain_reason():
    out = wh.stuck_items(QUEUE, ours={"BB", "cc"})
    by = {g["reason"]: g for g in out["groups"]}
    assert out["total"] == 6 and out["peaks"] == 2                         # the downloading one isn't stuck
    assert by["no_match"]["n"] == 2 and by["no_match"]["peaks"] == 2
    assert by["not_upgrade"]["n"] == 1 and by["no_video"]["n"] == 2 and by["path"]["n"] == 1
    assert out["groups"][0]["reason"] == "no_match"                        # biggest first
    assert all(g["todo"] for g in out["groups"])
    assert by["path"]["items"][0]["message"].startswith("Import failed")


def test_whisparr_download_categories():
    clients = [{"enable": True, "fields": [{"name": "tvCategory", "value": "whisparr"},
                                           {"name": "tvImportedCategory", "value": "done"}]},
               {"enable": False, "fields": [{"name": "category", "value": "off"}]}]
    assert wh.client_categories(clients) == {"whisparr"}


def test_info_hash_of_a_torrent_and_a_magnet():
    info = b"d6:lengthi5e4:name1:x12:piece lengthi16384e6:pieces20:" + b"\0" * 20 + b"e"
    torrent = b"d8:announce3:url4:info" + info + b"e"
    assert wh.info_hash("torrent", torrent) == hashlib.sha1(info).hexdigest().upper()
    assert wh.info_hash("magnet", "magnet:?xt=urn:btih:" + "ab" * 20 + "&dn=x") == "AB" * 20
    assert wh.info_hash("torrent", b"not a torrent") is None


@pytest.fixture
def svc(tmp_path, monkeypatch):
    import peaks.web.service as svc_mod
    from peaks.config import Config

    cfg = Config()
    cfg.embedding.cache_dir = str(tmp_path / "cache")
    cfg.modeling.dir = str(tmp_path / "models")
    s = svc_mod.Service(cfg)
    conf = tmp_path / "config.xml"
    conf.write_text("<Config><ApiKey>k</ApiKey></Config>")
    monkeypatch.setattr(type(s), "seedjob_settings",
                        lambda self: {"whisparr_config": str(conf), "whisparr_url": "http://w"})
    return s


class _R:
    def __init__(self, code, body):
        self.status_code, self._b = code, body

    def json(self):
        return self._b


def test_category_clash_and_peaks_downloads(svc, monkeypatch):
    import requests

    info = b"d4:name1:ye"
    svc.note_grab("torrent", b"d4:info" + info + b"e", "performer", "whisparr")
    h = hashlib.sha1(info).hexdigest().upper()

    def get(url, **kw):
        assert kw["headers"] == {"X-Api-Key": "k"}
        if url.endswith("/queue"):
            return _R(200, {"records": [_rec("Mine", "Unknown Scene", h=h.lower())]})
        return _R(200, [{"enable": True, "fields": [{"name": "tvCategory", "value": "whisparr"}]}])
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(type(svc), "_upg_category", lambda self: "whisparr")
    out = svc.whisparr_stuck()
    assert out["clash"] == "whisparr" and out["peaks"] == 1 and out["total"] == 1
    monkeypatch.setattr(type(svc), "_upg_category", lambda self: "1")
    assert svc.whisparr_stuck(refresh=True)["clash"] is None


def test_whisparr_down_says_so_plainly(svc, monkeypatch):
    import requests

    def down(url, **kw):
        raise requests.ConnectionError("nope")
    monkeypatch.setattr(requests, "get", down)
    with pytest.raises(RuntimeError, match="isn't answering"):
        svc.whisparr_stuck()
