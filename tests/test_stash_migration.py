"""Stash updated but its database not migrated: Peaks says what to do instead
of "500", and its 5-minute check waits with one light query."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

pytest.importorskip("fastapi")

from test_ingest import stash, svc  # noqa: E402,F401

ERR = {"errors": [{"message": "database schema version 86 does not match required schema version 87",
                   "path": ["findDuplicateScenes"]}], "data": None}


class _Resp:
    def __init__(self, body, status=200):
        self.status_code, self._b = status, body
        self.text = str(body)

    def json(self):
        return self._b


@pytest.fixture(autouse=True)
def _clear():
    from peaks.stash_client import MIGRATION

    MIGRATION.update(at=None, detail=None)
    yield
    MIGRATION.update(at=None, detail=None)


def test_the_schema_mismatch_reads_as_migrate_and_clears_once_stash_answers():
    from peaks.stash_client import MIGRATION, StashClient, StashNeedsMigration

    c = StashClient("http://stash.invalid:9999")
    answers = [_Resp(ERR), _Resp({"data": {"version": {"version": "v0.29"}}})]
    c.session.post = lambda *a, **k: answers.pop(0)
    with pytest.raises(StashNeedsMigration) as e:
        c.execute("query { findDuplicateScenes { id } }")
    assert "press Migrate" in str(e.value) and "86" in e.value.detail and MIGRATION["at"]
    c.execute("query { version { version } }")
    assert MIGRATION["at"] is None


def test_pages_say_migrate_not_500(svc, stash, monkeypatch):
    from test_ingest import _api

    from peaks.stash_client import StashNeedsMigration

    def refuse(*a, **k):
        from peaks.stash_client import MIGRATION
        import time

        MIGRATION.update(at=time.time(), detail="database schema version 86 does not match required schema version 87")
        raise StashNeedsMigration(MIGRATION["detail"])
    c = _api(svc, monkeypatch)
    monkeypatch.setattr(stash, "update_scene", refuse, raising=False)
    monkeypatch.setattr(stash, "scene_details", refuse, raising=False)
    r = c.post("/api/scene/1/performers/add", json={"performer_id": "5"})
    assert r.status_code == 503 and "press Migrate" in r.json()["detail"]
    assert "press Migrate" in c.get("/api/capabilities").json()["stash_migration"]
