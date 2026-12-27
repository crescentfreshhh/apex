"""The seedbox jobs Peaks took over from the Unraid scripts: pull (only new
files, a few at a time, perms + .done per file, runs.log / pull.failing as
before), purge (the script's rules, a dry run first, the one qBittorrent
write), the report (counts only — never a file name), the cutover guard and
the schedule."""

import os
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fakestash import FakeStash  # noqa: E402
from peaks import seedjobs as sj  # noqa: E402
from peaks.config import Config  # noqa: E402

HERE = Path(__file__).parent

# --- pure rules ---------------------------------------------------------------------


def test_wanted_files_match_the_scripts_filter():
    assert sj.wanted("Show/clip.mp4") and sj.wanted("a/b.funscript")
    assert not sj.wanted("Show/Sample/clip.mp4") and not sj.wanted("clip-sample.mkv")
    assert not sj.wanted("x.nfo") and not sj.wanted("x.mp4.!qB") and not sj.wanted("cover.jpg")


def test_new_files_skip_what_is_done():
    assert sj.new_files(["b.mp4", "a.mp4", " ", "a.mp4"], {"a.mp4"}) == ["b.mp4"]


def test_rclone_stats_lines():
    assert sj.rclone_stats('{"stats": {"bytes": 50, "totalBytes": 100, "speed": 2.5}}') == \
        {"bytes": 50, "total": 100, "speed": 2.5, "eta": None}
    assert sj.rclone_stats('{"msg": "Copied"}') is None and sj.rclone_stats("not json") is None


BASE = "/home/me/downloads/qbittorrent"


def _t(h, folder, progress=1.0, size=1e9, name="T"):
    return {"hash": h, "save_path": f"{BASE}/{folder}", "progress": progress, "size": size, "name": name}


def test_purge_plan_follows_the_scripts_rules():
    torrents = [
        _t("a", "1"),                                    # all pulled → delete
        _t("b", "1"),                                    # one file missing → keep
        _t("c", "vr", progress=0.4),                     # still downloading → keep
        _t("d", "1"),                                    # file list unreadable → keep
        _t("e", "other"),                                # other folder → not even considered
        _t("f", "1"),                                    # only a sample + nfo → nothing to verify → keep
        _t("w1", "arr/whisparr"), _t("w2", "arr/whisparr"), _t("w3", "arr/whisparr"),
    ]
    files = {
        "a": [{"name": "A/a.mp4"}, {"name": "A/a.funscript"}, {"name": "A/a.nfo"},
              {"name": "A/extra.mp4", "priority": 0}],    # deselected: never downloaded
        "b": [{"name": "B/b1.mp4"}, {"name": "B/b2.mp4"}],
        "d": None,
        "f": [{"name": "F/Sample/s.mp4"}, {"name": "F/f.nfo"}],
    }
    done = {"1": {"A/a.mp4", "A/a.funscript", "B/b1.mp4"}, "vr": set()}
    w = {"ok": True, "imported": {"W1", "W2"}, "queued": {"W2"}}
    plan = {d["hash"]: d for d in sj.purge_plan(torrents, files, done, BASE, ("1", "vr"), "arr/whisparr", w)}
    assert "e" not in plan
    assert plan["a"]["delete"] and plan["a"]["why"] == "all 2 files confirmed on Jarvis"
    assert plan["b"]["why"] == "1 of 2 files not pulled yet" and not plan["b"]["delete"]
    assert plan["c"]["why"] == "still downloading" and plan["d"]["why"] == "couldn't list its files"
    assert plan["f"]["why"] == "no video files found to verify"
    assert plan["w1"]["delete"] and not plan["w2"]["delete"] and not plan["w3"]["delete"]
    down = {d["hash"]: d for d in sj.purge_plan(torrents, files, done, BASE, ("1", "vr"), "arr/whisparr", {"ok": False})}
    assert not any(down[h]["delete"] for h in ("w1", "w2", "w3"))     # Whisparr down: leave them


def test_the_report_never_names_a_file():
    now = 1_800_000_000.0
    runs = [{"at": now - 600, "kind": "pull", "ok": True, "count": 2, "bytes": None},
            {"at": now - 7200, "kind": "pull", "ok": False, "count": 0, "bytes": None},
            {"at": now - 3600, "kind": "purge", "ok": True, "count": 3, "bytes": 5_000_000_000}]
    pulled = [{"t": now - 500, "cat": "1", "rel": "Secret Title/secret.mp4", "path": "/x", "size": 2e9, "ext": "mp4",
               "scene_id": "9"},
              {"t": now - 400, "cat": "1", "rel": "Secret Title/secret.funscript", "size": 1e3, "ext": "funscript"},
              {"t": now - 90000, "cat": "vr", "rel": "old.mp4", "size": 1e9, "ext": "mp4"}]
    rep = sj.report(runs, pulled, {"9": {"tier": "legendaire", "identified": True}}, now, "live")
    assert rep["came_in"]["files"] == 2 and rep["came_in"]["graded"] == 1 and rep["came_in"]["identified"] == 1
    assert rep["purge"] == {"runs": 1, "deleted": 3, "freed_bytes": 5_000_000_000, "mode": "live"}
    assert rep["issues"] == ["1 pull run(s) failed"]
    assert "secret" not in repr(rep).lower() and "Secret" not in repr(rep)


# --- the service, with the fake rclone ------------------------------------------------

@pytest.fixture
def env(tmp_path, monkeypatch):
    import peaks.web.service as svc_mod

    box = tmp_path / "box"
    for rel in ("1/Show A/a.mp4", "1/Show A/a.funscript", "1/b.mp4", "vr/v.mp4"):
        p = box / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 1000)
    state = tmp_path / "seedbox"
    state.mkdir()
    lib = tmp_path / "data"
    (lib / "norating").mkdir(parents=True)
    (lib / "VR").mkdir()
    fake = tmp_path / "rclone"
    fake.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_rclone.py'} \"$@\"\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PEAKS_RCLONE", str(fake))
    monkeypatch.setenv("PEAKS_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.delenv("PEAKS_SEEDBOX_REMOTE", raising=False)
    cfg = Config()
    cfg.embedding.cache_dir = str(tmp_path / "cache")
    cfg.modeling.dir = str(tmp_path / "models")
    cfg.modeling.labels_path = str(tmp_path / "labels.json")
    cfg.seedbox.dir = str(state)
    stash = FakeStash({})
    stash.library_paths = lambda: [str(lib)]
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    svc = svc_mod.Service(cfg)
    (tmp_path / "filters.txt").write_text("+ *.mp4\n")
    svc.save_seedjob_settings({"remote": f"fake:{box}", "filter": str(tmp_path / "filters.txt"),
                               "owner": f"{os.getuid()}:{os.getgid()}",
                               "categories": [{"cat": "1", "dest": str(lib / "norating")},
                                              {"cat": "vr", "dest": str(lib / "VR")}]})
    return {"svc": svc, "box": box, "state": state, "lib": lib, "stash": stash}


def test_nothing_runs_before_the_cutover(env):
    svc = env["svc"]
    with pytest.raises(RuntimeError, match="Unraid seedbox scripts"):
        svc.run_seed_pull()
    assert not svc.seedjob_due("pull") and not svc.seedjob_due("purge")


def test_pull_brings_only_new_files_and_records_each(env):
    svc, state, lib = env["svc"], env["state"], env["lib"]
    svc.save_seedjob_settings({"cutover": True})
    (state / "1.done").write_text("1/already.mp4\nb.mp4\n")          # b.mp4 came down before
    out = svc.run_seed_pull()
    assert out == {"pulled": 3, "bytes": 3000, "errors": [],
                   "ingest": sorted([str(lib / "norating"), str(lib / "VR")])}
    assert (lib / "norating" / "Show A" / "a.mp4").exists() and not (lib / "norating" / "b.mp4").exists()
    assert (lib / "VR" / "v.mp4").exists()
    assert set((state / "1.done").read_text().splitlines()) >= {"Show A/a.mp4", "Show A/a.funscript", "b.mp4"}
    assert oct((lib / "norating" / "Show A" / "a.mp4").stat().st_mode & 0o777) == "0o666"
    assert oct((lib / "norating" / "Show A").stat().st_mode & 0o777) == "0o777"
    line = (state / "runs.log").read_text().strip().splitlines()[-1].split("|")
    assert line[1:] == ["pull", "ok", "3"]
    assert svc.run_seed_pull()["pulled"] == 0                       # second run: nothing new
    assert svc._sj_foreign_pull(time.time()) is None                # Peaks' own runs aren't "foreign"


def test_a_restart_mid_pull_still_hands_landed_files_to_ingest(env, monkeypatch):
    import peaks.web.service as svc_mod

    svc, lib = env["svc"], env["lib"]
    svc.save_seedjob_settings({"cutover": True})

    class Died(BaseException):
        pass

    def die(self, paths, files):          # the container goes down just before the hand-off
        raise Died()
    monkeypatch.setattr(svc_mod.Service, "_sj_hand_to_ingest", die)
    with pytest.raises(Died):
        svc.run_seed_pull()
    monkeypatch.undo()
    assert svc._sj_load().get("landing")                  # landed, not handed over
    assert not svc._sj_load().get("ingest_pending")

    again = svc_mod.Service(svc.cfg)                       # the restart
    again.client = svc.client
    assert again.resume_seed_landings() == 3
    pending = again._sj_load()["ingest_pending"]
    assert set(pending["files"]) == {str(lib / "norating" / "Show A" / "a.mp4"), str(lib / "norating" / "b.mp4"),
                                     str(lib / "VR" / "v.mp4")}             # not the .funscript
    assert set(pending["paths"]) == {str(lib / "norating"), str(lib / "VR")}
    assert "landing" not in again._sj_load()
    assert again.resume_seed_landings() == 0               # once only
    assert any("interrupted" in a["text"] for a in again.seedjob_status()["alerts"])


def test_a_normal_pull_leaves_nothing_to_resume(env):
    svc = env["svc"]
    svc.save_seedjob_settings({"cutover": True})
    svc.run_seed_pull()
    assert "landing" not in svc._sj_load()
    assert svc.resume_seed_landings() == 0


def test_a_failed_file_fails_the_run_and_is_retried(env):
    svc, box, state = env["svc"], env["box"], env["state"]
    svc.save_seedjob_settings({"cutover": True})
    (box / "1" / "FAILME.mp4").write_bytes(b"x")
    out = svc.run_seed_pull()
    assert out["pulled"] == 4 and out["errors"] == ["[1] 1 of 4 file(s) failed; will retry next run"]
    assert (state / "pull.failing").exists() and "FAILME.mp4" not in (state / "1.done").read_text()
    assert (state / "runs.log").read_text().strip().splitlines()[-1].split("|")[1:3] == ["pull", "fail"]
    (box / "1" / "FAILME.mp4").unlink()
    svc.run_seed_pull()
    assert not (state / "pull.failing").exists()                     # recovered
    assert any("recovered" in a["text"] for a in svc.seedjob_status()["alerts"])


def test_a_listing_failure_skips_the_category(env, monkeypatch):
    svc = env["svc"]
    svc.save_seedjob_settings({"cutover": True})
    monkeypatch.setenv("FAKE_RCLONE_LSF_FAIL", "1")
    out = svc.run_seed_pull()
    assert out["pulled"] == 0 and len(out["errors"]) == 2 and "could not list" in out["errors"][0]


def test_pulls_run_a_few_at_a_time_and_never_overlap(env, monkeypatch):
    svc, box = env["svc"], env["box"]
    svc.save_seedjob_settings({"cutover": True, "parallel": 2})
    for i in range(6):
        (box / "1" / f"n{i}.mp4").write_bytes(b"x" * 100)
    monkeypatch.setenv("FAKE_RCLONE_SLEEP", "0.15")
    peak, live = [0], svc._sj_live()

    def watch():
        while not done.is_set():
            peak[0] = max(peak[0], len((live.get("pull") or {}).get("lanes") or {}))
            time.sleep(0.01)
    done = threading.Event()
    th = threading.Thread(target=watch, daemon=True)
    th.start()
    result = {}
    runner = threading.Thread(target=lambda: result.update(svc.run_seed_pull()))
    runner.start()
    time.sleep(0.3)
    assert svc.run_seed_pull() == {"skipped": "a pull is already running"}
    runner.join()
    done.set()
    th.join()
    assert result["pulled"] == 10 and 1 <= peak[0] <= 2          # 4 files + the 6 new ones


def test_a_pull_peaks_didnt_make_blocks_the_takeover(env):
    svc, state = env["svc"], env["state"]
    svc.save_seedjob_settings({"cutover": True})
    (state / "runs.log").write_text(f"{int(time.time()) - 300}|pull|ok|1\n")      # the Unraid script, still on
    assert "Unraid script still on" in svc.seedjob_status()["ready"]["pull"]
    with pytest.raises(RuntimeError, match="Peaks didn't make"):
        svc.run_seed_pull()


class FakeQbt:
    def __init__(self, torrents, files):
        self._t, self._f, self.deleted = torrents, files, []

    def torrents(self):
        return self._t

    def files(self, h):
        return self._f[h]

    def delete_torrents(self, hashes, delete_files=True):
        self.deleted.append((list(hashes), delete_files))


def _purge_env(env, mode="auto"):
    svc, state = env["svc"], env["state"]
    svc.cfg.seedbox.qbt_url, svc.cfg.seedbox.qbt_user, svc.cfg.seedbox.qbt_password = "http://q", "u", "p"
    svc.save_seedjob_settings({"cutover": True, "purge_mode": mode, "whisparr_folder": ""})
    (state / "1.done").write_text("Show A/a.mp4\n")
    base = str(env["box"])
    return FakeQbt([{"hash": "h1", "save_path": f"{base}/1", "progress": 1, "size": 4e9, "name": "Show A"},
                    {"hash": "h2", "save_path": f"{base}/1", "progress": 1, "size": 1e9, "name": "Other"}],
                   {"h1": [{"name": "Show A/a.mp4"}], "h2": [{"name": "Other/o.mp4"}]})


def test_purge_is_a_dry_run_for_the_first_three_days(env):
    q = _purge_env(env)
    out = env["svc"].run_seed_purge(client=q)
    assert out == {"dry": True, "delete": 1, "freed_bytes": 4_000_000_000, "kept": 1} and q.deleted == []
    st = env["svc"].seedjob_status()["purge"]
    assert st["dry"] and 2.9 < st["dry_days_left"] <= 3.0
    assert (env["state"] / "runs.log").read_text().strip().split("|")[1:] == ["purge", "ok", "0", "0"]


def test_purge_goes_live_after_the_dry_run(env):
    svc = env["svc"]
    q = _purge_env(env)
    s = svc._settings()["seedjobs"]
    s["purge_dry_until"] = time.time() - 1                       # three days later
    out = svc.run_seed_purge(client=q)
    assert not out["dry"] and q.deleted == [(["h1"], True)]
    assert (env["state"] / "runs.log").read_text().strip().split("|")[1:] == ["purge", "ok", "1", "4000000000"]
    assert any("dry run is over" in a["text"] for a in svc.seedjob_status()["alerts"])


def test_staying_in_dry_run_never_deletes(env):
    svc = env["svc"]
    q = _purge_env(env, mode="dry")
    svc._settings()["seedjobs"]["purge_dry_until"] = time.time() - 1
    assert svc.run_seed_purge(client=q)["dry"] and q.deleted == []


def test_the_report_counts_and_trims_runs_log(env):
    svc, state = env["svc"], env["state"]
    svc.save_seedjob_settings({"cutover": True})
    svc.run_seed_pull()
    old = int(time.time()) - 9 * 86400
    with open(state / "runs.log", "a") as fh:
        fh.write(f"{old}|pull|ok|5\n")
    rep = svc.run_seed_report()
    assert rep["came_in"]["files"] == 4 and rep["pull"]["ok"] == 1
    assert str(old) not in (state / "runs.log").read_text()          # older than 7 days: gone
    text = repr(rep) + repr(svc.seedjob_status()["alerts"])
    assert "a.mp4" not in text and "Show A" not in text and "v.mp4" not in text


def test_schedule(env):
    svc = env["svc"]
    svc.save_seedjob_settings({"cutover": True, "purge_at": "05:00"})
    now = svc._at_today("05:30", time.time())
    assert svc.seedjob_due("pull", now)
    svc._sj_update(lambda d: d["last"].__setitem__("pull", now - 600))
    assert not svc.seedjob_due("pull", now)                          # ran 10 min ago (every 30)
    assert svc.seedjob_due("report", svc._at_today("06:01", now))
    assert not svc.seedjob_due("report", svc._at_today("05:59", now))


def test_the_floor_never_shows_a_file_name_and_stays_ascii(env):
    import json

    from peaks.web.floor import floor_replay, floor_state
    from peaks.web.jobs import JobManager

    svc = env["svc"]
    svc.save_seedjob_settings({"cutover": True})
    jobs = JobManager()
    job = jobs.start("seed-pull", svc.run_seed_pull)
    for _ in range(200):
        if job.status != "running":
            break
        time.sleep(0.02)
    snap = json.dumps(floor_state(svc, jobs)) + json.dumps(floor_replay(svc))
    assert job.status == "done"
    assert "a.mp4" not in snap and "Show A" not in snap and "v.mp4" not in snap
    assert all(ord(c) < 127 for t in floor_state(svc, jobs)["ticker"] for c in t["text"])


# --- the hand-off: Stash scans exactly where the pull put files --------------------------

def test_a_pull_hands_exactly_its_folders_to_the_next_ingest(env):
    svc, box, lib = env["svc"], env["box"], env["lib"]
    svc.save_seedjob_settings({"cutover": True})
    for f in ("1/Show A/a.mp4", "1/Show A/a.funscript", "1/b.mp4"):
        (box / f).unlink()                                         # only VR is new
    out = svc.run_seed_pull()
    assert out["ingest"] == [str(lib / "VR")]
    p = svc._sj_load()["ingest_pending"]
    assert p["paths"] == [str(lib / "VR")] and p["files"] == [str(lib / "VR" / "v.mp4")]
    assert str(lib / "VR" / "v.mp4") in svc._watch_state()["done"]     # the watch won't ingest it again
    assert svc.seed_ingest_waiting()
    # the next pull with nothing new adds nothing
    assert svc.run_seed_pull()["ingest"] == []


def test_both_categories_and_a_funscript_alone_doesnt_count(env):
    svc, box, lib = env["svc"], env["box"], env["lib"]
    svc.save_seedjob_settings({"cutover": True})
    for f in ("1/Show A/a.mp4", "1/b.mp4"):
        (box / f).unlink()                                         # category 1 brings only a .funscript
    svc.run_seed_pull()
    assert svc._sj_load()["ingest_pending"]["paths"] == [str(lib / "VR")]
    (box / "1" / "new.mp4").write_bytes(b"x")
    svc.run_seed_pull()
    assert svc._sj_load()["ingest_pending"]["paths"] == sorted([str(lib / "VR"), str(lib / "norating")])


def test_the_scheduler_starts_the_ingest_on_those_folders(env, monkeypatch):
    import peaks.web.app as app_mod
    from peaks.web.jobs import JobManager

    svc, lib = env["svc"], env["lib"]
    svc.save_seedjob_settings({"cutover": True})
    svc.run_seed_pull()
    monkeypatch.setattr(type(svc), "capabilities", lambda self, refresh=False: {"ops": {"metadataScan": True}})
    calls = []
    monkeypatch.setattr(type(svc), "run_ingest", lambda self, j, embed_busy=None, paths=None, trigger="manual":
                        calls.append((sorted(paths), trigger)) or {"new": 0})
    jobs = JobManager()
    busy = jobs.start("embed", lambda j: time.sleep(0.3))
    assert app_mod._seed_ingest_go(svc, jobs) is None and svc.seed_ingest_waiting()   # waits for the embed
    while busy.status == "running":
        time.sleep(0.02)
    job = app_mod._seed_ingest_go(svc, jobs)
    while job.status == "running":
        time.sleep(0.02)
    assert calls == [(sorted([str(lib / "norating"), str(lib / "VR")]), "pull")]
    assert not svc.seed_ingest_waiting()


def test_a_failed_handoff_ingest_is_retried(env, monkeypatch):
    import peaks.web.app as app_mod
    from peaks.web.jobs import JobManager

    svc = env["svc"]
    svc.save_seedjob_settings({"cutover": True})
    svc.run_seed_pull()
    monkeypatch.setattr(type(svc), "capabilities", lambda self, refresh=False: {"ops": {"metadataScan": True}})

    def boom(self, j, embed_busy=None, paths=None, trigger="manual"):
        raise RuntimeError("Stash down")
    monkeypatch.setattr(type(svc), "run_ingest", boom)
    job = app_mod._seed_ingest_go(svc, JobManager())
    while job.status == "running":
        time.sleep(0.02)
    p = svc._sj_load()["ingest_pending"]
    assert job.status == "error" and len(p["paths"]) == 2
    assert not svc.seed_ingest_waiting() and svc.seed_ingest_waiting(now=time.time() + 601)


def test_destinations_stash_wont_scan_are_flagged(env):
    svc, stash, lib = env["svc"], env["stash"], env["lib"]
    assert svc.seedjob_status()["warnings"] == []
    stash.library_paths = lambda: [str(lib / "norating")]          # #VR isn't a Stash library folder
    w = svc.seedjob_status()["warnings"]
    assert len(w) == 1 and w[0].startswith(f"Stash doesn't scan {lib / 'VR'}")
    svc.cfg.library.path = str(lib / "norating")
    assert not any("PEAKS_LIBRARY_PATH" in x for x in svc.seedjob_status()["warnings"])   # VR folders are in scope
    svc.cfg.library.path = str(lib / "elsewhere")
    w = [x for x in svc.seedjob_status()["warnings"] if "PEAKS_LIBRARY_PATH" in x]
    assert len(w) == 1 and str(lib / "norating") in w[0]                                  # a flat one outside isn't


def test_the_folder_watch_covers_the_pull_folders(env):
    svc, lib = env["svc"], env["lib"]
    svc.save_watch_settings(on=True, paths=[str(lib / "norating")])
    assert svc.watch_status()["covered_by_pull"] == []               # not taken over yet
    svc.save_seedjob_settings({"cutover": True})
    assert svc.watch_status()["covered_by_pull"] == [str(lib / "VR")]



def test_rclone_files_can_live_in_the_state_folder(env, monkeypatch, tmp_path):
    """Unraid's container editor only offers /mnt/user paths: a copy of
    rclone.conf and the filter in the state folder's rclone/ is found."""
    svc, state = env["svc"], env["state"]
    svc.save_seedjob_settings({"cutover": True, "filter": "/rclone/filters.txt"})
    monkeypatch.delenv("PEAKS_RCLONE", raising=False)
    monkeypatch.setenv("RCLONE_CONFIG", "/rclone/rclone.conf")            # the image's default, not mounted
    assert "no rclone.conf" in svc.seedjob_status()["ready"]["pull"]
    (state / "rclone").mkdir()
    (state / "rclone" / "rclone.conf").write_text("[seedbox]\ntype = sftp\n")
    assert "no pull filter" in svc.seedjob_status()["ready"]["pull"]
    (state / "rclone" / "filters.txt").write_text("+ *.mp4\n")
    assert svc._rclone_conf() == str(state / "rclone" / "rclone.conf")
    assert svc._rclone_filter(svc.seedjob_settings()) == str(state / "rclone" / "filters.txt")
    assert svc.seedjob_status()["ready"]["pull"] is None


def test_the_floor_day_and_readouts_are_counts_only(env):
    import json

    from peaks.web.floor import floor_day, floor_state, gpu_load
    from peaks.web.jobs import JobManager

    svc = env["svc"]
    svc.save_seedjob_settings({"cutover": True})
    svc.run_seed_pull()
    svc.action_log().append("grade", title="Secret Title", path="/data/Show A/a.mp4", grade="reject")
    jobs = JobManager()
    st = floor_state(svc, jobs)
    day = floor_day(svc)
    assert set(st["stations"]["pull"]) >= {"state", "mbps"} and "series" in st
    assert {"embed", "picture", "dupes", "purge", "upgrades", "backup"} <= set(st["stations"])
    assert len(day["buckets"]["pull"]) == 144 and sum(day["buckets"]["pull"]) >= 1
    assert day["today"]["pulled"] == 4 and day["today"]["graded"] == 1 and day["today"]["rejected"] == 1
    assert "library" in day["disks"] or "config" in day["disks"]
    blob = json.dumps(st) + json.dumps(day)
    for name in ("a.mp4", "Show A", "v.mp4", "Secret"):
        assert name not in blob
    g = gpu_load()
    assert g is None or {"util", "mem_mb"} <= set(g) <= {"util", "mem_mb", "total_mb"}
    # the pull bay draws one belt per concurrent download
    assert st["stations"]["pull"]["parallel"] == svc.seedjob_settings()["parallel"]
    svc.save_seedjob_settings({"parallel": 6})
    assert floor_state(svc, jobs)["stations"]["pull"]["parallel"] == 6


def test_while_you_watch_the_pull_copies_one_file_at_a_time(env, monkeypatch):
    svc, box = env["svc"], env["box"]
    svc.save_seedjob_settings({"cutover": True, "parallel": 3})
    for i in range(5):
        (box / "1" / f"w{i}.mp4").write_bytes(b"x" * 100)
    monkeypatch.setenv("FAKE_RCLONE_SLEEP", "0.2")
    eased = []
    monkeypatch.setattr(type(svc), "_sj_ease_one", lambda self, pid, idle=None: eased.append(self.watching_now() if idle is None else idle))
    svc.note_watching()                                            # a player is playing
    peak, done = [0], threading.Event()

    def count():
        while not done.is_set():
            peak[0] = max(peak[0], len(svc.__dict__.get("_sj_pids") or ()))
            time.sleep(0.01)
    th = threading.Thread(target=count, daemon=True)
    th.start()
    r = svc.run_seed_pull()
    done.set()
    th.join()
    assert r["pulled"] == 9 and peak[0] == 1                      # never two copies at once
    assert eased and all(eased)                                   # each started at idle disk priority


def test_after_you_stop_watching_the_pull_goes_back_to_its_pace(env, monkeypatch):
    svc, box = env["svc"], env["box"]
    svc.save_seedjob_settings({"cutover": True, "parallel": 3})
    for i in range(5):
        (box / "1" / f"z{i}.mp4").write_bytes(b"x" * 100)
    monkeypatch.setenv("FAKE_RCLONE_SLEEP", "0.2")
    svc._watching_until = 0                                        # nobody watching
    peak, done = [0], threading.Event()

    def count():
        while not done.is_set():
            peak[0] = max(peak[0], len(svc.__dict__.get("_sj_pids") or ()))
            time.sleep(0.01)
    th = threading.Thread(target=count, daemon=True)
    th.start()
    svc.run_seed_pull()
    done.set()
    th.join()
    assert peak[0] >= 2


def test_range_is_only_a_number_a_date_and_a_tier(tmp_path, monkeypatch):
    import json

    from fakestash import FakeStash
    from fastapi.testclient import TestClient

    import peaks.web.app as app_mod
    import peaks.web.service as svc_mod
    from peaks.config import Config
    from peaks.web.floor import RANGE_TIERS

    scene = lambda r, o, d: {"title": "Secret Title", "path": "/data/Show A/a.mp4", "rating100": r, "o_counter": o,  # noqa: E731
                             "date": d, "width": 3840, "height": 2160}
    stash = FakeStash({"1": scene(100, 18, "2024-05-17"), "2": scene(20, 0, None), "3": scene(None, 0, "2025-01-01")})
    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "c"), str(tmp_path / "m")
    monkeypatch.setattr(svc_mod.Service, "client", lambda self: stash)
    monkeypatch.setattr(svc_mod.Service, "_meta_client", lambda self: stash)
    svc = svc_mod.Service(cfg)
    monkeypatch.setattr(app_mod, "Service", lambda cfg=None: svc)
    c = TestClient(app_mod.create_app(cfg))
    svc._catalogue_all()
    # (the library list saves its own copy in the background, whoever asked for it)
    files = lambda: {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")  # noqa: E731
                     if p.is_file() and not p.name.startswith("catalogue_cache")}
    before = files()
    r = c.get("/api/range")
    d = r.json()
    assert [[s, day, RANGE_TIERS[t]] for s, day, t in d["scenes"]] == [
        ["1", "2024-05-17", "legendaire"], ["2", "", "rejected"], ["3", "2025-01-01", "unreviewed"]]
    assert "Secret" not in r.text and "Show A" not in r.text and "mp4" not in json.dumps(d)
    assert c.get(f"/api/range?v={d['v']}").json() == {"v": d["v"], "same": True}      # nothing new: nothing sent
    assert files() == before                                                         # reading never writes
    for old in ("/floor", "/range"):                                                 # its old address still works
        assert c.get(old, follow_redirects=False).headers["location"] == "/#/range?kiosk=1"
    assert c.get("/static/range/range.js").status_code == 200


def test_the_range_says_how_long_a_step_has_left(env):
    import threading

    from peaks.web.floor import floor_state
    from peaks.web.jobs import JobManager

    go = threading.Event()

    def work(job):
        job.progress = {"done": 40, "total": 100, "eta_s": 720, "stage": "Secret Title.mp4"}
        go.wait(10)

    jobs = JobManager()
    jobs.start("embed", work)
    jobs.start("hear", work)
    try:
        for _ in range(200):
            st = floor_state(env["svc"], jobs)
            if st["stations"]["embed"].get("done") == 40:
                break
            time.sleep(0.02)
    finally:
        go.set()
    e = st["stations"]["embed"]
    assert (e["state"], e["done"], e["total"], e["eta"]) == ("running", 40, 100, 720)
    assert st["other"] == ["hear"] and "eta" not in st["stations"]["ingest"]           # work without a step still counts
    assert "Secret" not in repr(st)


# --- a new release under an old name ----------------------------------------------------

def test_the_purge_wants_the_size_to_match_too(env):
    t = [{**_t("a", "1"), "completion_on": 50}]
    files, done = {"a": [{"name": "A/a.mp4", "size": 900}]}, {"1": {"A/a.mp4"}}
    plan = lambda **kw: sj.purge_plan(t, files, done, BASE, ("1",), "", **kw)[0]  # noqa: E731
    assert plan(sizes={"1": {"A/a.mp4": 900}}, sizes_since=10)["delete"]
    d = plan(sizes={"1": {"A/a.mp4": 500}}, sizes_since=10)
    assert not d["delete"] and "different version" in d["why"]
    d = plan(sizes={}, sizes_since=10)                                   # finished since sizes are kept, yet has none
    assert not d["delete"] and "can't be confirmed" in d["why"]
    assert plan(sizes={}, sizes_since=100)["delete"]                      # older than that: as before


def test_a_new_release_under_an_old_name_comes_home_before_its_torrent_goes(env):
    svc, box, lib = env["svc"], env["box"], env["lib"]
    q = _purge_env(env)
    svc._settings()["seedjobs"]["purge_dry_until"] = time.time() - 1
    (env["state"] / "1.done").write_text("")
    svc.run_seed_pull()
    home = lib / "norating" / "Show A" / "a.mp4"
    assert home.stat().st_size == 1000
    (box / "1" / "Show A" / "a.mp4").write_bytes(b"y" * 2500)             # the re-release
    q._f["h1"] = [{"name": "Show A/a.mp4", "size": 2500}]
    assert svc.run_seed_pull()["pulled"] == 0 and home.stat().st_size == 1000        # yours is still there: never overwritten
    svc.run_seed_pull()
    assert sum("same name" in a["text"] for a in svc._sj_load()["alerts"]) == 1      # said once
    svc.run_seed_purge(client=q)
    assert q.deleted == []
    home.unlink()                                                        # graded and moved since
    assert svc.run_seed_pull()["pulled"] == 1 and home.stat().st_size == 2500
    svc.run_seed_purge(client=q)
    assert q.deleted == [(["h1"], True)]


def test_a_failed_delete_is_said_and_waits_for_tomorrow(env):
    from peaks.seedbox import QbtError

    svc, q = env["svc"], _purge_env(env)
    svc._settings()["seedjobs"]["purge_dry_until"] = time.time() - 1

    def no(*a, **k):
        raise QbtError("HTTP 500")
    q.delete_torrents = no
    with pytest.raises(RuntimeError):
        svc.run_seed_purge(client=q)
    assert any("couldn't delete" in a["text"] for a in svc._sj_load()["alerts"]) and svc._sj_load()["last"]["purge"] > time.time() - 60
