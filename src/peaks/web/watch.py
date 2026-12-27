"""Auto-ingest: watch the download folder(s) and ingest new files on their own.

Once a minute the scheduler lists the watched folders (video files only — temp
and hidden files are skipped). A file counts once its size and modified time
have stayed put for `watch_settle` seconds; when there are settled new files and
the folder has been quiet (nothing new, nothing growing) for `watch_quiet`
seconds, one Ingest runs for the lot, scanning only the watched folders.

Polling, not file-system events: on Unraid, writes through /mnt/user from
another container or the host often never reach a bind-mounted container's
inotify. One folder listing a minute is cheap and wakes only that folder's disk.

State (`models/watch.json`): the files already handled, the ones being watched
settle, and the last auto-ingest. Turning the watch on (or changing folders)
records what's already there as handled — only what arrives afterwards counts.
"""

from __future__ import annotations

from ..atomic import settings_saver as _settings_saver


from .. import atomic

import json
import os
import time
from pathlib import Path

VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".m4v", ".webm", ".ts", ".flv", ".mpg", ".mpeg"}
TEMP_EXT = {".part", ".!qb", ".tmp", ".crdownload", ".partial"}
RETRY_SECONDS = 600                                # a failed auto-ingest tries again after this
DEFAULTS = {"watch_on": False, "watch_paths": [], "watch_settle": 120, "watch_quiet": 180}


def _is_candidate(name: str) -> bool:
    if name.startswith("."):                       # hidden, rsync's .name.XXXXXX temp files
        return False
    low = name.lower()
    if any(low.endswith(x) for x in TEMP_EXT):
        return False
    return os.path.splitext(low)[1] in VIDEO_EXT


class WatchMixin:
    # --- settings -------------------------------------------------------------

    def watch_settings(self) -> dict:
        s = self._settings()
        out = {k: s.get(k, v) for k, v in DEFAULTS.items()}
        out["watch_paths"] = [str(p) for p in (out["watch_paths"] or []) if str(p).strip()]
        return out

    @_settings_saver
    def save_watch_settings(self, on: bool | None = None, paths: list[str] | None = None,
                            settle: int | None = None, quiet: int | None = None) -> dict:
        s = dict(self._settings())
        if on is not None:
            if on and not s.get("watch_on"):      # switched on: start from what's there now
                with self._folder_watch_lock():
                    self._watch_state().pop("roots", None)
                    self._watch_save()
            s["watch_on"] = bool(on)
        if paths is not None:
            clean = []
            for p in paths:
                p = str(p).strip().rstrip("/") or "/"
                if p and p not in clean:
                    clean.append(p)
            s["watch_paths"] = clean
        from .inputs import as_int

        if settle is not None:
            s["watch_settle"] = max(30, min(3600, as_int(settle, "settle")))
        if quiet is not None:
            s["watch_quiet"] = max(0, min(3600, as_int(quiet, "quiet")))
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        self.watch_tick()                          # turned on / new folders: baseline right now
        return self.watch_status()

    # --- state ------------------------------------------------------------------

    def _watch_file(self) -> Path:
        return Path(self.cfg.modeling.dir) / "watch.json"

    def _watch_state(self) -> dict:
        st = self.__dict__.get("_watch_mem")
        if st is None:
            try:
                st = json.loads(self._watch_file().read_text())
            except (OSError, ValueError):
                st = {}
            st.setdefault("done", [])
            st.setdefault("seen", {})
            st.setdefault("last_change", 0.0)
            self._watch_mem = st
        return st

    def _watch_save(self) -> None:
        p = self._watch_file()
        from .. import atomic

        atomic.write_json(p, self._watch_state())

    # --- the minute tick ----------------------------------------------------------

    def _watch_list(self, roots: list[str]) -> tuple[dict[str, tuple[int, float]], list[str]]:
        """{path: (size, mtime)} of candidate videos under `roots`, and the
        roots that couldn't be read."""
        files: dict[str, tuple[int, float]] = {}
        bad = []
        # A folder whose mtime hasn't moved has the same entries as last time: its
        # files are taken from memory (one stat for the folder, not one per file) —
        # unless something in it is still settling (a download grows in place
        # without touching the folder's mtime).
        memo = self.__dict__.setdefault("_watch_dirs", {})
        live = {os.path.dirname(p) for p in (self._watch_state().get("seen") or {})}
        fresh: dict = {}

        def walk(d):
            try:
                mt = os.stat(d).st_mtime_ns
            except OSError:
                return
            hit = memo.get(d)
            if hit is not None and hit[0] == mt and d not in live:
                mine, subs = hit[1], hit[2]
            else:
                mine, subs = {}, []
                try:
                    with os.scandir(d) as it:
                        for e in it:
                            if e.name.startswith("."):
                                continue
                            try:
                                if e.is_dir(follow_symlinks=True):
                                    subs.append(e.path)
                                elif _is_candidate(e.name):
                                    st = e.stat()
                                    mine[e.path] = (st.st_size, st.st_mtime)
                            except OSError:
                                continue
                except OSError:
                    return
            fresh[d] = (mt, mine, subs)
            files.update(mine)
            for s in subs:
                walk(s)

        for root in roots:
            if not os.path.isdir(root):
                bad.append(root)
                continue
            walk(root)
        self._watch_dirs = fresh
        return files, bad

    def _folder_watch_lock(self):
        import threading

        return self.__dict__.setdefault("_watch_lk", threading.RLock())

    def watch_tick(self, now: float | None = None, force: bool = False) -> dict | None:
        """Look at the folders once. Returns {paths, files} when an Ingest should
        start now (`force` skips the quiet wait — never the settle), else None."""
        with self._folder_watch_lock():
            return self._watch_tick(now, force)

    def _watch_tick(self, now: float | None, force: bool) -> dict | None:
        now = time.time() if now is None else now
        cfg = self.watch_settings()
        roots = self._watch_roots(cfg)
        if not cfg["watch_on"] or not roots:
            return None
        st = self._watch_state()
        before = json.dumps({k: v for k, v in st.items() if k != "checked"}, sort_keys=True, default=str)
        files, bad = self._watch_list(roots)
        st["checked"], st["unreadable"] = now, bad
        st.pop("check_error", None)
        if st.get("roots") != roots:               # first look (or new folders): baseline
            st.update(roots=roots, done=sorted(files), seen={}, last_change=0.0, baseline_at=now)
            self._watch_save()
            return None
        done = set(st["done"]) & set(files)        # forget what moved away / was deleted
        seen = {p: v for p, v in st["seen"].items() if p in files and p not in done}
        for p, (size, mtime) in files.items():
            if p in done:
                continue
            v = seen.get(p)
            if v is None or v["size"] != size or v["mtime"] != mtime:
                seen[p] = {"size": size, "mtime": mtime, "since": now}
                st["last_change"] = now
        settled = sorted(p for p, v in seen.items() if now - v["since"] >= cfg["watch_settle"])
        settling = len(seen) - len(settled)
        st.update(done=sorted(done), seen=seen, settled=len(settled), settling=settling)
        go = bool(settled) and settling == 0 and (force or now - st["last_change"] >= cfg["watch_quiet"])
        if go and not force and now < float(st.get("retry_after") or 0):   # a failed batch waits
            go = False
        if json.dumps({k: v for k, v in st.items() if k != "checked"}, sort_keys=True, default=str) != before:
            self._watch_save()                     # only when something changed ("checked" lives in memory)
        return {"paths": roots, "files": settled} if go else None

    def _pull_dests(self) -> list[str]:
        """Where the seedbox pull drops files, once Peaks runs it — always watched."""
        try:
            s = self.seedjob_settings()
        except Exception:  # noqa: BLE001
            return []
        return [c["dest"] for c in s["categories"]] if s.get("cutover") else []

    def _watch_roots(self, cfg: dict) -> list[str]:
        roots = list(cfg["watch_paths"])
        for d in self._pull_dests():
            if not any(d == r or d.startswith(r.rstrip("/") + "/") for r in roots):
                roots.append(d)
        return roots

    def watch_started(self, files: list[str], now: float | None = None) -> None:
        """An Ingest took these files: they're handled."""
        with self._folder_watch_lock():
            self._watch_took(files, now)

    def _watch_took(self, files: list[str], now: float | None) -> None:
        st = self._watch_state()
        st["done"] = sorted(set(st["done"]) | set(files))
        st["seen"] = {p: v for p, v in st["seen"].items() if p not in set(files)}
        st["settled"] = 0
        st["last_run"] = {"at": time.time() if now is None else now, "files": len(files),
                          "sample": [os.path.basename(f) for f in files[:5]]}
        self._watch_save()

    def watch_check_failed(self, exc: BaseException, now: float | None = None) -> None:
        """The minute check itself crashed: remember why, so the Activity line
        says so instead of the watch going quiet. Deliberately lock-free — the
        lock may be what broke."""
        try:
            st = self._watch_state()
            st["check_error"] = {"at": time.time() if now is None else now,
                                 "error": f"{type(exc).__name__}: {exc}"[:300]}
            self._watch_save()
        except Exception:  # noqa: BLE001 — reporting must never raise
            pass

    def watch_failed(self, files: list[str], error: str, now: float | None = None) -> None:
        """The ingest for these files failed: they go back to waiting (already
        settled) and the batch is retried after RETRY_SECONDS."""
        now = time.time() if now is None else now
        with self._folder_watch_lock():
            st = self._watch_state()
            st["done"] = sorted(set(st["done"]) - set(files))
            for f in files:
                try:
                    size, mtime = os.path.getsize(f), os.path.getmtime(f)
                except OSError:
                    continue                           # gone meanwhile: nothing to retry
                st["seen"][f] = {"size": size, "mtime": mtime, "since": now - 10 * 365 * 86400}
            st.update(last_error={"at": now, "error": str(error)[:300], "files": len(files)},
                      retry_after=now + RETRY_SECONDS)
            self._watch_save()

    def watch_succeeded(self) -> None:
        with self._folder_watch_lock():
            st = self._watch_state()
            if "last_error" in st or "retry_after" in st:
                st.pop("last_error", None)
                st.pop("retry_after", None)
                self._watch_save()

    # --- embeds owed: new scenes an ingest couldn't embed -------------------------------

    def _followup_path(self) -> Path:
        return self._state_dir() / "embed_followup.json"

    def embed_followup(self) -> list[str]:
        from .. import atomic

        try:
            ids = atomic.read_json_owned(self._followup_path(), default=None) or []
            return sorted({str(x) for x in ids}, key=lambda x: int(x) if x.isdigit() else 0)
        except Exception:  # noqa: BLE001
            return []

    def _save_followup(self, ids) -> None:
        p = self._followup_path()
        from .. import atomic

        atomic.write_json(p, sorted(set(ids)))

    def add_embed_followup(self, ids) -> None:
        with self._folder_watch_lock():
            self._save_followup(set(self.embed_followup()) | {str(i) for i in ids})

    def run_embed_followup(self, job=None) -> dict:
        """Embed the scenes an ingest had to leave (main model). They're cleared whether or not each embeds — failures go
        to the failure log as with any embed, so nothing loops."""
        ids = self.embed_followup()
        gone = self.settled_rejects(ids)           # rejected while they waited: not worth the GPU
        if gone:
            with self._folder_watch_lock():
                self._save_followup(set(self.embed_followup()) - gone)
            ids = [i for i in ids if i not in gone]
        if not ids:
            return {"embedded": 0}
        if job is not None:
            job.log(f"embedding {len(ids)} new scene(s) an ingest left for later")
        out = self.embed_new_scenes(job, ids)
        if job is not None and job.cancelled:      # stopped: the rest stay owed (done ones skip in seconds)
            return out
        with self._folder_watch_lock():
            self._save_followup(set(self.embed_followup()) - set(ids))
        return out

    # --- the CLIP scan new scenes are owed ("Also scan new scenes with CLIP") ------------
    # A job of its own after the main model's: review never waits for it. Only scenes new to
    # the main model get on the list, so it can't turn into a pass over the whole library.

    def _clip_owed_path(self) -> Path:
        return self._state_dir() / "clip_followup.json"

    def _clip_follows(self, model: str) -> bool:
        return self.schedule_settings()["clip_new"] and model == self._model_name() != self._clip_name()

    def clip_followup(self) -> list[str]:
        from .. import atomic

        try:
            return sorted({str(x) for x in atomic.read_json_owned(self._clip_owed_path(), default=None) or []})
        except Exception:  # noqa: BLE001
            return []

    CLIP_AGAIN = 1800.0          # it couldn't even run (no GPU memory, model not there): how long before the next try

    def clip_followup_due(self) -> bool:
        return self.schedule_settings()["clip_new"] and time.time() >= self.__dict__.get("_clip_retry", 0.0) and bool(self.clip_followup())

    def _clip_owed_edit(self, add=(), drop=()) -> None:
        from .. import atomic

        with self._folder_watch_lock():
            was = set(self.clip_followup())
            now = (was | {str(i) for i in add}) - {str(i) for i in drop}
            if now != was:
                atomic.write_json(self._clip_owed_path(), sorted(now))

    def add_clip_followup(self, ids) -> None:
        self._clip_owed_edit(add=ids)

    def drop_clip_followup(self, ids) -> None:
        self._clip_owed_edit(drop=ids)

    def run_clip_followup(self, job=None) -> dict:
        """The CLIP scan for the scenes on the list. Each gets one try: what fails is in the
        failure log like any other. Stopped: the ones not done yet stay on the list."""
        ids = self.clip_followup()
        gone = {i for i in ids if self._skip_new(i) in ("skip", "gone")}
        self.drop_clip_followup(gone)
        ids = [i for i in ids if i not in gone]
        if not ids:
            return {"embedded": 0}
        if job is not None:
            job.log(f"CLIP scan for {len(ids)} new scene{'s' if len(ids) != 1 else ''}")
        try:
            out = self.run_embed(job, model="clip", scene_ids=set(ids), should_skip=self._skip_new)
        except Exception:
            self._clip_retry = time.time() + self.CLIP_AGAIN
            raise
        if job is None or not job.cancelled:
            self.drop_clip_followup(ids)
        return out

    def embed_new_scenes(self, job, ids) -> dict:
        """Embed just these scenes with the main model (CLIP has its own turn:
        `run_clip_followup`). Returns run stats plus a one-line summary."""
        st = self.run_embed(job, scene_ids={str(i) for i in ids}, should_skip=self._skip_new)
        st["summary"] = f"{st.get('embedded', 0)} embedded, {st.get('failed', 0)} failed" + (
            f", {st['skipped_rejected']} rejects skipped" if st.get("skipped_rejected") else "")
        return st

    # --- what the UI shows -----------------------------------------------------------

    def watch_status(self) -> dict:
        cfg = self.watch_settings()
        st = self._watch_state()
        last = self.last_ingest() if hasattr(self, "last_ingest") else {}
        auto = last if (last or {}).get("trigger") == "watch" else None
        return {**cfg, "checked": st.get("checked"), "settling": st.get("settling", 0),
                "settled": st.get("settled", 0), "unreadable": st.get("unreadable", []),
                "baseline_at": st.get("baseline_at"), "last_run": st.get("last_run"),
                "last_ingest": auto, "last_error": st.get("last_error"),
                "check_error": st.get("check_error"), "now": time.time(),
                "retry_after": st.get("retry_after"), "embed_owed": len(self.embed_followup()),
                "ingest_warnings": self.ingest_warnings(auto),
                "covered_by_pull": [d for d in self._watch_roots(cfg) if d not in cfg["watch_paths"]],
                "warnings": self.watch_warnings(self._watch_roots(cfg))}

    @staticmethod
    def ingest_warnings(rec: dict | None) -> list[str]:
        """Steps the last auto-ingest skipped that you'd want to know about."""
        stages = (rec or {}).get("stages") or {}
        out = []
        ident = str(stages.get("identify") or "")
        if ident.startswith("skipped") and "identify sources" in ident:
            out.append("identify was skipped — no identify sources are saved on Stash's Tasks page")
        emb = str(stages.get("embed") or "")
        if "in scope" in emb or emb.startswith("deferred"):
            out.append("embed: " + emb)
        return out

    def watch_warnings(self, paths: list[str]) -> list[str]:
        out = []
        libs = None
        try:
            libs = self.client().library_paths()
        except Exception:  # noqa: BLE001 — Stash down / old: skip the coverage check
            libs = None
        for p in paths:
            if not os.path.isdir(p):
                out.append(f"Peaks can't see {p} — check the folder name and the /data mapping")
            elif not os.access(p, os.R_OK):
                out.append(f"Peaks can't read {p}")
            elif libs and not any(p == lib or p.startswith(lib.rstrip("/") + "/") for lib in libs):
                out.append(f"{p} isn't inside any Stash library folder — Stash's scan won't pick it up")
        return out

    def watch_dirs(self, under: str | None = None) -> dict:
        """Sub-folders of `under` (default: the library root) for the picker."""
        base = Path(under or self._cleanup_root())
        try:
            dirs = sorted((str(d) for d in base.iterdir() if d.is_dir() and not d.name.startswith(".")),
                          key=str.lower)
        except OSError:
            dirs = []
        return {"under": str(base), "parent": str(base.parent) if base.parent != base else None, "dirs": dirs[:500]}
