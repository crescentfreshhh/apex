"""Library management on top of Stash: the safety net (action log, grade
backups, capability check). Mixed into ``Service`` — kept apart from the
embedding/search code so the management surface stays readable."""

from __future__ import annotations

from ..atomic import settings_saver as _settings_saver


from .. import atomic

import contextlib
import logging
import re
import threading
import time
from pathlib import Path

_log = logging.getLogger("peaks.web")


class VaultHeld(ValueError):
    """Something in the vault would go. `scenes`: which, to name when asking."""

    def __init__(self, scenes: list[dict]):
        self.scenes = scenes
        super().__init__("in the vault, so confirm it by name: " + ", ".join(f"“{s['title']}”" for s in scenes))

class LibraryMixin:
    # --- where library state lives (next to settings.json) -------------------

    def _state_dir(self) -> Path:
        return self._settings_path().parent

    def _backup_dir(self) -> Path:
        return self._state_dir() / "backups"

    def store(self):
        """Peaks' own state (peaks.store): one SQLite file in the state dir."""
        st = self.__dict__.get("_store")
        if st is None:
            from ..store import open_store

            st = self._store = open_store(self._state_dir() / "peaks.db")
        return st

    def action_log(self):
        from ..ledger import ActionLog

        log = self.__dict__.get("_action_log")
        if log is None or log.store is not self.store():
            log = self._action_log = ActionLog(self._state_dir() / "actions.jsonl", store=self.store())
        return log

    def _log_scene(self, action: str, row: dict | None, **fields) -> None:
        """One action-log line about a scene, identified every way that survives
        Stash changes (id, file fingerprint, path, title). Never raises: a full
        disk must not turn a successful Stash write into an error."""
        row = row or {}
        try:
            self.action_log().append(
                action, scene_id=row.get("scene_id"), fingerprint=row.get("fingerprint"),
                path=row.get("path"), title=row.get("title"), **fields)
        except Exception:  # noqa: BLE001
            pass

    def history(self, limit: int = 200) -> list[dict]:
        return self.action_log().tail(limit)

    # --- which optional Stash operations this server supports ----------------

    _CAPS_TTL = 600.0

    def capabilities(self, refresh: bool = False) -> dict:
        """{ok, reason, ops: {name: bool}}. Cached for a while; a failed check is
        not cached (Stash may just be restarting)."""
        cached = getattr(self, "_caps_cache", None)
        if cached and not refresh and time.monotonic() - cached[0] < self._CAPS_TTL:
            return cached[1]
        try:
            ops = self.client().capabilities()
        except Exception as exc:  # noqa: BLE001
            from ..stash_client import StashClient

            return {"ok": False, "reason": f"couldn't check Stash: {exc}",
                    "ops": {k: False for k in StashClient.CAPABILITY_FIELDS}}
        out = {"ok": True, "reason": "", "ops": ops}
        self._caps_cache = (time.monotonic(), out)
        return out

    def require_op(self, op: str) -> None:
        caps = self.capabilities()
        if not caps["ops"].get(op):
            raise RuntimeError(caps["reason"] or f"this Stash version has no {op} — update Stash to use it")

    # --- grade backups -------------------------------------------------------

    def backup_grades(self, rows: list[dict] | None = None, stamp: str | None = None) -> dict:
        from ..ledger import graded, write_backup

        rows = self._catalogue_all() if rows is None else rows
        path = write_backup(self._backup_dir(), rows, stamp=stamp)
        self._last_backup_day = time.strftime("%Y%m%d")
        return {"name": path.name,
                "count": sum(1 for r in rows if r.get("fingerprint") and graded(r))}

    def _maybe_daily_backup(self, rows: list[dict]) -> None:
        """First catalogue load of the day writes that day's backup (best-effort)."""
        today = time.strftime("%Y%m%d")
        if getattr(self, "_last_backup_day", None) == today:
            return
        self._last_backup_day = today
        if (self._backup_dir() / f"grades-backup-{today}.json").exists():
            return
        try:
            self.backup_grades(rows, stamp=today)
        except Exception:  # noqa: BLE001
            pass

    def list_grade_backups(self) -> list[dict]:
        from ..ledger import list_backups

        return list_backups(self._backup_dir())

    def backup_restore_preview(self, name: str) -> dict:
        from ..ledger import backup_diff, load_backup

        data = load_backup(self._backup_dir(), name)
        diff = backup_diff(data, self._catalogue_all(refresh=True))
        return {"name": name, "created": data.get("created"), **diff}

    def backup_restore_apply(self, job, name: str, confirm: bool = False) -> dict:
        """Re-apply a backup's grades to every scene whose grade differs (matched
        by fingerprint). Goes through the normal grade path, so tier tags and the
        action log behave exactly as for a hand-made grade."""
        from ..tiers import grades

        if not confirm:
            raise PermissionError("restoring a backup changes grades in Stash — confirm first")
        plan = self.backup_restore_preview(name)
        done, failed = 0, []
        for ch in plan["changes"]:
            if job is not None and job.cancelled:
                break
            to = ch["to"]
            grade = "reject" if to["tier"] == "rejected" else to["tier"]
            try:
                if grade in grades():
                    self.grade_scene(ch["scene_id"], grade, source=f"backup {name}")
                else:
                    self.restore_scene_grade(ch["scene_id"], to["rating100"], to["o_counter"],
                                             source=f"backup {name}")
                done += 1
                if job is not None:
                    job.progress = {"done": done, "total": len(plan["changes"])}
            except Exception as exc:  # noqa: BLE001
                failed.append({"scene_id": ch["scene_id"], "error": str(exc)})
                if job is not None:
                    job.log(f"scene {ch['scene_id']}: {exc}")
        return {"restored": done, "failed": failed, "missing": plan["missing"]}

    # --- tier tags (the renamer plugin files scenes by these) -----------------

    def tier_tag_names(self) -> dict[str, str]:
        from ..tiers import tier_tags

        return tier_tags(self._settings().get("tier_tags"))

    def _retired_tag_names(self) -> dict[str, str]:
        from ..tiers import retired_tags

        return retired_tags(self._settings().get("tier_tags"))

    @_settings_saver
    def save_tier_tags(self, tags: dict) -> dict[str, str]:
        from ..tiers import TIER_TAGS

        s = dict(self._settings())
        cur = dict(s.get("tier_tags") or {})
        for k, v in (tags or {}).items():
            if k in TIER_TAGS:
                if isinstance(v, str) and v.strip():
                    cur[k] = v.strip()[:80]
                else:
                    cur.pop(k, None)
        s["tier_tags"] = cur
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        self._tag_id_cache = {}
        self._cat_cache = None                 # rows carry tag states
        return self.tier_tag_names()

    def _tier_tag_ids(self) -> dict[str, str | None]:
        """{tier: Stash tag id or None if the tag doesn't exist yet}. Found ids
        are cached; missing ones are looked up again next time."""
        cache = getattr(self, "_tag_id_cache", None)
        if cache is None:
            cache = self._tag_id_cache = {}
        out = {}
        client = None
        for tier, name in self.tier_tag_names().items():
            key = name.lower()
            if key not in cache:
                client = client or self.client()
                t = client.find_tag_by_name(name)
                if t is not None:
                    cache[key] = str(t.id)
            out[tier] = cache.get(key)
        return out

    def _retired_tag_ids(self) -> set[str]:
        """Stash ids of retired tiers' tags (e.g. "personal upscale") that exist."""
        cache = self.__dict__.setdefault("_tag_id_cache", {})
        misses = self.__dict__.setdefault("_tag_id_misses", {})      # name → when it wasn't there
        out = set()
        for name in self._retired_tag_names().values():
            key = name.lower()
            if key not in cache and time.time() - misses.get(key, 0.0) > 600:   # not a Stash call per grade
                t = self.client().find_tag_by_name(name)
                if t is not None:
                    cache[key] = str(t.id)
                else:
                    misses[key] = time.time()
            if cache.get(key):
                out.add(cache[key])
        return out

    def _tier_tag_list(self, current: list[str], tier: str) -> list[str] | None:
        """The complete tag list a scene should carry in `tier`: its current tags
        minus every tier tag (retired ones too), plus this tier's (created if
        missing). None for a tier without a tag (reject etc. — tags are left alone)."""
        names = self.tier_tag_names()
        if tier not in names:
            return None
        ids = self._tier_tag_ids()
        this = ids.get(tier)
        if this is None:
            this = str(self.client().find_or_create_tag(names[tier]).id)
            self._tag_id_cache[names[tier].lower()] = this
        tier_ids = {i for i in ids.values() if i} | {this} | self._retired_tag_ids()
        return [str(t) for t in current if str(t) not in tier_ids] + [this]

    def tag_sync_preview(self) -> dict:
        """Graded scenes in a tagged tier whose tier tag / organized flag is not
        what a grade made in Peaks would give them. Nothing is changed."""
        rows = self._catalogue_all(refresh=True)
        todo = [r for r in rows if r["tag_state"]["needs_sync"]]
        moves = sum(1 for r in todo if r["tag_state"]["present"] != [r["tier"]])
        return {"count": len(todo), "moves": moves,
                "tags": self.tier_tag_names(),
                "items": [{k: r[k] for k in ("scene_id", "title", "path", "tier", "organized")}
                          | {"present": r["tag_state"]["present"]} for r in todo[:300]]}

    def tag_sync_apply(self, job, confirm: bool = False) -> dict:
        """Give every scene from the preview its tier tag (other tier tags
        removed) + organized, one sceneUpdate per scene, each logged."""
        if not confirm:
            raise PermissionError("syncing tier tags lets the renamer move files — confirm first")
        todo = [r for r in self._catalogue_all(refresh=True) if r["tag_state"]["needs_sync"]]
        done, failed = 0, []
        for r in todo:
            if job is not None and job.cancelled:
                break
            sid = r["scene_id"]
            try:
                cur = self._meta_client().scene_details([sid]).get(sid) or {}
                tags = self._tier_tag_list(cur.get("tag_ids") or [], r["tier"])
                if tags is None:
                    # an untagged tier (unreviewed, anomaly…) still carrying a
                    # retired tier tag: just take that tag off
                    old = self._retired_tag_ids()
                    self.client().update_scene(sid, tag_ids=[str(t) for t in cur.get("tag_ids") or []
                                                             if str(t) not in old])
                    detail = "retired tier tag removed"
                else:
                    self.client().update_scene(sid, tag_ids=tags, organized=True)
                    detail = f"tag '{self.tier_tag_names()[r['tier']]}' + organized"
                self.invalidate_meta(sid)
                row = self._cat_update_row(sid)
                self._watch_path(sid, row.get("path"))      # the renamer will move it
                self._log_scene("tag-sync", row, after={"tier": row["tier"]}, detail=detail)
                done += 1
            except Exception as exc:  # noqa: BLE001
                failed.append({"scene_id": sid, "error": str(exc)})
                if job is not None:
                    job.log(f"scene {sid}: {exc}")
            if job is not None:
                job.progress = {"done": done + len(failed), "total": len(todo)}
        return {"synced": done, "failed": failed}

    # --- following your renamer: a tier change moves the file; follow it -----------
    # After a grade your renamer (a Stash plugin) renames/moves the file and Stash
    # records the new path. Peaks' cache still has the old one until a Sync — so
    # each changed scene is watched for a few minutes and fixed the moment Stash
    # reports the move: every model's cache entry, any loaded index, the
    # catalogue row. Nothing is re-embedded.
    _WATCH_STEPS = (3.0, 10.0, 30.0, 90.0, 180.0)   # seconds after the change
    _WATCH_TICK = 2.0

    def follow_renamer_on(self) -> bool:
        return bool(self._settings().get("follow_renamer", True))

    def _watch_path(self, sid: str, old_path: str | None) -> None:
        """Start following one scene after a tier change (`old_path`: where the
        file was when the change was made)."""
        if not self.follow_renamer_on():
            return
        now = time.monotonic()
        with self.__dict__.setdefault("_watch_lock", threading.Lock()):
            self.__dict__.setdefault("_path_watch", {})[str(sid)] = {
                "t0": now, "step": 0, "due": now + self._WATCH_STEPS[0], "old": old_path}
            if self.__dict__.get("_watch_running"):
                return
            self._watch_running = True
        threading.Thread(target=self._path_worker, daemon=True, name="peaks-follow-renamer").start()

    def _path_worker(self) -> None:
        while True:
            time.sleep(self._WATCH_TICK)
            try:
                self._path_watch_tick()
            except Exception:  # noqa: BLE001 — never let the follower die on a blip
                pass
            with self._watch_lock:
                if not self._path_watch:
                    self._watch_running = False
                    return

    def _path_watch_tick(self, now: float | None = None) -> int:
        """Check the scenes that are due: one batched Stash read per 400. Returns
        how many moves were picked up."""
        import os

        now = time.monotonic() if now is None else now
        with self._watch_lock:
            due = [sid for sid, e in self._path_watch.items() if e["due"] <= now]
        if not due:
            return 0
        model = self._model_name()
        try:
            idx = self.index(model)
            sid_key = idx.sid_key
        except Exception:  # noqa: BLE001 — no index: only the catalogue rows follow
            idx, sid_key = None, {}
        fixed = 0
        for i in range(0, len(due), 400):
            batch = due[i: i + 400]
            try:
                details = self._meta_client().scene_details(batch)
            except Exception:  # noqa: BLE001 — Stash down: try again at the next step
                details = None
            for sid in batch:
                with self._watch_lock:
                    e = self._path_watch.get(sid)
                if e is None:
                    continue
                cur = (details or {}).get(sid) or {}
                new = cur.get("path")
                key = sid_key.get(sid)
                cached = ((idx.key_meta.get(key) or {}).get("path") if idx is not None and key else None)
                if details is not None and new and (new != e["old"] or (cached and new != cached)):
                    if key and cached != new:
                        self._apply_moved_path(key, new)
                    row = self._cat_put_row(sid, cur)
                    self._log_scene("moved", row, before={"path": e["old"]}, after={"path": new},
                                    detail="followed your renamer — path updated, nothing re-embedded")
                    self.__dict__.setdefault("_moves", []).append(
                        {"at": time.time(), "scene_id": sid, "title": row.get("title"), "path": new})
                    del self._moves[:-200]
                    self._unresolved_moves().pop(sid, None)
                    with self._watch_lock:
                        self._path_watch.pop(sid, None)
                    fixed += 1
                    continue
                step = e["step"] + 1
                if step >= len(self._WATCH_STEPS):
                    with self._watch_lock:
                        self._path_watch.pop(sid, None)
                    # Stash still has the old path but the file isn't there: moved
                    # behind Stash's back — a Stash scan (then Sync) is needed
                    gone = new or e["old"]
                    # (only when Peaks can see that folder at all — no false alarms
                    # on a setup where the library isn't mounted here)
                    if gone and os.path.isdir(os.path.dirname(gone)) and not os.path.exists(gone):
                        self._unresolved_moves()[sid] = {"at": time.time(), "scene_id": sid,
                                                         "title": cur.get("title") or "", "path": gone}
                    continue
                e["step"], e["due"] = step, e["t0"] + self._WATCH_STEPS[step]
        return fixed

    def _unresolved_moves(self) -> dict:
        return self.__dict__.setdefault("_moves_unresolved", {})

    def renamer_follow_status(self) -> dict:
        """For the Maintenance card: moves picked up automatically today, the
        most recent ones, scenes still being watched, and any the renamer moved
        where Stash can't see them yet."""
        day = time.strftime("%Y-%m-%d")
        moves = self.__dict__.get("_moves", [])
        today = [m for m in moves if time.strftime("%Y-%m-%d", time.localtime(m["at"])) == day]
        return {"on": self.follow_renamer_on(), "today": len(today), "recent": moves[-5:][::-1],
                "watching": len(self.__dict__.get("_path_watch", {})),
                "unresolved": list(self._unresolved_moves().values())[-20:]}

    # --- cleaning the library root: zips and empty folders (on Sync) ---------------
    # Your image-set zips and the empty folders a renamer leaves behind. Only
    # *.zip files are deleted and only folders with nothing left in them are
    # removed (os.rmdir — it refuses anything that isn't empty). The root itself
    # is never removed; a missing, empty (unmounted?) or read-only root is left
    # alone and the reason reported. Peaks' backup folder (and any folder holding
    # a .peaks-keep marker) is never entered. The first run only lists what it would do;
    # after you approve it once, every Sync cleans up automatically.

    def _cleanup_root(self) -> Path:
        import os

        return Path(os.environ.get("PEAKS_CLEANUP_ROOT", "/data") or "/data")

    def cleanup_settings(self) -> dict:
        s = self._settings()
        return {"on": bool(s.get("cleanup_on_sync", True)), "approved": bool(s.get("cleanup_approved", False)),
                "root": str(self._cleanup_root())}

    @_settings_saver
    def save_cleanup_settings(self, on: bool | None = None, approved: bool | None = None) -> dict:
        s = dict(self._settings())
        if on is not None:
            s["cleanup_on_sync"] = bool(on)
        if approved is not None:
            s["cleanup_approved"] = bool(approved)
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        return self.cleanup_settings()

    def cleanup_library_root(self, apply: bool = False, log=None) -> dict:
        """Find (and with `apply`, delete) every *.zip under the root, then every
        folder left with nothing in it, deepest first."""
        import os

        log = log or (lambda *_: None)
        root = self._cleanup_root()
        out = {"root": str(root), "applied": False, "zips": 0, "folders": 0, "bytes": 0,
               "sample": [], "errors": [], "skipped": None, "at": time.time()}
        if not root.is_absolute() or not root.is_dir():
            out["skipped"] = f"{root} isn't there"
        else:
            try:
                has_any = any(root.iterdir())
            except OSError as exc:
                has_any, out["skipped"] = False, f"can't read {root}: {exc}"
            if not has_any and not out["skipped"]:
                out["skipped"] = f"{root} is empty — is the library mounted?"
        if out["skipped"]:
            self._last_cleanup = out
            return out
        zips: list[Path] = []
        empties: set[Path] = set()
        # never enter Peaks' own backup folder, or any folder marked .peaks-keep
        protected = set()
        try:
            protected.add(Path(self.backup_root()).resolve())
        except Exception:  # noqa: BLE001
            pass
        walked = []
        for dirpath, dirnames, filenames in os.walk(root, topdown=True):
            here = Path(dirpath)
            every = list(dirnames)
            dirnames[:] = [d for d in dirnames
                           if (here / d).resolve() not in protected and not (here / d / ".peaks-keep").exists()]
            walked.append((here, every, filenames))
        for here, every, filenames in reversed(walked):          # children before parents
            kept = [f for f in filenames if not f.lower().endswith(".zip")]
            for f in filenames:
                if f.lower().endswith(".zip"):
                    zips.append(here / f)
            # empty once its zips go: no other file, and every subfolder is empty too
            # (a protected subfolder is never "empty", so its parent stays)
            if here != root and not kept and all((here / d) in empties for d in every):
                empties.add(here)
        for z in zips:
            try:
                out["bytes"] += z.stat().st_size
            except OSError:
                pass
        out["zips"], out["folders"] = len(zips), len(empties)
        out["sample"] = ([{"kind": "zip", "path": str(z)} for z in zips[:40]]
                         + [{"kind": "folder", "path": str(d)} for d in sorted(empties)[:40]])
        if apply and (zips or empties):
            if not os.access(root, os.W_OK):
                out["skipped"] = (f"Peaks can't write to {root} — set the Media path to read-write "
                                  "in the container settings")
                self._last_cleanup = out
                return out
            done_z = done_d = freed = 0
            for z in zips:
                try:
                    size = z.stat().st_size
                    z.unlink()
                    done_z += 1
                    freed += size
                    self.action_log().append("cleanup", path=str(z), detail="deleted zip (image set)", size=size)
                    log(f"  - deleted zip {z}")
                except OSError as exc:
                    out["errors"].append({"path": str(z), "error": str(exc)})
            for d in sorted(empties, key=lambda p: len(p.parts), reverse=True):
                try:
                    d.rmdir()                       # refuses unless truly empty
                    done_d += 1
                    self.action_log().append("cleanup", path=str(d), detail="removed empty folder")
                    log(f"  - removed empty folder {d}")
                except OSError as exc:
                    out["errors"].append({"path": str(d), "error": str(exc)})
            out.update(applied=True, zips=done_z, folders=done_d, bytes=freed)
        self._last_cleanup = out
        return out

    def cleanup_status(self) -> dict:
        return {**self.cleanup_settings(), "last": self.__dict__.get("_last_cleanup")}

    # --- same-file copies: one scene, the same download attached twice -----------
    # NOT the Duplicates tool (different scenes that look alike). Here Stash has
    # already put 2+ files on ONE scene ("File count > 1"). Only files with the
    # exact same size AND the same content hash (oshash, else md5) count as
    # copies; one of each set is kept — in the scene's tier folder, with the
    # cleaner name, the primary, the oldest — and only the extra FILES are
    # deleted. The scene (grade, markers, tags, Peaks' data) is never touched,
    # and never loses its last file. Same size but a different/missing hash, or
    # different sizes, are only listed. First run lists; one approval makes it
    # automatic on every Sync and Ingest.
    _COLLISION_NAME = re.compile(r"^(none(_\d+)?|copy of .+|.+_\d+|.+ \(\d+\))$", re.I)

    def copies_settings(self) -> dict:
        s = self._settings()
        return {"on": bool(s.get("copies_on", True)), "approved": bool(s.get("copies_approved", False))}

    @_settings_saver
    def save_copies_settings(self, on: bool | None = None, approved: bool | None = None) -> dict:
        s = dict(self._settings())
        if on is not None:
            s["copies_on"] = bool(on)
        if approved is not None:
            s["copies_approved"] = bool(approved)
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        return self.copies_settings()

    def find_file_copies(self) -> dict:
        """What would go: per scene, the file kept and the identical copies to
        delete (with why), plus what's left for you to look at."""
        import unicodedata

        from ..tiers import tier_of

        def fold(t: str) -> str:
            return "".join(c for c in unicodedata.normalize("NFD", str(t or "")) if not unicodedata.combining(c)).lower().strip()

        tags, names = self.tier_tag_names(), self.tier_display_names()
        plans, needs_look, versions = [], [], []
        for sc in self.client().multi_file_scenes():
            tier = tier_of(sc.get("rating100"), sc.get("o_counter"),
                           vr=self.is_vr_path(((sc.get("files") or [{}])[0] or {}).get("path") or ""))
            homes = {fold(x) for x in (tags.get(tier), names.get(tier), tier) if x} if tier in tags else set()
            primary = sc["files"][0]["id"]

            def in_home(f):
                return bool(homes) and any(fold(seg) in homes for seg in Path(f["path"]).parent.parts)

            def rank(f):
                stem = Path(f["basename"] or f["path"]).stem
                return (not in_home(f), bool(self._COLLISION_NAME.match(stem)), f["id"] != primary, f["mod_time"] or "")

            by_size: dict[int, list] = {}
            for f in sc["files"]:
                by_size.setdefault(f["size"], []).append(f)
            if len(by_size) > 1:
                versions.append({"scene_id": sc["id"], "title": sc["title"],
                                 "files": [{"path": f["path"], "size": f["size"]} for f in sc["files"]]})
            for size, fs in by_size.items():
                if len(fs) < 2:
                    continue
                by_hash: dict[str, list] = {}
                for f in fs:
                    h = f["fingerprints"].get("oshash") or f["fingerprints"].get("md5")
                    by_hash.setdefault(h or f"?{f['id']}", []).append(f)
                for h, group in by_hash.items():
                    if h.startswith("?") or len(group) < 2:
                        continue
                    keep = min(group, key=rank)
                    drop = [f for f in group if f is not keep]
                    why = ("kept the copy in the " + (names.get(tier) or tier) + " folder") if in_home(keep) and any(
                        not in_home(f) for f in drop) else ("kept the cleaner name" if any(
                            self._COLLISION_NAME.match(Path(f["basename"] or f["path"]).stem) for f in drop)
                            and not self._COLLISION_NAME.match(Path(keep["basename"] or keep["path"]).stem)
                        else "kept Stash's primary file" if keep["id"] == primary else "kept the oldest copy")
                    plans.append({"scene_id": sc["id"], "title": sc["title"], "tier": tier, "size": size,
                                  "keep": {"id": keep["id"], "path": keep["path"], "primary": keep["id"] == primary},
                                  "delete": [{"id": f["id"], "path": f["path"]} for f in drop], "why": why})
                left = [f for h, g in by_hash.items() if h.startswith("?") or len(g) < 2 for f in g]
                if len(left) >= 2 or (left and len(by_hash) > 1):
                    needs_look.append({"scene_id": sc["id"], "title": sc["title"], "size": size,
                                       "files": [f["path"] for f in fs],
                                       "reason": "same size, but the content hashes differ or are missing"})
        return {"plans": plans, "needs_look": needs_look, "versions": versions,
                "files": sum(len(p["delete"]) for p in plans),
                "bytes": sum(p["size"] * len(p["delete"]) for p in plans)}

    @staticmethod
    def _not_on_disk(path, size=None) -> str | None:
        """Why the file to keep can't be relied on (None: it's there, all of it). Asked
        right before its copies are deleted: Stash can list a file that's gone."""
        if not path:
            return "Stash doesn't say where the file to keep is"
        try:
            on_disk = Path(path).stat().st_size if Path(path).is_file() else None
        except OSError as exc:
            return f"couldn't check the file to keep, {path} ({exc})"
        if on_disk is None:
            return f"the file to keep, {path}, isn't on disk where Peaks can see it"
        if size and int(size) != on_disk:
            return f"the file to keep, {path}, isn't the size Stash says"
        return None

    def remove_file_copies(self, apply: bool = False, log=None, vault_ok: bool = False) -> dict:
        """Find (and with `apply`, delete) the extra identical files. A Merveilleuse's are left
        alone, and counted in `vault`, unless `vault_ok`."""
        import os

        log = log or (lambda *_: None)
        found = self.find_file_copies()
        held = [] if vault_ok else [p for p in found["plans"] if p["tier"] == "merveilleuse"]
        if held:
            plans = [p for p in found["plans"] if p["tier"] != "merveilleuse"]
            found = {**found, "plans": plans, "files": sum(len(p["delete"]) for p in plans), "bytes": sum(p["size"] * len(p["delete"]) for p in plans)}
        out = {**found, "vault": [{"scene_id": p["scene_id"], "title": p["title"], "files": len(p["delete"]), "paths": [d["path"] for d in p["delete"]]} for p in held], "applied": False, "removed": 0, "freed": 0, "errors": [], "method": None, "at": time.time()}
        if apply and found["plans"]:
            client = self.client()
            via_stash = bool(self.capabilities()["ops"].get("deleteFiles"))
            out["method"] = "stash" if via_stash else "direct"
            root = Path(self._cleanup_root()).resolve()
            for p in found["plans"]:
                try:
                    why_not = self._not_on_disk(p["keep"]["path"], p["size"])
                    if why_not:
                        raise RuntimeError(f"nothing deleted: {why_not}. Run Clean in Stash, then try again")
                    if not p["keep"]["primary"]:           # never leave the scene pointing at a deleted file
                        client.set_primary_file(p["scene_id"], p["keep"]["id"])
                    if via_stash:
                        client.delete_files([d["id"] for d in p["delete"]])
                    else:
                        for d in p["delete"]:
                            path = Path(d["path"]).resolve()
                            if root in path.parents and path.is_file():
                                os.remove(path)
                            else:
                                raise RuntimeError(f"{d['path']} isn't under {root} — left for Stash")
                    for d in p["delete"]:
                        self.action_log().append("file-copy", scene_id=p["scene_id"], title=p["title"],
                                                 path=d["path"], kept=p["keep"]["path"], size=p["size"],
                                                 detail=f"removed an identical copy ({p['why']})")
                        log(f"  - removed copy {d['path']} (kept {p['keep']['path']})")
                    out["removed"] += len(p["delete"])
                    out["freed"] += p["size"] * len(p["delete"])
                    self.invalidate_meta(p["scene_id"])
                except Exception as exc:  # noqa: BLE001 — one scene's trouble mustn't stop the rest
                    out["errors"].append({"scene_id": p["scene_id"], "error": str(exc)})
            out["applied"] = True
        self._last_copies = out
        return out

    def file_copies_step(self, log=None) -> dict | None:
        """The Sync / Ingest step: preview until approved, then remove."""
        st = self.copies_settings()
        if not st["on"]:
            return None
        r = self.remove_file_copies(apply=st["approved"], log=log)
        if log:
            if r["applied"]:
                log(f"same-file copies: removed {r['removed']} file(s)" + (f", {len(r['errors'])} failed" if r["errors"] else ""))
            elif r["files"]:
                log(f"same-file copies: found {r['files']} identical extra file(s) — approve once in "
                    "Activity → Maintenance to remove them on every Sync / Ingest")
        return {k: r[k] for k in ("applied", "files", "removed", "freed", "bytes")}

    def copies_status(self) -> dict:
        return {**self.copies_settings(), "last": self.__dict__.get("_last_copies"),
                "stash": str(self.cfg.stash.url or "").rstrip("/")}

    # --- bulk grading ------------------------------------------------------------

    def grade_bulk(self, job, scene_ids: list[str], grade: str) -> dict:
        """Grade scenes one at a time (one renamer run per scene), collecting each
        previous state so the whole batch can be undone together."""
        from ..tiers import GRADES, grades

        if grade not in grades():
            raise ValueError(f"unknown grade: {grade}" if grade not in GRADES else f"{grade} is retired")
        ids = [str(s) for s in dict.fromkeys(scene_ids or [])]
        previous, failed = [], []
        for i, sid in enumerate(ids):
            if job is not None and job.cancelled:
                break
            try:
                out = self.grade_scene(sid, grade, source="bulk")
                previous.append({"scene_id": sid, **out["previous"]})
            except Exception as exc:  # noqa: BLE001
                failed.append({"scene_id": sid, "error": str(exc)})
                if job is not None:
                    job.log(f"scene {sid}: {exc}")
            if job is not None:
                job.progress = {"done": i + 1, "total": len(ids)}
        return {"graded": len(previous), "grade": grade, "previous": previous, "failed": failed}

    def restore_bulk(self, job, items: list[dict]) -> dict:
        done, failed = 0, []
        for i, it in enumerate(items or []):
            if job is not None and job.cancelled:
                break
            try:
                self.restore_scene_grade(it["scene_id"], it.get("rating100"), it.get("o_counter") or 0,
                                         source="bulk undo", tag_ids=it.get("tag_ids"),
                                         organized=it.get("organized"))
                done += 1
            except Exception as exc:  # noqa: BLE001
                failed.append({"scene_id": it.get("scene_id"), "error": str(exc)})
            if job is not None:
                job.progress = {"done": i + 1, "total": len(items)}
        return {"restored": done, "failed": failed}

    # --- deleting rejects (and remembering what they looked like) --------------

    def reject_memory(self):
        """One store per model, kept — it re-reads its file only when it changes
        (a new store each call meant a disk read on every Catalogue click)."""
        from ..reject_memory import RejectMemory

        key = (str(self.cfg.modeling.dir), self._model_name())
        cache = self.__dict__.setdefault("_reject_mem", {})
        mem = cache.get(key)
        if mem is None:
            mem = cache[key] = RejectMemory(*key)
        return mem

    def _remember_rejects(self, rows: list[dict], feats: dict | None = None) -> int:
        """Store triage features (and performers/studio) of 1★ scenes that are
        embedded and not yet remembered. Cheap when there's nothing new."""
        from ..tier_model import who_of

        mem = self.reject_memory()
        have = mem.fingerprints()
        rejects = [r for r in rows if r.get("tier") == "rejected" and r.get("fingerprint") and not r.get("no_learn")
                   and not r.get("vr")]           # VR has its own memory (below) and its own model
        todo = [r for r in rejects if r["fingerprint"] not in have]
        # remembered before performers/studio were kept: fill them in while knowable
        stale = [r for r in rejects if r["fingerprint"] in have]
        if stale and None in mem.who([r["fingerprint"] for r in stale]):
            mem.fill_who({r["fingerprint"]: who_of(r) for r in stale})
        if not todo:
            return 0
        feats = self._scene_features(todo) if feats is None else feats
        return mem.add({r["fingerprint"]: (*feats[r["scene_id"]][:2], who_of(r)) for r in todo
                        if r["scene_id"] in feats})

    def _remember_vr_rejects(self, rows: list[dict], measure: bool = False) -> int:
        """Keep what the VR grade model needs of each VR reject — its picture
        measure, file facts, studio, year and performers — so it still counts as
        an example after the file is deleted. `measure`: a reject never measured is
        measured first (the delete is about to take the file)."""
        from ..vr_model import example

        st = self.store()
        have = set(st.map_all("vr_rejects"))
        todo = [r for r in rows if r.get("vr") and r.get("tier") == "rejected" and r.get("fingerprint")
                and not r.get("no_learn") and r["fingerprint"] not in have]
        for r in todo:
            rec = self._pic_rec(r)
            if rec is None and measure and r.get("path"):
                try:
                    rec = self.picture_measure_row(r)
                except Exception:  # noqa: BLE001 — remembered without its picture
                    rec = None
            st.map_set("vr_rejects", r["fingerprint"], {**example(r, rec, "reject"), "at": time.time()})
        return len(todo)

    def _remember_vanished_vr(self, rows: list[dict]) -> int:
        """VR scenes that disappeared from Stash without Peaks deleting them — a
        delete in the headset (stash-vr removes the file at once) — and weren't
        keepers count as VR rejects, from what Peaks already knew of them."""
        from ..vr_model import example

        mine = self.__dict__.get("_peaks_deleted") or set()
        st = self.store()
        have = set(st.map_all("vr_rejects"))
        n = 0
        for r in rows:
            if not r.get("vr") or r["scene_id"] in mine or r.get("tier") not in ("unreviewed", "rejected", "anomaly"):
                continue
            if not r.get("fingerprint") or r["fingerprint"] in have or r.get("no_learn"):
                continue
            st.map_set("vr_rejects", r["fingerprint"], {**example(r, self._pic_rec(r), "reject"), "at": time.time(),
                                                        "via": "deleted outside Peaks"})
            n += 1
        return n

    def delete_preview(self, scene_ids: list[str] | None = None) -> dict:
        """The rejected (1★) scenes a delete would remove — all of them, or the
        selected ones — with their total size. Nothing is changed."""
        rows = [r for r in self._catalogue_all(refresh=True) if r["tier"] == "rejected"]
        if scene_ids is not None:
            want = {str(s) for s in scene_ids}
            rows = [r for r in rows if r["scene_id"] in want]
        return {"count": len(rows), "bytes": sum(self._all_bytes(r) for r in rows),
                "files": sum(1 + len(r.get("more_files") or []) for r in rows),
                "ids": [r["scene_id"] for r in rows],       # exactly what a confirm deletes
                "capable": bool(self.capabilities()["ops"].get("scenesDestroy")),
                "items": [{**{k: r.get(k) for k in ("scene_id", "title", "path")}, "size": self._all_bytes(r),
                           "more": [f["path"] for f in r.get("more_files") or []]}
                          for r in sorted(rows, key=lambda r: not r.get("more_files"))[:300]]}   # several files: listed first

    @staticmethod
    def _all_bytes(r: dict) -> int:
        """What deleting this scene removes: every file attached to it."""
        return int(r.get("size") or 0) + sum(int(f.get("size") or 0) for f in r.get("more_files") or [])

    def _gone_after(self, exc, ids: list[str]) -> set[str]:
        """Which of these scenes a delete that got no answer removed after all."""
        from ..stash_client import StashUnsure

        if not isinstance(exc, StashUnsure):
            return set()
        try:
            left = set(self.client().scene_details(ids))
        except Exception:  # noqa: BLE001 — still can't be reached: they're listed as failed
            return set()
        return {s for s in ids if s not in left}

    def _drop_local(self, rows: list[dict]) -> None:
        """Forget deleted scenes everywhere in Peaks: embedding cache (every
        model), hidden set, display metadata and the catalogue listing."""
        from ..cache import EmbeddingCache, path_key

        cache = EmbeddingCache(self.cfg.embedding.cache_dir)
        models = cache.models()
        mine = self.__dict__.setdefault("_peaks_deleted", set())
        mine.update(r["scene_id"] for r in rows)             # deleted by Peaks: not a headset delete
        self._ck_try(only={str(r.get("fingerprint") or path_key(r.get("path") or r["scene_id"])) for r in rows}, going=True)
        for r in rows:
            key = r.get("fingerprint") or path_key(r.get("path") or r["scene_id"])
            for m in models:
                cache.delete(key, m)
            self.set_scene_hidden(r["scene_id"], False)
            self.invalidate_meta(r["scene_id"])
        # keep serving the loaded index; one rebuild later, when nothing heavy runs
        # (a queue of deletions used to rebuild the whole ~10 GB index every time)
        self.mark_index_stale(models)
        gone = {r["scene_id"] for r in rows}
        try:                                        # deleted scenes can't fail to embed any more
            from ..failures import failure_log_for

            failure_log_for(self.cfg).resolve_many(
                r.get("fingerprint") or path_key(r.get("path") or r["scene_id"]) for r in rows)
        except Exception:  # noqa: BLE001 — best-effort
            pass
        try:
            self.exposure().drop(gone)              # the board's record of them, too
        except Exception:  # noqa: BLE001 — best-effort
            pass
        cached = getattr(self, "_cat_cache", None)
        if cached:
            cached[1][:] = [r for r in cached[1] if r["scene_id"] not in gone]

    def delete_scenes(self, job, scene_ids: list[str], confirm: bool = False,
                      reason: str = "reject", keep_ids: set[str] | None = None,
                      delete_file: bool = True, vault_ok=(), shown: dict | None = None) -> dict:
        """Delete scenes from Stash, a few at a time — with their files unless
        `delete_file` is False (then the files stay on disk).

        reason="reject": each scene is re-read right before deletion and refused
        unless it is still rated 1★; its features go to the reject memory first.
        reason="duplicate": the caller has already chosen a keeper (never in
        `keep_ids`); the copies are not remembered as rejects.
        reason="vault": you turned it down there, and were `shown` it ({scene: which file}); it's
        refused when that isn't so any more, and stays when what Peaks learned from it can't be saved.
        A Merveilleuse is refused unless `vault_ok` names it.
        Every deleted file is logged."""
        if not confirm:
            raise PermissionError("deleting removes the files from disk — confirm first")
        if reason not in ("reject", "duplicate", "vault"):
            raise ValueError(f"unknown delete reason: {reason}")
        self.require_op("scenesDestroy")
        from ..tiers import tier_of

        ids = [str(s) for s in dict.fromkeys(scene_ids or []) if str(s) not in (keep_ids or set())]
        client = self.client()
        deleted, refused, failed, freed = [], [], [], 0
        CHUNK = 10
        for i in range(0, len(ids), CHUNK):
            if job is not None and job.cancelled:
                break
            part = ids[i:i + CHUNK]
            fresh = client.scene_details(part)          # the state right now, not the listing's
            ok_rows = []
            for sid in part:
                m = fresh.get(sid)
                if m is None:
                    refused.append({"scene_id": sid, "why": "no longer in Stash"})
                    continue
                row = self._cat_row(sid, m)
                why = self._vault_out_why(row, shown or {}) if reason == "vault" else None
                if why:
                    refused.append({"scene_id": sid, "title": row["title"], "why": why})
                    self._cat_put_row(sid, m)
                    continue
                if row["tier"] == "merveilleuse" and sid not in {str(s) for s in vault_ok or ()}:
                    refused.append({"scene_id": sid, "title": row["title"], "why": "it's in the vault"})
                    continue
                if reason == "reject" and tier_of(m.get("rating100"), m.get("o_counter")) != "rejected":
                    refused.append({"scene_id": sid, "title": row["title"],
                                    "why": "not rated 1★ any more"})
                    self._cat_put_row(sid, m)                 # the listing was stale
                    self.set_scene_hidden(sid, False)
                    continue
                ok_rows.append(row)
            if not ok_rows:
                continue
            if reason == "vault":                       # nothing goes that Peaks couldn't keep the lesson of
                try:
                    self._vault_remember(ok_rows)
                except Exception:  # noqa: BLE001
                    _log.exception("keeping what was learned from scenes turned down for the vault")
                    failed += [{"scene_id": r["scene_id"], "error": "what Peaks learned from it couldn't be saved", "unsaved": True} for r in ok_rows]
                    if job is not None:
                        job.log(f"{len(ok_rows)} not deleted: what Peaks learned from them couldn't be saved")
                        job.progress = {"done": min(i + CHUNK, len(ids)), "total": len(ids)}
                    continue
            try:                                        # frames you taught your concepts with: they still count
                if reason != "vault":
                    self.concept_frames_before_delete(ok_rows)
            except Exception as exc:  # noqa: BLE001 — never block a delete on this
                if job is not None:
                    job.log(f"concept examples: {exc}")
            if reason == "reject":
                try:
                    self._remember_rejects(ok_rows)
                except Exception as exc:  # noqa: BLE001 — never block a delete on memory
                    if job is not None:
                        job.log(f"reject memory: {exc}")
                try:                                    # what its frames look like, for your concepts
                    self._cxg_keep_rejects(ok_rows)
                except Exception as exc:  # noqa: BLE001
                    if job is not None:
                        job.log(f"reject frames: {exc}")
                try:                                    # VR: its picture, studio, year — measured now if need be
                    self._remember_vr_rejects(ok_rows, measure=True)
                except Exception as exc:  # noqa: BLE001
                    if job is not None:
                        job.log(f"VR reject memory: {exc}")
            lock = self._vault_lock() if reason == "vault" else contextlib.nullcontext()
            try:
                with lock:                              # (an answer of yours comes before this or after it, never during)
                    if reason == "vault":
                        late = {r["scene_id"]: w for r in ok_rows if (w := self._vault_out_why(r, shown or {}))}
                        refused += [{"scene_id": s, "why": w} for s, w in late.items()]
                        ok_rows = [r for r in ok_rows if r["scene_id"] not in late]
                        if not ok_rows:
                            continue
                    client.destroy_scenes([r["scene_id"] for r in ok_rows],
                                          delete_file=bool(delete_file), delete_generated=True)
            except Exception as exc:  # noqa: BLE001
                gone = self._gone_after(exc, [r["scene_id"] for r in ok_rows])       # no answer isn't a no: look
                failed += [{"scene_id": r["scene_id"], "error": str(exc)} for r in ok_rows if r["scene_id"] not in gone]
                if job is not None:
                    job.log(("delete failed" if reason == "vault" else f"delete failed: {exc}") + (f" ({len(gone)} of {len(ok_rows)} are gone all the same)" if gone else ""))
                ok_rows = [r for r in ok_rows if r["scene_id"] in gone]
                if not ok_rows:
                    continue
            if reason == "vault":
                self._vg_done([r["scene_id"] for r in ok_rows])
            for r in ok_rows:
                if delete_file:
                    freed += self._all_bytes(r)
                deleted.append(r["scene_id"])
                self._log_scene("delete", r, reason=reason, size=self._all_bytes(r), file_deleted=bool(delete_file),
                                **({"more_files": [f["path"] for f in r["more_files"]]} if r.get("more_files") else {}),
                                before={"rating100": r["rating100"], "o_counter": r["o_counter"],
                                        "tier": r["tier"]},
                                detail=(f"file deleted ({reason})" if delete_file
                                        else f"removed from Stash, file kept ({reason})"))
                if job is not None:
                    job.log("deleted " + str(r["title"] or "scene " + r["scene_id"]) if reason == "vault" else     # (blind: a folder can say what it was graded)
                            ("deleted " if delete_file else "removed from Stash (file kept) ") + ", ".join([str(r["path"]), *(f["path"] for f in r.get("more_files") or [])]))
            self._drop_local(ok_rows)
            if job is not None:
                job.progress = {"done": min(i + CHUNK, len(ids)), "total": len(ids)}
        return {"deleted": len(deleted), "freed_bytes": freed, "refused": refused,
                "failed": failed, "ids": deleted, "files_deleted": bool(delete_file)}

    # --- duplicates (Stash's phash groups, judged on file quality) --------------

    def _dupe_ignore_path(self) -> Path:
        return self._state_dir() / "duplicates_ignored.json"

    def _dupe_ignored(self) -> set[frozenset]:
        from .. import atomic

        return {frozenset(map(str, g)) for g in atomic.read_json(self._dupe_ignore_path(), default=[], set_aside=True)}

    def ignore_duplicate_group(self, scene_ids: list[str]) -> int:
        from .. import atomic

        with atomic.edit_lock(self._dupe_ignore_path()):            # one read-change-save at a time
            return self._ignore_duplicate_group_unlocked(scene_ids=scene_ids)

    def _ignore_duplicate_group_unlocked(self, scene_ids: list[str]) -> int:
        """'Not duplicates': this exact group stops showing (a new copy joining
        it makes it a different group, which shows again)."""
        import json

        ids = frozenset(str(s) for s in scene_ids)
        if len(ids) < 2:
            raise ValueError("a duplicate group needs at least two scenes")
        groups = self._dupe_ignored() | {ids}
        p = self._dupe_ignore_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_text(p, json.dumps(sorted(sorted(g) for g in groups)))
        cached = getattr(self, "_dupe_cache", None)
        if cached:
            cached["groups"] = [g for g in cached["groups"]
                                if frozenset(s["scene_id"] for s in g["scenes"]) != ids]
        return len(groups)

    DUPE_SAME_MBPS = 0.03     # bitrates this close (and…
    DUPE_SAME_SIZE = 0.02     # …sizes this close) at the same resolution are the same file
    DUPE_GRADE_RANK = {"merveilleuse": 4, "legendaire": 3, "exceptionnelle": 2, "anomaly": 1}

    @staticmethod
    def dupe_keeper(rows: list[dict]) -> str:
        return LibraryMixin.dupe_keeper_graded(rows)[0]

    @staticmethod
    def dupe_keeper_graded(rows: list[dict]) -> tuple[str, str | None]:
        """(the copy to keep, the grade that decided it or None). Most pixels (8K VR
        beats 4K), then resolution class when dimensions are unknown, then bitrate,
        then file size — but copies that are the same file (same resolution,
        bitrate and size within a few percent) are decided by the grade you already
        gave one: a graded copy is kept over an unreviewed twin."""
        from ..tiers import RES_CLASSES

        rank = {c: i for i, c in enumerate(RES_CLASSES)}
        grade = LibraryMixin.DUPE_GRADE_RANK

        def key(r):
            q = r["quality"]
            pixels = (q.get("w") or 0) * (q.get("h") or 0)
            return (pixels, rank.get(q.get("res") or "", -1), q.get("mbps") or 0,
                    int(r.get("size") or 0), grade.get(r.get("tier"), 0))

        def close(a, b, tol):
            a, b = float(a or 0), float(b or 0)
            return a == b or abs(a - b) <= tol * max(a, b)

        best = max(rows, key=key)
        bk = key(best)
        twins = [r for r in rows if key(r)[:2] == bk[:2]
                 and close(key(r)[2], bk[2], LibraryMixin.DUPE_SAME_MBPS)
                 and close(key(r)[3], bk[3], LibraryMixin.DUPE_SAME_SIZE)]
        pick = max(twins, key=lambda r: (grade.get(r.get("tier"), 0), key(r)))
        decided = pick.get("tier") if (pick is not best and grade.get(pick.get("tier"), 0)
                                       > grade.get(best.get("tier"), 0)) else None
        return pick["scene_id"], decided

    def _dupe_keeper(self, rows: list[dict]) -> str:
        return self._dupe_keeper_by(rows)[0]

    DUPE_PIC_TIE = 5          # picture scores this close are a tie: the file facts decide

    def _dupe_keeper_by(self, rows: list[dict]) -> tuple[str, str]:
        """The copy to keep and on what grounds ('picture' / 'tie' / 'file')."""
        return self._dupe_keeper_why(rows)[:2]

    def _dupe_keeper_why(self, rows: list[dict]) -> tuple[str, str, str]:
        """(copy to keep, 'picture' | 'tie' | 'file', the reason in words). By
        your learned picture score once it's trusted and every copy is measured
        — unless the best two are within DUPE_PIC_TIE points, a difference you
        wouldn't see; then (and otherwise) by `dupe_keeper`'s file facts."""
        file_why = "most pixels, then bitrate, then file size"
        keep_file, graded = self.dupe_keeper_graded(rows)
        if graded:
            try:
                name = self.tier_display_names().get(graded, graded)
            except Exception:  # noqa: BLE001
                name = graded
            file_why = f"same file — kept the copy you graded ({name})"
        try:
            if self.picture_trusted():
                pics = self.picture_scores()
                got = [pics.get(r["scene_id"]) for r in rows]
                if all(p and p.get("score") is not None for p in got):
                    ranked = sorted(zip(rows, got), key=lambda t: (t[1]["score"], int(t[0].get("size") or 0)),
                                    reverse=True)
                    (best, bp), (_, nxt) = ranked[0], ranked[1]
                    if bp["score"] - nxt["score"] < self.DUPE_PIC_TIE:
                        return (keep_file, "tie",
                                f"pictures are a tie ({bp['score']} vs {nxt['score']}) — "
                                + (file_why if graded else f"kept by {file_why}"))
                    why = f"best picture: {bp['score']} vs {nxt['score']}"
                    lead = [x for x in (bp.get("reasons") or [])[:1] if isinstance(x, str)]
                    return best["scene_id"], "picture", why + (f" — {lead[0]}" if lead else "")
        except Exception:  # noqa: BLE001 — fall back to the file facts
            pass
        return keep_file, "file", file_why

    def _dupe_group(self, rows: list[dict], pics: dict) -> dict:
        """One duplicate group as the page shows it: the copies (each with a
        stream to watch it), the recommended copy and why, what deleting the
        others frees, and each copy's picture."""
        size = {r["scene_id"]: self._all_bytes(r) for r in rows}
        best = self.dupe_best_grade(rows)
        rejected = [r["scene_id"] for r in rows if r.get("tier") == "rejected"]
        action = "keep"
        if rejected and not best:
            # you already rejected this scene: every copy goes (keeping one would
            # keep a scene you said no to, and the reject purge would take it later)
            keep, keep_by = None, "reject"
            keep_why = f"you rejected scene {rejected[0]} — the whole group goes"
            action = "delete_all"
        else:
            keepable = [r for r in rows if r.get("tier") != "rejected"] or rows
            keep, keep_by, keep_why = self._dupe_keeper_why(keepable)   # a rejected copy is never the keeper
        scenes = [{**r, "stream": self.stream_url(r["scene_id"], start=0)} for r in rows]
        return {"scenes": scenes, "keep": keep, "keep_by": keep_by, "keep_why": keep_why,
                "best_grade": best, "rejected": rejected, "action": action,
                "reclaim": sum(size.values()) - (size[keep] if keep else 0),
                "picture": {r["scene_id"]: pics[r["scene_id"]] for r in rows if r["scene_id"] in pics},
                "unmeasured": [r["scene_id"] for r in rows if self._pic_wanted(r)]}

    def _pic_wanted(self, row: dict) -> bool:
        try:
            return self._pic_needs(row)
        except Exception:  # noqa: BLE001
            return False

    def refresh_duplicate_picks(self) -> dict | None:
        """The cached groups with every copy re-read from Stash — today's grades,
        not the scan's — and the recommendation re-judged on them and on the
        current picture scores. A copy gone from Stash drops out (and a group of
        one with it). If Stash can't be reached, the catalogue's rows stand in and
        the page says the grades may be stale."""
        d = self.cached_duplicates()
        if not d or not d.get("groups"):
            return d
        try:
            pics = self.picture_scores()
        except Exception:  # noqa: BLE001
            pics = {}
        ids = list(dict.fromkeys(r["scene_id"] for g in d["groups"] for r in g["scenes"]))
        fresh, stale = {}, False
        try:
            client = self.client()
            for i in range(0, len(ids), 100):
                fresh.update(client.scene_details(ids[i:i + 100]))
        except Exception:  # noqa: BLE001 — Stash down: fall back, and say so
            stale = True
        known = {} if not stale else {r["scene_id"]: r for r in self._catalogue_all()}
        groups = []
        for g in d["groups"]:
            rows = []
            for r in g["scenes"]:
                sid = r["scene_id"]
                if not stale:
                    m = fresh.get(sid)
                    if m is None:
                        continue                               # deleted since the scan
                    row = self._cat_put_row(sid, m) if self._in_catalogue(sid) else self._cat_row(sid, m)
                else:
                    row = known.get(sid) or {k: v for k, v in r.items() if k != "stream"}
                rows.append({k: v for k, v in row.items() if k != "stream"})
            if len(rows) >= 2:
                groups.append(self._dupe_group(rows, pics))
        groups = self.dupe_queue_hide(groups)          # decided since the scan
        d = {**d, "groups": groups, "reclaim": sum(g["reclaim"] for g in groups), "stale": stale}
        self._dupe_cache = d
        return d

    @staticmethod
    def dupe_best_grade(rows: list[dict]) -> str | None:
        return LibraryMixin.dupe_best_tier(rows)[0]

    @staticmethod
    def dupe_best_tier(rows: list[dict]) -> tuple[str | None, str | None]:
        """The highest keeper tier anywhere in a duplicate group — from a copy's
        grade OR any tier tag it carries — and where it came from ('grade' /
        'tag'). A rejected copy never counts, whatever tag it still carries: a
        reject leaves the tags as they were. Merveilleuse counts from a grade only:
        its tag may be left over from when it was the lowest keeper."""
        for t in ("merveilleuse", "legendaire", "exceptionnelle"):
            if any(r.get("tier") == t for r in rows):
                return t, "grade"
            if t != "merveilleuse" and any(t in ((r.get("tag_state") or {}).get("present") or [])
                                           for r in rows if r.get("tier") != "rejected"):
                return t, "tag"
        return None, None

    def find_duplicates(self, job=None, accuracy: str = "exact", duration_diff: float = -1.0,
                        only_ids: set[str] | None = None) -> dict:
        """Ask Stash for its phash duplicate groups and lay each out with the
        facts to judge them (resolution, bitrate, size, tier, path, added) plus a
        recommended keeper. `only_ids` keeps groups containing one of those
        scenes (the ingest check). The result is cached for the Catalogue."""
        import time as _t

        from ..stash_client import StashClient

        self.require_op("findDuplicateScenes")
        distance = StashClient.DUPLICATE_ACCURACY.get(accuracy)
        if distance is None:
            raise ValueError(f"unknown accuracy: {accuracy}")
        # the phash comparison can take minutes on a big library at low accuracy
        client = self.fresh_client()
        client.timeout = 900
        if job is not None:
            dur = "any duration" if duration_diff < 0 else f"duration ±{duration_diff:g}s"
            job.log(f"asking Stash for duplicates ({accuracy}, {dur})…")
        groups = client.duplicate_groups(distance, duration_diff)
        ignored = self._dupe_ignored()
        groups = [g for g in groups if frozenset(g) not in ignored]
        if only_ids is not None:
            groups = [g for g in groups if set(g) & {str(i) for i in only_ids}]
        ids = [s for g in groups for s in g]
        known = {r["scene_id"]: r for r in self._catalogue_all()}
        missing = [s for s in ids if s not in known]
        if missing:                       # e.g. copies outside the library folder
            for sid, m in client.scene_details(missing).items():
                known[sid] = self._cat_row(sid, m)
        out = []
        try:
            pics = self.picture_scores()
        except Exception:  # noqa: BLE001 — picture quality is extra
            pics = {}
        for g in groups:
            rows = [known[s] for s in g if s in known]
            if len(rows) < 2:
                continue
            out.append(self._dupe_group(rows, pics))
        out.sort(key=lambda g: -g["reclaim"])
        out = self.dupe_queue_hide(out)            # already waiting in the delete queue
        result = {"groups": out, "accuracy": accuracy, "duration_diff": duration_diff,
                  "checked_at": _t.strftime("%Y-%m-%d %H:%M"), "ignored": len(ignored),
                  "reclaim": sum(g["reclaim"] for g in out)}
        if only_ids is None:
            self._dupe_cache = result
        return result

    def cached_duplicates(self) -> dict | None:
        return getattr(self, "_dupe_cache", None)

    def _in_catalogue(self, sid: str) -> bool:
        cached = getattr(self, "_cat_cache", None)
        return bool(cached) and any(r["scene_id"] == str(sid) for r in cached[1])

    def vault_guard(self, scene_ids: list[str], vault_ok=(), fresh: dict | None = None) -> None:
        """Raises when one of these is a Merveilleuse that `vault_ok` doesn't name."""
        from ..tiers import tier_of

        ok = {str(s) for s in vault_ok or ()}
        ids = [str(s) for s in scene_ids if str(s) not in ok]
        if fresh is None:
            try:
                by = {r["scene_id"]: r for r in self._catalogue_all()}
            except Exception:  # noqa: BLE001 — Stash can't be asked now: it is right before anything goes
                return
            hit = [by[s] for s in ids if s in by and by[s]["tier"] == "merveilleuse"]
        else:
            hit = [self._cat_row(s, fresh[s]) for s in ids if s in fresh and tier_of(fresh[s].get("rating100"), fresh[s].get("o_counter"), vr=self.is_vr_meta(fresh[s])) == "merveilleuse"]
        if hit:
            raise VaultHeld([{"scene_id": r["scene_id"], "title": r["title"]} for r in hit])

    def resolve_duplicate(self, job, keep_id: str, delete_ids: list[str], confirm: bool = False,
                          delete_file: bool = True, vault_ok=()) -> dict:
        """Keep one copy, delete the others (files included). If any copy
        carries a better keeper grade than the kept one, that grade moves to the
        kept copy FIRST (normal grade path → tier tag + organized), so a grade
        is never lost with a deleted copy. Deleted copies aren't rejects."""
        from ..tiers import tier_of

        if not confirm:
            raise PermissionError("deleting removes the files from disk — confirm first")
        keep_id = str(keep_id)
        delete_ids = [str(s) for s in delete_ids if str(s) != keep_id]
        if not delete_ids:
            raise ValueError("nothing to delete")
        self.require_op("scenesDestroy")
        fresh = self.client().scene_details([keep_id, *delete_ids])
        if keep_id not in fresh:
            raise LookupError(f"the copy to keep (scene {keep_id}) is no longer in Stash")
        self.vault_guard(delete_ids, vault_ok, fresh)
        rows = {s: self._cat_row(s, m) for s, m in fresh.items()}
        why_not = self._not_on_disk(fresh[keep_id].get("path"), fresh[keep_id].get("size")) if delete_file else None
        if why_not:
            raise RuntimeError(f"nothing deleted: {why_not}")
        best, best_from = self.dupe_best_tier(list(rows.values()))
        order = ["exceptionnelle", "legendaire", "merveilleuse"]
        kept_tier = tier_of(fresh[keep_id].get("rating100"), fresh[keep_id].get("o_counter"),
                            vr=self.is_vr_meta(fresh[keep_id]))
        kept_tags = (rows[keep_id].get("tag_state") or {}).get("present") or []
        carried = None
        # the winner takes the group's highest tier — from a grade or a tier tag —
        # and exactly that one tier tag (grade_scene: rating/O, tag, organized)
        if best and (kept_tier not in order or order.index(kept_tier) < order.index(best)
                     or kept_tags != [best]):
            self.grade_scene(keep_id, best, source="duplicate")
            carried = best
        elif not best and kept_tier != "rejected" and any(
                tier_of(m.get("rating100"), m.get("o_counter")) == "rejected" for s, m in fresh.items() if s != keep_id):
            # you rejected a copy and no copy is a keeper: the kept one inherits the
            # reject — never left unreviewed, so it can't slip back in
            self.grade_scene(keep_id, "reject", source="duplicate")
            carried = "reject"
        self.vault_carry(delete_ids, keep_id)
        res = self.delete_scenes(job, delete_ids, confirm=True, reason="duplicate",
                                 keep_ids={keep_id}, delete_file=delete_file, vault_ok=vault_ok)
        keep_row = self._cat_update_row(keep_id)
        self._log_scene("duplicate", keep_row, detail=(
            f"kept this copy, deleted {res['deleted']}"
            + (", it inherited the reject" if carried == "reject"
               else f", made it {best} (highest {best_from} in the group)" if carried else "")))
        cached = getattr(self, "_dupe_cache", None)
        if cached:
            cached["groups"] = [g for g in cached["groups"]
                                if keep_id not in {s["scene_id"] for s in g["scenes"]}]
        return {**res, "kept": keep_id, "carried_grade": carried}

    def delete_duplicate_group(self, job, scene_ids: list[str], confirm: bool = False,
                               delete_file: bool = True) -> dict:
        """Delete every copy of a scene you rejected. Re-read from Stash first: at
        least one copy must still be 1★ and none may carry a keeper grade — if a
        copy was re-graded since, nothing is deleted."""
        from ..tiers import tier_of

        if not confirm:
            raise PermissionError("deleting removes the files from disk — confirm first")
        ids = [str(s) for s in dict.fromkeys(scene_ids or [])]
        if len(ids) < 2:
            raise ValueError("a duplicate group has at least two copies")
        self.require_op("scenesDestroy")
        fresh = self.client().scene_details(ids)
        rows = [self._cat_row(s, m) for s, m in fresh.items()]
        tiers = {s: tier_of(m.get("rating100"), m.get("o_counter")) for s, m in fresh.items()}
        if "rejected" not in tiers.values() or self.dupe_best_tier(rows)[0]:
            raise ValueError("a copy was re-graded since — reopen Duplicates and decide again")
        res = self.delete_scenes(job, list(fresh), confirm=True, reason="duplicate", delete_file=delete_file)
        for s in fresh:
            self._log_scene("duplicate", {"scene_id": s, **(next((r for r in rows if r["scene_id"] == s), {}))},
                            detail="deleted with its group — you had rejected this scene")
        cached = getattr(self, "_dupe_cache", None)
        if cached:
            cached["groups"] = [g for g in cached["groups"] if not set(ids) & {x["scene_id"] for x in g["scenes"]}]
        return {**res, "kept": None, "carried_grade": None}

    # --- ingest: new files end to end (the user's Stash routine, then Peaks) ----
    # scan (phashes on) → identify → auto tag, each with Stash's saved task
    # defaults and waited on; then Peaks embeds the new scenes and checks them
    # for duplicates. Identify and auto tag are limited to the new scenes.

    INGEST_POLL = 2.0
    _DONE = {"FINISHED", "CANCELLED", "FAILED"}

    def _ingest_path(self) -> Path:
        return self._state_dir() / "ingest.json"

    def last_ingest(self) -> dict:
        """The last ingest's record, read once per change of the file (every
        catalogue page asks)."""
        import json

        p = self._ingest_path()
        try:
            st = p.stat()
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError:
            return {}
        hit = self.__dict__.get("_ingest_rec_cache")
        if hit is not None and hit[0] == stamp:
            return hit[1]
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            d = {}
        self._ingest_rec_cache = (stamp, d)
        return d

    def _wait_stash_job(self, client, stash_job: str, label: str, job) -> dict:
        """Poll a Stash job until it ends. Stopping the Peaks job stops it."""
        last = None
        while True:
            if job is not None and job.cancelled:
                try:
                    client.stop_job(stash_job)
                except Exception:  # noqa: BLE001
                    pass
                raise InterruptedError(f"{label} stopped")
            info = client.find_job(stash_job)
            if info is None:                       # finished and already forgotten
                return {"status": "FINISHED"}
            status = info.get("status")
            if job is not None:
                pct = info.get("progress")
                msg = f"{label}: {status.lower() if status else '?'}" + (
                    f" {round(100 * pct)}%" if isinstance(pct, (int, float)) and pct >= 0 else "")
                if msg != last:
                    job.log(msg)
                    last = msg
                job.progress = {"stage": label, "pct": pct}
            if status in self._DONE:
                if status != "FINISHED":
                    raise RuntimeError(f"{label} {status.lower()}: {info.get('error') or 'see Stash logs'}")
                return info
            time.sleep(self.INGEST_POLL)

    # Stash scan options → (label, default). Defaults are the user's Stash scan
    # settings: covers + video phashes, nothing else.
    INGEST_SCAN_FIELDS = {
        "scanGenerateCovers": ("covers", True),
        "scanGeneratePreviews": ("previews", False),
        "scanGenerateImagePreviews": ("animated image previews", False),
        "scanGenerateSprites": ("scrubber sprites", False),
        "scanGeneratePhashes": ("video phashes", True),
        "scanGenerateThumbnails": ("image thumbnails", False),
        "scanGenerateImagePhashes": ("image phashes", False),
        "scanGenerateClipPreviews": ("image clip previews", False),
        "rescan": ("rescan files", False),
    }

    def ingest_scan_options(self) -> dict[str, bool]:
        saved = self._settings().get("ingest_scan") or {}
        opts = {k: bool(saved.get(k, d)) for k, (_, d) in self.INGEST_SCAN_FIELDS.items()}
        opts["scanGeneratePhashes"] = True                   # duplicates need them
        if not opts["scanGeneratePreviews"]:
            opts["scanGenerateImagePreviews"] = False        # a sub-option of previews
        return opts

    @_settings_saver
    def save_ingest_scan(self, opts: dict) -> dict[str, bool]:
        s = dict(self._settings())
        s["ingest_scan"] = {k: bool(v) for k, v in (opts or {}).items()
                            if k in self.INGEST_SCAN_FIELDS and isinstance(v, bool)}
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        return self.ingest_scan_options()

    def _write_ingest(self, record: dict) -> None:
        try:
            from .. import atomic

            atomic.write_json(self._ingest_path(), record, indent=1)
        except OSError:
            pass

    def _ingest_refresh(self, new: list[str]) -> None:
        """Stash just changed the new scenes (titles, performers, tags…): drop
        their cached metadata so the Review queue / Catalogue show it."""
        for sid in new:
            self.invalidate_meta(sid)
        self._cat_cache = None

    VR_TAG = "Virtual Reality"

    def _tag_vr_folder_scenes(self, log, rows: list[dict] | None = None) -> int:
        """Every scene whose file is in a VR pull folder (Seedbox → categories, e.g.
        /data/#VR) carries the "Virtual Reality" tag in Stash. Added in one bulk
        call that appends it — the scene's other tags, grade and flags are untouched.
        A sweep of the whole folder from the listing in memory: free when nothing's
        missing, and the first run after an update tags what was already there."""
        try:
            folders = [f + "/" for f in self.vr_folders()]
        except Exception:  # noqa: BLE001 — no seedbox settings: nothing to do
            return 0
        if not folders:
            return 0
        rows = rows if rows is not None else self._catalogue_all()
        inside = [r for r in rows if any((r.get("path") or "").startswith(f) for f in folders)]
        if not inside:
            return 0
        client = self.client()
        tag = client.find_tag_by_name(self.VR_TAG)
        tid = str(tag.id) if tag else None
        todo = [r["scene_id"] for r in inside if tid is None or tid not in [str(t) for t in r.get("tag_ids") or []]]
        if not todo:
            return 0
        if tid is None:
            tid = str(client.find_or_create_tag(self.VR_TAG).id)
        for i in range(0, len(todo), 200):
            client.add_scene_tags(todo[i:i + 200], [tid])
        try:                                    # the listing shows the tag at once
            for sid, m in self._meta_client().scene_details(todo).items():
                self._cat_put_row(sid, m)
        except Exception:  # noqa: BLE001 — the next listing read catches up
            pass
        msg = f"tagged {len(todo)} scene(s) in {', '.join(f.rstrip('/') for f in folders)} '{self.VR_TAG}'"
        log(msg)
        try:
            self.action_log().append("vr-tag", detail=msg)
        except Exception:  # noqa: BLE001
            pass
        return len(todo)

    def _repair_new_tier_tags(self, new: list[str], log) -> int:
        """Scenes graded while the ingest runs can lose their tier tag to a later
        Stash stage (e.g. identify overwriting tags). Re-tag any new scene whose
        keeper grade is missing its one tier tag or organized flag."""
        fixed = 0
        try:
            fresh = self._meta_client().scene_details(new)
        except Exception:  # noqa: BLE001 — best-effort; the final pass retries
            return 0
        for sid, m in fresh.items():
            row = self._cat_put_row(sid, m)
            if not row["tag_state"]["needs_sync"]:
                continue
            if row["tier"] not in self.tier_tag_names():   # unreviewed / no tier tag: never touched on its own
                continue
            try:
                tags = self._tier_tag_list(m.get("tag_ids") or [], row["tier"])
                self.client().update_scene(sid, tag_ids=tags, organized=True)
                self.invalidate_meta(sid)
                row = self._cat_update_row(sid)
                self._watch_path(sid, row.get("path"))      # the renamer will move it
                self._log_scene("tag-sync", row, source="ingest", after={"tier": row["tier"]},
                                detail=f"re-tagged '{self.tier_tag_names()[row['tier']]}' after a Stash stage")
                fixed += 1
            except Exception as exc:  # noqa: BLE001
                log(f"couldn't re-tag scene {sid}: {exc}")
        if fixed:
            log(f"re-applied the tier tag on {fixed} scene(s) graded during the ingest")
        return fixed

    STASH_LEAN_AT = 0.7          # real memory above this share of the limit: step fully aside

    def _release_for_stash(self, embed_busy, log) -> None:
        """Before Stash starts decoding files. The search index lives on the SSD now
        (page cache the kernel reclaims), so Peaks normally keeps it and the pages'
        data and only lets idle caches go; only when real memory is actually high
        does it step fully aside (index unloaded, page data dropped, no reloads
        until Stash's stages are done)."""
        from . import memwatch

        self._ingest_stash_lean = False
        try:
            before = memwatch.rss_bytes()
            limit = memwatch.soft_limit_bytes()
            if limit and before >= self.STASH_LEAN_AT * limit:
                self._ingest_stash_lean = True
                if not (embed_busy and embed_busy()):
                    self.invalidate_index()
                self.shed_memory(drop_indexes=True)
            else:
                self.shed_memory(drop_indexes=False, keep_hot=True)
            freed = max(0, before - memwatch.rss_bytes())
            if freed >= 64 * 1048576:
                log(f"released {freed / 1073741824:.1f} GB of Peaks memory for Stash's scan")
        except Exception:  # noqa: BLE001 — never block an ingest on housekeeping
            pass

    def run_ingest(self, job=None, embed_busy=None, paths: list[str] | None = None,
                   trigger: str = "manual") -> dict:
        log = job.log if job is not None else print
        for op in ("metadataScan", "findJob"):
            self.require_op(op)
        client = self.fresh_client()
        client.timeout = 120
        stages: dict[str, str] = {}
        record = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "running": True, "trigger": trigger,
                  "stage": "scan", "new": self.last_ingest().get("new") or [], "stages": stages}
        if trigger == "watch":
            log("started by the folder watch: new files in " + ", ".join(paths or []))
        elif trigger == "pull":
            log("started by the seedbox pull: new files in " + ", ".join(paths or []))
        before = client.all_scene_ids()
        try:
            defaults = client.config_defaults()
        except Exception as exc:  # noqa: BLE001
            log(f"couldn't read Stash's saved task defaults ({exc}) — using Stash's own defaults")
            defaults = {"scan": None, "identify": None, "autoTag": None}

        new: list[str] = []
        dupes = None

        def stage(name: str) -> None:
            record["stage"] = name
            self._write_ingest(record)

        # Stash's scan/identify/auto tag are the memory-heavy part (an ffmpeg per
        # file). Give back what Peaks holds and don't reload the index until our
        # own embed stage needs it.
        self._ingest_stash_busy = True
        self._release_for_stash(embed_busy, log)
        try:
            # 1. scan — Peaks' own scan options (Settings → Ingest), video phashes
            # always on; only fields this Stash version's scan input actually has
            opts = self.ingest_scan_options()
            scan_in = {k: v for k, v in opts.items() if client.input_has("ScanMetadataInput", k)}
            on = [label for k, (label, _) in self.INGEST_SCAN_FIELDS.items() if scan_in.get(k)]
            where = ""
            if paths and client.input_has("ScanMetadataInput", "paths"):
                scan_in["paths"] = list(paths)     # only the watched folders — quick
                where = " · only " + ", ".join(paths)
            log("1/5 scan: " + (", ".join(on) or "nothing extra generated") + where)
            self._wait_stash_job(client, client.metadata_scan(scan_in), "scan", job)
            new = sorted(client.all_scene_ids() - before, key=lambda x: int(x) if x.isdigit() else 0)
            stages["scan"] = f"{len(new)} new scene(s)"
            log(f"scan done: {len(new)} new scene(s)")
            record["new"] = new                    # (a failed scan keeps the last list)
            if new:
                # publish now: the new scenes are reviewable while the rest runs
                self._cat_cache = None
                log("new scenes are in the Review queue now — the rest keeps running")

            if new:
                # 2. identify — saved sources/options, only the new scenes
                stage("identify")
                ident = defaults.get("identify") or {}
                if self.capabilities()["ops"].get("metadataIdentify") and ident.get("sources"):
                    ident_in = client.fit_input(ident, "IdentifyMetadataInput")
                    ident_in.pop("paths", None)
                    ident_in["sceneIDs"] = new
                    log(f"2/5 identify: {len(ident_in.get('sources') or [])} source(s), {len(new)} scene(s)")
                    self._wait_stash_job(client, client.metadata_identify(ident_in), "identify", job)
                    stages["identify"] = "done"
                    self._ingest_refresh(new)
                    self._repair_new_tier_tags(new, log)
                else:
                    stages["identify"] = "skipped — no identify sources saved in Stash's Tasks page"
                    log("2/5 identify: " + stages["identify"])

                # 3. auto tag — only the new files, at their paths NOW (a scene
                # graded meanwhile may have been moved by the renamer)
                stage("auto tag")
                if self.capabilities()["ops"].get("metadataAutoTag"):
                    out_ = self.settled_rejects(new)      # rejected while identify ran: leave them out
                    paths = [m["path"] for sid, m in client.scene_details([s for s in new if s not in out_]).items()
                             if m.get("path")]
                    at = defaults.get("autoTag") or {}
                    picked = {k: at.get(k) for k in ("performers", "studios", "tags") if at.get(k)}
                    at_in = picked or {"performers": ["*"], "studios": ["*"], "tags": ["*"]}
                    at_in = client.fit_input({**at_in, "paths": paths}, "AutoTagMetadataInput")
                    log(f"3/5 auto tag: {', '.join(k for k in ('performers', 'studios', 'tags') if k in at_in)}")
                    if paths:
                        self._wait_stash_job(client, client.metadata_auto_tag(at_in), "auto tag", job)
                    stages["auto tag"] = "done" + (f" · {len(out_)} reject{'s' if len(out_) != 1 else ''} left out"
                                                   if out_ else "")
                    if out_:
                        self._note_rejects_skipped("auto tag", len(out_))
                    self._ingest_refresh(new)
                    self._repair_new_tier_tags(new, log)
                else:
                    stages["auto tag"] = "skipped — not supported by this Stash"

                # 4. Peaks embed — only the new scenes, in id order (the order the
                # Review queue shows them), never the whole backlog
                self._ingest_stash_busy = self._ingest_stash_lean = False
                stage("embed")
                if job is not None:
                    job.progress = {"stage": "embed"}
                prefix = (self.cfg.library.path or "").rstrip("/")
                try:
                    new_paths = [m["path"] for m in client.scene_details(new).values() if m.get("path")]
                except Exception:  # noqa: BLE001 — unknown paths: don't second-guess the scope
                    new_paths = []
                if prefix and new_paths and not any(self._in_scope({"path": p}) for p in new_paths):
                    stages["embed"] = (f"0 in scope — PEAKS_LIBRARY_PATH ({prefix}) excludes these files, "
                                       "so Peaks doesn't embed them")
                    log("4/5 embed: " + stages["embed"])
                elif embed_busy and embed_busy():
                    # owed, not "the next pass": the running pass listed its scenes before these existed
                    self.add_embed_followup(new)
                    stages["embed"] = "deferred — an embed pass is running; these are embedded as soon as it finishes"
                    log("4/5 embed: " + stages["embed"])
                else:
                    log(f"4/5 embed: {len(new)} new scene(s)")
                    st = self.embed_new_scenes(job, new)
                    stages["embed"] = st["summary"]

                # 5. duplicates among the new scenes
                stage("duplicates")
                if self.capabilities()["ops"].get("findDuplicateScenes"):
                    if job is not None:
                        job.progress = {"stage": "duplicates"}
                    log("5/5 duplicates: checking the new scenes against the library")
                    keep_ = set(new) - self.settled_rejects(new)   # a reject isn't worth a duplicate group
                    dupes = self.find_duplicates(job, only_ids=keep_) if keep_ else {"groups": []}
                    stages["duplicates"] = f"{len(dupes['groups'])} group(s)"
                    self._merge_dupes(dupes)
                else:
                    stages["duplicates"] = "skipped — not supported by this Stash"
                self._repair_new_tier_tags(new, log)
            else:
                for k in ("identify", "auto tag", "embed", "duplicates"):
                    stages[k] = "nothing new"
        finally:
            self._ingest_stash_busy = self._ingest_stash_lean = False
            # always leave a finished record, even when a stage failed
            record.update(running=False, stage="done", finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
                          dupe_ids=sorted({r["scene_id"] for g in (dupes or {}).get("groups", [])
                                           for r in g["scenes"]}))
            self._write_ingest(record)
            self._cat_cache = None                 # new scenes → re-read the listing

        try:                                       # VR pull folders carry the "Virtual Reality" tag
            n = self._tag_vr_folder_scenes(log, rows=self._catalogue_all(refresh=True))
            if n:
                stages["vr tag"] = f"{n} tagged '{self.VR_TAG}'"
            o = self.organize_vr_keepers()       # VR rated in HereSphere: organized, as your keepers are
            if o:
                stages["vr organized"] = f"{o} VR keeper(s) marked organized"
        except Exception as exc:  # noqa: BLE001 — never fail an ingest on this
            stages["vr tag"] = f"skipped: {exc}"
            log(f"VR tag skipped: {exc}")
        try:                                       # the same download attached twice
            c = self.file_copies_step(log)
            if c is not None:
                stages["same-file copies"] = (f"removed {c['removed']}" if c["applied"]
                                              else f"{c['files']} found — awaiting approval" if c["files"] else "none")
        except Exception as exc:  # noqa: BLE001 — never fail an ingest on this
            stages["same-file copies"] = f"skipped: {exc}"
        try:
            self.action_log().append("ingest", detail=f"{len(new)} new scene(s)", stages=stages)
        except Exception:  # noqa: BLE001
            pass
        if job is not None:
            job.progress = {"stage": "done"}
        log("done — " + " · ".join(f"{k}: {v}" for k, v in stages.items()))
        return {"new": len(new), "stages": stages, "trigger": trigger,
                "duplicates": len((dupes or {}).get("groups", []))}

    def _merge_dupes(self, found: dict) -> None:
        """Show groups found by an ingest in the Duplicates view straight away."""
        if not found.get("groups"):
            return
        cached = getattr(self, "_dupe_cache", None)
        if cached is None:
            self._dupe_cache = dict(found)
            return
        have = {frozenset(r["scene_id"] for r in g["scenes"]) for g in cached["groups"]}
        extra = [g for g in found["groups"]
                 if frozenset(r["scene_id"] for r in g["scenes"]) not in have]
        cached["groups"] = extra + cached["groups"]
        cached["reclaim"] = sum(g["reclaim"] for g in cached["groups"])

    # --- browsing: facets, saved views, storage -----------------------------------

    @staticmethod
    def _storage(rows: list[dict]) -> dict:
        """Space and count per tier (sizes as Stash reports them)."""
        out: dict[str, dict] = {}
        for r in rows:
            t = out.setdefault(r["tier"], {"count": 0, "bytes": 0})
            t["count"] += 1
            t["bytes"] += int(r.get("size") or 0)
        return out

    LOW_TIERS = ("rejected", "unreviewed", "anomaly")

    def storage(self, largest: int = 20) -> dict:
        rows = self._catalogue_all()
        low = sorted((r for r in rows if r["tier"] in self.LOW_TIERS),
                     key=lambda r: -int(r.get("size") or 0))[:largest]
        return {"tiers": self._storage(rows),
                "total": {"count": len(rows), "bytes": sum(int(r.get("size") or 0) for r in rows)},
                "largest_low": [{k: r.get(k) for k in ("scene_id", "title", "path", "size", "tier",
                                                        "quality")} for r in low]}

    def catalogue_facets(self, limit: int = 3000) -> dict:
        """Performers / studios / tags present in the library, most used first
        (feeds the Catalogue filter typeahead)."""
        from collections import Counter

        rows = self._catalogue_all()
        perf, stud, tags = Counter(), Counter(), Counter()
        for r in rows:
            perf.update(set(r["performers"]))
            if r["studio"]:
                stud[r["studio"]] += 1
            tags.update(set(r["tags"]))
        return {k: [[n, c] for n, c in cnt.most_common(limit)]
                for k, cnt in (("performers", perf), ("studios", stud), ("tags", tags))}

    SAVED_VIEW_KEYS = ("tier", "view", "new", "q", "res", "min_mbps", "sort", "dir", "performer", "pic", "pic_min",
                       "studio", "tag", "date_from", "date_to", "dur_min", "dur_max",
                       # the filter chips: several performers / studios / tags, and the rest
                       "performer_ids", "pnames", "perf_mode", "studios", "tags", "tags_not", "vr",
                       "added_from", "added_to", "saves", "min_o", "size_min", "size_max", "organized",
                       "concept", "concept_min", "concepts", "concepts_not", "concept_mode")

    def saved_views(self) -> list[dict]:
        return list(self._settings().get("saved_views") or [])

    @_settings_saver
    def save_view(self, name: str, params: dict) -> list[dict]:
        name = (name or "").strip()[:60]
        if not name:
            raise ValueError("a saved view needs a name")
        clean = {k: v for k, v in (params or {}).items()
                 if k in self.SAVED_VIEW_KEYS and v not in (None, "", False) and v != []}
        views = [v for v in self.saved_views() if v.get("name") != name]
        views.append({"name": name, "params": clean})
        return self._write_views(views)

    @_settings_saver
    def delete_view(self, name: str) -> list[dict]:
        return self._write_views([v for v in self.saved_views() if v.get("name") != name])

    @_settings_saver
    def _write_views(self, views: list[dict]) -> list[dict]:
        s = dict(self._settings())
        s["saved_views"] = views
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        return views
