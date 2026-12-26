"""Safety net for library management: an append-only action log and daily grade
backups keyed by file fingerprint.

Everything Peaks changes in Stash (grades, restores, deletes, tag syncs, ingest
runs) is appended to ``actions.jsonl`` — one JSON object per line, never
rewritten. Grade backups snapshot every graded scene by *file fingerprint*, not
Stash scene id, so they survive a rescan, a renamer move or even a lost Stash
database: restoring matches files by fingerprint and re-applies their grades.
"""

from __future__ import annotations

import json
import re
import time
from collections import deque
from pathlib import Path

from .tiers import tier_of


class ActionLog:
    """Appends to ``actions.jsonl`` — or, given a ``peaks.store.Store``, to its
    ``actions`` log (the file, if one is there, is imported first)."""

    LOG = "actions"

    def __init__(self, path: str | Path, store=None):
        self.path = Path(path)
        self.store = store
        if store is not None:
            store.migrate_log(self.LOG, self.path, at_key="ts")

    def append(self, action: str, **fields) -> dict:
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "action": action, **fields}
        if self.store is not None:
            self.store.log_append(self.LOG, entry, at=time.time(), scene_id=fields.get("scene_id"))
            return entry
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def stamp(self):
        """Changes whenever the log does (memo keys)."""
        if self.store is not None:
            return ("store", self.store.version(self.LOG))
        try:
            st = self.path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def about(self, scene_id: str, fingerprint: str | None = None) -> list[dict]:
        """Every entry about one scene (by id; by file fingerprint too, after a re-scan)."""
        sid = str(scene_id)
        if self.store is not None:
            out = self.store.log_read(self.LOG, scene_id=sid)
            if fingerprint:
                have = {(e.get("ts"), e.get("action")) for e in out}
                out += [e for e in self.store.log_read(self.LOG, contains=fingerprint)
                        if e.get("fingerprint") == fingerprint and (e.get("ts"), e.get("action")) not in have]
                out.sort(key=lambda e: e.get("ts") or "")
            return out
        out = []
        try:
            with self.path.open(encoding="utf-8") as fh:
                for ln in fh:
                    if sid not in ln and not (fingerprint and fingerprint in ln):
                        continue                         # cheap filter before parsing
                    try:
                        e = json.loads(ln)
                    except ValueError:
                        continue
                    if str(e.get("scene_id")) == sid or (fingerprint and e.get("fingerprint") == fingerprint):
                        out.append(e)
        except OSError:
            pass
        return out

    def where(self, action: str) -> list[dict]:
        """Every entry of one action, oldest first."""
        if self.store is not None:
            return [e for e in self.store.log_read(self.LOG, contains=f'"action":"{action}"') if e.get("action") == action]
        out = []
        try:
            with self.path.open(encoding="utf-8") as fh:
                for ln in fh:
                    if f'"{action}"' not in ln:
                        continue
                    try:
                        e = json.loads(ln)
                    except ValueError:
                        continue
                    if e.get("action") == action:
                        out.append(e)
        except OSError:
            pass
        return out

    def lines(self):
        """Every entry as a JSON line, oldest first (a download)."""
        if self.store is not None:
            yield from self.store.log_iter_lines(self.LOG)
            return
        try:
            with self.path.open(encoding="utf-8") as fh:
                yield from fh
        except OSError:
            return

    def tail(self, n: int = 200) -> list[dict]:
        """The latest `n` entries, newest first. Unreadable lines are skipped."""
        if self.store is not None:
            return self.store.log_tail(self.LOG, n)
        if not self.path.is_file():
            return []
        last: deque[str] = deque(maxlen=max(1, int(n)))
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last.append(line)
        out = []
        for line in reversed(last):
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out


# --- grade backups -------------------------------------------------------------

BACKUP_KEEP = 14
_BACKUP_RE = re.compile(r"^grades-backup-(\d{8})(?:-(\d{6}))?\.json$")


def backup_entry(row: dict) -> dict:
    return {
        "rating100": row.get("rating100"),
        "o_counter": int(row.get("o_counter") or 0),
        "tier": row.get("tier") or tier_of(row.get("rating100"), row.get("o_counter"), vr=bool(row.get("vr"))),
        "organized": bool(row.get("organized")),
        "tags": list(row.get("tags") or []),
        "title": row.get("title") or "",
        "path": row.get("path") or "",
        "scene_id": row.get("scene_id"),
    }


def graded(row: dict) -> bool:
    """Worth backing up: any rating or O-count at all."""
    return bool((row.get("rating100") or 0) > 0 or (row.get("o_counter") or 0) > 0)


def write_backup(folder: str | Path, rows: list[dict], stamp: str | None = None,
                 keep: int = BACKUP_KEEP) -> Path:
    """Snapshot every graded row with a fingerprint → grades-backup-<stamp>.json
    (atomic), then prune to the newest `keep` files. An older one stays when it holds
    many more grades than any of those: it may be the last good one."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = stamp or time.strftime("%Y%m%d")
    scenes = {r["fingerprint"]: backup_entry(r) for r in rows
              if r.get("fingerprint") and graded(r)}
    path = folder / f"grades-backup-{stamp}.json"
    from . import atomic

    atomic.write_text(path, json.dumps({
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "count": len(scenes), "scenes": scenes,
    }, ensure_ascii=False, indent=1))
    kept = list_backups(folder)
    most = max((b["count"] for b in kept[:keep]), default=0)
    for old in kept[keep:]:
        if old["count"] > most * 1.25:               # far more grades than any since: Stash was emptied or rebuilt
            continue
        try:
            (folder / old["name"]).unlink()
        except OSError:
            pass
    return path


def list_backups(folder: str | Path) -> list[dict]:
    """Backups newest first: [{name, created, count, bytes}]."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    out = []
    for p in folder.iterdir():
        if not _BACKUP_RE.match(p.name):
            continue
        try:
            head = json.loads(p.read_text())
            out.append({"name": p.name, "created": head.get("created", ""),
                        "count": head.get("count", 0), "bytes": p.stat().st_size})
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda b: (b["created"], b["name"]), reverse=True)


def load_backup(folder: str | Path, name: str) -> dict:
    if not _BACKUP_RE.match(name or ""):
        raise ValueError(f"not a backup name: {name!r}")
    path = Path(folder) / name
    if not path.is_file():
        raise LookupError(f"backup not found: {name}")
    return json.loads(path.read_text())


def backup_diff(backup: dict, rows: list[dict]) -> dict:
    """What restoring `backup` would change. Rows are matched by fingerprint, so
    moved/rescanned files still line up. Returns
    {changes: [{scene_id, title, path, from:{…}, to:{…}}], missing, same}."""
    by_fp = {r["fingerprint"]: r for r in rows if r.get("fingerprint")}
    changes, missing, same = [], 0, 0
    for fp, want in (backup.get("scenes") or {}).items():
        row = by_fp.get(fp)
        if row is None:
            missing += 1
            continue
        cur_r = row.get("rating100") or None
        want_r = want.get("rating100") or None
        if cur_r == want_r and int(row.get("o_counter") or 0) == int(want.get("o_counter") or 0):
            same += 1
            continue
        changes.append({
            "scene_id": row["scene_id"], "fingerprint": fp,
            "title": row.get("title") or want.get("title") or "",
            "path": row.get("path") or "",
            "from": {"rating100": cur_r, "o_counter": int(row.get("o_counter") or 0),
                     "tier": row.get("tier")},
            "to": {"rating100": want_r, "o_counter": int(want.get("o_counter") or 0),
                   "tier": tier_of(want_r, want.get("o_counter"), vr=bool(row.get("vr")))},
        })
    return {"changes": changes, "missing": missing, "same": same}
