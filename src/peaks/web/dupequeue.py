"""Duplicates in batches: decisions are queued, deletions run in the background.

"Keep this" (or "keep the recommended copy in every group") puts the decision
in a queue and returns at once; one worker — the single "library" job, so the
renamer still sees one scene at a time — resolves the queued groups in order
with `resolve_duplicate` (the group's highest tier is carried to the keeper
first, copies aren't rejects, everything is logged).

Each item waits UNDO_SECONDS before it starts, so a misclick can be undone. A
failed item is listed (Retry / Dismiss) and never stops the rest. The queue is
a file in the state dir: it survives a reload or a restart, and an item that
was mid-delete is simply run again (copies already gone are refused harmlessly
as "no longer in Stash").
"""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path

UNDO_SECONDS = 5.0
KEEP_FINISHED = 50


class DupeQueueMixin:
    # --- state -------------------------------------------------------------------

    def _dq_lock(self) -> threading.RLock:
        return self.__dict__.setdefault("_dq_lk", threading.RLock())

    def _dq_path(self) -> Path:
        return self._state_dir() / "dupe_queue.json"

    def _dq(self) -> dict:
        st = self.__dict__.get("_dq_mem")
        if st is None:
            from .. import atomic

            st = atomic.read_json(self._dq_path(), default={}, set_aside=True)
            st.setdefault("items", [])
            st.setdefault("paused", False)
            for it in st["items"]:                 # a restart mid-delete: run it again
                if it["status"] == "running":
                    it["status"] = "queued"
            self._dq_mem = st
        return st

    def _dq_save(self) -> None:
        p = self._dq_path()
        from .. import atomic

        atomic.write_json(p, self._dq())

    def _dq_open_ids(self) -> set[str]:
        """Scene ids in queued / running items (keepers and copies)."""
        return {s for it in self._dq()["items"] if it["status"] in ("queued", "running")
                for s in (it["keep"], *it["delete"]) if s}

    # --- the duplicates view --------------------------------------------------------

    def _dq_take_group(self, keep: str, delete: list[str]) -> dict | None:
        """Remove the group these scenes belong to from the cached view (it
        comes back on undo / clear)."""
        cached = self.cached_duplicates()
        if not cached:
            return None
        ids = {keep, *delete} - {None}
        for g in sorted(cached["groups"], key=lambda g: {r["scene_id"] for r in g["scenes"]} != ids):      # that very group, before one it overlaps
            if ids & {r["scene_id"] for r in g["scenes"]}:
                cached["groups"].remove(g)
                cached["reclaim"] = sum(x["reclaim"] for x in cached["groups"])
                return g
        return None

    def _dq_put_group(self, g: dict | None) -> None:
        cached = self.cached_duplicates()
        if not cached or not g:
            return
        if any({r["scene_id"] for r in x["scenes"]} == {r["scene_id"] for r in g["scenes"]}
               for x in cached["groups"]):
            return
        cached["groups"].append(g)
        cached["groups"].sort(key=lambda x: (x.get("kind") == "part", -x["reclaim"]))
        cached["reclaim"] = sum(x["reclaim"] for x in cached["groups"])

    def dupe_queue_hide(self, groups: list[dict]) -> list[dict]:
        """A fresh scan shouldn't show groups already waiting in the queue."""
        busy = self._dq_open_ids()
        return [g for g in groups if not busy & {r["scene_id"] for r in g["scenes"]}]

    # --- queue actions ----------------------------------------------------------------

    def dupe_queue_add(self, keep: str | None, delete: list[str], delete_file: bool = True,
                       now: float | None = None, vault_ok=()) -> dict:
        """Queue one group. `keep` None deletes every copy (a scene you rejected)."""
        keep = str(keep) if keep else None
        delete = [str(s) for s in dict.fromkeys(delete or []) if str(s) != keep]
        if not delete or (keep is None and len(delete) < 2):
            raise ValueError("nothing to delete")
        self.vault_guard(delete, vault_ok)
        with self._dq_lock():
            if self._dq_open_ids() & ({keep, *delete} - {None}):
                raise ValueError("these copies overlap a group that's already queued")
            g = self._dq_take_group(keep, delete)
            rows = {r["scene_id"]: r for r in (g or {}).get("scenes", [])}
            it = {"id": uuid.uuid4().hex[:10], "keep": keep, "delete": delete,
                  "delete_file": bool(delete_file), "status": "queued", "vault_ok": [str(s) for s in vault_ok or ()],
                  "queued_at": time.time() if now is None else now,
                  "not_before": (time.time() if now is None else now) + UNDO_SECONDS,
                  "title": (rows.get(keep or delete[0]) or {}).get("title") or f"Scene {keep or delete[0]}",
                  "bytes": sum(self._all_bytes(rows.get(s, {})) for s in delete),
                  "group": g, "part": (g or {}).get("kind") == "part"}
            self._dq()["items"].append(it)
            self._dq_save()
        return self._dq_public(it)

    def dupe_queue_add_recommended(self, delete_file: bool = True, only: set[str] | None = None) -> dict:
        """Queue the recommended keep for every group — or, with `only`, just the
        groups you were looking at (keys: their scene ids, sorted, comma-joined).
        A copy with several files attached is left for you to decide on its own, and so are
        cuts, clips and groups whose footage isn't checked."""
        cached = self.cached_duplicates() or {}
        from .library import VaultHeld

        added, skipped, several, vault = 0, 0, 0, 0
        for g in list(cached.get("groups") or []):
            if only is not None and ",".join(sorted(str(r["scene_id"]) for r in g["scenes"])) not in only:
                continue
            if g.get("kind") != "same":
                continue
            keep = g["keep"]                                   # None: you rejected it, every copy goes
            others = [r["scene_id"] for r in g["scenes"] if r["scene_id"] != keep]
            if delete_file and any(r.get("more_files") for r in g["scenes"] if r["scene_id"] != keep):
                several += 1
                continue
            try:
                self.dupe_queue_add(keep, others, delete_file=delete_file)
                added += 1
            except VaultHeld:                                   # one in the vault would go: yours to decide, on its own
                vault += 1
            except ValueError:
                skipped += 1
        return {"added": added, "skipped": skipped, "several_files": several, "vault": vault, **self.dupe_queue_status()}

    def _dq_find(self, item_id: str) -> dict:
        it = next((x for x in self._dq()["items"] if x["id"] == item_id), None)
        if it is None:
            raise LookupError("no such queued group")
        return it

    def dupe_queue_undo(self, item_id: str) -> dict:
        """Take back a group that hasn't started — it returns to the view."""
        with self._dq_lock():
            it = self._dq_find(item_id)
            if it["status"] != "queued":
                raise ValueError("already " + {"running": "deleting", "done": "done", "failed": "failed"}[it["status"]])
            self._dq()["items"].remove(it)
            self._dq_put_group(it.get("group"))
            self._dq_save()
        return self.dupe_queue_status()

    def dupe_queue_retry(self, item_id: str) -> dict:
        with self._dq_lock():
            it = self._dq_find(item_id)
            if it["status"] != "failed":
                raise ValueError("only a failed group can be retried")
            it.update(status="queued", error=None, not_before=0.0)
            self._dq_save()
        return self.dupe_queue_status()

    def dupe_queue_dismiss(self, item_id: str) -> dict:
        with self._dq_lock():
            it = self._dq_find(item_id)
            if it["status"] in ("queued", "running"):
                raise ValueError("still in the queue — use Undo")
            self._dq()["items"].remove(it)
            self._dq_save()
        return self.dupe_queue_status()

    def dupe_queue_clear(self) -> dict:
        """Drop everything that hasn't started; those groups come back."""
        with self._dq_lock():
            st = self._dq()
            for it in [x for x in st["items"] if x["status"] == "queued"]:
                st["items"].remove(it)
                self._dq_put_group(it.get("group"))
            self._dq_save()
        return self.dupe_queue_status()

    def dupe_queue_pause(self, paused: bool) -> dict:
        with self._dq_lock():
            self._dq()["paused"] = bool(paused)
            self._dq_save()
        return self.dupe_queue_status()

    def dupe_queue_pending(self) -> bool:
        st = self._dq()
        return not st["paused"] and any(it["status"] == "queued" for it in st["items"])

    # --- the worker ---------------------------------------------------------------------

    def drain_dupe_queue(self, job=None, sleep=time.sleep) -> dict:
        """Resolve queued groups in order until none are left (or Stop)."""
        done = failed = 0
        while True:
            if job is not None and job.cancelled:
                self.dupe_queue_pause(True)
                break
            with self._dq_lock():
                st = self._dq()
                if st["paused"]:
                    break
                queued = [it for it in st["items"] if it["status"] == "queued"]
                if not queued:
                    break
                it = queued[0]
                wait = it["not_before"] - time.time()
                if wait <= 0:
                    it.update(status="running", started_at=time.time())
                    self._dq_save()
            if wait > 0:                           # the undo window
                sleep(min(wait, 1.0))
                continue
            if job is not None:
                left = sum(1 for x in self._dq()["items"] if x["status"] == "queued")
                job.log(f"keeping {it['keep']} ({it['title']}), deleting {', '.join(it['delete'])} · {left} more queued"
                        if it["keep"] else f"deleting every copy of {it['title']} ({', '.join(it['delete'])}) · {left} more queued")
            try:
                if it["keep"]:
                    res = self.resolve_duplicate(job, it["keep"], it["delete"], confirm=True,
                                                 delete_file=it["delete_file"], vault_ok=it.get("vault_ok") or (), part=bool(it.get("part")))
                else:
                    res = self.delete_duplicate_group(job, it["delete"], confirm=True, delete_file=it["delete_file"])
                upd = {"status": "done", "result": {k: res.get(k) for k in (
                    "deleted", "freed_bytes", "carried_grade", "files_deleted", "refused")}}
                done += 1
            except Exception as exc:  # noqa: BLE001 — one group's trouble mustn't stop the rest
                upd = {"status": "failed", "error": str(exc)}
                failed += 1
                if job is not None:
                    job.log(f"  ! {it['title']}: {exc}")
            with self._dq_lock():
                it.update(finished_at=time.time(), **upd)
                if it["status"] == "done":
                    it.pop("group", None)
                fin = [x for x in self._dq()["items"] if x["status"] == "done"]
                for old in fin[:-KEEP_FINISHED]:
                    self._dq()["items"].remove(old)
                self._dq_save()
        return {"resolved": done, "failed": failed}

    # --- what the page shows ----------------------------------------------------------------

    @staticmethod
    def _dq_public(it: dict) -> dict:
        return {k: v for k, v in it.items() if k != "group"}

    def dupe_queue_status(self) -> dict:
        st = self._dq()
        items = st["items"]
        by = {s: [self._dq_public(x) for x in items if x["status"] == s]
              for s in ("queued", "running", "done", "failed")}
        return {"paused": st["paused"], **by,
                "freed": sum(int((x.get("result") or {}).get("freed_bytes") or 0) for x in by["done"]),
                "queued_bytes": sum(x["bytes"] for x in by["queued"] + by["running"])}
