"""Her missing scenes in 4K: from a performer's page, every StashDB scene of
hers you don't own, searched on Prowlarr, keeping one live 4K (2160p) flat copy
each — then "Grab all" adds the ones you leave ticked to your seedbox
qBittorrent, after you confirm the count and size.

Nothing downloads on its own: finding only searches; the only write is
add_torrent, on your confirmed click. Scenes without a live 4K copy are listed
as "no 4K yet" and never grabbed. Grabs are shared with Discover, so a scene
grabbed in either place isn't offered again.

State: <state>/perf_grab.json {pid: {at, name, items: [...], unlinked}}.
"""

from __future__ import annotations

import time
from pathlib import Path

from .. import atomic
from .. import prowlarr as pw

WANT_HEIGHT = 2160
SEARCH_GAP = 3.0           # seconds between Prowlarr searches (your indexers aren't hammered)
MAX_SCENES = 1000


class PerfGrabMixin:
    def _pg_path(self) -> Path:
        return self._state_dir() / "perf_grab.json"

    def _pg_load(self) -> dict:
        return atomic.read_json(self._pg_path(), default={}) or {}

    def _pg_edit(self, fn) -> None:
        import threading

        with self.__dict__.setdefault("_pg_lock", threading.Lock()):
            d = self._pg_load()
            fn(d)
            atomic.write_json(self._pg_path(), d)

    def _grabbed_box_ids(self) -> set[str]:
        return {k for k, v in self._disc_load()["decided"].items() if (v or {}).get("state") == "grabbed"}

    def _box_scenes_all(self, client, box_pid: str) -> list[dict]:
        out, page = [], 1
        while len(out) < MAX_SCENES:
            got = client.scenes(performer=box_pid, per_page=100, page=page)
            out += got
            if len(got) < 100:
                break
            page += 1
        return out

    def _best_4k(self, scene: dict, client, s: dict) -> dict | None:
        best, seen = None, set()
        for query in pw.queries_for(scene):
            for rel in client.search(query, s["categories"] or None):
                key = (rel.get("guid"), rel.get("indexerId"))
                if key in seen or not rel.get("guid"):
                    continue
                seen.add(key)
                title = rel.get("title") or ""
                info = pw.parse_release(title)
                if info["vr"] or info["height"] != WANT_HEIGHT or not pw.matches_scene(title, scene):
                    continue
                if not pw.is_healthy(rel, s["min_seeders"]):
                    continue
                c = {"guid": rel["guid"], "indexer": rel.get("indexer"), "title": title, "size": rel.get("size"),
                     "seeders": rel.get("seeders"), "leechers": rel.get("leechers"), "height": info["height"],
                     "download_url": rel.get("downloadUrl"), "magnet_url": rel.get("magnetUrl")}
                if best is None or (c["seeders"] or 0, c["size"] or 0) > (best["seeders"] or 0, best["size"] or 0):
                    best = c
        return best

    def run_perf_grab(self, pid: str, job=None, box=None, client=None, gap: float = SEARCH_GAP) -> dict:
        """Find her StashDB scenes you don't have and a live 4K copy of each."""
        pid = str(pid)
        log = job.log if job else (lambda *_: None)
        name = (self._perf_info(pid) or {}).get("name") or ""
        sb, b = box if box is not None else self._stashbox()
        local = self._disc_local(b["endpoint"])
        box_pid = local["performers"].get(pid)
        if not box_pid:
            self._pg_edit(lambda d: d.__setitem__(pid, {"at": time.time(), "name": name, "items": [], "unlinked": True}))
            log(f"{name or pid} isn't linked to {b.get('name') or 'StashDB'} in your Stash")
            return {"unlinked": True, "missing": 0, "found": 0}
        scenes = [sc for sc in self._box_scenes_all(sb, box_pid) if sc["id"] not in local["owned"]]
        log(f"{name}: {len(scenes)} scene(s) on {b.get('name') or 'StashDB'} you don't have")
        s = self.upgrade_settings(reveal=True)
        client = client or self._prowlarr()
        items, errors = [], 0
        for i, sc in enumerate(scenes):
            if job is not None and job.cancelled:
                break
            item = {k: sc.get(k) for k in ("id", "title", "date", "studio", "performers", "image", "url")}
            try:
                item["release"] = self._best_4k(sc, client, s)
            except Exception as exc:  # noqa: BLE001 — one search failing doesn't stop the rest
                item["release"], item["error"] = None, str(exc)[:200]
                errors += 1
            items.append(item)
            if job is not None:
                job.progress = {"done": i + 1, "total": len(scenes)}
            if gap and i + 1 < len(scenes):
                time.sleep(gap)
        found = sum(1 for x in items if x.get("release"))
        self._pg_edit(lambda d: d.__setitem__(pid, {"at": time.time(), "name": name, "items": items,
                                                    "unlinked": False, "partial": len(items) < len(scenes)}))
        log(f"{name}: a live 4K copy for {found} of {len(items)}" + (f" · {errors} search error(s)" if errors else ""))
        return {"unlinked": False, "missing": len(items), "found": found, "errors": errors}

    def perf_grab(self, pid: str) -> dict:
        """What the last Find turned up for her, with what's already grabbed marked."""
        e = self._pg_load().get(str(pid))
        if not e:
            return {"at": None, "items": [], "unlinked": False}
        grabbed = self._grabbed_box_ids()
        items = [{**x, "state": "grabbed" if x["id"] in grabbed else ("ready" if x.get("release") else "no4k")}
                 for x in e.get("items") or []]
        items.sort(key=lambda x: x.get("date") or "", reverse=True)              # newest first…
        items.sort(key=lambda x: {"ready": 0, "grabbed": 1, "no4k": 2}[x["state"]])  # …ready ones on top
        ready = [x for x in items if x["state"] == "ready"]
        return {"at": e.get("at"), "unlinked": bool(e.get("unlinked")), "partial": bool(e.get("partial")),
                "items": items, "ready": len(ready), "ready_bytes": sum(int(x["release"].get("size") or 0) for x in ready)}

    def perf_grab_go(self, pid: str, ids: list[str], client=None, qbt=None) -> dict:
        """Add the confirmed 4K copies to your seedbox qBittorrent — only ones Peaks
        found for her, not grabbed before."""
        pid = str(pid)
        e = self._pg_load().get(pid) or {}
        by = {x["id"]: x for x in e.get("items") or [] if x.get("release")}
        want = [str(i) for i in ids]
        unknown = [i for i in want if i not in by]
        if unknown:
            raise LookupError(f"{len(unknown)} of those aren't 4K copies Peaks found for her — Find again")
        done_before = self._grabbed_box_ids()
        want = [i for i in want if i not in done_before]
        if qbt is None:
            c = self.cfg.seedbox
            if not (c.qbt_url and c.qbt_user and c.qbt_password):
                raise ValueError("grabs go to your seedbox qBittorrent, which isn't set up "
                                 "(PEAKS_QBT_URL / _USER / _PASSWORD on the container)")
            qbt = self._sj_qbt()
        client = client or self._prowlarr()
        category = self._upg_category()
        grabbed, failed = [], []
        for i in want:
            it, rel = by[i], by[i]["release"]
            try:
                kind, payload = client.fetch_torrent(rel.get("download_url"), rel.get("magnet_url"))
                qbt.add_torrent(data=payload if kind == "torrent" else None,
                                magnet=payload if kind == "magnet" else None, category=category)
            except Exception as exc:  # noqa: BLE001 — the rest still go
                failed.append({"id": i, "title": it.get("title"), "error": str(exc)[:200]})
                continue
            now = time.time()
            rec = {**rel, "at": now, "category": category}

            def mark(d, i=i, rec=rec, now=now):             # shared with Discover: not offered again there
                d["decided"][i] = {"state": "grabbed", "at": now, "grabbed": rec, "via": "performer"}
            self._disc_edit(mark)
            grabbed.append(i)
        if grabbed:
            self._log_scene("performer-grab", {"title": e.get("name")},
                            detail=f"added {len(grabbed)} 4K torrent(s) of {e.get('name') or 'a performer'}'s scenes "
                                   f"to qBittorrent (category {category or 'none'})")
        return {"grabbed": len(grabbed), "failed": failed, "skipped": len(ids) - len(want), "category": category}
