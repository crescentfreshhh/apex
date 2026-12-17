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
ALTS = 3                   # copies kept per scene, to fall back on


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

    @staticmethod
    def _as_4k(rel: dict, s: dict) -> dict | None:
        """A live, flat 2160p release as Peaks keeps it — else None."""
        title = rel.get("title") or ""
        info = pw.parse_release(title)
        if not rel.get("guid") or info["vr"] or info["height"] != WANT_HEIGHT or not pw.is_healthy(rel, s["min_seeders"]):
            return None
        return {"guid": rel["guid"], "indexer": rel.get("indexer"), "title": title, "size": rel.get("size"),
                "seeders": rel.get("seeders"), "leechers": rel.get("leechers"), "height": info["height"],
                "download_url": rel.get("downloadUrl"), "magnet_url": rel.get("magnetUrl")}

    @staticmethod
    def _keep_best(best: dict, sid: str, c: dict) -> None:
        """Up to ALTS copies per scene: best seeded first, one per indexer before a
        second from the same one (a grab falls back when an indexer is paused)."""
        have = [x for x in best.get(sid, []) if x["guid"] != c["guid"]] + [c]
        have.sort(key=lambda x: (-(x["seeders"] or 0), -(x["size"] or 0)))
        seen, first, rest = set(), [], []
        for x in have:
            (rest if x.get("indexer") in seen else first).append(x)
            seen.add(x.get("indexer"))
        best[sid] = (first + rest)[:ALTS]

    def run_perf_grab(self, pid: str, job=None, box=None, client=None, gap: float = SEARCH_GAP) -> dict:
        """Find her StashDB scenes you don't have and a live 4K copy of each:
        a few broad searches (her name; each studio + her name) matched to her
        scenes here, then one search per scene still without a copy."""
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
        best: dict[str, dict] = {}
        errs: dict[str, str] = {}
        stats = {"broad": 0, "per_scene": 0, "secs": 0.0}
        last = [0.0]

        def search(q: str) -> list[dict]:
            wait = gap - (time.monotonic() - last[0])      # 3 s between search starts, not after each
            if wait > 0 and last[0]:
                time.sleep(wait)
            last[0] = time.monotonic()
            got = client.search(q, s["categories"] or None)
            stats["secs"] += time.monotonic() - last[0]
            return got

        def absorb(rels, among) -> None:
            for rel in rels:
                c = self._as_4k(rel, s)
                for sc in among if c is not None else ():
                    if pw.matches_scene(c["title"], sc):
                        self._keep_best(best, sc["id"], c)
        items_of = lambda: [{**{k: sc.get(k) for k in ("id", "title", "date", "studio", "performers", "image", "url")},  # noqa: E731
                             "release": (best.get(sc["id"]) or [None])[0], "alts": (best.get(sc["id"]) or [])[1:],
                             **({"error": errs[sc["id"]]} if sc["id"] in errs else {})}
                            for sc in scenes]

        def save(partial: bool) -> None:
            items = items_of()
            self._pg_edit(lambda d: d.__setitem__(pid, {"at": time.time(), "name": name, "items": items,
                                                        "unlinked": False, "partial": partial}))
        # 1 — broad: her name, then each studio with her name (4K in the query)
        studios = sorted({sc["studio"] for sc in scenes if sc.get("studio")})
        broad = [f"{name} 2160p"] + [f"{st} {name} 2160p" for st in studios] if name else []
        total = len(broad) + len(scenes)
        for i, q in enumerate(broad):
            if job is not None and job.cancelled:
                break
            try:
                absorb(search(q), scenes)
            except Exception as exc:  # noqa: BLE001 — the per-scene pass still covers it
                log(f"search '{q}' failed: {exc}")
            stats["broad"] += 1
            if job is not None:
                job.progress = {"done": i + 1, "total": total, "who": name}
        save(True)
        log(f"{name}: {len(best)} found by {stats['broad']} broad search(es)")
        # 2 — per scene, only those still without a copy: the most specific query, the next only if nothing came back
        left = [sc for sc in scenes if sc["id"] not in best]
        done = len(broad) + (len(scenes) - len(left))
        for j, sc in enumerate(left):
            if job is not None and job.cancelled:
                break
            try:
                for q in pw.queries_for(sc):
                    rels = search(q)
                    stats["per_scene"] += 1
                    absorb(rels, [sc])
                    if rels:
                        break
            except Exception as exc:  # noqa: BLE001 — one search failing doesn't stop the rest
                errs[sc["id"]] = str(exc)[:200]
            done += 1
            if job is not None:
                job.progress = {"done": done, "total": total, "who": name}
            if (j + 1) % 10 == 0:
                save(True)                                     # the page shows (and can grab) what's found so far
        cancelled = job is not None and job.cancelled
        save(cancelled)
        n = stats["broad"] + stats["per_scene"]
        log(f"{name}: a live 4K copy for {len(best)} of {len(scenes)} · {stats['broad']} broad + "
            f"{stats['per_scene']} per-scene search(es), {stats['secs'] / max(1, n):.0f} s each on average"
            + (f" · {len(errs)} search error(s)" if errs else ""))
        return {"unlinked": False, "missing": len(scenes), "found": len(best), "errors": len(errs),
                "broad": stats["broad"], "per_scene": stats["per_scene"]}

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
        paused: set = set()                                   # indexers Prowlarr has switched off for now
        for i in want:
            it = by[i]
            rel, why = None, None
            for cand in [it["release"], *(it.get("alts") or [])]:
                if cand.get("indexer") in paused:
                    why = why or f"{cand.get('indexer') or 'the indexer'} is paused by Prowlarr"
                    continue
                try:
                    kind, payload = client.fetch_torrent(cand.get("download_url"), cand.get("magnet_url"))
                except Exception as exc:  # noqa: BLE001 — try the next copy
                    if getattr(exc, "status", None) == 429:
                        paused.add(cand.get("indexer"))
                    why = f"{cand.get('indexer') or 'indexer'}: {exc}"[:240]
                    continue
                rel = cand
                break
            if rel is None:
                failed.append({"id": i, "title": it.get("title"), "error": why or "no copy could be fetched"})
                continue
            try:
                qbt.add_torrent(data=payload if kind == "torrent" else None,
                                magnet=payload if kind == "magnet" else None, category=category)
            except Exception as exc:  # noqa: BLE001 — the rest still go
                failed.append({"id": i, "title": it.get("title"), "error": f"qBittorrent: {exc}"[:240]})
                continue
            self._note_grab_safe(kind, payload, "performer", category)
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
