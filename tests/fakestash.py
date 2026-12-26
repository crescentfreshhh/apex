"""A fake Stash for library-management tests. It keeps scene state (rating,
O-count, tags, organized, file facts) and records every mutation in `calls`,
so tests can assert the exact sequence of writes Peaks makes."""

from types import SimpleNamespace


def on_disk(stash, root):
    """The stand-in's scenes as real (empty, sparse) files under `root`, at the sizes it says."""
    def make(path, size):
        p = root / str(path).lstrip("/")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as fh:
            fh.truncate(int(size or 0))
        return str(p)
    for sid, v in stash.s.items():
        if v.get("files"):
            for f in v["files"]:
                f["path"] = make(f["path"], f["size"])
        else:
            v["path"] = make(v.get("path") or f"/data/{sid}.mp4", v.get("size"))
    return stash


class FakeStash:
    def __init__(self, scenes: dict, tags: dict | None = None):
        self.s = scenes              # sid -> {rating100, o_counter, tag_ids, organized, ...}
        for sid, v in self.s.items():
            v.setdefault("rating100", None)
            v.setdefault("o_counter", 0)
            v.setdefault("tag_ids", [])
            v.setdefault("organized", False)
            v.setdefault("fingerprint", f"fp{sid}")
        self.tags = dict(tags or {})  # tag id -> name
        self.markers: list[dict] = []  # {scene_id, seconds, marker_id} under the taste tag
        self.calls: list = []
        self.caps = {"scenesDestroy": True, "findDuplicateScenes": True,
                     "metadataScan": True, "metadataIdentify": True,
                     "metadataAutoTag": True, "findJob": True, "configuration": True,
                     "deleteFiles": True}

    # --- reads ---------------------------------------------------------------

    def iter_scenes(self, path_prefix=None):
        for sid in self.s:
            yield SimpleNamespace(id=sid)

    def iter_markers_by_tag(self, tag):
        # markers without a "tag" are the taste tag's (saved moments), as before
        for m in self.markers:
            if m.get("tag") == tag or (m.get("tag") is None and tag != "Peaks pick"):
                yield m

    def create_scene_marker(self, scene_id, seconds, primary_tag_id, title="", end_seconds=None):
        mid = str(5000 + len(self.markers) + len([c for c in self.calls if c[0] == "marker_create"]))
        tag = self.tags.get(str(primary_tag_id))
        self.markers.append({"marker_id": mid, "scene_id": str(scene_id), "seconds": seconds,
                             "end_seconds": end_seconds, "title": title, "tag": tag,
                             "created": __import__("time").time()})
        self.calls.append(("marker_create", str(scene_id), round(float(seconds), 2), title))
        return {"id": mid}

    # saved filters, tag sort names, bulk tag removal, recent markers (Peaks → stash-vr → HereSphere)
    def saved_scene_filters(self):
        return [{"id": fid, "name": f["name"]} for fid, f in getattr(self, "filters", {}).items()]

    def save_tag_filter(self, name, tag_id, tag_label, filter_id=None, sort="date", direction="DESC"):
        self.filters = getattr(self, "filters", {})
        fid = filter_id or str(700 + len(self.filters))
        self.filters[fid] = {"name": name, "tag_id": str(tag_id),
                             "object_filter": {"tags": {"modifier": "INCLUDES", "value": {
                                 "items": [{"id": str(tag_id), "label": tag_label}], "excluded": [], "depth": 0}}}}
        self.calls.append(("filter_save", name))
        return {"id": fid, "name": name}

    def destroy_saved_filter(self, filter_id):
        getattr(self, "filters", {}).pop(str(filter_id), None)
        self.calls.append(("filter_destroy", str(filter_id)))

    def set_tag_sort_name(self, tag_id, sort_name):
        self.sort_names = getattr(self, "sort_names", {})
        self.sort_names[str(tag_id)] = sort_name
        return True

    def remove_scene_tags(self, scene_ids, tag_ids):
        self.calls.append(("remove_tags", sorted(str(s) for s in scene_ids), [str(t) for t in tag_ids]))
        for sid in scene_ids:
            v = self.s[str(sid)]
            v["tag_ids"] = [t for t in v["tag_ids"] if str(t) not in {str(x) for x in tag_ids}]
        return len(scene_ids)

    def markers_created_since(self, tag_name, when):
        return [m for m in self.markers if (m.get("tag") == tag_name or m.get("tag") is None)
                and m.get("created", 0) > when]

    def destroy_scene_markers(self, marker_ids, chunk=100):
        gone = {str(m) for m in marker_ids}
        self.markers = [m for m in self.markers if str(m.get("marker_id")) not in gone]
        self.calls.append(("marker_destroy", sorted(gone)))
        return len(gone)

    def scene_details(self, ids):
        out = {}
        for i in ids:
            v = self.s.get(str(i))
            if v is None:
                continue
            out[str(i)] = {"path": f"/data/{i}.mp4", "title": f"Scene {i}",
                           "performers": ["Jane"], **v,
                           "tag_ids": list(v["tag_ids"]),
                           "tags": v.get("tags") or [self.tags[t] for t in v["tag_ids"]]}
        return out

    def capabilities(self):
        return dict(self.caps)

    # performers: set `self.performers` to [{id, name, aliases, has_image, …}]
    performers: list = []

    def iter_performers(self, page_size=500):
        for p in self.performers:
            yield {"aliases": [], "image": None, "has_image": False, "scene_count": 0,
                   "favorite": False, "rating100": None, "created_at": "", **p}

    def find_performers(self, name=None, limit=500):
        import re

        rx = re.compile(name[4:], re.I) if name and name.startswith("(?i)") else re.compile(name or "")
        return [{"id": str(p["id"]), "name": p.get("name", ""), "image": None, "scene_count": 0}
                for p in self.performers if rx.search(p.get("name", ""))][:limit]

    def create_performer(self, name):
        self.performers = list(self.performers)               # never the shared class list
        pid = str(1000 + len(self.performers))
        self.performers.append({"id": pid, "name": name})
        self.calls.append(("performer-create", name))
        return {"id": pid, "name": name}

    def performer_image(self, pid):
        p = next((x for x in self.performers if x["id"] == str(pid)), None)
        if not p or not p.get("has_image"):
            return None
        return _png(200, 300, (200, 60, 90)), "image/png"

    def scene_screenshot(self, sid):
        return (_png(320, 180, (40, 90, 160)), "image/png") if str(sid) in self.s else None

    def find_tag_by_name(self, name):
        for tid, n in self.tags.items():
            if n.lower() == name.lower():
                return SimpleNamespace(id=tid, name=n)
        return None

    def find_or_create_tag(self, name):
        t = self.find_tag_by_name(name)
        if t:
            return t
        tid = str(900 + len(self.tags))
        self.tags[tid] = name
        self.calls.append(("tag_create", name))
        return SimpleNamespace(id=tid, name=name)

    def stream_url(self, sid, start=None):
        return f"http://stash/{sid}?t={start}"

    # --- writes --------------------------------------------------------------

    def update_scene(self, scene_id, clear=(), **fields):
        rec = {k: v for k, v in fields.items() if v is not None}
        if clear:
            rec["clear"] = tuple(clear)
        self.calls.append(("update", scene_id, rec))
        v = self.s[scene_id]
        if "rating100" in clear:
            v["rating100"] = None
        for k in ("rating100", "organized"):
            if fields.get(k) is not None:
                v[k] = fields[k]
        if fields.get("tag_ids") is not None:
            v["tag_ids"] = [str(t) for t in fields["tag_ids"]]
        if fields.get("performer_ids") is not None:          # names from `self.performers`
            names = {str(p["id"]): p.get("name", "") for p in self.performers}
            v["performers_detail"] = [{"id": str(i), "name": names.get(str(i), f"P{i}")}
                                      for i in fields["performer_ids"]]
            v["performers"] = [p["name"] for p in v["performers_detail"]]
        return {}

    def add_scene_tags(self, scene_ids, tag_ids):
        """bulkSceneUpdate in ADD mode: appended, the rest untouched."""
        self.calls.append(("add_tags", sorted(str(s) for s in scene_ids), [str(t) for t in tag_ids]))
        for sid in scene_ids:
            v = self.s[str(sid)]
            v["tag_ids"] = list(v["tag_ids"]) + [str(t) for t in tag_ids if str(t) not in v["tag_ids"]]
        return len(scene_ids)

    no_o_batch = False            # an older Stash: sceneAddO / sceneDeleteO without `times`

    def scene_add_o(self, sid, n=1):
        if n > 1:
            if self.no_o_batch:
                raise RuntimeError("GraphQL error: Unknown argument \"times\"")
            self.calls.append(("add_o", sid, n))
        else:
            self.calls.append(("add_o", sid))
        self.s[sid]["o_counter"] += n
        return self.s[sid]["o_counter"]

    def scene_o_dates(self, sid):
        self.calls.append(("o_dates", sid))
        return [f"2024-01-01T00:00:{i:02d}Z" for i in range(self.s[sid]["o_counter"])]

    def scene_delete_o(self, sid, times=None):
        if times:
            if self.no_o_batch:
                raise RuntimeError("GraphQL error: Unknown argument \"times\"")
            self.calls.append(("del_o", sid, tuple(times)))
            self.s[sid]["o_counter"] -= len(times)
        else:
            self.calls.append(("del_o", sid))
            self.s[sid]["o_counter"] -= 1
        return self.s[sid]["o_counter"]

    def scene_reset_o(self, sid):
        self.calls.append(("reset_o", sid))
        self.s[sid]["o_counter"] = 0
        return 0

    def destroy_scenes(self, scene_ids, delete_file=True, delete_generated=True):
        self.calls.append(("destroy", tuple(scene_ids), delete_file, delete_generated))
        for sid in scene_ids:
            self.s.pop(str(sid), None)
        return len(scene_ids)

    # same-file copies: a scene's `files` = [{id, path, size, oshash?, md5?,
    # mod_time?}]; files[0] is primary. Scenes with 2+ files are listed.

    def multi_file_scenes(self, page_size=200):
        out = []
        for sid, v in self.s.items():
            fs = v.get("files") or []
            if len(fs) < 2:
                continue
            out.append({"id": sid, "title": v.get("title") or f"Scene {sid}",
                        "rating100": v["rating100"], "o_counter": v["o_counter"],
                        "files": [{"id": f["id"], "path": f["path"],
                                   "basename": f["path"].rsplit("/", 1)[-1], "size": f["size"],
                                   "mod_time": f.get("mod_time", ""),
                                   "fingerprints": {k: f[k] for k in ("oshash", "md5") if f.get(k)}}
                                  for f in fs]})
        return out

    def set_primary_file(self, scene_id, file_id):
        self.calls.append(("primary", str(scene_id), str(file_id)))
        fs = self.s[str(scene_id)]["files"]
        f = next(x for x in fs if x["id"] == str(file_id))
        fs.remove(f)
        fs.insert(0, f)

    def delete_files(self, file_ids):
        self.calls.append(("delete_files", tuple(file_ids)))
        ids = {str(i) for i in file_ids}
        for v in self.s.values():
            if v.get("files"):
                v["files"] = [f for f in v["files"] if f["id"] not in ids]
        return True

    def duplicate_groups(self, distance=0, duration_diff=-1.0):
        self.calls.append(("dupes", distance, duration_diff))
        return [[s for s in g if s in self.s] for g in getattr(self, "dupes", [])
                if len([s for s in g if s in self.s]) > 1]

    # --- tasks / jobs (ingest) -------------------------------------------------
    # `arriving` scenes appear when a scan runs; each started task is a job
    # that reports RUNNING once, then `job_outcome.get(kind, "FINISHED")`.

    def all_scene_ids(self):
        return set(self.s)

    # scenes changed "in Stash" (by a test) after a time: set `self.updated = {sid: epoch}`
    def scene_ids_updated_since(self, when):
        return {sid for sid, t in (getattr(self, "updated", None) or {}).items() if t > when}

    def config_defaults(self):
        return getattr(self, "defaults", {"scan": None, "identify": None, "autoTag": None})

    def fit_input(self, value, type_name):
        return {k: v for k, v in (value or {}).items() if v is not None}

    def input_has(self, type_name, field):
        return (type_name, field) not in getattr(self, "no_fields", set())

    def library_paths(self):
        return list(getattr(self, "libraries", ["/data"]))

    def _task(self, kind, inp):
        self.calls.append((kind, inp))
        jobs = self.__dict__.setdefault("jobs", {})
        jid = str(len(jobs) + 1)
        jobs[jid] = {"kind": kind, "polls": 0}
        if kind == "scan":
            for sid, v in getattr(self, "arriving", {}).items():
                self.s[sid] = {"rating100": None, "o_counter": 0, "tag_ids": [],
                               "organized": False, "fingerprint": f"fp{sid}", **v}
        return jid

    def metadata_scan(self, inp):
        return self._task("scan", inp)

    def metadata_identify(self, inp):
        return self._task("identify", inp)

    def metadata_auto_tag(self, inp):
        return self._task("auto_tag", inp)

    def find_job(self, jid):
        j = self.jobs[jid]
        j["polls"] += 1
        if j["polls"] == 1:
            return {"id": jid, "status": "RUNNING", "progress": 0.5}
        return {"id": jid, "status": getattr(self, "job_outcome", {}).get(j["kind"], "FINISHED"),
                "progress": 1.0, "error": "boom"}

    def stop_job(self, jid):
        self.calls.append(("stop", jid))


def _png(w, h, rgb):
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (w, h), rgb).save(buf, format="PNG")
    return buf.getvalue()
