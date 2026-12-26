"""Minimal Stash GraphQL client.

Step 1 scope:
  - connection / version check
  - count + iterate scenes (paginated) with their files and existing markers
  - helper to find-or-create a tag and create a scene marker (used in step 3)

Auth: Stash uses an `ApiKey` request header. If your server has no
authentication configured, leave the key empty.
"""

from __future__ import annotations

import re
import time
from typing import Any, Iterator

import requests

from .models import Scene, Tag


class StashError(RuntimeError):
    """Raised when Stash returns a GraphQL error or an unexpected response."""


class StashUnsure(StashError):
    """No answer to a change that mustn't be asked for twice: it may have happened."""


# changes that would happen twice, or fail the second time, if they were sent again
_ONCE = re.compile(r"\b(sceneAddO|sceneDeleteO|sceneMarkerCreate|sceneMarkersDestroy|scenesDestroy|deleteFiles|"
                   r"tagCreate|performerCreate|metadata\w+)\s*\(")


def _never_sent(exc: Exception) -> bool:
    """Stash was never reached (no connection made), so nothing can have happened."""
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return True
    text = repr(exc)
    return isinstance(exc, requests.ConnectionError) and ("NewConnectionError" in text or "NameResolutionError" in text)


MIGRATE_MSG = ("Stash needs its database upgraded after an update — open Stash's own website and press "
               "Migrate (it offers a backup first). Peaks works again as soon as it's done.")
# when Stash last refused with "schema version … does not match" (None once it answers normally again)
MIGRATION: dict = {"at": None, "detail": None}


class StashNeedsMigration(StashError):
    """Stash was updated but its database wasn't: it refuses nearly everything until Migrate is pressed."""

    def __init__(self, detail: str):
        super().__init__(MIGRATE_MSG)
        self.detail = detail


def _schema_mismatch(errors) -> str | None:
    import re as _re

    m = _re.search(r"database schema version \d+ does not match required schema version \d+", str(errors))
    return m.group(0) if m else None


# --- GraphQL documents -------------------------------------------------------

_VERSION_QUERY = """
query Version {
  version { version build_time hash }
}
"""

# A page of scenes with the fields we care about for sampling + marker reads.
_FIND_SCENES_QUERY = """
query FindScenes($filter: FindFilterType) {
  findScenes(filter: $filter) {
    count
    scenes {
      id
      title
      files {
        path
        duration
        width
        height
        frame_rate
        video_codec
        size
        fingerprints { type value }
      }
      scene_markers {
        id
        seconds
        end_seconds
        title
        primary_tag { id name }
      }
    }
  }
}
"""

_FIND_SCENE_MARKERS_QUERY = """
query FindSceneMarkers($filter: FindFilterType, $marker_filter: SceneMarkerFilterType) {
  findSceneMarkers(filter: $filter, scene_marker_filter: $marker_filter) {
    count
    scene_markers {
      id
      seconds
      end_seconds
      title
      scene { id }
      primary_tag { id name }
    }
  }
}
"""

_SCENE_MARKERS_FOR_SCENE_QUERY = """
query SceneMarkersForScene($id: ID!) {
  findScene(id: $id) {
    scene_markers {
      id
      seconds
      end_seconds
      primary_tag { name }
    }
  }
}
"""

_SCENE_DETAILS_QUERY = """
query SceneDetails($ids: [ID!]) {
  findScenes(ids: $ids, filter: {per_page: -1}) {
    scenes {
      id
      title
      date
      details
      rating100
      o_counter
      organized
      created_at
      studio { name }
      performers { id name gender }
      tags { id name }
      files {
        path duration width height bit_rate frame_rate video_codec size
        fingerprints { type value }
      }
      paths { screenshot preview }
    }
  }
}
"""

_SCHEMA_FIELDS_QUERY = """
query SchemaFields {
  query: __type(name: "Query") { fields { name } }
  mutation: __type(name: "Mutation") { fields { name } }
}
"""

_DUPLICATES_QUERY = """
query Dupes($distance: Int, $duration_diff: Float) {
  findDuplicateScenes(distance: $distance, duration_diff: $duration_diff) { id }
}
"""

_DUPLICATES_QUERY_OLD = """
query Dupes($distance: Int) {
  findDuplicateScenes(distance: $distance) { id }
}
"""

_TYPE_QUERY = """
query TypeInfo($name: String!) {
  __type(name: $name) {
    kind name
    fields { name type { ...T } }
    inputFields { name type { ...T } }
  }
}
fragment T on __Type { kind name ofType { kind name ofType { kind name ofType { kind name } } } }
"""

_ALL_SCENE_IDS_QUERY = """
query AllSceneIds { findScenes(filter: {per_page: -1}) { scenes { id } } }
"""

_SCENES_UPDATED_SINCE_QUERY = """
query ScenesUpdatedSince($f: SceneFilterType) {
  findScenes(scene_filter: $f, filter: {per_page: -1}) { scenes { id } }
}
"""

_FIND_SAVED_SCENE_FILTERS = """
query FindSavedSceneFilters { findSavedFilters(mode: SCENES) { id name } }
"""

_SAVE_FILTER = """
mutation SaveFilter($input: SaveFilterInput!) { saveFilter(input: $input) { id name } }
"""

_DESTROY_SAVED_FILTER = """
mutation DestroySavedFilter($input: DestroyFilterInput!) { destroySavedFilter(input: $input) }
"""

_TAG_UPDATE = """
mutation TagUpdate($input: TagUpdateInput!) { tagUpdate(input: $input) { id } }
"""

_SCENES_EXIST_QUERY = """
query ScenesExist($ids: [ID!]) {
  findScenes(ids: $ids, filter: {per_page: -1}) {
    scenes { id }
  }
}
"""

_SCENES_BY_PERFORMER_QUERY = """
query ScenesByPerformer($pid: ID!, $per_page: Int!) {
  findScenes(
    filter: {per_page: $per_page}
    scene_filter: {performers: {value: [$pid], modifier: INCLUDES}}
  ) {
    scenes { id }
  }
}
"""

_FIND_PERFORMERS_QUERY = """
query FindPerformers($filter: FindFilterType, $performer_filter: PerformerFilterType) {
  findPerformers(filter: $filter, performer_filter: $performer_filter) {
    performers { id name image_path scene_count }
  }
}
"""

# every performer, for the Performers directory — richer fields first, and a
# fallback for older Stash versions that lack some of them
_ALL_PERFORMERS_QUERY = """
query AllPerformers($filter: FindFilterType) {
  findPerformers(filter: $filter) {
    count
    performers { id name alias_list image_path scene_count favorite rating100 created_at }
  }
}
"""
_ALL_PERFORMERS_QUERY_OLD = """
query AllPerformers($filter: FindFilterType) {
  findPerformers(filter: $filter) {
    count
    performers { id name image_path scene_count }
  }
}
"""

_FIND_TAGS_QUERY = """
query FindTags($filter: FindFilterType, $tag_filter: TagFilterType) {
  findTags(filter: $filter, tag_filter: $tag_filter) {
    tags { id name }
  }
}
"""

_TAG_CREATE = """
mutation TagCreate($input: TagCreateInput!) {
  tagCreate(input: $input) { id name }
}
"""

_PERFORMER_CREATE = """
mutation PerformerCreate($input: PerformerCreateInput!) {
  performerCreate(input: $input) { id name }
}
"""

_SCENE_MARKER_CREATE = """
mutation SceneMarkerCreate($input: SceneMarkerCreateInput!) {
  sceneMarkerCreate(input: $input) { id seconds end_seconds title }
}
"""

_SCENE_UPDATE = """
mutation SceneUpdate($input: SceneUpdateInput!) {
  sceneUpdate(input: $input) {
    id rating100 organized o_counter title date details
  }
}
"""

_SCENE_ADD_O = "mutation AddO($id: ID!) { sceneAddO(id: $id) { count } }"
_SCENE_DELETE_O = "mutation DelO($id: ID!) { sceneDeleteO(id: $id) { count } }"
# several at once: one write instead of one per O (Stash 0.25+: O history with dates)
_SCENE_ADD_OS = "mutation AddOs($id: ID!, $times: [Timestamp!]) { sceneAddO(id: $id, times: $times) { count } }"
_SCENE_DELETE_OS = "mutation DelOs($id: ID!, $times: [Timestamp!]) { sceneDeleteO(id: $id, times: $times) { count } }"
_SCENE_O_DATES = "query ODates($id: ID!) { findScene(id: $id) { o_history } }"
_SCENE_RESET_O = "mutation ResetO($id: ID!) { sceneResetO(id: $id) }"

_SCENE_MARKERS_DESTROY = """
mutation SceneMarkersDestroy($ids: [ID!]!) {
  sceneMarkersDestroy(ids: $ids)
}
"""

_SCENES_DESTROY = """
mutation ScenesDestroy($input: ScenesDestroyInput!) {
  scenesDestroy(input: $input)
}
"""

# scenes with more than one file attached ("File count > 1" in Stash)
_MULTI_FILE_FIELDS = """
    count
    scenes {
      id title rating100 o_counter
      files { id path basename size mod_time fingerprints { type value } }
    }
"""
_MULTI_FILE_SCENES = """
query MultiFile($filter: FindFilterType, $scene_filter: SceneFilterType) {
  findScenes(filter: $filter, scene_filter: $scene_filter) {""" + _MULTI_FILE_FIELDS + """  }
}
"""
_ALL_SCENES_FILES = """
query AllFiles($filter: FindFilterType) {
  findScenes(filter: $filter) {""" + _MULTI_FILE_FIELDS + """  }
}
"""
_DELETE_FILES = "mutation DeleteFiles($ids: [ID!]!) { deleteFiles(ids: $ids) }"
_SET_PRIMARY = """
mutation SetPrimary($input: SceneUpdateInput!) { sceneUpdate(input: $input) { id } }
"""

_BULK_SCENE_UPDATE = """
mutation BulkSceneUpdate($input: BulkSceneUpdateInput!) {
  bulkSceneUpdate(input: $input) { id }
}
"""


def _is_not_found(exc: Exception) -> bool:
    """Stash's error when an id in findScenes(ids:) no longer exists."""
    return "not found" in str(exc).lower()


class StashClient:
    # transient network errors are retried with these sleeps between attempts;
    # a multi-hour embed run pages the scene list lazily and shouldn't die at
    # hour five because one request hit a blip. GraphQL/HTTP errors (bad auth,
    # bad query) are NOT retried — those won't fix themselves.
    RETRY_SLEEPS: tuple[float, ...] = (1.0, 4.0, 10.0)

    def __init__(self, url: str, api_key: str = "", timeout: int = 30):
        self.base_url = url.rstrip("/")
        self.graphql_url = f"{self.base_url}/graphql"
        self.timeout = timeout
        self.session = requests.Session()
        if api_key:
            self.session.headers["ApiKey"] = api_key

    # --- core ----------------------------------------------------------------

    def execute(self, query: str, variables: dict | None = None) -> dict[str, Any]:
        from . import stashtiming

        with stashtiming.timed():
            return self._execute(query, variables)

    def _execute(self, query: str, variables: dict | None = None) -> dict[str, Any]:
        for attempt, sleep in enumerate((*self.RETRY_SLEEPS, None)):
            try:
                resp = self.session.post(
                    self.graphql_url,
                    json={"query": query, "variables": variables or {}},
                    timeout=self.timeout,
                )
                break
            except requests.RequestException as exc:
                if query.lstrip().startswith("mutation") and _ONCE.search(query) and not _never_sent(exc):
                    raise StashUnsure(f"Stash at {self.graphql_url} didn't answer, so this may or may not have "
                                      f"happened: {exc}") from exc
                if sleep is None:
                    raise StashError(
                        f"Could not reach Stash at {self.graphql_url} "
                        f"(after {attempt + 1} attempts): {exc}"
                    ) from exc
                time.sleep(sleep)

        if resp.status_code != 200:
            mism = _schema_mismatch(resp.text[:2000])
            if mism:
                MIGRATION.update(at=time.time(), detail=mism)
                raise StashNeedsMigration(mism)
            raise StashError(
                f"Stash returned HTTP {resp.status_code}: {resp.text[:500]}"
            )
        payload = resp.json()
        if payload.get("errors"):
            mism = _schema_mismatch(payload["errors"])
            if mism:
                MIGRATION.update(at=time.time(), detail=mism)
                raise StashNeedsMigration(mism)
            raise StashError(f"GraphQL error: {payload['errors']}")
        if MIGRATION["at"] is not None:
            MIGRATION.update(at=None, detail=None)         # migrated: back to normal
        return payload["data"]

    # --- reads ---------------------------------------------------------------

    def version(self) -> dict:
        return self.execute(_VERSION_QUERY)["version"]

    def scene_count(self) -> int:
        data = self.execute(
            _FIND_SCENES_QUERY,
            {"filter": {"per_page": 0}},
        )
        return data["findScenes"]["count"]

    @staticmethod
    def _under_path(scene: Scene, prefix: str) -> bool:
        """True if the scene's file is inside `prefix` (folder, incl. subdirs).
        Client-side so it works regardless of Stash's filter schema."""
        if not prefix:
            return True
        p = scene.path
        if not p:
            return False
        base = prefix.rstrip("/")
        return p == base or p.startswith(base + "/")

    def iter_scenes(
        self, page_size: int = 100, path_prefix: str = ""
    ) -> Iterator[Scene]:
        """Yield every scene, transparently paginating. When `path_prefix` is
        set, only scenes whose file lives under that folder are yielded."""
        page = 1
        seen = 0
        while True:
            data = self.execute(
                _FIND_SCENES_QUERY,
                {
                    "filter": {
                        "per_page": page_size,
                        "page": page,
                        "sort": "id",
                        "direction": "ASC",
                    }
                },
            )
            result = data["findScenes"]
            scenes = result["scenes"]
            for s in scenes:
                scene = Scene.from_dict(s)
                if self._under_path(scene, path_prefix):
                    yield scene
            seen += len(scenes)
            if not scenes or seen >= result["count"]:
                break
            page += 1

    # --- scene writes (two-way sync with Stash) -----------------------------

    _EDITABLE = ("rating100", "organized", "title", "date", "details", "performer_ids")

    def update_scene(self, scene_id: str, clear: tuple = (),
                     tag_ids: list[str] | None = None, **fields) -> dict:
        """Update editable scene fields in Stash (only the ones passed; `None`
        values are skipped). Fields named in `clear` are explicitly set to null —
        e.g. undoing a grade on a scene that was unrated. `tag_ids` REPLACES the
        scene's whole tag list (pass the complete list). Everything goes in one
        sceneUpdate, so a Stash plugin hooked on scene updates fires once and
        sees the final state. Returns the updated scene dict."""
        inp: dict = {"id": str(scene_id)}
        for k in self._EDITABLE:
            if k in fields and fields[k] is not None:
                inp[k] = fields[k]
        if tag_ids is not None:
            inp["tag_ids"] = [str(t) for t in tag_ids]
        for k in clear:
            if k in self._EDITABLE:
                inp[k] = None
        data = self.execute(_SCENE_UPDATE, {"input": inp})
        return data["sceneUpdate"]

    def scene_add_o(self, scene_id: str, n: int = 1) -> int:
        """Record `n` O's (one call: each its own time, a second apart); returns the new count."""
        if n <= 1:
            return self.execute(_SCENE_ADD_O, {"id": str(scene_id)})["sceneAddO"]["count"]
        import datetime as _dt

        now = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0)
        times = [(now - _dt.timedelta(seconds=n - 1 - i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(n)]
        return self.execute(_SCENE_ADD_OS, {"id": str(scene_id), "times": times})["sceneAddO"]["count"]

    def scene_delete_o(self, scene_id: str, times: list[str] | None = None) -> int:
        """Remove the most recent O — or, with `times`, exactly those (one call); returns the new count."""
        if not times:
            return self.execute(_SCENE_DELETE_O, {"id": str(scene_id)})["sceneDeleteO"]["count"]
        return self.execute(_SCENE_DELETE_OS, {"id": str(scene_id), "times": list(times)})["sceneDeleteO"]["count"]

    def scene_o_dates(self, scene_id: str) -> list[str]:
        """The scene's O dates, as Stash keeps them."""
        return list(((self.execute(_SCENE_O_DATES, {"id": str(scene_id)}) or {}).get("findScene") or {})
                    .get("o_history") or [])

    def scene_reset_o(self, scene_id: str) -> int:
        return int(self.execute(_SCENE_RESET_O, {"id": str(scene_id)})["sceneResetO"])

    def scene_details(self, ids: list[str]) -> dict[str, dict]:
        """Fetch display metadata for scene ids → {id: {title, performers,
        studio, date, tags, rating, cover, duration}}. Empty ids → {}."""
        ids = [str(i) for i in ids if i]
        if not ids:
            return {}
        # Fetch in batches: one findScenes over the whole (possibly multi-thousand)
        # embedded library can exceed the request timeout and fail intermittently —
        # which surfaced as the flaky "No performers found". Chunking keeps each
        # request small and fast. Merged transparently by scene id.
        BATCH = 400
        scenes: list[dict] = []
        alive: set[str] | None = None
        for i in range(0, len(ids), BATCH):
            batch = ids[i : i + BATCH]
            try:
                data = self.execute(_SCENE_DETAILS_QUERY, {"ids": batch})
            except StashError as exc:      # one deleted id fails the batch: drop the dead, retry
                if not _is_not_found(exc):
                    raise
                if alive is None:
                    alive = self.all_scene_ids()
                batch = [x for x in batch if x in alive]
                if not batch:
                    continue
                data = self.execute(_SCENE_DETAILS_QUERY, {"ids": batch})
            scenes.extend(data["findScenes"]["scenes"])
        from .models import SceneFile

        out: dict[str, dict] = {}
        for s in scenes:
            files = s.get("files") or []
            f0 = files[0] if files else {}
            paths = s.get("paths") or {}
            sf = SceneFile.from_dict(f0) if f0 else None
            tags = s.get("tags") or []
            out[str(s["id"])] = {
                "title": s.get("title") or "",
                "date": s.get("date") or "",
                "details": s.get("details") or "",
                "rating100": s.get("rating100"),
                "o_counter": s.get("o_counter") or 0,
                "organized": bool(s.get("organized")),
                "studio": (s.get("studio") or {}).get("name") or "",
                "performers": [p.get("name", "") for p in (s.get("performers") or [])],
                "performers_detail": [
                    {"id": p.get("id"), "name": p.get("name", "")}
                    for p in (s.get("performers") or [])
                ],
                "tags": [t.get("name", "") for t in tags],
                "tag_ids": [str(t["id"]) for t in tags if t.get("id") is not None],
                "created_at": s.get("created_at") or "",
                # same rule as the embedding cache key (pipeline.scene_key)
                "fingerprint": sf.fingerprint() if sf else None,
                "phash": sf.fingerprints.get("phash") if sf else None,
                "duration": f0.get("duration"),
                "width": f0.get("width"),
                "height": f0.get("height"),
                "bit_rate": f0.get("bit_rate"),
                "frame_rate": f0.get("frame_rate"),
                "video_codec": f0.get("video_codec") or "",
                "size": f0.get("size"),
                "path": f0.get("path"),
                **({"more_files": [{"path": f.get("path") or "", "size": f.get("size")} for f in files[1:]]} if len(files) > 1 else {}),
                "cover": paths.get("screenshot"),
            }
        return out

    def capabilities(self) -> dict[str, bool]:
        """Which optional Stash operations this server's schema offers, by
        introspection (older/newer Stash versions rename or lack some). Peaks
        hides a feature whose operation is missing rather than failing mid-way."""
        data = self.execute(_SCHEMA_FIELDS_QUERY)
        have = {f["name"] for part in ("query", "mutation")
                for f in ((data.get(part) or {}).get("fields") or [])}
        return {name: name in have for name in self.CAPABILITY_FIELDS}

    CAPABILITY_FIELDS = (
        "scenesDestroy", "findDuplicateScenes", "metadataScan", "deleteFiles",
        "metadataIdentify", "metadataAutoTag", "findJob", "configuration",
    )

    # Stash's own duplicate-checker accuracy presets (phash hamming distance)
    DUPLICATE_ACCURACY = {"exact": 0, "high": 4, "medium": 8, "low": 10}

    def duplicate_groups(self, distance: int = 0, duration_diff: float = -1.0) -> list[list[str]]:
        """Groups of scene ids Stash considers duplicates by perceptual hash
        (its Duplicate Checker). `duration_diff` −1 = any duration; older Stash
        versions without that argument are asked without it."""
        try:
            data = self.execute(_DUPLICATES_QUERY, {"distance": int(distance),
                                                    "duration_diff": float(duration_diff)})
        except StashError as exc:
            if "duration_diff" not in str(exc):
                raise
            data = self.execute(_DUPLICATES_QUERY_OLD, {"distance": int(distance)})
        return [[str(s["id"]) for s in group] for group in data["findDuplicateScenes"] if len(group) > 1]

    # --- Stash tasks (scan / identify / auto tag), driven with the user's saved
    # task defaults. Stash's option types grow between versions, so queries and
    # inputs are built from schema introspection instead of hard-coded fields.

    def _type(self, name: str) -> dict | None:
        cache = self.__dict__.setdefault("_type_cache", {})
        if name not in cache:
            cache[name] = self.execute(_TYPE_QUERY, {"name": name}).get("__type")
        return cache[name]

    @staticmethod
    def _named(t: dict) -> dict:
        while t.get("ofType"):
            t = t["ofType"]
        return t

    def _selection(self, type_name: str, depth: int = 4) -> str:
        """Every scalar/enum field of an object type, nested objects included."""
        info = self._type(type_name) or {}
        parts = []
        for f in info.get("fields") or []:
            t = self._named(f["type"])
            if t["kind"] in ("SCALAR", "ENUM"):
                parts.append(f["name"])
            elif t["kind"] == "OBJECT" and depth > 0:
                sub = self._selection(t["name"], depth - 1)
                if sub:
                    parts.append(f"{f['name']} {{ {sub} }}")
        return " ".join(parts)

    def fit_input(self, value, type_name: str):
        """Reshape an output object (e.g. saved task defaults) into the input
        type a mutation takes: keep only the input's fields, drop nulls,
        recurse into nested inputs."""
        info = self._type(type_name) or {}
        fields = {f["name"]: self._named(f["type"]) for f in info.get("inputFields") or []}

        def fit(v, t):
            if v is None:
                return None
            if isinstance(v, list):
                return [x for x in (fit(i, t) for i in v) if x is not None]
            if t["kind"] == "INPUT_OBJECT" and isinstance(v, dict):
                return self.fit_input(v, t["name"])
            return v

        out = {}
        for k, v in (value or {}).items():
            if k in fields and v is not None:
                fv = fit(v, fields[k])
                if fv is not None:
                    out[k] = fv
        return out

    def input_has(self, type_name: str, field: str) -> bool:
        info = self._type(type_name) or {}
        return any(f["name"] == field for f in info.get("inputFields") or [])

    def library_paths(self) -> list[str]:
        """The folders Stash's library covers (Settings → Library)."""
        data = self.execute("query { configuration { general { stashes { path } } } }")
        return [s["path"] for s in (data["configuration"]["general"].get("stashes") or []) if s.get("path")]

    def config_defaults(self) -> dict:
        """The saved task defaults from Stash's Tasks page: {scan, identify,
        autoTag} (None where not saved / not supported by this Stash)."""
        info = self._type("ConfigDefaultSettingsResult") or {}
        wanted = {f["name"]: self._named(f["type"]) for f in info.get("fields") or []
                  if f["name"] in ("scan", "identify", "autoTag")}
        parts = [f"{k} {{ {self._selection(t['name'])} }}" for k, t in wanted.items()
                 if t["kind"] == "OBJECT"]
        if not parts:
            return {"scan": None, "identify": None, "autoTag": None}
        data = self.execute("query Defaults { configuration { defaults { %s } } }" % " ".join(parts))
        d = (data.get("configuration") or {}).get("defaults") or {}
        return {k: d.get(k) for k in ("scan", "identify", "autoTag")}

    def _start_task(self, mutation: str, input_type: str, inp: dict) -> str:
        data = self.execute(f"mutation Task($input: {input_type}!) {{ {mutation}(input: $input) }}",
                            {"input": inp})
        return str(data[mutation])

    def metadata_scan(self, inp: dict) -> str:
        return self._start_task("metadataScan", "ScanMetadataInput", inp)

    def metadata_identify(self, inp: dict) -> str:
        return self._start_task("metadataIdentify", "IdentifyMetadataInput", inp)

    def metadata_auto_tag(self, inp: dict) -> str:
        return self._start_task("metadataAutoTag", "AutoTagMetadataInput", inp)

    def find_job(self, job_id: str) -> dict | None:
        """{id, status, progress, description, error?} — None once Stash has
        forgotten the job (it only keeps finished jobs for a while)."""
        info = self._type("Job") or {}
        have = {f["name"] for f in info.get("fields") or []}
        sel = " ".join(f for f in ("id", "status", "progress", "description", "error") if f in have)
        data = self.execute("query J($input: FindJobInput!) { findJob(input: $input) { %s } }" % sel,
                            {"input": {"id": str(job_id)}})
        return data.get("findJob")

    def stop_job(self, job_id: str) -> None:
        self.execute("mutation S($id: ID!) { stopJob(job_id: $id) }", {"id": str(job_id)})

    def all_scene_ids(self) -> set[str]:
        data = self.execute(_ALL_SCENE_IDS_QUERY)
        return {str(s["id"]) for s in data["findScenes"]["scenes"]}

    def scene_ids_updated_since(self, when: float) -> set[str]:
        """Ids of scenes changed in Stash after `when` (epoch seconds) — a rating
        set in HereSphere, a tag, a title: one light query, ids only."""
        from datetime import datetime, timezone

        iso = datetime.fromtimestamp(float(when), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        data = self.execute(_SCENES_UPDATED_SINCE_QUERY,
                            {"f": {"updated_at": {"value": iso, "modifier": "GREATER_THAN"}}})
        return {str(s["id"]) for s in data["findScenes"]["scenes"]}

    def existing_scene_ids(self, ids: list[str]) -> set[str]:
        """Of the given scene ids, the subset that still exist in Stash — so a
        caller can tell which have been deleted from the library. Empty ids → an
        empty set (no query)."""
        ids = [str(i) for i in ids if i]
        if not ids:
            return set()
        # Stash's findScenes(ids:) fails the WHOLE query ("scene with id N not
        # found") as soon as one id is deleted — exactly the case this is for —
        # so a miss falls back to the full id list (one light query).
        try:
            data = self.execute(_SCENES_EXIST_QUERY, {"ids": ids})
            return {str(s["id"]) for s in data["findScenes"]["scenes"]}
        except StashError as exc:
            if not _is_not_found(exc):
                raise
        return set(ids) & self.all_scene_ids()

    def scenes_for_performer(self, performer_id: str, limit: int = 500) -> list[str]:
        """Scene ids featuring a performer — powers 'more from this actress'."""
        if not performer_id:
            return []
        data = self.execute(
            _SCENES_BY_PERFORMER_QUERY, {"pid": str(performer_id), "per_page": limit}
        )
        return [str(s["id"]) for s in data["findScenes"]["scenes"]]

    def find_performers(self, name: str | None = None, limit: int = 500) -> list[dict]:
        """Performers as [{id, name, image, scene_count}]. With `name`, fuzzy-match
        it (regex); otherwise return the library's performers (for the leaderboard)."""
        pf = None
        if name:
            pf = {"name": {"value": name, "modifier": "MATCHES_REGEX"}}
        data = self.execute(
            _FIND_PERFORMERS_QUERY,
            {"filter": {"per_page": limit}, "performer_filter": pf},
        )
        out = []
        for p in data["findPerformers"]["performers"]:
            out.append({
                "id": str(p["id"]), "name": p.get("name", ""),
                "image": p.get("image_path"), "scene_count": p.get("scene_count", 0),
            })
        return out

    def create_performer(self, name: str) -> dict:
        """A new performer in Stash with just a name: {id, name}."""
        data = self.execute(_PERFORMER_CREATE, {"input": {"name": name}})
        p = data["performerCreate"]
        return {"id": str(p["id"]), "name": p.get("name", name)}

    def iter_performers(self, page_size: int = 500) -> Iterator[dict]:
        """Every performer in Stash as {id, name, aliases, image, has_image,
        scene_count, favorite, rating100, created_at}, paged. Older Stash
        versions without aliases/favourites/ratings still work (those come back
        empty). `has_image` is False when Stash would serve its default silhouette."""
        query = _ALL_PERFORMERS_QUERY
        page = 1
        while True:
            variables = {"filter": {"per_page": page_size, "page": page, "sort": "name", "direction": "ASC"}}
            try:
                data = self.execute(query, variables)
            except StashError as exc:
                if query is _ALL_PERFORMERS_QUERY and "Cannot query field" in str(exc):
                    query = _ALL_PERFORMERS_QUERY_OLD
                    continue
                raise
            batch = data["findPerformers"]["performers"]
            for p in batch:
                img = p.get("image_path") or ""
                yield {
                    "id": str(p["id"]), "name": p.get("name") or "",
                    "aliases": [a for a in (p.get("alias_list") or []) if a],
                    "image": img or None, "has_image": bool(img) and "default=true" not in img,
                    "scene_count": int(p.get("scene_count") or 0),
                    "favorite": bool(p.get("favorite")), "rating100": p.get("rating100"),
                    "created_at": p.get("created_at") or "",
                }
            if len(batch) < page_size:
                return
            page += 1

    def performer_image(self, performer_id: str) -> tuple[bytes, str] | None:
        """Fetch a performer's Stash image bytes (+content-type) through the authed
        session, so the web app can proxy it without leaking the api key."""
        try:
            r = self.session.get(
                f"{self.base_url}/performer/{performer_id}/image", timeout=self.timeout
            )
            r.raise_for_status()
        except Exception:  # noqa: BLE001 — missing image is not fatal
            return None
        return r.content, r.headers.get("content-type", "image/jpeg")

    def scene_screenshot(self, scene_id: str) -> tuple[bytes, str] | None:
        """A scene's Stash cover image through the authed session (proxied by the
        web app, so the api key never reaches the browser)."""
        try:
            r = self.session.get(
                f"{self.base_url}/scene/{scene_id}/screenshot", timeout=self.timeout
            )
            r.raise_for_status()
        except Exception:  # noqa: BLE001 — missing cover is not fatal
            return None
        return r.content, r.headers.get("content-type", "image/jpeg")

    def iter_markers_by_tag(
        self, tag_name: str, page_size: int = 200
    ) -> Iterator[dict]:
        """Yield scene markers whose tags include `tag_name`.

        Each yielded dict: {marker_id, scene_id, seconds, end_seconds, title}.
        Returns nothing if the tag doesn't exist yet.
        """
        tag = self.find_tag_by_name(tag_name)
        if tag is None:
            return
        marker_filter = {
            "tags": {"value": [tag.id], "modifier": "INCLUDES", "depth": 0}
        }
        page = 1
        seen = 0
        while True:
            data = self.execute(
                _FIND_SCENE_MARKERS_QUERY,
                {
                    "filter": {
                        "per_page": page_size,
                        "page": page,
                        "sort": "scene_id",
                        "direction": "ASC",
                    },
                    "marker_filter": marker_filter,
                },
            )
            result = data["findSceneMarkers"]
            markers = result["scene_markers"]
            for m in markers:
                scene = m.get("scene") or {}
                pt = m.get("primary_tag") or {}
                yield {
                    "marker_id": str(m["id"]),
                    "scene_id": str(scene.get("id")) if scene.get("id") else None,
                    "seconds": float(m.get("seconds") or 0.0),
                    "end_seconds": (
                        float(m["end_seconds"]) if m.get("end_seconds") else None
                    ),
                    "title": m.get("title", ""),
                    "primary_tag": pt.get("name", ""),
                }
            seen += len(markers)
            if not markers or seen >= result["count"]:
                break
            page += 1

    def markers_created_since(self, tag_name: str, when: float, page_size: int = 200) -> list[dict]:
        """Markers under `tag_name` created after `when` (epoch seconds), same
        shape as iter_markers_by_tag — one light query, not every marker."""
        from datetime import datetime, timezone

        tag = self.find_tag_by_name(tag_name)
        if tag is None:
            return []
        iso = datetime.fromtimestamp(float(when), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        data = self.execute(_FIND_SCENE_MARKERS_QUERY, {
            "filter": {"per_page": page_size, "page": 1, "sort": "created_at", "direction": "DESC"},
            "marker_filter": {"tags": {"value": [tag.id], "modifier": "INCLUDES", "depth": 0},
                              "created_at": {"value": iso, "modifier": "GREATER_THAN"}}})
        out = []
        for m in data["findSceneMarkers"]["scene_markers"]:
            scene, pt = m.get("scene") or {}, m.get("primary_tag") or {}
            out.append({"marker_id": str(m["id"]),
                        "scene_id": str(scene.get("id")) if scene.get("id") else None,
                        "seconds": float(m.get("seconds") or 0.0),
                        "end_seconds": float(m["end_seconds"]) if m.get("end_seconds") else None,
                        "title": m.get("title", ""), "primary_tag": pt.get("name", "")})
        return out

    # --- saved filters and tags for players that read Stash (stash-vr → HereSphere) ---------

    def saved_scene_filters(self) -> list[dict]:
        data = self.execute(_FIND_SAVED_SCENE_FILTERS)
        return [{"id": str(f["id"]), "name": f.get("name") or ""} for f in data.get("findSavedFilters") or []]

    def save_tag_filter(self, name: str, tag_id: str, tag_label: str, filter_id: str | None = None,
                        sort: str = "date", direction: str = "DESC") -> dict:
        """A saved scene filter "every scene carrying this tag", in the shape Stash's
        own UI saves (and stash-vr reads): object_filter.tags.value.items[{id, label}]."""
        if not self.input_has("SaveFilterInput", "object_filter"):
            raise StashError("this Stash's saved filters predate object filters — update Stash to use this")
        inp = {"mode": "SCENES", "name": name,
               "find_filter": {"sort": sort, "direction": direction, "per_page": 40},
               "object_filter": {"tags": {"modifier": "INCLUDES", "value": {
                   "items": [{"id": str(tag_id), "label": tag_label}], "excluded": [], "depth": 0}}},
               "ui_options": {}}
        if filter_id:
            inp["id"] = str(filter_id)
        data = self.execute(_SAVE_FILTER, {"input": self.fit_input(inp, "SaveFilterInput")})
        f = data["saveFilter"]
        return {"id": str(f["id"]), "name": f.get("name") or name}

    def destroy_saved_filter(self, filter_id: str) -> None:
        self.execute(_DESTROY_SAVED_FILTER, {"input": {"id": str(filter_id)}})

    def set_tag_sort_name(self, tag_id: str, sort_name: str) -> bool:
        """A tag's sort name (stash-vr hides tags sorted as "hidden"). False when
        this Stash's tags have no sort name."""
        if not self.input_has("TagUpdateInput", "sort_name"):
            return False
        self.execute(_TAG_UPDATE, {"input": {"id": str(tag_id), "sort_name": sort_name}})
        return True

    def remove_scene_tags(self, scene_ids: list[str], tag_ids: list[str]) -> int:
        """Take tags off scenes, leaving every other tag (bulkSceneUpdate REMOVE mode)."""
        scene_ids = [str(s) for s in scene_ids if s]
        tag_ids = [str(t) for t in tag_ids if t]
        if not scene_ids or not tag_ids:
            return 0
        self.execute(_BULK_SCENE_UPDATE,
                     {"input": {"ids": scene_ids, "tag_ids": {"ids": tag_ids, "mode": "REMOVE"}}})
        return len(scene_ids)

    def markers_for_scene(self, scene_id: str) -> list[dict]:
        """All scene markers on one scene, as
        {marker_id, seconds, end_seconds, primary_tag}. Scene-scoped (one query),
        so the board can cheaply ask 'is this moment an apex?' on right-click."""
        data = self.execute(_SCENE_MARKERS_FOR_SCENE_QUERY, {"id": str(scene_id)})
        scene = data.get("findScene") or {}
        out = []
        for m in scene.get("scene_markers") or []:
            pt = m.get("primary_tag") or {}
            out.append({
                "marker_id": str(m["id"]),
                "seconds": float(m.get("seconds") or 0.0),
                "end_seconds": (
                    float(m["end_seconds"]) if m.get("end_seconds") else None
                ),
                "primary_tag": pt.get("name", ""),
            })
        return out

    # --- writes (used in step 3) --------------------------------------------

    def find_tag_by_name(self, name: str) -> Tag | None:
        data = self.execute(
            _FIND_TAGS_QUERY,
            {
                "filter": {"per_page": 1},
                "tag_filter": {"name": {"value": name, "modifier": "EQUALS"}},
            },
        )
        tags = data["findTags"]["tags"]
        return Tag.from_dict(tags[0]) if tags else None

    def find_or_create_tag(self, name: str) -> Tag:
        existing = self.find_tag_by_name(name)
        if existing:
            return existing
        data = self.execute(_TAG_CREATE, {"input": {"name": name}})
        return Tag.from_dict(data["tagCreate"])

    def create_scene_marker(
        self,
        scene_id: str,
        seconds: float,
        primary_tag_id: str,
        title: str = "",
        end_seconds: float | None = None,
    ) -> dict:
        """Create a marker on a scene. `end_seconds` makes it a ranged marker."""
        input_obj: dict[str, Any] = {
            "scene_id": scene_id,
            "seconds": seconds,
            "primary_tag_id": primary_tag_id,
            "title": title,
        }
        if end_seconds is not None:
            input_obj["end_seconds"] = end_seconds
        data = self.execute(_SCENE_MARKER_CREATE, {"input": input_obj})
        return data["sceneMarkerCreate"]

    def add_scene_tags(self, scene_ids: list[str], tag_ids: list[str]) -> int:
        """Append tags to scenes without clobbering their existing tags
        (bulkSceneUpdate ADD mode). Returns how many scenes were submitted."""
        scene_ids = [str(s) for s in scene_ids if s]
        tag_ids = [str(t) for t in tag_ids if t]
        if not scene_ids or not tag_ids:
            return 0
        self.execute(
            _BULK_SCENE_UPDATE,
            {"input": {"ids": scene_ids, "tag_ids": {"ids": tag_ids, "mode": "ADD"}}},
        )
        return len(scene_ids)

    def multi_file_scenes(self, page_size: int = 200) -> list[dict]:
        """Every scene with 2+ files: [{id, title, rating100, o_counter, files:
        [{id, path, basename, size, mod_time, fingerprints{type: value}}]}] —
        files[0] is the scene's primary file. Uses Stash's file_count filter;
        an older Stash without it is paged in full and filtered here."""
        def page_through(query, extra):
            page, out = 1, []
            while True:
                data = self.execute(query, {"filter": {"per_page": page_size, "page": page}, **extra})
                batch = data["findScenes"]["scenes"]
                out.extend(batch)
                if len(batch) < page_size:
                    return out
                page += 1
        try:
            scenes = page_through(_MULTI_FILE_SCENES,
                                  {"scene_filter": {"file_count": {"value": 1, "modifier": "GREATER_THAN"}}})
        except StashError:
            scenes = page_through(_ALL_SCENES_FILES, {})
        out = []
        for sc in scenes:
            files = sc.get("files") or []
            if len(files) < 2:
                continue
            out.append({"id": str(sc["id"]), "title": sc.get("title") or "", "rating100": sc.get("rating100"),
                        "o_counter": sc.get("o_counter") or 0,
                        "files": [{"id": str(f["id"]), "path": f.get("path") or "", "basename": f.get("basename") or "",
                                   "size": int(f.get("size") or 0), "mod_time": f.get("mod_time") or "",
                                   "fingerprints": {fp["type"]: fp["value"] for fp in (f.get("fingerprints") or [])}}
                                  for f in files]})
        return out

    def delete_files(self, file_ids: list[str]) -> bool:
        """Delete files from disk and from Stash (deleteFiles). Irreversible."""
        ids = [str(i) for i in file_ids if i]
        if not ids:
            return True
        return bool(self.execute(_DELETE_FILES, {"ids": ids}).get("deleteFiles"))

    def set_primary_file(self, scene_id: str, file_id: str) -> None:
        self.execute(_SET_PRIMARY, {"input": {"id": str(scene_id), "primary_file_id": str(file_id)}})

    def destroy_scenes(self, scene_ids: list[str], delete_file: bool = True,
                       delete_generated: bool = True) -> int:
        """Delete scenes from Stash — with `delete_file`, the video files too
        (irreversible). Returns how many ids were submitted."""
        ids = [str(s) for s in scene_ids if s]
        if not ids:
            return 0
        self.execute(_SCENES_DESTROY, {"input": {
            "ids": ids, "delete_file": bool(delete_file),
            "delete_generated": bool(delete_generated)}})
        return len(ids)

    def destroy_scene_markers(self, marker_ids: list[str], chunk: int = 100) -> int:
        """Delete markers by id (chunked). Returns how many ids were submitted."""
        for i in range(0, len(marker_ids), chunk):
            self.execute(
                _SCENE_MARKERS_DESTROY, {"ids": marker_ids[i : i + chunk]}
            )
        return len(marker_ids)

    # --- playback helpers (used by the megaboard) ---------------------------

    def stream_url(self, scene_id: str, start: float | None = None) -> str:
        """Direct-stream URL for a scene, optionally seeked to `start` seconds.

        The megaboard points <video> tiles at these. `apikey` is appended as a
        query param because <video> tags can't send the ApiKey header.
        """
        url = f"{self.base_url}/scene/{scene_id}/stream"
        params = []
        if start is not None:
            params.append(f"start={start:g}")
        api_key = self.session.headers.get("ApiKey")
        if api_key:
            params.append(f"apikey={api_key}")
        if params:
            url += "?" + "&".join(params)
        return url

    @classmethod
    def from_config(cls, cfg) -> "StashClient":
        return cls(url=cfg.stash.url, api_key=cfg.stash.api_key, timeout=cfg.stash.timeout)
