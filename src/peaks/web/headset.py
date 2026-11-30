"""Peaks in HereSphere, through stash-vr.

stash-vr turns Stash into HereSphere's library: its sections are your Stash
saved scene filters, its timeline is Stash's markers, and what you do in the
headset (rate, mark a moment, delete) is written back to Stash. So Peaks feeds
the headset through Stash:

- **sections** — saved filters "Peaks · Teach me", "Peaks · Meets your VR
  bar", "Peaks · Likely Légendaire", each selecting scenes by a helper tag
  Peaks keeps on the right scenes (sort name "hidden", so stash-vr doesn't list
  the tag itself); flat and VR both;
- **verdict tags** (opt-in) — "VR bar · meets", "Peaks says · Légendaire" on
  unreviewed scenes, visible in the headset's tag list;
- **saved moments from the headset** — a marker under your saved-moment tag
  that Peaks didn't make is taken as a save made here: a taste positive, and
  checked against Peaks's picks.

Everything here runs in the background refresh, never inside a page request.
"""

from __future__ import annotations

import time

from ..atomic import settings_saver as _settings_saver

# section key → (helper tag, saved filter name)
SECTIONS = {
    "teach": ("Peaks · teach me", "Peaks · Teach me"),
    "vrbar": ("Peaks · VR bar", "Peaks · Meets your VR bar"),
    "leg": ("Peaks · likely Légendaire", "Peaks · Likely Légendaire"),
}
TEACH_N = 20            # per kind (flat, VR)
LIKELY_CONF = 0.8
LIKELY_N = 60
VERDICT_VR = {"meets": "VR bar · meets", "borderline": "VR bar · borderline", "below": "VR bar · below"}
VERDICT_SAYS = {"legendaire": "Peaks says · Légendaire", "exceptionnelle": "Peaks says · Exceptionnelle",
                "merveilleuse": "Peaks says · Merveilleuse", "reject": "Peaks says · Reject"}


class HeadsetMixin:
    # --- settings ---------------------------------------------------------------------

    def headset_settings(self) -> dict:
        h = self._settings().get("headset") or {}
        old = self._settings().get("teach_tag") or {}           # the earlier teach-tag switch carries over
        return {"on": bool(h.get("on", old.get("on", True))), "verdicts": bool(h.get("verdicts", False)),
                "sections": [v[1] for v in SECTIONS.values()], "save_tag": self.cfg.markers.tag_name}

    @_settings_saver
    def save_headset(self, on=None, verdicts=None) -> dict:
        from .inputs import as_bool

        s = dict(self._settings())
        h = dict(s.get("headset") or {"on": self.headset_settings()["on"]})
        if on is not None:
            h["on"] = as_bool(on, "on")
        if verdicts is not None:
            h["verdicts"] = as_bool(verdicts, "verdicts")
        s["headset"] = h
        self._save_settings_dict(s)
        return self.headset_settings()

    # the earlier "teach me" switch is now part of the headset sections
    def teach_tag_settings(self) -> dict:
        return {"on": self.headset_settings()["on"], "tag": SECTIONS["teach"][0], "n": TEACH_N}

    def save_teach_tag(self, on) -> dict:
        self.save_headset(on=on)
        return self.teach_tag_settings()

    def sync_teach_tag(self) -> dict:
        return self.sync_headset(force=True)

    # --- what each section holds ---------------------------------------------------------

    def _headset_wants(self, rows: list[dict]) -> dict[str, set[str]]:
        from .. import teach
        from ..tier_model import train_class

        names = self.tier_display_names()
        flat_preds = (getattr(self, "_tier_preds", None) or (None, {}))[1] or {}   # cached only: never builds the index
        try:
            vr_preds = self._vr_predictions(rows)
        except Exception:  # noqa: BLE001
            vr_preds = {}
        try:
            vrq = self.vr_quality()
        except Exception:  # noqa: BLE001
            vrq = {}
        un_flat = [r for r in rows if r["tier"] == "unreviewed" and not r.get("vr")]
        un_vr = [r for r in rows if r["tier"] == "unreviewed" and r.get("vr")]
        teach_ids = {r["scene_id"] for r in self._vr_teach(rows, un_vr, limit=TEACH_N)} if un_vr else set()
        graded_flat = [r for r in rows if not r.get("vr") and train_class(r["tier"])]
        flat_cands = [r for r in un_flat if r["scene_id"] in flat_preds]
        if flat_cands:
            teach_ids |= {r["scene_id"] for r in teach.rank(flat_cands, flat_preds, graded_flat, names, limit=TEACH_N)}
        vrbar = {r["scene_id"] for r in un_vr if (vrq.get(r["scene_id"]) or {}).get("verdict") == "meets"}

        def likely(cands, preds):
            sure = [(preds[r["scene_id"]]["conf"], r["scene_id"]) for r in cands
                    if (preds.get(r["scene_id"]) or {}).get("tier") == "legendaire"
                    and preds[r["scene_id"]].get("conf", 0) >= LIKELY_CONF]
            return {sid for _, sid in sorted(sure, reverse=True)[:LIKELY_N]}
        leg = likely(un_flat, flat_preds) | likely(un_vr, vr_preds)
        return {"teach": teach_ids, "vrbar": vrbar, "leg": leg}

    def _verdict_wants(self, rows: list[dict]) -> dict[str, set[str]]:
        flat_preds = (getattr(self, "_tier_preds", None) or (None, {}))[1] or {}
        try:
            vr_preds = self._vr_predictions(rows)
        except Exception:  # noqa: BLE001
            vr_preds = {}
        try:
            vrq = self.vr_quality()
        except Exception:  # noqa: BLE001
            vrq = {}
        out: dict[str, set[str]] = {t: set() for t in (*VERDICT_VR.values(), *VERDICT_SAYS.values())}
        for r in rows:
            if r["tier"] != "unreviewed":
                continue
            sid = r["scene_id"]
            v = (vrq.get(sid) or {}).get("verdict") if r.get("vr") else None
            if v in VERDICT_VR:
                out[VERDICT_VR[v]].add(sid)
            p = (vr_preds if r.get("vr") else flat_preds).get(sid) or {}
            if p.get("tier") in VERDICT_SAYS and p.get("from") != "who":
                out[VERDICT_SAYS[p["tier"]]].add(sid)
        return out

    # --- keeping Stash in step -------------------------------------------------------------

    def _tag_id(self, name: str, create: bool = False) -> str | None:
        """A tag's id, remembered for 10 minutes (the 5-minute check stays light)."""
        cache = self.__dict__.setdefault("_hs_tag_ids", {})
        hit = cache.get(name)
        if hit is not None and time.monotonic() - hit[0] < 600 and (hit[1] or not create):
            return hit[1]
        client = self.client()
        tag = client.find_or_create_tag(name) if create else client.find_tag_by_name(name)
        tid = str(tag.id) if tag else None
        cache[name] = (time.monotonic(), tid)
        return tid

    def _sync_scene_tag(self, rows, tag_name: str, want: set[str], hidden: bool = False,
                        keep_flat: bool = False) -> tuple[int, int]:
        """Exactly the `want` scenes carry `tag_name` (other tags untouched). With
        `keep_flat` (the flat predictions aren't back yet), flat scenes keep what they have."""
        client = self.client()
        tid = self._tag_id(tag_name)
        have = {r["scene_id"] for r in rows if tid and tid in [str(t) for t in r.get("tag_ids") or []]}
        if keep_flat:
            want = want | {r["scene_id"] for r in rows if r["scene_id"] in have and not r.get("vr")
                           and r["tier"] == "unreviewed"}
        add, drop = sorted(want - have), sorted(have - want)
        if add and tid is None:
            tid = self._tag_id(tag_name, create=True)
        if tid and hidden and not self.store().map_get("headset_hidden", tid):
            try:
                if client.set_tag_sort_name(tid, "hidden"):
                    self.store().map_set("headset_hidden", tid, True)
            except Exception:  # noqa: BLE001 — shown in the headset's tag list, nothing worse
                pass
        for i in range(0, len(add), 200):
            client.add_scene_tags(add[i:i + 200], [tid])
        for i in range(0, len(drop), 200):
            client.remove_scene_tags(drop[i:i + 200], [tid])
        if add or drop:
            try:
                for sid, m in self._meta_client().scene_details(add + drop).items():
                    self._cat_put_row(sid, m)
            except Exception:  # noqa: BLE001 — the next listing read catches up
                pass
        return len(add), len(drop)

    def sync_headset(self, force: bool = False) -> dict:
        """Sections (saved filters + their hidden tags) and, if on, verdict tags —
        added where wanted, taken off where not; switched off, all of it comes off.
        Skipped when nothing it reads changed (grades, predictions, settings), save hourly."""
        rows = self._catalogue_all()                    # (a settings save drops the cached listing)
        st = self.headset_settings()
        sig = hash((tuple(sorted((r["scene_id"], r["tier"]) for r in rows)), st["on"], st["verdicts"],
                    id((getattr(self, "_tier_preds", None) or (None, None))[1]),
                    id(self.__dict__.get("_vr_model_cache"))))
        last = self.__dict__.get("_hs_sig")
        if not force and last and last[0] == sig and time.monotonic() - last[1] < 3600:
            return {"added": 0, "removed": 0}
        client, store = self.client(), self.store()
        wants = self._headset_wants(rows) if st["on"] else {k: set() for k in SECTIONS}
        added = removed = 0
        filters = self.__dict__.get("_hs_filters")
        if filters is None:
            filters = self._hs_filters = dict(store.map_all("headset_filters"))
        # Stash's saved filters: looked at hourly, or when the switch moved — not every 5 minutes
        seen = self.__dict__.get("_hs_seen")
        if seen is None or time.monotonic() - seen[0] > 3600 or seen[1] != st["on"]:
            try:
                existing = {f["id"] for f in client.saved_scene_filters()}
            except Exception:  # noqa: BLE001 — a Stash without saved filters: tags only
                existing = None
            self._hs_seen = (time.monotonic(), st["on"], existing)
        else:
            existing = seen[2]
        changed = False
        keep_flat = not (getattr(self, "_tier_preds", None) or (None, None))[1]   # dropped by a settings save
        for key, (tag_name, filter_name) in SECTIONS.items():
            a, d = self._sync_scene_tag(rows, tag_name, wants[key], hidden=True, keep_flat=keep_flat and st["on"])
            added, removed = added + a, removed + d
            fid = filters.get(key)
            if st["on"] and existing is not None and (fid is None or fid not in existing):
                try:
                    f = client.save_tag_filter(filter_name, self._tag_id(tag_name, create=True), tag_name)
                    store.map_set("headset_filters", key, f["id"])
                    filters[key] = f["id"]
                    changed = True
                except Exception:  # noqa: BLE001 — an older Stash: the tags still work in its UI
                    pass
            elif not st["on"] and fid is not None:
                try:
                    if existing is None or fid in existing:
                        client.destroy_saved_filter(fid)
                except Exception:  # noqa: BLE001
                    pass
                store.map_delete("headset_filters", key)
                filters.pop(key, None)
                changed = True
        if changed:
            self.__dict__.pop("_hs_seen", None)         # look again next time
        vwant = self._verdict_wants(rows) if st["on"] and st["verdicts"] else {
            t: set() for t in (*VERDICT_VR.values(), *VERDICT_SAYS.values())}
        for tag_name, want in vwant.items():
            if want or self._tag_id(tag_name) is not None:
                a, d = self._sync_scene_tag(rows, tag_name, want,
                                            keep_flat=keep_flat and st["verdicts"] and tag_name in VERDICT_SAYS.values())
                added, removed = added + a, removed + d
        self._hs_sig = (sig, time.monotonic())
        return {"added": added, "removed": removed}

    # --- saved moments made in the headset ------------------------------------------------------

    def note_peaks_marker(self, marker_id: str) -> None:
        """A saved-moment marker Peaks made itself (not a headset save)."""
        if marker_id:
            self.store().map_set("peaks_made_markers", str(marker_id), time.time())

    def absorb_headset_saves(self) -> int:
        """Markers under your saved-moment tag that Peaks didn't make (stash-vr
        writes one when you mark a moment in HereSphere) become saves: checked
        against Peaks's picks and taken as a taste positive — once each."""
        store = self.store()
        tag = self.cfg.markers.tag_name
        since = store.map_get("headset", "saves_checked_at")
        now = time.time()
        if since is None:                                 # first look: what's there already is history
            store.map_set("headset", "saves_checked_at", now)
            return 0
        try:
            fresh = self.client().markers_created_since(tag, float(since) - 60)
        except Exception:  # noqa: BLE001 — an older Stash, or a blip: try again next time
            return 0
        mine = store.map_all("peaks_made_markers")
        done = store.map_all("headset_saves")
        n = 0
        for m in fresh:
            mid = m["marker_id"]
            if mid in mine or mid in done or not m.get("scene_id"):
                continue
            try:
                self.moment_check_on_save(m["scene_id"], float(m["seconds"]))
                self._label_apex_as_taste(m["scene_id"], float(m["seconds"]), tag)
            except Exception:  # noqa: BLE001 — still marked, so it's not retried forever
                pass
            store.map_set("headset_saves", mid, now)
            n += 1
        if n:
            self.__dict__.get("_marker_cache", {}).pop(tag, None)   # the next read includes them
            try:
                self.action_log().append("headset-saves", detail=f"{n} moment(s) saved in the headset")
            except Exception:  # noqa: BLE001
                pass
        store.map_set("headset", "saves_checked_at", now)
        return n
