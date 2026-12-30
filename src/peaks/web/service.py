"""High-level operations shared by the CLI, the web API, and the scheduler.

Keeps orchestration in one place: running an (incremental) embed pass, scoring,
building/caching the search index, CLIP text queries, and on-demand frame
thumbnails. The web layer stays thin glue over this.
"""

from __future__ import annotations

from ..atomic import settings_saver as _settings_saver


from .. import atomic

import threading
import time
from io import BytesIO

import numpy as np

from ..cache import EmbeddingCache
from ..config import Config
from ..embedding import canonical_name
from ..gpu import GpuLease, gpu_owned
from ..search import Hit, SearchIndex
from ..tiers import TIER_WEIGHT, TOP_TIERS, tier_of
from .library import LibraryMixin
from .performers import PerformersMixin
from .backup import BackupMixin
from .today import TodayMixin
from .watch import WatchMixin
from .dupequeue import DupeQueueMixin
from .verdicts import VerdictMixin
from .seedbox import SeedboxMixin
from .perfreview import PerfReviewMixin
from .find import FindMixin
from .studios import StudiosMixin
from .picture import PictureMixin
from .upgrades import UpgradesMixin
from .seedjobs import SeedJobsMixin
from .orphans import OrphansMixin
from .arbiter import ArbiterMixin
from .momentcheck import MomentCheckMixin
from .trend import TrendMixin
from .concepts import ConceptsMixin
from .cxgroups import ConceptGroupsMixin
from .zoom import ZoomMixin
from .pickmarkers import PickMarkersMixin
from .headset import HeadsetMixin
from .lab import LabMixin
from .settle import FAST_RETRAIN, SettleMixin
from .hear import HearMixin
from .motion import MotionMixin
from .faces import FacesMixin
from .cxcount import ConceptCountMixin
from .cxgrade import GONE, ConceptGradeMixin
from .eyetest import EyeTestMixin
from .secondlook import SecondLookMixin
from .closer import CloserMixin
from .posetrial import PoseTrialMixin
from .bodies import BodyCheckMixin
from .discover import DiscoverMixin
from .perfgrab import PerfGrabMixin
from .highlights import HighlightsMixin
from .recipes import RecipesMixin
from .findings import FindingsMixin
from .topshelf import TopShelfMixin
from .vault import VaultMixin
from .vaultcheck import VaultCheckMixin
from .vaultclear import VaultClearMixin
from .cxcheckup import CheckupMixin
from .cxkeep import ConceptKeepMixin
from .cxrule import RuleMixin
from .concept_views import ConceptViewsMixin
from .timeline import TimelineMixin
from .criteria import CriteriaMixin
from .senses_explore import SenseExploreMixin


_GPU_INIT = threading.Lock()


class IndexMemoryError(RuntimeError):
    """Not enough memory to load the library index right now (retried later)."""


# grades Peaks never nudges down: Légendaire or better, and your rejects
SETTLED_TIERS = (*TOP_TIERS, "rejected")
# the Catalogue's "Tier" sort: best → worst
GRADE_OF_CLASS = {"reject": "reject", "exceptionnelle": "exceptionnelle", "legendaire": "legendaire"}
TIER_RANK_SORT = {"merveilleuse": 7, "legendaire": 6, "exceptionnelle": 5, "anomaly": 2, "unreviewed": 1, "rejected": 0}


class Service(LibraryMixin, PerformersMixin, TodayMixin, BackupMixin, WatchMixin, DupeQueueMixin,
              VerdictMixin, SeedboxMixin, PerfReviewMixin, FindMixin, StudiosMixin,
              PictureMixin, UpgradesMixin, SeedJobsMixin, OrphansMixin,
              ArbiterMixin, MomentCheckMixin, TrendMixin, ConceptsMixin, ConceptGroupsMixin, ZoomMixin, LabMixin, SettleMixin,
              HearMixin, MotionMixin, SenseExploreMixin, FacesMixin, PoseTrialMixin, EyeTestMixin, SecondLookMixin, CloserMixin, ConceptGradeMixin, RuleMixin, ConceptKeepMixin, ConceptCountMixin, BodyCheckMixin, DiscoverMixin, PerfGrabMixin, TimelineMixin, CriteriaMixin,
              PickMarkersMixin, HeadsetMixin, HighlightsMixin, RecipesMixin, FindingsMixin, TopShelfMixin, VaultMixin, VaultCheckMixin, VaultClearMixin, CheckupMixin, ConceptViewsMixin):
    @property
    def gpu(self) -> GpuLease:
        """The GPU lease (peaks.gpu): who holds the card, batches, text-search borrows."""
        g = self.__dict__.get("_gpu")
        if g is None:
            with _GPU_INIT:
                g = self.__dict__.get("_gpu")
                if g is None:
                    g = self.__dict__["_gpu"] = GpuLease()
        return g

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config.load()
        self._index: dict[str, SearchIndex] = {}
        self._index_lock = threading.Lock()
        self._clip = None  # lazily-loaded CLIP embedder for text queries
        self._clip_lock = threading.Lock()
        self._meta: dict[str, dict] = {}  # scene_id -> Stash display metadata
        self._meta_lock = threading.Lock()
        self._taste: dict[str, object] = {}  # taste classifiers, keyed by file
        self._taste_lock = threading.Lock()
        # one heavy model fit at a time (tier retrain, taste training, the moment
        # model, the criteria models): concurrent native BLAS/LAPACK fits are the
        # prime suspect in the segfaults while grading. Re-entrant: the tier
        # retrain reads the criteria models, which may fit them.
        self._train_lock = threading.RLock()
        self._train_gate = threading.Lock()   # guards claiming the tier retrain
        self._pool = None  # cached scene pool for the shuffle board
        self._settings_cache = None  # GUI-saved active models (lazily read)
        self._taste_src_cache = {}  # model -> (stacked loved-moment vecs, sources)
        self._taste_modes_cache = {}  # model -> K×dim unit "mode" centroids of the loved set
        self._board_score_cache = {}  # model -> (per-moment taste score array, scored_by)
        self._board_universe_cache = {}  # (model, per_scene) -> ordered per-scene-capped Hits
        self._labels_since_train = 0  # new ratings since the last (auto)train
        self._av_probe_cache = {}  # source path -> (vcodec,w,h,fps,pixfmt,acodec,arate,ach)

    # default cap on the whole-library "export all saved moments" reel — an
    # unbounded export once produced a 1111-clip / 42GB file. limit=0 = all.
    REEL_DEFAULT_CAP = 300

    # --- library / scenes ----------------------------------------------------

    def client(self):
        """The Stash client, one per process: its HTTP session stays open (keep-alive),
        so a grade's few calls don't each pay a new TCP connection to Stash."""
        c = self.__dict__.get("_client_main")
        if c is None:
            from ..stash_client import StashClient

            c = self._client_main = StashClient.from_config(self.cfg)
        return c

    def _quick_client(self):
        """For reads on the page path: the short-timeout, no-retry client — unless
        something stands in for the client (a fake in tests), which is used as is."""
        from ..stash_client import StashClient

        c = self.client()
        return self._meta_client() if type(c) is StashClient else c

    def _scenes_of_performer(self, pid: str) -> list[str]:
        """Her scene ids, from the catalogue rows (built once per listing). Falls back
        to asking Stash only when the catalogue can't be read."""
        pid = str(pid)
        try:
            rows = self._catalogue_all()
        except Exception:  # noqa: BLE001
            try:
                return [str(s) for s in self.client().scenes_for_performer(pid)]
            except Exception:  # noqa: BLE001
                return []
        hit = self.__dict__.get("_perf_scenes_map")
        key = (id(rows), len(rows), self.__dict__.get("_cat_edit_seq", 0))
        if hit is None or hit[0] != key:
            m: dict[str, list[str]] = {}
            for r in rows:
                for p in r.get("performer_ids") or []:
                    m.setdefault(str(p), []).append(r["scene_id"])
            hit = self._perf_scenes_map = (key, m)
        return list(hit[1].get(pid, []))

    def fresh_client(self):
        """A client of your own, for a long job that changes its timeout (the
        shared one keeps its settings). Anything else standing in for the client
        — a fake in tests — is returned as it is."""
        from ..stash_client import StashClient

        c = self.client()
        return StashClient.from_config(self.cfg) if type(c) is StashClient else c

    def _meta_client(self):
        """A short-timeout, no-retry client for NON-critical reads (metadata).
        If Stash is slow/down, these fail fast and the UI degrades to blank
        rather than blocking a search response behind retry backoff."""
        c = self.__dict__.get("_client_meta")
        if c is None:
            from ..stash_client import StashClient

            c = StashClient(url=self.cfg.stash.url, api_key=self.cfg.stash.api_key, timeout=5)
            c.RETRY_SLEEPS = ()  # no retries for cosmetic data
            self._client_meta = c
        return c

    def scenes(self, limit: int = 0):
        """Scenes in scope: the library path and the VR pull folders (see _scope_prefixes)."""
        out, seen = [], set()
        for prefix in self._scope_prefixes() or [None]:
            for s in self.client().iter_scenes(path_prefix=prefix):
                if str(s.id) in seen:
                    continue
                seen.add(str(s.id))
                out.append(s)
                if limit and len(out) >= limit:
                    return out
        return out

    def stats(self) -> dict:
        from ..failures import failure_log_for

        cache = EmbeddingCache(self.cfg.embedding.cache_dir)
        model = self._model_name()
        cached = len(cache.keys(model))
        return {
            "library_path": self.cfg.library.path or "(whole library)",
            "model": model,
            "cached_scenes": cached,
            "dino_model": self._active_dino_model(),
            "clip_model": self._active_clip_model(),
            "clip_cached": len(cache.keys(self._clip_name())),
            "device": self.cfg.embedding.device or "auto",
            "interval": self._active_sampling()[1],
            "mode": self._active_sampling()[0],
            "failures": len(failure_log_for(self.cfg)),
        }

    # --- active backbone/variant (GUI-saved, overriding config) -------------

    def _settings_path(self):
        import os
        from pathlib import Path

        return Path(os.environ.get("PEAKS_SETTINGS", "/config/settings.json"))

    def _settings(self) -> dict:
        """GUI-saved settings (currently the active DINOv2 backbone + CLIP
        variant). Cached; save_models() clears the cache."""
        if self._settings_cache is None:

            from .. import atomic

            path = self._settings_path()
            try:
                # a damaged file is repaired, or set aside (kept as settings.json.damaged-…) —
                # never read as {} and then saved over your settings
                self._settings_cache = atomic.read_json(path, default={}, set_aside=True) or {}
            except OSError:
                self._settings_cache = {}
            self._apply_tier_state(self._settings_cache)
        return self._settings_cache

    def _apply_tier_state(self, s: dict) -> None:
        """Retired and draining tiers (peaks.tiers): none, unless RETIRABLE names one."""
        from ..tiers import set_retired

        set_retired(s.get("retired_tiers") or [], s.get("draining_tiers") or [])

    def tier_state(self) -> dict:
        """What the UI needs to hide retired tiers and show the drain."""
        from ..tiers import draining, keeper_tiers, retired

        self._settings()
        return {"retired": list(retired()), "draining": list(draining()), "keepers": list(keeper_tiers()),
                "retired_note": self._settings().get("tier_retired_note") if retired() else None}

    @_settings_saver
    def set_tier_state(self, retired: list[str] | None = None, draining: list[str] | None = None) -> dict:
        """Change which tiers are retired / draining (by hand; Peaks also retires a
        drained tier on its own). Rows are rebuilt so O-counts read the new way."""
        from ..tiers import RETIRABLE

        s = dict(self._settings())
        if retired is not None:
            s["retired_tiers"] = [t for t in retired if t in RETIRABLE]
        if draining is not None:
            s["draining_tiers"] = [t for t in draining if t in RETIRABLE]
        self._save_settings_dict(s)
        return self.tier_state()

    def _save_settings_dict(self, s: dict) -> None:
        from .. import atomic

        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        self._apply_tier_state(s)
        self._tag_id_cache = {}
        # tiers and tag states are read into the rows: rebuild them from what's in
        # memory (no Stash, no disk) rather than dropping the list for the next page to wait on
        old = self.__dict__.get("_cat_cache")
        if old:
            with self._meta_lock:
                rows = [self._cat_row(r["scene_id"], self._meta.get(r["scene_id"], {})) for r in old[1]]
            self._cat_cache = (old[0], rows)
            self._cat_changed()
        else:
            self._cat_cache = None
        self._tier_preds = None

    @_settings_saver
    def _check_drained(self, rows: list[dict]) -> None:
        """Retire a draining tier once nothing is left in it (needs a real listing:
        an empty or keeper-less one never retires anything)."""
        import time as _t

        from ..tiers import draining

        drain = draining()
        if not drain or not any(r["tier"] in ("exceptionnelle", "legendaire") for r in rows):
            return
        done = [t for t in drain if not any(r["tier"] == t for r in rows)]
        if not done:
            return
        s = dict(self._settings())
        s["retired_tiers"] = sorted(set(s.get("retired_tiers") or []) | set(done))
        s["draining_tiers"] = [t for t in drain if t not in done]
        s["tier_retired_note"] = {"tiers": done, "at": _t.time()}
        self._save_settings_dict(s)

    # peak-level matching: represent a moment by the mean of its frames within a
    # window, not one midpoint frame. ON by default (steadier "find similar");
    # an explicit `peak_pool: false` in settings still wins.
    PEAK_POOL_WINDOW = 6.0  # seconds each side of the moment to average

    def _peak_pool_default(self) -> bool:
        return bool(self._settings().get("peak_pool", True))

    def _moment_query(self, idx, key: str, time: float, whole_peak: bool | None):
        """The query vector for a moment — pooled (whole-peak mean) or the single
        nearest frame. `whole_peak=None` uses the saved setting; True/False
        overrides it (the inline compare toggle)."""
        pool = self._peak_pool_default() if whole_peak is None else bool(whole_peak)
        if pool:
            return idx.vector_around(key, float(time), self.PEAK_POOL_WINDOW)
        return idx.vector_at(key, float(time))

    def _active_dino_model(self) -> str:
        return self._settings().get("dino_model") or self.cfg.embedding.dino_model

    def _active_clip_model(self) -> str:
        return self._settings().get("clip_model") or self.cfg.embedding.clip_model

    def _active_clip_pretrained(self) -> str:
        """Checkpoint paired to the active CLIP variant: the saved override maps
        to that variant's default weights; otherwise the configured pair."""
        from ..embedding import default_pretrained

        saved = self._settings().get("clip_model")
        if saved and saved != self.cfg.embedding.clip_model:
            return default_pretrained(saved)
        return self.cfg.embedding.clip_pretrained

    def get_models(self) -> dict:
        """Active models + the option lists, so the GUI can render the pickers
        and show whether the choice is a saved override or the container default."""
        s = self._settings()
        return {
            "dino_model": self._active_dino_model(),
            "clip_model": self._active_clip_model(),
            # curated to the top-tier backbones/variants the GUI offers; the
            # smaller models still validate (for env overrides) but aren't shown.
            "dino_options": ["dinov2_vitl14", "dinov2_vitg14", "dinov3_vitl16", "dinov3_vith16plus"],
            "clip_options": ["ViT-H-14"],
            "dino_saved": bool(s.get("dino_model")),
            "clip_saved": bool(s.get("clip_model")),
            "dino_default": self.cfg.embedding.dino_model,
            "clip_default": self.cfg.embedding.clip_model,
            "peak_pool": self._peak_pool_default(),
        }

    @_settings_saver
    def save_models(self, dino_model: str | None = None, clip_model: str | None = None,
                    peak_pool: bool | None = None) -> dict:
        """Persist the active DINOv2 backbone and/or CLIP variant to
        /config/settings.json so the *whole* pipeline (embed, score, search,
        megaboard) uses them — no container restart, no env vars.
        Validates against the known model lists; a blank value clears the
        override back to the container default."""

        from ..embedding import DINO_BACKBONES

        clip_opts = {"ViT-B-32", "ViT-L-14", "ViT-H-14"}
        s = dict(self._settings())
        backbone_changed = False
        if dino_model is not None:
            if dino_model and dino_model not in DINO_BACKBONES:
                raise ValueError(f"unknown DINO backbone: {dino_model}")
            backbone_changed = (dino_model or None) != s.get("dino_model")
            if dino_model:
                s["dino_model"] = dino_model
            else:
                s.pop("dino_model", None)
        clip_changed = False
        if clip_model is not None:
            if clip_model and clip_model not in clip_opts:
                raise ValueError(f"unknown CLIP variant: {clip_model}")
            clip_changed = (clip_model or None) != s.get("clip_model")
            if clip_model:
                s["clip_model"] = clip_model
            else:
                s.pop("clip_model", None)
        if peak_pool is not None:
            s["peak_pool"] = bool(peak_pool)  # query-time matching mode (no re-embed)
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        # a changed backbone means a different cache namespace / vector space,
        # so drop any built search indexes to force a clean rebuild. (A peak-pool
        # toggle is query-time only — no rebuild needed.)
        if backbone_changed:
            self._index = {}
        if clip_changed:  # the cached text embedder must match the new CLIP space
            with self._clip_lock:
                self._clip = None
        return self.get_models()

    # export/reel quality — governs the mixed-source RE-ENCODE canvas only
    # (uniform-source reels always stream-copy losslessly at native res/fps).
    _EXPORT_RES = {"1080": (1920, 1080), "1440": (2560, 1440), "2160": (3840, 2160)}

    def get_export_settings(self) -> dict:
        s = self._settings()
        return {
            "res": s.get("export_res", "1080"),
            "fps": s.get("export_fps", "30"),
            "codec": s.get("export_codec", "h264"),
            "res_options": ["1080", "1440", "2160", "source"],
            "fps_options": ["30", "60", "source"],
            "codec_options": ["h264", "hevc"],
        }

    @_settings_saver
    def save_export_settings(self, res=None, fps=None, codec=None) -> dict:
        """Persist reel export quality to settings.json (no re-embed / no index
        rebuild — it only affects export time)."""

        s = dict(self._settings())
        if res is not None:
            if res not in ("1080", "1440", "2160", "source"):
                raise ValueError(f"bad export resolution: {res}")
            s["export_res"] = res
        if fps is not None:
            if fps not in ("30", "60", "source"):
                raise ValueError(f"bad export fps: {fps}")
            s["export_fps"] = fps
        if codec is not None:
            if codec not in ("h264", "hevc"):
                raise ValueError(f"bad export codec: {codec}")
            s["export_codec"] = codec
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        return self.get_export_settings()

    # --- library sampling (persisted) ------------------------------------------
    # The sampling mode/interval the LIBRARY is embedded at. It used to live only
    # in config/env, while the Advanced form applied per-run overrides — so after
    # a page reload the form (and the scheduler, and Fix) silently fell back to
    # the config default, and one "Embed" click re-embedded the whole library at
    # the old density. Now it's a saved setting that every embed path follows,
    # and changing it goes through an explicit confirm (see /api/embed).

    _SAMPLING_MODES = ("sparse", "interval", "keyframes")

    def _active_sampling(self) -> tuple[str, float]:
        s = self._settings()
        mode = s.get("sampling_mode") or self.cfg.sampling.mode
        if mode not in self._SAMPLING_MODES:
            mode = self.cfg.sampling.mode
        try:
            iv = float(s.get("sampling_interval") or self.cfg.sampling.interval_seconds)
        except (TypeError, ValueError):
            iv = float(self.cfg.sampling.interval_seconds)
        if iv <= 0:
            iv = float(self.cfg.sampling.interval_seconds)
        return mode, iv

    def _active_signature(self) -> float:
        from ..sampling import sampling_signature

        return sampling_signature(*self._active_sampling())

    def get_sampling_settings(self) -> dict:
        mode, iv = self._active_sampling()
        s = self._settings()
        return {
            "mode": mode, "interval": iv,
            "saved": bool(s.get("sampling_mode") or s.get("sampling_interval")),
            "config_mode": self.cfg.sampling.mode,
            "config_interval": self.cfg.sampling.interval_seconds,
        }

    @_settings_saver
    def save_sampling_settings(self, mode=None, interval=None) -> dict:
        """Persist the library's sampling. Changing it makes every cached scene
        at other settings 'pending' — callers must confirm that (see
        `sampling_change_impact`)."""

        s = dict(self._settings())
        if mode is not None:
            if mode not in self._SAMPLING_MODES:
                raise ValueError(f"unknown sampling mode: {mode}")
            s["sampling_mode"] = mode
        if interval is not None:
            iv = float(interval)
            if iv <= 0:
                raise ValueError(f"interval must be > 0: {interval}")
            s["sampling_interval"] = iv
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        return self.get_sampling_settings()

    def sampling_change_impact(self, mode: str | None, interval: float | None,
                               model: str | None = None) -> dict:
        """Would an embed at (mode, interval) change the library's sampling, and
        how many already-cached scenes would it re-embed? `changes` is False when
        the run matches the saved setting (normal incremental / resume)."""
        from ..sampling import sampling_signature

        cur_mode, cur_iv = self._active_sampling()
        mode = mode or cur_mode
        iv = float(interval) if interval is not None else cur_iv
        new_sig = sampling_signature(mode, iv)
        cur_sig = sampling_signature(cur_mode, cur_iv)
        sigs = EmbeddingCache(self.cfg.embedding.cache_dir).signatures(model or self._model_name())
        reembed = sum(1 for v in sigs.values() if v is None or abs(v - new_sig) > 1e-6)
        return {
            "changes": abs(new_sig - cur_sig) > 1e-6,
            "from": {"mode": cur_mode, "interval": cur_iv},
            "to": {"mode": mode, "interval": iv},
            "cached": len(sigs), "reembed": reembed,
        }

    # smart clip length — the drift threshold is GUI-tunable (settings.json
    # overlay overriding config) so it can be eyeballed against the board live.
    def _clip_similarity(self) -> float:
        v = self._settings().get("clip_similarity")
        if v is None:
            return self.cfg.scoring.clip_similarity
        try:
            return float(v)
        except (TypeError, ValueError):
            return self.cfg.scoring.clip_similarity

    def get_clip_settings(self) -> dict:
        return {
            "similarity": round(self._clip_similarity(), 3),
            "min": self.cfg.scoring.min_duration,
            "max": self.cfg.scoring.max_duration,
        }

    @_settings_saver
    def save_clip_settings(self, similarity=None) -> dict:
        """Persist the moment-length drift threshold to settings.json. Applies to
        the next feed / board / reel build — no re-embed, no restart."""

        s = dict(self._settings())
        if similarity is not None:
            sim = float(similarity)
            if not (0.0 <= sim <= 1.0):
                raise ValueError(f"clip similarity must be between 0 and 1: {similarity}")
            s["clip_similarity"] = round(sim, 3)
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        return self.get_clip_settings()

    def _reel_target(self, profs: dict) -> tuple[int, int, int, str]:
        """(width, height, fps, codec) for the mixed-source re-encode canvas,
        from the saved export settings. 'source' picks the max across the clips
        (capped at 4K / 120fps); everything is scale-to-fit + padded to this so
        the concatenation stays valid."""
        es = self.get_export_settings()
        if es["res"] == "source":
            ws = [p[1] for p in profs.values() if p[1]]
            hs = [p[2] for p in profs.values() if p[2]]
            w = min(3840, max(ws)) if ws else 1920
            h = min(2160, max(hs)) if hs else 1080
        else:
            w, h = self._EXPORT_RES[es["res"]]
        w -= w % 2
        h -= h % 2
        if es["fps"] == "source":
            fps_vals = [p[3] for p in profs.values() if p[3]]
            fps = int(min(120, round(max(fps_vals)))) if fps_vals else 30
        else:
            fps = int(es["fps"])
        return max(2, w), max(2, h), max(1, fps), es["codec"]

    @staticmethod
    def _reel_vf(w: int, h: int, fps: int) -> str:
        return (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},format=yuv420p")

    @staticmethod
    def _encode_args(codec: str) -> list[str]:
        if codec == "hevc":
            return ["-c:v", "libx265", "-crf", "24", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", "-tag:v", "hvc1"]
        return ["-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p"]

    def schedule_settings(self) -> dict:
        """Current recurring-embed settings (settings.json overriding config).
        The web scheduler reads this live, so a UI change applies without a
        restart. `embed_hours` 0 = off."""
        s = self._settings()
        sc = self.cfg.schedule
        hours = float(s.get("embed_hours", sc.embed_hours) or 0.0)
        return {
            "embed_hours": hours,
            "embed_seconds": hours * 3600.0,
            "sync": bool(s.get("sync", sc.sync)),
            "prune": bool(s.get("prune", sc.prune)),
            "clip_new": bool(s.get("clip_new")),        # new scenes get the CLIP scan too, after the main one (watch.py)
        }

    @_settings_saver
    def save_schedule(self, embed_hours=None, sync=None, prune=None, clip_new=None) -> dict:
        """Persist recurring-embed settings to /config/settings.json."""

        s = dict(self._settings())
        if embed_hours is not None:
            s["embed_hours"] = max(0.0, float(embed_hours))
        if sync is not None:
            s["sync"] = bool(sync)
        if prune is not None:
            s["prune"] = bool(prune)
        if clip_new is not None:
            s["clip_new"] = bool(clip_new)
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        return self.schedule_settings()

    def embed_status(self) -> dict:
        """How much of the library is embedded — {embedded, total, pending} —
        the 'N new scenes not yet embedded' number. Counts `total` against the
        SAME scope `run_embed` works (scenes under `cfg.library.path`), so pending
        actually reaches 0 (the unscoped `scene_count()` could sit above the
        embeddable set forever). The scoped count is a paginated call, cached
        briefly. `total`/`pending` are None if Stash is unreachable."""
        import time as _t

        cache = EmbeddingCache(self.cfg.embedding.cache_dir)
        # count only scenes embedded at the library's CURRENT sampling — during a
        # re-embed (e.g. 8s → 2s) the old-density files still exist and used to
        # read as "5,818 / 5,822 embedded" while the job reported 0 done.
        sigs = cache.signatures(self._model_name())
        cur = self._active_signature()
        embedded = sum(1 for v in sigs.values() if v is not None and abs(v - cur) < 1e-6)
        stale = len(sigs) - embedded
        mode, iv = self._active_sampling()
        extra = {"stale": stale, "mode": mode, "interval": iv}
        total = None
        try:
            cached = getattr(self, "_scope_count_cache", None)
            now = _t.monotonic()
            cat = self.__dict__.get("_cat_cache")
            if cat:                                        # the scene list Peaks keeps current: no Stash paging
                total = len(cat[1])
            elif cached and now - cached[0] < 120:
                total = cached[1]
            else:
                total = len(self.scenes())
                self._scope_count_cache = (now, total)
        except Exception:  # noqa: BLE001 — Stash down
            total = None
        if total is None:
            return {"embedded": embedded, "total": None, "pending": None, **extra}
        embedded = min(embedded, total)  # clamp: orphan/out-of-scope keys never make pending<0
        return {"embedded": embedded, "total": total, "pending": max(0, total - embedded), **extra}

    # --- taste profiles (each = its own labels + Stash tag + model + feed) -----

    def list_profiles(self) -> list[str]:
        """All taste profiles — the default tag, any registered in settings.json,
        and any that already have labels — default first."""
        default = self.cfg.markers.tag_name
        reg = self._settings().get("profiles") or []
        profs = {default} | set(reg) | set(self._label_store().profiles())
        return sorted(profs, key=lambda p: (p != default, p.lower()))

    @_settings_saver
    def _write_profile_registry(self, names: list[str]) -> None:
        s = dict(self._settings())
        s["profiles"] = names
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s

    @_settings_saver
    def create_profile(self, name: str) -> list[str]:
        name = (name or "").strip()
        if not name:
            raise ValueError("empty profile name")
        reg = list(self._settings().get("profiles") or [])
        if name not in reg:
            reg.append(name)
            self._write_profile_registry(reg)
        return self.list_profiles()

    @_settings_saver
    def _drop_profile(self, name: str) -> None:
        self._write_profile_registry([p for p in (self._settings().get("profiles") or []) if p != name])

    def delete_profile(self, name: str, purge_apexes: bool = False) -> dict:
        """Delete a profile: drop it from the registry and erase its taste
        (labels + trained model; its Stash markers too when `purge_apexes`)."""
        if name == self.cfg.markers.tag_name:
            raise ValueError("can't delete the default profile")
        self._drop_profile(name)
        self.delete_taste(profile=name, purge_apexes=purge_apexes)
        self._invalidate_taste_caches()
        return {"profiles": self.list_profiles()}

    def _clip_name(self) -> str:
        """Cache/index name for the active CLIP variant (namespaced so a bigger
        model doesn't collide with an existing ViT-B-32 'clip' cache)."""
        from ..embedding import clip_cache_name

        return clip_cache_name(self._active_clip_model())

    def _model_name(self, alias: str | None = None) -> str:
        """Backbone-aware cache name for a channel, resolved against the *active*
        (GUI-saved) DINOv2 backbone / CLIP variant."""
        from ..embedding import canonical_name, clip_cache_name, dino_cache_name

        key = (alias or self.cfg.embedding.model).lower()
        if key in ("dino", "dinov2"):
            return dino_cache_name(self._active_dino_model())
        if key == "clip":
            return clip_cache_name(self._active_clip_model())
        return canonical_name(alias or self.cfg.embedding.model)

    def clip_span(self, key: str, time: float, model: str | None = None) -> tuple[float, float]:
        """(start, end) for playing the moment at (key, time): a smart, content-aware
        clip length — holds from the moment and grows until the frame drifts away
        (a shot change), clamped to [scoring.min_duration, scoring.max_duration].
        Shared by the feed, megaboard, and reels so 'moment length' is one notion.
        Falls back to a fixed clip when the scene isn't embedded."""
        sc = self.cfg.scoring
        try:
            idx = self.index(model or self._model_name())
        except Exception:  # noqa: BLE001 — no index yet → fixed fallback length
            fixed = min(sc.max_duration or 20.0, 20.0)
            return (round(float(time), 3), round(float(time) + fixed, 3))
        return idx.clip_span(
            key, float(time),
            similarity=self._clip_similarity(),   # GUI-tunable (settings.json overlay)
            min_dur=sc.min_duration,
            max_dur=(sc.max_duration or 0.0),
            interval=(self._active_sampling()[1] or 2.0),   # fallback only; per-scene step wins
        )

    def clip_spans(self, pairs) -> list[tuple[float, float]]:
        """`clip_span` for many (key, time) moments, each scene read once — a
        board pivot's thousands of moments no longer re-read a scene per moment."""
        pairs = list(pairs)
        if "clip_span" in self.__dict__ or getattr(type(self).clip_span, "__qualname__", "") != "Service.clip_span":
            return [self.clip_span(k, t) for k, t in pairs]   # a stand-in clip_span (tests) wins
        sc = self.cfg.scoring
        try:
            idx = self.index(self._model_name())
            many = idx.clip_spans
        except Exception:  # noqa: BLE001 — no index (or a stand-in): one at a time
            return [self.clip_span(k, t) for k, t in pairs]
        return many(
            pairs, similarity=self._clip_similarity(), min_dur=sc.min_duration,
            max_dur=(sc.max_duration or 0.0), interval=(self._active_sampling()[1] or 2.0),
        )

    def _embedder(self, model: str | None = None):
        """Build the embedder for `model`, using the *active* backbone/variant
        (a GUI-saved choice in /config/settings.json overriding config). The
        embedder namespaces its own cache from the variant, so the whole
        pipeline stays self-consistent with the active choice."""
        from ..embedding import get_embedder

        name = model or self.cfg.embedding.model
        kwargs = {"device": self.cfg.embedding.device} if self.cfg.embedding.device else {}
        canon = canonical_name(name)
        if canon == "clip":
            kwargs["model_name"] = self._active_clip_model()
            kwargs["pretrained"] = self._active_clip_pretrained()
        elif canon == "dinov2":
            kwargs["model_name"] = self._active_dino_model()
        return self.gpu.guard(get_embedder(name, **kwargs))      # every batch through the GPU lease

    # --- embed / score (job targets) ----------------------------------------

    @gpu_owned("embed", "Embedding")
    def run_embed(
        self,
        job=None,
        limit: int = 0,
        *,
        model: str | None = None,
        mode: str | None = None,
        interval: float | None = None,
        hwaccel: str | None = None,
        pipeline: str | None = None,
        workers: int | None = None,
        scene_timeout: float | None = None,
        batch_size: int | None = None,
        scene_ids: set[str] | None = None,
        should_skip=None,
    ) -> dict:
        """One incremental embed pass (skips already-cached scenes). With
        `scene_ids`, only those scenes are considered (the ingest of new files);
        `should_skip(scene)` can drop one on the way ("skip") or ask again later
        ("wait") — scenes you reject while the ingest runs.

        Every keyword overrides the corresponding config value for this run
        only — so the web UI can pick the model (e.g. a CLIP pass) or tweak
        sampling without touching container env vars. `None` means "use the
        configured default". An empty-string `hwaccel` explicitly forces CPU
        decode (distinct from `None`)."""
        from ..failures import failure_log_for
        from ..pipeline import embed_library, scene_key
        from ..sampling import FrameSampler

        s, e = self.cfg.sampling, self.cfg.embedding
        log = (job.log if job else print)
        lib_mode, lib_iv = self._active_sampling()   # the library's saved sampling
        sampler = FrameSampler(
            interval_seconds=(lib_iv if interval is None else interval),
            mode=(lib_mode if mode is None else mode),
            hwaccel=(s.hwaccel if hwaccel is None else hwaccel),
            pipeline=(s.pipeline if pipeline is None else pipeline),
            scene_timeout=(s.scene_timeout if scene_timeout is None else scene_timeout),
        )
        sampler.vr_test = self.is_vr_path            # VR files: sampled at the left eye's centre…
        sampler.vr_interval = self.VR_EMBED_INTERVAL   # …a frame every 10 s (long 8K files)
        embedder = self._embedder(model)
        n_workers = e.workers if workers is None else workers
        n_batch = e.batch_size if batch_size is None else batch_size
        if batch_size is None:                               # the configured size is the floor: free VRAM may allow more
            from ..embedding import pick_batch

            n_batch = pick_batch(n_batch)
        cache = EmbeddingCache(e.cache_dir)
        # Only work the scenes that AREN'T already embedded (at this sampling
        # signature), so progress reflects real work — "N of the new ones", not a
        # re-scan from the top of the whole library. `limit` caps new scenes.
        signature = getattr(sampler, "interval_signature", sampler.interval)
        scanned = self.scenes()
        if scene_ids is not None:
            scanned = [sc for sc in scanned if str(sc.id) in scene_ids]
        sigs = None
        if hasattr(cache, "signatures"):                   # one pass over the folder (memoized by mtime)…
            sigs = cache.signatures(embedder.name)
            pending = [sc for sc in scanned
                       if (sv := sigs.get(scene_key(sc))) is None or abs(float(sv) - signature) >= 1e-6]
        else:                                              # …(a stand-in cache: the per-scene check)
            pending = [sc for sc in scanned
                       if not cache.has(scene_key(sc), embedder.name, interval=signature)]
        # flat scenes first: a new ingest is never held up behind the VR backlog
        pending.sort(key=lambda sc: self.is_vr_path(getattr(sc, "path", "") or ""))
        if limit:
            pending = pending[:limit]
        total = len(pending)
        if job:
            job.progress = {"total": total, "done": 0}
            log(
                f"embed: {total} new · {len(scanned) - len(pending)} already embedded "
                f"· {len(scanned)} in scope · model={embedder.name} · mode={sampler.mode} "
                f"· interval={sampler.interval:g}s · hwaccel={sampler.hwaccel or 'off'} "
                f"· workers={n_workers} · batch={n_batch}"
            )

        if should_skip is None:
            should_skip = self._skip_rejected

        def _log(msg):
            log(msg)
            if job and msg.startswith("  - scene "):         # dropped: there's one less to do
                job.progress["total"] = max(job.progress.get("done", 0), job.progress["total"] - 1)
            if job:
                job.progress["done"] = (
                    job.progress.get("done", 0) + (1 if msg.lstrip().startswith("+") else 0)
                )
            if msg.lstrip().startswith("+") and embedder.name == self._model_name():
                self._grow_index(embedder.name)        # a long pass: what's done so far shows up on the pages

        decoding: dict = {}

        def on_scene(what, sc):            # which scenes are decoding now: progress only counts finished ones
            if what == "start":
                decoding[str(sc.id)] = time.time()
            else:
                decoding.pop(str(sc.id), None)
            if job:
                job.progress["decoding"] = dict(decoding)

        # new to the main model (not just done again at another sampling): owed the CLIP scan. On the
        # list before the work starts, so a crash halfway doesn't lose the ones that were done
        new = {str(sc.id): scene_key(sc) for sc in pending if scene_key(sc) not in sigs} if sigs is not None and self._clip_follows(embedder.name) else {}
        self.add_clip_followup(new)
        self._embed_live = True
        try:
            stats = embed_library(
                pending, sampler, embedder, cache,
                batch_size=n_batch,
                workers=n_workers,
                total=total, log=_log, on_scene=on_scene,
                failure_log=failure_log_for(self.cfg),
                should_stop=(lambda: job.cancelled) if job else None,
                should_skip=should_skip,
            )
        finally:
            self._embed_live = False
            if new:                            # stopped, rejected or failed: they come back when the main model has them
                have = cache.signatures(embedder.name)
                self.drop_clip_followup(i for i, k in new.items() if k not in have)
        if embedder.name == self._clip_name() and hasattr(cache, "signatures"):
            have = cache.signatures(embedder.name)
            self.drop_clip_followup(str(sc.id) for sc in scanned if scene_key(sc) in have)
        if stats.get("skipped_rejected"):
            self._note_rejects_skipped("embed", stats["skipped_rejected"])
        if stats.get("embedded"):              # nothing new → keep the loaded index warm
            self.refresh_index_soon(embedder.name)
        # deleted-from-Stash scenes can't ever embed — drop them from the failure
        # log so the count reaches 0 on its own (they're gone from `scanned` too,
        # so they're never re-attempted).
        try:
            rec = self.reconcile_failures()
            pruned = rec["dropped"]
            if pruned:
                log(f"cleaned up {pruned} failure-log entr{'y' if pruned == 1 else 'ies'} that can't matter "
                    f"any more ({', '.join(f'{v} {k}' for k, v in rec['reasons'].items() if v)})")
                stats["failures_pruned"] = pruned
        except Exception:  # noqa: BLE001 — cleanup is best-effort, never fail the embed
            pass
        return stats

    def run_score(
        self,
        job=None,
        tag: str | None = None,
        write: bool = False,
        *,
        high: float | None = None,
        low: float | None = None,
        reduce: str | None = None,
        max_duration: float | None = None,
        normalize: str | None = None,
    ) -> dict:
        """Score cached scenes into apex segments; write markers when asked.

        `high`/`low`/`reduce` override the configured scoring for this run only
        (so thresholds can be tuned from the GUI). A dry run (write=False) also
        logs a calibration read-out — the actual frame-score distribution — so
        you can pick thresholds that match your library instead of guessing. On
        a write run the megaboard playlist is rebuilt automatically."""
        from dataclasses import replace
        from pathlib import Path

        from ..classifier import TasteClassifier
        from ..pipeline import (
            load_references,
            resolve_references_dir,
            safe_tag,
            score_library,
        )
        from ..scoring import make_similarity_scorer

        log = (job.log if job else print)
        tag = tag or self.cfg.markers.tag_name
        cache = EmbeddingCache(self.cfg.embedding.cache_dir)
        model = self._model_name()

        overrides = {
            k: v
            for k, v in {
                "high": high, "low": low,
                "max_duration": max_duration, "normalize": normalize,
            }.items()
            if v is not None
        }
        scoring = replace(self.cfg.scoring, **overrides) if overrides else self.cfg.scoring

        model_path = Path(self.cfg.modeling.dir) / f"{safe_tag(tag)}.pkl"
        if model_path.exists():
            clf = TasteClassifier.load(model_path)
            score_frames = clf.predict_proba
            log(f"scoring with model {model_path.name}")
        else:
            refs_dir = resolve_references_dir(self.cfg.scoring.references_dir, tag)
            with self.gpu.owner("score", job, "Writing markers"):    # a model on the GPU: hold the lease
                embedder = get_embedder_for_references(self.cfg)
                refs = load_references(embedder, refs_dir)
                del embedder
            score_frames = make_similarity_scorer(refs, reduce or self.cfg.scoring.reduce)
            log(f"scoring with {refs.shape[0]} references from {refs_dir}")

        if not write:
            self._log_score_calibration(cache, model, score_frames, scoring, log)

        client = self.client() if write else None
        stats = score_library(
            self.scenes(), cache, model, score_frames, scoring,
            client=client, tag_name=tag, write=write, log=log,
            should_stop=(lambda: job.cancelled) if job else None,
        )
        if write:
            pl = self.run_playlist(tags=[tag], log=log)
            stats["playlist"] = pl["count"]
        return stats

    def _log_score_calibration(
        self, cache, model, score_frames, scoring, log, sample: int = 300
    ) -> None:
        """Report the real frame-score distribution so thresholds aren't a
        guess. This is the antidote to a silent "0 segments": it shows whether
        anything reaches `high`, and suggests values that would."""
        import random

        import numpy as np

        from ..scoring import normalize_scores, smooth

        keys = cache.keys(model)
        if not keys:
            log(f"  (no cached embeddings for model '{model}' — embed first)")
            return
        pick = keys if len(keys) <= sample else random.Random(0).sample(keys, sample)
        chunks = []
        for k in pick:
            try:
                _, vecs, _ = cache.load(k, model)
            except Exception:
                continue
            if vecs.shape[0] == 0:
                continue
            s = normalize_scores(score_frames(vecs), getattr(scoring, "normalize", "none"))
            chunks.append(smooth(np.asarray(s, dtype=np.float32), scoring.smooth_window))
        if not chunks:
            return
        arr = np.concatenate(chunks)

        def p(q):
            return float(np.percentile(arr, q))

        over = float((arr >= scoring.high).mean())
        sug_high, sug_low = round(p(99.0), 3), round(p(97.0), 3)
        log(
            f"  calibration · {len(pick)} scenes / {arr.size} frames "
            f"(normalize={getattr(scoring, 'normalize', 'none')}):"
        )
        log(
            f"    frame score  p50={p(50):.3f}  p90={p(90):.3f}  "
            f"p99={p(99):.3f}  max={float(arr.max()):.3f}"
        )
        log(
            f"    current high={scoring.high} low={scoring.low} "
            f"→ {over * 100:.2f}% of frames qualify"
        )
        if over == 0:
            log(
                f"    ⚠ nothing reaches high={scoring.high}. Try high≈{sug_high} "
                f"low≈{sug_low} in Score → Advanced (or lower further)."
            )
        else:
            log(f"    (to tighten/loosen, try high≈{sug_high} low≈{sug_low})")

    def export_reel(
        self, job=None, tag: str | None = None, limit: int | None = None, name: str | None = None
    ) -> dict:
        """Concatenate a tag's saved moments into one video via `_build_reel`
        (lossless stream-copy when the sources are uniform, re-encode to a common
        1080p30 format when they're mixed). `limit` caps the clip count — None ⇒
        the default cap, 0 ⇒ every saved moment (can be very large)."""
        import os
        import time as _t
        from pathlib import Path

        log = (job.log if job else print)
        tag = tag or self.cfg.markers.tag_name
        client = self.client()
        apexes = [m for m in client.iter_markers_by_tag(tag) if m["scene_id"]]
        n_all = len(apexes)
        cap = self.REEL_DEFAULT_CAP if limit is None else int(limit)
        if cap and cap > 0 and n_all > cap:
            apexes = apexes[:cap]
            log(f"exporting the {cap} most recent of {n_all} '{tag}' moments (raise the cap to export all)")
        if not apexes:
            log(f"no '{tag}' markers to export")
            return {"clips": 0}

        details = client.scene_details(sorted({a["scene_id"] for a in apexes}))
        specs = []
        for a in apexes:
            path = (details.get(str(a["scene_id"])) or {}).get("path")
            if not path:
                continue
            start = float(a["seconds"])
            end = float(a["end_seconds"]) if a.get("end_seconds") else start + 15.0
            specs.append({"path": path, "start": start, "end": end, "scene_id": a["scene_id"]})

        exports = Path(os.environ.get("PEAKS_EXPORT_DIR", "/config/exports"))
        exports.mkdir(parents=True, exist_ok=True)
        name = _safe_reel_name(name or f"reel-{tag}-{_t.strftime('%Y%m%d-%H%M%S')}") + ".mp4"
        out = exports / name
        res = self._build_reel(specs, out, job=job, log=log)
        res["name"] = name
        return res

    def export_performer(self, job=None, name=None, performer_id=None,
                         count: int = 300) -> dict:
        """One video of a performer's top `count` taste moments. Gathers a
        generous candidate pool (many moments per scene), then MMR-selects the
        final `count` via `_diversify` so the reel is quality-proportional and
        varied rather than flat: scenes with more distinct on-taste content
        contribute more, near-duplicate frames are suppressed, and no single scene
        dominates. Reuses `_build_reel` for the cut+join, so it honors the
        export-quality settings (mixed scenes → re-encode). Each moment becomes a
        smart, content-aware clip (`clip_span`: hold from the moment until the frame
        drifts), and clips play in the MMR order — dissimilar moments interleaved
        across the whole reel."""
        log = (job.log if job else print)
        # Generous pool: up to 40 moments/scene so rich scenes aren't pre-truncated
        # (like the endless channel), best-first by taste, capped so MMR stays fast.
        pool_count = max(count * 5, 1500)
        r = self.performer_best(name=name, performer_id=performer_id,
                                count=pool_count, per_scene=40)
        pname = r.get("performer") or name or "performer"
        pool = r.get("hits") or []
        if not pool:
            log(f"no moments found for {pname}")
            return {"clips": 0, "performer": pname}
        res = self._export_pool(job, pool, count, label=f"{pname}-best",
                                what=f"performer reel: {pname}")
        res["performer"] = pname
        return res

    def _export_pool(self, job, pool: list, count: int, *, label: str, what: str) -> dict:
        """Shared reel tail for performer and tier reels: MMR-select `count`
        diverse moments from a best-first `pool`, cut each to its smart clip span,
        and encode via `_build_reel` (export-quality settings apply)."""
        import os
        import time as _t
        from pathlib import Path

        log = (job.log if job else print)
        model = self._model_name()
        # MMR select+order: quality-proportional, de-duplicated, interleaved for
        # variety (order_all so short pools still get reordered, not left in score
        # order). Honors the configured feed diversity, floored so an explicitly
        # "diverse" reel stays diverse even if the feed knob is globally off.
        diversity = self.cfg.modeling.feed_diversity or 0.3
        hits = self._diversify(pool, model, count, diversity, order_all=True)
        details = self.client().scene_details(sorted({str(h.scene_id) for h in hits if h.scene_id}))
        specs = []
        for h in hits:                    # keep the MMR order → interleaved reel
            d = details.get(str(h.scene_id)) or {}
            path = d.get("path")
            if not path:
                continue
            dur = float(d.get("duration") or 0) or None
            # smart, content-aware length: hold from the moment until the frame
            # drifts (a shot change), clamped to scoring min/max — same notion of
            # "moment" the feed and megaboard now use.
            start, end = self.clip_span(h.key, float(h.time), model)
            start = max(0.0, start)
            if dur:                       # keep the clip inside the scene
                end = min(end, dur)
                start = min(start, max(0.0, dur - 1.0))
            specs.append({"path": path, "start": start, "end": end, "scene_id": h.scene_id})

        exports = Path(os.environ.get("PEAKS_EXPORT_DIR", "/config/exports"))
        exports.mkdir(parents=True, exist_ok=True)
        fname = _safe_reel_name(f"reel-{label}-{_t.strftime('%Y%m%d-%H%M%S')}") + ".mp4"
        log(f"{what} — {len(specs)} diverse moments (target {count}, "
            f"from a pool of {len(pool)})")
        res = self._build_reel(specs, exports / fname, job=job, log=log)
        res["name"] = fname
        return res

    # --- tiers on the board / in reels ---------------------------------------------

    def _moment_pool_for_scenes(self, scene_ids: list[str], per_scene: int, count: int) -> list:
        """Best-first moments across an arbitrary scene set — taste-ranked when a
        taste exists, else a time-spread sample (same rule as performer_best)."""
        model = self._model_name()
        top = self._top_taste_moments_for_scenes(scene_ids, per_scene, model)
        if top is not None:          # the trained model's picks (same scorer as For You)
            return top[:count]
        try:
            qvec, _, _ = self._taste_centroid(model)
        except Exception:  # noqa: BLE001 — no taste / Stash markers unreachable
            qvec = None
        if qvec is None:
            hits = self._moments_for_scenes(scene_ids, per_scene=per_scene)
        else:
            hits = self._ranked_moments_for_scenes(scene_ids, qvec, per_scene=per_scene, model=model)
        return hits[:count]

    def _top_taste_moments_for_scenes(self, scene_ids, per_scene: int, model: str,
                                      spacing: float = 10.0):
        """Each scene's `per_scene` best moments by your trained taste model
        (at least `spacing` s apart), best-first across all of them. None when
        there's no trained model yet (callers fall back to the centroid)."""
        from ..search import Hit

        if self._taste_model(self.cfg.markers.tag_name, model) is None:
            return None
        scores, by = self._taste_scores(model, wait=False)   # never hold a channel hostage
        if scores is None or by != "classifier":
            return None
        idx = self.index(model)
        sid_key: dict[str, str] = {}
        for k, m in idx.key_meta.items():
            if m.get("scene_id") is not None:
                sid_key.setdefault(str(m["scene_id"]), k)
        hits: list = []
        for sid in scene_ids:
            span = idx._key_rows.get(sid_key.get(str(sid), ""))
            if not span or span[1] <= span[0]:
                continue
            start, end = span
            picked: list[int] = []
            for j in np.argsort(-scores[start:end]):
                i = start + int(j)
                if all(abs(float(idx.times[i]) - float(idx.times[p])) >= spacing for p in picked):
                    picked.append(i)
                    if len(picked) >= per_scene:
                        break
            hits += [Hit(scene_id=idx.scene_ids[i], key=idx.keys[i],
                         time=float(idx.times[i]), score=float(scores[i])) for i in picked]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits

    def taste_scores_for(self, items) -> dict:
        """Taste score per (scene_id, seconds): the nearest indexed frame's score
        from the library-wide `_taste_scores` (cached — no model call per item).
        None for a moment that isn't embedded."""
        model = self._model_name()
        scores, by = self._taste_scores(model, wait=False)
        if scores is None:
            return {"scores": [None] * len(items), "scored_by": by}
        idx = self.index(model)
        sid_key: dict[str, str] = {}
        for k, m in idx.key_meta.items():
            if m.get("scene_id") is not None:
                sid_key.setdefault(str(m["scene_id"]), k)
        out = []
        for sid, t in items:
            key = sid_key.get(str(sid))
            r = self._row_at(idx, key, float(t)) if key else None
            out.append(None if r is None else round(float(scores[r]), 4))
        return {"scores": out, "scored_by": by}

    @staticmethod
    def _parse_tiers(tiers) -> list[str]:
        from ..tiers import keeper_tiers

        want = [t for t in (tiers.split(",") if isinstance(tiers, str) else (tiers or [])) if t]
        bad = [t for t in want if t not in keeper_tiers()]
        if bad or not want:
            raise ValueError(f"tiers must be among {', '.join(keeper_tiers())}")
        return want

    def tier_label(self, tiers) -> str:
        names = self.tier_display_names()
        return " + ".join(names[t] for t in self._parse_tiers(tiers))

    def tier_scene_ids(self, tiers) -> list[str]:
        want = set(self._parse_tiers(tiers))
        return [r["scene_id"] for r in self._catalogue_all() if r["tier"] in want]

    def tier_board(self, tiers, count: int = 3000, per_scene: int = 4) -> dict:
        """Megaboard supply for chosen tiers: each tier scene's best moments.
        `tiers="unreviewed"` is the discovery channel — the best moments of the
        scenes you haven't graded yet (not rejected, not graded).
        `tiers="unsaved"`: every scene (any grade but rejected) you haven't
        saved a moment in yet — their best moments, to find one worth saving."""
        if tiers == "unreviewed":
            sids = [r["scene_id"] for r in self._catalogue_all() if r["tier"] == "unreviewed"]
            label = "Unreviewed — best moments"
        elif tiers == "unsaved":
            saved = {str(m["scene_id"]) for m in self._saved_markers(self.cfg.markers.tag_name)
                     if m.get("scene_id")}
            sids = [r["scene_id"] for r in self._catalogue_all()
                    if r["tier"] != "rejected" and r["scene_id"] not in saved]
            label = "No saved moments yet"
        else:
            sids = self.tier_scene_ids(tiers)
            label = self.tier_label(tiers)
        return {"hits": self._moment_pool_for_scenes(sids, per_scene, count),
                "scenes": len(sids), "label": label}

    def export_tiers(self, job=None, tiers="legendaire", count: int = 300) -> dict:
        """One reel of the best moments across every scene in the chosen tiers."""
        log = (job.log if job else print)
        label = self.tier_label(tiers)
        sids = self.tier_scene_ids(tiers)
        pool = self._moment_pool_for_scenes(sids, per_scene=40, count=max(count * 5, 1500))
        if not pool:
            log(f"no embedded moments in {label}")
            return {"clips": 0, "tiers": label}
        res = self._export_pool(job, pool, count, label=label.replace(" + ", "+"),
                                what=f"tier reel: {label} ({len(sids)} scenes)")
        res["tiers"] = label
        return res

    # --- reel builder: probe → stream-copy if uniform, else normalize --------

    def _probe_av(self, path: str) -> tuple:
        """(vcodec, w, h, fps, pixfmt, acodec, arate, ach) for a source file via
        ffprobe; cached per path. vcodec/acodec are None when absent — the whole
        tuple drives the 'are all clips compatible for stream-copy?' decision."""
        import json
        import subprocess

        if path in self._av_probe_cache:
            return self._av_probe_cache[path]
        prof: tuple = (None, None, None, 0.0, None, None, 0, 0)
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path],
                capture_output=True,
            )
            data = json.loads(r.stdout or b"{}")
            streams = data.get("streams", [])
            vs = next((s for s in streams if s.get("codec_type") == "video"), {})
            aud = next((s for s in streams if s.get("codec_type") == "audio"), {})

            def _fps(s):
                fr = s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/0"
                try:
                    n, d = fr.split("/")
                    return round(float(n) / float(d), 2) if float(d) else 0.0
                except Exception:  # noqa: BLE001
                    return 0.0

            prof = (
                vs.get("codec_name"), vs.get("width"), vs.get("height"), _fps(vs), vs.get("pix_fmt"),
                aud.get("codec_name"), int(aud.get("sample_rate") or 0), int(aud.get("channels") or 0),
            )
        except Exception:  # noqa: BLE001 — probe failure → treat as unknown (forces re-encode)
            pass
        self._av_probe_cache[path] = prof
        return prof

    # re-encode canvas for mixed-source reels: everything padded to this so the
    # concatenated file has one constant resolution/fps/pixfmt (concat -c copy
    # is only valid across identical stream params); the exact target comes from
    # the export-quality settings via _reel_target().

    def _build_reel(self, specs: list[dict], out, job=None, log=print) -> dict:
        """Cut each {path,start,end} and join into one valid video. If every
        source shares the same codec/res/fps/pixfmt/audio, stream-copy (fast,
        lossless); otherwise re-encode each clip to a common canvas (from the
        export-quality settings) so the concatenation is well-formed (the
        mixed-source case that previously produced a corrupt, speed-varying
        file). Validates the output and raises on a malformed result instead of
        reporting success."""
        import os
        import subprocess
        import tempfile
        from pathlib import Path

        out = Path(out)
        distinct = {sp["path"] for sp in specs if sp.get("path")}
        profs = {p: self._probe_av(p) for p in distinct}
        uniform = (
            len({profs[p] for p in distinct}) == 1
            and next(iter(profs.values()), (None,))[0] is not None
        ) if distinct else False
        mode = "copy" if uniform else "reencode"
        tw, th, tfps, tcodec = self._reel_target(profs)
        vf, venc = self._reel_vf(tw, th, tfps), self._encode_args(tcodec)
        log(f"reel: {len(specs)} clip(s) from {len(distinct)} file(s) — "
            + ("uniform sources → lossless stream-copy" if uniform
               else f"mixed sources → re-encoding to {tw}x{th} {tfps}fps "
                    f"{'H.265' if tcodec == 'hevc' else 'H.264'}/AAC"))
        if job:
            job.progress = {"total": len(specs), "done": 0}

        expected = 0.0
        with tempfile.TemporaryDirectory() as td:
            segs: list[str] = []
            for i, sp in enumerate(specs):
                if job and job.cancelled:
                    log(f"  ⏹ stop requested — halting after {len(segs)} clips")
                    break
                path, start, end = sp.get("path"), float(sp["start"]), float(sp["end"])
                if not path or not os.path.exists(path):
                    log(f"  ! scene {sp.get('scene_id')}: file missing — skipped")
                    continue
                seg = os.path.join(td, f"seg{i:05d}.ts")
                if mode == "copy":
                    cmd = ["ffmpeg", "-y", "-ss", f"{start:g}", "-to", f"{end:g}", "-i", path,
                           "-c", "copy", "-avoid_negative_ts", "make_zero", "-f", "mpegts", seg]
                elif profs.get(path, (None,) * 8)[5] is not None:  # source has audio
                    cmd = ["ffmpeg", "-y", "-ss", f"{start:g}", "-to", f"{end:g}", "-i", path,
                           "-vf", vf, *venc,
                           "-c:a", "aac", "-ar", "48000", "-ac", "2", "-f", "mpegts", seg]
                else:  # no audio → synth a silent track so the join stays continuous
                    cmd = ["ffmpeg", "-y", "-ss", f"{start:g}", "-to", f"{end:g}", "-i", path,
                           "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                           "-map", "0:v:0", "-map", "1:a:0", "-shortest",
                           "-vf", vf, *venc,
                           "-c:a", "aac", "-ar", "48000", "-ac", "2", "-f", "mpegts", seg]
                r = subprocess.run(cmd, capture_output=True)
                if r.returncode == 0 and os.path.exists(seg) and os.path.getsize(seg) > 0:
                    segs.append(seg)
                    expected += max(0.0, end - start)
                    if job:
                        job.progress["done"] = len(segs)
                    log(f"  + clip {len(segs)}: scene {sp.get('scene_id')} {start:.0f}-{end:.0f}s")
                else:
                    log(f"  ! scene {sp.get('scene_id')} clip failed — skipped"
                        + (": " + r.stderr.decode("replace")[-160:] if r.stderr else ""))
            if not segs:
                log("no clips extracted")
                return {"clips": 0}
            listf = os.path.join(td, "list.txt")
            with open(listf, "w") as f:
                for s in segs:
                    f.write(f"file '{s}'\n")
            cc = subprocess.run(
                ["ffmpeg", "-y", "-fflags", "+genpts", "-f", "concat", "-safe", "0",
                 "-i", listf, "-c", "copy", "-movflags", "+faststart", str(out)],
                capture_output=True,
            )
            if cc.returncode != 0:
                raise RuntimeError("concat failed: " + cc.stderr.decode("replace")[-300:])
        self._validate_reel(out, expected, log=log)
        size = out.stat().st_size if out.exists() else 0
        log(f"reel: {len(segs)} clips → {out} ({size // 1_000_000} MB, {mode})")
        return {"clips": len(segs), "path": str(out), "bytes": size, "mode": mode}

    def _validate_reel(self, out, expected_secs: float, log=print) -> None:
        """ffprobe the finished reel and fail loudly on a malformed result —
        ffmpeg's concat exits 0 even when the joined stream is broken, so this is
        the real gate. Checks there's a video stream and the duration is in the
        right ballpark (loose, to tolerate keyframe pre-roll)."""
        import json
        import subprocess

        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
             "-of", "json", str(out)],
            capture_output=True,
        )
        try:
            data = json.loads(r.stdout or b"{}")
        except Exception:  # noqa: BLE001
            data = {}
        vids = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
        dur = float((data.get("format") or {}).get("duration") or 0.0)
        if not vids:
            raise RuntimeError("export validation failed: no video stream in the output")
        if expected_secs and dur and not (0.5 * expected_secs <= dur <= 1.5 * expected_secs):
            raise RuntimeError(
                f"export validation failed: duration {dur:.0f}s is far off the expected "
                f"~{expected_secs:.0f}s — the file is likely malformed"
            )
        log(f"  ✓ validated: {dur:.0f}s, {len(vids)} video stream(s)")

    def export_collection(
        self, job=None, name: str = "", limit: int = 200
    ) -> dict:
        """Concatenate a saved collection's clips into one downloadable video via
        `_build_reel` (lossless stream-copy when the sources are uniform, else
        re-encode to a common 1080p30 format). Highest-scoring moments first,
        capped at `limit` so a giant collection can't kick off a huge render."""
        import os
        from pathlib import Path

        log = (job.log if job else print)
        coll = self.load_collection(name)
        if not coll or not coll.get("apexes"):
            log(f"no collection '{name}' to export")
            return {"clips": 0}
        apexes = sorted(coll["apexes"], key=lambda a: a.get("score", 0), reverse=True)
        if limit:
            apexes = apexes[:limit]
        apexes = [a for a in apexes if a.get("scene_id")]

        details = self.client().scene_details(sorted({str(a["scene_id"]) for a in apexes}))
        specs = []
        for a in apexes:
            path = (details.get(str(a["scene_id"])) or {}).get("path")
            if not path:
                continue
            start = float(a.get("start") or 0)
            end = float(a["end"]) if a.get("end") else start + float(a.get("duration") or 20)
            specs.append({"path": path, "start": start, "end": end, "scene_id": a["scene_id"]})

        exports = Path(os.environ.get("PEAKS_EXPORT_DIR", "/config/exports"))
        exports.mkdir(parents=True, exist_ok=True)
        safe = _safe_reel_name(Path(name).stem) + ".mp4"
        out = exports / safe
        res = self._build_reel(specs, out, job=job, log=log)
        res["name"] = safe
        return res

    def reels(self) -> list[dict]:
        """List exported reels (newest first)."""
        import os
        from pathlib import Path

        exports = Path(os.environ.get("PEAKS_EXPORT_DIR", "/config/exports"))
        if not exports.is_dir():
            return []
        files = [p for p in exports.glob("*.mp4") if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return [{"name": p.name, "bytes": p.stat().st_size} for p in files]

    def reel_path(self, name: str) -> str | None:
        """Absolute path of an export, or None if the name escapes the dir."""
        import os
        from pathlib import Path

        exports = Path(os.environ.get("PEAKS_EXPORT_DIR", "/config/exports")).resolve()
        p = (exports / _safe_reel_name(Path(name).stem)).with_suffix(".mp4")
        return str(p) if p.exists() and exports in p.resolve().parents else None

    # --- saved collections (named boards of moments) -------------------------

    def _collections_dir(self):
        import os
        from pathlib import Path

        return Path(os.environ.get("PEAKS_COLLECTIONS_DIR", "/config/collections"))

    def save_collection(
        self, name: str, apexes: list, query: str | None = None,
        params: dict | None = None, live: bool = False, source: dict | None = None,
    ) -> dict:
        import json

        d = self._collections_dir()
        d.mkdir(parents=True, exist_ok=True)
        safe = _safe_reel_name(name)
        data = {"name": name, "count": len(apexes), "apexes": apexes}
        if query:
            data["query"] = query          # remembered for a future "refresh"
        if params:
            data["params"] = params
        if live and source:                # a live playlist re-derives from its source
            data["live"] = True
            data["source"] = source
        atomic.write_text((d / f"{safe}.json"), json.dumps(data))
        return {"name": name, "safe": safe, "count": len(apexes), "live": bool(live and source)}

    def derive_collection(self, name: str):
        """Re-run a live playlist's saved source spec → fresh Hits (newest taste /
        library). None when the playlist isn't live or doesn't exist."""
        c = self.load_collection(name)
        if not c or not c.get("live"):
            return None
        s = c.get("source") or {}
        kind = s.get("kind")
        try:
            if kind == "performer":
                q = s.get("query") or None
                r = self.performer_best(
                    performer_id=s.get("id"), name=s.get("name"), scene_id=s.get("scene_id"),
                    count=1500, per_scene=40, query=q, spread=(q is None),
                )
                return r["hits"]
            if kind == "search":
                return self.search_text(
                    s.get("q", ""), top_k=int(s.get("top_k") or 300),
                    taste=bool(s.get("taste")), per_scene=int(s.get("per") or 3),
                    min_score=(s.get("min") or None), neg_weight=float(s.get("neg") or 0.5),
                )
            if kind == "foryou":
                return self.board_pool(count=int(s.get("count") or 1500))["hits"]
            if kind == "stat":
                return self.stats_board(s.get("metric", "fresh"), id=s.get("id"))["hits"]
            if kind == "scene":
                return self.scene_moments(str(s.get("scene_id")))["hits"]
            if kind == "performer_moment":
                return self.performer_moment_matches(str(s.get("scene_id")), float(s.get("t") or 0.0))["hits"]
            if kind == "similar":
                key = self._key_for_scene(str(s.get("scene_id")), self._model_name())
                return self.search_by_frame(
                    key, float(s.get("t") or 0.0), top_k=300, per_scene=3,
                ) if key else []
        except Exception:  # noqa: BLE001 — a bad spec shouldn't 500 the board
            return []
        return []

    def list_collections(self) -> list[dict]:
        import json

        d = self._collections_dir()
        if not d.is_dir():
            return []
        out = []
        model = self._model_name()
        for p in sorted(d.glob("*.json")):
            try:
                j = json.loads(p.read_text())
            except Exception:
                continue
            apexes = j.get("apexes") or []
            thumb = None
            for a in apexes[:4]:   # first embedded moment → a cover frame
                sid = a.get("scene_id")
                if sid is None:
                    continue
                try:
                    key = self._key_for_scene(str(sid), model)
                except Exception:  # noqa: BLE001
                    key = None
                if key:
                    t = a.get("start", a.get("time", 0)) or 0
                    thumb = f"/api/frame?key={key}&t={float(t):g}"
                    break
            out.append({"name": j.get("name", p.stem), "safe": p.stem,
                        "count": j.get("count", len(apexes)), "thumb": thumb,
                        "live": bool(j.get("live"))})
        return out

    def load_collection(self, name: str):
        import json

        p = self._collection_path(name)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except Exception:
            return None

    def _collection_path(self, name: str):
        return self._collections_dir() / f"{_safe_reel_name(str(name).removesuffix('.json'))}.json"     # (a dot is part of the name)

    def delete_collection(self, name: str) -> dict:
        """Remove a saved collection's file (path-safe, no traversal)."""
        p = self._collection_path(name)
        removed = False
        try:
            if p.exists():
                p.unlink()
                removed = True
        except OSError:
            pass
        return {"removed": removed, "safe": p.stem}

    def rename_collection(self, name: str, new_name: str) -> dict:
        """Change a collection's DISPLAY name in place — the file/`safe` stem
        (which the board options and ?collection= URLs key off) stays put, so
        nothing that references it breaks."""
        import json

        new_name = (new_name or "").strip()
        if not new_name:
            raise ValueError("new name is empty")
        p = self._collection_path(name)
        if not p.exists():
            raise FileNotFoundError(name)
        data = json.loads(p.read_text())
        data["name"] = new_name
        atomic.write_text(p, json.dumps(data))
        return {"name": new_name, "safe": p.stem, "count": data.get("count", 0)}

    # --- megaboard sources (shuffle-all / apex tag / collection) -------------

    def scene_pool(self, refresh: bool = False) -> list[dict]:
        """Every scene (within library scope) as {scene_id, duration, url} — the
        pool the shuffle board draws random moments from. Cached, since it's a
        full Stash pass; call with refresh=True to rebuild."""
        pool = self._pool                                        # read once (a purge may clear it)
        if pool is not None and not refresh:
            return pool
        client = self.client()
        pool = []
        for s in client.iter_scenes(path_prefix=self.cfg.library.path):
            if not s.path:
                continue
            pool.append({
                "scene_id": s.id,
                "duration": s.duration or 0,
                "url": client.stream_url(s.id, start=0),
            })
        self._pool = pool
        return pool

    def board_apexes(self, tag: str | None = None) -> dict:
        """Live apex playlist for a tag (no on-disk write) so the board's source
        picker can load any tag on demand."""
        from ..playlist import build_playlist

        return build_playlist(self.client(), [tag or self.cfg.markers.tag_name], limit=None,
                              saved_only=True)

    def board_sources(self) -> dict:
        names = self.tier_display_names()
        # one channel per tier — each plays only that tier's scenes (always offered,
        # no Stash call; the board loads the scenes on pick). A combined key
        # ("exceptionnelle,legendaire") still works from a link.
        tiers = [{"key": t, "label": names[t]}
                 for t in ("merveilleuse", "legendaire", "exceptionnelle")]
        tiers.append({"key": "unreviewed", "label": "Unreviewed — best moments"})
        tiers.append({"key": "unsaved", "label": "No saved moments yet"})
        try:                                      # your trained concepts, each a channel
            concepts = [{"key": c["slug"], "label": c["name"] + (" (VR)" if c.get("vr") else ""), "kind": c.get("kind", "visual")}
                        for c in self.concepts() if c.get("trained") and not c.get("off")]
        except Exception:  # noqa: BLE001 — concepts are extra
            concepts = []
        return {"tag": self.cfg.markers.tag_name, "collections": self.list_collections(),
                "tiers": tiers, "concepts": concepts,
                "recipes": [{"key": r["id"], "label": r["name"]} for r in self.recipes() if not r["missing"] and not r["paused"]]}

    def run_playlist(self, job=None, tags=None, log=None) -> dict:
        """(Re)build the megaboard playlist from Stash markers → the mounted
        webapp dir, so the board updates with one click (or automatically after
        a scoring run)."""
        import os
        from pathlib import Path

        from ..playlist import build_playlist, write_playlist

        log = log or (job.log if job else print)
        tags = tags or [self.cfg.markers.tag_name]
        pl = build_playlist(self.client(), tags, limit=None)
        out = Path(os.environ.get("PEAKS_WEBAPP_DIR", "webapp")) / "playlist.json"
        write_playlist(pl, out)
        log(f"megaboard: {pl['count']} apex(es) for '{pl['tag']}' → {out}")
        return {"tag": pl["tag"], "count": pl["count"], "out": str(out)}

    def run_embed_multi(self, job=None, models=None, limit: int = 0, **overrides) -> dict:
        """Run several embed passes back-to-back in one job (e.g. DINOv2 then
        CLIP), so you can queue both and walk away. Stops between passes if
        cancelled; totals are aggregated and each pass is reported."""
        log = (job.log if job else print)
        models = list(models) if models else [self.cfg.embedding.model]
        total = {"embedded": 0, "skipped": 0, "failed": 0, "frames": 0}
        passes: dict[str, dict] = {}
        for i, m in enumerate(models):
            if job and job.cancelled:
                log("  ⏹ stop requested — halting the queue")
                break
            log(f"=== embed pass {i + 1}/{len(models)}: model={m} ===")
            st = self.run_embed(job, limit=limit, model=m, **overrides)
            passes[m] = st
            for k in total:
                total[k] += st.get(k, 0)
        total["passes"] = passes
        return total

    SYNC_FEW, SYNC_SHARE = 20, 0.05       # more than this gone at once looks like an outage, not deletes

    def run_sync(self, job=None, prune: bool = True, all_models: bool = True, force: bool = False) -> dict:
        """Reconcile the cache with Stash: refresh moved scenes' stored paths
        and (optionally) prune entries for scenes deleted from Stash.

        Fetches the WHOLE library (unscoped) so a scene that moved out of the
        embed scope isn't mistaken for a deletion. A safety guard refuses to
        prune when Stash returns nothing but the cache is non-empty (an
        unreachable/empty response must never wipe the cache), or when a good part
        of it is suddenly gone (a disk was missing when Stash cleaned up) — unless
        you said so (`force`); `held_back` says how many scenes that was."""
        from ..pipeline import scene_key, sync_cache

        log = (job.log if job else print)
        cache = EmbeddingCache(self.cfg.embedding.cache_dir)
        models = cache.models() if all_models else [self._model_name()]
        models = [m for m in models if m]
        # one scene fetch, reused across models
        scenes = list(self.client().iter_scenes())
        total = {"cached": 0, "moved": 0, "orphaned": 0, "pruned": 0}
        safe_prune = prune
        if prune and not scenes and any(cache.keys(m) for m in models):
            log("  ! Stash returned no scenes — skipping prune (cache left intact)")
            safe_prune = False
        if safe_prune and not force:
            here = {scene_key(s) for s in scenes}
            for m in models:
                keys = [] if m.endswith("@performers") else list(cache.keys(m))
                gone = sum(k not in here for k in keys)
                if gone > max(self.SYNC_FEW, self.SYNC_SHARE * len(keys)):
                    total["held_back"] = max(gone, total.get("held_back", 0))
            if total.get("held_back"):
                safe_prune = False
                log(f"  ! {total['held_back']} scenes are gone from Stash all at once. That can mean a missing disk, so "
                    "nothing was removed from the cache. If you did delete them, run Sync again and confirm")
        if safe_prune:
            self._ck_try()                                    # your concepts' examples in them still count
        changed = False
        for model in models:
            log(f"sync: model {model} ({len(scenes)} live scenes)")
            moved: dict = {}
            s = sync_cache(scenes, cache, model, prune=safe_prune, log=log, moved_out=moved)
            for k in total:
                total[k] += s.get(k, 0)
            # keep the (minute-long to load) index warm unless it really changed:
            # pruned entries or a scene id change → rebuild; path-only moves → patch
            if s.get("pruned") or any(idc for _, _, idc in moved.values()):
                self.refresh_index_soon(model)
            elif moved:
                self._patch_index_paths(model, moved)
            changed = changed or bool(s.get("pruned") or moved)
        if changed:
            self.invalidate_meta()
        if total["pruned"]:
            self._ck_try()                                    # (which of them are from deleted scenes)
        total["models"] = len(models)
        if total["moved"]:
            log("moved = files renamed or moved since they were embedded (e.g. by your renamer "
                "after grading) — stored paths updated, nothing re-embedded")
        # failures that can't matter any more (deleted, replaced, gone…)
        try:
            rec = self.reconcile_failures()
            total["failures_cleared"] = rec["dropped"]
            if rec["dropped"]:
                log(f"cleared {rec['dropped']} failure-log entr{'y' if rec['dropped'] == 1 else 'ies'} "
                    f"that can't matter any more")
        except Exception as exc:  # noqa: BLE001 — never fail a Sync on this
            log(f"  (couldn't tidy the failure log: {exc})")
        # the same download attached twice to one scene
        try:
            c = self.file_copies_step(log)
            if c is not None:
                total["file_copies"] = c
        except Exception as exc:  # noqa: BLE001
            log(f"  (same-file copies check failed: {exc})")
        # zips and empty folders under the library root
        cs = self.cleanup_settings()
        if cs["on"]:
            try:
                c = self.cleanup_library_root(apply=cs["approved"], log=log)
                total["cleanup"] = {k: c[k] for k in ("applied", "zips", "folders", "bytes", "skipped")}
                if c["skipped"]:
                    log(f"cleanup skipped: {c['skipped']}")
                elif c["applied"]:
                    log(f"cleanup: removed {c['folders']} empty folder(s) and {c['zips']} zip(s)")
                elif c["zips"] or c["folders"]:
                    log(f"cleanup: found {c['folders']} empty folder(s) and {c['zips']} zip(s) — "
                        "approve once in Activity → Maintenance to delete them on every Sync")
            except Exception as exc:  # noqa: BLE001
                log(f"  (cleanup failed: {exc})")
        return total

    def prune_dead_failures(self) -> int:
        """How many failure-log entries `reconcile_failures` dropped (kept for
        older callers)."""
        return self.reconcile_failures()["dropped"]

    def reconcile_failures(self) -> dict:
        """Drop failure-log entries that can never matter again, so the count
        comes down on its own. An entry goes when:
          deleted   — its scene is gone from Stash
          embedded  — its scene is embedded now (e.g. under a replaced file's key)
          replaced  — Stash's file for the scene has a different fingerprint now
          no_file   — Stash has the scene but no file for it
          gone      — the recorded file isn't on disk (while its folder is visible)
        If Stash can't be reached, only the on-disk check runs — a scene that is
        only transiently unreachable is never dropped for being "deleted"."""
        import os

        from ..failures import failure_log_for

        flog = failure_log_for(self.cfg)
        entries = flog.entries()
        reasons = {"deleted": 0, "embedded": 0, "replaced": 0, "no_file": 0, "gone": 0}
        if not entries:
            return {"dropped": 0, "reasons": reasons, "left": 0}
        want = [str(e["scene_id"]) for e in entries if e.get("scene_id")]
        alive: set[str] | None = None
        details: dict = {}
        if want:
            try:
                alive = self.client().existing_scene_ids(want)
            except Exception:  # noqa: BLE001 — Stash down: no Stash-based drops
                alive = None
            if alive is not None:
                try:
                    details = self.client().scene_details(sorted(alive))
                except Exception:  # noqa: BLE001 — older client / blip: skip the file checks
                    details = {}
        embedded: set[str] = set()
        try:
            cache = EmbeddingCache(self.cfg.embedding.cache_dir)
            for m in cache.models():
                if m:
                    embedded |= {str(x.get("scene_id")) for x in self.index(m).key_meta.values()
                                 if x.get("scene_id") is not None}
        except Exception:  # noqa: BLE001
            pass
        def _mounted_above(path: str) -> bool:
            """Is the missing file really gone? Its nearest surviving folder must be
            a real, non-empty one below / — the file (and maybe its emptied folder)
            was removed — not an unmounted share where everything looks missing."""
            d = os.path.dirname(path)
            while d and not os.path.isdir(d):
                up = os.path.dirname(d)
                if up == d:
                    return False
                d = up
            try:
                return bool(d) and d != os.path.dirname(d) and any(os.scandir(d))
            except OSError:
                return False

        drop: dict[str, str] = {}
        for e in entries:
            key, sid, path = e["key"], (str(e["scene_id"]) if e.get("scene_id") else None), e.get("path")
            why = None
            if sid and alive is not None and sid not in alive:
                why = "deleted"
            elif sid and sid in embedded:
                why = "embedded"
            elif sid and sid in details:
                d = details[sid] or {}
                if not d.get("path"):
                    why = "no_file"
                elif d.get("fingerprint") and d["fingerprint"] != key:
                    why = "replaced"
            if why is None and path and not os.path.exists(path) and _mounted_above(path):
                why = "gone"
            if why:
                drop[key] = why
        flog.resolve_many(drop)
        for why in drop.values():
            reasons[why] += 1
        return {"dropped": len(drop), "reasons": reasons, "left": len(flog)}

    @gpu_owned("fix", "Fix")
    def run_fix(self, job=None, limit: int = 0, dry_run: bool = False) -> dict:
        """Retry scenes recorded in the failure log through a fallback ladder.

        Most sparse-mode casualties are seek/NVDEC quirks, not broken files, so
        we re-attempt each: first sparse with NVDEC off, then a full LINEAR
        decode (the path VLC/Stash use) which tolerates awkward seek tables.
        A scene that embeds under any strategy is cleared from the log; one that
        exhausts them stays, its entry updated with the last error."""
        from ..failures import failure_log_for
        from ..pipeline import embed_library
        from ..sampling import FrameSampler

        log = (job.log if job else print)
        flog = failure_log_for(self.cfg)
        entries = flog.entries()
        if limit:
            entries = entries[:limit]
        result = {"fixed": 0, "failed": 0, "pruned": 0, "total": len(entries)}
        if not entries:
            log("no recorded failures — nothing to fix")
            return result
        if job:
            job.progress = {"total": len(entries), "done": 0}

        # Scenes deleted from the library will fail forever (there's nothing left
        # to decode), so the counter never drops. Ask Stash which of these scene
        # ids still exist; the rest are stale and get pruned from the log instead
        # of retried. If Stash is unreachable we skip pruning (retry everything)
        # rather than risk dropping a scene that's only transiently missing.
        alive: set[str] | None = None
        want = [e.get("scene_id") for e in entries if e.get("scene_id")]
        if want:
            try:
                alive = self.client().existing_scene_ids(want)
            except Exception as exc:  # noqa: BLE001 — Stash down: don't prune
                log(f"  (couldn't check Stash for deleted scenes: {exc} — retrying all)")
                alive = None

        # (mode, hwaccel, pipeline): distinct decode strategies, cheap → tolerant
        ladder = [
            ("sparse", "", "raw"),      # sparse seek, no NVDEC
            ("interval", "", "jpeg"),   # full linear decode, most forgiving
        ]
        def _is_stale(e) -> bool:
            # deleted from Stash → nothing to retry, prune it
            sid = e.get("scene_id")
            return alive is not None and sid is not None and str(sid) not in alive

        if dry_run:
            for e in entries:
                if _is_stale(e):
                    log(f"  · would prune scene {e.get('scene_id')} — gone from Stash "
                        f"({e.get('path')})")
                else:
                    log(f"  · would retry scene {e.get('scene_id')} ({e.get('path')})")
            return result

        import os

        embedder = self._embedder()
        cache = EmbeddingCache(self.cfg.embedding.cache_dir)
        iv = self._active_sampling()[1]   # the library's saved interval, not config
        lib_sig = self._active_signature()  # rescued scenes count as done at it
        to = self.cfg.sampling.scene_timeout
        for e in entries:
            if job and job.cancelled:
                log(f"  ⏹ stop requested — halting after {result['fixed']} fixed")
                break
            key = e["key"]
            if _is_stale(e):
                flog.resolve(key)
                log(f"  🗑 scene {e.get('scene_id')}: deleted from Stash — pruned from the log")
                result["pruned"] += 1
                if job:
                    job.progress["done"] = result["fixed"] + result["failed"] + result["pruned"]
                continue
            scene = _scene_from_entry(e)
            if not scene.path or not os.path.exists(scene.path):
                log(f"  ? scene {e.get('scene_id')}: file missing at {scene.path} "
                    "(moved/deleted? run sync) — skipped")
                result["failed"] += 1
            else:
                ok = False
                last = ""
                for mode, hw, pipe in ladder:
                    sampler = FrameSampler(
                        interval_seconds=iv, mode=mode, hwaccel=hw,
                        pipeline=pipe, scene_timeout=to,
                        # a fallback decoder at the library's interval yields frames
                        # at least as dense/exact as the library's own sampling —
                        # record it as such so later runs don't retry the scene
                        signature=lib_sig,
                    )
                    sampler.vr_test = self.is_vr_path    # VR files: the left eye's centre, as embedded
                    sampler.vr_interval = self.VR_EMBED_INTERVAL
                    lines: list[str] = []
                    try:
                        st = embed_library(
                            [scene], sampler, embedder, cache,
                            batch_size=self.cfg.embedding.batch_size,
                            total=1, log=lines.append,
                            should_stop=(lambda: job.cancelled) if job else None,
                        )
                    except Exception as exc:  # noqa: BLE001
                        st = {"embedded": 0}
                        lines.append(f"failed: {exc}")
                    if st.get("embedded") == 1:
                        ok = True
                        log(f"  ✓ scene {scene.id}: fixed via "
                            f"{mode}/hwaccel={hw or 'off'}/{pipe}")
                        break
                    if job and job.cancelled:                # it didn't fail: you stopped it
                        break
                    last = next((ln for ln in lines if "fail" in ln.lower()), "")
                    log(f"    · {mode}/{hw or 'off'}/{pipe} didn't work")
                if not ok and job and job.cancelled:
                    log(f"  ⏹ stop requested — scene {scene.id} left for next time")
                    break
                if ok:
                    flog.resolve(key)
                    result["fixed"] += 1
                    if self._clip_follows(embedder.name) and scene.id is not None:
                        self.add_clip_followup([scene.id])
                else:
                    flog.record(
                        key, e.get("scene_id"), scene.path,
                        error=last or "all fallback strategies failed",
                        mode="fix-exhausted", model=embedder.name,
                    )
                    result["failed"] += 1
            if job:
                job.progress["done"] = result["fixed"] + result["failed"] + result["pruned"]
        if result["fixed"]:
            self.refresh_index_soon(embedder.name)     # once, at the end — not a rebuild per scene
        log(f"done — fixed {result['fixed']}, pruned {result['pruned']} deleted, "
            f"{result['failed']} still failing of {result['total']}")
        return result

    # --- search index --------------------------------------------------------

    def index(self, model: str | None = None, refresh: bool = False, _rebuild: bool = False) -> SearchIndex:
        """The in-memory search index for `model`, built lazily and cached.

        A cached index is normally reused until an embed pass finishes (which
        calls refresh_index_soon). Two exceptions keep live views honest during an
        in-progress embed: an *empty* cached index is always rebuilt (so the
        first embedded frames show up), and with `refresh=True` the index is
        rebuilt in the background when the cache has grown since it was built (so
        the swipe trainer's candidate pool keeps expanding as scenes embed), while
        this and every other page go on with the loaded one."""
        model = model or self._model_name()
        idx = self._index.get(model)                   # the common case: loaded — no lock at all
        if refresh and idx is not None and idx.size:
            import time as _t

            last = self.__dict__.setdefault("_refresh_checked", {})
            if _t.time() - last.get(model, 0.0) < 300:    # a live view's "any new scenes?": every 5 min at most
                refresh = False
            else:
                last[model] = _t.time()
        if refresh and idx is not None and idx.size and not _rebuild and model == self._model_name():
            if len(EmbeddingCache(self.cfg.embedding.cache_dir).keys(model)) != getattr(idx, "source_key_count", -1):
                self._grow_index(model)                # beside this one: never let go of what every page reads
            refresh = False
        if idx is not None and idx.size and not _rebuild and not refresh:
            return idx
        builds = self.__dict__.setdefault("_index_builds", {})     # model → Event while a build runs
        while True:
            with self._index_lock:
                idx = self._index.get(model)
                rebuild = idx is None or idx.size == 0 or _rebuild
                if refresh and not rebuild:
                    cache = EmbeddingCache(self.cfg.embedding.cache_dir)
                    if len(cache.keys(model)) != getattr(idx, "source_key_count", -1):
                        rebuild = True
                if not rebuild:
                    return idx
                ev = builds.get(model)
                if ev is None:                         # ours to build: others wait on the event, not the lock
                    ev = builds[model] = threading.Event()
                    cache = EmbeddingCache(self.cfg.embedding.cache_dir)
                    keys = cache.keys(model)
                    # never allocate a second whole-library matrix the container can't
                    # hold: free the derived caches first, else keep serving the old one
                    if not self._index_room(cache, model, keys, old=idx):
                        builds.pop(model, None)
                        ev.set()
                        if idx is not None and idx.size:
                            self._index_stale.add(model)          # retried when memory frees up
                            return idx
                        raise IndexMemoryError(self._index_room_msg)
                    # drop the old index first so its matrix is freed before the new
                    # one is allocated — a whole-library float32 matrix is GBs, and
                    # holding both at once is what spiked RSS during an embed.
                    self._index.pop(model, None)
                    break
            ev.wait()                                  # someone else is building it (no lock held meanwhile)
            if not _rebuild:
                got = self._index.get(model)
                if got is not None and got.size:
                    return got
            _rebuild = False                           # the build we waited for is the rebuild
        outer = getattr(self, "_build_progress", None)

        def progress(done, n):
            self._build_last = {"done": done, "total": n}
            if outer:
                outer(done, n)

        import time as _t

        self._index_building = _t.time()
        self._build_last = {"done": 0, "total": len(keys)}
        try:
            t0 = _t.monotonic()
            idx = SearchIndex(cache, model).build(keys, on_progress=progress)
            idx.source_key_count = len(keys) - idx.missed       # (those it had no room for are tried again)
            if model == self._model_name():
                self._index_took, self._index_grown = _t.monotonic() - t0, _t.monotonic()
            with self._index_lock:
                self._index[model] = idx
                self._index_stale.discard(model)
            self._changed("index")
            return idx
        finally:
            self._index_building = None
            builds.pop(model, None)
            ev.set()

    # --- index memory: stale instead of dropped, and never two copies past the limit ---

    @property
    def _index_stale(self) -> set:
        return self.__dict__.setdefault("_index_stale_set", set())

    def mark_index_stale(self, models=None) -> None:
        """Scenes were deleted: keep serving the loaded index (a deleted scene's
        frames just fail to load) and rebuild once, when nothing heavy runs."""
        for m in (models or list(self._index)):
            if m in self._index:
                self._index_stale.add(m)
        self._changed("index stale")

    # --- telling the scheduler something changed (it sleeps until then) -----------------

    def _changed(self, reason: str) -> None:
        cb = self.__dict__.get("_on_change")
        if cb is not None:
            try:
                cb(reason)
            except Exception:  # noqa: BLE001 — never in the way of the change itself
                pass

    def _cat_changed(self, tell_pages: bool = True) -> None:
        """The scene list itself changed (not just one row's fields): the
        scheduler looks again, and open pages refresh their counts (the live
        stream's "version" — a background change isn't an HTTP write)."""
        self._cat_ver = self.__dict__.get("_cat_ver", 0) + 1
        if tell_pages:
            self._data_version = self.__dict__.get("_data_version", 0) + 1
        self._changed("catalogue")

    # --- Stash tells us when its library changes (peaks.stash_events) ----------------------

    def start_stash_events(self, url: str | None = None, api_key: str | None = None):
        """Listen to Stash's scan / job events; each one re-reads the scene list
        (only the new scenes' details) a moment later, once per burst."""
        from ..stash_events import StashEvents

        old = self.__dict__.get("_stash_events")
        if old is not None:
            old.stop()
        ev = self._stash_events = StashEvents(
            url or f"{self.cfg.stash.url.rstrip('/')}/graphql",
            self.cfg.stash.api_key if api_key is None else api_key, self._stash_changed).start()
        return ev

    def _stash_changed(self, reason: str) -> None:
        import threading

        t = self.__dict__.get("_stash_change_timer")
        if t is not None:
            t.cancel()                         # a burst of events: one re-read after it settles
        t = self._stash_change_timer = threading.Timer(1.0, lambda: self._refresh_catalogue_bg())
        t.daemon = True
        t.start()

    def stash_events_status(self) -> dict:
        ev = self.__dict__.get("_stash_events")
        return dict(ev.status) if ev is not None else {"connected": False, "events": 0, "off": True}

    def index_state(self) -> str:
        m = self._model_name()
        if self.__dict__.get("_index_building") or self.__dict__.get("_index_rebuilding"):
            return "building"
        if m not in self._index:
            return "cold"
        return "stale" if m in self._index_stale else "warm"

    @staticmethod
    def _index_need_bytes(cache, model: str, keys: list[str]) -> int:
        """What building this index would allocate — from the snapshot manifest
        when there is one, else from the cache's file sizes (stored float16)."""
        import json
        import os

        from .. import index_snapshot as snap
        from ..search import _index_dtype_for

        # the matrix is built and kept on the cache SSD: only its per-row
        # bookkeeping (key / scene / time) lives in memory
        per_row = 24 if snap.enabled() else None
        try:
            man = json.loads((snap.snap_dir(cache, model) / "manifest.json").read_text())
            n = int(man["live"] if man.get("total") is None else man["total"])
            if per_row:
                return n * per_row
            return n * int(man["dim"]) * (2 if man["bf16"] else 4)
        except Exception:  # noqa: BLE001
            pass
        f16 = 0
        for k in keys:
            try:
                f16 += os.path.getsize(cache._file(k, model))
            except OSError:
                pass
        values = f16 // 2
        if per_row:
            return (values // 384 or 1) * per_row                 # rows ≈ values / dim (dim ≥ 384)
        return values * (2 if _index_dtype_for(values // 1024 or 1, 1024) == "bfloat16" else 4)

    def _index_room(self, cache, model: str, keys: list[str], old=None) -> bool:
        """Room for a (re)build within the memory limit? Sheds derived caches
        first; with a still-live old index the new one must fit beside it."""
        from . import memwatch

        limit = memwatch.soft_limit_bytes()
        if not limit:
            return True
        need = self._index_need_bytes(cache, model, keys)
        margin = 1 << 30                               # 1 GB for everything else
        if memwatch.rss_bytes() + need + margin <= limit:
            return True
        self.shed_memory(drop_indexes=False)           # derived caches (the caller holds _index_lock)
        for m in [m for m in self._index if m != model]:
            self._index.pop(m, None)                   # other models' indexes
        import gc

        gc.collect()
        memwatch.malloc_trim()
        rss = memwatch.rss_bytes()
        if old is not None and getattr(old, "size", 0):
            # building replaces it: what it frees counts, if nothing else holds it
            freed = getattr(getattr(old, "matrix", None), "nbytes", 0)
            ok = rss + need + margin - freed <= limit
        else:
            ok = rss + need + margin <= limit
        if not ok:
            self._index_room_msg = (f"Not enough memory to load the library right now "
                                    f"({rss / 1073741824:.1f} of {limit / 1073741824:.1f} GB in use, "
                                    f"it needs {need / 1073741824:.1f} GB) — it loads as soon as "
                                    f"the running work finishes.")
        return ok

    def refresh_index_soon(self, model: str) -> None:
        """New embeds for `model`: never drop a loaded index under the pages using it.
        It's marked stale and rebuilt in the background — beside the old one when
        memory allows, then swapped in — so the Catalogue and every page keep
        answering from the old one meanwhile (it only lacks the newest scenes).
        Nothing loaded (or another model): dropped as before, loaded on first use."""
        with self._index_lock:
            loaded = self._index.get(model)
        if loaded is None or not getattr(loaded, "size", 0) or model != self._model_name():
            self.invalidate_index(model)
            return
        self._index_stale.add(model)
        self.__dict__["_index_again"] = True
        lk = self.__dict__.setdefault("_index_bg", threading.Lock())
        if not lk.acquire(blocking=False):
            return                                   # one is running: it goes round again

        def run():
            try:
                while self.__dict__.pop("_index_again", False):
                    self._index_stale.add(model)
                    try:
                        self.rebuild_stale_index()
                    except Exception:  # noqa: BLE001 — stale stays set: the idle rebuild retries
                        break
            finally:
                lk.release()
        threading.Thread(target=run, name="peaks-index-refresh", daemon=True).start()

    GROW_LEAST, GROW_MOST, GROW_SHARE = 300.0, 3600.0, 30.0

    def _grow_index(self, model: str) -> bool:
        """Bring the loaded library up to date while scenes are still being embedded.
        Each time everything made from it is brought up to date too, so it waits thirty times
        as long as the last one took: five minutes at least, an hour at most."""
        import time as _t

        with self._index_lock:
            idx = self._index.get(model)
        if idx is None or not getattr(idx, "size", 0) or model != self._model_name():
            return False
        gap = min(self.GROW_MOST, max(self.GROW_LEAST, self.GROW_SHARE * self.__dict__.get("_index_took", 0.0)))
        if _t.monotonic() - self.__dict__.get("_index_grown", float("-inf")) < gap:
            return False
        self._index_grown = _t.monotonic()
        self.refresh_index_soon(model)
        return True

    def rebuild_stale_index(self, job=None) -> dict:
        """The scheduler's once-when-idle rebuild after deletes. With room for
        two copies it's built beside the old one (pages keep working) and
        swapped in; otherwise the old one is let go first and pages wait for
        the load, as at start-up. No room even for that: keep the old one."""
        import time as _t

        m = self._model_name()
        if m not in self._index_stale:
            return {"rebuilt": False}
        cache = EmbeddingCache(self.cfg.embedding.cache_dir)
        keys = cache.keys(m)
        with self._index_lock:
            before = self._index.get(m)
            beside = before is not None and self._index_room(cache, m, keys, old=None)
        if beside:
            self._index_rebuilding, t0 = _t.time(), _t.monotonic()
            try:
                idx = SearchIndex(cache, m).build(keys)
            finally:
                self._index_rebuilding = None
            self._index_took, self._index_grown = _t.monotonic() - t0, _t.monotonic()
            idx.source_key_count = len(keys) - idx.missed
            with self._index_lock:
                if self._index.get(m) is before:      # nothing newer was installed while this built
                    self._index[m] = idx
                    self._index_stale.discard(m)
                else:
                    idx = self._index.get(m) or idx
            before = None
            from . import memwatch

            memwatch.malloc_trim()
        elif before is not None and self.__dict__.get("_embed_live"):
            return {"rebuilt": False, "reason": "embed"}     # pages keep the old one until the embed is through
        else:
            try:
                idx = self.index(m, _rebuild=True)
            except IndexMemoryError:
                return {"rebuilt": False, "reason": "memory"}
            if idx is before:
                return {"rebuilt": False, "reason": "memory"}
        self._invalidate_taste_caches()        # scores are per index row
        return {"rebuilt": True, "beside": beside}

    def index_health(self) -> str:
        """For the health line: `index=warm 9.8G`, `stale`, `building`, `cold`."""
        st = self.index_state()
        idx = self._index.get(self._model_name())
        gb = getattr(getattr(idx, "matrix", None), "nbytes", 0) / 1073741824
        return f"{st} {gb:.1f}G" if gb else st

    def warm_up(self, job=None) -> dict:
        """Container start: load what the first page needs before anyone asks —
        the scene list, the embeddings index (the ~10 GB, minute-long part), the
        taste scores and the Review queue's predictions. Runs as a background
        job so the tray shows its progress; skipped during a Stash ingest."""
        import time as _t

        t0 = _t.time()

        from . import startup

        last = {"stage": None, "t": _t.time()}

        def say(stage: str, frac: float) -> None:
            if job is not None:
                job.progress = {"stage": stage, "pct": round(frac, 3)}
            head = stage.split(" · ")[0]                 # "Loading embeddings · 1,200 / 6,000" → one entry
            if head != last["stage"]:
                if last["stage"]:
                    startup.note("stage", last["stage"], dur=_t.time() - last["t"])
                last.update(stage=head, t=_t.time())

        if getattr(self, "_ingest_stash_busy", False):
            return {"skipped": "ingest running"}
        say("Checking your ratings file", 0.01)
        try:
            self._label_store()      # repairs a damaged labels.json now, not mid-measure
        except Exception:  # noqa: BLE001 — reported where it's used
            pass
        say("Loading your scene list", 0.02)
        try:
            rows = self._catalogue_all()
        except Exception:  # noqa: BLE001 — Stash down: the rest still helps
            rows = []
        model = self._model_name()
        self._build_progress = lambda done, n: say(
            f"Loading embeddings · {done:,} / {n:,} scenes", 0.05 + 0.8 * done / max(1, n))
        try:
            idx = self.index(model)
        except IndexMemoryError:
            self._warm_no_room = _t.monotonic()          # not again straight away
            raise
        finally:
            self._build_progress = None
        say("Loading taste scores", 0.88)
        try:
            self._taste_scores(model, wait=False)
        except Exception:  # noqa: BLE001
            pass
        say("Preparing the Review queue", 0.94)
        try:
            if rows:
                self._tier_predictions(rows)
        except Exception:  # noqa: BLE001
            pass
        if last["stage"]:
            startup.note("stage", last["stage"], dur=_t.time() - last["t"])
        startup.note("stage", "Library loaded", dur=_t.time() - t0)
        return {"scenes": len(rows), "frames": idx.size, "seconds": round(_t.time() - t0, 1)}

    def _patch_index_paths(self, model: str, moved: dict) -> None:
        """Files that only moved (same fingerprint key, same scene): update the
        stored paths in the loaded index instead of throwing it away."""
        with self._index_lock:
            idx = self._index.get(model)
            if idx is None:
                return
            for key, (path, _sid, _idc) in moved.items():
                km = idx.key_meta.get(key)
                if km is not None:
                    km["path"] = path

    def index_if_loaded(self, model: str | None = None):
        """The index when it's in memory, else None — lock-free, never builds
        (status pages must never start a minute-long load inside a request)."""
        return self._index.get(model or self._model_name())

    def index_loaded(self, model: str | None = None) -> bool:
        """Is the main index in memory? Lock-free on purpose: a build holds the
        index lock for the whole (minute-long) load."""
        return (model or self._model_name()) in self._index

    def warm_status(self) -> dict:
        """For the 'Loading your library' banner: is the index loaded, being
        built (by the warm-up job or by a page asking for it), and how far."""
        building = self.__dict__.get("_index_building")
        prog = self.__dict__.get("_build_last") or {}
        return {"loaded": self.index_loaded(), "building": bool(building),
                "done": prog.get("done"), "total": prog.get("total"),
                "since": building}

    def invalidate_index(self, model: str | None = None) -> None:
        self._changed("index dropped")
        with self._index_lock:
            if model is None:
                self._index.clear()
            else:
                self._index.pop(model, None)
        from . import memwatch  # freeing a whole-library matrix → return it to the OS

        memwatch.malloc_trim()

    # --- memory self-policing ------------------------------------------------

    def memory_status(self) -> dict:
        """RSS vs the watchdog's soft limit, for the /api/memory readout."""
        from . import memwatch

        rss = memwatch.rss_bytes()
        limit = memwatch.soft_limit_bytes()
        idx = dict(self._index)                        # lock-free: a build may hold the lock for a minute
        detail = []
        for m, ix in sorted(idx.items()):
            mat = getattr(ix, "matrix", None)
            detail.append({"model": m, "rows": int(getattr(ix, "size", 0) or 0),
                           "mb": round(getattr(mat, "nbytes", 0) / 1048576),
                           "on_disk": bool(getattr(ix, "on_disk", False))})
        return {
            "rss_mb": round(rss / 1048576, 1),              # real (anonymous) memory
            "file_mb": round(memwatch.file_rss_bytes() / 1048576, 1),   # mapped from files: cache
            "limit_mb": round(limit / 1048576, 1) if limit else None,
            "pct": round(100 * rss / limit, 1) if limit else None,
            "indexes": sorted(idx.keys()),
            "index_detail": detail,
        }

    def shed_memory(self, drop_indexes: bool = True, keep_hot: bool = False) -> dict:
        """Release derived caches (and, if asked, idle model indexes) and hand the
        freed pages back to the OS. The watchdog calls this under memory pressure;
        everything shed here rebuilds lazily on next use. `keep_hot` (the
        watchdog's soft purge) keeps what pages read on every open — Stash
        metadata, board/taste scores, page snapshots: small, and slow to rebuild.
        Returns a small report."""
        import gc

        from . import memwatch

        before = memwatch.rss_bytes()
        if not keep_hot:
            self._invalidate_taste_caches()          # taste + board score/universe caches
            with self._meta_lock:
                self._meta = {}
            self._pool = None
            self.__dict__.pop("_snapshots", None)
        if not keep_hot:
            self._perf_stats_cache = None            # the Performers page's table
        self._perf_centroids = {}
        dropped: list[str] = []
        if drop_indexes:
            keep = self._model_name()            # the model the board/For You needs
            with self._index_lock:
                for m in [m for m in self._index if m != keep]:
                    self._index.pop(m, None)
                    dropped.append(m)
        if drop_indexes and not keep_hot:                # a hard purge: the text-search models go too
            with self._clip_lock:
                self._clip = None
            with self.__dict__.setdefault("_clap_lock", threading.Lock()):
                self.__dict__.pop("_clap_text", None)
        gc.collect()
        from ..embedding import free_gpu

        free_gpu()
        memwatch.malloc_trim()
        after = memwatch.rss_bytes()
        return {
            "freed_mb": round(max(0, before - after) / 1048576, 1),
            "rss_mb": round(after / 1048576, 1),
            "dropped_indexes": dropped,
            "before": before,
            "after": after,
        }

    def search_by_frame(
        self, key: str, time: float, top_k: int | None = 60, taste: bool = False,
        per_scene: int | None = 3, min_score: float | None = None,
        whole_peak: bool | None = None,
    ) -> list[Hit]:
        """Moments visually like the one at (key, time). `min_score` is a
        visual-cosine floor; `whole_peak` matches the moment's pooled gist."""
        idx = self.index()
        v = self._moment_query(idx, key, time, whole_peak)
        if v is None:
            return []
        hits = idx.search(
            v, top_k=top_k, per_scene=per_scene, exclude_key=key, min_score=min_score
        )
        if taste:
            hits = self._rerank_by_taste(hits, self._model_name())
        return hits

    def scene_timeline(
        self,
        key: str,
        *,
        model: str | None = None,
        text: str | None = None,
        ref_key: str | None = None,
        ref_t: float | None = None,
    ) -> dict:
        """Per-frame relevance across ONE scene — the data behind the heatmap.

        Scores every cached frame of scene `key` against a query: a CLIP text
        prompt (`text`, forces the clip model), or another frame (`ref_key` +
        `ref_t`, the "find similar" source). Returns points sorted by time; the
        UI maps them onto the video's own duration."""
        model = self._clip_name() if text else (model or self._model_name())
        cache = EmbeddingCache(self.cfg.embedding.cache_dir)
        try:
            times, vecs, meta = cache.load(key, model)
        except Exception:
            return {"points": [], "model": model}
        if vecs.shape[0] == 0:
            return {"points": [], "model": model, "scene_id": meta.get("scene_id")}
        if text:
            q = self._clip_text_vector(text)
        elif ref_key is not None and ref_t is not None:
            q = self.index(model).vector_at(ref_key, ref_t)
        else:
            q = None
        if q is None:
            return {"points": [], "model": model, "scene_id": meta.get("scene_id")}
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        n = np.linalg.norm(q)
        if n > 0:
            q = q / n
        scores = (vecs.astype(np.float32) @ q)
        points = [[round(float(t), 2), round(float(s), 4)] for t, s in zip(times, scores)]
        return {"points": points, "model": model, "scene_id": meta.get("scene_id")}

    def create_apex(
        self, scene_id: str, start: float, end: float | None = None, tag: str | None = None
    ) -> dict:
        """Write a marker at `start` (a moment you saved while watching). Shows
        up in Stash and on the next megaboard build. A manual save is also a
        deliberate "I love this", so it's folded into your taste model as a
        positive (feeds the reranker, not just the retrieval centroid)."""
        tag = tag or self.cfg.markers.tag_name
        if tag == self.cfg.markers.tag_name:
            self.moment_check_on_save(str(scene_id), float(start))   # before it joins your taste
        client = self.client()
        t = client.find_or_create_tag(tag)
        if end is None or end <= start:
            end = start + 15.0
        marker = client.create_scene_marker(
            scene_id=str(scene_id), seconds=float(start), primary_tag_id=t.id,
            title=f"{tag} (saved)", end_seconds=float(end),
        )
        try:
            self.note_peaks_marker(str((marker or {}).get("id", "")))   # ours — not a headset save
        except Exception:  # noqa: BLE001
            pass
        self._note_marker(tag, {"marker_id": str((marker or {}).get("id", "")), "scene_id": str(scene_id),
                                "seconds": float(start), "end_seconds": float(end),
                                "title": f"{tag} (saved)"})
        self._label_apex_as_taste(scene_id, float(start), tag)
        return marker

    def _note_marker(self, profile: str, mk: dict | None = None, remove_id: str | None = None) -> None:
        """Keep the cached marker list in step with a save/unsave made here."""
        hit = self.__dict__.setdefault("_marker_cache", {}).get(profile)
        if hit is None:
            return
        edits = self.__dict__.setdefault("_marker_edits", {})
        edits[profile] = edits.get(profile, 0) + 1     # a background re-read started before this is stale
        if mk is not None:
            hit[1].append(mk)
        if remove_id is not None:
            hit[1][:] = [m for m in hit[1] if str(m.get("marker_id")) != str(remove_id)]

    def _label_apex_as_taste(self, scene_id: str, time: float, profile: str) -> None:
        """Record a saved apex as a positive taste label (best-effort). Only
        works once the scene is embedded (we need its cache key); never blocks
        the save if it can't."""
        try:
            key = self._key_for_scene(str(scene_id), self._model_name())
            if key:
                self.add_label(key, time, 1, profile=profile, scene_id=str(scene_id))
        except Exception:  # noqa: BLE001 — taste labeling must never break a save
            pass

    def find_apex(
        self, scene_id: str, time: float, tag: str | None = None, tol: float = 2.0
    ) -> dict | None:
        """The apex-tagged marker on `scene_id` nearest `time` (within `tol`
        seconds), or None. Lets the board offer 'remove as apex' only for
        moments that really are apexes."""
        tag = tag or self.cfg.markers.tag_name
        try:
            markers = self.client().markers_for_scene(str(scene_id))
        except Exception:  # noqa: BLE001 — Stash down / unknown scene
            return None
        best, best_d = None, float(tol)
        for m in markers:
            if m.get("primary_tag") != tag:
                continue
            d = abs(float(m["seconds"]) - float(time))
            if d <= best_d:
                best, best_d = m, d
        return best

    def remove_apex(
        self, scene_id: str, time: float, tag: str | None = None, tol: float = 2.0,
        marker_id: str | None = None,
    ) -> dict:
        """Delete the apex marker on `scene_id` nearest `time` (or exactly
        `marker_id`, if it's one of this scene's markers under the tag) — the
        inverse of create_apex. Returns {removed, marker_id}. The taste 👍 that the
        original save recorded is left in place (undo it with 👎 if you want)."""
        if marker_id is not None:
            tag = tag or self.cfg.markers.tag_name
            try:
                mine = self.client().markers_for_scene(str(scene_id))
            except Exception:  # noqa: BLE001
                mine = []
            m = next((x for x in mine if str(x.get("marker_id")) == str(marker_id)
                      and x.get("primary_tag") == tag), None)
        else:
            m = self.find_apex(scene_id, time, tag=tag, tol=tol)
        if not m:
            return {"removed": 0, "marker_id": None}
        self.client().destroy_scene_markers([m["marker_id"]])
        self._note_marker(tag or self.cfg.markers.tag_name, remove_id=m["marker_id"])
        self._taste_src_cache.clear()
        self._taste_modes_cache.clear()
        return {"removed": 1, "marker_id": m["marker_id"]}

    def search_text(
        self, text: str, top_k: int | None = 60, taste: bool = False,
        per_scene: int | None = 3, min_score: float | None = None,
        neg_weight: float = 0.5,
    ) -> list[Hit]:
        """CLIP text -> nearest moments. Supports blended queries: words
        prefixed with '-' are pushed AWAY from ("beach -crowd -text"), so you
        can steer results without re-typing the whole prompt (`neg_weight` sets
        how hard). `min_score` returns *all* moments at least that close (the
        Explore match-strength floor); `top_k=None` is unbounded. With `taste`,
        the results are re-ranked by your trained preference model."""
        vec = self._clip_query_vector(text, neg_weight=neg_weight)
        clip = self._clip_name()
        hits = self.index(clip).search(
            vec, top_k=top_k, per_scene=per_scene, min_score=min_score
        )
        return self._rerank_by_taste(hits, clip) if taste else hits

    # --- taste model (explicit thumbs → personalized ranking) ----------------

    def _label_store(self):
        from ..labels import LabelStore

        return LabelStore(self.cfg.modeling.labels_path)

    def _label_lock(self):
        """Hold the labels file (for changes that save only when something changed)."""
        from .. import atomic

        return atomic.edit_lock(self.cfg.modeling.labels_path)

    def _label_edit(self):
        """Hold the labels file across load → change → save (see LabelStore.editing)."""
        from ..labels import LabelStore

        return LabelStore.editing(self.cfg.modeling.labels_path)

    def add_label(
        self, key: str, time: float, label: int,
        profile: str | None = None, scene_id: str | None = None,
    ) -> dict:
        profile = profile or self.cfg.markers.tag_name
        with self._label_edit() as store:
            store.add(key, float(time), int(label), profile, scene_id=scene_id)
        self._labels_since_train += 1
        self._measure_state_update(add=1)
        # Reflect the new rating immediately: without this the cached taste
        # sources/modes/board scores stay stale until the next autotrain (~25
        # ratings) or a manual Train — so ratings appeared not to "take" and the
        # board kept scoring against an older taste. Caches rebuild lazily on the
        # next query (a cheap re-score for the modes/centroid scorer).
        self._invalidate_after_rating()
        pos, neg = store.counts(profile)
        return {"profile": profile, "positive": pos, "negative": neg}

    def exposure(self):
        """The megaboard's showings / responses per scene (peaks.exposure)."""
        from pathlib import Path

        from ..exposure import ExposureStore

        path = Path(self.cfg.modeling.dir) / "board_exposure.json"
        st = self.__dict__.get("_exposure")
        if st is None or st.path != path or st.store is not self.store():
            st = self._exposure = ExposureStore(path, store=self.store())
        return st

    def record_board_exposure(self, shows: dict | None = None, pos: dict | None = None,
                              neg: dict | None = None) -> dict:
        """A batch from the megaboard: weighted showings and responses per scene."""
        n = self.exposure().record(shows=shows, pos=pos, neg=neg)
        return {"scenes": n}

    ENGAGE_WEIGHT = 0.3

    def record_engagement(self, scene_id: str, t: float, kind: str = "dwell") -> dict:
        """A soft positive from watching: you sought to `t` in the Review player
        and stayed. Stored as a low-weight "engage" label (training only — never a
        👍, never in the taste centroid), at most one per 10 s of a scene, and
        dropped again if you reject the scene."""
        if not self.cfg.modeling.taste_engagement:
            return {"kept": False, "reason": "off"}
        sid = str(scene_id)
        if sid in self.hidden_scene_ids():
            return {"kept": False, "reason": "rejected"}
        key = self._key_for_scene(sid, self._model_name())
        if not key:
            return {"kept": False, "reason": "not embedded"}
        profile = self.cfg.markers.tag_name
        with self._label_lock():
            store = self._label_store()
            if any(lab.key == key and abs(lab.time - float(t)) < 10.0 for lab in store.for_profile(profile)):
                return {"kept": False, "reason": "already known"}
            store.add(key, float(t), 1, profile, scene_id=sid, source="engage", weight=self.ENGAGE_WEIGHT)
            store.save()
        return {"kept": True, "kind": kind}

    def _drop_engagement(self, scene_id: str) -> int:
        sid = str(scene_id)
        try:
            with self._label_lock():
                store = self._label_store()
                n = store.remove_where(lambda lab: lab.source == "engage" and str(lab.scene_id) == sid)
                if n:
                    store.save()
            return n
        except Exception:  # noqa: BLE001 — never block a grade
            return 0

    def delete_taste(
        self,
        profile: str | None = None,
        within_minutes: float | None = None,
        purge_apexes: bool = False,
    ) -> dict:
        """Erase learned taste: all 👍/👎 ratings for a profile, or only those
        from the last `within_minutes` (an undo). Retrains from what remains if
        both classes survive, else drops the trained model. Saved apex markers in
        Stash are NOT touched — they're separate curated favourites — unless
        `purge_apexes` is set on a full wipe, which also deletes every apex marker
        for the profile (a true scorched-earth reset)."""
        profile = profile or self.cfg.markers.tag_name
        with self._label_edit() as store:
            if within_minutes and within_minutes > 0:
                from time import time as _now

                removed = store.remove(profile, newer_than=_now() - within_minutes * 60.0)
            else:
                removed = store.remove(profile)  # everything for this profile
        self._invalidate_taste_caches()
        self.reset_labels_since_train()
        pos, neg = store.counts(profile)

        retrained = model_deleted = False
        if within_minutes and pos >= 1 and neg >= 1:
            # enough remains → refit so the model reflects the reduced history
            try:
                self.train_taste(profile=profile)
                retrained = True
            except Exception:  # noqa: BLE001 — fall through to dropping the model
                model_deleted = self._delete_taste_models(profile)
        else:
            # full wipe, or not enough labels left to train → remove the model(s)
            model_deleted = self._delete_taste_models(profile)

        out = {
            "profile": profile, "removed": removed, "positive": pos, "negative": neg,
            "retrained": retrained, "model_deleted": model_deleted,
        }
        # scorched-earth: on a full wipe, also delete the apex markers in Stash so
        # the taste centroid has nothing left to rebuild from (For You goes empty).
        full_wipe = not (within_minutes and within_minutes > 0)
        if purge_apexes and full_wipe:
            try:
                # apex markers live under the profile's marker tag — the same
                # enumeration the taste centroid reads (the default profile's tag
                # is the configured marker tag; others tag by profile name)
                ids = [
                    mk["marker_id"]
                    for mk in self.client().iter_markers_by_tag(profile)
                    if mk.get("marker_id")
                ]
                self.client().destroy_scene_markers(ids)
                out["apexes_removed"] = len(ids)
                self._forget_markers(profile)
                self._invalidate_taste_caches()  # centroid now rebuilds empty
            except Exception as e:  # noqa: BLE001 — labels/model are already gone
                out["apexes_removed"] = 0
                out["apex_error"] = str(e)
        return out

    def _delete_taste_models(self, profile: str) -> bool:
        """Delete every trained taste model for `profile` (across embedding
        spaces) and drop any in-memory copies. Returns True if anything went."""
        from pathlib import Path

        from ..pipeline import safe_tag

        prefix = safe_tag(profile) + "__"
        taste_dir = Path(self.cfg.modeling.dir) / "taste"
        removed = False
        if taste_dir.is_dir():
            for p in taste_dir.glob(prefix + "*.pkl"):
                try:
                    p.unlink()
                    removed = True
                except OSError:
                    pass
        with self._taste_lock:
            for k in [k for k in self._taste if Path(k).name.startswith(prefix)]:
                self._taste.pop(k, None)
        if removed:
            self._invalidate_taste_caches()  # board falls back to centroid scoring
        return removed

    def autotrain_due(self, profile: str | None = None) -> bool:
        """True when enough new ratings have piled up to retrain in the
        background — and there's at least one 👍 and one 👎 (a classifier needs
        both classes). 0 in config disables auto-training."""
        n = self.cfg.modeling.autotrain_every
        if n <= 0 or self._labels_since_train < n:
            return False
        pos, neg = self._label_store().counts(profile or self.cfg.markers.tag_name)
        return pos >= 1 and neg >= 1

    def reset_labels_since_train(self) -> None:
        self._labels_since_train = 0

    def label_counts(self, profile: str | None = None) -> dict:
        profile = profile or self.cfg.markers.tag_name
        pos, neg = self._label_store().counts(profile)
        return {"profile": profile, "positive": pos, "negative": neg}

    def _taste_path(self, profile: str, model: str):
        from pathlib import Path

        from ..pipeline import safe_tag

        return Path(self.cfg.modeling.dir) / "taste" / f"{safe_tag(profile)}__{model}.pkl"

    # tier → weight of its best moments as weak positives
    _TIER_WEAK = {"merveilleuse": 0.5, "legendaire": 0.5, "exceptionnelle": 0.35}

    def _weak_taste_rows(self, profile: str, model: str):
        """(weak rows, in-taste scene keys) — what you've already told Stash,
        turned into training signal:
        - ⭐ markers the label store never saw (saved before the scene embedded)
        - the 3 best moments (≥10 s apart, by the current scorer) of each scene
          graded Exceptionnelle / Légendaire / Merveilleuse
        - 3 random moments of each rejected scene, as soft negatives
        Tier and reject rows are scaled so, in total, they never outweigh your
        explicit ratings. The in-taste keys are kept out of background negatives."""
        from ..pipeline import WeakLabel

        idx = self.index(model)
        sid_key: dict[str, str] = {}
        for k, m in idx.key_meta.items():
            if m.get("scene_id") is not None:
                sid_key.setdefault(str(m["scene_id"]), k)
        labs = self._label_store().for_profile(profile)
        near: dict[str, list[float]] = {}
        for lab in labs:
            near.setdefault(lab.key, []).append(float(lab.time))
        weak: list = []
        saved_at: dict[str, list[float]] = {}   # your saves → their 👍 weigh double
        try:
            for mk in self._saved_markers(profile):
                key = sid_key.get(str(mk.get("scene_id")))
                if key:
                    saved_at.setdefault(key, []).append(float(mk.get("seconds") or 0.0))
                key = sid_key.get(str(mk.get("scene_id")))
                t = float(mk.get("seconds") or 0.0)
                if key and not any(abs(t - x) < 2.0 for x in near.get(key, [])):
                    weak.append(WeakLabel(key, t, 1, 1.0, "marker", evaluate=True))
                    near.setdefault(key, []).append(t)
        except Exception:  # noqa: BLE001 — Stash down: your labels only
            return weak, set()
        gone = self._taste_gone(model) if profile == self.cfg.markers.tag_name else {}
        for key, m in gone.items():                  # scenes you deleted: their markers went with them
            for t in m.get("saved") or ():
                saved_at.setdefault(key, []).append(t)
                if not any(abs(t - x) < 2.0 for x in near.get(key, [])):
                    weak.append(WeakLabel(key, t, 1, 1.0, "marker", evaluate=True))
                    near.setdefault(key, []).append(t)
        self._saved_at = saved_at   # train_taste boosts the 👍s you also saved

        in_taste: set[str] = set()
        if profile != self.cfg.markers.tag_name:
            return weak, in_taste   # grades describe your main taste, not a sub-profile
        try:
            rows = self._catalogue_all()
        except Exception:  # noqa: BLE001
            return weak, in_taste
        scores, _ = self._taste_scores(model, profile=profile)
        rng = np.random.default_rng(0)
        tier_rows, rej_rows = [], []
        for r in rows:
            key = sid_key.get(str(r["scene_id"]))
            span = idx._key_rows.get(key) if key else None
            if not span or span[1] <= span[0]:
                continue
            start, end = span
            times = idx.times[start:end]
            if r["tier"] in self._TIER_WEAK:
                in_taste.add(key)
                if scores is None:
                    continue
                picked: list[float] = []
                for i in np.argsort(-scores[start:end]):
                    t = float(times[int(i)])
                    if all(abs(t - x) >= 10.0 for x in picked):
                        picked.append(t)
                    if len(picked) == 3:
                        break
                tier_rows += [WeakLabel(key, t, 1, self._TIER_WEAK[r["tier"]], "tier") for t in picked]
            elif r["tier"] == "rejected" and not r.get("no_learn"):
                for i in rng.choice(end - start, size=min(3, end - start), replace=False):
                    rej_rows.append(WeakLabel(key, float(times[int(i)]), 0, 0.3, "reject"))

        tier_rows += [WeakLabel(key, t, 1, self._TIER_WEAK[m["tier"]], "tier") for key, m in gone.items() if m.get("tier") in self._TIER_WEAK for t in m.get("best") or ()]

        def _cap(extra: list, budget: float) -> list:
            tot = sum(x.weight for x in extra)
            if tot > budget > 0:
                for x in extra:
                    x.weight *= budget / tot
            return extra

        # a big graded library can hold thousands of tier scenes; a sample of them
        # teaches as much and keeps training fast
        cap = max(300, 2 * sum(1 for lab in labs if lab.label == 1))
        if len(tier_rows) > 3 * cap:
            keep = rng.choice(len(tier_rows), 3 * cap, replace=False)
            tier_rows = [tier_rows[i] for i in sorted(keep)]
        if len(rej_rows) > 3 * cap:
            keep = rng.choice(len(rej_rows), 3 * cap, replace=False)
            rej_rows = [rej_rows[i] for i in sorted(keep)]
        pos_w = sum(1.0 for lab in labs if lab.label == 1) + sum(1.0 for x in weak if x.label == 1)
        neg_w = sum(1.0 for lab in labs if lab.label == 0)
        weak += _cap(tier_rows, max(pos_w, 50.0)) + _cap(rej_rows, max(neg_w, 50.0))
        return weak, in_taste

    def _taste_eval_path(self, profile: str, model: str):
        return self._taste_path(profile, model).with_suffix(".eval.jsonl")

    def taste_quality(self, profile: str | None = None, model: str | None = None,
                      last: int = 20) -> dict:
        """The benchmark history: one entry per training, newest last."""
        import json

        profile = profile or self.cfg.markers.tag_name
        model = model or self._model_name()
        p = self._taste_eval_path(profile, model)
        hist = []
        try:
            for ln in p.read_text().splitlines()[-last:]:
                if ln.strip():
                    hist.append(json.loads(ln))
        except (OSError, ValueError):
            pass
        return {"profile": profile, "model": model, "history": hist,
                "latest": hist[-1] if hist else None, "schedule": self.measure_schedule()}

    def train_taste(self, profile: str | None = None, model: str | None = None,
                    mode: str = "quick", job=None) -> dict:
        """Fit the taste model from your thumbs (plus what your grades and
        markers imply), in one embedding space.

        `mode="quick"` (every autotrain, "Train now"): refit the model variant the
        last full measure chose — no benchmark, seconds to a minute.
        `mode="full"` ("Train & measure", and overnight when enough is new): try
        every variant, benchmark each on held-out scenes, keep the winner, and
        log the result to the quality history. `job` gets progress updates."""
        from ..pipeline import train_profile
        from . import forensics

        profile = profile or self.cfg.markers.tag_name
        model = model or self._model_name()
        mc = self.cfg.modeling
        full = mode == "full"

        def say(stage: str, frac: float) -> None:
            if job is not None:
                if job.cancelled:
                    raise RuntimeError("cancelled — the previous taste model is unchanged")
                job.progress = {"stage": stage, "pct": round(float(frac), 3)}

        say("Gathering what you've rated and graded", 0.0)
        cache = self._taste_cache()
        self._saved_at = {}
        weak, in_taste = (self._weak_taste_rows(profile, model) if mc.taste_weak_labels
                          else ([], set()))
        if full:
            ctx = str(mc.taste_context).strip().lower()
            kind, context = mc.taste_classifier, ("auto" if ctx == "auto" else int(float(ctx or 0)))
        else:   # reuse what the last full measure picked (linear, no context before any)
            last = self.taste_quality(profile, model, last=1)["latest"] or {}
            kind, context = last.get("kind", "logreg"), int(last.get("context", 0) or 0)
        with self._train_lock, forensics.busy("taste-measure" if full else "taste-train"):
            clf, stats = train_profile(
                self._label_store(), cache, model, profile,
                kind=kind, recency_halflife_days=mc.recency_halflife_days,
                # your likes + ⭐-saves are mostly positives, so without a negative
                # contrast the model saturates ("everything is your taste"). Augment
                # with a random library background as implicit negatives — cleaned
                # of in-taste moments when the PU filter is on.
                background_ratio=2.0 if mc.taste_pu_filter else 1.0,
                weak=weak, exclude_bg_keys=in_taste if mc.taste_pu_filter else None,
                pu_filter=mc.taste_pu_filter, context=context, evaluate=full,
                progress=say, boost=self._saved_at,
            )
        try:
            stats["saved"] = self.saved_moments_audit(profile)
        except Exception:  # noqa: BLE001 — Stash down: the card just omits it
            pass
        say("Saving", 0.99)
        return self._finish_taste_training(clf, stats, profile, model, full=full)

    def _finish_taste_training(self, clf, stats: dict, profile: str, model: str,
                               full: bool = True) -> dict:
        import json
        import time as _t

        out = self._taste_path(profile, model)
        out.parent.mkdir(parents=True, exist_ok=True)
        prev = self.taste_quality(profile, model, last=1)["latest"]
        clf.save(out)
        with self._taste_lock:
            self._taste.pop(str(out), None)
        self._invalidate_taste_caches()  # board must re-score with the new model
        self._warm_taste_scores(model)   # …in the background, not on your next pivot
        res = {"model": model, "profile": profile, "mode": "full" if full else "quick", **stats}
        if not full:
            if prev:
                res["measured_at"] = prev.get("ts")
            return res
        entry = {"ts": _t.time(), "kind": stats["kind"], "context": stats.get("context", 0),
                 "samples": stats["samples"], "sources": stats.get("sources", {}),
                 "saved": stats.get("saved"),
                 "pu_dropped": stats.get("pu_dropped", 0), **(stats.get("holdout") or {})}
        try:
            with open(self._taste_eval_path(profile, model), "a") as fh:
                fh.write(json.dumps(entry) + "\n")
        except OSError:
            pass
        self._measure_state_update(reset=True)
        if prev and prev.get("auc") is not None and entry.get("auc") is not None:
            res["auc_delta"] = round(entry["auc"] - prev["auc"], 3)
        return res

    # --- when to run the full measure again --------------------------------------

    def _measure_state_path(self):
        from pathlib import Path

        return Path(self.cfg.modeling.dir) / "taste" / "measure_state.json"

    def _measure_state(self) -> dict:
        import json

        from .. import atomic

        d = atomic.read_json_owned(self._measure_state_path(), default=None)
        return d if isinstance(d, dict) else {"signals": 0, "last_full": 0.0}

    def _measure_state_update(self, add: int = 0, reset: bool = False) -> None:
        """Count new ratings/grades since the last full measure (persisted, so a
        restart doesn't forget them); `reset` marks a measure just finished."""
        import json
        import time as _t

        with self._taste_lock:
            st = self._measure_state()
            if reset:
                st = {"signals": 0, "last_full": _t.time()}
            else:
                st["signals"] = int(st.get("signals", 0)) + add
            try:
                p = self._measure_state_path()
                p.parent.mkdir(parents=True, exist_ok=True)
                atomic.write_text(p, json.dumps(st))
            except OSError:
                pass

    def measure_schedule(self) -> dict:
        """What the quality card shows about the next overnight measure."""
        mc = self.cfg.modeling
        st = self._measure_state()
        return {"signals": int(st.get("signals", 0)), "needed": int(mc.taste_measure_min_signals),
                "hour": int(mc.taste_measure_hour), "last_full": st.get("last_full") or None}

    def measure_due(self, now: float | None = None) -> bool:
        """Overnight full measure: at the configured local hour, once enough new
        ratings/grades piled up, and not twice in one night."""
        import time as _t

        hour = int(self.cfg.modeling.taste_measure_hour)
        now = _t.time() if now is None else now
        if hour < 0 or _t.localtime(now).tm_hour != hour:
            return False                      # the clock first: the state is read only in the hour
        sch = self.measure_schedule()
        if sch["signals"] < sch["needed"]:
            return False
        return (now - float(sch["last_full"] or 0)) > 20 * 3600

    # --- taste scoring that respects temporal context --------------------------

    def _row_bounds(self, idx):
        """Per-row (start, end) of its scene's rows — cached on the index."""
        cached = getattr(idx, "_peaks_row_bounds", None)
        if cached is not None and cached[0] == idx.size:
            return cached[1], cached[2]
        lo = np.zeros(idx.size, dtype=np.int64)
        hi = np.zeros(idx.size, dtype=np.int64)
        for s, e in idx._key_rows.values():
            lo[s:e], hi[s:e] = s, e
        idx._peaks_row_bounds = (idx.size, lo, hi)
        return lo, hi

    def _taste_proba_rows(self, clf, idx, rows) -> np.ndarray:
        """Taste probability for arbitrary index rows; a context model gets
        each row's ±w neighbours from its own scene."""
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size == 0:
            return np.zeros((0,), dtype=np.float32)
        w = int(getattr(clf, "context", 0) or 0)
        base = idx.take(rows)
        if not w:
            return np.asarray(clf.predict_proba(base), dtype=np.float32).reshape(-1)
        lo, hi = self._row_bounds(idx)
        acc = np.zeros_like(base)
        cnt = np.zeros((rows.size, 1), dtype=np.float32)
        for d in range(-w, w + 1):
            r = rows + d
            ok = (r >= lo[rows]) & (r < hi[rows])
            if ok.any():
                acc[ok] += idx.take(r[ok])
                cnt[ok] += 1
        feats = np.hstack([base, acc / np.maximum(cnt, 1)])
        return np.asarray(clf.predict_proba(feats), dtype=np.float32).reshape(-1)

    _SCORE_CHUNK = 8192   # rows per scoring work unit

    def _taste_proba_all(self, clf, idx, spans: list[tuple[int, int]] | None = None,
                         out: np.ndarray | None = None) -> np.ndarray:
        """Taste probability for every indexed row — or only the rows of `spans`
        (whole scenes: the new ones after an embed), written into `out` — in bounded
        chunks spread over the cores (peaks.cores)."""
        import os

        from .. import cores
        from ..classifier import with_context

        w = int(getattr(clf, "context", 0) or 0)
        out = np.zeros(idx.size, dtype=np.float32) if out is None else out
        # work units: contiguous row ranges (≈8k rows), whole scenes when context
        # is on (a frame's window must not reach into the next scene)
        units: list[list[tuple[int, int]]] = []
        step = self._SCORE_CHUNK
        if spans is not None:
            cur, n = [], 0
            for s, e in sorted(spans):
                cur.append((s, e))
                n += e - s
                if n >= step:
                    units.append(cur)
                    cur, n = [], 0
            if cur:
                units.append(cur)
        elif not w:
            units = [[(s, min(idx.size, s + step))] for s in range(0, idx.size, step)]
        else:
            cur, n = [], 0
            for s, e in sorted(idx._key_rows.values()):
                cur.append((s, e))
                n += e - s
                if n >= step:
                    units.append(cur)
                    cur, n = [], 0
            if cur:
                units.append(cur)

        def score(unit):
            feats = [with_context(idx.rows(s, e), w) if w else idx.rows(s, e) for s, e in unit]
            p = np.asarray(clf.predict_proba(np.vstack(feats) if len(feats) > 1 else feats[0]),
                           dtype=np.float32).reshape(-1)
            o = 0
            for s, e in unit:
                out[s:e] = p[o:o + (e - s)]
                o += e - s

        try:   # (0: as many as the shared pool has)
            workers = int(os.environ.get("PEAKS_SCORE_THREADS", "0"))
        except ValueError:
            workers = 0
        for _ in cores.each(score, units, most=1 if len(units) < 4 else max(0, workers)):
            pass
        return out

    def _row_at(self, idx, key: str, t: float) -> int | None:
        span = idx._key_rows.get(key)
        if not span or span[1] <= span[0]:
            return None
        s, e = span
        return s + int(np.argmin(np.abs(idx.times[s:e] - t)))

    def _taste_model(self, profile: str, model: str):
        from ..classifier import TasteClassifier

        p = self._taste_path(profile, model)
        if not p.exists():
            return None
        with self._taste_lock:
            if str(p) not in self._taste:
                try:
                    self._taste[str(p)] = TasteClassifier.load(p)
                except Exception:  # noqa: BLE001 — tolerate a mid-write retrain
                    return None
            return self._taste.get(str(p))

    def has_taste(self, profile: str | None = None, model: str | None = None) -> bool:
        profile = profile or self.cfg.markers.tag_name
        model = model or self._model_name()
        return self._taste_path(profile, model).exists() or self._taste_path(profile, self._clip_name()).exists()

    def _rerank_by_taste(
        self, hits: list[Hit], model: str, profile: str | None = None,
        relevance_weight: float = 0.2,
    ) -> list[Hit]:
        """Re-order the (already query-relevant) results by your taste model,
        with the original relevance kept as a gentle tiebreak. Taste is primary
        because this only runs when you've explicitly asked for "my taste".
        No-op if there's no model for this space."""
        profile = profile or self.cfg.markers.tag_name
        clf = self._taste_model(profile, model)
        if clf is None or not hits:
            return hits
        idx = self.index(model)
        rows = [self._row_at(idx, h.key, h.time) for h in hits]
        ok = np.array([r is not None for r in rows])
        taste = np.zeros(len(hits), dtype=np.float32)
        if ok.any():
            taste[ok] = self._taste_proba_rows(clf, idx, [r for r in rows if r is not None])
        ss = np.array([h.score for h in hits], dtype=np.float32)
        span = float(ss.max() - ss.min()) or 1.0
        snorm = (ss - float(ss.min())) / span
        final = (1.0 - relevance_weight) * taste + relevance_weight * snorm
        return [hits[i] for i in np.argsort(-final)]

    # --- "For You": taste centroid, recommendations, active learning ---------

    def _taste_sources(self, model: str, rebuild: bool = False, profile: str | None = None):
        """Unit vectors of your loved moments in `model` space — apex markers
        plus thumbs-up labels — stacked oldest→newest, with a parallel list of
        their {key,time,scene_id,kind}. Scoped to a taste `profile` (its Stash
        marker tag + its label set); cached per (model, profile); `rebuild`
        re-reads the Stash markers and the label store."""
        profile = profile or self.cfg.markers.tag_name
        ckey = (model, profile)
        if not rebuild and ckey in self._taste_src_cache:
            return self._taste_src_cache[ckey]
        idx = self.index(model)
        sid_key: dict[str, str] = {}
        for k, m in idx.key_meta.items():
            sid = m.get("scene_id")
            if sid is not None:
                sid_key.setdefault(str(sid), k)
        vecs, sources, seen = [], [], set()

        def _add(key, t, scene_id, kind):
            sig = (key, round(float(t), 1))
            if key is None or sig in seen:
                return
            v = idx.vector_at(key, float(t))
            if v is None:
                return
            vecs.append(self._unit(v))
            sources.append(
                {"key": key, "time": round(float(t), 2), "scene_id": scene_id, "kind": kind}
            )
            seen.add(sig)

        # apex markers — the moments you explicitly saved
        try:
            for mk in self._saved_markers(profile):
                sid = mk.get("scene_id")
                if sid:
                    _add(sid_key.get(str(sid)), mk.get("seconds") or 0.0, str(sid), "apex")
        except Exception:  # noqa: BLE001 — Stash down: fall back to labels only
            pass
        # thumbs-up labels — from the swipe trainer / viewer
        try:
            for lab in self._label_store().for_profile(profile):
                if lab.label == 1 and getattr(lab, "source", "explicit") == "explicit":
                    _add(lab.key, lab.time, lab.scene_id, "thumb")
        except Exception:  # noqa: BLE001
            pass

        dim = idx.dim or 1
        arr = np.stack(vecs).astype(np.float32) if vecs else np.zeros((0, dim), dtype=np.float32)
        self._taste_src_cache[ckey] = (arr, sources)
        return arr, sources

    def _taste_centroid(self, model: str, recent: int = 0, rebuild: bool = False, profile: str | None = None):
        """(unit centroid, count, sources). `recent`>0 averages only your latest
        N loved moments — the 'what you're into lately' view. `profile` scopes it
        to one taste profile (default = the configured tag)."""
        arr, sources = self._taste_sources(model, rebuild=rebuild, profile=profile)
        if arr.shape[0] == 0:
            return None, 0, sources
        a = arr[-recent:] if (recent and recent < arr.shape[0]) else arr
        return self._unit(a.mean(axis=0)), int(a.shape[0]), sources

    def _taste_modes(self, model: str, profile: str | None = None):
        """Your loved set as K unit "mode" centroids, not one averaged point — so
        scoring can reward a moment near *any* of your distinct interests instead
        of only the bland midpoint between them. With few loved moments each is its
        own mode (≈ nearest-neighbour); above the cap they're k-means clusters.
        Returns a K×dim unit matrix, or None when there's no taste yet."""
        profile = profile or self.cfg.markers.tag_name
        ckey = (model, profile)
        cached = self._taste_modes_cache.get(ckey)
        if cached is not None:
            return cached
        arr, _ = self._taste_sources(model, profile=profile)
        L = int(arr.shape[0])
        if L == 0:
            return None
        k = max(1, min(L, int(self.cfg.modeling.taste_modes)))
        if L <= k:
            modes = arr  # each loved moment is its own mode
        else:
            try:
                from sklearn.cluster import KMeans

                km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(arr)
                modes = km.cluster_centers_.astype(np.float32)
            except Exception:  # noqa: BLE001 — sklearn hiccup → fall back to the mean
                modes = self._unit(arr.mean(axis=0))[None, :]
        # unit-normalise rows so a dot with unit frame vectors is cosine similarity
        norms = np.linalg.norm(modes, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        modes = (modes / norms).astype(np.float32)
        self._taste_modes_cache[ckey] = modes
        return modes

    def _hidden_path(self):
        from pathlib import Path

        return Path(self.cfg.modeling.dir) / "hidden_scenes.json"

    def hidden_scene_ids(self) -> set[str]:
        """Scenes you 1★'d ('mark for deletion') — hidden from every peaks feed,
        board, and pivot. A local set (no per-request Stash call), populated by
        peaks' own mark-for-deletion; loaded once and cached in memory."""
        cached = getattr(self, "_hidden_set", None)
        if cached is not None:
            return cached
        import json

        ids: set[str] = set()
        p = self._hidden_path()
        try:
            if p.exists():
                ids = {str(x) for x in json.loads(p.read_text())}
        except Exception:  # noqa: BLE001 — a bad/missing file just means nothing hidden
            ids = set()
        self._hidden_set = ids
        return ids

    def set_scene_hidden(self, scene_id: str, hidden: bool) -> None:
        with self.__dict__.setdefault("_hidden_lock", threading.RLock()):   # two quick 1★/unhide never drop one
            return self._set_scene_hidden_unlocked(scene_id, hidden)

    def _set_scene_hidden_unlocked(self, scene_id: str, hidden: bool) -> None:
        """Add/remove a scene from the hidden set (persisted). Driven by the
        rating: 1★ ('mark for deletion') hides it, a higher/cleared rating unhides."""
        import json

        ids = set(self.hidden_scene_ids())
        sid = str(scene_id)
        if (sid in ids) == bool(hidden):
            return                                     # already so: no fsync'd rewrite per grade
        if hidden:
            ids.add(sid)
        else:
            ids.discard(sid)
        self._hidden_set = ids
        p = self._hidden_path()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            atomic.write_text(p, json.dumps(sorted(ids)))
        except Exception:  # noqa: BLE001 — persistence best-effort
            pass

    def recommend(
        self, top_k: int = 60, model: str | None = None,
        per_scene: int = 2, recent: int = 0, rebuild: bool = False,
        exclude: set | None = None, shuffle: bool | None = None,
        seed: int | None = None, min_score: float | None = None,
        profile: str | None = None,
    ) -> dict:
        """Moments across the whole library ranked for you — retrieve-then-rerank:
        the taste centroid pulls a generous candidate pool (fast, spans the
        library), then your trained taste classifier reranks that pool (so your
        👎 passes and "Train now" shape the feed, not just your 👍). Falls back
        to pure centroid ranking when there's no trained model yet. `exclude` is
        a set of scene_ids to drop (Taste Radio uses it to keep the stream
        endless — never replay what you've already seen). `shuffle` reorders the
        candidate pool with a rank-weighted random shuffle so each rebuild
        surfaces a fresh mix (strong matches stay likely near the top); it
        defaults to `rebuild`, so an explicit "Rebuild from my taste" varies
        while background refreshes stay stable."""
        model = model or self._model_name()
        if shuffle is None:
            shuffle = rebuild
        if rebuild:
            self._invalidate_taste_caches()
        c, n, sources = self._taste_centroid(model, recent=recent, rebuild=rebuild, profile=profile)
        if c is None:
            return {"hits": [], "sources": 0, "total": 0, "model": model, "reranked": False}
        # retrieve a pool larger than we'll show, so the reranker has room to
        # surface moments the centroid alone ranked lower (and exclusion still fills).
        pool = self.index(model).search(c, top_k=max(top_k * 6, 300), per_scene=per_scene)
        if exclude:
            exclude = {str(s) for s in exclude}
            pool = [h for h in pool if str(h.scene_id) not in exclude]
        if min_score is not None:  # taste floor: only moments this close to your taste
            pool = [h for h in pool if h.score >= min_score]
        reranked = self._taste_model(profile or self.cfg.markers.tag_name, model) is not None
        ranked = self._rerank_by_taste(pool, model, profile=profile) if reranked else pool
        if shuffle:
            ranked = self._shuffle_ranked(ranked, top_k, seed)
        diversity = self.cfg.modeling.feed_diversity
        hits = self._diversify(ranked, model, top_k, diversity)
        return {
            "hits": hits, "sources": n, "total": len(sources),
            "model": model, "reranked": reranked, "diversified": diversity > 0,
        }

    def _shuffle_ranked(
        self, ranked: list[Hit], top_k: int, seed: int | None = None
    ) -> list[Hit]:
        """Rank-weighted random reorder of the candidate pool: sample without
        replacement with weights that decay by rank, so highly-ranked moments
        stay probable near the front but every call yields a different mix. The
        temperature is tied to `top_k` so the shuffle spans roughly the moments
        that could actually make the feed, not the whole long tail."""
        n = len(ranked)
        if n <= 1:
            return ranked
        rng = np.random.default_rng(seed)
        temp = float(max(top_k, 20))
        w = np.exp(-np.arange(n) / temp)
        p = w / w.sum()
        order = rng.choice(n, size=n, replace=False, p=p)
        return [ranked[int(i)] for i in order]

    def _invalidate_after_rating(self) -> None:
        """A 👍/👎 changes the taste sources (centroid, modes) at once, but with a
        trained model the per-moment scores only change at the next retrain — so
        keep those (a library-wide re-score is the slow part of a pivot). The
        Stash markers are cached separately and survive a rating too."""
        self._taste_src_cache.clear()
        self._taste_modes_cache.clear()
        by_classifier = any(v[1] == "classifier" for v in list(self._board_score_cache.values()) if v)
        if not by_classifier:          # modes/centroid scoring depends on the ratings
            self._board_score_cache.clear()
            self._board_universe_cache.clear()
            self._peak_index_cache = None
            self._scene_seg_cache = None

    _MARKER_TTL = 600.0

    def _taste_markers(self, profile: str) -> list:
        """Your saved (apex) markers for `profile`, cached for 10 minutes and
        updated in place when you save/unsave from Peaks — so ratings and pivots
        don't re-page every marker out of Stash each time."""
        import time as _t

        cache = self.__dict__.setdefault("_marker_cache", {})
        hit = cache.get(profile)
        if hit is not None:
            if _t.monotonic() - hit[0] >= self._MARKER_TTL:
                self._refresh_markers_bg(profile)     # past its freshness: answer now, re-read behind
            return hit[1]
        failed = self.__dict__.get("_marker_fail_at", 0.0)
        if _t.monotonic() - failed < 60:               # Stash was down a moment ago: don't stall every page
            return []
        try:
            markers = list(self._quick_client().iter_markers_by_tag(profile))  # 5 s, no retries
        except Exception:
            self._marker_fail_at = _t.monotonic()
            raise
        cache[profile] = (_t.monotonic(), markers)
        return markers

    def _refresh_markers_bg(self, profile: str) -> None:
        """Re-page the saved moments from Stash in the background (once at a
        time per profile). A save/unsave made meanwhile wins: the fresh list is
        only installed if the cached one wasn't changed while it was read."""
        import time as _t

        busy = self.__dict__.setdefault("_marker_refreshing", set())
        with self.__dict__.setdefault("_marker_gate", threading.Lock()):
            if profile in busy:
                return
            busy.add(profile)
        edits = self.__dict__.setdefault("_marker_edits", {})
        seen = edits.get(profile, 0)

        def run():
            try:
                markers = list(self.client().iter_markers_by_tag(profile))
                cache = self.__dict__.setdefault("_marker_cache", {})
                if edits.get(profile, 0) == seen and profile in cache:
                    cache[profile] = (_t.monotonic(), markers)
            except Exception:  # noqa: BLE001 — Stash blip: keep the list we have
                pass
            finally:
                busy.discard(profile)

        threading.Thread(target=run, daemon=True, name="peaks-markers").start()

    def _saved_markers(self, profile: str) -> list:
        """The moments you saved — the tag's markers minus the ones the legacy
        scorer wrote automatically ("apex 0.873"), which say nothing about you."""
        from ..playlist import is_auto_marker

        return [m for m in self._taste_markers(profile)
                if not is_auto_marker(m.get("title") or "", profile)]

    def saved_moments_audit(self, profile: str | None = None) -> dict:
        """Where your saved moments stand, for the Taste card: how many there are,
        how many already count as a 👍 (weighted ×2 in training), how many are
        added from the marker alone, how many sit on scenes not embedded yet —
        and how many auto-scored legacy markers are being ignored."""
        profile = profile or self.cfg.markers.tag_name
        allm = self._taste_markers(profile)
        saved = self._saved_markers(profile)
        idx = self.index(self._model_name())
        sid_key: dict[str, str] = {}
        for k, m in idx.key_meta.items():
            if m.get("scene_id") is not None:
                sid_key.setdefault(str(m["scene_id"]), k)
        pos: dict[str, list[float]] = {}
        for lab in self._label_store().for_profile(profile):
            if lab.label == 1 and getattr(lab, "source", "explicit") == "explicit":
                pos.setdefault(lab.key, []).append(float(lab.time))
        rated = added = not_embedded = 0
        for m in saved:
            key = sid_key.get(str(m.get("scene_id")))
            if not key:
                not_embedded += 1
            elif any(abs(t - float(m.get("seconds") or 0)) < 2.0 for t in pos.get(key, [])):
                rated += 1
            else:
                added += 1
        return {"tag": profile, "saved": len(saved), "rated": rated, "added": added,
                "not_embedded": not_embedded, "auto_ignored": len(allm) - len(saved)}

    def _forget_markers(self, profile: str | None = None) -> None:
        cache = self.__dict__.setdefault("_marker_cache", {})
        if profile is None:
            cache.clear()
        else:
            cache.pop(profile, None)

    def _warm_taste_scores(self, model: str, profile: str | None = None) -> None:
        """Re-score the library in the background right after a retrain; until it
        finishes, boards keep using the previous scores (never a blank wait)."""
        self._refresh_scores_bg(model, profile or self.cfg.markers.tag_name)

    def _invalidate_taste_caches(self) -> None:
        """Drop the cached taste centroid, per-moment scores and board universe so
        the next feed/board reflects new ratings or a freshly trained model.
        Trained-model scores are kept: they carry the model's signature, so a
        new model marks them stale and they're re-scored in the background
        while boards keep using them (a library pass takes minutes)."""
        self._taste_src_cache.clear()
        self._taste_modes_cache.clear()
        meta = self.__dict__.setdefault("_score_meta", {})
        for k in [k for k in list(self._board_score_cache) if k not in meta]:
            del self._board_score_cache[k]
        self._board_universe_cache.clear()
        self._peak_index_cache = None   # peaks depend on the taste scorer
        self._scene_seg_cache = None    # so do the per-scene segment spans

    def _taste_scores(self, model: str, profile: str | None = None, wait: bool = True):
        """(see _taste_scores_raw) — but never scores from another build of the index:
        a rebuild in between would misalign every row."""
        out = self._taste_scores_raw(model, profile, wait)
        scores = out[0] if isinstance(out, tuple) else None
        if scores is not None:
            idx = self._index.get(model)
            if idx is not None and getattr(scores, "shape", (None,))[0] != idx.size:
                self._invalidate_taste_caches()
                return None, "pending"
        return out

    def _taste_scores_raw(self, model: str, profile: str | None = None, wait: bool = True):
        """One taste score per indexed moment, for the whole library. Uses your
        trained classifier's probability when a model exists (a learned,
        multi-modal boundary that recognises your *diverse* taste), otherwise
        scores each moment by its similarity to your *nearest loved mode* — so a
        moment close to any of your distinct interests scores high, not just those
        near the average of everything. Returns (scores[idx.size], scored_by) or
        (None, None) with no taste yet.

        Trained-model scores are expensive (a pass over every frame — minutes on
        a big library), so they're stale-while-revalidate: after a retrain or new
        embeds the previous scores keep serving (re-aligned to the index) while a
        background pass replaces them, and they're saved to disk so a restart
        doesn't start from nothing. With nothing to serve yet, `wait=False`
        returns (None, "pending") at once instead of blocking a request."""
        profile = profile or self.cfg.markers.tag_name
        ckey = (model, profile)
        meta_all = self.__dict__.setdefault("_score_meta", {})
        idx = self.index(model)
        msig = self._model_sig(profile, model)
        cached = self._board_score_cache.get(ckey)
        meta = meta_all.get(ckey)
        if cached is not None and meta is not None and msig is None:
            # the trained model is gone: drop its scores, fall back to modes
            self._board_score_cache.pop(ckey, None)
            meta_all.pop(ckey, None)
            cached = meta = None
        if cached is None and msig is not None:
            loaded = self._load_scores(profile, model)
            if loaded is not None:
                cached, meta = loaded
                self._board_score_cache[ckey] = cached
                meta_all[ckey] = meta
        if cached is not None and meta is not None:
            rsig = self._rows_sig(idx)
            if meta["rows_sig"] != rsig:           # new embeds: re-align, refresh later
                # scenes still waiting from an earlier remap stay waiting (their zeros carry over)
                missing = set(meta.get("missing") or ()) if meta.get("stale") and meta.get("missing") is not None else set()
                full = meta.get("stale") and meta.get("missing") is None   # a full pass was already owed
                cached = (self._remap_scores(cached[0], meta["key_rows"], idx, missing), cached[1])
                meta = {**meta, "rows_sig": rsig, "key_rows": dict(idx._key_rows), "stale": True,
                        "missing": None if full else missing}
                self._board_score_cache[ckey] = cached
                meta_all[ckey] = meta
            if meta.get("stale") or meta["model_sig"] != msig:
                self._refresh_scores_bg(model, profile)
            return cached
        if cached is not None:
            return cached
        if not wait:                       # a page: never stand in line for a library pass
            self._refresh_scores_bg(model, profile)
            return None, "pending"
        # one computation at a time: the post-train warm-up and a request asking at
        # the same moment share a single library pass instead of doing it twice
        with self.__dict__.setdefault("_score_lock", threading.Lock()):
            cached = self._board_score_cache.get(ckey)
            if cached is not None:
                return cached
            return self._compute_taste_scores(model, profile, ckey)

    INCREMENTAL_MAX = 0.25       # more than this share of the library new: the full pass is simpler

    def _rescore_new_only(self, model: str, profile: str, ckey) -> bool:
        """After new embeds with the same taste model: score only the scenes that
        weren't scored before (the rest were carried over to their new rows) —
        seconds instead of a pass over every frame. False when a full pass is due
        (a new model, nothing to build on, or most of the library is new)."""
        meta = self.__dict__.setdefault("_score_meta", {}).get(ckey)
        cached = self._board_score_cache.get(ckey)
        if not meta or cached is None or not meta.get("stale") or meta.get("missing") is None:
            return False
        idx = self.index(model)
        msig = self._model_sig(profile, model)
        if msig is None or meta.get("model_sig") != msig or cached[0].shape[0] != idx.size:
            return False
        spans = [idx._key_rows[k] for k in meta["missing"] if k in idx._key_rows]
        rows = sum(e - a for a, e in spans)
        if rows > self.INCREMENTAL_MAX * max(1, idx.size):
            return False
        scores = np.array(cached[0], dtype=np.float32, copy=True)
        if spans:
            clf = self._taste_model(profile, model)
            if clf is None:
                return False
            self._taste_proba_all(clf, idx, spans=spans, out=scores)
        out = (scores, cached[1])
        new_meta = {"model_sig": msig, "rows_sig": self._rows_sig(idx), "key_rows": dict(idx._key_rows),
                    "stale": False, "missing": None}
        self._board_score_cache[ckey] = out
        self.__dict__["_score_meta"][ckey] = new_meta
        self._save_scores(profile, model, scores, new_meta)
        return True

    def _compute_taste_scores(self, model: str, profile: str, ckey):
        idx = self.index(model)
        if idx.size == 0:
            return None, None
        msig = self._model_sig(profile, model)
        clf = self._taste_model(profile, model)
        if clf is not None:
            scores = self._taste_proba_all(clf, idx)
            scored_by = "classifier"
        else:
            modes = self._taste_modes(model, profile=profile)
            if modes is None:
                return None, None
            # cosine to every mode, keep each moment's best → spans your whole taste
            m = np.asarray(modes, dtype=np.float32)
            scores = idx.apply(lambda b: (b @ m.T).max(axis=1)).astype(np.float32)
            scored_by = "modes"
        out = (scores, scored_by)
        self._board_score_cache[ckey] = out
        if clf is not None and msig is not None:
            meta = {"model_sig": msig, "rows_sig": self._rows_sig(idx),
                    "key_rows": dict(idx._key_rows), "stale": False}
            self.__dict__.setdefault("_score_meta", {})[ckey] = meta
            self._save_scores(profile, model, scores, meta)
        return out

    # --- trained-score upkeep: signatures, re-alignment, disk, background refresh

    def _model_sig(self, profile: str, model: str):
        try:
            st = self._taste_path(profile, model).stat()
            return [st.st_mtime_ns, st.st_size]
        except OSError:
            return None

    @staticmethod
    def _rows_sig(idx) -> str:
        cached = getattr(idx, "_peaks_rows_sig", None)
        if cached is None:
            import hashlib

            h = hashlib.sha1()
            for k, (a, b) in sorted(idx._key_rows.items()):
                h.update(f"{k}:{a}:{b};".encode())
            cached = h.hexdigest()
            idx._peaks_rows_sig = cached
        return cached

    @staticmethod
    def _remap_scores(old: np.ndarray, old_rows: dict, idx, missing: set | None = None) -> np.ndarray:
        """Carry scores over to a rebuilt index (rows move when scenes are added):
        each scene's slice is copied to its new position; brand-new (or changed)
        scenes score 0 until the background pass reaches them — their keys go into
        `missing` (which may already hold scenes still waiting from before), so that
        pass can score just those."""
        out = np.zeros(idx.size, dtype=np.float32)
        for key, (s, e) in idx._key_rows.items():
            prev = old_rows.get(key)
            if prev and (prev[1] - prev[0]) == (e - s) and prev[1] <= old.shape[0]:
                out[s:e] = old[prev[0]:prev[1]]
            elif missing is not None and e > s:
                missing.add(key)
        if missing is not None:
            missing.intersection_update(idx._key_rows)            # scenes gone since: nothing to score
        return out

    def _scores_path(self, profile: str, model: str):
        return self._taste_path(profile, model).with_suffix(".scores.npy")

    def _save_scores(self, profile: str, model: str, scores: np.ndarray, meta: dict) -> None:
        import json

        p = self._scores_path(profile, model)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with atomic.temp_for(p) as tmp, open(tmp, "wb") as fh:
                np.save(fh, np.asarray(scores, dtype=np.float32))
            atomic.write_text(p.with_suffix(".json"), json.dumps(
                {"model_sig": meta["model_sig"], "rows_sig": meta["rows_sig"],
                 "key_rows": {k: list(v) for k, v in meta["key_rows"].items()}}))
        except OSError:
            pass

    def _load_scores(self, profile: str, model: str):
        """((scores, "classifier"), meta) from disk, or None. A different model
        signature still loads — served as stale while the refresh runs."""
        import json

        p = self._scores_path(profile, model)
        try:
            meta = json.loads(p.with_suffix(".json").read_text())
            scores = np.load(p).astype(np.float32, copy=False)
        except (OSError, ValueError):
            return None
        meta["key_rows"] = {k: tuple(v) for k, v in meta.get("key_rows", {}).items()}
        meta["stale"] = False
        return (scores, "classifier"), meta

    def _refresh_scores_bg(self, model: str, profile: str) -> None:
        """Re-score the library for (model, profile) in a background thread and
        swap the result in; single-flight."""
        running = self.__dict__.setdefault("_score_refreshing", set())
        ckey = (model, profile)
        with self.__dict__.setdefault("_score_refresh_gate", threading.Lock()):
            if ckey in running:
                return
            running.add(ckey)

        if self.__dict__.get("_index_building") or self.__dict__.get("_index_rebuilding"):   # not beside a rebuild: next request retries
            running.discard(ckey)
            return

        def run():
            from . import forensics

            try:
                with self.__dict__.setdefault("_score_lock", threading.Lock()), \
                        forensics.busy("taste-rescore"):
                    if not self._rescore_new_only(model, profile, ckey):
                        self._compute_taste_scores(model, profile, ckey)
                self._board_universe_cache.clear()     # derived from the scores
                self._peak_index_cache = None
                self._scene_seg_cache = None
            except Exception:  # noqa: BLE001 — keep serving what we have
                pass
            finally:
                running.discard(ckey)

        threading.Thread(target=run, daemon=True, name="peaks-taste-rescore").start()

    PAGE_SCORE_WAIT = 8.0

    def _taste_scores_soon(self, model: str, profile: str | None = None, timeout: float | None = None):
        """For a page that's built from the scores (the board, the statistics peaks):
        wait a few seconds at most for them, never for a whole library pass — then
        (None, "pending") and the page shows what's ready."""
        import time as _t

        timeout = self.PAGE_SCORE_WAIT if timeout is None else timeout
        end = _t.monotonic() + timeout
        while True:
            out = self._taste_scores(model, profile=profile, wait=False)
            if out[0] is not None or out[1] != "pending" or _t.monotonic() >= end:
                return out
            _t.sleep(0.25)

    def _board_universe(self, model: str, per_scene: int, profile: str | None = None):
        """Every scene's best taste-moment (plus up to `per_scene-1` more), ordered
        best-first across the whole library — so the board is guaranteed ≥1 moment
        for *every* scene you've indexed, not just the few nearest your taste's
        centre. (scored_by, list[Hit]) cached per (model, per_scene, profile)."""
        profile = profile or self.cfg.markers.tag_name
        key = (model, per_scene, profile)
        cached = self._board_universe_cache.get(key)
        if cached is not None:
            return cached
        scores, scored_by = self._taste_scores_soon(model, profile=profile)
        if scores is None:
            return None, []
        idx = self.index(model)
        # top-`per_scene` moments per scene, then globally best-first — vectorised
        # so a million-frame library builds in one pass, not a Python loop.
        sid_arr = np.asarray([str(s) if s is not None else "" for s in idx.scene_ids])
        _, inv = np.unique(sid_arr, return_inverse=True)
        grouped = np.lexsort((-scores, inv))  # by scene, best-first within scene
        inv_s = inv[grouped]
        pos = np.arange(inv_s.size)
        new_grp = np.empty(inv_s.size, dtype=bool)
        new_grp[0] = True
        new_grp[1:] = inv_s[1:] != inv_s[:-1]
        rank_in_scene = pos - np.maximum.accumulate(np.where(new_grp, pos, 0))
        chosen = grouped[rank_in_scene < per_scene]
        chosen = chosen[np.argsort(-scores[chosen])]  # global best-first
        hits = [
            Hit(scene_id=idx.scene_ids[i], key=idx.keys[i],
                time=float(idx.times[i]), score=float(scores[i]))
            for i in chosen.tolist()
        ]
        out = (scored_by, hits)
        self._board_universe_cache[key] = out
        return out

    def board_pool(
        self, count: int = 400, model: str | None = None,
        per_scene: int = 4, exclude: set | None = None,
        min_score: float = 0.0, seed: int | None = None, profile: str | None = None,
    ) -> dict:
        """The endless For You megaboard's supply of moments — full-library
        coverage, one peak per scene. Every scene contributes its best
        taste-moment (plus its next-best few for depth), scored by your trained
        model when you have one; `min_score` is then an *optional tightener*
        (0 = off → every scene's peak; raise it → only your strongest scenes).
        `exclude` (scene_ids already shown) marches the stream forward across
        batches. `count` moments come back as a rank-weighted random sample so
        strong matches surface first but the whole library stays reachable."""
        model = model or self._model_name()
        scored_by, uni = self._board_universe(model, per_scene, profile=profile)
        if not uni:
            return {"hits": [], "scenes": 0, "moments": 0, "model": model, "scored_by": None}
        pool = [h for h in uni if h.score >= min_score] if min_score > 0 else uni
        scenes_total = len({str(h.scene_id) for h in pool})
        moments_total = len(pool)
        if exclude:
            exclude = {str(s) for s in exclude}
            pool = [h for h in pool if str(h.scene_id) not in exclude]
        diversity = self.cfg.modeling.feed_diversity
        if min_score > 0:
            # The floor already gates quality → draw a *uniform-random* sample within
            # it, so the board is genuinely different every load instead of replaying
            # the same top-scored moments. (per-scene cap + a huge pool keep it varied.)
            hits = self._sample_uniform(pool, count, seed)
        elif diversity > 0 and len(pool) > count:
            # No floor → surface your strongest: a broad rank-weighted candidate
            # sample, then MMR-select so it spreads across your taste's modes.
            cand = self._sample_ranked(pool, min(len(pool), 3 * count), seed)
            hits = self._diversify(cand, model, count, diversity)
        else:
            hits = self._sample_ranked(pool, count, seed)
        return {
            "hits": hits, "scenes": scenes_total, "moments": moments_total,
            "model": model, "scored_by": scored_by,
        }

    def taste_validation(self, profile: str | None = None, wall: int = 48) -> dict:
        """Read-only diagnostics for the Experimental tab. Reuses the SAME
        `_taste_scores` the board scores with, so what you see here is exactly
        what drives For You / the megaboard. Reports, per the embedded library:
        coverage (scenes with no moment above a floor), the per-scene best-score
        distribution, a coverage-vs-floor curve, sampling density, a stills wall
        of the *least* on-taste scenes, and pipeline-health context that explains
        WHY a scene may be uncovered (unembedded, thin taste, high floor) so an
        empty patch reads as a cause, not a bug. Computes nothing new — one pass
        over the existing index."""
        from ..failures import failure_log_for

        model = self._model_name()
        idx = self.index(model)
        try:
            es = self.embed_status()
        except Exception:  # noqa: BLE001 — Stash offline; embedded count still known
            es = {"embedded": (idx and len({s for s in idx.scene_ids if s})) or 0,
                  "total": None, "pending": None}
        c, n_examples, _ = self._taste_centroid(model, profile=profile)
        try:
            t_pos, t_neg = self._label_store().counts(profile or self.cfg.markers.tag_name)
        except Exception:  # noqa: BLE001
            t_pos, t_neg = None, None
        health = {
            "embedded_scenes": es.get("embedded"),
            "library_total": es.get("total"),
            "pending": es.get("pending"),
            "failed": len(failure_log_for(self.cfg)),
            "has_clip": self.has_clip_index(),
            "model": model,
            "taste_examples": int(n_examples or 0),
            "taste_positive": t_pos,
            "taste_negative": t_neg,
            "scorer": None,
        }
        if idx.size == 0:
            return {"ready": False,
                    "reason": "Nothing embedded yet — run an embed pass first.",
                    "health": health}
        scores, scored_by = self._taste_scores(model, profile=profile)
        health["scorer"] = scored_by
        if scores is None:
            return {"ready": False,
                    "reason": "No taste yet — save (⭐) or 👍 a few moments, then Train.",
                    "health": health}

        sid_arr = np.asarray([str(s) if s is not None else "" for s in idx.scene_ids])
        # per-scene BEST moment row, vectorised: order by (scene, best-first), take
        # the first row of each scene group — mirrors _board_universe's grouping.
        order = np.lexsort((-scores, sid_arr))
        sarr = sid_arr[order]
        first = np.empty(sarr.size, dtype=bool)
        first[0] = True
        first[1:] = sarr[1:] != sarr[:-1]
        best_rows = order[first]
        best_rows = best_rows[sid_arr[best_rows] != ""]      # drop the no-scene bucket
        best_scores = scores[best_rows].astype(np.float32)
        n_scenes = int(best_rows.size)

        # per-scene sampled-moment counts (density)
        uniq, cnt = np.unique(sid_arr, return_counts=True)
        real_cnt = cnt[uniq != ""]
        density = {
            "min": int(real_cnt.min()), "median": int(np.median(real_cnt)),
            "max": int(real_cnt.max()),
            "sparse_scenes": int((real_cnt < 4).sum()),  # <4 frames = few chances to score
        }

        # coverage-vs-floor curve (0.05 … 0.95)
        floors = [round(f / 20, 2) for f in range(1, 20)]
        curve = [{"floor": f, "covered": int((best_scores >= f).sum())} for f in floors]

        # per-scene best-score distribution (20 bins, 0..1)
        hist, edges = np.histogram(np.clip(best_scores, 0.0, 1.0), bins=20, range=(0.0, 1.0))
        dist = [{"lo": round(float(edges[i]), 3), "n": int(hist[i])} for i in range(20)]

        # stills wall: the LEAST on-taste scenes (their own best moment)
        low = best_rows[np.argsort(best_scores)][:wall]
        wall_items = []
        for i in low.tolist():
            sid = idx.scene_ids[i]
            t = round(float(idx.times[i]), 2)
            wall_items.append({
                "scene_id": sid, "key": idx.keys[i], "t": t,
                "score": round(float(scores[i]), 4),
                "thumb": f"/api/frame?key={idx.keys[i]}&t={idx.times[i]:g}",
                "stream": self.stream_url(sid, start=t) if sid else None,
            })

        return {
            "ready": True,
            "scenes": n_scenes,
            "score_range": [round(float(best_scores.min()), 4), round(float(best_scores.max()), 4)],
            "distribution": dist,
            "coverage_curve": curve,
            "density": density,
            "wall": wall_items,
            "health": health,
        }

    def _sample_uniform(
        self, pool: list[Hit], count: int, seed: int | None = None
    ) -> list[Hit]:
        """Unbiased random sample (without replacement) of `count` moments in
        random order — every moment in `pool` equally likely, no rank weighting.
        Shuffles even when the pool is ≤ `count`. Used when a taste floor is set:
        the floor is the quality gate, so within it the board should be truly
        random, not a replay of the top-scored moments."""
        n = len(pool)
        if n == 0:
            return []
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=min(count, n), replace=False)
        return [pool[int(i)] for i in idx]

    def _sample_ranked(
        self, ranked: list[Hit], count: int, seed: int | None = None
    ) -> list[Hit]:
        """Rank-weighted random sample (without replacement) of `count` moments
        from a best-first pool: weights decay by rank so strong matches are more
        likely, but a broad temperature keeps the whole tail reachable — the
        board never fixates on the same few hundred. Returns fewer than `count`
        only when the pool is smaller."""
        n = len(ranked)
        if n <= count:
            return ranked
        rng = np.random.default_rng(seed)
        temp = float(max(n / 4.0, count, 200.0))  # broad: spread across the pool
        w = np.exp(-np.arange(n) / temp)
        p = w / w.sum()
        order = rng.choice(n, size=count, replace=False, p=p)
        return [ranked[int(i)] for i in order]

    def _diversify(self, hits: list[Hit], model: str, k: int, diversity: float,
                   order_all: bool = False) -> list[Hit]:
        """Maximal Marginal Relevance: pick a top-`k` that balances taste-rank
        against variety, so the feed spans your taste instead of collapsing into
        near-duplicates of your single favourite. `diversity` in [0,1]: 0 keeps
        the pure ranking, higher trades relevance for spread. `order_all` runs the
        MMR greedy even when the pool already fits in `k`, so the result is
        re-ordered for variety (dissimilar picks spread apart) rather than left in
        score order — the performer reel wants an interleaved, non-repetitive
        sequence even when it keeps every candidate."""
        if diversity <= 0 or not hits:
            return hits[:k]
        if len(hits) <= k and not order_all:
            return hits[:k]
        idx = self.index(model)
        dim = idx.dim or 1
        rows = []
        for h in hits:
            v = idx.vector_at(h.key, h.time)
            rows.append(v if v is not None else np.zeros(dim, dtype=np.float32))
        c = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(c, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        c = c / norms  # unit rows → dot = cosine
        n = len(hits)
        rel = np.linspace(1.0, 0.0, n, dtype=np.float32)  # rank-based (best first)
        lam = 1.0 - float(np.clip(diversity, 0.0, 1.0))
        chosen = [0]
        max_sim = c @ c[0]  # similarity of every candidate to the first pick
        picked = {0}
        while len(chosen) < min(k, n):
            mmr = lam * rel - (1.0 - lam) * max_sim
            mmr[list(picked)] = -np.inf
            j = int(np.argmax(mmr))
            chosen.append(j)
            picked.add(j)
            max_sim = np.maximum(max_sim, c @ c[j])
        return [hits[i] for i in chosen]

    def next_uncertain(self, model: str | None = None, pool: int = 800,
                       profile: str | None = None) -> dict | None:
        """The unlabeled frame the taste model most needs you to rate — active
        learning. Candidates are a random library sample plus the top of the
        board (where a wrong call costs the most); the 30 nearest the decision
        boundary are then narrowed to the one least like the last frames you
        were asked about, so you're never shown ten near-identical stills.
        Hidden (rejected) scenes are skipped. Falls back to centroid-ambiguity,
        then random, when there's no model/centroid yet."""
        model = model or self._model_name()
        idx = self.index(model, refresh=True)  # pick up frames from an in-progress embed
        if idx.size == 0:
            return None
        profile = profile or self.cfg.markers.tag_name
        labeled = self._label_store().labeled_ids(profile)
        hidden = self.hidden_scene_ids()
        rng = np.random.default_rng()
        rows = rng.choice(idx.size, size=min(pool, idx.size), replace=False)
        clf = self._taste_model(profile, model)
        if clf is not None:
            cached = self._board_score_cache.get((model, profile))
            if cached is not None and cached[0] is not None and cached[0].shape[0] == idx.size:
                top = np.argpartition(-cached[0], min(200, idx.size - 1))[:200]
                rows = np.unique(np.concatenate([rows, top]))
            p = self._taste_proba_rows(clf, idx, rows)
            unc = -np.abs(p - 0.5)  # nearest the 0.5 decision boundary
        else:
            # use the centroid only if it's already cached — never trigger a
            # (network) marker rebuild from the swipe loop.
            cached = self._taste_src_cache.get((model, profile))
            if cached is not None and cached[0].shape[0] > 0:
                c = self._unit(cached[0].mean(axis=0))
                sims = idx.take(rows) @ c
                unc = -np.abs(sims - float(np.median(sims)))  # mid-similarity = ambiguous
            else:
                unc = rng.random(rows.shape[0])  # cold start: anything
        short: list[int] = []
        for j in np.argsort(-unc):
            i = int(rows[j])
            key, t = idx.keys[i], float(idx.times[i])
            if (key, round(t, 2)) in labeled or str(idx.scene_ids[i]) in hidden:
                continue
            short.append(i)
            if len(short) >= 30:
                break
        if not short:
            return None
        pick = short[0]
        size, recent = getattr(self, "_asked_recent", (0, []))
        recent = list(recent) if size == idx.size else []   # rows shift when the index grows
        if recent and len(short) > 1:
            cand = idx.take(np.asarray(short))
            seen = idx.take(np.asarray(recent))
            cn = cand / np.maximum(np.linalg.norm(cand, axis=1, keepdims=True), 1e-8)
            sn = seen / np.maximum(np.linalg.norm(seen, axis=1, keepdims=True), 1e-8)
            # uncertainty rank (0 = most) vs. similarity to what you just saw
            sim = (cn @ sn.T).max(axis=1)
            score = -np.arange(len(short)) / len(short) - sim
            pick = short[int(np.argmax(score))]
        self._asked_recent = (idx.size, (recent + [pick])[-20:])
        return {"key": idx.keys[pick], "time": round(float(idx.times[pick]), 2),
                "scene_id": idx.scene_ids[pick], "score": 0.0}

    def sample_frames(
        self, count: int = 10, model: str | None = None, seed: int | None = None
    ) -> list[dict]:
        """A batch of `count` uniformly-random distinct frames from the whole
        library — the Taste Picker collage. No taste model, no uncertainty, no
        labeled-set filtering: deliberately just random (re-picking an already
        loved frame is a harmless upsert on /api/label)."""
        model = model or self._model_name()
        idx = self.index(model, refresh=True)  # pick up frames from an in-progress embed
        if idx.size == 0:
            return []
        rng = np.random.default_rng(seed)
        rows = rng.choice(idx.size, size=min(count, idx.size), replace=False)
        return [
            {
                "key": idx.keys[i],
                "time": round(float(idx.times[i]), 2),
                "scene_id": idx.scene_ids[i],
            }
            for i in (int(r) for r in rows)
        ]

    def _moments_for_scenes(
        self, scene_ids, per_scene: int = 6, model: str | None = None
    ) -> list["Hit"]:
        """Up to `per_scene` frames spread across each given scene, as Hits —
        the moment pool behind 'more from this actress' (plays her scenes)."""
        from ..search import Hit

        model = model or self._model_name()
        idx = self.index(model)
        sid_key = idx.sid_key
        hits: list[Hit] = []
        for sid in scene_ids:
            key = sid_key.get(str(sid))
            if key is None:
                continue
            rows = idx._key_rows.get(key)
            if not rows:
                continue
            start, end = rows
            n = end - start
            step = max(1, n // per_scene)
            for i in range(start, end, step):
                hits.append(Hit(
                    scene_id=idx.scene_ids[i], key=idx.keys[i],
                    time=float(idx.times[i]), score=0.0,
                ))
        return hits

    def performer_board(
        self, scene_id: str, count: int = 300, per_scene: int = 6
    ) -> dict:
        """'More from this actress': resolve this scene's lead performer, pull
        her other scenes from Stash, keep the embedded ones, and return a
        shuffled pool of moments from them. `{performer, hits}` (empty hits when
        she has no other embedded scenes / Stash is unreachable)."""
        empty = {"performer": None, "hits": []}
        try:
            details = self.client().scene_details([str(scene_id)])
        except Exception:  # noqa: BLE001 — Stash down
            return empty
        perfs = (details.get(str(scene_id)) or {}).get("performers_detail") or []
        perfs = [p for p in perfs if p.get("id")]
        if not perfs:
            return empty
        model = self._model_name()
        idx = self.index(model)
        embedded = {str(m.get("scene_id")) for m in idx.key_meta.values()}

        # pick the performer with the most *embedded* scenes to play from
        best_name, best_scenes = None, []
        for p in perfs:
            scenes = self._scenes_of_performer(p["id"])         # from the catalogue: no Stash call per name
            keep = [s for s in scenes if str(s) in embedded]
            if len(keep) > len(best_scenes):
                best_name, best_scenes = p.get("name") or "this performer", keep
        if not best_scenes:
            return empty

        hits = self._moments_for_scenes(best_scenes, per_scene=per_scene, model=model)
        rng = np.random.default_rng()
        rng.shuffle(hits)
        return {"performer": best_name, "hits": hits[:count]}

    def performer_moment_matches(
        self, scene_id: str, t: float, count: int = 300, per_scene: int = 6,
        whole_peak: bool | None = None,
    ) -> dict:
        """'More of THIS moment, same actress': moments across this scene's lead
        performer's embedded scenes, ranked by visual similarity to the moment at
        (scene_id, t). Falls back to a spread of her scenes if the moment vector
        can't be located. `{performer, hits}`."""
        model = self._model_name()
        _pid, pname, scenes = self._resolve_performer(scene_id=scene_id)
        if not scenes:
            return {"performer": pname, "hits": []}
        key = self._key_for_scene(scene_id, model)
        v = self._moment_query(self.index(model), key, float(t), whole_peak) if key else None
        if v is None:  # can't locate the moment → her spread instead
            hits = self._moments_for_scenes(scenes, per_scene=per_scene, model=model)
        else:
            hits = self._ranked_moments_for_scenes(scenes, v, per_scene=per_scene, model=model)
        return {"performer": pname, "hits": hits[:count]}

    def scene_moments(
        self, scene_id: str, count: int = 300, per_scene: int = 60
    ) -> dict:
        """'More moments in THIS scene': a diverse, time-spread pool of moments
        drawn from a single scene. `{hits}`."""
        model = self._model_name()
        hits = self._moments_for_scenes([str(scene_id)], per_scene=per_scene, model=model)
        return {"hits": hits[:count]}

    def _ranked_moments_for_scenes(
        self, scene_ids, query_vec, per_scene: int = 6, model: str | None = None,
    ) -> list["Hit"]:
        """Top `per_scene` frames of each scene by cosine to `query_vec` (a unit
        vector — taste centroid or a CLIP text query), as Hits with the real
        score. The 'best moments' engine (vs `_moments_for_scenes`, which is
        time-spread with score 0)."""
        from ..search import Hit

        model = model or self._model_name()
        idx = self.index(model)
        if idx.size == 0 or query_vec is None:
            return []
        q = self._unit(np.asarray(query_vec, dtype=np.float32).reshape(-1))
        sid_key = idx.sid_key
        hits: list[Hit] = []
        for sid in scene_ids:
            key = sid_key.get(str(sid))
            if key is None:
                continue
            rows = idx._key_rows.get(key)
            if not rows:
                continue
            start, end = rows
            scores = idx.rows(start, end) @ q
            order = np.argsort(-scores)[:per_scene]
            for j in order:
                i = start + int(j)
                hits.append(Hit(
                    scene_id=idx.scene_ids[i], key=idx.keys[i],
                    time=float(idx.times[i]), score=float(scores[int(j)]),
                ))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits

    def _resolve_performer(self, name=None, performer_id=None, scene_id=None):
        """(performer_id, name, embedded_scene_ids) for a name / id / scene, keeping
        only her scenes that are embedded. Picks the best-embedded match on a name."""
        idx = self.index(self._model_name())
        embedded = {str(m.get("scene_id")) for m in idx.key_meta.values()}
        candidates = []
        if scene_id is not None:
            try:
                d = self.client().scene_details([str(scene_id)])
                candidates = [p for p in (d.get(str(scene_id)) or {}).get("performers_detail") or [] if p.get("id")]
            except Exception:  # noqa: BLE001
                candidates = []
        elif performer_id is not None:
            candidates = [{"id": str(performer_id), "name": name or ""}]
        elif name:
            try:
                candidates = self.client().find_performers(name)
            except Exception:  # noqa: BLE001
                candidates = []
        excluded = self._excluded_performers()
        candidates = [p for p in candidates if (p.get("name", "").strip().lower() not in excluded)]
        best = None
        for p in candidates:
            try:
                scenes = [s for s in self._scenes_of_performer(p["id"]) if str(s) in embedded]
            except Exception:  # noqa: BLE001
                scenes = []
            if best is None or len(scenes) > len(best[2]):
                best = (str(p["id"]), p.get("name") or name or "this performer", scenes)
        return best or (None, None, [])

    def performer_best(
        self, name=None, performer_id=None, scene_id=None, count: int = 200,
        per_scene: int = 6, query: str | None = None,
        min_score: float = 0.0, spread: bool = False,
    ) -> dict:
        """A performer's moments — by default her BEST, her embedded scenes' frames
        ranked by your taste centroid (or by a CLIP text `query`, 'her best
        lingerie'). `spread=True` instead returns a diverse, time-spread coverage of
        her scenes (the megaboard's 0% floor); `min_score>0` keeps only taste hits at
        or above that floor (tightening toward your taste). Returns `{performer,
        hits}` ready to save as a collection."""
        pid, pname, scenes = self._resolve_performer(name, performer_id, scene_id)
        if not scenes:
            return {"performer": pname, "hits": []}
        if query:  # focus on an attribute → rank in CLIP space
            model = self._clip_name()
            qvec = self._clip_query_vector(query)
            hits = self._ranked_moments_for_scenes(scenes, qvec, per_scene=per_scene, model=model)
        elif spread:  # diverse span of her scenes, no taste ranking (floor at 0%)
            # every scene gets its share of `count` (not the first scenes' 100 each)
            share = max(1, min(per_scene, -(-count // max(1, len(scenes)))))
            hits = self._moments_for_scenes(scenes, per_scene=share)
        else:      # rank by taste closeness in the DINO space
            model = self._model_name()
            qvec, _, _ = self._taste_centroid(model)
            if qvec is None:  # no taste yet → fall back to spread coverage
                hits = self._moments_for_scenes(scenes, per_scene=per_scene)
            else:
                hits = self._ranked_moments_for_scenes(scenes, qvec, per_scene=per_scene, model=model)
                if min_score > 0:  # tighten toward your taste
                    hits = [h for h in hits if h.score >= min_score]
        return {"performer": pname, "hits": hits[:count]}

    def _excluded_performers(self) -> set[str]:
        """Names to hide from the Performers tab — junk 'performers' that are
        really mis-applied tags (e.g. 'upscale'). Never touches Stash. Configurable
        via env PEAKS_PERFORMER_EXCLUDE (comma-separated); defaults to 'upscale'."""
        import os

        raw = os.environ.get("PEAKS_PERFORMER_EXCLUDE", "upscale")
        return {n.strip().lower() for n in raw.split(",") if n.strip()}

    def _people(self, row: dict) -> list[tuple[str, str]]:
        """Who's credited in a scene, (id, name) each once: not the names that are really tags."""
        gone = self._excluded_performers()
        return list({str(i): (str(i), n) for i, n in zip(row.get("performer_ids") or [], row.get("performers") or []) if n.strip().lower() not in gone}.values())

    def performer_stats(self, rebuild: bool = False) -> list[dict]:
        """Leaderboard of the library's performers by moments generated: for each
        performer appearing on an embedded scene, {id, name, scenes, moments, and
        taste_best/mean when a centroid exists}. Cached (Stash-heavy to build)."""
        hit = getattr(self, "_perf_stats_cache", None)          # read once: a purge may clear it meanwhile
        if not rebuild and hit is not None:
            return hit
        model = self._model_name()
        idx = self.index(model)
        # scene_id -> (key, n_frames)
        sid_key = idx.sid_key
        embedded = list(sid_key)
        if not embedded:
            self._perf_stats_cache = []
            return []
        details = None
        try:
            self._catalogue_all()                                 # the same metadata, already in memory
            got = {sid: self._meta.get(sid) or {} for sid in embedded}
            if all(got.values()):
                details = got
        except Exception:  # noqa: BLE001 — no catalogue: ask Stash as before
            details = None
        try:
            if details is None:
                details = self.client().scene_details(embedded)
        except Exception:  # noqa: BLE001 — Stash down
            cached = getattr(self, "_perf_stats_cache", None)
            if cached is not None:
                return cached  # a transient blip shouldn't blank a working tab
            raise  # cold cache: surface the real error, not a misleading "no performers"

        c, _, _ = self._taste_centroid(model)
        cu = self._unit(c) if c is not None else None
        dim = idx.dim or 1
        excluded = self._excluded_performers()
        # performer id -> {name, scenes:set, o, rating_sum, rating_n}
        perf: dict[str, dict] = {}
        for sid, meta in details.items():
            for p in meta.get("performers_detail") or []:
                if not p.get("id") or (p.get("name", "").strip().lower() in excluded):
                    continue
                e = perf.setdefault(str(p["id"]), {
                    "name": p.get("name", ""), "scenes": set(),
                    "o": 0, "rating_sum": 0.0, "rating_n": 0, "tiers": {},
                })
                e["scenes"].add(str(sid))
                e["o"] += int(meta.get("o_counter") or 0)
                # the O-count is a GRADE above 5★ (peaks.tiers), not an event
                # count — tally tiers instead of summing it
                t = tier_of(meta.get("rating100"), meta.get("o_counter"), vr=self.is_vr_meta(meta))
                e["tiers"][t] = e["tiers"].get(t, 0) + 1
                if meta.get("rating100") is not None:
                    e["rating_sum"] += float(meta["rating100"])
                    e["rating_n"] += 1

        rows = []
        centroids: dict[str, np.ndarray] = {}
        for pid, e in perf.items():
            moments = 0
            best = mean_sum = 0.0
            vsum = np.zeros(dim, dtype=np.float32)
            ranked: list[tuple[float, int]] = []  # (score, matrix_row) for her top moments
            for sid in e["scenes"]:
                rows_span = idx._key_rows.get(sid_key.get(sid, ""))
                if not rows_span:
                    continue
                start, end = rows_span
                moments += end - start
                blk = idx.rows(start, end)        # float32 (index may be float16)
                vsum += blk.sum(axis=0)
                if cu is not None:
                    s = blk @ cu
                    best = max(best, float(s.max()))
                    mean_sum += float(s.sum())
                    j = int(np.argmax(s))
                    ranked.append((float(s[j]), start + j))  # this scene's best frame
                else:
                    ranked.append((0.0, start))  # no taste yet: a representative frame
            if moments:
                centroids[pid] = self._unit(vsum)
            ranked.sort(reverse=True)

            def _stream(sid, t):
                try:
                    return self.stream_url(sid, start=t) if sid else None
                except Exception:  # noqa: BLE001 — a bad stream url shouldn't kill the board
                    return None

            top = [{
                "key": idx.keys[i], "t": round(float(idx.times[i]), 2),
                "scene_id": idx.scene_ids[i],
                "thumb": f"/api/frame?key={idx.keys[i]}&t={idx.times[i]:g}",
                "stream": _stream(idx.scene_ids[i], idx.times[i]),
            } for _, i in ranked[:6]]
            taste_mean = round(mean_sum / moments, 4) if (cu is not None and moments) else None
            rows.append({
                "id": pid, "name": e["name"], "scenes": len(e["scenes"]),
                "moments": int(moments),
                "taste_best": round(best, 4) if cu is not None else None,
                "taste_mean": taste_mean, "affinity": taste_mean,
                "o_counter": e["o"],
                "tiers": e["tiers"],
                "tier_score": sum(TIER_WEIGHT.get(t, 0) * n for t, n in e["tiers"].items()),
                "rating": round(e["rating_sum"] / e["rating_n"], 1) if e["rating_n"] else None,
                "top": top,
            })
        rows.sort(key=lambda r: r["moments"], reverse=True)
        self._perf_stats_cache = rows
        self._perf_stats_from_disk = False
        threading.Thread(target=self._perf_stats_disk_save, args=(rows,), daemon=True,
                         name="peaks-perf-stats-save").start()
        self._perf_centroids = centroids
        self._perf_rows_by_id = {r["id"]: r for r in rows}
        # her embedded scene ids, for the Statistics tab's per-performer peak counts
        self._perf_scenes_by_id = {pid: set(e["scenes"]) for pid, e in perf.items()}
        return rows

    # --- Statistics tab: peaks over the whole library --------------------------

    def _peak_score_fn(self, model: str):
        """(score_frames, source_label) for the peaks pipeline, or (None, reason).
        Mirrors `score`'s scorer selection, then falls back to the For You taste
        model and finally the taste centroid, so peaks are computable whenever any
        taste exists."""
        from pathlib import Path

        from ..classifier import TasteClassifier
        from ..pipeline import safe_tag

        tag = self.cfg.markers.tag_name
        p = Path(self.cfg.modeling.dir) / f"{safe_tag(tag)}.pkl"
        if p.exists():
            try:
                return TasteClassifier.load(p).predict_proba, "score model"
            except Exception:  # noqa: BLE001 — fall through to taste-based scorers
                pass
        clf = self._taste_model(tag, model)
        if clf is not None:
            return clf.predict_proba, "taste model"
        c, _, _ = self._taste_centroid(model)
        if c is not None:
            cu = self._unit(c)
            return (lambda vecs: np.asarray(vecs, dtype=np.float32) @ cu), "taste centroid"
        return None, "no taste yet"

    def _scene_segments(self, model: str | None = None, rebuild: bool = False):
        """`({scene_id: [Segment, ...]}, source)` — the apex segments (peaks) the
        scorer extracts from every embedded scene, via the same `score_scene`
        pipeline `peaks score` uses. Cached, keyed on the index size so new embeds
        recompute it. When `normalize=none` the hysteresis thresholds are drawn
        from the library score distribution (p90/p75) so the result is meaningful
        whichever scorer is active. Used by the peak-count stats (`_peak_index`)."""
        from dataclasses import replace

        from ..pipeline import score_scene
        from ..scoring import extract_segments, smooth

        model = model or self._model_name()
        idx = self.index(model)
        cached = getattr(self, "_scene_seg_cache", None)
        if not rebuild and cached is not None and cached[0] == idx.size:
            return cached[1]

        fn, source = self._peak_score_fn(model)
        if fn is None or idx.size == 0:
            out = ({}, source)
            self._scene_seg_cache = (idx.size, out)
            return out

        sc = self.cfg.scoring
        segments: dict[str, list] = {}
        if sc.normalize in ("", "none"):
            ts, by = self._taste_scores_soon(model) if source == "taste model" else (None, None)
            if ts is not None and by == "classifier":
                flat = ts   # same scores the board uses (context-aware, cached)
            else:
                flat = idx.apply(lambda b: np.asarray(fn(b), dtype=np.float32).reshape(-1))
            high = float(np.percentile(flat, 90.0)) if flat.size else sc.high
            low = float(np.percentile(flat, 75.0)) if flat.size else sc.low
            for key, (start, end) in idx._key_rows.items():
                sid = str((idx.key_meta.get(key) or {}).get("scene_id"))
                if not sid or sid == "None":
                    continue
                series = smooth(flat[start:end], sc.smooth_window)
                segs = extract_segments(
                    series, idx.times[start:end], high=high, low=low,
                    min_duration=sc.min_duration, merge_gap=sc.merge_gap,
                    max_duration=sc.max_duration or None, pad=sc.pad,
                )
                if segs:
                    segments[sid] = segs
        else:  # scene-z: thresholds are std-devs; honour the configured scoring
            scoring = replace(sc)
            for key, (start, end) in idx._key_rows.items():
                sid = str((idx.key_meta.get(key) or {}).get("scene_id"))
                if not sid or sid == "None":
                    continue
                segs = score_scene(idx.times[start:end], idx.rows(start, end), fn, scoring)
                if segs:
                    segments[sid] = segs

        out = (segments, source)
        self._scene_seg_cache = (idx.size, out)
        return out

    def _peak_index(self, model: str | None = None, rebuild: bool = False) -> dict:
        """`{peaks: {scene_id: [{t, score}, ...]}, total, scenes, source}` — the
        per-scene peaks as midpoint+score points (for the Statistics tab), derived
        from the shared `_scene_segments` pass. Cached on index size."""
        model = model or self._model_name()
        idx = self.index(model)
        cached = getattr(self, "_peak_index_cache", None)
        if not rebuild and cached is not None and cached[0] == idx.size:
            return cached[1]
        segments, source = self._scene_segments(model, rebuild=rebuild)
        peaks = {
            sid: [
                {"t": round(float(s.midpoint), 2), "score": round(float(s.peak_score), 4)}
                for s in segs
            ]
            for sid, segs in segments.items()
        }
        total = sum(len(v) for v in peaks.values())
        out = {"peaks": peaks, "total": total, "scenes": len(peaks), "source": source}
        self._peak_index_cache = (idx.size, out)
        return out

    def _scene_mtimes(self, model: str) -> dict[str, float]:
        """scene_id -> when Peaks last wrote its embedding (the 'analyzed at'
        signal for the freshness stats)."""
        cache = EmbeddingCache(self.cfg.embedding.cache_dir)
        idx = self.index(model)
        key_sid = {k: str((m or {}).get("scene_id")) for k, m in idx.key_meta.items()}
        out: dict[str, float] = {}
        for key, t in cache.mtimes(model).items():
            sid = key_sid.get(key)
            if sid and sid != "None":
                out[sid] = max(out.get(sid, 0.0), t)
        return out

    def statistics(self) -> dict:
        """Everything the Statistics tab shows: build health/backlog, a freshness
        timeline proving Peaks keeps ingesting new scenes, the peak leaderboards,
        and the standout on-taste scene."""
        import time

        model = self._model_name()
        idx = self.index(model)
        pk = self._peak_index(model)
        peaks = pk["peaks"]
        now = time.time()

        embedded = {str(m.get("scene_id")) for m in idx.key_meta.values() if m.get("scene_id")}
        try:
            total_library = self.client().scene_count()
        except Exception:  # noqa: BLE001 — Stash down
            total_library = None
        from ..failures import failure_log_for

        rows = self.performer_stats()
        perf_scenes = getattr(self, "_perf_scenes_by_id", {})
        rows_by_id = getattr(self, "_perf_rows_by_id", {})

        # freshness — scenes analyzed into the build over time (cache mtimes)
        scene_mtime = self._scene_mtimes(model)

        def window(days: float) -> dict:
            cutoff = now - days * 86400
            sids = [s for s, t in scene_mtime.items() if t >= cutoff]
            return {"scenes": len(sids), "peaks": sum(len(peaks.get(s, ())) for s in sids)}

        weeks = 12
        buckets = [0] * weeks
        for t in scene_mtime.values():
            w = int((now - t) // (7 * 86400))
            if 0 <= w < weeks:
                buckets[weeks - 1 - w] += 1  # oldest → newest
        last_sid = max(scene_mtime, key=scene_mtime.get) if scene_mtime else None

        # performer peak leaderboard
        peak_rows = []
        for pid, scenes in perf_scenes.items():
            p = sum(len(peaks.get(s, ())) for s in scenes)
            if p <= 0:
                continue
            r = rows_by_id.get(pid, {})
            peak_rows.append({
                "id": pid, "name": r.get("name", ""), "peaks": p,
                "scenes": len(scenes), "taste": r.get("taste_mean"),
            })
        peak_rows.sort(key=lambda r: r["peaks"], reverse=True)
        taste_rows = [r for r in rows if r.get("taste_mean") is not None]
        top_taste = max(taste_rows, key=lambda r: r["taste_mean"], default=None)

        # most on-taste scene — the single highest peak in the library
        best_sid, best_score = None, -1.0
        for sid, lst in peaks.items():
            for seg in lst:
                if seg["score"] > best_score:
                    best_score, best_sid = seg["score"], sid

        titles = {}
        want = [s for s in (best_sid, last_sid) if s]
        if want:
            try:
                titles = self.client().scene_details(want)
            except Exception:  # noqa: BLE001
                titles = {}

        def _scene_card(sid, extra=None):
            if not sid:
                return None
            m = titles.get(sid) or {}
            perfs = ", ".join(p.get("name", "") for p in (m.get("performers_detail") or []) if p.get("name"))
            card = {"scene_id": sid, "title": m.get("title") or f"scene {sid}", "performers": perfs}
            if extra:
                card.update(extra)
            return card

        return {
            "peak_term": "peaks",  # a "peak" = a scored apex segment
            "peak_source": pk["source"],
            "build": {
                "embedded_scenes": len(embedded),
                "library_scenes": total_library,
                "backlog": (total_library - len(embedded)) if total_library is not None else None,
                "frames": idx.size,
                "performers": len(perf_scenes),
                "total_peaks": pk["total"],
                "failures": len(failure_log_for(self.cfg)),
            },
            "freshness": {
                "timeline_weeks": buckets,
                "last_24h": window(1),
                "last_7d": window(7),
                "last_30d": window(30),
                "last_analyzed": _scene_card(
                    last_sid, {"at": scene_mtime.get(last_sid)} if last_sid else None
                ),
            },
            "top_actress_by_peaks": peak_rows[0] if peak_rows else None,
            "leaderboard": peak_rows[:10],
            "top_actress_by_taste": (
                {"id": top_taste["id"], "name": top_taste["name"], "taste": top_taste["taste_mean"]}
                if top_taste else None
            ),
            "most_ontaste_scene": _scene_card(
                best_sid, {"score": round(best_score, 4)} if best_sid else None
            ),
        }

    def stats_board(self, metric: str, id: str | None = None, count: int = 1500) -> dict:
        """Moments for a Statistics-tab card, so each stat is playable on the
        megaboard as its own distinct playlist. `{performer?, hits}`."""
        from ..search import Hit

        model = self._model_name()
        idx = self.index(model)

        if metric in ("actress", "most_peaks_actress", "most_ontaste_actress"):
            pid = id
            if metric != "actress":
                st = self.statistics()
                pick = st["top_actress_by_peaks"] if metric == "most_peaks_actress" else st["top_actress_by_taste"]
                pid = (pick or {}).get("id")
            if not pid:
                return {"hits": []}
            return self.performer_best(
                performer_id=pid, count=count, per_scene=40, min_score=0.0, spread=True
            )

        if metric == "most_ontaste_scene":
            sid = id
            if not sid:
                sid = (self.statistics().get("most_ontaste_scene") or {}).get("scene_id")
            if not sid:
                return {"hits": []}
            return {"hits": self.scene_moments(str(sid), count=count)["hits"]}

        if metric == "fresh":
            pk = self._peak_index(model)
            peaks = pk["peaks"]
            scene_mtime = self._scene_mtimes(model)
            sid_key = idx.sid_key
            order = sorted(scene_mtime, key=scene_mtime.get, reverse=True)
            hits: list[Hit] = []
            for sid in order:
                key = sid_key.get(sid)
                if key is None:
                    continue
                for seg in peaks.get(sid, ()):  # this scene's peaks, newest scenes first
                    hits.append(Hit(scene_id=sid, key=key, time=float(seg["t"]), score=float(seg["score"])))
                    if len(hits) >= count:
                        return {"hits": hits}
            return {"hits": hits}

        return {"hits": []}

    def similar_performers(self, performer_id: str, k: int = 8) -> list[dict]:
        """Performers whose moments sit closest to hers in embedding space —
        'if you like her, try these'. Cosine of unit performer centroids."""
        self.performer_stats()  # ensure centroids/rows are built
        cents = getattr(self, "_perf_centroids", {})
        rows = getattr(self, "_perf_rows_by_id", {})
        me = cents.get(str(performer_id))
        if me is None:
            return []
        out = []
        for pid, v in cents.items():
            if pid == str(performer_id):
                continue
            r = rows.get(pid, {})
            out.append({"id": pid, "name": r.get("name", ""),
                        "score": round(float(me @ v), 4), "top": r.get("top", [])})
        out.sort(key=lambda r: r["score"], reverse=True)
        return out[:k]

    def performer_detail(
        self, name=None, performer_id=None, count: int = 300, per_scene: int = 6,
    ) -> dict:
        """Everything the detail page needs: her best moments (hero + strip), her
        leaderboard stats, taste distribution, similar."""
        pid, pname, scenes = self._resolve_performer(name, performer_id, None)
        self.performer_stats()  # ensure the leaderboard rows/names are available
        row = getattr(self, "_perf_rows_by_id", {}).get(str(pid))
        if row and row.get("name"):  # prefer the real name over a generic fallback
            pname = row["name"]
        if not scenes:
            return {"performer": pname, "id": pid, "hits": [], "stats": row,
                    "distribution": None, "similar": []}
        model = self._model_name()
        c, _, _ = self._taste_centroid(model)
        hits = self.performer_best(performer_id=pid, name=pname, count=count, per_scene=per_scene)["hits"]

        # taste distribution over ALL her frames (not just the top)
        distribution = None
        if c is not None:
            idx = self.index(model)
            cu = self._unit(c)
            sid_key = idx.sid_key
            parts = []
            for sid in scenes:
                rs = idx._key_rows.get(sid_key.get(str(sid), ""))
                if rs:
                    parts.append(idx.rows(rs[0], rs[1]) @ cu)
            if parts:
                s = np.concatenate(parts)
                counts, edges = np.histogram(s, bins=20)
                distribution = {
                    "median": round(float(np.median(s)), 4),
                    "best": round(float(s.max()), 4),
                    "counts": [int(x) for x in counts],
                    "edges": [round(float(x), 4) for x in edges],
                }

        return {
            "performer": pname, "id": pid,
            "hits": hits,
            "stats": row,
            "distribution": distribution,
            "similar": self.similar_performers(pid),
        }

    def performer_roulette(self, min_moments: int = 20) -> dict:
        """A random performer, weighted toward your taste — 'surprise me'."""
        rows = [r for r in self.performer_stats() if r["moments"] >= min_moments]
        if not rows:
            rows = self.performer_stats()
        if not rows:
            return {"id": None, "name": None}
        w = np.array([max(0.01, (r.get("affinity") or 0.1)) for r in rows], dtype=np.float64)
        r = rows[int(np.random.default_rng().choice(len(rows), p=w / w.sum()))]
        return {"id": r["id"], "name": r["name"]}

    def hall_of_fame(self, top_n: int = 10, per_scene: int = 6, count: int = 300) -> dict:
        """Auto-generate a best-of collection for each of your top performers by
        taste affinity. Returns the collections created."""
        rows = sorted(self.performer_stats(), key=lambda r: (r.get("affinity") or 0), reverse=True)
        created = []
        for r in rows[:top_n]:
            best = self.performer_best(performer_id=r["id"], name=r["name"], count=count, per_scene=per_scene)
            apexes = []
            for h in best["hits"]:
                if not h.scene_id:
                    continue
                cs, ce = self.clip_span(h.key, float(h.time))   # smart, content-aware length
                apexes.append({
                    "scene_id": h.scene_id, "start": round(cs, 2), "end": round(ce, 2),
                    "duration": round(ce - cs, 2), "url": self.stream_url(h.scene_id, start=h.time),
                    "score": round(h.score, 4), "title": r["name"],
                })
            if apexes:
                saved = self.save_collection(f"{r['name']} — best of", apexes)
                created.append(saved)
        return {"created": created}

    def taste_visual(self, per_mode: int = 6, model: str | None = None, profile: str | None = None) -> dict:
        """Your taste shown as *frames*, not CLIP words: for each taste "mode"
        (a distinct cluster of what you like), the nearest frames in the library.
        `{modes: [{frames:[{key,time,scene_id,score,thumb}]}], sources}`."""
        model = model or self._model_name()
        idx = self.index(model)
        modes = self._taste_modes(model, profile=profile)
        if modes is None or idx.size == 0:
            return {"modes": [], "sources": 0}
        out, seen = [], set()
        for m in modes:
            frames = []
            for h in idx.search(self._unit(m), top_k=per_mode * 3, per_scene=1):
                sig = (h.key, round(h.time, 1))
                if sig in seen:
                    continue
                seen.add(sig)
                frames.append({
                    "key": h.key, "time": round(float(h.time), 2), "scene_id": h.scene_id,
                    "score": round(float(h.score), 3),
                    "thumb": f"/api/frame?key={h.key}&t={h.time:g}",
                })
                if len(frames) >= per_mode:
                    break
            if frames:
                out.append({"frames": frames})
        arr, _ = self._taste_sources(model, profile=profile)
        return {"modes": out, "sources": int(arr.shape[0])}

    def list_labels(
        self, profile: str | None = None, limit: int | None = None, offset: int = 0
    ) -> dict:
        """Your taste labels as editable frames — newest first, paginated so the
        For You editor loads on demand instead of decoding every thumbnail at once.
        `{labels:[{key,time,scene_id,label,thumb}], total, positive, negative,
        has_model}`."""
        profile = profile or self.cfg.markers.tag_name
        labs = sorted((lab for lab in self._label_store().for_profile(profile)
                       if getattr(lab, "source", "explicit") == "explicit"),
                      key=lambda x: (x.ts or 0.0), reverse=True)
        pos = sum(1 for lab in labs if lab.label == 1)
        page = labs[offset:] if limit is None else labs[offset:offset + max(0, int(limit))]
        items = [{
            "key": lab.key, "time": round(float(lab.time), 2), "scene_id": lab.scene_id,
            "label": int(lab.label), "thumb": f"/api/frame?key={lab.key}&t={lab.time:g}",
        } for lab in page]
        return {"labels": items, "total": len(labs), "positive": pos,
                "negative": len(labs) - pos, "has_model": self.has_taste(profile)}

    # --- any player's right-click: the moment on the scene's own timeline ---------------

    def scene_clock(self, scene_id: str, clock: float, start: float | None = None,
                    vdur: float | None = None) -> dict:
        """Where a player's clock is on the scene: Stash plays a file the browser
        can handle directly (the clock IS the scene clock; `start=` is ignored) and
        transcodes the rest from `start=` (the clock reads 0 there). The scene's
        length comes from its frames in the index — no Stash call. `{t, embedded}`."""
        clock = max(0.0, float(clock or 0.0))
        try:
            idx = self.index(self._model_name())
            key = idx.sid_key.get(str(scene_id))
            rows = idx._key_rows.get(key) if key else None
        except Exception:  # noqa: BLE001 — no index yet
            rows = None
        length = None
        try:                                            # the file's own length, as Stash reports it
            m = self._meta.get(str(scene_id)) or self.scene_meta([str(scene_id)]).get(str(scene_id)) or {}
            length = float(m["duration"]) if m.get("duration") else None
        except Exception:  # noqa: BLE001
            length = None
        if not length and rows and rows[1] > rows[0]:
            length = float(idx.times[rows[1] - 1])       # else: its last frame in the index
        s = float(start or 0.0)
        if s <= 1.0:
            t = clock
        elif vdur and length and float(vdur) >= 0.9 * length:
            t = clock                                   # the whole file: played directly
        elif not vdur or not length:
            t = clock if clock >= s - 1 else s + clock  # can't tell: a clock already past start is the scene's
        else:
            t = s + clock                               # a transcode starting at `start`
        return {"t": round(t, 2), "embedded": bool(rows)}

    def _pending_path(self):
        return self._state_dir() / "pending_labels.json"

    PENDING_DAYS = 30

    def add_pending_label(self, scene_id: str, t: float, label: int, profile: str | None = None) -> dict:
        """A 👍/👎 on a scene Peaks hasn't processed yet: kept, and applied once it is."""
        import json
        import time as _t

        from .. import atomic

        with self.__dict__.setdefault("_pending_lk", threading.Lock()):
            try:
                d = json.loads(self._pending_path().read_text())
            except (OSError, ValueError):
                d = []
            d = [x for x in d if not (x["scene_id"] == str(scene_id) and abs(x["t"] - float(t)) < 0.5
                                      and x.get("profile") == profile)]
            d.append({"scene_id": str(scene_id), "t": float(t), "label": int(label), "profile": profile, "at": _t.time()})
            atomic.write_json(self._pending_path(), d)
            return {"pending": len(d)}

    def remove_pending_label(self, scene_id: str, t: float, profile: str | None = None) -> dict:
        import json

        from .. import atomic

        with self.__dict__.setdefault("_pending_lk", threading.Lock()):
            try:
                d = json.loads(self._pending_path().read_text())
            except (OSError, ValueError):
                d = []
            d = [x for x in d if not (x["scene_id"] == str(scene_id) and abs(x["t"] - float(t)) < 0.5
                                      and x.get("profile") == profile)]
            atomic.write_json(self._pending_path(), d)
            return {"pending": len(d)}

    def apply_pending_labels(self) -> dict:
        """Labels waiting for their scene's frames: the ones that have them now become
        real 👍/👎; ones still waiting after PENDING_DAYS are dropped."""
        import json
        import time as _t

        from .. import atomic

        with self.__dict__.setdefault("_pending_lk", threading.Lock()):
            try:
                d = json.loads(self._pending_path().read_text())
            except (OSError, ValueError):
                return {"applied": 0, "waiting": 0}
            if not d:
                return {"applied": 0, "waiting": 0}
            model = self._model_name()
            keep, applied = [], 0
            for x in d:
                key = self._key_for_scene(x["scene_id"], model)
                if key:
                    try:
                        self.add_label(key, x["t"], x["label"], profile=x.get("profile"), scene_id=x["scene_id"])
                        applied += 1
                        continue
                    except Exception:  # noqa: BLE001 — try again next time
                        pass
                if _t.time() - float(x.get("at") or 0) < self.PENDING_DAYS * 86400:
                    keep.append(x)
            atomic.write_json(self._pending_path(), keep)
            return {"applied": applied, "waiting": len(keep)}

    def remove_label(self, key: str, time: float, profile: str | None = None) -> dict:
        """Delete one taste label (the editor's ×). Invalidates the taste caches
        so the centroid/visual refresh; the model updates on the next retrain."""
        profile = profile or self.cfg.markers.tag_name
        with self._label_lock():
            store = self._label_store()
            removed = store.remove_one(key, float(time), profile)
            if removed:
                store.save()
        if removed:
            self._invalidate_taste_caches()
        pos, neg = store.counts(profile)
        return {"removed": bool(removed), "positive": pos, "negative": neg}

    def taste_scale(self) -> dict | None:
        """Your library's taste cutoffs, for the plain-words scale (peaks.words):
        percentiles of every moment's score (tiles, For You, megaboard) and of
        every scene's best moment (cards). The same scores those screens show —
        the trained model's — so "Strong" means top 5% of YOUR library. None until
        the model's scores exist. Cached per score array."""
        model = self._model_name()
        idx = self.index_if_loaded(model)             # a page-load call: never builds the index
        if idx is None:
            return None
        try:
            scores, by = self._taste_scores(model, wait=False)
        except Exception:  # noqa: BLE001 — no model yet
            return None
        if scores is None or by not in ("classifier", "modes") or scores.shape[0] != idx.size or not idx.size:
            return None
        cached = getattr(self, "_scale_cache", None)
        if cached is not None and cached[0] is scores:
            return cached[1]
        qs = (25, 50, 75, 90, 95, 99)
        m = np.percentile(scores, qs)
        spans = sorted((a, b) for a, b in idx._key_rows.values() if b > a)
        scene = None
        if spans:
            best = np.maximum.reduceat(scores, np.array([a for a, _ in spans]))
            scene = {f"p{q}": round(float(v), 4) for q, v in zip(qs, np.percentile(best, qs))}
        out = {"by": by, "moment": {f"p{q}": round(float(v), 4) for q, v in zip(qs, m)},
               "scene": scene}
        self._scale_cache = (scores, out)
        return out

    def taste_metrics(
        self, model: str | None = None, threshold: float | None = None
    ) -> dict:
        """Make the taste score legible: score every embedded frame against your
        taste centroid (one matmul) and describe the distribution.

        The For You % is a cosine to your taste centroid — there is no absolute
        pass/fail, so 'good' is only meaningful *relative to your own library*.
        This returns the percentile bands that make a raw % interpretable (top
        1/5/10/25%), counts of moments **and distinct scenes** in each band (the
        real 'how many meet my taste' number), an optional absolute-threshold
        count, a histogram for a sparkline, and the label/source health counts.
        """
        model = model or self._model_name()
        counts = self.label_counts()
        base = {
            "has_taste": False,
            "model": model,
            "labels": {
                "positive": counts["positive"],
                "negative": counts["negative"],
                "has_model": self.has_taste(),
            },
        }
        # rebuild the centroid so the panel reflects labels/markers added since
        # the feed was last built (the src cache is otherwise only refreshed on a
        # feed rebuild); cheap, and only runs on a metrics load, not per slider tick.
        c, n, sources = self._taste_centroid(model, rebuild=True)
        idx = self.index(model)
        if c is None or idx.size == 0:
            return base

        n_apex = sum(1 for s in sources if s.get("kind") == "apex")
        n_thumb = sum(1 for s in sources if s.get("kind") == "thumb")
        base["sources"] = {"total": len(sources), "apex": n_apex, "thumbs_up": n_thumb, "used_in_centroid": n}
        # the pass over every frame is only made again when the library or what you love changed
        made_from = (model, getattr(idx, "gen", id(idx)), idx.size, c.tobytes())
        kept = self.__dict__.get("_taste_spread")
        if threshold is None and kept is not None and kept[0] == made_from:
            return {**base, **kept[1]}

        scores = idx.dot(c)  # chunked float32 (index may be float16)
        scene_ids = np.asarray([s if s is not None else "" for s in idx.scene_ids])
        sorted_scores = np.sort(scores)
        # per-scene best moment: "scenes on-taste at t" = scenes whose max ≥ t.
        uniq, inv = np.unique(scene_ids, return_inverse=True)
        scene_max = np.full(uniq.shape[0], -np.inf, dtype=np.float32)
        np.maximum.at(scene_max, inv, scores)

        def moments_ge(t: float) -> int:
            return int(scores.size - np.searchsorted(sorted_scores, t, side="left"))

        def scenes_ge(t: float) -> int:
            return int((scene_max >= t).sum())

        pcts = {q: float(np.percentile(scores, q)) for q in (50, 75, 90, 95, 99)}
        bands = [
            {"label": lbl, "pct": q, "cutoff": round(pcts[q], 4),
             "moments": moments_ge(pcts[q]), "scenes": scenes_ge(pcts[q])}
            for lbl, q in (("Top 1%", 99), ("Top 5%", 95), ("Top 10%", 90), ("Top 25%", 75))
        ]

        # CDF over the score range so the threshold slider counts client-side
        # (no per-tick server call): moments/scenes with score ≥ each step.
        lo, hi = float(sorted_scores[0]), float(sorted_scores[-1])
        steps = np.linspace(lo, hi, 101) if hi > lo else np.array([lo])
        m_ge = (scores.size - np.searchsorted(sorted_scores, steps, side="left")).astype(int)
        s_ge = (scene_max[:, None] >= steps[None, :]).sum(axis=0).astype(int)

        hist_counts, hist_edges = np.histogram(scores, bins=24)

        spread = {
            "has_taste": True,
            "indexed": {"frames": int(idx.size), "scenes": int(uniq.size)},
            "distribution": {
                "min": round(lo, 4), "mean": round(float(scores.mean()), 4),
                "p50": round(pcts[50], 4), "p75": round(pcts[75], 4),
                "p90": round(pcts[90], 4), "p95": round(pcts[95], 4),
                "p99": round(pcts[99], 4), "max": round(hi, 4),
            },
            "bands": bands,
            "histogram": {
                "edges": [round(float(e), 4) for e in hist_edges],
                "counts": [int(x) for x in hist_counts],
            },
            "cdf": {
                "thresholds": [round(float(t), 4) for t in steps],
                "moments_ge": [int(x) for x in m_ge],
                "scenes_ge": [int(x) for x in s_ge],
            },
        }
        self._taste_spread = (made_from, spread)
        out = {**base, **spread}
        if threshold is not None:
            t = float(threshold)
            out["threshold"] = {
                "value": round(t, 4),
                "moments": moments_ge(t),
                "scenes": scenes_ge(t),
                "percentile": round(float(np.searchsorted(sorted_scores, t, side="left")) / scores.size * 100, 1),
            }
        return out

    def has_clip_index(self) -> bool:
        cache = EmbeddingCache(self.cfg.embedding.cache_dir)
        return len(cache.keys(self._clip_name())) > 0

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    # CLIP zero-shot works better from a small ensemble of prompt templates than a
    # bare phrase; averaging their embeddings gives a sharper, less noisy direction.
    _CLIP_TEMPLATES = ("{}", "a photo of {}", "a video of {}", "a scene showing {}")

    def _clip_phrase_vector(self, phrase: str, template: bool) -> np.ndarray:
        """Unit CLIP text vector for a phrase — a single embed, or (template=True)
        the mean over a small prompt-template ensemble, renormalized."""
        if not template:
            return self._unit(self._clip_text_vector(phrase))
        mats = self._clip_text_batch([t.format(phrase) for t in self._CLIP_TEMPLATES])
        return self._unit(mats.mean(axis=0))

    def _clip_query_vector(self, text: str, neg_weight: float = 0.5,
                           template: bool = False) -> np.ndarray:
        """Build a query vector from a prompt with optional '-negative' terms.
        Positive phrase minus the negatives' direction, renormalized — standard
        CLIP embedding arithmetic. `template` wraps each phrase in a prompt-template
        ensemble (sharper text↔image alignment; used by the hybrid pivot)."""
        pos, neg = [], []
        for tok in text.split():
            if len(tok) > 1 and tok.startswith("-"):
                neg.append(tok[1:])
            else:
                pos.append(tok[1:] if (len(tok) > 1 and tok.startswith("+")) else tok)
        pos_phrase = " ".join(pos) or text  # all-negative: fall back to literal
        q = self._clip_phrase_vector(pos_phrase, template)
        if neg:
            q = self._unit(q - neg_weight * self._clip_phrase_vector(" ".join(neg), template))
        return q

    def _key_for_scene(self, scene_id: str, model: str) -> str | None:
        """Reverse-lookup a scene's cache key (the megaboard knows scene_id, not
        the fingerprint key)."""
        return self.index(model).sid_key.get(str(scene_id))

    def _ensure_clip(self):
        """Lazily build (once) the CLIP embedder used for text vectors. It's
        built as a short GPU borrow (never racing a job's batch), kept as a
        resident of the lease, and every query borrows the GPU between batches."""
        with self._clip_lock:
            if self._clip is None:
                from ..embedding import ClipEmbedder

                with self.gpu.borrow("loading the text-search model"):
                    self._clip = ClipEmbedder(
                        model_name=self._active_clip_model(),          # match the INDEX space, not
                        pretrained=self._active_clip_pretrained(),      # the (possibly stale) config
                        device=self.cfg.embedding.device or None,
                    ).text_only()                                      # only text is ever asked of it here
                self._text_resident()
        return self.gpu.guard(self._clip, borrow=True)

    def _clip_text_vector(self, text: str) -> np.ndarray:
        self._text_models_used()
        return self._ensure_clip().embed_text([text])[0]

    def _text_models_used(self) -> None:
        self._text_models_at = time.time()
        self.gpu.used("text-models")

    def _text_resident(self) -> None:
        """The text towers are one resident of the GPU lease: a job taking the
        GPU drops them once they've been idle a minute (and the scheduler after 10)."""
        self.gpu.resident("text-models", lambda: self.unload_idle_text_models(idle_s=0.0))

    def unload_idle_text_models(self, idle_s: float = 600.0) -> list[str]:
        """The CLIP (text) and CLAP (text) models leave the GPU after `idle_s`
        without a query — reloading takes seconds; keeping them held gigabytes
        of VRAM while the embed, Motion and Stash's decoder shared the card."""
        if time.time() - self.__dict__.get("_text_models_at", 0.0) < idle_s:
            return []
        gone = []
        with self._clip_lock:
            if self._clip is not None:
                self._clip = None
                gone.append("clip-text")
        with self.__dict__.setdefault("_clap_lock", threading.Lock()):
            if self.__dict__.pop("_clap_text", None) is not None:
                gone.append("clap-text")
        if gone:
            from ..embedding import free_gpu

            self.gpu.forget("text-models")
            free_gpu()
        return gone

    def _clip_text_batch(self, labels: list[str]) -> np.ndarray:
        self._text_models_used()
        """CLIP-embed many prompts in one forward pass."""
        return np.asarray(self._ensure_clip().embed_text(list(labels)), dtype=np.float32)

    # --- scene metadata (titles, performers, studio, tags) -------------------

    def scene_meta(self, scene_ids: list[str]) -> dict[str, dict]:
        """Display metadata from Stash, cached per scene id. Network failures
        degrade gracefully to {} so the UI still renders thumbnails."""
        want = [s for s in {str(i) for i in scene_ids if i}]
        missing = [s for s in want if s not in self._meta]
        if missing:
            try:
                fetched = self._meta_client().scene_details(missing)
            except Exception:  # noqa: BLE001 — Stash down: nothing remembered, asked again next time
                fetched = {}
            with self._meta_lock:
                for sid in missing:
                    if sid in fetched:                 # never a blank the catalogue would take as the scene
                        self._meta[sid] = fetched[sid]
        return {s: self._meta.get(s, {}) for s in want}

    def invalidate_meta(self, scene_id: str | None = None) -> None:
        with self._meta_lock:
            if scene_id is None:
                self._meta.clear()
            else:
                self._meta.pop(str(scene_id), None)

    def update_scene(self, scene_id: str, **fields) -> dict:
        """Write editable fields to Stash, then return fresh metadata."""
        self.client().update_scene(scene_id, **fields)
        self.invalidate_meta(scene_id)
        if "rating100" in fields:
            r = int(fields.get("rating100") or 0)
            self.set_scene_hidden(scene_id, 0 < r <= 20)  # 1★ = mark for deletion
        return self.scene_meta([scene_id]).get(str(scene_id), {})

    def add_o(self, scene_id: str) -> int:
        count = self.client().scene_add_o(scene_id)
        self.invalidate_meta(scene_id)
        return count

    def remove_o(self, scene_id: str) -> int:
        count = self.client().scene_delete_o(scene_id)
        self.invalidate_meta(scene_id)
        return count

    # --- catalogue: grade & filter the library with the user's tiers -----------
    # Grade = 5★ + O-count (see peaks.tiers). The listing is cached briefly and
    # refreshable, because grades are also made directly in Stash and the
    # per-scene display cache (`_meta`) otherwise never expires.

    _CAT_TTL = 300.0

    def tier_display_names(self) -> dict[str, str]:
        from ..tiers import tier_names

        return tier_names(self._settings().get("tier_names"))

    @_settings_saver
    def save_tier_names(self, names: dict) -> dict[str, str]:
        from ..tiers import DEFAULT_NAMES

        s = dict(self._settings())
        cur = dict(s.get("tier_names") or {})
        for k, v in (names or {}).items():
            if k in DEFAULT_NAMES:
                if isinstance(v, str) and v.strip():
                    cur[k] = v.strip()[:40]
                else:
                    cur.pop(k, None)          # blank → back to the default
        s["tier_names"] = cur
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        return self.tier_display_names()

    def _cat_row(self, sid: str, m: dict) -> dict:
        import os

        from ..tiers import quality_of, tag_state, tier_of

        path = m.get("path") or ""
        vr = self.is_vr_meta(m)
        tier = tier_of(m.get("rating100"), m.get("o_counter"), vr=vr)
        return {
            "scene_id": sid,
            "vr": vr,
            "title": m.get("title") or os.path.splitext(os.path.basename(path))[0],
            "date": m.get("date") or "",
            "details": (m.get("details") or "")[:600],
            "duration": m.get("duration"),
            "performers": m.get("performers") or [],
            # parallel to `performers` (Stash ids: the performer/studio track records key on them)
            "performer_ids": [str(p.get("id")) for p in (m.get("performers_detail") or [])
                              if p.get("id") is not None],
            "studio": m.get("studio") or "",
            "tags": m.get("tags") or [],
            "rating100": m.get("rating100"),
            "o_counter": int(m.get("o_counter") or 0),
            "tier": tier,
            "quality": {**quality_of(m), "vr": True} if vr else quality_of(m),
            "path": path,
            "tag_ids": m.get("tag_ids") or [],
            "organized": bool(m.get("organized")),
            "created_at": m.get("created_at") or "",
            "size": m.get("size"),
            **({"more_files": m["more_files"]} if m.get("more_files") else {}),   # (deleting the scene deletes these too)
            "fingerprint": m.get("fingerprint"),
            "no_learn": tier == "rejected" and self._is_no_learn(sid, m.get("fingerprint")),
            "phash": m.get("phash"),
            "tag_state": tag_state(tier, m.get("tags") or [], bool(m.get("organized")),
                                   self.tier_tag_names(), self._retired_tag_names(), vr=vr),
        }

    def _catalogue_all(self, refresh: bool = False) -> list[dict]:
        """Every scene in scope as a catalogue row. Raises if Stash is
        unreachable (an empty listing would read as 'everything unreviewed').

        Past its 5-minute freshness the cached list is still returned at once
        while a background thread re-reads Stash (paging the whole library takes
        seconds); only a cold start, or `refresh=True`, waits for Stash. Grades
        made here update their rows in place, so nothing you just did is stale."""
        import time as _t

        cached = getattr(self, "_cat_cache", None)
        if cached and not refresh:
            if _t.monotonic() - cached[0] >= self._CAT_TTL:
                self._refresh_catalogue_bg()
            return cached[1]
        if not refresh:
            # cold start: the list saved on disk bridges it at once, then a full
            # re-read in the background picks up anything changed in Stash since
            rows = self._load_catalogue_disk()
            if rows is not None:
                self._refresh_catalogue_bg(full=True)
                return rows
        return self._catalogue_fetch(refresh=refresh)

    # --- the scene list, kept on disk so a restart doesn't wait on Stash -------------

    def _catalogue_disk_path(self):
        from pathlib import Path

        return Path(self.cfg.modeling.dir) / "catalogue_cache.json.gz"

    def _save_catalogue_disk(self, ids: list[str]) -> None:
        import gzip
        import json
        import time as _t

        p = self._catalogue_disk_path()
        with self._meta_lock:
            meta = {sid: self._meta.get(sid, {}) for sid in ids}

        def run():
            try:
                from .. import atomic

                with atomic.temp_for(p) as tmp, gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as fh:
                    json.dump({"ts": _t.time(), "ids": ids, "meta": meta}, fh)
            except (OSError, TypeError, ValueError):
                pass
        lk = self.__dict__.setdefault("_cat_save_lock", threading.Lock())

        def one():
            with lk:                                           # one save at a time
                run()
        threading.Thread(target=one, daemon=True, name="peaks-catalogue-save").start()

    def _load_catalogue_disk(self) -> list[dict] | None:
        """The last scene list + details, as saved after the previous read from
        Stash — served (marked stale) while a background re-read replaces it."""
        import gzip
        import json
        import time as _t

        try:
            with gzip.open(self._catalogue_disk_path(), "rt", encoding="utf-8") as fh:
                d = json.load(fh)
            ids = [str(i) for i in d["ids"]]
            meta = d.get("meta") or {}
        except (OSError, ValueError, KeyError, TypeError):
            return None
        with self._meta_lock:
            for sid in ids:
                self._meta.setdefault(sid, meta.get(sid) or {})
        rows = [self._cat_row(sid, self._meta.get(sid, {})) for sid in ids]
        self._cat_cache = (_t.monotonic() - self._CAT_TTL - 1, rows)   # stale: refresh soon
        self._cat_changed(tell_pages=False)                # the first read: nothing an open page had changed
        return rows

    def _refresh_catalogue_bg(self, full: bool = False) -> None:
        with self.__dict__.setdefault("_cat_gate", threading.Lock()):
            if getattr(self, "_cat_refreshing", False):
                return
            self._cat_refreshing = True

        def run():
            try:
                self._catalogue_fetch(refresh=full)
                self.organize_vr_keepers()                # VR rated in HereSphere: organized, as your keepers are
                try:
                    self.sync_headset()                   # HereSphere (stash-vr): Peaks sections, verdict tags
                except Exception:  # noqa: BLE001
                    pass
                try:
                    self.absorb_headset_saves()           # moments saved in the headset: taste, like a save here
                except Exception:  # noqa: BLE001
                    pass
            except Exception:  # noqa: BLE001 — Stash blip: keep serving the cache
                pass
            finally:
                self._cat_refreshing = False

        threading.Thread(target=run, daemon=True, name="peaks-catalogue").start()

    def _changed_in_stash_since(self, when: float | None) -> set[str] | None:
        """Scene ids Stash changed after `when` (a minute of slack for clocks). Empty
        on the first check; None when Stash couldn't be asked (an older Stash
        without the filter, or a blip) — then the window stays open for next time."""
        if not when:
            return set()
        try:
            return self.client().scene_ids_updated_since(when - 60)
        except Exception:  # noqa: BLE001 — new scenes only this time, as before
            return None

    def _graded_outside(self, old: dict, new: dict) -> int:
        """1 when a VR scene's grade changed outside Peaks (HereSphere) — a grade
        the VR model learns from."""
        from ..tiers import tier_of

        if not self.is_vr_meta(new):
            return 0
        a = tier_of(old.get("rating100"), old.get("o_counter"), vr=True)
        b = tier_of(new.get("rating100"), new.get("o_counter"), vr=True)
        return int(a != b and b in ("exceptionnelle", "legendaire", "rejected"))

    # --- Teach Peaks (peaks.teach): the ungraded scenes that would teach the models most --------


    def _vr_teach(self, rows: list[dict], cands: list[dict], limit: int | None = None) -> list[dict]:
        """VR, ranked: from the VR model's guesses once it's trained, else by the
        gaps it still has (likely rejects, unseen studios) — no index needed."""
        from .. import teach
        from ..vr_model import label_of

        graded = [r for r in rows if r.get("vr") and label_of(r.get("tier"))]
        names = self.tier_display_names()
        st = self.vr_model_status()
        if st["trained"]:
            return teach.rank(cands, self._vr_predictions(rows), graded, names, limit=limit)
        from ..vr_model import CLASSES as VR_CLASSES, MIN_PER_CLASS

        have = {c: sum(label_of(r.get("tier")) == c for r in graded) for c in VR_CLASSES}
        have["reject"] += len(self.store().map_all("vr_rejects"))          # remembered after deletion
        needs = {c: MIN_PER_CLASS - n for c, n in have.items() if n < MIN_PER_CLASS}
        try:
            vrq = self.vr_quality()
        except Exception:  # noqa: BLE001
            vrq = {}
        return teach.rank_vr_gaps(cands, vrq, graded, needs, names, limit=limit)

    def teach_list(self, pool: list[dict], preds: dict, limit: int = 300) -> list[dict]:
        """The "Teach Peaks" view: ungraded scenes, flat and VR taking turns, the
        ones an answer would teach most first, each with its reason."""
        from .. import teach
        from ..tier_model import train_class

        rows = self._catalogue_all()
        flat_graded = [r for r in rows if not r.get("vr") and train_class(r["tier"])]
        flat = [r for r in pool if r["tier"] == "unreviewed" and not r.get("vr")
                and (preds.get(r["scene_id"]) or {}).get("from") not in ("vr",)]
        vr = [r for r in pool if r["tier"] == "unreviewed" and r.get("vr")]
        a = teach.rank(flat, preds, flat_graded, self.tier_display_names(), limit=limit) if flat else []
        b = self._vr_teach(rows, vr, limit=limit) if vr else []
        out = []
        for i in range(max(len(a), len(b))):
            out += [x for x in (a[i] if i < len(a) else None, b[i] if i < len(b) else None) if x]
        return out[:limit]

    def organize_vr_keepers(self) -> int:
        """VR rated 4★/5★ outside Peaks (HereSphere sets only the rating) is marked
        organized, as your VR keepers are. Only `organized` is written; runs in the
        background refresh and after an ingest, never inside a page request."""
        cached = self.__dict__.get("_cat_cache")
        if not cached:
            return 0
        todo = [r for r in cached[1] if r.get("vr") and r.get("tier") in ("exceptionnelle", "legendaire")
                and not r.get("organized")]
        if not todo:
            return 0
        client, done = self.client(), []
        for r in todo:
            try:
                client.update_scene(r["scene_id"], organized=True)
                done.append(r["scene_id"])
            except Exception:  # noqa: BLE001 — the next check tries again
                continue
        try:
            fresh = self._meta_client().scene_details(done)
        except Exception:  # noqa: BLE001
            fresh = {}
        for sid in done:
            row = self._cat_put_row(sid, fresh[sid]) if sid in fresh else next(r for r in todo if r["scene_id"] == sid)
            self._log_scene("organize", row, source="vr",
                            detail="marked organized — a VR keeper rated outside Peaks")
        if done:
            try:
                self.action_log().append("vr-organize", detail=f"marked {len(done)} VR keeper(s) organized")
            except Exception:  # noqa: BLE001
                pass
        return len(done)

    def _catalogue_fetch(self, refresh: bool = False) -> list[dict]:
        import time as _t

        started = self.__dict__.get("_cat_edit_seq", 0)
        checked = self.__dict__.get("_cat_checked_at")
        now = _t.time()
        if refresh:
            ids = [str(s.id) for s in self.scenes()]           # re-read grades: the full listing
            want = ids
        else:
            ids = self._scene_ids_light()                      # the 5-minute check: ids only (one call)
            all_ids = set(ids)                                 # every scene Stash has (before scope)
            want = [s for s in ids if s not in self._meta]
            # …and the scenes changed in Stash since the last check (a rating set in
            # HereSphere, a tag): one more light query, so outside edits arrive here too
            known = set(ids)
            changed = self._changed_in_stash_since(checked)
            if changed is None:                                # couldn't ask: the next check covers this window
                now = checked
            want += sorted(s for s in (changed or ()) if s in known and s in self._meta)
        if want:
            fetched = self._meta_client().scene_details(want)   # raises if Stash is down
            edited = self.__dict__.get("_cat_edited", {})
            outside = 0
            with self._meta_lock:
                for sid in want:
                    if edited.get(sid, 0) > started:          # graded while this read: yours is newer
                        continue
                    if sid in fetched:
                        old = self._meta.get(sid)
                        self._meta[sid] = fetched[sid]
                        if old is not None and not refresh:
                            outside += self._graded_outside(old, fetched[sid])
            if outside:                                       # VR graded in HereSphere: it counts toward a retrain
                self._grades_since_train = getattr(self, "_grades_since_train", 0) + outside
                try:
                    self._maybe_retrain()
                except Exception:  # noqa: BLE001
                    pass
        with self._meta_lock:                                 # one being graded right now is cleared until it's read back: it isn't gone
            lost = [s for s in ids if s not in self._meta]
        if lost:
            again = self._meta_client().scene_details(lost)
            with self._meta_lock:
                for sid in lost:
                    if sid in again:
                        self._meta.setdefault(sid, again[sid])
        if not refresh:                                       # scope: only files under the library path
            ids = [s for s in ids if self._in_scope(self._meta.get(s))]
        # only after a successful read: a failed one leaves the window for the next check
        self._cat_checked_at = now
        rows = [self._cat_row(sid, self._meta.get(sid, {})) for sid in ids]
        self._sync_hidden_from_ratings(rows)
        new_ids = [r["scene_id"] for r in rows]
        old = (self.__dict__.get("_cat_cache") or (0, None))[1]
        if old and not refresh:                               # gone from Stash, not by Peaks: a headset delete?
            gone = [r for r in old if r["scene_id"] not in all_ids]
            if gone and len(gone) <= max(self.SYNC_FEW, self.SYNC_SHARE * len(old)):      # (more at once: a missing disk, not you)
                try:
                    self._remember_vanished_vr(gone)
                except Exception:  # noqa: BLE001 — memory is extra
                    pass
        with self._meta_lock:                                 # graded since its row was made: that's what the list says
            late = {s: self._meta[s] for s, k in self.__dict__.get("_cat_edited", {}).items() if k > started and s in self._meta}
            self._cat_cache = (_t.monotonic(), rows)
        for i, r in enumerate(rows) if late else ():
            if r["scene_id"] in late:
                rows[i] = self._cat_row(r["scene_id"], late[r["scene_id"]])
        if old is None or len(old) != len(rows) or [r["scene_id"] for r in old] != new_ids:
            self._cat_changed(tell_pages=old is not None)     # scenes came or went: the scheduler looks again
        self._maybe_daily_backup(rows)
        sig = (tuple(ids), self.__dict__.get("_cat_edit_seq", 0))
        if want or sig != self.__dict__.get("_cat_saved_sig"):  # nothing changed: no gzip rewrite
            self._cat_saved_sig = sig
            self._save_catalogue_disk(ids)
        return rows

    # --- VR: a scene in a VR pull folder, or tagged "Virtual Reality" -----------------

    VR_EMBED_INTERVAL = 10.0     # VR embeds a frame every 10 s: plenty for its model, search and picks

    def _vr_prefixes(self) -> tuple[str, ...]:
        try:
            return tuple(f.rstrip("/") + "/" for f in self.vr_folders())
        except Exception:  # noqa: BLE001 — no seedbox settings: no VR folders
            return ()

    def is_vr_meta(self, m: dict | None) -> bool:
        """VR is graded on its stars alone (peaks.tiers.VR_GRADES), so this is a
        sure rule — its folder or its tag — never a guess from the frame's shape."""
        m = m or {}
        p = m.get("path") or ""
        if p and any(p.startswith(f) for f in self._vr_prefixes()):
            return True
        return any(str(t).strip().lower() == "virtual reality" for t in m.get("tags") or [])

    def is_vr_path(self, path: str) -> bool:
        return bool(path) and any(path.startswith(f) for f in self._vr_prefixes())

    def _scope_prefixes(self) -> list[str]:
        """Where Peaks works: the library path (PEAKS_LIBRARY_PATH) plus the VR pull
        folders. Empty = the whole library."""
        lib = (self.cfg.library.path or "").rstrip("/")
        if not lib:
            return []
        out = [lib]
        for f in self._vr_prefixes():
            f = f.rstrip("/")
            if not (f == lib or f.startswith(lib + "/")):
                out.append(f)
        return out

    def _in_scope(self, meta: dict | None) -> bool:
        prefixes = self._scope_prefixes()
        if not prefixes:
            return True
        p = (meta or {}).get("path") or ""
        return any(p == x or p.startswith(x + "/") for x in prefixes)

    def _scene_ids_light(self) -> list[str]:
        """Every scene id, from Stash's lightest query — not the files-and-markers
        listing paged 60 times just to learn the ids. Ids never seen before get
        their details right after (that's where the path for scope comes from)."""
        known = set(self._meta)
        try:
            ids = self.client().all_scene_ids()
        except Exception:
            ids = {str(s.id) for s in self.scenes()}           # an older Stash: the paged listing
            known = set()
        out = sorted(ids, key=lambda x: int(x) if x.isdigit() else 0)
        return [s for s in out if s not in known or self._in_scope(self._meta.get(s))]

    def _sync_hidden_from_ratings(self, rows: list[dict]) -> None:
        with self.__dict__.setdefault("_hidden_lock", threading.RLock()):   # two quick 1★/unhide never drop one
            return self._sync_hidden_from_ratings_unlocked(rows)

    def _sync_hidden_from_ratings_unlocked(self, rows: list[dict]) -> None:
        """Keep the feed-hiding set in line with Stash: every 1★ (rejected) scene
        is hidden from feeds/boards, including ones rejected in Stash itself;
        in-scope scenes that are no longer 1★ are unhidden."""
        import json

        cur = set(self.hidden_scene_ids())
        scope = {r["scene_id"] for r in rows}
        rejected = {r["scene_id"] for r in rows if r["tier"] == "rejected"}
        new = (cur - scope) | rejected
        if new == cur:
            return
        self._hidden_set = new
        try:
            p = self._hidden_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            atomic.write_text(p, json.dumps(sorted(new)))
        except Exception:  # noqa: BLE001 — persistence best-effort
            pass

    def _cat_update_row(self, sid: str) -> dict:
        """Re-read one scene from Stash and patch it into the cached listing."""
        sid = str(sid)
        return self._cat_put_row(sid, self._meta_client().scene_details([sid]).get(sid, {}))

    def _cat_put_row(self, sid: str, fresh: dict) -> dict:
        """Patch one scene's fresh Stash metadata into the cached listing."""
        sid = str(sid)
        with self._meta_lock:
            self._meta[sid] = fresh
            self._cat_edit_seq = self.__dict__.get("_cat_edit_seq", 0) + 1
            edited = self.__dict__.setdefault("_cat_edited", {})
            edited[sid] = self._cat_edit_seq
            self._cat_ver = self.__dict__.get("_cat_ver", 0) + 1
            if len(edited) > 5000:                    # only edits newer than a running read matter
                floor = self._cat_edit_seq - 2000
                for k in [k for k, v in edited.items() if v < floor]:
                    edited.pop(k, None)
        row = self._cat_row(sid, fresh)
        cached = getattr(self, "_cat_cache", None)
        if cached:
            i = self._cat_pos(cached[1]).get(sid)
            if i is not None and i < len(cached[1]) and cached[1][i]["scene_id"] == sid:
                cached[1][i] = row
            else:
                for i, r in enumerate(cached[1]):
                    if r["scene_id"] == sid:
                        cached[1][i] = row
                        break
        return row

    def _cat_pos(self, rows: list[dict]) -> dict[str, int]:
        """scene_id → position in the cached listing (built once per listing)."""
        hit = self.__dict__.get("_cat_pos_cache")
        if hit is None or hit[0] is not rows or hit[1] != len(rows):
            hit = self._cat_pos_cache = (rows, len(rows), {r["scene_id"]: i for i, r in enumerate(rows)})
        return hit[2]

    # sort key → (value of a row or None when it has none, natural order is descending?)
    SORT_DESC_DEFAULT = {"date": True, "duration": True, "title": False, "bitrate": True,
                         "quality": True, "predicted": True, "size": True, "added": True,
                         "performer": False, "tier": True, "picture": True, "vrquality": True, "concepts": True}

    @staticmethod
    def _fold(text: str) -> str:
        import unicodedata

        return "".join(c for c in unicodedata.normalize("NFD", str(text or ""))
                       if not unicodedata.combining(c)).casefold().strip()

    def _sort_rows(self, pool: list[dict], sort: str | None, direction: str | None, *,
                   in_view: bool, preds: dict, res_rank: dict, pics: dict | None = None, shows: dict | None = None) -> list[dict]:
        """Order a list. No sort (or 'suggested') keeps a suggestion view's own
        order, and is Newest elsewhere. `direction` 'asc' / 'desc' flips any key
        (absent = its natural direction). Rows missing the value go last either
        way; titles break ties."""
        if not sort or sort == "suggested":
            if in_view:
                return pool
            sort = "date"
        if sort not in self.SORT_DESC_DEFAULT:
            sort = "date"
        desc = self.SORT_DESC_DEFAULT[sort] if direction not in ("asc", "desc") else direction == "desc"
        fold = self._fold
        if sort == "vrquality":
            from ..vr_quality import RANK as RANK_VRQ

            try:
                vrq = self.vr_quality()
            except Exception:  # noqa: BLE001
                vrq = {}

        def perf(r):
            names = [fold(p) for p in (r.get("performers") or []) if str(p).strip()]
            return min(names) if names else None

        def quality(r):
            q = r.get("quality") or {}
            if not q.get("res") and q.get("mbps") is None:
                return None
            return (res_rank.get(q.get("res") or "", -1), q.get("mbps") or 0)

        value = {
            "date": lambda r: r.get("date") or None,
            "duration": lambda r: r.get("duration") or None,
            "title": lambda r: fold(r.get("title")) or None,
            "bitrate": lambda r: (r.get("quality") or {}).get("mbps"),
            "quality": quality,
            "predicted": lambda r: (preds.get(r["scene_id"]) or {}).get("expected"),
            "size": lambda r: int(r.get("size") or 0) or None,
            "concepts": lambda r: (lambda c: None if c is None else len(c))((shows or {}).get(r["scene_id"])),
            "added": lambda r: r.get("created_at") or None,
            "performer": perf,
            # best → worst (ties: newest first, via the date tiebreak below)
            "tier": lambda r: TIER_RANK_SORT.get(r.get("tier"), 0),
            # your picture score; before calibration where it ranks; before any picks, its real detail
            # VR: the quality check's verdict, then its real detail (unmeasured / flat: last)
            "vrquality": lambda r: (lambda v: None if not v or v["verdict"] == "unmeasured" else
                                    (RANK_VRQ[v["verdict"]], v.get("eye_h") or 0))((vrq or {}).get(r["scene_id"])),
            "picture": lambda r: (lambda p: None if not p or p.get("vr") else
                                  next((v for v in (p.get("score"), p.get("rank"), p.get("real")) if v is not None), None))(
                (pics or {}).get(r["scene_id"])),
        }[sort]
        keyed = [(value(r), r) for r in pool]
        have = [x for x in keyed if x[0] is not None]
        missing = [r for v, r in keyed if v is None]
        if sort == "tier":                                         # ties: newest first…
            have.sort(key=lambda x: x[1].get("date") or "", reverse=True)
        else:
            have.sort(key=lambda x: fold(x[1].get("title")))      # ties: title A → Z…
        have.sort(key=lambda x: x[0], reverse=desc)                # …kept by the stable sort
        return [r for _, r in have] + missing

    def catalogue(self, tier: str | None = None, res: str | None = None,
                  min_mbps: float | None = None, q: str | None = None,
                  sort: str | None = None, offset: int = 0, limit: int = 60,
                  refresh: bool = False, view: str | None = None, new: bool = False,
                  performer: str | None = None, studio: str | None = None,
                  tag: str | None = None, date_from: str | None = None,
                  date_to: str | None = None, dur_min: float | None = None,
                  dur_max: float | None = None, ids_only: bool = False,
                  dir: str | None = None, performer_id: str | None = None,
                  performer_ids: list[str] | None = None, perf_mode: str = "all",
                  studios: list[str] | None = None, tags: list[str] | None = None,
                  tags_not: list[str] | None = None, vr: str | None = None,
                  added_from: str | None = None, added_to: str | None = None,
                  saves: str | None = None, min_o: int | None = None,
                  size_min: float | None = None, size_max: float | None = None,
                  organized: str | None = None, pic: str | None = None,
                  pic_min: int | None = None, cell: str | None = None,
                  concept: str | None = None, concept_min: float | None = None,
                  concepts: list[str] | None = None, concept_mode: str = "all",
                  concepts_not: list[str] | None = None) -> dict:
        """A filtered, sorted page of the library for grading, plus per-tier
        counts (counted before the tier filter, so the chips always show
        what each tier holds within the other filters)."""
        from ..tiers import RES_CLASSES, TIERS, draining

        rows = self._catalogue_all(refresh=refresh)
        self._check_drained(rows)
        tiers = {t for t in (tier or "").split(",") if t}
        resset = {r for r in (res or "").split(",") if r}
        terms = self._search_terms(q)
        aliases = self._perf_aliases() if terms else {}
        ingest = self.last_ingest()
        fresh = set(ingest.get("new") or []) if new else None
        dupe_ids = set(ingest.get("dupe_ids") or [])

        perf = (performer or "").strip().lower()
        pids = {str(p) for p in (performer_ids or []) if str(p).strip()}
        if performer_id:
            pids.add(str(performer_id))
        studset = {x.strip().lower() for x in [studio, *(studios or [])] if x and x.strip()}
        tagall = {x.strip().lower() for x in [tag, *(tags or [])] if x and x.strip()}
        tagnot = {x.strip().lower() for x in (tags_not or []) if x and x.strip()}
        saved = self._saved_scene_ids() if saves in ("yes", "no") else None
        gb = 1e9
        want_pic = bool(pic or pic_min or sort == "picture")
        pics = self.picture_scores() if want_pic else {}

        def keep(r) -> bool:
            if fresh is not None and r["scene_id"] not in fresh:
                return False
            if pids:
                mine = set(r.get("performer_ids") or [])
                if not (pids <= mine if perf_mode != "any" else pids & mine):
                    return False
            if perf and perf not in (p.lower() for p in r["performers"]):
                return False
            if studset and (r["studio"] or "").lower() not in studset:
                return False
            if tagall or tagnot:
                have = {t.lower() for t in r["tags"]}
                if not tagall <= have or tagnot & have:
                    return False
            if vr in ("vr", "flat") and self._is_vr(r) != (vr == "vr"):
                return False
            if added_from and (r.get("created_at") or "")[:10] < added_from:
                return False
            if added_to and (not r.get("created_at") or r["created_at"][:10] > added_to):
                return False
            if saved is not None and (r["scene_id"] in saved) != (saves == "yes"):
                return False
            if min_o and (r.get("o_counter") or 0) < int(min_o):
                return False
            if size_min and (r.get("size") or 0) < float(size_min) * gb:
                return False
            if size_max and (r.get("size") or 0) > float(size_max) * gb:
                return False
            if organized in ("yes", "no") and bool(r.get("organized")) != (organized == "yes"):
                return False
            if pic or pic_min:
                p = pics.get(r["scene_id"])
                if p is None:                                   # not measured yet
                    return pic == "unmeasured"
                if pic == "unmeasured":
                    return False
                if pic == "upscaled" and not p["upscaled"]:
                    return False
                if pic == "low" and p["ok"] is not False:          # below Good (or your line, before calibration)
                    return False
                if pic == "good" and (p.get("score") is None or p["score"] < 50):
                    return False
                if pic == "excellent" and (p.get("score") is None or p["score"] < 70):
                    return False
                if pic == "noscore" and p.get("score") is not None:
                    return False
                if pic_min and (p["score"] is None or p["score"] < int(pic_min)):
                    return False
            if date_from and (r["date"] or "") < date_from:
                return False
            if date_to and (not r["date"] or r["date"] > date_to):
                return False
            if dur_min and (r["duration"] or 0) < 60 * float(dur_min):
                return False
            if dur_max and (r["duration"] or 0) > 60 * float(dur_max):
                return False
            if resset and (r["quality"]["res"] or "") not in resset:
                return False
            if min_mbps and (r["quality"]["mbps"] or 0) < float(min_mbps):
                return False
            if terms:
                hay = self._row_hay(r, aliases)
                if any((t in hay) == neg for neg, t in terms):
                    return False
            return True

        pool = [r for r in rows if keep(r)]
        cscores = None
        if concept:                            # one of your concepts: a filter and/or a sort
            try:
                cscores = self.concept_scene_scores(concept)
            except LookupError:
                cscores = {}
            if concept_min is not None:
                pool = [r for r in pool if cscores.get(r["scene_id"], 0.0) >= concept_min]
        if concepts:                           # scenes with these of your concepts: all of them, or any
            has = [self.concept_scenes(c) for c in dict.fromkeys(concepts)]
            has = set.union(*has) if concept_mode == "any" else set.intersection(*has)
            pool = [r for r in pool if r["scene_id"] in has]
        if concepts_not:
            no = set().union(*(self.concept_scenes(c) for c in concepts_not))
            pool = [r for r in pool if r["scene_id"] not in no]
        shows = self.concepts_in()             # {scene: its concepts}, as Review shows them
        if shows is None and (concepts or concepts_not or sort == "concepts"):
            self.highlights_warm()             # not worked out yet: behind the scenes, once
        pool_all = pool
        counts = {t: 0 for t in TIERS}
        for r in pool:
            counts[r["tier"]] += 1

        # keeper triage: model predictions + the learned quality floor — from the
        # shared derived state when the list is the whole library (the usual case)
        from ..tier_model import quality_flag, quality_flag_detail, quality_floor

        preds = self._tier_predictions(rows)
        try:
            vrp = self._vr_predictions(rows)
        except Exception:  # noqa: BLE001 — VR suggestions are extra
            vrp = {}
        if vrp:
            preds = {**preds, **vrp}
        whole = len(pool) == len(rows)
        in_view = view in self.TRIAGE_VIEWS or view in ("arbiter", "topshelf")
        if whole:
            d = self._derived(rows, preds)
            floor, signals, views = d["floor"], d["signals"], dict(d["views"])
        else:
            floor = quality_floor(rows)
            signals = self._scene_signals(rows)
            d = None
            views = ({} if ids_only and not in_view else
                     {v: (self.settle_count(pool, preds) if v == "settle" else len(self._triage(v, pool, preds, floor, signals)))
                      for v in self.TRIAGE_VIEWS})
        if view == "arbiter":                  # a cell of the Insights agreement grid
            pool = self.arbiter_cell(pool, preds, cell or "")
        elif view == "topshelf":               # "What makes a Merveilleuse": the Légendaires worth another look
            at = {s: i for i, s in enumerate(self.topshelf_ids())}
            pool = sorted((r for r in pool if r["scene_id"] in at), key=lambda r: at[r["scene_id"]])
        elif in_view:
            pool = (d["lists"][view] if d is not None and view in d["lists"]
                    else self._triage(view, pool, preds, floor, signals))      # the view's own order
        elif tiers:
            pool = [r for r in pool if r["tier"] in tiers]

        if sort == "concept" and cscores is not None:
            pool = sorted(pool, key=lambda r: cscores.get(r["scene_id"], -1.0), reverse=dir != "asc")
        else:
            pool = self._sort_rows(pool, sort, dir, in_view=in_view, preds=preds,
                                   res_rank={c: i for i, c in enumerate(RES_CLASSES)}, pics=pics, shows=shows)
        if ids_only:        # a bulk action over the whole list (no cards, no thumbnails)
            return {"ids": [r["scene_id"] for r in pool], "total": len(pool)}
        page = pool[offset: offset + limit]
        if not pics:
            try:
                pics = self.picture_scores()
            except Exception:  # noqa: BLE001 — picture quality is extra, never in the way
                pics = {}
        names = self.tier_display_names()
        try:
            vrq = self.vr_quality() if any(r.get("vr") for r in page) else {}
        except Exception:  # noqa: BLE001 — the quality check is extra, never in the way
            vrq = {}
        moments = self._scene_moment_strips([r["scene_id"] for r in page])
        who_enc = self._who_records(rows)
        items = []
        for r in page:
            pred = preds.get(r["scene_id"])
            items.append({
                **r, "moments": moments.get(r["scene_id"], []),
                "stream": self.stream_url(r["scene_id"], start=0),
                "pred": pred,
                "flag": quality_flag(r["quality"], floor),
                "flag_detail": quality_flag_detail(r["quality"], floor),
                "signals": signals.get(r["scene_id"]),
                "suggest": self._recommend(r, pred, signals.get(r["scene_id"]), names),
                "who": self._who_reasons(r, who_enc, names),
                "dupe": r["scene_id"] in dupe_ids,
                "picture": pics.get(r["scene_id"]),
                "vrq": vrq.get(r["scene_id"]) if r.get("vr") else None,
                "concept": cscores.get(r["scene_id"]) if cscores is not None else None,
                "concepts": (shows or {}).get(r["scene_id"]),
                "settle": self.settle_info(r["scene_id"]) if view == "settle" else None,
            })
        grace_new = sum(1 for r in pool_all if (signals.get(r["scene_id"]) or {}).get("new")
                        and r["tier"] not in SETTLED_TIERS
                        and not (signals.get(r["scene_id"]) or {}).get("saves"))
        drain = None
        if view == "drain" and draining():
            # the sure suggestions, grouped by grade, so each group is one bulk grade
            drain = {}
            for r in pool:
                p, sg = preds.get(r["scene_id"]), signals.get(r["scene_id"])
                rec = self._recommend(r, p, sg, names) or {}
                sure = (rec.get("drain") and p and p["conf"] >= self.DRAIN_SURE) or (
                    rec.get("grade") == "legendaire" and (sg or {}).get("saves"))
                if sure:
                    drain.setdefault(rec["grade"], []).append(r["scene_id"])
        return {
            "items": items, "total": len(pool), "counts": counts, "views": views, "drain": drain,
            "grace": {"days": self.cfg.modeling.trim_grace_days, "new_excluded": grace_new},
            "names": self.tier_display_names(), "offset": offset, "limit": limit, "concepts_ready": shows is not None,
            "tier_state": self.tier_state(),
            "model": self.tier_model_status(), "floor": floor,
            "vr_model": self.vr_model_status() if any(r.get("vr") for r in page) else None,
            "ingest": {"finished": ingest.get("finished"), "new": len(ingest.get("new") or [])},
            "storage": d["storage"] if d is not None else self._storage(pool_all),
        }

    def library_summary(self) -> dict:
        """Library-wide counts for the sidebar — per tier, per smart view, the
        last ingest's unreviewed new scenes, duplicate groups — without paging
        or thumbnails, so the UI can refresh it after every change."""
        from ..tier_model import quality_floor
        from ..tiers import TIERS

        rows = self._catalogue_all()
        self._check_drained(rows)
        try:
            self._trend_snapshot(rows)                # one point a day for the shrink trendline
        except OSError:
            pass
        counts = {t: 0 for t in TIERS}
        for r in rows:
            counts[r["tier"]] += 1
        preds = self._tier_predictions(rows)
        views = dict(self._derived(rows, preds)["views"])      # shared with the catalogue: computed once
        fresh = set(self.last_ingest().get("new") or [])
        new = sum(1 for r in rows if r["scene_id"] in fresh and r["tier"] == "unreviewed")
        dupes = self.cached_duplicates()
        try:
            upgrades = self.upgrade_counts()["found"]
        except Exception:  # noqa: BLE001 — extra, never in the way
            upgrades = 0
        return {"total": len(rows), "counts": counts, "views": views, "new": new,
                "tier_state": self.tier_state(),
                "dupes": len(dupes["groups"]) if dupes else None, "upgrades": upgrades, "vault_new": self.vault_new(),
                "model": self.tier_model_status()}

    def library_health(self) -> dict:
        """Library-health figures for Insights: how many scenes carry saves (per
        tier), how saves spread across scenes, how the taste model rates each tier
        (median best moment), the trim pool (count, size, age) and how many
        scenes a saves → Légendaire pass would promote."""
        from ..tier_model import quality_floor
        from ..tiers import TIERS
        from ..words import PLACES, scene_band, share

        rows = self._catalogue_all()
        sig = self._scene_signals(rows)
        preds = self._tier_predictions(rows)
        floor = quality_floor(rows)
        per_tier = {}
        for t in TIERS:
            rs = [r for r in rows if r["tier"] == t]
            if not rs:
                continue
            bests = [sig[r["scene_id"]]["best"] for r in rs if sig[r["scene_id"]]["best"] is not None]
            med = float(np.median(bests)) if bests else None
            places = [sig[r["scene_id"]]["best_rank"] for r in rs if sig[r["scene_id"]].get("best_rank") is not None]
            place = round(float(np.median(places))) if places else None
            band = scene_band(place, PLACES)
            with_saves = sum(1 for r in rs if sig[r["scene_id"]]["saves"])
            per_tier[t] = {"scenes": len(rs), "with_saves": with_saves,
                           "with_saves_words": share(with_saves / len(rs)),
                           "median_best": round(med, 4) if med is not None else None,
                           "median_rank": place,
                           "median_band": band[0] if band else None,
                           "median_word": band[1] if band else None}
        buckets = {"0": 0, "1": 0, "2-3": 0, "4-9": 0, "10+": 0}
        for v in sig.values():
            n = v["saves"]
            k = "0" if n == 0 else "1" if n == 1 else "2-3" if n <= 3 else "4-9" if n <= 9 else "10+"
            buckets[k] += 1
        trim = self._triage("trim", rows, preds, floor, sig)
        # everything that would be in the trim pool but for age / embedding
        base = [r for r in rows if r["tier"] not in SETTLED_TIERS
                and not sig[r["scene_id"]]["saves"]]
        ages = {"new": 0, "30d-6mo": 0, "6mo+": 0, "unknown": 0}
        for r in base:
            a = sig[r["scene_id"]]["age_days"]
            if a is None:
                ages["unknown"] += 1
            elif sig[r["scene_id"]]["new"]:
                ages["new"] += 1
            elif a < 183:
                ages["30d-6mo"] += 1
            else:
                ages["6mo+"] += 1
        q25 = getattr(self, "_best_q25", None)
        leg = [r for r in rows if r["tier"] == "legendaire"]
        return {
            "scenes": len(rows),
            "with_saves": sum(1 for v in sig.values() if v["saves"]),
            "with_saves_words": share(sum(1 for v in sig.values() if v["saves"]) / max(1, len(sig))),
            "saves_total": sum(v["saves"] for v in sig.values()),
            "per_tier": per_tier, "save_buckets": buckets,
            "trim": {"count": len(trim), "bytes": sum(int(r.get("size") or 0) for r in trim),
                     "suggest_reject": sum(1 for r in trim if (self._recommend(
                         r, preds.get(r["scene_id"]), sig[r["scene_id"]]) or {}).get("grade") == "reject"),
                     "ages": ages,
                     "unembedded": sum(1 for r in base if sig[r["scene_id"]]["best"] is None
                                       and not sig[r["scene_id"]]["new"])},
            "legendaire_candidates": len(self._triage("saved", rows, preds, floor, sig)),
            "passed_over": len(self._triage("passed", rows, preds, floor, sig)),
            "weak_legendaire": sum(1 for r in leg if q25 is not None and sig[r["scene_id"]]["best"] is not None
                                   and sig[r["scene_id"]]["best"] <= q25),
            "grace_days": self.cfg.modeling.trim_grace_days,
            "q25": None if q25 is None else round(q25, 4),
            "who": self._who_tables(rows, self._who_records(rows)),
        }

    def curation_settings(self) -> dict:
        return {"auto_legendaire_on_save": bool(self._settings().get("auto_legendaire_on_save", True)),
                "follow_renamer": self.follow_renamer_on(), "today_goal": self.today_goal()}

    @_settings_saver
    def save_curation_settings(self, auto_legendaire_on_save: bool | None = None,
                               follow_renamer: bool | None = None, today_goal: int | None = None) -> dict:

        s = dict(self._settings())
        if today_goal is not None:
            s["today_goal"] = max(1, min(500, int(today_goal)))
        if auto_legendaire_on_save is not None:
            s["auto_legendaire_on_save"] = bool(auto_legendaire_on_save)
        if follow_renamer is not None:
            s["follow_renamer"] = bool(follow_renamer)
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, s, indent=2, trailing_newline=True)
        self._settings_cache = s
        return self.curation_settings()

    def promote_on_save(self, scene_id: str, tag: str | None = None) -> str | None:
        """After you save a moment: grade the scene Légendaire when it sits in a
        promotable tier (setting on by default; your main taste only). Returns the
        tier it was promoted from, or None."""
        from ..tiers import tier_of

        if tag and tag != self.cfg.markers.tag_name:
            return None
        if not self.curation_settings()["auto_legendaire_on_save"]:
            return None
        sid = str(scene_id)
        try:
            cur = self._meta_client().scene_details([sid]).get(sid) or {}
        except Exception:  # noqa: BLE001 — Stash down: the saved view catches it later
            return None
        tier = tier_of(cur.get("rating100"), cur.get("o_counter"), vr=self.is_vr_meta(cur))
        if tier not in self.PROMOTABLE:
            return None
        res = self.grade_scene(sid, "legendaire", source="auto: saved a moment")
        self._promote_prev = (sid, res.get("previous"))     # so the save can hand back an undo
        return tier

    def _scene_moment_strips(self, scene_ids: list[str], n: int = 4,
                             min_gap: float = 20.0) -> dict[str, list[dict]]:
        """Up to `n` well-spaced best moments per scene for the catalogue cards:
        top taste frames when a taste model exists, otherwise evenly spread."""
        if getattr(self, "_ingest_stash_lean", False):
            return {}          # memory was high when Stash's scan started: don't pull the index back in
        try:
            model = self._model_name()
            idx = self.index_if_loaded(model)     # a page never loads (or waits for) the index
        except Exception:  # noqa: BLE001 — no index yet → cards show covers only
            return {}
        if idx is None or idx.size == 0:
            return {}
        sid_key = idx.sid_key
        try:   # never waits: while the scores are being worked out, moments are spread evenly
            scores, _ = self._taste_scores(model, wait=False)
        except Exception:  # noqa: BLE001
            scores = None
        out: dict[str, list[dict]] = {}
        for sid in scene_ids:
            key = sid_key.get(str(sid))
            span = idx._key_rows.get(key) if key else None
            if not span:
                continue
            a, b = span
            times = idx.times[a:b]
            if scores is not None:
                order = np.argsort(-scores[a:b])
            else:
                order = np.linspace(0, b - a - 1, num=min(n, b - a)).astype(int)
            picked: list[int] = []
            for j in order:
                t = float(times[int(j)])
                if all(abs(t - float(times[p])) >= min_gap for p in picked):
                    picked.append(int(j))
                if len(picked) >= n:
                    break
            picked.sort(key=lambda j: float(times[j]))
            out[str(sid)] = [{
                "key": key,
                "t": round(float(times[j]), 2),
                "thumb": f"/api/frame?key={key}&t={float(times[j]):g}",
                "stream": self.stream_url(str(sid), start=float(times[j])),
                "score": round(float(scores[a + j]), 3) if scores is not None else None,
            } for j in picked]
        return out

    def set_o_count(self, scene_id: str, n: int, current: int | None = None) -> int:
        """`_set_o_count`, and when Stash gave no answer: what the count is now. It may
        well have counted, so it's never simply asked again."""
        from ..stash_client import StashUnsure

        try:
            return self._set_o_count(scene_id, n, current)
        except StashUnsure:
            sid = str(scene_id)
            self.invalidate_meta(sid)
            now = (self._meta_client().scene_details([sid]).get(sid) or {}).get("o_counter")
            if now is None or int(now) != int(n):
                raise
            return int(now)

    def _set_o_count(self, scene_id: str, n: int, current: int | None = None) -> int:
        """Set a scene's O-count to exactly `n` by moving from the current count
        (reset for 0) — works on every Stash version and keeps the existing
        O history for the part that doesn't change."""
        if not 0 <= int(n) <= 100:
            raise ValueError(f"O-count out of range: {n}")
        sid = str(scene_id)
        client = self.client()
        if current is None:
            current = int((self._meta_client().scene_details([sid]).get(sid) or {})
                          .get("o_counter") or 0)
        n, count = int(n), int(current)
        if n == count:
            return count
        if n == 0:
            client.scene_reset_o(sid)
            count = 0
        elif n > count:
            count = self._o_many(lambda: client.scene_add_o(sid, n - count), n - count,
                                 lambda: client.scene_add_o(sid))
        else:
            def drop():
                dates = sorted(client.scene_o_dates(sid), reverse=True)[: count - n]
                if len(dates) != count - n:
                    raise ValueError("O dates don't match the count")
                return client.scene_delete_o(sid, times=dates)
            count = self._o_many(drop, count - n, lambda: client.scene_delete_o(sid))
        self.invalidate_meta(sid)
        return count

    def _o_many(self, batch, k: int, one) -> int:
        """Several O's in ONE Stash call (each its own write would make a grade 0 → 18
        eighteen round trips — seconds each while Stash is busy). A Stash that
        refuses the list form falls back to one at a time, remembered."""
        if k > 1 and self.__dict__.get("_o_batch_ok", True):
            try:
                return batch()
            except ValueError:                        # dates out of step: the plain way, this once
                pass
            except Exception as exc:  # noqa: BLE001
                if "GraphQL error" not in str(exc):   # Stash unreachable: not a reason to retry the long way
                    raise
                self._o_batch_ok = False              # an older Stash: no `times` list
        count = 0
        for _ in range(k):
            count = one()
        return count

    def grade_scene(self, scene_id: str, grade: str, source: str = "catalogue", no_learn: bool = False) -> dict:
        """Apply one of the user's grades (peaks.tiers.GRADES) in Stash.

        Renamer-safe write order for the tagged tiers (17/18/19):
        1) move the O-count to the grade's value, then 2) ONE sceneUpdate with
        the rating, the complete tag list (every tier tag removed, this tier's
        added, any retired tier tag dropped) and organized = true — so a plugin hooked on scene updates fires
        once and only ever sees the final state. A reject changes the rating
        only (tags, organized and O-count stay as they are).

        Returns the updated catalogue row and the previous state
        {rating100, o_counter, tag_ids, organized} so the UI can undo."""
        from ..tier_model import train_class
        from ..tiers import GRADES, grades

        if grade not in grades():
            raise ValueError(f"unknown grade: {grade}" if grade not in GRADES else f"{grade} is retired")
        sid = str(scene_id)
        cur = self._meta_client().scene_details([sid]).get(sid)
        if not cur:
            raise LookupError(f"scene {sid} not found in Stash")
        prev = {"rating100": cur.get("rating100"), "o_counter": int(cur.get("o_counter") or 0),
                "tag_ids": list(cur.get("tag_ids") or []), "organized": bool(cur.get("organized"))}
        vr = self.is_vr_meta(cur)
        if vr:                                     # VR: stars only (4★ / 5★ + organized), see tiers.VR_GRADES
            from ..tiers import VR_GRADES

            if grade not in VR_GRADES:
                raise ValueError(f"VR scenes are graded {self.tier_display_names().get('exceptionnelle')} (4★) "
                                 f"or {self.tier_display_names().get('legendaire')} (5★) — not "
                                 f"{self.tier_display_names().get(grade, grade)}")
            rating, o = VR_GRADES[grade], None
        else:
            rating, o = GRADES[grade]
        rejected_at = self.__dict__.setdefault("_rejected_at", {})
        if grade == "reject":
            rejected_at[sid] = time.time()        # a running ingest drops it once this sticks
            if len(rejected_at) > 2000:           # long settled ones: nothing reads them again
                old = time.time() - 3600
                for k in [k for k, t in rejected_at.items() if t < old]:
                    rejected_at.pop(k, None)
        else:
            rejected_at.pop(sid, None)
        # "Reject, don't learn": a reject for a reason Peaks can't see — 1★ like any
        # reject, but left out of everything Peaks learns from. Any other grade clears it.
        self._set_no_learn(sid, cur.get("fingerprint"), grade == "reject" and no_learn)
        if o is not None:
            self.set_o_count(sid, o, current=prev["o_counter"])
        tag_ids = None if vr else self._tier_tag_list(prev["tag_ids"], grade)
        if vr and grade != "reject":                      # VR keeper: the stars + organized, tags untouched
            self.client().update_scene(sid, rating100=rating, organized=True)
            self.invalidate_meta(sid)
            self.set_scene_hidden(sid, False)
        elif tag_ids is None:                             # reject: rating only
            self.update_scene(sid, rating100=rating)      # also syncs 1★ → hidden
            self._drop_engagement(sid)                    # lingering there meant nothing
        else:
            self.client().update_scene(sid, rating100=rating, tag_ids=tag_ids, organized=True)
            self.invalidate_meta(sid)
            self.set_scene_hidden(sid, False)
        # your verdict is newer than the megaboard's evidence: start its record over
        # (kept for an undo)
        undo = self.__dict__.setdefault("_expo_undo", {})
        undo[sid] = self.exposure().reset(sid)
        while len(undo) > 500:                        # one undo window's worth, not a session's
            undo.pop(next(iter(undo)))
        try:
            row = self._cat_update_row(sid)
        except Exception:  # noqa: BLE001 — it's graded; only the look back failed: what was just set stands in
            row = self._cat_put_row(sid, {**cur, "rating100": rating, "o_counter": prev["o_counter"] if o is None else o,
                                          **({} if grade == "reject" else {"organized": True})})
        said = ((getattr(self, "_tier_preds", None) or (None, {}))[1] or {}).get(sid)   # what Peaks thought, for the timeline
        self._log_scene("grade", row, grade=grade + (" (don't learn)" if grade == "reject" and no_learn else ""),
                        source=source,
                        peaks={"tier": said["tier"], "conf": round(float(said.get("conf") or 0), 3)} if said else None,
                        before={"rating100": prev["rating100"], "o_counter": prev["o_counter"],
                                "tier": tier_of(prev["rating100"], prev["o_counter"], vr=vr)},
                        after={"rating100": row["rating100"], "o_counter": row["o_counter"],
                               "tier": row["tier"]})
        was, now = tier_of(prev["rating100"], prev["o_counter"], vr=vr), row["tier"]
        if was == now or train_class(was) != train_class(now):      # Légendaire ↔ Merveilleuse teaches nothing new
            self._quick_learn(sid, row)           # the other scenes' guesses move now, not at the retrain
        self._note_grade()
        self.record_verdict(sid, row["tier"], source=source)         # your answer, remembered
        if not vr:                                # (VR has no tier tag: the renamer never moves it)
            self._watch_path(sid, cur.get("path") or row.get("path"))   # follow the renamer's move
        return {"scene": row, "previous": prev,
                "in_ingest": grade == "reject" and self._in_running_ingest(sid)}

    def _in_running_ingest(self, sid: str) -> bool:
        """Is this one of the new scenes of an ingest that's still running?"""
        try:
            rec = self.last_ingest()
        except Exception:  # noqa: BLE001
            return False
        return bool(rec.get("running")) and str(sid) in {str(x) for x in rec.get("new") or []}

    REJECT_SETTLE = 5.0        # seconds a reject must stick (the undo window) before a running ingest drops it

    def reject_settled(self, scene_id: str, now: float | None = None) -> str | None:
        """'skip' — rejected long enough ago that the running ingest can drop it;
        'wait' — rejected seconds ago, still undoable; None — not rejected here."""
        t = self.__dict__.get("_rejected_at", {}).get(str(scene_id))
        if t is None:
            return None
        return "skip" if ((now if now is not None else time.time()) - t) >= self.REJECT_SETTLE else "wait"

    def _skip_rejected(self, scene) -> str | None:
        """Is there still a point in embedding it? Asked before, and all the while it's read."""
        import os

        sid, path = str(getattr(scene, "id", scene)), getattr(scene, "path", None)
        if sid in self.__dict__.get("_peaks_deleted", ()):
            return "gone"
        if (v := self.reject_settled(sid)) is not None:
            return v
        if path and not os.path.exists(path) and os.path.isdir(os.path.dirname(path)):
            return "gone"                      # deleted elsewhere (its folder's there, so it isn't a missing disk)
        return None

    def _skip_new(self, scene) -> str | None:
        """…for scenes that just came in: those rejected before Peaks was restarted count too."""
        return self._skip_rejected(scene) or ("skip" if str(getattr(scene, "id", scene)) in self.hidden_scene_ids() else None)

    def settled_rejects(self, ids) -> set[str]:
        return {str(i) for i in ids if self.reject_settled(str(i)) == "skip"}

    def _note_rejects_skipped(self, stage: str, n: int) -> None:
        tick = getattr(self, "_sj_tick", None)
        if tick:
            tick(f"{stage}: skipped {n} reject{'s' if n != 1 else ''}")

    def restore_scene_grade(self, scene_id: str, rating100: int | None, o_counter: int,
                            source: str = "undo", tag_ids: list[str] | None = None,
                            organized: bool | None = None) -> dict:
        """Undo: put a scene's rating and O-count (and, when given, its tags and
        organized flag) back exactly. Same order as a grade: O-count first, then
        one final sceneUpdate. A previously unrated scene gets its rating
        cleared, not set to a value."""
        sid = str(scene_id)
        self.__dict__.setdefault("_rejected_at", {}).pop(sid, None)     # undone: not a reject any more
        if not (rating100 and int(rating100) <= 20):
            self._set_no_learn(sid, None, False)
        self.set_o_count(sid, int(o_counter or 0))
        unrated = rating100 is None or int(rating100) <= 0
        self.client().update_scene(
            sid, clear=("rating100",) if unrated else (),
            rating100=None if unrated else int(rating100),
            tag_ids=tag_ids, organized=organized)
        self.invalidate_meta(sid)
        self.set_scene_hidden(sid, not unrated and int(rating100) <= 20)
        old = self.__dict__.get("_expo_undo", {}).pop(sid, None)
        if old is not None:                    # an undo puts the board's record back too
            self.exposure().restore(sid, old)
        if source in ("undo", "bulk undo"):    # an undone answer isn't an answer
            self.undo_verdict(sid)
        row = self._cat_update_row(sid)
        self._watch_path(sid, row.get("path"))           # an undo moves it back
        self._log_scene("restore", row, source=source,
                        after={"rating100": row["rating100"], "o_counter": row["o_counter"],
                               "tier": row["tier"]})
        return {"scene": row}

    def _log_gains(self, report: dict) -> None:
        """What each input added to accuracy this retrain (fractions), dated —
        the health report's verdicts read the latest of each."""
        try:
            import time as _t

            g = {k: v for k, v in report.items() if k.endswith("_gain") and isinstance(v, (int, float))}
            fr, sets, uses = report.get("frame"), report.get("sets"), report.get("uses")
            if fr and sets and uses and (sets.get(uses) or {}).get("top3") is not None and fr.get("top3") is not None:
                g["moment_gain"] = float(sets[uses]["top3"]) - float(fr["top3"])
            if g:
                self.store().log_append("gains", {"at": _t.time(), **g}, at=_t.time())
        except Exception:  # noqa: BLE001 — bookkeeping never fails a retrain
            pass

    def _quick_learn(self, sid: str, row: dict | None) -> dict | None:
        """After a grade: nudge the tier model's last layer toward it and re-score
        the ungraded scenes at once (peaks.quick_head). Best-effort and quick —
        the honest retrain still runs and replaces it."""
        try:
            from ..quick_head import QuickHead
            from ..tier_model import train_class

            m = self._tier_model_state()["model"]
            cached = self.__dict__.get("_tier_X")
            held = self.__dict__.get("_tier_preds")
            if m is None or not cached or cached[0] is not m or held is None or row is None or row.get("no_learn"):
                return None
            cls = train_class(row.get("tier"))
            _, sids, X = cached
            pos = {s: i for i, s in enumerate(sids)}.get(str(sid))
            if cls is None or pos is None:
                return None
            head = self.__dict__.get("_quick_head")
            if head is None or head.model is not m:
                head = self._quick_head = QuickHead(m)
            if not head.learn(X[pos], cls):
                return None
            key, preds = held
            quick = self._quick_guesses(m, {r["scene_id"]: r for r in self._catalogue_all()})
            self._tier_preds = (key, {**preds, **quick})     # a new dict: the views (keyed on its id) recompute
            return {"rescored": len(quick)}
        except Exception:  # noqa: BLE001 — a quick guess is extra, never in the way of a grade
            return None

    def _quick_guesses(self, m, rows: dict[str, dict]) -> dict[str, dict]:
        """The ungraded scenes by what your grades since the last training taught, if any did."""
        from ..tier_model import train_class

        head, held = self.__dict__.get("_quick_head"), self.__dict__.get("_tier_X")
        if head is None or head.model is not m or not head.updates or not held or held[0] is not m:
            return {}
        _, sids, X = held
        open_ = [i for i, s in enumerate(sids) if s in rows and not train_class(rows[s]["tier"])]
        if not open_:
            return {}
        P = self._cxg_apply(m, [sids[i] for i in open_], head.proba(X[open_]))
        return {sids[i]: {**summ, "quick": True} for i, summ in zip(open_, m.summarize(P))}

    def _note_grade(self) -> None:
        """Count grades since the last triage training; retrain in the background
        every 25 once a model exists, so suggestions keep up with grading."""
        self._grades_since_train = getattr(self, "_grades_since_train", 0) + 1
        self._measure_state_update(add=1)      # grades also feed the taste model
        self._grades_since_backup = getattr(self, "_grades_since_backup", 0) + 1
        if self._grades_since_backup >= 25:
            self._grades_since_backup = 0
            cached = getattr(self, "_cat_cache", None)

            def _bk(rows=cached[1] if cached else None):
                try:
                    self.backup_grades(rows)
                except Exception:  # noqa: BLE001 — backups are best-effort
                    pass
            threading.Thread(target=_bk, daemon=True, name="peaks-grade-backup").start()   # not inside your grade
        # (predictions are NOT invalidated: a grade changes a scene's tier, not
        # its picture or bitrate — views are re-derived from rows every request)
        if self.settling():
            self._settle_log(answer=True)          # a question answered
        self._maybe_retrain()

    def note_reason(self) -> None:
        """A reason you gave (a criterion ▲/▼): counts toward the next retrain, like a grade."""
        self._grades_since_train = getattr(self, "_grades_since_train", 0) + 1
        self._maybe_retrain()

    def _maybe_retrain(self) -> None:
        every = FAST_RETRAIN if self.settling() else 25   # learn faster while you settle
        if self._grades_since_train >= every:
            self._retrain_soon()

    def _retrain_soon(self) -> None:
        """Train again in the background, unless it's already at it or never has."""
        if self._tier_model_state()["model"] is not None:
            with self._train_gate:
                if getattr(self, "_tier_training", False):
                    return
                # claim it before the thread starts, and restart the count even if
                # the train fails — otherwise every later grade spawns another one
                self._tier_training = True
                self._grades_since_train = 0
            threading.Thread(target=self._train_tier_quietly, daemon=True,
                             name="peaks-tier-train").start()

    def _train_tier_quietly(self) -> None:
        try:
            self.train_tier_model()
        except Exception:  # noqa: BLE001 — background retrain is best-effort
            pass

    # --- keeper triage (peaks.tier_model) ----------------------------------------

    def _tier_model_path(self):
        from pathlib import Path

        return Path(self.cfg.modeling.dir) / "tier_model.pkl"

    def _tier_model_state(self) -> dict:
        """{model, report}, loaded lazily from models/ (persisted across restarts)."""
        st = getattr(self, "_tier_state", None)
        if st is not None:
            return st
        import json

        from ..tier_model import TierModel

        from ..tier_model import CLASSES

        st = {"model": None, "report": None}
        path = self._tier_model_path()
        retired = False
        try:
            if path.exists():
                st["model"] = TierModel.load(path)
                rp = path.with_suffix(".json")
                st["report"] = json.loads(rp.read_text()) if rp.exists() else None
                # trained with a tier that's since been retired (Upscale): its
                # scale no longer matches — untrained until one retrain replaces it
                if any(c not in CLASSES for c in getattr(st["model"], "classes_", [])):
                    st, retired = {"model": None, "report": None}, True
        except Exception:  # noqa: BLE001 — unreadable model → untrained
            st = {"model": None, "report": None}
        self._tier_state = st
        if retired:
            with self._train_gate:
                if getattr(self, "_tier_training", False):
                    return st
                self._tier_training = True
            threading.Thread(target=self._train_tier_quietly, daemon=True,
                             name="peaks-tier-retrain").start()
        return st

    def _scene_features(self, rows: list[dict]) -> dict[str, tuple]:
        """(visual, quality) feature vectors for rows whose scene is embedded.
        Visual features are cached per index build (they only change when the
        index or taste scores do)."""
        from ..tier_model import quality_features, visual_features

        model = self._model_name()
        idx = self.index(model)
        try:
            scores, _ = self._taste_scores(model)
        except Exception:  # noqa: BLE001
            scores = None
        meta = (self.__dict__.get("_score_meta") or {}).get((model, self.cfg.markers.tag_name))
        tag = (getattr(idx, 'gen', id(idx)),
               (tuple(meta["model_sig"]), meta["rows_sig"]) if meta and meta.get("model_sig") else id(scores))
        cache = getattr(self, "_vis_feat_cache", None)
        if cache is None or cache[0] != tag:
            cache = (tag, {})
            self._vis_feat_cache = cache
        vis = cache[1]
        sid_key = idx.sid_key
        out: dict[str, tuple] = {}
        for r in rows:
            sid = r["scene_id"]
            if sid not in vis:
                span = idx._key_rows.get(sid_key.get(sid, ""))
                if not span:
                    continue
                a, b = span
                vis[sid] = visual_features(idx.rows(a, b), None if scores is None else scores[a:b])
            out[sid] = (vis[sid], quality_features(r["quality"]))
        return out

    # --- "Reject, don't learn" --------------------------------------------------

    def _no_learn_path(self):
        return self._state_dir() / "no_learn.json"

    def _no_learn(self) -> dict:
        """{scene_id: fingerprint} of rejects Peaks must not learn from (cached by mtime)."""
        import json

        p = self._no_learn_path()
        try:
            mt = p.stat().st_mtime
        except OSError:
            return {}
        hit = self.__dict__.get("_no_learn_cache")
        if hit and hit[0] == mt:
            return hit[1]
        try:
            d = json.loads(p.read_text()).get("scenes") or {}
        except (OSError, ValueError):
            d = {}
        self._no_learn_cache = (mt, d)
        return d

    def _no_learn_fps(self) -> set:
        return {fp for fp in self._no_learn().values() if fp}

    def _is_no_learn(self, sid: str, fp: str | None = None) -> bool:
        d = self._no_learn()
        return str(sid) in d or bool(fp and fp in self._no_learn_fps())

    def _set_no_learn(self, sid: str, fp: str | None, on: bool) -> None:
        from .. import atomic

        with atomic.edit_lock(self._no_learn_path()):            # one read-change-save at a time
            return self._set_no_learn_unlocked(sid=sid, fp=fp, on=on)

    def _set_no_learn_unlocked(self, sid: str, fp: str | None, on: bool) -> None:
        d = dict(self._no_learn())
        sid = str(sid)
        if on == (sid in d) and (not on or d.get(sid) == fp):
            return
        if on:
            d[sid] = fp
        else:
            d.pop(sid, None)
        p = self._no_learn_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(p, {"scenes": d}, indent=1)
        self.__dict__.pop("_no_learn_cache", None)
        self._no_learn_ver = self.__dict__.get("_no_learn_ver", 0) + 1
        self.__dict__.pop("_who_cache", None)
        self.__dict__.pop("_derived_cache", None)        # the views: this scene's answer changed

    def _sense_rows(self, sids: list) -> dict[str, np.ndarray]:
        """Extra senses for the tier model, one row per scene (None ids: deleted
        rejects — missing): {"sound": rows, ...}. A sense nobody has yet is left out."""
        from ..tier_model import sense_row

        out = {}
        crit = {"m": None}

        def crit_vec(sid):                      # the criteria models once per pass, not once per scene
            if crit["m"] is None:
                crit["m"] = self.criteria_models(wait=False)
            return self.criteria_scene_vector(sid, crit["m"])
        for name, fn in (("sound", self.sound_scene_vector), ("motion", self.motion_scene_vector),
                         ("criteria", crit_vec)):      # your five criteria, once they've learned
            vecs = []
            for sid in sids:
                try:
                    vecs.append(fn(sid) if sid is not None else None)
                except Exception:  # noqa: BLE001 — a sense is extra, never in the way
                    vecs.append(None)
            dim = next((len(v) for v in vecs if v is not None), None)
            if dim:
                out[name] = np.stack([sense_row(v, dim) for v in vecs])
        return out

    # --- the VR grade model (peaks.vr_model): its own, from VR grades only ---------------

    def _vr_model_path(self):
        from pathlib import Path

        return Path(self.cfg.modeling.dir) / "vr_tier_model.pkl"

    def _vr_examples(self, rows: list[dict]) -> list[dict]:
        """Graded VR scenes (with their picture measures) + remembered VR rejects
        whose files are gone."""
        from ..vr_model import example, label_of

        out, live = [], set()
        for r in rows:
            if not r.get("vr"):
                continue
            if r.get("fingerprint"):
                live.add(r["fingerprint"])
            if label_of(r.get("tier")) and not r.get("no_learn"):
                out.append(example(r, self._pic_rec(r)))
        for fp, e in self.store().map_all("vr_rejects").items():
            if fp not in live and e.get("y") == "reject":
                out.append(e)
        return out

    def train_vr_model(self) -> dict:
        """Fit the VR grade model (honest CV picks its feature groups). Saved
        beside the flat model; the report says what it needs when it can't train."""
        import pickle

        from .. import atomic, vr_model

        rows = self._catalogue_all()
        try:
            self._remember_vr_rejects(rows)           # 1★ VR not deleted yet counts too
        except Exception:  # noqa: BLE001
            pass
        model, rep = vr_model.train(self._vr_examples(rows))
        rep["at"] = time.time()
        p = self._vr_model_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        if model is not None:
            with atomic.temp_for(p) as tmp, open(tmp, "wb") as fh:
                pickle.dump(model, fh)
        self.store().map_set("vr_model", "report", rep)
        self._vr_model_cache = model if model is not None else self.__dict__.get("_vr_model_cache")
        self.__dict__.pop("_vr_preds", None)
        return rep

    def _vr_model(self):
        m = self.__dict__.get("_vr_model_cache")
        if m is not None:
            return m
        import pickle

        p = self._vr_model_path()
        if not p.exists():
            return None
        try:
            with open(p, "rb") as fh:                   # our own file in models/ (pickle runs code on load)
                m = pickle.load(fh)
        except Exception:  # noqa: BLE001 — unreadable: as if untrained
            return None
        self._vr_model_cache = m
        return m

    def vr_model_status(self) -> dict:
        rep = self.store().map_get("vr_model", "report") or {}
        return {"trained": bool(rep.get("trained")) and self._vr_model() is not None, "report": rep or None}

    def _vr_predictions(self, rows: list[dict]) -> dict[str, dict]:
        """Unreviewed VR scenes → the VR model's suggestion (same shape as the flat
        model's, marked from: vr). Empty until the VR model is trained."""
        from ..vr_model import example

        m = self._vr_model()
        if m is None:
            return {}
        sig = (id(m), self.__dict__.get("_cat_ver", 0), self.__dict__.get("_cat_edit_seq", 0), len(rows),
               id(self._pic_measures()))
        hit = self.__dict__.get("_vr_preds")
        if hit is not None and hit[0] == sig:
            return hit[1]
        todo = [r for r in rows if r.get("vr") and r.get("tier") in ("unreviewed", "anomaly")]
        preds = dict(zip([r["scene_id"] for r in todo], m.predict([example(r, self._pic_rec(r), None) for r in todo])))
        self._vr_preds = (sig, preds)
        return preds

    def train_tier_model(self) -> dict:
        """Fit the triage model on every graded, embedded scene. Returns the
        report (per-class counts, CV accuracy with and without quality
        features, whether performer/studio records helped, chosen PCA size) or
        why it couldn't train. Also fits the performer/studio fallback for
        scenes that aren't embedded yet (kept only when it beats a guess)."""
        import json
        import time as _t

        from ..tier_model import (
            CLASSES, fit_best, fit_fallback, fit_folds, picture_features, quality_features, train_class,
            usable_classes, who_of,
        )

        try:                                            # VR's own model retrains alongside
            self.train_vr_model()
        except Exception:  # noqa: BLE001 — never in the flat model's way
            pass
        from . import forensics

        self._tier_training = True
        try:
            everything = self._catalogue_all()
            # VR has its own stars-only grades and its own look: the flat model never learns from it
            rows = [r for r in everything if train_class(r["tier"]) and not r.get("no_learn") and not r.get("vr")]
            feats = self._scene_features(rows)
            self._remember_rejects(rows, feats)
            train = [r for r in rows if r["scene_id"] in feats]
            vis = [feats[r["scene_id"]][0] for r in train]
            qual = [feats[r["scene_id"]][1] for r in train]
            who = [who_of(r) for r in train]
            pics = self._picture_entries()
            pic = [picture_features(pics.get(r["scene_id"])) for r in train]
            y = [train_class(r["tier"]) for r in train]
            # rejects deleted from the library live on as remembered features
            live = {r["fingerprint"] for r in everything if r.get("fingerprint")}
            mem = self.reject_memory()
            mfps, mv, mq = mem.rows(exclude=live | self._no_learn_fps())
            mwho = mem.who(mfps)
            remembered = 0 if mv is None else len(mv)
            if remembered:
                vis += list(mv)
                qual += list(mq)
                who += mwho
                pic += [picture_features(None)] * remembered     # deleted: no picture to measure
                y += ["reject"] * remembered
            # …and so do graded ones you turned down for the vault, as what they were
            kept = self.graded_memory()
            gfps, gv, gq = kept.rows(exclude=live)
            its = [(i, w, c) for i, w in enumerate(kept.who(gfps)) if (c := train_class((w or {}).get("tier") or ""))]
            vis += [gv[i] for i, _, _ in its]
            qual += [gq[i] for i, _, _ in its]
            who += [w for _, w, _ in its]
            pic += [picture_features(w.get("picture")) for _, w, _ in its]
            y += [c for _, _, c in its]
            mfps = [*mfps, *(gfps[i] for i, _, _ in its)]             # (all that are gone, in this order)
            counts = {c: y.count(c) for c in CLASSES}
            ok, short = usable_classes(y)
            base = {"counts": counts, "short": short, "remembered_rejects": remembered, "remembered_graded": len(its),
                    "unembedded": len(rows) - len(train)}
            if len(ok) < 2:
                return {"trained": False, **base,
                        "reason": "needs at least 10 graded, embedded scenes in two or more tiers"}
            keep = [i for i, c in enumerate(y) if c in ok]
            Xv = np.stack([vis[i] for i in keep])
            Xq = np.stack([qual[i] for i in keep])
            # the fallback learns from every graded scene, embedded or not
            fb_q = [quality_features(r["quality"]) for r in rows]
            fb_w = [who_of(r) for r in rows]
            fb_p = [picture_features(pics.get(r["scene_id"])) for r in rows]
            fb_y = [train_class(r["tier"]) for r in rows]
            for q, w in zip([] if mq is None else list(mq), mwho):
                if w is not None:
                    fb_q.append(q)
                    fb_w.append(w)
                    fb_p.append(picture_features(None))
                    fb_y.append("reject")
            for i, w, c in its:
                fb_q.append(gq[i])
                fb_w.append(w)
                fb_p.append(picture_features(w.get("picture")))
                fb_y.append(c)
            ids = [r["scene_id"] for r in train] + [None] * len(mfps)
            try:
                self.criteria_models()             # training: your criteria up to date (pages never wait on it)
            except Exception:  # noqa: BLE001 — criteria are extra
                pass
            senses = self._sense_rows(ids)
            # one heavy fit at a time, process-wide (taste training shares it)
            with self._train_lock, forensics.busy("tier-train"):
                yk, wk, pk = [y[i] for i in keep], [who[i] for i in keep], np.stack([pic[i] for i in keep])
                sk = {k: v[keep] for k, v in senses.items()}
                model, rep = fit_best(Xv, Xq, yk, who=wk, pic=pk, senses=sk)
                # honest verdicts: each graded scene judged by the fold model that never saw its grade
                model.folds, oof_p, fold_of = fit_folds(model, Xv, Xq, yk, who=wk, pic=pk, senses=sk)
                try:                                    # your concepts, last: only when they earn it
                    model.concepts, cx_rep = self._cxg_learn(oof_p, yk, wk, [(ids[i] if ids[i] is not None else GONE + mfps[i - len(train)]) for i in keep], model.classes_)
                except Exception:  # noqa: BLE001 — concepts are extra
                    model.concepts, cx_rep = None, {"concepts": 0}
                rep.update(cx_rep)
                if model.concepts:
                    at = model.concepts.pop("at")
                    oof_p = np.array(oof_p, float)
                    oof_p[at] = model.concepts.pop("P")
                    model.concepts["fold_of"] = {ids[keep[i]]: int(f) for i, f in zip(at, model.concepts["fold_of"]) if ids[keep[i]] is not None}
                model.oof = {}
                for i, summ in zip(range(len(keep)), model.summarize(oof_p)):
                    sid = ids[keep[i]]
                    if sid is not None:
                        model.oof[sid] = {**summ, "fold": int(fold_of[i]), "graded": yk[i], "honest": True}
                fallback, fb_rep = (fit_fallback(np.stack(fb_q), fb_y, fb_w, pic=np.stack(fb_p)) if fb_q
                                    else (None, {"trained": False, "n": 0}))
            model.fallback = fallback
            report = {"trained": True, **base, **rep, "classes": model.classes_,
                      "n": len(keep), "fallback": fb_rep,
                      "trained_at": _t.strftime("%Y-%m-%d %H:%M")}
            path = model.save(self._tier_model_path())
            atomic.write_text(path.with_suffix(".json"), json.dumps(report, indent=2))
            self._tier_state = {"model": model, "report": report}
            if report.get("concepts_waiting"):
                self.highlights_warm()                  # reads the scenes for them; it trains once more by itself then
            self._log_gains(report)                     # the weekly health report's "is it worth it?"
            # the old predictions keep serving; the next page kicks a background re-score
            self._grades_since_train = 0
            try:
                self._settle_log(force=True)          # a point on the settling chart per retrain
            except Exception:  # noqa: BLE001
                pass
            return report
        finally:
            self._tier_training = False

    def _picture_entries(self) -> dict:
        """scene_id → its picture-quality entry (empty when nothing's measured);
        cached by picture_scores, so the same object until scores change."""
        try:
            return self.picture_scores()
        except Exception:  # noqa: BLE001 — picture quality is extra, never in the way
            return self.__dict__.setdefault("_no_pictures", {})

    def tier_model_status(self) -> dict:
        st = self._tier_model_state()
        rep = st["report"]
        if rep and rep.get("concepts_top"):              # by the names they go by now
            reg = self._cx_reg()
            rep = {**rep, "concepts_names": [reg[s].get("name", s) for s in rep["concepts_top"] if s in reg]}
        return {"report": rep, "trained": st["model"] is not None,
                "grades_since_train": getattr(self, "_grades_since_train", 0),
                "training": getattr(self, "_tier_training", False)}

    def _tier_predictions(self, rows: list[dict]) -> dict[str, dict]:
        """Model summary per scene (cached per model + index build): embedded
        scenes from the full model; scenes not embedded yet from the
        performer/studio fallback when there is one (marked `"from": "who"`).
        A graded scene's own grade is left out of its performers'/studio's
        records, so a second opinion isn't just its grade echoed back."""
        from ..tier_model import picture_features, quality_features, train_class, who_of

        st = self._tier_model_state()
        if st["model"] is None:
            return {}
        if getattr(self, "_ingest_stash_lean", False):
            # memory was high: no index reloads while Stash's ingest stages run — last results stand
            cached = getattr(self, "_tier_preds", None)
            return cached[1] if cached else {}
        cached = getattr(self, "_tier_preds", None)
        if cached is None or cached[0][0] == "disk":       # a restart: the kept predictions, if still true
            sig = self._preds_disk_sig(rows, st)
            if cached is not None and sig is not None and cached[0][1] == sig:
                return cached[1]
            got = self._preds_disk_load(sig) if cached is None and sig is not None else None
            if got is not None:
                self._tier_preds = cached = (("disk", sig), got)
                return got
        loaded = self.__dict__.get("_index")
        if cached is not None and loaded is not None and self._model_name() not in loaded:
            # the index isn't in memory (a restart, a memory purge): the last results stand —
            # loading it is a minute's work and never happens inside a click
            return cached[1]
        # valid for this model + this index build (new embeds → new index → re-score)
        pics = self._picture_entries()
        key = (id(st["model"]), getattr(self.index(self._model_name()), 'gen', 0), len(rows), id(pics), self._cxg_ver(st["model"]))
        if cached is not None and cached[0] == key:
            return cached[1]
        if cached is not None:
            # a newer model, index or row count: answer now, re-score behind (one at a time)
            self._tier_preds_bg(rows)
            return cached[1]
        with self.__dict__.setdefault("_preds_lock", threading.Lock()):   # two at once: one computes
            cached = getattr(self, "_tier_preds", None)
            if cached is not None and cached[0] == key:
                return cached[1]
            return self._tier_predictions_compute(rows, st, pics, key)

    def _tier_preds_bg(self, rows: list[dict]) -> None:
        lk = self.__dict__.setdefault("_preds_bg", threading.Lock())
        if not lk.acquire(blocking=False):
            return

        def run():
            try:
                st = self._tier_model_state()
                if st["model"] is None:
                    return
                with self.__dict__.setdefault("_preds_lock", threading.Lock()):
                    pics = self._picture_entries()
                    key = (id(st["model"]), getattr(self.index(self._model_name()), 'gen', 0), len(rows), id(pics), self._cxg_ver(st["model"]))
                    cached = getattr(self, "_tier_preds", None)
                    if cached is None or cached[0] != key:
                        self._tier_predictions_compute(rows, st, pics, key)
            except Exception:  # noqa: BLE001 — the last predictions keep serving
                pass
            finally:
                lk.release()
        threading.Thread(target=run, name="peaks-predictions", daemon=True).start()

    def _tier_predictions_compute(self, rows: list[dict], st: dict, pics, key) -> dict[str, dict]:
        from ..tier_model import picture_features, quality_features, train_class, who_of

        rows = [r for r in rows if not r.get("vr")]     # the flat model has nothing to say about VR
        feats = self._scene_features(rows)
        by_id = {r["scene_id"]: r for r in rows}
        m = st["model"]
        preds: dict[str, dict] = {}

        def run(model, sids, Xv, Xq, source=None, keep_rows=False):
            rs = [by_id[s] for s in sids]
            who = [who_of(r) for r in rs]
            own = [train_class(r["tier"]) for r in rs]
            pic = np.stack([picture_features(pics.get(s)) for s in sids])
            sen = self._sense_rows(sids) if getattr(model, "use_senses", ()) else None
            X = model.design_row(Xv, Xq, who=who, own=own, pic=pic, senses=sen)
            if keep_rows:                            # the feature rows quick guesses re-score (peaks.quick_head)
                self._tier_X = (model, list(sids), X)
            for s, summ in zip(sids, model.summarize(self._cxg_apply(model, sids, model._clf.predict_proba(X)))):
                if source:
                    summ["from"] = source
                preds[s] = summ

        sids = list(feats)
        if sids:
            run(m, sids, np.stack([feats[s][0] for s in sids]), np.stack([feats[s][1] for s in sids]),
                keep_rows=True)
        fb = getattr(m, "fallback", None)
        rest = [r["scene_id"] for r in rows if r["scene_id"] not in feats
                and (r.get("performer_ids") or r.get("studio"))]
        if fb is not None and rest:
            run(fb, rest, None, np.stack([quality_features(by_id[s]["quality"]) for s in rest]), "who")
        # graded scenes: the honest verdict (a fold model that never saw the grade)
        # replaces the in-sample one, so second opinions aren't the grade echoed back
        for sid, summ in (getattr(m, "oof", None) or {}).items():
            if sid in preds and train_class(by_id[sid]["tier"]):
                preds[sid] = {k: v for k, v in summ.items() if k not in ("fold", "graded")}
        self._tier_preds = (key, {**preds, **self._quick_guesses(m, by_id)})     # (what's kept on disk is the honest ones)
        sig = self._preds_disk_sig(rows, st)
        if sig is not None:
            threading.Thread(target=self._preds_disk_save, args=(sig, preds), daemon=True,
                             name="peaks-preds-save").start()
        return self._tier_preds[1]

    # --- the Review queue's predictions, kept on disk across restarts --------------------

    def _preds_disk_path(self):
        return self._state_dir() / "tier_predictions.json.gz"

    def _preds_disk_sig(self, rows: list[dict], st: dict) -> str | None:
        """What the predictions were made from: the tier model file, the index's saved
        snapshot, the scenes (grades, quality, who), the picture scores. None when any
        of it can't be told — then nothing is kept or reused."""
        import hashlib
        import os

        from .. import index_snapshot as snap
        from ..cache import EmbeddingCache

        memo_key = (id(rows), len(rows), self.__dict__.get("_cat_edit_seq", 0), id(st.get("model")), self._cxg_ver(st.get("model")))
        memo = self.__dict__.get("_preds_sig_memo")
        if memo is not None and memo[0] == memo_key:
            return memo[1]
        try:
            m = os.stat(self._tier_model_path())
            man = snap.snap_dir(EmbeddingCache(self.cfg.embedding.cache_dir), self._model_name()) / "manifest.json"
            i = os.stat(man)
            h = hashlib.sha1(repr((m.st_size, m.st_mtime_ns, i.st_size, i.st_mtime_ns, self._model_name())).encode())
            if memo_key[-1] is not None:
                h.update(repr(memo_key[-1]).encode())
            for r in rows:
                q = r.get("quality") or {}
                h.update(repr((r["scene_id"], r.get("tier"), r.get("vr"), r.get("no_learn"), q.get("res"), q.get("mbps"),
                               tuple(r.get("performer_ids") or ()), r.get("studio"))).encode())
            try:
                pics = self._picture_entries()
                h.update(repr(len(pics)).encode())
            except Exception:  # noqa: BLE001
                pass
            sig = h.hexdigest()
        except Exception:  # noqa: BLE001 — can't tell what they were made from: nothing kept or reused
            sig = None
        self._preds_sig_memo = (memo_key, sig)
        return sig

    def _preds_disk_save(self, sig: str, preds: dict) -> None:
        import gzip
        import json

        from .. import atomic

        p = self._preds_disk_path()
        try:
            with self.__dict__.setdefault("_preds_save_lk", threading.Lock()):
                with atomic.temp_for(p) as tmp, gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as fh:
                    json.dump({"sig": sig, "preds": preds}, fh, default=float)
        except (OSError, TypeError, ValueError):
            pass

    def _preds_disk_load(self, sig: str) -> dict | None:
        import gzip
        import json

        try:
            with gzip.open(self._preds_disk_path(), "rt", encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError, EOFError):
            return None
        return d.get("preds") if d.get("sig") == sig else None

    def _who_records(self, rows: list[dict]):
        """A WhoEncoder over every graded scene (plus remembered rejects that
        kept their performers/studio) — the facts behind the "Performers: …"
        reason lines and the Library health tables. Cached per grading state."""
        from ..tier_model import WhoEncoder, train_class, who_of

        graded = [(who_of(r), train_class(r["tier"])) for r in rows if train_class(r["tier"]) and not r.get("no_learn")]
        try:
            live = {r["fingerprint"] for r in rows if r.get("fingerprint")}
            mem = self.reject_memory()
            fps, _, _ = mem.rows(exclude=live | self._no_learn_fps())
            graded += [(w, "reject") for w in mem.who(fps) if w is not None]
        except Exception:  # noqa: BLE001 — no memory yet
            pass
        sig = (id(rows), len(rows), self.__dict__.get("_cat_edit_seq", 0), len(graded),
               self.__dict__.get("_no_learn_ver", 0))
        cached = getattr(self, "_who_cache", None)
        if cached is not None and cached[0] == sig:
            return cached[1]
        enc = WhoEncoder().fit([w for w, _ in graded], [c for _, c in graded])
        self._who_cache = (sig, enc)
        return enc

    def _who_reasons(self, row: dict, enc, names: dict | None = None) -> dict:
        """The performer/studio facts for one scene, as plain-words reason lines
        (peaks.words), each with its figures in `detail`: "Jane Doe — a
        favourite: most of 9 graded were Exceptionnelle+" (7 of 9 · 78%),
        "Vixen — a good bet: you've kept most of 42…", "New performer — no history"."""
        from ..tier_model import who_of
        from ..words import share, verdict

        names = names or {}
        top = names.get("exceptionnelle", "Exceptionnelle")
        base = enc.base[0]
        ex = enc.explain(who_of(row))
        lines, fresh = [], []
        pnames = dict(zip(row.get("performer_ids") or [], row.get("performers") or []))
        for p in ex["performers"]:
            nm = pnames.get(p["id"], "?")
            if not p["n"]:
                fresh.append(nm)
                continue
            n = p["n"]
            tops = round(p["top"] * n)
            rej = n - round(p["keep"] * n)
            word, tone = verdict(n, p.get("shrunk"), p["keep"], base)
            txt = f"{nm} — {word}: {share(p['top'])} of {n} graded were {top}+"
            if rej:
                txt += f", {share(rej / n)} rejected"
            detail = f"{tops} of {n} {top}+ · {round(100 * p['top'])}%" + (f" · {rej} rejected" if rej else "")
            lines.append({"kind": "performer", "name": nm, "text": txt, "detail": detail, "tone": tone})
        if fresh:
            lines.append({"kind": "performer", "name": ", ".join(fresh), "tone": "new", "detail": "",
                          "text": f"New performer{'s' if len(fresh) > 1 else ''}: "
                                  f"{', '.join(fresh)} — no history"})
        st = ex["studio"]
        if st:
            if st["n"]:
                word, tone = verdict(st["n"], st.get("shrunk"), st["keep"], base)
                txt = (f"{st['name']} — {word}: you've kept {share(st['keep'])} of {st['n']}, "
                       f"{share(st['top'])} {top}+")
                lines.append({"kind": "studio", "name": st["name"], "text": txt, "tone": tone,
                              "detail": f"keeps {round(100 * st['keep'])}% · {round(100 * st['top'])}% {top}+"})
            else:
                lines.append({"kind": "studio", "name": st["name"], "tone": "new", "detail": "",
                              "text": f"New studio: {st['name']} — no history"})
        return {"lines": lines}

    def _who_tables(self, rows: list[dict], enc, min_n: int = 3, k: int = 8) -> dict:
        """Performers and studios with at least `min_n` graded scenes, best and
        worst by smoothed average grade — "top" only those above your library
        average, "bottom" only those below it — for Library health."""
        from ..words import share, verdict

        pname: dict[str, str] = {}
        for r in rows:
            for pid, nm in zip(r.get("performer_ids") or [], r.get("performers") or []):
                pname.setdefault(pid, nm)

        def table(store, label):
            out = []
            for key, t in store.items():
                if t[0] < min_n:
                    continue
                n, g, kp, tp = enc.record(t)
                word, tone = verdict(n, g, t[2] / n, enc.base[0])
                out.append({"id": key, "name": label(key), "n": int(n),
                            "grade": round(t[1] / n, 2), "keep": round(t[2] / n, 3),
                            "top": round(t[3] / n, 3), "shrunk": round(g, 3),
                            "verdict": word, "tone": tone,
                            "kept_words": share(t[2] / n), "top_words": share(t[3] / n)})
            base = enc.base[0]      # above / below your library's average grade
            top = sorted((x for x in out if x["shrunk"] > base), key=lambda x: (-x["shrunk"], -x["n"]))
            bottom = sorted((x for x in out if x["shrunk"] < base), key=lambda x: (x["shrunk"], -x["n"]))
            return {"top": top[:k], "bottom": bottom[:k], "count": len(out)}

        return {"performers": table(enc.perf, lambda i: pname.get(i, f"#{i}")),
                "studios": table(enc.studio, lambda s: s),
                "min_graded": min_n, "base_grade": round(enc.base[0], 2)}

    @staticmethod
    def _suggest_for_anomaly(row: dict, pred: dict | None, names: dict | None = None) -> dict | None:
        """An anomaly is a 5★ keeper, so suggest the model's best keeper tier."""
        if not pred:
            return None
        keepers = {c: p for c, p in pred["probs"].items() if c != "reject"}
        if not keepers:
            return None
        g = max(keepers, key=keepers.get)
        label = (names or {}).get(g, g)
        share = keepers[g] / sum(keepers.values())
        from ..words import confidence

        why = (f"{confidence(share).lower()} one of your {label} scenes" if share >= 0.5
               else f"closest to your {label} scenes")
        return {"grade": g, "why": why,
                "detail": f"{round(100 * share)}% {label}"}

    TRIAGE_VIEWS = ("likely", "quality", "drain", "promote", "second", "anomaly", "conflict", "saved", "trim",
                    "passed", "orphans", "settle", "teach")
    DRAIN_SURE = 0.8      # drain suggestions this sure are offered as one bulk grade per tier
    # tiers a saved moment promotes to Légendaire (a 1★ is your verdict — never; Merveilleuse is above it)
    PROMOTABLE = ("unreviewed", "exceptionnelle", "anomaly")

    def _lib_key(self, rows: list[dict]) -> tuple:
        """What the per-scene signals and the views depend on: when none of it has
        changed, the last answer is the answer (a page used to recompute all of it)."""
        import datetime as _dt

        from ..tiers import draining

        model = self._model_name()
        idx = self._index.get(model)
        try:
            scores, _ = self._taste_scores(model, wait=False)
        except Exception:  # noqa: BLE001
            scores = None
        try:
            ev = self.exposure().version()
        except Exception:  # noqa: BLE001
            ev = None
        try:
            pics = self._picture_entries()
        except Exception:  # noqa: BLE001
            pics = None
        try:
            self._taste_markers(self.cfg.markers.tag_name)   # warm (cached): the key must see the same list the answer used
        except Exception:  # noqa: BLE001 — Stash down: the key sees "no markers", as the answer will
            pass
        mk = self.__dict__.get("_marker_cache", {}).get(self.cfg.markers.tag_name)
        return (id(rows), len(rows), self.__dict__.get("_cat_edit_seq", 0), id(scores), getattr(idx, "gen", 0),
                id(mk), self.__dict__.get("_marker_edits", {}).get(self.cfg.markers.tag_name, 0), ev, id(pics),
                self.__dict__.get("_vd_ver", 0), self._rulings_stamp(), tuple(draining()),
                _dt.date.today().toordinal())

    def _scene_signals(self, rows: list[dict]) -> dict:
        """(see _scene_signals_raw) — computed once per library state: the catalogue,
        the summary, Today and the health page all ask for the same thing."""
        cached = getattr(self, "_cat_cache", None)
        if not cached or rows is not cached[1]:        # a subset (one scene's timeline): not the library's answer
            return self._scene_signals_raw(rows)
        key = self._lib_key(rows)
        hit = self.__dict__.get("_signals_cache")
        if hit is not None and hit[0] == key:
            return hit[1]
        with self.__dict__.setdefault("_signals_lock", threading.Lock()):
            hit = self.__dict__.get("_signals_cache")
            if hit is not None and hit[0] == key:
                return hit[1]
            out = self._scene_signals_raw(rows)
            self._signals_cache = (key, out)
            return out

    def _scene_signals_soon(self, rows: list[dict]) -> dict:
        """The library's signals without waiting: while an ingest keeps changing the
        catalogue, the last answer stands and a fresh one is worked out behind
        (one at a time). Cold (never computed) it is computed here, as before."""
        cached = getattr(self, "_cat_cache", None)
        hit = self.__dict__.get("_signals_cache")
        if hit is None or not cached or rows is not cached[1]:
            return self._scene_signals(rows)
        if hit[0] == self._lib_key(rows):
            return hit[1]
        lk = self.__dict__.setdefault("_signals_bg", threading.Lock())
        if lk.acquire(blocking=False):
            def run():
                try:
                    self._scene_signals(rows)
                except Exception:  # noqa: BLE001 — the last signals keep serving
                    pass
                finally:
                    lk.release()
            threading.Thread(target=run, name="peaks-signals", daemon=True).start()
        return hit[1]

    def _derived(self, rows: list[dict], preds: dict) -> dict:
        """Everything a page derives from the whole library — the per-scene signals,
        the quality floor, every smart view's list and count, storage per tier —
        computed once per (library state, predictions) and shared by the catalogue,
        the sidebar summary and Today. Two requests arriving together compute it once."""
        from ..tier_model import quality_floor

        key = (self._lib_key(rows), id(preds))
        hit = self.__dict__.get("_derived_cache")
        if hit is not None and hit[0] == key:
            return hit[1]
        with self.__dict__.setdefault("_derived_lock", threading.Lock()):
            hit = self.__dict__.get("_derived_cache")
            if hit is not None and hit[0] == key:
                return hit[1]
            signals = self._scene_signals(rows)
            floor = quality_floor(rows)
            if preds:          # features are loaded anyway: remember any new 1★ scenes (once, not per page)
                try:
                    self._remember_rejects([r for r in rows if r["tier"] == "rejected"])
                except Exception:  # noqa: BLE001 — memory is best-effort
                    pass
            lists = {v: self._triage(v, rows, preds, floor, signals) for v in self.TRIAGE_VIEWS if v != "settle"}
            views = {v: len(x) for v, x in lists.items()}
            views["settle"] = self.settle_count(rows, preds)
            out = {"signals": signals, "floor": floor, "lists": lists, "views": views, "storage": self._storage(rows)}
            self._derived_cache = (key, out)
            return out

    def _scene_signals_raw(self, rows: list[dict]) -> dict:
        """Per scene: {saves, best, age_days, new} — your saved moments (legacy
        auto-markers excluded), the taste model's best moment in the scene, and
        how long ago it was added to Stash (`new` = inside the grace period).
        `best` is None when the scene isn't embedded or scores aren't ready.
        Also records the library's bottom-quarter `best` as self._best_q25."""
        import datetime as _dt
        from collections import Counter

        grace = float(getattr(self.cfg.modeling, "trim_grace_days", 30) or 0)
        saves: Counter = Counter()
        try:
            for m in self._saved_markers(self.cfg.markers.tag_name):
                if m.get("scene_id"):
                    saves[str(m["scene_id"])] += 1
        except Exception:  # noqa: BLE001 — Stash down: no save counts this time
            pass
        best: dict[str, float] = {}
        try:
            model = self._model_name()
            idx = self.index(model)
            scores, by = self._taste_scores(model, wait=False)
            if scores is not None and by in ("classifier", "modes") and scores.shape[0] == idx.size:
                spans = sorted((a, b, k) for k, (a, b) in idx._key_rows.items() if b > a)
                if spans:
                    maxes = np.maximum.reduceat(scores, np.array([a for a, _, _ in spans]))
                    for (a, b, k), v in zip(spans, maxes):
                        sid = (idx.key_meta.get(k) or {}).get("scene_id")
                        if sid is not None:
                            best[str(sid)] = max(best.get(str(sid), -1.0), float(v))
        except Exception:  # noqa: BLE001 — no index/scores yet
            pass
        try:
            expo = self.exposure().all()
        except Exception:  # noqa: BLE001 — unreadable record: no board evidence
            expo = {}
        pics = self._picture_entries()
        now = _dt.datetime.now(_dt.timezone.utc)
        out: dict[str, dict] = {}
        for r in rows:
            sid = r["scene_id"]
            age = None
            try:
                t = _dt.datetime.fromisoformat((r.get("created_at") or "").replace("Z", "+00:00"))
                if t.tzinfo is None:
                    t = t.replace(tzinfo=_dt.timezone.utc)
                age = max(0, (now - t).days)
            except ValueError:
                pass
            b = best.get(sid)
            ex = expo.get(sid)
            out[sid] = {"saves": saves.get(sid, 0), "best": None if b is None else round(b, 4),
                        "age_days": age, "new": age is not None and age < grace,
                        # the megaboard: shown a lot, never responded to (and no saves)
                        "passed": bool(ex and ex["passed"] and not saves.get(sid, 0)),
                        "showings": ex["showings"] if ex else 0, "shown_days": ex["days"] if ex else 0}
            pe = pics.get(sid)
            if pe and pe.get("score") is not None and not pe.get("vr"):
                out[sid]["pic"] = {"score": pe["score"], "band": pe["band"]}
        vals = [v["best"] for v in out.values() if v["best"] is not None]
        self._best_q25 = float(np.percentile(vals, 25)) if vals else None
        self._best_q50 = float(np.percentile(vals, 50)) if vals else None
        # the best moment in plain words, by its place among every scene's best (peaks.words): the word and
        # the figure shown beside it both come from the place, so they can't disagree
        from ..words import PLACES, scene_band

        self._scene_bests = np.sort(np.array([best[s] for s in out if s in best], dtype=float))
        for sid, v in out.items():
            v["best_rank"] = self._best_place(best.get(sid))
            b = scene_band(v["best_rank"], PLACES)
            v["band"] = b[0] if b else None
            v["band_word"] = b[1] if b else None
        return out

    def _best_place(self, best: float | None) -> int | None:
        """How many in a hundred of your scenes have a weaker best moment than this."""
        from ..words import scene_place

        a = getattr(self, "_scene_bests", None)
        if best is None or a is None or not len(a):
            return None
        lo, hi = int(np.searchsorted(a, best, "left")), int(np.searchsorted(a, best, "right"))
        return scene_place(lo, hi - lo, len(a))

    def _recommend(self, row: dict, pred: dict | None, sig: dict | None,
                   names: dict | None = None) -> dict | None:
        """The Review queue's suggestion for a scene, from everything Peaks knows:
        your saves (→ Légendaire), the anomaly rules, and — for scenes past their
        grace period with no saves and a weak best moment the tier model doesn't
        rate as a keeper — Reject. New scenes are never pushed toward Reject."""
        from ..tiers import draining

        sig = sig or {}
        n = sig.get("saves", 0)
        tier = row["tier"]
        if n and tier in self.PROMOTABLE and not self._answered("saved", row, pred, sig):
            return {"grade": "legendaire",
                    "why": f"{n} saved moment{'s' if n != 1 else ''} — scenes you save from are Légendaire"}
        if tier == "anomaly":
            return self._suggest_for_anomaly(row, pred, names)
        if (tier in draining() and pred and pred.get("tier") in GRADE_OF_CLASS
                and not self._answered("drain", row, pred, sig)):
            # a tier being drained: the model (which no longer learns from it) picks a live tier
            g = GRADE_OF_CLASS[pred["tier"]]
            nm = (names or {}).get("rejected" if g == "reject" else g, g)
            return {"grade": g, "drain": True,
                    "why": f"retiring {(names or {}).get(tier, tier)} — it looks most like your {nm} scenes",
                    "detail": f"{round(pred['conf'] * 100)}% sure"}
        q25, b = getattr(self, "_best_q25", None), sig.get("best")
        keeper = (pred or {}).get("keeper")
        eligible = (tier not in SETTLED_TIERS and not n and not sig.get("new")
                    and not self._answered("reject", row, pred, sig))
        weak = (b is not None and q25 is not None and b <= q25 and (keeper is None or keeper < 0.5))
        pic = sig.get("pic")              # measured + calibrated picture (not VR), or None
        pic_txt = f"picture {pic['band']} {pic['score']}" if pic else None
        # content wins: a good picture doesn't save weak content, but you see what you'd give up
        good_pic = f" (picture is {pic['band']} · {pic['score']})" if pic and pic["band"] not in ("Poor", "Watchable") else ""
        if eligible and sig.get("passed"):
            # the megaboard keeps showing it and you never bite — with a so-so
            # picture or an unconvinced tier model, that's worth a Reject suggestion
            q50 = getattr(self, "_best_q50", None)
            shown = f"shown {sig.get('showings', 0):g}× on {sig.get('shown_days', 0)} days"
            if weak:
                return {"grade": "reject",
                        "why": "no saved moments, its best moment is among your library's weakest, "
                               "and you keep passing it over on the megaboard" + good_pic,
                        "detail": " · ".join(x for x in (f"best moment {round(b * 100)}%", shown, pic_txt) if x)}
            if (b is not None and q50 is not None and b <= q50) or (keeper is not None and keeper < 0.5):
                return {"grade": "reject",
                        "why": "you keep passing it over on the megaboard — never saved or explored" + good_pic,
                        "detail": " · ".join(x for x in (shown, pic_txt) if x)}
            # a strong picture the model rates a keeper: the card just notes it
        if eligible and weak:
            return {"grade": "reject",
                    "why": "no saved moments, and even its best moment is among your library's weakest" + good_pic,
                    "detail": " · ".join(x for x in (f"best moment {round(b * 100)}% · bottom quarter", pic_txt) if x)}
        q50 = getattr(self, "_best_q50", None)
        if (eligible and pic and pic["band"] == "Poor" and b is not None and q50 is not None and b <= q50
                and (keeper is None or keeper < 0.5)):
            # so-so content AND a picture you'd replace: worth a Reject nudge too
            return {"grade": "reject",
                    "why": "so-so content and a poor picture — no saved moments, its best moment is "
                           "below your library's middle",
                    "detail": f"best moment {round(b * 100)}% · {pic_txt}"}
        return None

    def _triage(self, view: str, pool: list[dict], preds: dict, floor: dict,
                signals: dict | None = None) -> list[dict]:
        out = self._triage_raw(view, pool, preds, floor, signals)
        if view in ("saved", "drain", "promote", "second", "trim", "passed") and self._vd():
            signals = signals or {}
            out = [r for r in out if not self._answered(
                view, r, preds.get(r["scene_id"]), signals.get(r["scene_id"]))]
        return out

    def _triage_raw(self, view: str, pool: list[dict], preds: dict, floor: dict,
                    signals: dict | None = None) -> list[dict]:
        from ..tier_model import ORDINAL, quality_flag
        from ..tiers import draining

        signals = signals or {}
        if view == "settle":
            return self.settle_queue(pool, preds)
        if view == "teach":
            return self.teach_list(pool, preds)
        if view == "saved":
            # scenes you've saved moments in that aren't Légendaire yet — most saves first
            out = [r for r in pool if r["tier"] in self.PROMOTABLE
                   and (signals.get(r["scene_id"]) or {}).get("saves", 0) > 0]
            return sorted(out, key=lambda r: -signals[r["scene_id"]]["saves"])
        if view == "trim":
            # no saved moments, past the grace period, judged by the model: weakest first
            def ok(r):
                sg = signals.get(r["scene_id"]) or {}
                return (r["tier"] not in SETTLED_TIERS and sg.get("saves", 0) == 0
                        and not sg.get("new") and sg.get("best") is not None)
            # scenes the megaboard keeps showing you without a response come first; then
            # weakest first — taste, nudged down by a picture you'd replace (a Poor
            # picture counts like dropping from the middle to the bottom quarter)
            q25, q50 = getattr(self, "_best_q25", None), getattr(self, "_best_q50", None)
            step = max(0.0, (q50 - q25)) if q25 is not None and q50 is not None else 0.0
            cut = {"Poor": step, "Watchable": step / 2}

            def weakest(r):
                sg = signals[r["scene_id"]]
                return sg["best"] - cut.get((sg.get("pic") or {}).get("band"), 0.0)
            return sorted([r for r in pool if ok(r)],
                          key=lambda r: (not signals[r["scene_id"]].get("passed"), weakest(r)))
        if view == "passed":
            # often passed over on the megaboard: same scope as the trim list, most-ignored first
            out = [r for r in pool if r["tier"] not in SETTLED_TIERS
                   and (signals.get(r["scene_id"]) or {}).get("passed")
                   and not (signals.get(r["scene_id"]) or {}).get("new")]
            return sorted(out, key=lambda r: -signals[r["scene_id"]].get("showings", 0))

        if view == "likely":
            # scenes under the learned quality floor sink to the bottom: they rarely
            # make a tier, and they have their own "Quality check" view
            out = [r for r in pool if r["tier"] == "unreviewed" and r["scene_id"] in preds]
            return sorted(out, key=lambda r: (quality_flag(r["quality"], floor) is None,
                                              preds[r["scene_id"]]["expected"]), reverse=True)
        if view == "quality":
            out = [r for r in pool if r["tier"] == "unreviewed" and quality_flag(r["quality"], floor)]
            return sorted(out, key=lambda r: r["quality"]["mbps"] or 0)
        if view == "drain":
            # a tier being retired: every scene left in it, with the model's live-tier
            # guess — the surest first, so agreeing batches can go in one bulk grade
            drain = draining()
            out = [r for r in pool if r["tier"] in drain]
            return sorted(out, key=lambda r: -(preds.get(r["scene_id"]) or {}).get("conf", -1))
        if view == "promote":
            # Exceptionnelle scenes the model rates Légendaire, surest first
            out = [r for r in pool if r["tier"] == "exceptionnelle" and r["scene_id"] in preds
                   and preds[r["scene_id"]]["tier"] == "legendaire"]
            return sorted(out, key=lambda r: preds[r["scene_id"]]["probs"].get("legendaire", 0), reverse=True)
        if view == "second":
            # anything the model rates below its grade (Merveilleuse is yours alone: never questioned)
            out = [r for r in pool if r["tier"] in ("exceptionnelle", "legendaire") and r["scene_id"] in preds
                   and ORDINAL[preds[r["scene_id"]]["tier"]] < ORDINAL[r["tier"]]]
            return sorted(out, key=lambda r: preds[r["scene_id"]]["expected"])
        if view == "conflict":
            return [r for r in pool if r["tag_state"]["conflict"]]
        if view == "orphans":
            return self.orphan_rows(pool)
        if view == "anomaly":
            out = [r for r in pool if r["tier"] == "anomaly"]
            return sorted(out, key=lambda r: -(preds.get(r["scene_id"]) or {}).get("conf", 0))
        return pool

    def scene_cover(self, scene_id: str):
        return self.client().scene_screenshot(scene_id)

    # --- covers kept small on the SSD: every tile used to fetch Stash's full-size
    # screenshot each time (a slow Stash then held the page's workers) ------------------
    COVER_DAYS = 7

    def _cover_path(self, scene_id: str, size: int):
        safe = "".join(c for c in str(scene_id) if c.isalnum() or c in "-_")
        return self._state_dir() / "covers" / f"{safe}-{int(size)}.jpg"

    def scene_cover_small(self, scene_id: str, size: int = 480) -> tuple[bytes, str] | None:
        """The cover at `size` px wide (0 = as Stash has it), from the SSD when kept;
        else fetched once through the quick client, shrunk and kept for a week."""
        import time as _t

        if not size:
            return self._meta_client().scene_screenshot(scene_id)
        p = self._cover_path(scene_id, size)
        try:
            if _t.time() - p.stat().st_mtime < self.COVER_DAYS * 86400:
                return p.read_bytes(), "image/jpeg"
        except OSError:
            pass
        got = self._meta_client().scene_screenshot(scene_id)
        if not got:
            try:                                  # Stash didn't answer: an older copy beats nothing
                return p.read_bytes(), "image/jpeg"
            except OSError:
                return None
        try:
            from PIL import Image

            img = Image.open(BytesIO(got[0])).convert("RGB")
            img.thumbnail((int(size), int(size) * 2))
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=84)
            data = buf.getvalue()
        except Exception:  # noqa: BLE001 — not an image we can shrink: pass it on as is
            return got
        try:
            from .. import atomic

            p.parent.mkdir(parents=True, exist_ok=True)
            with atomic.temp_for(p) as tmp:
                tmp.write_bytes(data)
        except OSError:
            pass
        return data, "image/jpeg"

    # --- thumbnails ----------------------------------------------------------

    def frame_jpeg(self, path: str, time: float, size: int = 320) -> bytes:
        """A single JPEG thumbnail at (path, time), decoded on demand."""
        from PIL import Image  # lazy

        from ..sampling import FrameSampler

        # one frame: the CPU is as quick (no CUDA context to set up) and never fights
        # a trial or Motion for GPU memory — a full GPU used to mean broken thumbnails
        sampler = FrameSampler(hwaccel=None)
        sampler.vr_test = self.is_vr_path            # a VR frame: the left eye's centre
        img: Image.Image = sampler.grab_frame(path, time, width=size)
        img.thumbnail((size, size))
        buf = BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=82)
        return buf.getvalue()

    def frame_quick(self, key: str, path: str, time: float, size: int = 320) -> bytes | None:
        """The same picture, for a time the library was sampled at: several times quicker, most of
        all for 8K VR. None for any other time, or when it isn't exactly that frame."""
        import numpy as np

        from ..sampling import FrameSampler

        idx, t = self._hl_loaded(self._model_name()), float(time)
        a, b = idx._key_rows.get(key, (0, 0)) if idx is not None else (0, 0)
        off = 0.02 if t < 10000 else 0.06                # an address carries 6 digits of a time
        if b <= a or np.abs(np.asarray(idx.times[a:b], np.float64) - t).min() > off:
            return None
        sampler = FrameSampler(hwaccel=None)
        sampler.vr_test = self.is_vr_path
        img = sampler.grab_sampled(path, t, width=size, off=off)
        if img is None:
            return None
        img.thumbnail((size, size))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=82)
        return buf.getvalue()

    # --- thumbnails kept on disk: a file's fingerprint + a time is always the same
    # picture, so each one is decoded once instead of on every Catalogue visit
    _FRAME_PRUNE_EVERY = 200

    def _frame_cache_path(self, key: str, time: float, size: int):
        from pathlib import Path

        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(key))[:120] or "_"
        return Path(self.cfg.embedding.cache_dir) / "_frames" / safe / f"{float(time):g}-{int(size)}.jpg"

    def frame_cached(self, key: str, time: float, size: int) -> bytes | None:
        try:
            return self._frame_cache_path(key, time, size).read_bytes() or None
        except OSError:
            return None

    def frame_store(self, key: str, time: float, size: int, data: bytes) -> None:
        from .. import atomic

        try:
            atomic.write_bytes(self._frame_cache_path(key, time, size), data, fsync=False)
        except OSError:
            return                       # a full disk only costs the cache
        n = self.__dict__["_frame_writes"] = self.__dict__.get("_frame_writes", 0) + 1
        if n % self._FRAME_PRUNE_EVERY == 0:
            threading.Thread(target=self.prune_frame_cache, daemon=True, name="peaks-frame-prune").start()

    def prune_frame_cache(self, cap_bytes: int | None = None) -> int:
        """Keep the thumbnail cache under PEAKS_FRAME_CACHE_MB (default 1 GB),
        dropping the least recently written first. Returns files removed."""
        import os
        from pathlib import Path

        if cap_bytes is None:
            try:
                cap_bytes = int(float(os.environ.get("PEAKS_FRAME_CACHE_MB", "1024")) * 1e6)
            except ValueError:
                cap_bytes = int(1024e6)
        root = Path(self.cfg.embedding.cache_dir) / "_frames"
        files = []
        for f in root.rglob("*.jpg"):
            try:
                st = f.stat()
            except OSError:
                continue
            files.append((st.st_mtime, st.st_size, f))
        total = sum(sz for _, sz, _ in files)
        removed = 0
        for _, sz, f in sorted(files, key=lambda x: x[0]):
            if total <= cap_bytes:
                break
            try:
                f.unlink()
                total -= sz
                removed += 1
            except OSError:
                pass
        return removed

    def path_for_key(self, key: str) -> str | None:
        meta = self.index().key_meta.get(key)
        return meta.get("path") if meta else None

    _HEAL_MISS_SEC = 600.0

    def refresh_path(self, key: str) -> str | None:
        """Self-heal a moved file: grading makes your renamer rename/move it, so
        the path stored with its cached embeddings goes stale (the fingerprint
        key doesn't change). Ask Stash where the scene lives now and update the
        stored path in every model's cache entry + any loaded index — the same
        in-place fix a Sync makes, for one scene, nothing re-embedded. Returns
        the current path, or None (scene/file gone — remembered for 10 min so a
        broken thumbnail doesn't query Stash on every request)."""
        import time as _t

        misses = self.__dict__.setdefault("_heal_misses", {})
        if _t.monotonic() - misses.get(key, -1e9) < self._HEAL_MISS_SEC:
            return None
        meta = self.index().key_meta.get(key) or {}
        sid = meta.get("scene_id")
        new = None
        if sid is not None:
            try:
                new = (self._meta_client().scene_details([str(sid)]).get(str(sid)) or {}).get("path")
            except Exception:  # noqa: BLE001 — Stash down: try again later
                new = None
        if not new:
            misses[key] = _t.monotonic()
            return None
        if new != meta.get("path"):
            self._apply_moved_path(key, new)
        misses.pop(key, None)
        return new

    def _apply_moved_path(self, key: str, new: str) -> None:
        """A scene's file moved (same fingerprint key): store the new path in
        every model's cache entry and any loaded index — what a Sync does, for
        one scene. Nothing is re-embedded."""
        cache = EmbeddingCache(self.cfg.embedding.cache_dir)
        for model in cache.models():
            if not model or not cache.has(key, model):
                continue
            try:
                with atomic.edit_lock(cache._file(key, model)):   # a job's save of this entry can't be undone
                    times, vecs, m = cache.load(key, model)
                    m["path"] = new
                    cache.save(key, model, times, vecs, meta=m)
            except Exception:  # noqa: BLE001 — leave that entry for a Sync
                continue
        with self._index_lock:
            for idx in self._index.values():
                km = idx.key_meta.get(key)
                if km is not None:
                    km["path"] = new

    def stream_url(self, scene_id: str, start: float | None = None) -> str:
        # pure URL building — reuse one client rather than a new HTTP session per
        # moment (a 6,000-moment pivot built 6,000 of them)
        sig = (self.cfg.stash.url, self.cfg.stash.api_key)
        c = self.__dict__.get("_url_client")
        if c is None or c[0] != sig:
            c = (sig, self.client())
            self._url_client = c
        return c[1].stream_url(scene_id, start=start)


def _safe_reel_name(name: str) -> str:
    """Filesystem-safe basename (no path separators or surprises)."""
    keep = "".join(c if c.isalnum() or c in "-_." else "-" for c in name)
    return (keep.strip("-.") or "reel")[:120]


def _scene_from_entry(entry: dict):
    """Rebuild a minimal Scene from a failure-log record so it can be re-fed to
    embed_library. The cache key is the file fingerprint (unless it was a
    path-derived fallback key), so reconstructing it here keeps the retry
    writing to the same cache entry."""
    from ..models import Scene

    key = entry.get("key", "")
    fps = [] if key.startswith("path-") else [{"type": "oshash", "value": key}]
    return Scene.from_dict(
        {
            "id": entry.get("scene_id") or "",
            "title": "",
            "files": [{"path": entry.get("path") or "", "fingerprints": fps}],
            "scene_markers": [],
        }
    )


def get_embedder_for_references(cfg: Config):
    from ..embedding import get_embedder

    kwargs = {"device": cfg.embedding.device} if cfg.embedding.device else {}
    return get_embedder(cfg.embedding.model, **kwargs)
