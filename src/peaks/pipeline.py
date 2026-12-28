"""Orchestration: the two passes that tie the pieces together.

  embed_library  — Stash scenes → sampled frames → embeddings → on-disk cache.
                   The GPU-heavy, resumable, one-time pass.

  score_library  — cached embeddings → similarity vs your references → segments
                   → Stash `apex` markers (or a dry-run preview).

These need ffmpeg + the `[ml]` extra + a live Stash to actually run; the
building blocks they call (sampler, embedder, cache, scorer) are unit-tested
offline. Kept deliberately thin so the logic lives in the tested modules.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from .cache import EmbeddingCache, path_key
from .embedding import Embedder
from .models import Scene
from .sampling import FrameSampler, SamplerAborted
from .scoring import Segment, extract_segments, normalize_scores, smooth

Logger = Callable[[str], None]

# A frame scorer maps (n, dim) embeddings -> (n,) per-frame scores. Both the
# Tier-1 similarity closure and a trained classifier's predict_proba fit this.
ScoreFn = Callable[[np.ndarray], np.ndarray]


def scene_key(scene: Scene) -> str:
    """Cache key for a scene: prefer the file fingerprint, else hash the path."""
    return scene.fingerprint or path_key(scene.path or scene.id)


def safe_tag(tag: str) -> str:
    """Filesystem-safe name for a tag: 'apex:heels' -> 'apex_heels'. Used for
    model filenames and per-profile reference folders (SMB-safe on Windows,
    where ':' is forbidden). Hyphenated tags like 'apex-heels' pass through
    unchanged, so they map 1:1 to folder names."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def reference_files(references_dir: str | Path) -> list[Path]:
    """Top-level images in a references dir. Deliberately NOT recursive:
    subfolders hold other taste profiles' references and must not bleed in."""
    return sorted(
        p
        for p in Path(references_dir).glob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def resolve_references_dir(base: str | Path, tag: str) -> Path:
    """Per-profile references: use `<base>/<safe_tag>/` when it exists, else
    the base dir itself. Lets each taste profile keep its own example stills
    (references/apex-heels/...) with zero flags."""
    sub = Path(base) / safe_tag(tag)
    return sub if sub.is_dir() else Path(base)


_DROP = {"skip": "rejected", "gone": "deleted"}      # what `should_skip` can say of a scene that's to be dropped


def _abort_when(sampler, should_stop, should_skip, decoding: dict) -> None:
    """Have the sampler end a decode as soon as you stop the job, or reject or delete the scene:
    one can take minutes. `decoding`: {path: scene}, filled in as each starts."""
    if not hasattr(sampler, "should_abort"):             # a stand-in
        return

    def gone(path) -> bool:
        if should_stop and should_stop():
            return True
        scene = decoding.get(path)
        return scene is not None and should_skip is not None and should_skip(scene) in _DROP
    sampler.should_abort = gone if should_stop or should_skip else None


def _skipping(scenes: Iterable[Scene], should_skip, log: Logger, counts: dict, sleep=None):
    """The scenes in order, minus the ones `should_skip(scene)` calls "skip"
    (rejected while the ingest ran). "wait" (rejected seconds ago — still
    undoable) moves a scene to the end, to be asked again."""
    import time as _time
    from collections import deque

    sleep = sleep or _time.sleep
    if should_skip is None:
        yield from scenes
        return
    later: deque = deque()

    def _drop(sc, v):
        counts["skipped_rejected"] = counts.get("skipped_rejected", 0) + 1
        log(f"  - scene {sc.id} skipped: {_DROP[v]}")

    for sc in scenes:
        v = should_skip(sc)
        if v in _DROP:
            _drop(sc, v)
        elif v == "wait":
            later.append(sc)
        else:
            yield sc
    asked = 0
    while later:
        sc = later.popleft()
        v = should_skip(sc)
        if v in _DROP:
            _drop(sc, v)
        elif v == "wait" and asked < 20:          # the undo window is a few seconds
            later.append(sc)
            asked += 1
            sleep(0.5)
        else:
            yield sc


def _vr_meta(sampler, scene) -> dict:
    """A VR file sampled sparser than the library says so (it's still recorded at
    the library's signature, so it counts as done)."""
    f = getattr(sampler, "_interval_for", None)
    try:
        iv = f(scene.path) if f and scene.path else None
    except Exception:  # noqa: BLE001
        iv = None
    return {"vr_interval": iv} if iv and iv != getattr(sampler, "interval", iv) else {}


def embed_library(
    scenes: Iterable[Scene],
    sampler: FrameSampler,
    embedder: Embedder,
    cache: EmbeddingCache,
    *,
    batch_size: int = 64,
    total: int | None = None,
    workers: int = 1,
    log: Logger = print,
    failure_log=None,
    should_stop: Callable[[], bool] | None = None,
    should_skip: Callable[[Scene], str | None] | None = None,
    on_scene: Callable[[str, Scene], None] | None = None,
) -> dict:
    """Embed every scene not already cached. Resumable + idempotent.
    `on_scene("start" | "end", scene)` tells the caller which scenes are being
    decoded right now (progress only counts finished ones).

    Frames are embedded in rolling batches as they stream off ffmpeg, so at
    most `batch_size` decoded frames are held in memory — not the whole scene.
    Cache hits are only honoured when built with the same sampling settings
    (interval, or keyframe mode); a config change re-embeds instead of
    silently serving stale samples. Pass `total` for progress/ETA in the log.

    `workers` > 1 decodes that many scenes concurrently (raw path only) while
    the main thread embeds — sparse sampling is seek/I-O-latency-bound, so
    parallel decode is a near-linear speedup until the disks saturate.
    """
    import time as _time

    signature = getattr(sampler, "interval_signature", sampler.interval)
    if hasattr(sampler, "on_fallback") and sampler.on_fallback is None:
        sampler.on_fallback = lambda path, why: log(
            f"  ~ seeking failed in {path} ({why}) — decoding it start to finish instead")
    # raw path: numpy frames straight to the GPU — no JPEG/PIL round-trip.
    # Samplers advertise it via wants_raw (sparse mode is always raw).
    use_raw = getattr(sampler, "wants_raw", None)
    if use_raw is None:  # older/stub samplers: infer from attrs
        use_raw = (
            getattr(sampler, "pipeline", "jpeg") == "raw"
            and getattr(sampler, "mode", "interval") == "interval"
        )

    pipeline_name = "raw" if use_raw else "jpeg"

    def _record_failure(scene: Scene, key: str, exc) -> None:
        if failure_log is not None:
            failure_log.record(
                key, scene.id, scene.path,
                error=str(exc),
                mode=getattr(sampler, "mode", "interval"),
                hwaccel=getattr(sampler, "hwaccel", ""),
                pipeline=pipeline_name,
                model=embedder.name,
            )

    if hasattr(sampler, "decode_threads") and not sampler.decode_threads:
        from .sampling import decode_threads_for

        # all parallel decodes together take about half the cores: Stash and the
        # web server keep the rest, so grading stays quick while this runs
        sampler.decode_threads = decode_threads_for(workers)
    skips: dict = {}
    scenes = _skipping(scenes, should_skip, log, skips)
    decoding: dict = {}
    _abort_when(sampler, should_stop, should_skip, decoding)
    if workers > 1 and use_raw:
        out = _embed_library_parallel(
            scenes, sampler, embedder, cache,
            signature=signature, batch_size=batch_size, total=total,
            workers=workers, log=log, failure_log=failure_log,
            should_stop=should_stop, should_skip=should_skip, skips=skips, on_scene=on_scene, decoding=decoding,
        )
        out["skipped_rejected"] = skips.get("skipped_rejected", 0)
        return out

    stats = {"embedded": 0, "skipped": 0, "failed": 0, "frames": 0}
    embed_seconds = 0.0
    processed = 0
    for scene in scenes:
        if should_stop and should_stop():
            log("  ⏹ stop requested — halting after "
                f"{stats['embedded']} embedded")
            break
        processed += 1
        key = scene_key(scene)
        if cache.has(key, embedder.name, interval=signature):
            stats["skipped"] += 1
            continue
        if not scene.path:
            log(f"  ! scene {scene.id} has no file; skipping")
            stats["failed"] += 1
            continue
        started = _time.monotonic()
        decoding[scene.path] = scene
        _note(on_scene, "start", scene)
        try:
            times: list[float] = []
            batch: list = []
            chunks: list[np.ndarray] = []
            if use_raw:
                frame_iter = sampler.iter_frames_raw(
                    scene.path,
                    resize_short=embedder.raw_resize,
                    crop=embedder.raw_crop,
                )
                embed_batch = lambda b: embedder.embed_array(np.stack(b))  # noqa: E731
            else:
                frame_iter = sampler.iter_frames(scene.path)
                embed_batch = embedder.embed_images
            stopped = False
            for ts, img in frame_iter:
                times.append(ts)
                batch.append(img)
                if len(batch) >= batch_size:
                    if should_stop and should_stop():     # paused mid-scene: leave it for next time
                        stopped = True
                        break
                    chunks.append(embed_batch(batch))
                    batch = []
            if stopped:
                close = getattr(frame_iter, "close", None)
                if close:
                    close()
                log(f"  ⏹ stop requested — scene {scene.id} left for next time")
                break
            if batch:
                chunks.append(embed_batch(batch))
            vecs = (
                np.concatenate(chunks, axis=0)
                if chunks
                else np.zeros((0, embedder.dim), dtype=np.float32)
            )
            cache.save(
                key,
                embedder.name,
                np.asarray(times, dtype=np.float32),
                vecs,
                meta={
                    "scene_id": scene.id,
                    "path": scene.path,
                    "interval": signature,
                    "mode": getattr(sampler, "mode", "interval"),
                    "pipeline": "raw" if use_raw else "jpeg",
                    "model": embedder.name,
                    "dim": embedder.dim,
                    "n_frames": len(times),
                    **_vr_meta(sampler, scene),
                },
            )
            dt = _time.monotonic() - started
            embed_seconds += dt
            stats["embedded"] += 1
            stats["frames"] += len(times)
            if failure_log is not None:
                failure_log.resolve(key)  # a prior casualty that now succeeds
            progress = f"[{processed}/{total}] " if total else ""
            eta = ""
            if total and stats["embedded"]:
                rate = embed_seconds / stats["embedded"]
                eta = f", eta ~{rate * (total - processed) / 3600:.1f}h"
            log(
                f"  + {progress}scene {scene.id}: {len(times)} frames "
                f"in {dt:.1f}s{eta}"
            )
        except SamplerAborted:
            if should_stop and should_stop():
                log(f"  ⏹ stop requested — scene {scene.id} left for next time")
                break
            v = should_skip(scene) if should_skip else None
            skips["skipped_rejected"] = skips.get("skipped_rejected", 0) + 1
            log(f"  - scene {scene.id} skipped: {_DROP.get(v, 'rejected')}")
        except Exception as exc:  # keep the batch going; log the casualty
            log(f"  ! scene {scene.id} failed: {exc}")
            stats["failed"] += 1
            _record_failure(scene, key, exc)
        finally:
            decoding.pop(scene.path, None)
            _note(on_scene, "end", scene)
    if stats["embedded"]:
        stats["seconds_per_scene"] = round(embed_seconds / stats["embedded"], 2)
    stats["skipped_rejected"] = skips.get("skipped_rejected", 0)
    return stats


def _note(on_scene, what: str, scene) -> None:
    """Tell the caller a scene's decode started / ended — never in the way."""
    if on_scene is None:
        return
    try:
        on_scene(what, scene)
    except Exception:  # noqa: BLE001
        pass


def _embed_library_parallel(
    scenes: Iterable[Scene],
    sampler: FrameSampler,
    embedder: Embedder,
    cache: EmbeddingCache,
    *,
    signature: float,
    batch_size: int,
    total: int | None,
    workers: int,
    log: Logger,
    failure_log=None,
    should_stop: Callable[[], bool] | None = None,
    should_skip: Callable[[Scene], str | None] | None = None,
    skips: dict | None = None,
    on_scene: Callable[[str, Scene], None] | None = None,
    decoding: dict | None = None,
) -> dict:
    """Raw-path embed with `workers` scenes decoding concurrently.

    Worker threads run the (I/O-latency-bound) seek+decode; the main thread
    owns the GPU: it embeds and caches each finished scene. In-flight decode
    is bounded to 2x workers so memory stays modest (a sparse scene's frames
    are only tens of MB).
    """
    import time as _time
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    stats = {"embedded": 0, "skipped": 0, "failed": 0, "frames": 0}
    started_all = _time.monotonic()
    processed = 0

    def _stopping() -> bool:
        return bool(should_stop and should_stop())

    def _decode(scene: Scene):
        if decoding is not None:
            decoding[scene.path] = scene
        _note(on_scene, "start", scene)
        try:
            return _decode_frames(scene)
        except SamplerAborted:
            return None                                   # stopped, or not wanted: `_finish` says which
        finally:
            if decoding is not None:
                decoding.pop(scene.path, None)
            _note(on_scene, "end", scene)

    def _decode_frames(scene: Scene):
        times: list[float] = []
        frames: list[np.ndarray] = []
        it = sampler.iter_frames_raw(
            scene.path, resize_short=embedder.raw_resize, crop=embedder.raw_crop
        )
        for ts, arr in it:
            times.append(ts)
            frames.append(arr)
            if len(frames) % 32 == 0 and _stopping():   # paused: drop this scene, now
                close = getattr(it, "close", None)
                if close:
                    close()
                return None
        stacked = (
            np.stack(frames)
            if frames
            else np.zeros(
                (0, embedder.raw_crop, embedder.raw_crop, 3), dtype=np.uint8
            )
        )
        return np.asarray(times, dtype=np.float32), stacked

    def _rejected(scene: Scene) -> bool:
        """You rejected it while it was being decoded (asked before the wait for that, and after)."""
        v = should_skip(scene) if should_skip is not None else None
        if v not in _DROP:
            return False
        if skips is not None:
            skips["skipped_rejected"] = skips.get("skipped_rejected", 0) + 1
        log(f"  - scene {scene.id} skipped: {_DROP[v]}")
        return True

    def _finish(entry) -> None:
        nonlocal processed
        scene, key, future = entry
        processed += 1
        if _rejected(scene):
            future.cancel()
            return
        if _stopping():                                   # paused: in-flight scenes wait for next time
            future.cancel()
            return
        try:
            got = future.result()
            if _stopping() or _rejected(scene) or got is None:
                return
            times, frames = got
            chunks = []
            for i in range(0, len(frames), batch_size):
                if _stopping():                           # not cached: done again next run
                    return
                chunks.append(embedder.embed_array(frames[i : i + batch_size]))
            vecs = (
                np.concatenate(chunks, axis=0)
                if chunks
                else np.zeros((0, embedder.dim), dtype=np.float32)
            )
            cache.save(
                key,
                embedder.name,
                times,
                vecs,
                meta={
                    "scene_id": scene.id,
                    "path": scene.path,
                    "interval": signature,
                    "mode": getattr(sampler, "mode", "interval"),
                    "pipeline": "raw",
                    "model": embedder.name,
                    "dim": embedder.dim,
                    "n_frames": len(times),
                    **_vr_meta(sampler, scene),
                },
            )
            stats["embedded"] += 1
            stats["frames"] += len(times)
            if failure_log is not None:
                failure_log.resolve(key)
            elapsed = _time.monotonic() - started_all
            rate = elapsed / stats["embedded"]
            progress = f"[{processed}/{total}] " if total else ""
            eta = (
                f", eta ~{rate * (total - processed) / 3600:.1f}h" if total else ""
            )
            log(
                f"  + {progress}scene {scene.id}: {len(times)} frames "
                f"({rate:.1f}s/scene overall{eta})"
            )
        except Exception as exc:
            log(f"  ! scene {scene.id} failed: {exc}")
            stats["failed"] += 1
            if failure_log is not None:
                failure_log.record(
                    key, scene.id, scene.path,
                    error=str(exc),
                    mode=getattr(sampler, "mode", "interval"),
                    hwaccel=getattr(sampler, "hwaccel", ""),
                    pipeline="raw",
                    model=embedder.name,
                )

    inflight: deque = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for scene in scenes:
            if should_stop and should_stop():
                log(f"  ⏹ stop requested — halting after {stats['embedded']} embedded")
                break
            key = scene_key(scene)
            if cache.has(key, embedder.name, interval=signature):
                processed += 1
                stats["skipped"] += 1
                continue
            if not scene.path:
                processed += 1
                log(f"  ! scene {scene.id} has no file; skipping")
                stats["failed"] += 1
                continue
            inflight.append((scene, key, pool.submit(_decode, scene)))
            if len(inflight) >= workers * 2:  # bound decoded-but-unembedded RAM
                _finish(inflight.popleft())
        while inflight:
            _finish(inflight.popleft())

    if stats["embedded"]:
        elapsed = _time.monotonic() - started_all
        stats["seconds_per_scene"] = round(elapsed / stats["embedded"], 2)
    return stats


def sync_cache(
    scenes: Iterable[Scene],
    cache: EmbeddingCache,
    model_name: str,
    *,
    prune: bool = False,
    log: Logger = print,
    moved_out: dict | None = None,
) -> dict:
    """Reconcile one model's cache against the current Stash library.

    The cache is keyed by a stable file fingerprint (oshash), so a scene that
    MOVES between folders keeps its key — only the stored ``path``/``scene_id``
    go stale. This refreshes those in place (no re-embedding). A scene that was
    DELETED from Stash no longer appears in `scenes`; its cache entry is an
    orphan and, when ``prune`` is set, its ``.npz`` is removed.

    `scenes` must be the set the cache should be reconciled against — pass the
    WHOLE library (unscoped) so a scene that merely moved out of the embed
    scope isn't mistaken for a deletion. Returns counts; when ``prune`` is
    False the orphans are only reported (a dry run for the destructive half).
    `moved_out`, when given, collects {key: (new path, scene id, id_changed)}
    so a caller can patch an in-memory index instead of rebuilding it.
    """
    current: dict[str, Scene] = {}
    for scene in scenes:
        current[scene_key(scene)] = scene

    stats = {"cached": 0, "moved": 0, "orphaned": 0, "pruned": 0}
    if model_name.endswith("@performers"):
        return stats                    # keyed by performer, not by scene: nothing here is an orphan
    for key in cache.keys(model_name):
        try:
            meta = cache.peek_meta(key, model_name)     # the vectors only when an entry has to be rewritten
        except Exception:
            continue  # unreadable entry: leave it for a human
        stats["cached"] += 1
        scene = current.get(key)
        if scene is None:
            stats["orphaned"] += 1
            if prune:
                cache.delete(key, model_name)
                stats["pruned"] += 1
                log(f"  - pruned {key} ({meta.get('path') or 'unknown path'})")
            else:
                log(f"  ? orphan {key} ({meta.get('path') or 'unknown path'})")
            continue
        new_path = scene.path or meta.get("path")
        path_changed = new_path and new_path != meta.get("path")
        id_changed = str(scene.id) != str(meta.get("scene_id"))
        if path_changed or id_changed:
            meta["path"] = new_path
            meta["scene_id"] = scene.id
            try:
                times, vecs, _ = cache.load(key, model_name)
            except Exception:
                continue
            cache.save(key, model_name, times, vecs, meta=meta)
            stats["moved"] += 1
            if moved_out is not None:
                moved_out[key] = (new_path, scene.id, id_changed)
            if path_changed:
                log(f"  ~ moved {key}: -> {new_path}")
    return stats


def load_references(embedder: Embedder, references_dir: str | Path) -> np.ndarray:
    """Embed the top-level images in a directory into reference vectors
    (m, dim). Subfolders are other profiles' references and are ignored —
    resolve the right folder first with `resolve_references_dir`."""
    from PIL import Image as PILImage  # lazy

    files = reference_files(references_dir)
    if not files:
        raise FileNotFoundError(f"no reference images found in {references_dir}")
    images = [PILImage.open(p).convert("RGB") for p in files]
    return embedder.embed_images(images)


def score_scene(
    times: np.ndarray,
    vecs: np.ndarray,
    score_frames: ScoreFn,
    scoring,
) -> list[Segment]:
    """Pure scoring for one scene's cached embeddings (no I/O).

    `score_frames` is the Tier-agnostic scorer: similarity closure or a trained
    classifier's predict_proba.
    """
    scores = normalize_scores(score_frames(vecs), getattr(scoring, "normalize", "none"))
    scores = smooth(scores, scoring.smooth_window)
    return extract_segments(
        scores,
        times,
        high=scoring.high,
        low=scoring.low,
        min_duration=scoring.min_duration,
        merge_gap=scoring.merge_gap,
        max_duration=scoring.max_duration or None,
        pad=scoring.pad,
    )


def score_library(
    scenes: Iterable[Scene],
    cache: EmbeddingCache,
    embedder_name: str,
    score_frames: ScoreFn,
    scoring,
    *,
    client=None,
    tag_name: str = "apex",
    write: bool = False,
    log: Logger = print,
    should_stop: Callable[[], bool] | None = None,
) -> dict:
    """Score cached scenes into segments; optionally write Stash markers.

    write=False is a dry run: it logs the segments it *would* create, perfect
    for tuning thresholds before touching Stash.

    Writes are idempotent: a segment that overlaps an existing marker carrying
    the same tag is skipped, so re-running `--write` after a threshold tweak
    adds new finds instead of duplicating everything.
    """
    stats = {"scenes": 0, "segments": 0, "skipped": 0, "existing": 0}
    tag = None
    if write:
        if client is None:
            raise ValueError("write=True requires a client")
        tag = client.find_or_create_tag(tag_name)

    def _already_marked(scene: Scene, start: float, end: float) -> bool:
        for m in scene.markers:
            if m.primary_tag is None or m.primary_tag.name != tag_name:
                continue
            m_end = m.end_seconds if m.end_seconds is not None else m.seconds
            if start <= m_end and end >= m.seconds:
                return True
        return False

    for scene in scenes:
        if should_stop and should_stop():
            log("  ⏹ stop requested — halting scoring")
            break
        key = scene_key(scene)
        if not cache.has(key, embedder_name):
            stats["skipped"] += 1
            continue
        times, vecs, _ = cache.load(key, embedder_name)
        segs = score_scene(times, vecs, score_frames, scoring)
        stats["scenes"] += 1
        stats["segments"] += len(segs)
        for s in segs:
            if write:
                if _already_marked(scene, s.start, s.end):
                    stats["existing"] += 1
                    continue
                client.create_scene_marker(
                    scene_id=scene.id,
                    seconds=s.start,
                    primary_tag_id=tag.id,
                    # peak score rides in the title: visible in Stash, and the
                    # playlist parses it back to weight the megaboard picker
                    title=f"{tag_name} {s.peak_score:.3f}",
                    end_seconds=s.end,
                )
            else:
                log(
                    f"  ~ scene {scene.id}: {s.start:7.1f}-{s.end:7.1f}s "
                    f"peak={s.peak_score:.3f}"
                )
    return stats


# --- Tier 2: training-set assembly + candidate gathering --------------------


@dataclass
class Candidate:
    """A frame to be labeled: where it is + the current model's score for it."""

    key: str
    scene_id: str | None
    path: str | None
    time: float
    score: float


def build_training_set(
    label_store, cache: EmbeddingCache, model_name: str, profile: str,
    with_recency: bool = False,
):
    """Assemble (X, y) from labels: each label's nearest cached frame vector.

    Loads each scene's cache once. Skips labels whose scene isn't cached. With
    `with_recency`, also returns a per-row `ts` (when each rating was made), so
    training can weight recent ratings more heavily.
    """
    by_key: dict[str, list] = defaultdict(list)
    for lab in label_store.for_profile(profile):
        by_key[lab.key].append(lab)

    rows, ys, tss = [], [], []
    for key, labs in by_key.items():
        if not cache.has(key, model_name):
            continue
        times, vecs, _ = cache.load(key, model_name)
        if len(times) == 0:
            continue
        for lab in labs:
            idx = int(np.argmin(np.abs(times - lab.time)))
            rows.append(vecs[idx].copy())  # a view would pin the whole scene
            ys.append(lab.label)
            tss.append(getattr(lab, "ts", 0.0) or 0.0)
    if not rows:
        empty = (np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=int))
        return (*empty, np.zeros((0,), dtype=np.float64)) if with_recency else empty
    X = np.asarray(rows, dtype=np.float32)
    y = np.asarray(ys, dtype=int)
    if with_recency:
        return X, y, np.asarray(tss, dtype=np.float64)
    return X, y


def sample_background_negatives(
    cache: EmbeddingCache, model_name: str, n: int,
    exclude_keys: set | None = None, seed: int = 0,
) -> np.ndarray:
    """Random library-moment vectors to use as *implicit negatives*.

    A taste set built from your likes + saves is almost all positives, so a
    binary classifier has nothing to contrast against and calls everything
    in-taste. In a large library the overwhelming majority of moments are NOT
    your specific peaks, so a random background sample is a good stand-in for
    "not your taste" (positive-unlabeled learning). Scenes you labeled positive
    are excluded so your own peaks aren't sampled as negatives. Returns an
    (m, dim) unit-float32 matrix, m ≤ n (fewer only if the cache is small)."""
    if n <= 0:
        return np.zeros((0, 0), dtype=np.float32)
    exclude_keys = exclude_keys or set()
    keys = [k for k in cache.keys(model_name) if k not in exclude_keys]
    if not keys:
        return np.zeros((0, 0), dtype=np.float32)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n_keys = min(len(keys), n)
    per = max(1, -(-n // n_keys))  # ceil(n / n_keys): a few frames per scene if needed
    picked: list[np.ndarray] = []
    got = 0
    for k in keys[:n_keys]:
        try:
            _times, vecs, _meta = cache.load(k, model_name)
        except Exception:  # noqa: BLE001 — skip an unreadable scene
            continue
        if len(vecs) == 0:
            continue
        take = int(min(per, len(vecs)))
        sel = rng.choice(len(vecs), size=take, replace=False)
        picked.append(np.asarray(vecs[sel], dtype=np.float32))
        got += take
        if got >= n:
            break
    if not picked:
        return np.zeros((0, 0), dtype=np.float32)
    return np.vstack(picked)[:n].astype(np.float32)


def recency_weights(ts: np.ndarray, halflife_days: float) -> np.ndarray | None:
    """Per-sample weights that decay with age: a rating `halflife_days` old
    counts half as much as a fresh one, so the model tracks your *current*
    taste instead of averaging your whole history. Ratings with an unknown
    time (ts=0, pre-dating the field) are treated as the oldest known rating,
    and a floor keeps old history from vanishing entirely. Returns None when
    recency is off or no timestamps exist (→ uniform weighting)."""
    ts = np.asarray(ts, dtype=np.float64)
    known = ts[ts > 0]
    if halflife_days <= 0 or known.size == 0:
        return None
    from time import time as _now

    now = max(float(known.max()), _now())
    eff = np.where(ts > 0, ts, float(known.min()))
    age_days = np.clip((now - eff) / 86400.0, 0.0, None)
    w = 0.5 ** (age_days / float(halflife_days))
    return np.maximum(w, 0.05)  # old history still counts a little


def gather_candidates(
    cache: EmbeddingCache,
    model_name: str,
    score_frames: ScoreFn,
    *,
    top_per_scene: int = 3,
    random_per_scene: int = 1,
    seed: int = 0,
    limit: int | None = None,
    exclude: set[tuple[str, float]] | None = None,
) -> list[Candidate]:
    """Propose frames to label: each scene's highest-scoring frames (active
    learning) plus a few random ones (for diverse negatives).

    The two pools survive `limit` *separately* — randoms are reserved their
    proportional share rather than being sorted to the bottom and truncated,
    otherwise the classifier never sees the diverse negatives it needs.
    `exclude` skips frames already labeled: {(key, round(time, 2)), ...}.
    The result is shuffled (deterministically by `seed`) so the rater isn't
    biased by a strictly descending score order.
    """
    rng = np.random.default_rng(seed)
    exclude = exclude or set()
    top_pool: list[Candidate] = []
    rand_pool: list[Candidate] = []
    for key in cache.keys(model_name):
        times, vecs, meta = cache.load(key, model_name)
        n = len(times)
        if n == 0:
            continue
        scores = score_frames(vecs)

        def _mk(idx: int) -> Candidate:
            return Candidate(
                key=key,
                scene_id=meta.get("scene_id"),
                path=meta.get("path"),
                time=float(times[idx]),
                score=float(scores[idx]),
            )

        def _fresh(idx: int) -> bool:
            return (key, round(float(times[idx]), 2)) not in exclude

        top_idx = [int(i) for i in np.argsort(scores)[::-1][:top_per_scene] if _fresh(i)]
        top_pool.extend(_mk(i) for i in top_idx)
        remaining = [i for i in range(n) if i not in set(top_idx) and _fresh(i)]
        if remaining and random_per_scene:
            pick = rng.choice(
                remaining, size=min(random_per_scene, len(remaining)), replace=False
            )
            rand_pool.extend(_mk(int(i)) for i in pick)

    if limit and len(top_pool) + len(rand_pool) > limit:
        # reserve randoms their configured share of the budget
        frac = random_per_scene / max(1, top_per_scene + random_per_scene)
        n_rand = min(len(rand_pool), max(1, round(limit * frac)))
        n_top = limit - n_rand
        top_pool.sort(key=lambda c: c.score, reverse=True)
        rng.shuffle(rand_pool)
        top_pool, rand_pool = top_pool[:n_top], rand_pool[:n_rand]

    cands = top_pool + rand_pool
    rng.shuffle(cands)
    return cands


# "auto" taste classifier switches to the non-linear MLP once there's enough
# data for it not to overfit; below this it stays on the robust logreg.
AUTO_MLP_MIN_SAMPLES = 200
# a 👍 at a moment you also SAVED counts this many times a plain 👍
SAVED_BOOST = 2.0
# ±frames of temporal context tried by `context="auto"`
AUTO_CONTEXT = 2
# background ("not my taste") frames are capped: past a few thousand they add
# read time and fit time, not accuracy
MAX_BACKGROUND = 6000
# at most this many whole scenes are held for the jump-to-peak benchmark
# (each is its full frame matrix — unbounded, a big taste set exhausted RAM)
MAX_PEAK_SCENES = 120


@dataclass
class WeakLabel:
    """A training row Peaks inferred rather than you rating a frame directly:
    a ⭐ marker the label store never saw, a top moment of a scene you graded
    Légendaire, a random moment of a scene you rejected. `evaluate` marks
    rows trusted enough to score the model against (markers are; guesses aren't)."""
    key: str
    time: float
    label: int
    weight: float
    source: str
    evaluate: bool = False


def sample_background_frames(
    cache: EmbeddingCache, model_name: str, n: int,
    exclude_keys: set | None = None, seed: int = 0, per_scene: int = 4,
) -> list[tuple[str, int]]:
    """(key, frame index) of `n` random library moments, `per_scene` from each
    of ~n/per_scene random scenes, never from `exclude_keys` — the implicit-
    negative sample (see `sample_background_negatives`). Only each scene's
    small `times` array is read here; its vectors are loaded once, later."""
    if n <= 0:
        return []
    exclude_keys = exclude_keys or set()
    keys = [k for k in cache.keys(model_name) if k not in exclude_keys]
    if not keys:
        return []
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    # a few frames per scene saves reads on big samples, but a small sample
    # should still span ≥50 scenes (variety matters more than reads there)
    per = max(1, min(per_scene, n // 50), -(-n // len(keys)))
    out: list[tuple[str, int]] = []
    for k in keys:
        try:
            count = cache.peek_count(k, model_name)
        except Exception:  # noqa: BLE001 — skip an unreadable scene
            continue
        if count == 0:
            continue
        for i in rng.choice(count, size=int(min(per, count)), replace=False):
            out.append((k, int(i)))
        if len(out) >= n:
            break
    return out[:n]


def _context_row(vecs: np.ndarray, i: int, w: int) -> np.ndarray:
    """One frame's context features (see classifier.with_context) without
    building them for the whole scene."""
    v = np.asarray(vecs[i], dtype=np.float32)
    if w <= 0:
        return v.copy()
    lo, hi = max(0, i - w), min(len(vecs), i + w + 1)
    return np.concatenate([v, np.asarray(vecs[lo:hi], dtype=np.float32).mean(axis=0)])


def _spy_filter(X, y, w, bg, seed: int = 0, cap: float = 0.3) -> np.ndarray:
    """Positive-unlabeled cleanup: some "background" frames are really your
    taste (the library is full of it). Hide ~15% of the positives among the
    background as spies, fit a quick model, and drop background frames that
    score like the spies do. Returns a keep-mask (never drops > `cap` of bg)."""
    from sklearn.linear_model import LogisticRegression

    keep = np.ones(y.shape[0], dtype=bool)
    pos = np.where((y == 1) & ~bg)[0]
    bgi = np.where(bg)[0]
    if pos.size < 10 or bgi.size < 10:
        return keep
    rng = np.random.default_rng(seed)
    spies = rng.choice(pos, size=max(2, int(round(0.15 * pos.size))), replace=False)
    yt = y.copy()
    yt[spies] = 0
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X, yt, sample_weight=w)
    s = clf.predict_proba(X)[:, list(clf.classes_).index(1)]
    thr = float(np.percentile(s[spies], 10))
    drop = bgi[s[bgi] >= thr]
    if drop.size > cap * bgi.size:
        drop = bgi[np.argsort(-s[bgi])[: int(cap * bgi.size)]]
    keep[drop] = False
    return keep


def train_profile(
    label_store, cache: EmbeddingCache, model_name: str, profile: str,
    kind: str = "logreg", recency_halflife_days: float = 0.0,
    background_ratio: float = 0.0, background_weight: float = 0.5,
    weak: list | None = None, exclude_bg_keys: set | None = None,
    pu_filter: bool = False, context: int | str = 0, evaluate: bool = True,
    seed: int = 0, progress=None, folds: int | None = None,
    boost: dict | None = None, boost_factor: float = SAVED_BOOST,
):
    """Build the training set and fit a TasteClassifier for `profile`.

    `progress(stage, fraction)` is called as it goes (for a job's progress bar).
    `evaluate=False` skips the benchmark entirely and fits `kind`/`context` as
    given — the quick retrain. `boost` ({key: [seconds]}) marks moments you
    *saved*: a 👍 within 2 s of one counts `boost_factor`× — a save is a
    stronger statement than a thumbs-up.

    Rows: your label-store ratings (recency-weighted by `recency_halflife_days`),
    plus any `weak` rows (WeakLabel), plus — with `background_ratio`>0 — random
    library moments as implicit negatives at `background_weight`. Without that
    contrast a likes-heavy taste set saturates ("everything is your taste").
    `exclude_bg_keys` keeps scenes known to be in-taste out of the background,
    and `pu_filter` drops background frames that look like your positives.

    Model choice: `kind` logreg | mlp | auto, `context` 0 | N | "auto" (±frames
    of temporal context). With several candidates each is scored by the
    held-out, scene-grouped benchmark (`taste_eval`) and the best wins; a more
    complex candidate must beat a simpler one by a margin. Stats carry the
    benchmark (`holdout`: auc, p_at_50, peak_hit) and where the rows came from."""
    from .classifier import TasteClassifier, with_context
    from .taste_eval import better, grouped_oof

    # --- rows: (key, time|None, frame idx|None, label, weight, source, eval) --
    rows: list[list] = []
    labs = list(label_store.for_profile(profile))
    rec = recency_weights(np.array([getattr(lab, "ts", 0.0) or 0.0 for lab in labs]),
                          recency_halflife_days) if labs else None
    for i, lab in enumerate(labs):
        src = getattr(lab, "source", "explicit") or "explicit"
        wt = float(getattr(lab, "weight", 1.0) or 1.0) * (float(rec[i]) if rec is not None else 1.0)
        if boost and int(lab.label) == 1 and any(abs(float(lab.time) - x) < 2.0 for x in boost.get(lab.key, ())):
            wt *= boost_factor
        rows.append([lab.key, float(lab.time), None, int(lab.label), wt, src, src == "explicit"])
    for wl in weak or []:
        rows.append([wl.key, float(wl.time), None, int(wl.label), float(wl.weight), wl.source,
                     bool(wl.evaluate)])

    n_pos = sum(1 for r in rows if r[3] == 1)
    n_neg = sum(1 for r in rows if r[3] == 0)
    if background_ratio > 0 and n_pos:
        pos_keys = {r[0] for r in rows if r[3] == 1} | set(exclude_bg_keys or ())
        want = min(MAX_BACKGROUND, max(0, int(round(background_ratio * n_pos)) - n_neg))
        if pu_filter:
            want = int(want * 1.4)   # the spy filter will drop some
        for k, fi in sample_background_frames(cache, model_name, want, exclude_keys=pos_keys, seed=seed):
            rows.append([k, None, fi, 0, float(background_weight), "background", False])

    # --- features: load each scene once, raw + context variants ---------------
    if kind == "auto":
        kinds = ["logreg"]
    else:
        kinds = [kind]
    if context == "auto":
        contexts = [0, AUTO_CONTEXT]
    else:
        contexts = [int(context or 0)]
    by_key: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_key[r[0]].append(i)
    feats = {c: [None] * len(rows) for c in contexts}
    keep_row = np.ones(len(rows), dtype=bool)
    pos_times: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r[3] == 1 and r[6] and r[1] is not None:
            pos_times[r[0]].append(r[1])
    # the jump-to-peak benchmark scores whole scenes — keep a bounded sample of
    # them (raw, half precision) and build features per fold, never all at once
    say = progress or (lambda stage, frac: None)
    here = getattr(cache, "here", cache.has)          # (a few kept frames of a deleted scene aren't a scene)
    peak_keys = [k for k in sorted(pos_times) if here(k, model_name)] if evaluate else []
    if len(peak_keys) > MAX_PEAK_SCENES:
        pick = np.random.default_rng(seed).choice(len(peak_keys), MAX_PEAK_SCENES, replace=False)
        peak_keys = [peak_keys[i] for i in sorted(pick)]
    peak_keys = set(peak_keys)
    scenes: dict = {}
    n_keys = max(1, len(by_key))
    for done, (key, ids) in enumerate(by_key.items()):
        if done % 50 == 0:
            say(f"Reading embeddings · {done:,} / {n_keys:,} scenes", 0.4 * done / n_keys)
        if not cache.has(key, model_name):
            keep_row[ids] = False
            continue
        times, vecs, _ = cache.load(key, model_name)
        if len(times) == 0:
            keep_row[ids] = False
            continue
        for i in ids:
            r = rows[i]
            fi = r[2] if r[2] is not None else int(np.argmin(np.abs(times - r[1])))
            for c in contexts:
                # its own copy: a view would pin the scene's whole matrix in RAM
                feats[c][i] = _context_row(vecs, fi, c)
        if key in peak_keys:
            scenes[key] = (np.asarray(times), np.asarray(vecs, dtype=np.float16), pos_times[key])
        del vecs
    rows = [r for i, r in enumerate(rows) if keep_row[i]]
    if not rows:
        raise ValueError("need both positive (1) and negative (0) labels to train; got none")
    for c in contexts:
        feats[c] = np.asarray([f for i, f in enumerate(feats[c]) if keep_row[i]], dtype=np.float32)
    y = np.asarray([r[3] for r in rows], dtype=int)
    w = np.asarray([r[4] for r in rows], dtype=np.float64)
    groups = np.asarray([r[0] for r in rows])
    bg = np.asarray([r[5] == "background" for r in rows])
    ev = np.asarray([bool(r[6]) for r in rows])

    pu_dropped = 0
    if pu_filter and bg.any():
        keep = _spy_filter(feats[contexts[0]], y, w, bg, seed=seed)
        pu_dropped = int((~keep).sum())
        if pu_dropped:
            y, w, groups, bg, ev = y[keep], w[keep], groups[keep], bg[keep], ev[keep]
            rows = [r for r, k in zip(rows, keep) if k]
            for c in contexts:
                feats[c] = feats[c][keep]
    if kind == "auto" and y.shape[0] >= AUTO_MLP_MIN_SAMPLES:
        kinds.append("mlp")

    # --- pick the candidate the benchmark likes best --------------------------
    def _fitter(k: str, c: int):
        def fit(Xa, ya, wa):
            m = TasteClassifier(kind=k, model_name=model_name, profile=profile, context=c)
            m.train(Xa, ya, sample_weight=wa)
            return m.predict_proba
        return fit

    def _featurizer(c: int):
        def f(raw):
            v = np.asarray(raw, dtype=np.float32)
            return with_context(v, c) if c else v
        return f

    candidates = [(k, c) for c in contexts for k in kinds]  # simplest first
    results: list[dict] = []
    best, best_res = candidates[0], None
    if folds is None:   # big sets: fewer, larger folds are just as telling and far cheaper
        folds = 5 if y.shape[0] < 2000 else 3
    if evaluate:
        for n_done, (k, c) in enumerate(candidates):
            label = f"{'non-linear' if k == 'mlp' else 'linear'} model" + (f", ±{c} frames" if c else "")
            span = 0.55 / len(candidates)

            def on_fold(i, n, label=label, n_done=n_done, span=span):
                say(f"Measuring {n_done + 1} of {len(candidates)}: {label} · test {i + 1}/{n}",
                    0.4 + span * (n_done + i / max(1, n)))
            say(f"Measuring {n_done + 1} of {len(candidates)}: {label}", 0.4 + span * n_done)
            try:
                res = grouped_oof(_fitter(k, c), feats[c], y, w, groups, ev, bg,
                                  scenes=scenes, featurize=_featurizer(c), folds=folds, seed=seed,
                                  on_fold=on_fold)
            except ValueError:
                res = None
            results.append({"kind": k, "context": c, **(res or {})})
            if res is not None and (best_res is None or better(res, best_res)):
                best, best_res = (k, c), res
    resolved, ctx = best

    say("Fitting the final model", 0.96)
    clf = TasteClassifier(kind=resolved, model_name=model_name, profile=profile, context=ctx)
    clf.train(feats[ctx], y, sample_weight=w)
    srcs: dict[str, int] = defaultdict(int)
    for r in rows:
        srcs[r[5]] += 1
    stats = {
        "samples": int(y.shape[0]), "positives": int((y == 1).sum()),
        "negatives": int((y == 0).sum()), "background": int(bg.sum()),
        "kind": resolved, "context": ctx, "recency": rec is not None,
        "sources": dict(srcs), "pu_dropped": pu_dropped,
    }
    if best_res is not None:
        stats["holdout"] = best_res
        stats["cv_auc"] = best_res.get("auc")
        stats["cv_folds"] = best_res.get("folds")
    else:
        # too few distinct scenes to hold any out: fall back to plain row-level
        # CV (optimistic — neighbouring frames leak — but better than nothing)
        folds = min(5, int((y == 1).sum()), int((y == 0).sum()))
        if folds >= 2 and resolved == "logreg":
            from sklearn.model_selection import cross_val_score

            scores = cross_val_score(clf._new_estimator(), feats[ctx], y, cv=folds, scoring="roc_auc")
            stats["cv_auc"] = round(float(scores.mean()), 3)
            stats["cv_folds"] = folds
    if len(results) > 1:
        stats["candidates"] = results
    return clf, stats
