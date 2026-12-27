"""Frame sampling.

Three modes:

  "sparse"    — THE FAST PATH for long videos: seek to each sample time and
                decode exactly one keyframe (PyAV, in-process). Cost scales
                with the number of SAMPLES, not the video's duration — unlike
                every other mode, which must decode/discard the whole file.
                Timestamps are the decoded keyframe's exact pts, so samples
                snap to keyframes (typically within a couple of seconds of the
                grid). Requires the `av` package (bundled ffmpeg libs).

  "interval"  — one frame every `interval_seconds`, streamed out of ffmpeg
                over a pipe through a bounded queue. Decodes the ENTIRE video
                to keep a fraction of it — fine for short clips, brutal for
                hour-long files. Frame i comes from source time ~i*interval.

  "keyframes" — decode only keyframes (`-skip_frame nokey`): far less decode
                than interval, but still reads/parses the whole file and
                yields every keyframe (dense-GOP files gain little).

Optional `hwaccel` ("cuda"/"auto") offloads interval-mode decode to the GPU
(NVDEC). Sparse mode doesn't need it: it decodes ~one I-frame per sample.

The pure helpers (`plan_timestamps`, `iter_jpegs`, `iter_fixed_chunks`,
`parse_showinfo_times`) are unit-tested offline; sparse mode is tested against
real generated video (PyAV bundles codecs); the ffmpeg-binary paths need a
real box.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
from typing import IO, TYPE_CHECKING, Iterator

if TYPE_CHECKING:  # pragma: no cover
    from PIL.Image import Image

_JPEG_SOI = b"\xff\xd8"
_JPEG_EOI = b"\xff\xd9"


def plan_timestamps(
    duration: float, interval: float, *, offset: float = 0.0
) -> list[float]:
    """Expected sample timestamps for a clip: `offset, offset+interval, ...`.

    Matches how ffmpeg's `fps=1/interval` filter emits frames: the first output
    frame comes from the very start of the clip, then one per interval. Frame i
    therefore represents source time ~`i * interval` — timestamps must NOT be
    shifted, or every downstream marker/label lands offset from its frame.
    """
    if duration <= 0 or interval <= 0:
        return []
    times: list[float] = []
    t = offset
    while t < duration:
        times.append(round(t, 3))
        t += interval
    return times


def iter_jpegs(stream: IO[bytes], chunk_size: int = 65536) -> Iterator[bytes]:
    """Split a concatenated-MJPEG byte stream into individual JPEG blobs.

    Scans for SOI (FFD8) / EOI (FFD9) markers across chunk boundaries. Safe for
    ffmpeg mjpeg output: 0xFF bytes inside entropy-coded data are always
    followed by 0x00 stuffing, and there are no embedded EXIF thumbnails, so a
    raw FFD9 only ever terminates a frame.
    """
    buf = b""
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        buf += chunk
        while True:
            soi = buf.find(_JPEG_SOI)
            if soi < 0:
                buf = buf[-1:]  # keep a possible split FF
                break
            eoi = buf.find(_JPEG_EOI, soi + 2)
            if eoi < 0:
                buf = buf[soi:]  # incomplete frame; wait for more bytes
                break
            yield buf[soi : eoi + 2]
            buf = buf[eoi + 2 :]


def iter_fixed_chunks(stream: IO[bytes], chunk_size: int) -> Iterator[bytes]:
    """Yield exact `chunk_size` slices from a stream (rawvideo framing).

    Handles short reads; a trailing partial chunk (truncated stream) is
    dropped rather than yielded corrupt.
    """
    buf = bytearray()
    while True:
        data = stream.read(chunk_size - len(buf) if len(buf) < chunk_size else chunk_size)
        if not data:
            break
        buf.extend(data)
        while len(buf) >= chunk_size:
            yield bytes(buf[:chunk_size])
            del buf[:chunk_size]


_SHOWINFO_PTS = re.compile(r"pts_time:\s*([0-9]+(?:\.[0-9]+)?)")


def parse_showinfo_times(stderr_text: str) -> list[float]:
    """Extract per-frame pts_time values from ffmpeg showinfo stderr output."""
    return [round(float(m), 3) for m in _SHOWINFO_PTS.findall(stderr_text)]



GRAB_TIMEOUT = 30.0        # a single-frame decode (thumbnails, photos) — killed past this

# --- one decode at a time while you watch ------------------------------------------------
# Every decoder a job starts registers here (lower_priority). While a Peaks player is
# playing (set_watching), a job waits before starting another decoder if one is already
# running — the running ones finish normally (none is paused mid-file), so the jobs keep
# moving, one file at a time, and the disks are left mostly to the player.
_DEC = {"pids": set(), "pending": [], "until": 0.0, "cv": threading.Condition()}


def set_watching(until: float) -> None:
    with _DEC["cv"]:
        _DEC["until"] = until
        _DEC["cv"].notify_all()


def _watching() -> bool:
    import time

    return time.time() < _DEC["until"]


def _decoders_alive() -> int:
    import os

    alive = set()
    for pid in _DEC["pids"]:
        try:
            with open(f"/proc/{pid}/stat") as fh:
                if fh.read().split(") ", 1)[1][:1] != "Z":
                    alive.add(pid)
        except (OSError, IndexError):
            if not os.path.exists("/proc"):        # no /proc (not Linux): trust the set
                alive.add(pid)
    _DEC["pids"] = alive
    return len(alive)


def decoder_wait(max_wait: float = 1800.0, give_up=None) -> None:
    """Before starting a decoder: while you're watching, wait for the running one.
    `give_up()`: it isn't wanted any more, so don't."""
    import time

    if not _watching():
        return
    t0 = time.time()
    with _DEC["cv"]:
        while _watching() and time.time() - t0 < max_wait:
            if give_up is not None and give_up():
                return
            _DEC["pending"] = [t for t in _DEC["pending"] if time.time() - t < 15]
            if not _decoders_alive() and not _DEC["pending"]:
                break
            _DEC["cv"].wait(1.0)
        _DEC["pending"].append(time.time())       # ours: the next one waits for it to start and finish


def _registered(pid: int) -> None:
    with _DEC["cv"]:
        _DEC["pids"].add(pid)
        if _DEC["pending"]:
            _DEC["pending"].pop(0)


def background_priority() -> None:
    """preexec_fn for the decoders background jobs spawn (ingest, Hearing,
    Motion): low CPU priority and idle-class disk I/O, so the web server —
    and you switching pages — always comes first. Best-effort, never raises."""
    import os
    import platform

    try:
        os.nice(10)
    except OSError:
        pass
    nr = {"x86_64": 251, "aarch64": 30, "arm64": 30}.get(platform.machine())
    if nr:
        try:
            import ctypes

            # ioprio_set(IOPRIO_WHO_PROCESS, self, IOPRIO_CLASS_IDLE << 13)
            ctypes.CDLL(None, use_errno=True).syscall(nr, 1, 0, 3 << 13)
        except Exception:  # noqa: BLE001
            pass

def lower_priority(pid: int) -> None:
    """The same as background_priority, done from the parent once the decoder has
    started: no code runs in the forked child (preexec_fn isn't safe in a
    threaded server — a child can deadlock before it ever execs). Every job
    decoder comes through here, so it's also where the watch-time gate counts them."""
    _registered(pid)
    import os
    import platform

    try:
        os.setpriority(os.PRIO_PROCESS, pid, 10)
    except (OSError, AttributeError):
        pass
    nr = {"x86_64": 251, "aarch64": 30, "arm64": 30}.get(platform.machine())
    if nr:
        try:
            import ctypes

            ctypes.CDLL(None, use_errno=True).syscall(nr, 1, pid, 3 << 13)
        except Exception:  # noqa: BLE001
            pass


def run_low(cmd: list, timeout: float | None = None, text: bool = False) -> subprocess.CompletedProcess:
    """subprocess.run(..., capture_output, check) at background priority, killed
    after `timeout` seconds so a hung decoder can't hold a job forever."""
    decoder_wait()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=text)
    lower_priority(proc.pid)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        raise subprocess.CalledProcessError(-9, cmd, out, (err or ("" if text else b"")) +
                                            ("decoder timed out" if text else b"decoder timed out"))
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd, out, err)
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


class SamplerError(RuntimeError):
    pass


class SamplerAborted(SamplerError):
    """Nobody wants this scene's frames any more (stopped, rejected, deleted): not a failure."""


ABORT_POLL = 0.25          # seconds between looks at whether a running decode is still wanted


def decode_threads_for(workers: int) -> int:
    """Decoder threads per scene so that all of a job's parallel decodes together
    use about half the CPU cores — the rest stay free for Stash and the web
    server (you grading while it runs)."""
    import os

    return max(1, (os.cpu_count() or 2) // (2 * max(1, int(workers or 1))))


# VR files are two fisheye eyes side by side. Peaks looks at the centre of the
# left eye — roughly what you'd see facing forward — as fractions of the whole
# frame: (x0, y0, width, height). For a 2:1 side-by-side file it's a square.
VR_VIEW = (0.10, 0.20, 0.30, 0.60)


def vr_crop_filter() -> str:
    """The ffmpeg crop to the VR view (put it before any scaling)."""
    x0, y0, w, h = VR_VIEW
    return f"crop=iw*{w:g}:ih*{h:g}:iw*{x0:g}:ih*{y0:g}"


def _sparse_extract_worker(
    path: str, interval: float, resize_short: int, crop: int, out_path: str, threads: int = 0,
    vr: bool = False,
) -> None:
    """Runs in a CHILD process: sparse-decode `path` and save (times, frames)
    to `out_path` as an .npz. Kept at module level so it's importable by the
    `spawn` start method. A non-zero exit / no output tells the parent the
    scene failed; a hang is handled by the parent's kill-timeout.

    In-worker guards (total-error cap, implausible-duration check) make it exit
    fast on obviously-broken files without waiting for the parent timeout."""
    import numpy as np
    import av

    try:
        av.logging.set_level(av.logging.ERROR)  # mute per-seek decoder chatter
    except Exception:
        pass

    try:
        _sparse_extract(path, interval, resize_short, crop, out_path, np, av, threads, vr)
    except BaseException as exc:
        # The parent only sees our exit code; leave the actual reason next to the
        # output so it can be surfaced in the job log instead of "worker exit 1".
        try:
            with open(out_path + ".err", "w") as fh:
                fh.write(f"{type(exc).__name__}: {exc}"[:500])
        except OSError:
            pass
        # exit quietly: the parent reports the reason above in the job log; a
        # re-raise would also dump a full libav traceback into the container log
        raise SystemExit(1) from None


def _sparse_error_budget(duration: float, interval: float) -> int:
    """Seek/decode errors tolerated before a scene is declared broken. A fixed
    count doesn't survive a density change: a file with a small bad stretch that
    throws ~20 errors at 8s throws ~80 at 2s (4x the seeks) and would trip a
    fixed cap of 60 even though >95% of its samples decode fine. Scale with the
    number of samples: fail only if at least 60 AND at least 20% of them error."""
    expected = int(duration / interval) + 1 if interval > 0 else 0
    return max(60, int(0.2 * expected))


def _sparse_extract(path, interval, resize_short, crop, out_path, np, av, threads: int = 0, vr: bool = False) -> None:
    max_scene_hours = 12.0

    times: list[float] = []
    frames: list = []
    with av.open(path) as container:
        if not container.streams.video:
            raise RuntimeError(f"no video stream in {path}")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if threads:                    # a share of the cores, not all of them (see decode_threads_for)
            try:
                stream.codec_context.thread_count = int(threads)
            except (AttributeError, ValueError):
                pass
        try:  # decode keyframes only — big speedup, and seeks land on them
            stream.codec_context.skip_frame = "NONKEY"
        except (AttributeError, ValueError):
            pass

        tb = stream.time_base
        if stream.duration and tb:
            duration = float(stream.duration * tb)
        elif container.duration:
            duration = container.duration / av.time_base
        else:
            raise RuntimeError(f"could not determine duration of {path}")
        if duration <= 0 or duration > max_scene_hours * 3600:
            raise RuntimeError(f"implausible duration {duration:.0f}s for {path}")
        max_total_errors = _sparse_error_budget(duration, interval)

        interp_kw: dict = {"interpolation": "BICUBIC"}
        last_pts = None
        total_errors = 0
        t = 0.0
        while t < duration:
            target = t
            t += interval
            try:
                container.seek(int(target / tb), stream=stream)
                frame = next(container.decode(stream), None)
            except StopIteration:
                break
            except Exception:
                total_errors += 1
                if total_errors >= max_total_errors:
                    raise RuntimeError(
                        f"{total_errors} seek/decode errors (budget {max_total_errors}) in {path}"
                    )
                continue
            if frame is None:
                break
            if frame.pts is not None and last_pts is not None and frame.pts <= last_pts:
                continue  # same keyframe as the previous sample
            last_pts = frame.pts
            ts = frame.time if frame.time is not None else target

            if vr:                                  # the left eye's centre is the picture
                vx, vy, vw, vh = VR_VIEW
                scale = resize_short / min(frame.width * vw, frame.height * vh)
                nw = max(1, int(round(frame.width * scale)))
                nh = max(1, int(round(frame.height * scale)))
            else:
                scale = resize_short / min(frame.width, frame.height)
                nw = max(crop, int(round(frame.width * scale)))
                nh = max(crop, int(round(frame.height * scale)))
            try:
                out = frame.reformat(width=nw, height=nh, format="rgb24", **interp_kw)
            except TypeError:  # older PyAV without the interpolation kwarg
                interp_kw = {}
                out = frame.reformat(width=nw, height=nh, format="rgb24")
            arr = out.to_ndarray()
            if vr:
                arr = arr[int(nh * vy): int(nh * (vy + vh)), int(nw * vx): int(nw * (vx + vw))]
                if min(arr.shape[0], arr.shape[1]) < crop:     # rounding: never short of the crop
                    pad_h, pad_w = max(0, crop - arr.shape[0]), max(0, crop - arr.shape[1])
                    arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
                nh, nw = arr.shape[0], arr.shape[1]
            y0 = (nh - crop) // 2
            x0 = (nw - crop) // 2
            frames.append(np.ascontiguousarray(arr[y0 : y0 + crop, x0 : x0 + crop]))
            times.append(round(float(ts), 3))

    if not times:
        raise RuntimeError(f"no frames decoded for {path}")
    np.savez(
        out_path,
        times=np.asarray(times, dtype=np.float32),
        frames=np.stack(frames),
    )


def sampling_signature(mode: str, interval: float) -> float:
    """The cache signature for a sampling config (see
    `FrameSampler.interval_signature`): keyframes → -1.0, sparse →
    -(100 + interval), interval → interval. Pure, so status/guard code can
    compare against the cache without building a sampler."""
    if mode == "keyframes":
        return -1.0
    if mode == "sparse":
        return -(100.0 + float(interval))
    return float(interval)


class FrameSampler:
    def __init__(
        self,
        interval_seconds: float = 2.0,
        ffmpeg: str = "ffmpeg",
        ffprobe: str = "ffprobe",
        frame_size: int = 288,
        mode: str = "interval",
        hwaccel: str = "",
        queue_frames: int = 256,
        pipeline: str = "raw",
        scene_timeout: float = 180.0,
        signature: float | None = None,
    ):
        """`frame_size`: short-side pixels for the JPEG pipeline (0 = original
        size). `queue_frames` bounds how far decode runs ahead of the consumer.
        `pipeline`: "raw" pipes raw RGB frames pre-sized to the model's input
        straight to the embedder — no JPEG encode, no PIL decode, no CPU
        resize (the fast path). "jpeg" is the legacy/escape-hatch path."""
        if mode not in ("sparse", "interval", "keyframes"):
            raise ValueError(f"unknown sampling mode: {mode!r}")
        if pipeline not in ("raw", "jpeg"):
            raise ValueError(f"unknown pipeline: {pipeline!r}")
        self.interval = interval_seconds
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe
        self.frame_size = frame_size
        self.mode = mode
        self.hwaccel = hwaccel
        self.queue_frames = queue_frames
        self.pipeline = pipeline
        # hard ceiling on how long a single scene may spend sampling, so one
        # corrupt/pathological file can never stall the whole run. 0 disables.
        self.scene_timeout = scene_timeout
        # stamp entries with a different signature than this sampler's own — the
        # Fix job's fallback decoders record rescued scenes as the LIBRARY's
        # sampling so they count as done instead of being retried every run
        self._signature = signature
        # sparse mode: a file whose seeks mostly fail (e.g. h264 "missing picture
        # in access unit" after every seek) is decoded linearly instead, on the
        # spot. on_fallback(path, reason) lets the caller log it.
        self.linear_fallback = True
        self.on_fallback = None
        # decoder threads per scene for background jobs (0: the decoder's own
        # choice — every core); set from the job's worker count by embed_library
        self.decode_threads = 0
        # vr_test(path) -> bool: VR files are sampled at the left eye's centre (VR_VIEW)
        self.vr_test = None
        # vr_interval: VR files sampled this sparsely (long 8K files; recorded at the
        # library's signature, so they count as done) — None = the library's interval
        self.vr_interval = None

    def _interval_for(self, path: str) -> float:
        """The sampling interval for this file: VR's sparser one when set, else the library's."""
        if self.vr_interval and self.vr_interval > self.interval and self._is_vr(path):
            return float(self.vr_interval)
        return self.interval

    def _is_vr(self, path: str) -> bool:
        try:
            return bool(self.vr_test and self.vr_test(path))
        except Exception:  # noqa: BLE001 — a bad test never stops a scene
            return False

    @property
    def interval_signature(self) -> float:
        """Value stored/checked in the embedding cache so a sampling-config
        change invalidates old entries. Keyframe mode uses -1.0 (its spacing
        is encode-dependent, not an interval); sparse encodes as -(100 +
        interval) so each sparse grid is distinct from every interval grid."""
        if self._signature is not None:
            return self._signature
        return sampling_signature(self.mode, self.interval)

    @property
    def wants_raw(self) -> bool:
        """True when this sampler produces numpy frames for embed_array.
        Sparse mode is always raw (it decodes straight to arrays); interval
        mode honours the pipeline setting; keyframes stays on the PIL path."""
        return self.mode == "sparse" or (
            self.mode == "interval" and self.pipeline == "raw"
        )

    # --- probing ---------------------------------------------------------------

    def probe_duration(self, path: str) -> float:
        """Return duration in seconds via ffprobe."""
        cmd = [
            self.ffprobe,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            path,
        ]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except FileNotFoundError as exc:
            raise SamplerError(f"{self.ffprobe} not found on PATH") from exc
        except subprocess.CalledProcessError as exc:
            raise SamplerError(f"ffprobe failed for {path}: {exc.stderr[:300]}") from exc
        try:
            return float(json.loads(out.stdout)["format"]["duration"])
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            raise SamplerError(f"could not parse duration for {path}") from exc

    # --- command assembly -------------------------------------------------------

    def _scale_filter(self) -> str:
        if not self.frame_size:
            return ""
        # short side -> frame_size, other side scales up to keep aspect
        return (
            f"scale=w={self.frame_size}:h={self.frame_size}"
            ":force_original_aspect_ratio=increase:force_divisible_by=2"
        )

    def _input_args(self) -> list[str]:
        args = []
        if self.hwaccel:
            args += ["-hwaccel", self.hwaccel]
        if getattr(self, "decode_threads", 0):
            args += ["-threads", str(int(self.decode_threads))]
        return args

    def _vf(self, vr: bool = False, interval: float | None = None) -> str:
        """The ffmpeg filtergraph for the current mode."""
        if self.mode == "keyframes":
            parts = ["showinfo"]  # exact pts_time per emitted frame
        else:
            parts = [f"fps=1/{(interval or self.interval):g}"]
        if vr:
            parts.append(vr_crop_filter())
        scale = self._scale_filter()
        if scale:
            parts.append(scale)
        return ",".join(parts)

    def _raw_vf(self, resize_short: int, crop: int, vr: bool = False, interval: float | None = None) -> str:
        """Filtergraph for the raw pipeline: sample, then reproduce the
        model's preprocessing in ffmpeg (bicubic short-side resize + center
        crop), so frames arrive at exactly the network's input size. A VR file
        is first cropped to the left eye's centre."""
        return (
            f"fps=1/{(interval or self.interval):g},"
            + (vr_crop_filter() + "," if vr else "") +
            f"scale=w={resize_short}:h={resize_short}"
            ":force_original_aspect_ratio=increase:flags=bicubic,"
            f"crop={crop}:{crop}"
        )

    # --- single frame (labeler) ---------------------------------------------------

    def grab_frame(self, path: str, time: float, width: int | None = None) -> "Image":
        """Decode a single frame at `time` seconds (used by the labeler).

        `-ss` before `-i` with re-encoding is frame-accurate in modern ffmpeg
        (it seeks to the prior keyframe, then decodes forward to the target).
        `width` scales it inside ffmpeg — a thumbnail of a 4K file then never
        encodes a full 4K JPEG just to shrink it.
        """
        from PIL import Image as PILImage  # lazy

        cmd = [
            self.ffmpeg,
            "-v", "error",
            *self._input_args(),
            "-ss", f"{time:g}",
            "-i", path,
            "-frames:v", "1",
            *(["-vf", ",".join([*([vr_crop_filter()] if self._is_vr(path) else []),
                                *([f"scale='min({int(width)},iw)':-2"] if width else [])])]
              if width or self._is_vr(path) else []),
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "-",
        ]
        try:            # one frame never takes long: a stalled read (a drive spinning up, an
            out = subprocess.run(cmd, capture_output=True, check=True,   # odd file) must not hold a page's worker forever
                                 timeout=GRAB_TIMEOUT)
        except FileNotFoundError as exc:
            raise SamplerError(f"{self.ffmpeg} not found on PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise SamplerError(f"frame grab took over {GRAB_TIMEOUT:.0f}s for {path}@{time}s — gave up") from exc
        except subprocess.CalledProcessError as exc:
            raise SamplerError(
                f"ffmpeg frame grab failed for {path}@{time}s: {exc.stderr[:200]}"
            ) from exc
        if not out.stdout:
            raise SamplerError(f"no frame decoded for {path}@{time}s")
        return PILImage.open(BytesIO(out.stdout)).convert("RGB")

    def grab_sampled(self, path: str, time: float, width: int, off: float = 0.02) -> "Image | None":
        """The picture at a time the library was sampled at, without unpacking anything else.

        Those are the file's complete frames (sparse mode). `grab_frame` can't know that, and
        for a time that was rounded down it starts at the complete frame before it and decodes
        everything in between: seconds, for an 8K file. None when the frame found isn't the one
        at `time` (within `off` seconds) or nothing came: ask `grab_frame` then."""
        from PIL import Image as PILImage  # lazy

        vf = ["showinfo", *([vr_crop_filter()] if self._is_vr(path) else []), f"scale='min({int(width)},iw)':-2"]
        cmd = [self.ffmpeg, "-hide_banner", "-nostats", "-v", "info",
               "-threads", "1", "-skip_frame", "nokey", "-noaccurate_seek",       # (more threads only hold the first frame back)
               "-ss", f"{time + off + 0.03:.3f}", "-copyts", "-i", path,
               "-frames:v", "1", "-vf", ",".join(vf), "-f", "image2pipe", "-vcodec", "mjpeg", "-"]
        try:
            out = subprocess.run(cmd, capture_output=True, check=True, timeout=GRAB_TIMEOUT)
            at = parse_showinfo_times(out.stderr.decode("utf-8", "replace"))
            if not out.stdout or not at or abs(at[0] - time) > off:
                return None
            return PILImage.open(BytesIO(out.stdout)).convert("RGB")
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    def window_frames(self, path: str, start: float, duration: float, step: float,
                      size: int | None = None) -> list[tuple[float, "Image"]]:
        """Frames every `step` s over [start, start + duration) in one ffmpeg run —
        the moment zoom's dense look at a stretch (frame i is from start + i*step).
        `size`: square frames of that side (short side scaled, centre cropped) —
        what a video model takes, decoded once at its own size."""
        from PIL import Image as PILImage  # lazy

        if duration <= 0 or step <= 0:
            return []
        scale = (f"scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}"
                 if size else self._scale_filter())
        raw = bool(size)                      # square frames of a known size: raw RGB, no JPEG round trip
        cmd = [
            self.ffmpeg, "-v", "error", *self._input_args(),
            "-ss", f"{max(0.0, start):g}", "-i", path, "-t", f"{duration:g}",
            "-vf", ",".join([f"fps=1/{step:g}", *([vr_crop_filter()] if self._is_vr(path) else []),
                             *([scale] if scale else [])]),
            *(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"] if raw
              else ["-q:v", "3", "-f", "image2pipe", "-vcodec", "mjpeg", "-"]),
        ]
        try:
            out = run_low(cmd, timeout=max(120.0, 6 * duration))
        except FileNotFoundError as exc:
            raise SamplerError(f"{self.ffmpeg} not found on PATH") from exc
        except subprocess.CalledProcessError as exc:
            raise SamplerError(f"ffmpeg window failed for {path}@{start}s: {exc.stderr[:200]}") from exc
        frames = []
        if raw:
            import numpy as np

            n = size * size * 3
            buf = out.stdout
            for i in range(len(buf) // n):
                arr = np.frombuffer(buf[i * n:(i + 1) * n], np.uint8).reshape(size, size, 3)
                frames.append((round(max(0.0, start) + i * step, 2), PILImage.fromarray(arr.copy(), "RGB")))
            return frames
        for i, jpg in enumerate(iter_jpegs(BytesIO(out.stdout))):
            frames.append((round(max(0.0, start) + i * step, 2), PILImage.open(BytesIO(jpg)).convert("RGB")))
        return frames

    # --- bulk sampling --------------------------------------------------------------

    def iter_frames(self, path: str) -> Iterator[tuple[float, "Image"]]:
        """Yield (timestamp_seconds, PIL.Image) samples for a video."""
        if self.mode == "keyframes":
            yield from self._iter_frames_keyframes(path)
        else:
            yield from self._iter_frames_interval(path)

    def iter_frames_raw(self, path: str, *, resize_short: int, crop: int):
        """Yield (timestamp, HxWx3 uint8 numpy frame) at the model's input
        geometry — the raw path. Dispatches on mode: sparse seeks per sample;
        interval streams a full decode over a pipe."""
        if self.mode == "sparse":
            try:
                # (sparse yields only after its worker finished, so a failure
                # here means nothing has been yielded yet — safe to fall back)
                yield from self._iter_frames_sparse(
                    path, resize_short=resize_short, crop=crop
                )
            except SamplerError as exc:
                if not (self.linear_fallback and "seek/decode errors" in str(exc)):
                    raise
                if self.on_fallback:
                    self.on_fallback(path, str(exc).split(" in ")[0].split(": ")[-1])
                yield from self._linear_fallback_sampler()._iter_frames_raw_interval(
                    path, resize_short=resize_short, crop=crop
                )
        else:
            yield from self._iter_frames_raw_interval(
                path, resize_short=resize_short, crop=crop
            )

    def _linear_fallback_sampler(self) -> "FrameSampler":
        """Same grid, full linear CPU decode (the most forgiving decoder — what
        the Fix job's last rung uses), recorded at this sampler's signature."""
        fb = FrameSampler(
            interval_seconds=self.interval, ffmpeg=self.ffmpeg, ffprobe=self.ffprobe,
            frame_size=self.frame_size, mode="interval", hwaccel="",
            queue_frames=self.queue_frames, pipeline="raw",
            scene_timeout=self.scene_timeout, signature=self.interval_signature,
        )
        fb.decode_threads = self.decode_threads
        fb.vr_test = self.vr_test
        fb.vr_interval = self.vr_interval
        fb.should_abort = self.should_abort
        return fb

    # `should_abort(path)`: asked while a scene decodes; True ends it at once (SamplerAborted)
    should_abort = None

    def _check_wanted(self, path: str) -> None:
        if self.should_abort is not None and self.should_abort(path):
            raise SamplerAborted(f"not wanted any more: {path}")

    def _wait_turn(self, path: str) -> None:
        """This decoder's turn (see `decoder_wait`), unless it isn't wanted by then."""
        decoder_wait(give_up=(lambda: self.should_abort(path)) if self.should_abort is not None else None)
        self._check_wanted(path)

    def _iter_frames_sparse(self, path: str, *, resize_short: int, crop: int):
        """Seek-based sampling, run in a CHILD PROCESS with a hard kill-timeout.

        Decoding happens in `_sparse_extract_worker`; the frames come back via
        a temp .npz. A corrupt file that wedges libav inside a C call can't be
        interrupted from Python, so the parent simply kills the child after
        `scene_timeout` seconds and the scene is marked failed. Isolation also
        removes GIL contention so `workers` actually parallelize decode."""
        import multiprocessing as mp
        import os
        import tempfile
        import time

        import numpy as np  # lazy

        try:
            import av  # noqa: F401  (fail here with a clean message, not in child)
        except ImportError as exc:  # pragma: no cover - guarded in CLI too
            raise SamplerError(
                "sparse mode needs the 'av' package (pip install av)"
            ) from exc

        if self.interval <= 0:
            return

        fd, out_path = tempfile.mkstemp(suffix=".npz", prefix="peaks-sparse-")
        os.close(fd)
        ctx = mp.get_context("spawn")  # fresh interpreter: no CUDA-fork hazards
        proc = ctx.Process(
            target=_sparse_extract_worker,
            args=(path, self._interval_for(path), resize_short, crop, out_path,
                  int(getattr(self, "decode_threads", 0) or 0), self._is_vr(path)),
        )
        try:
            self._wait_turn(path)
            proc.start()
            lower_priority(proc.pid)        # like every decoder a job starts: you come first
            if self.should_abort is None:
                proc.join(self.scene_timeout if self.scene_timeout else None)
            else:
                end = time.monotonic() + self.scene_timeout if self.scene_timeout else None
                while proc.is_alive() and (end is None or time.monotonic() < end):
                    proc.join(ABORT_POLL)
                    if proc.is_alive():
                        try:
                            self._check_wanted(path)
                        except SamplerAborted:
                            proc.kill()                      # (it only reads, and its output is thrown away)
                            proc.join()
                            raise
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
                if proc.is_alive():  # pragma: no cover - stubborn C loop
                    proc.kill()
                    proc.join()
                raise SamplerError(
                    f"scene sampling exceeded {self.scene_timeout:.0f}s on "
                    f"{path} (corrupt/pathological file?) — killed"
                )
            if proc.exitcode != 0:
                reason = ""
                try:
                    with open(out_path + ".err") as fh:
                        reason = fh.read().strip()
                except OSError:
                    pass
                raise SamplerError(
                    f"sparse extraction failed for {path} "
                    f"(worker exit {proc.exitcode}"
                    + (f": {reason})" if reason else ")")
                )
            if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
                raise SamplerError(f"no frames produced for {path}")
            with np.load(out_path) as data:
                times = data["times"]
                frames = data["frames"]
            for i in range(len(times)):
                yield float(times[i]), frames[i]
        finally:
            for p in (out_path, out_path + ".err"):
                try:
                    os.unlink(p)
                except OSError:  # pragma: no cover
                    pass

    def _iter_frames_raw_interval(self, path: str, *, resize_short: int, crop: int):
        """Fast path: yield (timestamp, HxWx3 uint8 numpy frame) with frames
        already at the model's input geometry.

        ffmpeg decodes (optionally NVDEC), resizes and crops, and writes raw
        RGB24 to a pipe. Framing is trivial — every frame is exactly
        crop*crop*3 bytes — so the Python side is a memcpy, not a JPEG decode.
        A reader thread keeps decode running ahead of the consumer.
        """
        import numpy as np  # lazy: keeps module import light

        if self.interval <= 0:
            return
        iv = self._interval_for(path)
        frame_bytes = crop * crop * 3
        cmd = [
            self.ffmpeg,
            "-v", "error",
            *self._input_args(),
            "-i", path,
            "-vf", self._raw_vf(resize_short, crop, self._is_vr(path), iv),
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-",
        ]
        try:
            self._wait_turn(path)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            lower_priority(proc.pid)
        except FileNotFoundError as exc:
            raise SamplerError(f"{self.ffmpeg} not found on PATH") from exc

        frames: Queue = Queue(maxsize=self.queue_frames)
        stderr_buf = bytearray()

        def _read_frames():
            try:
                for chunk in iter_fixed_chunks(proc.stdout, frame_bytes):
                    frames.put(chunk)
            finally:
                frames.put(None)

        def _drain_stderr():
            for line in proc.stderr:
                stderr_buf.extend(line)

        threading.Thread(target=_read_frames, daemon=True).start()
        threading.Thread(target=_drain_stderr, daemon=True).start()

        # inactivity timeout: a healthy decode (even of a long file) emits
        # frames steadily, so a gap this long means ffmpeg has wedged on a
        # pathological file — kill it rather than hang the run. Not a
        # total-scene cap, so legit long files decode fine.
        stall = self.scene_timeout or None
        i = 0
        try:
            while True:
                waited = 0.0
                while True:
                    self._check_wanted(path)
                    step = stall if self.should_abort is None else min(ABORT_POLL, stall or ABORT_POLL)
                    try:
                        chunk = frames.get(timeout=step)
                        break
                    except Empty:
                        waited += step
                        if stall and waited >= stall:
                            raise SamplerError(
                                f"no frame for {stall:.0f}s on {path} "
                                "(stalled/pathological decode?) — killed"
                            )
                if chunk is None:
                    break
                arr = np.frombuffer(chunk, dtype=np.uint8).reshape(crop, crop, 3)
                yield round(i * iv, 3), arr
                i += 1
            rc = proc.wait()
            if rc != 0:
                raise SamplerError(
                    f"ffmpeg failed for {path}: "
                    f"{stderr_buf.decode(errors='replace')[:300]}"
                )
            if i == 0:
                raise SamplerError(f"no frames decoded for {path}")
        finally:
            if proc.poll() is None:  # consumer bailed early: stop decoding
                proc.kill()
                proc.wait()

    def _iter_frames_interval(self, path: str) -> Iterator[tuple[float, "Image"]]:
        """Stream frames over a pipe: no temp files, and ffmpeg decodes ahead
        (up to `queue_frames`) while the consumer embeds. Frame i is from
        source time ~i*interval — timestamps come from the frame index."""
        from PIL import Image as PILImage  # lazy

        if self.interval <= 0:
            return
        iv = self._interval_for(path)
        cmd = [
            self.ffmpeg,
            "-v", "error",
            *self._input_args(),
            "-i", path,
            "-vf", self._vf(self._is_vr(path), iv),
            "-q:v", "3",
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "-",
        ]
        try:
            decoder_wait()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            lower_priority(proc.pid)
        except FileNotFoundError as exc:
            raise SamplerError(f"{self.ffmpeg} not found on PATH") from exc

        frames: Queue = Queue(maxsize=self.queue_frames)
        stderr_buf = bytearray()

        def _read_frames():
            try:
                for jpg in iter_jpegs(proc.stdout):
                    frames.put(jpg)
            finally:
                frames.put(None)  # sentinel: stream finished (or died)

        def _drain_stderr():
            for line in proc.stderr:
                stderr_buf.extend(line)

        threading.Thread(target=_read_frames, daemon=True).start()
        threading.Thread(target=_drain_stderr, daemon=True).start()

        stall = self.scene_timeout or None  # inactivity cap (see raw path)
        i = 0
        try:
            while True:
                try:
                    jpg = frames.get(timeout=stall)
                except Empty:
                    raise SamplerError(
                        f"no frame for {stall:.0f}s on {path} "
                        "(stalled/pathological decode?) — killed"
                    )
                if jpg is None:
                    break
                with PILImage.open(BytesIO(jpg)) as im:
                    yield round(i * iv, 3), im.convert("RGB")
                i += 1
            rc = proc.wait()
            if rc != 0:
                raise SamplerError(
                    f"ffmpeg failed for {path}: "
                    f"{stderr_buf.decode(errors='replace')[:300]}"
                )
            if i == 0:
                raise SamplerError(f"no frames decoded for {path}")
        finally:
            if proc.poll() is None:  # consumer bailed early: stop decoding
                proc.kill()
                proc.wait()

    def _iter_frames_keyframes(self, path: str) -> Iterator[tuple[float, "Image"]]:
        """Keyframe-only pass: `-skip_frame nokey` decodes ~1-5% of frames.
        Exact timestamps are parsed from showinfo output (which logs at info
        level, hence `-v info` + post-run parse rather than streaming).

        Note: `-skip_frame nokey` is a *software* decoder feature; NVDEC/cuvid
        ignores it and would decode every frame, defeating the whole point. So
        this path deliberately does NOT use hwaccel — sparse I-frame decode on
        the CPU is already cheap (it's skipping ~95% of frames), and the GPU is
        still used for the embedding itself."""
        from PIL import Image as PILImage  # lazy

        tmpdir = Path(tempfile.mkdtemp(prefix="peaks-frames-"))
        try:
            cmd = [
                self.ffmpeg,
                "-v", "info",  # showinfo logs at info level
                "-nostats",
                "-skip_frame", "nokey",  # CPU decoder skips non-key frames
                "-i", path,
                "-vf", self._vf(self._is_vr(path)),
                "-fps_mode", "passthrough",
                "-q:v", "3",
                str(tmpdir / "f-%06d.jpg"),
            ]
            try:
                proc = run_low(cmd, timeout=self.scene_timeout or None, text=True)
            except FileNotFoundError as exc:
                raise SamplerError(f"{self.ffmpeg} not found on PATH") from exc
            except subprocess.CalledProcessError as exc:
                raise SamplerError(
                    f"ffmpeg failed for {path}: {exc.stderr[-300:]}"
                ) from exc

            times = parse_showinfo_times(proc.stderr)
            files = sorted(tmpdir.glob("f-*.jpg"))
            if abs(len(times) - len(files)) > 2:
                raise SamplerError(
                    f"keyframe pts/frame mismatch for {path}: "
                    f"{len(times)} pts vs {len(files)} frames"
                )
            for ts, fp in zip(times, files):
                with PILImage.open(fp) as im:
                    yield ts, im.convert("RGB")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
