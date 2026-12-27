"""A picture at a time the library was sampled at (grab_sampled): quicker, and always that very frame."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("PIL")
if not shutil.which("ffmpeg"):
    pytest.skip("needs ffmpeg", allow_module_level=True)

from peaks.sampling import FrameSampler, _sparse_extract_worker  # noqa: E402

HEVC = ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "keyint=48:min-keyint=48:scenecut=0:log-level=error"]
H264 = ["-c:v", "libx264", "-preset", "ultrafast", "-g", "48", "-keyint_min", "48", "-sc_threshold", "0"]


@pytest.fixture(params=["h264", "h264 b-frames", "hevc", "late start"])
def video(request, tmp_path):
    kind, p = request.param, str(tmp_path / "v.mp4")
    codec = HEVC if kind == "hevc" else [*H264, *(["-bf", "3"] if "b-" in kind else ["-bf", "0"])]
    if kind == "late start":
        codec = [*codec, "-output_ts_offset", "1.37"]
        p = str(tmp_path / "v.mkv")
    made = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x320:r=30000/1001:d=9", *codec, "-pix_fmt", "yuv420p", p], capture_output=True)
    if made.returncode:
        pytest.skip("this ffmpeg can't make the test video")
    pytest.importorskip("av")
    _sparse_extract_worker(p, 1.0, 224, 224, str(tmp_path / "o.npz"))
    with np.load(tmp_path / "o.npz") as z:
        return p, [float(t) for t in z["times"]], z["frames"]


def middle(img):                                        # the sampled frame is the middle square, at 224
    img = img.resize((448, 224)).crop((112, 0, 336, 224))
    return np.asarray(img).astype(int)


def test_it_is_the_sampled_frame_however_its_time_was_rounded(video):
    p, times, frames = video
    assert len(times) >= 5
    s = FrameSampler(hwaccel=None)
    for t, f in zip(times, frames):
        for asked in (t, round(t, 2), t - 0.01, t + 0.01):
            img = s.grab_sampled(p, asked, 640)
            assert img is not None and img.size == (640, 320)
            assert abs(middle(img) - f.astype(int)).mean() < 5
    err = [abs(middle(s.grab_sampled(p, times[2], 640)) - f.astype(int)).mean() for f in frames]
    assert int(np.argmin(err)) == 2                     # (the frames can be told apart)


def test_any_other_time_is_left_to_the_exact_way(video, tmp_path):
    p, times, _ = video
    s = FrameSampler(hwaccel=None)
    assert s.grab_sampled(p, times[1] + 0.5, 640) is None and s.grab_sampled(p, 500.0, 640) is None
    assert s.grab_sampled(str(tmp_path / "gone.mp4"), times[1], 640) is None


def test_vr_shows_the_same_part_as_before(video):
    p, times, _ = video
    s = FrameSampler(hwaccel=None)
    s.vr_test = lambda path: True
    a, whole = s.grab_sampled(p, times[1], 640), FrameSampler(hwaccel=None).grab_sampled(p, times[1], 640)
    if "v.mkv" not in p:                                # (the old way counts a late start twice)
        b = s.grab_frame(p, times[1], width=640)
        assert a.size == b.size and abs(np.asarray(a).astype(int) - np.asarray(b).astype(int)).mean() < 2
    assert a.size != whole.size


def test_peaks_uses_it_only_for_the_librarys_own_times(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import peaks.web.service as svc_mod
    from peaks.config import Config
    from PIL import Image

    cfg = Config()
    cfg.embedding.cache_dir, cfg.modeling.dir = str(tmp_path / "c"), str(tmp_path / "m")
    s, asked = svc_mod.Service(cfg), []
    monkeypatch.setattr(FrameSampler, "grab_sampled", lambda self, path, t, width, off: asked.append((t, off)) or Image.new("RGB", (640, 320)))
    monkeypatch.setattr(type(s), "is_vr_path", lambda self, p: True)
    assert s.frame_quick("k", "x.mp4", 8.0) is None                                     # the library isn't loaded: nothing waits for it
    idx = SimpleNamespace(times=np.array([0.0, 8.008, 12345.678], np.float32), _key_rows={"k": (0, 3)}, size=3)
    monkeypatch.setattr(type(s), "_hl_loaded", lambda self, m: idx)
    assert s.frame_quick("k", "x.mp4", 8.01, 320)[:2] == b"\xff\xd8" and s.frame_quick("k", "x.mp4", float(f"{12345.678:g}"))
    assert s.frame_quick("k", "x.mp4", 9.0) is None and s.frame_quick("other", "x.mp4", 8.01) is None
    assert [t for t, _ in asked] == [8.01, 12345.7]
