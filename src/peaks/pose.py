"""Poses: where the people in a frame have their joints, and which frames hold the
same position — the room, the light and the clothes aren't in it.

`PoseFinder.people(image)` → everyone in the frame: their box, how sure, and 17
joints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles) as
(x, y, how sure). The weights are MMPose's RTMO, a ready onnx file run through
onnxruntime; they download once into the model cache.

`main_people` keeps the one or two a frame is about, and `alike` says how much
two sets of frames are in the same position: which way every limb points, where
the joints are, and with two people, how they're placed against each other.
Mirrored counts as the same; so does who is who.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import numpy as np

URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/"
       "rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211.zip")
FILE = "rtmo-l.onnx"
SIZE = 640
SURE = 0.3                # a person / a joint is there
MIN_JOINTS = 9            # fewer showing (a tight close-up) says too little about a position
MIN_TALL = 0.25           # of the frame's short side: smaller people are in the background
SECOND = 0.2              # of the first one's size: the other person counts
REACH = 0.1               # their boxes touch, or nearly
CLOSEST = 600             # frames whose joints are compared, of those whose limbs fit best
BLUR = 0.6                # joints this far apart (in body lengths) still count some

FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
LIMBS = np.array([(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16), (5, 11), (6, 12), (5, 6), (11, 12)])
WEIGHT = np.array([1, 1, 1, 1, 1.3, 1, 1.3, 1, 1.6, 1.6, .7, .7], np.float32)


# --- what a frame is about (tested without any model) -----------------------------------------

def main_people(boxes: np.ndarray, joints: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The one or two people a frame is about, biggest first: (n, 17, 3). None when nobody
    shows enough joints. The second only when the two are together."""
    if not len(boxes):
        return np.zeros((0, 17, 3), np.float32)
    seen = (joints[:, :, 2] > SURE).sum(axis=1)
    wide, tall = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    ok = (seen >= MIN_JOINTS) & (np.maximum(wide, tall) >= MIN_TALL * min(size))
    area = np.where(ok, wide * tall, -1.0)
    a = int(area.argmax())
    if area[a] <= 0:
        return np.zeros((0, 17, 3), np.float32)
    out, r = [a], REACH * max(wide[a], tall[a])
    for b in np.argsort(-area):
        if b == a or area[b] < SECOND * area[a]:
            continue
        gap = np.maximum(boxes[a, :2], boxes[b, :2]) - np.minimum(boxes[a, 2:4], boxes[b, 2:4])
        if (gap <= r).all():
            out.append(int(b))
            break
    return joints[out].astype(np.float32)


def _limbs(k: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """(n, 17, 2) → (n, 12, 3): which way each limb points, and whether it shows."""
    v = k[:, LIMBS[:, 1]] - k[:, LIMBS[:, 0]]
    on = ok[:, LIMBS[:, 0]] & ok[:, LIMBS[:, 1]]
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
    return np.concatenate([v * on[..., None], on[..., None]], axis=-1).astype(np.float32) * np.sqrt(WEIGHT)[:, None]


def _spread(k: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """(n, j, 2) → (n, j, 3): the joints moved to the middle and sized alike, and whether they show."""
    n = np.maximum(ok.sum(axis=1), 1)[:, None]
    k = k - ((k * ok[..., None]).sum(axis=1) / n)[:, None]
    size = np.sqrt(((k ** 2).sum(axis=-1) * ok).sum(axis=1, keepdims=True) / n)
    return np.concatenate([k / np.maximum(size, 1e-6)[..., None] * ok[..., None], ok[..., None]], axis=-1).astype(np.float32)


class Poses:
    """Many frames' positions, ready to compare. `people`: (1 or 2, 17, 3) for each frame."""

    def __init__(self, people: list[np.ndarray]):
        self.two = np.array([len(p) > 1 for p in people], bool)
        K = np.zeros((len(people), 2, 17, 3), np.float32)
        for i, p in enumerate(people):
            K[i, :len(p[:2])] = p[:2]
        self.K, self._ways = K, {}

    def __len__(self) -> int:
        return len(self.K)

    def ways(self, two: bool) -> tuple[np.ndarray, list]:
        """The frames with one person / two, and those seen as they are, mirrored and (two)
        the other way round: (limbs, joints of each, joints of both together) each time."""
        hit = self._ways.get(two)
        if hit is None:
            rows, out = np.flatnonzero(self.two == two), []
            for swap in (False, True) if two else (False,):
                for mirror in (False, True):
                    K = self.K[rows][:, ::-1] if swap else self.K[rows]
                    if mirror:
                        K = K[:, :, FLIP] * np.array([-1, 1, 1], np.float32)
                    k, ok = K[..., :2], K[..., 2] > SURE
                    n = 2 if two else 1
                    out.append(([_limbs(k[:, p], ok[:, p]) for p in range(n)],
                                np.stack([_spread(k[:, p], ok[:, p]) for p in range(n)], 1),
                                _spread(k.reshape(len(k), 34, 2), ok.reshape(len(k), 34)) if two else None))
            hit = self._ways[two] = (rows, out)
        return hit


def _near(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How closely the joints lie (0 to 1): those only one of the two shows count against it."""
    both = x[..., 2] * y[..., 2]
    d = ((x[..., 0] - y[..., 0]) ** 2 + (x[..., 1] - y[..., 1]) ** 2) / BLUR ** 2
    return (np.exp(-d) * both).sum(axis=-1) / np.maximum((x[..., 2] + y[..., 2] - both).sum(axis=-1), 1e-6)


def _point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How much the limbs of each of `a` point the same way as those of each of `b` (-1 to 1)."""
    way = a[..., :2].reshape(len(a), -1) @ b[..., :2].reshape(len(b), -1).T
    both = a[..., 2] @ b[..., 2].T
    return way / np.maximum((a[..., 2] ** 2).sum(1)[:, None] + (b[..., 2] ** 2).sum(1)[None] - both, 1e-6)


def alike(P: Poses, a, Q: Poses | None = None, most: int = CLOSEST) -> np.ndarray:
    """How much frames `a` of P are in the same position as each frame of Q (up to 1).
    One person is never the same position as two: -1. Limbs are compared with every
    frame's, joints only with the `most` whose limbs fit best; the rest are -1 too."""
    a, Q = np.asarray(a), P if Q is None else Q
    out = np.full((len(a), len(Q)), -1.0, np.float32)
    for two in (False, True):
        mine, theirs = np.flatnonzero(P.two[a] == two), Q.ways(two)
        if not len(mine) or not len(theirs[0]):
            continue
        at = np.searchsorted(P.ways(two)[0], a[mine])
        limbs, joints, pair = P.ways(two)[1][0]
        fit = [sum(_point(x[at], y) for x, y in zip(limbs, w[0])) / len(limbs) for w in theirs[1]]
        rough, n = np.maximum.reduce(fit), len(theirs[0])
        k = min(most, n)
        near = np.argpartition(-rough, k - 1, axis=1)[:, :k] if k < n else np.tile(np.arange(n), (len(at), 1))
        best = np.full(near.shape, -1.0, np.float32)
        for f, (_, j, w) in zip(fit, theirs[1]):
            each = np.mean([_near(joints[at, p][:, None], j[near, p]) for p in range(len(limbs))], axis=0)
            got = .5 * np.take_along_axis(f, near, 1) + .5 * each
            if two:                                    # each of them, and how the two are placed
                got = .5 * got + .5 * _near(pair[at][:, None], w[near])
            best = np.maximum(best, got)
        out[mine[:, None], theirs[0][near]] = best
    return out


# --- the model --------------------------------------------------------------------------------

def model_path() -> Path:
    base = os.environ.get("PEAKS_POSE_MODELS") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "rtmo")
    return Path(base) / FILE


def ensure_model(log=print) -> Path:
    """The pose model on disk (downloaded once, ~170 MB)."""
    at = model_path()
    if at.exists():
        return at
    import requests

    at.parent.mkdir(parents=True, exist_ok=True)
    zipped, part = at.with_suffix(".zip.part"), at.with_suffix(".part")
    log("poses: downloading the pose model (once, ~170 MB)…")
    try:
        with requests.get(URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(zipped, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        with zipfile.ZipFile(zipped) as z:
            name = next((n for n in z.namelist() if n.endswith(".onnx")), None)
            if name is None:
                raise RuntimeError("the pose download didn't contain the model")
            with z.open(name) as src, open(part, "wb") as fh:
                while chunk := src.read(1 << 20):
                    fh.write(chunk)
        part.replace(at)              # whole or not there: a stopped download never leaves half a model
    finally:
        zipped.unlink(missing_ok=True)
        part.unlink(missing_ok=True)
    return at


class PoseFinder:
    """The model through onnxruntime: on the GPU when it's there and works, else on `threads` CPU cores."""

    def __init__(self, log=print, threads: int = 0):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("the pose test needs onnxruntime (pip install onnxruntime-gpu)") from exc
        at = str(ensure_model(log))
        try:
            import torch  # noqa: F401 — loads CUDA/cuDNN that onnxruntime-gpu can then use
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
        except Exception:  # noqa: BLE001
            pass
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = max(0, int(threads))
        so.enable_cpu_mem_arena = False
        self.net = None
        if "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                net = ort.InferenceSession(at, so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                net.run(None, {net.get_inputs()[0].name: np.zeros((1, 3, SIZE, SIZE), np.float32)})
                self.net = net
            except Exception as exc:  # noqa: BLE001 — a card it can't use: the processor can
                log(f"poses: the graphics card didn't work ({str(exc)[:160]}), using the processor")
        if self.net is None:
            self.net = ort.InferenceSession(at, so, providers=["CPUExecutionProvider"])
        self.device = "cuda" if "CUDAExecutionProvider" in self.net.get_providers() else "cpu"
        self._in = self.net.get_inputs()[0].name

    def people(self, img) -> tuple[np.ndarray, np.ndarray]:
        """(boxes (n, 5): x1, y1, x2, y2, how sure; joints (n, 17, 3)) in the image's pixels."""
        img = img.convert("RGB")
        k = SIZE / max(img.size)
        small = np.asarray(img.resize((max(1, round(img.width * k)), max(1, round(img.height * k)))))[:, :, ::-1]
        canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
        canvas[:small.shape[0], :small.shape[1]] = small
        boxes, joints = self.net.run(None, {self._in: canvas.transpose(2, 0, 1)[None].astype(np.float32)})[:2]
        boxes, joints = np.array(boxes[0], np.float32), np.array(joints[0], np.float32)
        ok = boxes[:, 4] > SURE
        boxes, joints = boxes[ok][:, :5], joints[ok]
        boxes[:, :4] /= k
        joints[..., :2] /= k
        return boxes, joints
