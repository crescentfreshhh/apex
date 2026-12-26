"""Frame embedders.

Two real channels (see docs/ARCHITECTURE.md):
  - DINOv2 / DINOv3 → visual *structure* (positions, angles, body type)
  - CLIP    → *nameable* attributes (outfits, heels, ...) and open-vocab text

Plus a deterministic FakeEmbedder so the whole pipeline (sampler → cache →
scorer) can be tested offline without torch or model downloads.

Real models are imported lazily inside the classes, so importing this module is
cheap and torch is only required when you actually instantiate a real embedder
(installed via the `[ml]` extra).

All embedders return float32 arrays of shape (n, dim), L2-normalized.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from PIL.Image import Image


class Embedder(ABC):
    name: str
    dim: int
    # raw-pipeline geometry: ffmpeg reproduces the model's preprocessing as
    # "bicubic resize short side -> raw_resize, center crop -> raw_crop"
    raw_resize: int = 256
    raw_crop: int = 224

    @abstractmethod
    def embed_images(self, images: Sequence["Image"]) -> np.ndarray:
        """Embed a batch of PIL images → (len(images), dim) float32, normalized."""

    def embed_array(self, frames: np.ndarray) -> np.ndarray:
        """Embed (n, raw_crop, raw_crop, 3) uint8 frames from the raw
        pipeline. Subclasses normalize on their own device (GPU when
        available) — no PIL, no CPU resize."""
        raise NotImplementedError(f"{self.name} has no raw-array path")

    # --- the whole frame ------------------------------------------------------------
    patch: int = 0             # the model looks at squares of this many pixels; 0: it can't take a whole frame

    def embed_whole(self, images: Sequence["Image"], short: int) -> np.ndarray:
        """Like `embed_images`, but of the whole frame at its own shape, its short side
        about `short` pixels. The ordinary path cuts a square out of the middle, which
        is under half of a widescreen frame. Its own vectors: never mixed with those."""
        out = np.zeros((len(images), self.dim), np.float32)
        for at, v in self._by_shape(images, short, self._whole):
            out[at] = v
        return out

    def embed_map(self, images: Sequence["Image"], short: int) -> list[np.ndarray]:
        """What the model sees in every little square of the whole frame, not summed up:
        (rows, columns, dim) for each, normalized."""
        out: list = [None] * len(images)
        for at, v in self._by_shape(images, short, self._map):
            for i, m in zip(at, v):
                w, h = whole_size(*images[i].size, short, self.patch)
                out[i] = m.reshape(h // self.patch, w // self.patch, -1)
        return out

    def _by_shape(self, images, short: int, fn):
        """(which images, `fn` of them) for the images of each shape together."""
        from PIL import Image as PILImage  # lazy

        if not self.patch:
            raise NotImplementedError(f"{self.name} can't look at a whole frame")
        torch, sizes = self._torch, {}
        for i, im in enumerate(images):
            sizes.setdefault(whole_size(*im.size, short, self.patch), []).append(i)
        for size, at in sizes.items():
            a = np.stack([np.asarray(images[i].convert("RGB").resize(size, PILImage.BICUBIC), np.uint8) for i in at])
            with torch.inference_mode(), autocast_for(torch, self.device):
                t = torch.from_numpy(a).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
                v = torch.nn.functional.normalize(fn(t).float(), dim=-1).cpu().numpy()
            if not np.isfinite(v).all():
                raise RuntimeError(f"{self.name} gave broken numbers")
            yield at, v

    def _whole(self, t):
        return self.model((t - self._mean_t) / self._std_t)

    def _map(self, t):
        raise NotImplementedError(f"{self.name} has no map of a frame")


def whole_size(w: int, h: int, short: int, patch: int, most: float = 2.4) -> tuple[int, int]:
    """(width, height) for a whole w x h frame: its short side about `short`, its shape
    kept to the nearest patch (a frame longer than `most` to 1 is squeezed to that)."""
    a = max(1, round(short / patch))
    b = max(a, round(a * min(max(w, h) / max(1, min(w, h)), most)))
    return (b * patch, a * patch) if w >= h else (a * patch, b * patch)


# --- deterministic fake (tests / pipeline smoke) ----------------------------


class FakeEmbedder(Embedder):
    """Hashes each image's bytes to a stable pseudo-random unit vector.

    Deterministic: the same image always maps to the same vector, so cache
    round-trips and scoring can be tested without any real model.
    """

    def __init__(self, dim: int = 32, name: str = "fake"):
        self.dim = dim
        self.name = name

    def _vec_from_bytes(self, data: bytes) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(data).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self.dim).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-8)

    def embed_images(self, images: Sequence["Image"]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.empty((len(images), self.dim), dtype=np.float32)
        for i, img in enumerate(images):
            data = img.tobytes() if hasattr(img, "tobytes") else bytes(img)
            out[i] = self._vec_from_bytes(data)
        return out

    def embed_array(self, frames: np.ndarray) -> np.ndarray:
        if frames.shape[0] == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.empty((frames.shape[0], self.dim), dtype=np.float32)
        for i in range(frames.shape[0]):
            out[i] = self._vec_from_bytes(frames[i].tobytes())
        return out


# --- real channels (lazy torch) ---------------------------------------------


# DINOv2 backbones, small → giant. Bigger = more accurate structure at more
# cost. Cache is namespaced per backbone (dino_cache_name), so switching one in
# means re-embedding DINO into its own namespace.
DINO_BACKBONES = (
    "dinov2_vits14",
    "dinov2_vitb14",
    "dinov2_vitl14",
    "dinov2_vitg14",
    "dinov3_vitl16",       # DINOv3 (2025): sharper features, same role — try it in the Lab first
    "dinov3_vith16plus",
    "siglip2_so400m",      # image-text models (open weights): what a frame shows, not only how it looks
    "pe_core_l",
)

# image-text backbones through open_clip (Hugging Face hub, no licence or token)
OPENCLIP_BACKBONES = {
    "siglip2_so400m": ("hf-hub:timm/ViT-SO400M-16-SigLIP2-384", "SigLIP 2 So400m"),
    "pe_core_l": ("hf-hub:timm/PE-Core-L-14-336", "Perception Encoder L"),
}

# DINOv3 weights live on Hugging Face behind Meta's licence: accept it on the
# model page once, then give the container a read token (env HF_TOKEN).
DINOV3_REPOS = {
    "dinov3_vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "dinov3_vith16plus": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
}
DINOV3_DIMS = {"dinov3_vitl16": 1024, "dinov3_vith16plus": 1280}


def dino_cache_name(model_name: str) -> str:
    """Cache subdir for a DINOv2 backbone. The small backbone keeps the legacy
    "dinov2" name (backward compatible); bigger backbones get their own dir so
    their different-dim vectors never collide (e.g. "dinov2-vitb14")."""
    if model_name in ("dinov2_vits14", "dinov2"):
        return "dinov2"
    if model_name in OPENCLIP_BACKBONES:
        return model_name.replace("_", "-")
    if model_name.startswith("dinov3_"):
        return "dinov3-" + model_name.replace("dinov3_", "").replace("_", "-")
    return "dinov2-" + model_name.replace("dinov2_", "").replace("_", "-")


def dino_label(model_name: str) -> str:
    """"dinov3_vitl16" → "DINOv3 ViT-L/16" for people."""
    if model_name in OPENCLIP_BACKBONES:
        return OPENCLIP_BACKBONES[model_name][1]
    fam, _, arch = model_name.partition("_")
    arch = arch.replace("vit", "").replace("16plus", "+/16").upper()
    for n in ("14", "16"):
        if arch.endswith(n) and "/" not in arch:
            arch = arch[: -len(n)] + "/" + n
    return f"{fam.replace('dinov', 'DINOv')} ViT-{arch}"


class DinoV3Unavailable(RuntimeError):
    """The DINOv3 weights couldn't be fetched — usually the licence or token."""


class DinoV2Embedder(Embedder):
    """DINOv2 ViT features (CLS token). Backbone size is configurable."""

    raw_resize = 256  # matches transforms.Resize(256)
    raw_crop = 224  # matches transforms.CenterCrop(224)
    patch = 14
    _MEAN = (0.485, 0.456, 0.406)
    _STD = (0.229, 0.224, 0.225)

    def __init__(self, model_name: str = "dinov2_vits14", device: str | None = None):
        import torch  # lazy

        self._torch = torch
        self.name = dino_cache_name(model_name)  # cache namespaced by backbone
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        gpu_fast_math(torch)
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.eval().to(self.device)
        self.dim = int(self.model.embed_dim)
        self._build_transform()
        # normalization constants resident on the device for the raw path
        self._mean_t = torch.tensor(self._MEAN, device=self.device).view(1, 3, 1, 1)
        self._std_t = torch.tensor(self._STD, device=self.device).view(1, 3, 1, 1)

    def _build_transform(self) -> None:
        from torchvision import transforms  # lazy

        self.transform = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )

    def _map(self, t):
        return self.model.forward_features((t - self._mean_t) / self._std_t)["x_norm_patchtokens"]

    def embed_images(self, images: Sequence["Image"]) -> np.ndarray:
        torch = self._torch
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = torch.stack([self.transform(im.convert("RGB")) for im in images])
        with torch.inference_mode(), autocast_for(torch, self.device):
            feats = self.model(batch.to(self.device)).float()
        feats = torch.nn.functional.normalize(feats, dim=1)
        return feats.cpu().numpy().astype(np.float32)

    def embed_array(self, frames: np.ndarray) -> np.ndarray:
        """Raw path: uint8 (n, 224, 224, 3) → normalize on device → model, under
        bf16 autocast (2–3× the fp32 throughput on a modern GPU; the vectors agree
        to about 1e-3, far inside what a cosine search can tell apart)."""
        torch = self._torch
        if frames.shape[0] == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        t = torch.from_numpy(np.ascontiguousarray(frames))
        with torch.inference_mode(), autocast_for(torch, self.device):
            t = t.to(self.device, non_blocking=True)
            t = t.permute(0, 3, 1, 2).float().div_(255.0)
            t = (t - self._mean_t) / self._std_t
            feats = self.model(t).float()
            feats = torch.nn.functional.normalize(feats, dim=1)
        return feats.cpu().numpy().astype(np.float32)


class DinoV3Embedder(DinoV2Embedder):
    """DINOv3 ViT features (the pooled CLS token) through Hugging Face
    transformers, fp16 on a GPU. Same preprocessing and API as DINOv2, so the
    raw ffmpeg pipeline, the cache and everything downstream are unchanged."""

    patch = 16

    def _whole(self, t):
        return self._forward((t - self._mean_t) / self._std_t)

    def _map(self, t):                        # the squares come after the summary and a few helpers
        out = self.model(pixel_values=((t - self._mean_t) / self._std_t).to(self._dtype)).last_hidden_state
        return out[:, 1 + int(getattr(self.model.config, "num_register_tokens", 0)):]

    def __init__(self, model_name: str = "dinov3_vitl16", device: str | None = None):
        import torch  # lazy

        try:
            from transformers import AutoModel
        except ImportError as exc:  # pragma: no cover — the image ships it
            raise DinoV3Unavailable("DINOv3 needs the transformers package (pip install 'transformers>=4.56')") from exc
        if model_name not in DINOV3_REPOS:
            raise ValueError(f"unknown DINOv3 backbone: {model_name}")
        self._torch = torch
        self.name = dino_cache_name(model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # DINOv3's activations outgrow float16 (they overflow to inf, and the frame's
        # vector comes out NaN): bfloat16 keeps float32's range at half the memory;
        # a GPU without it runs float32
        bf16 = self.device.startswith("cuda") and bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        self._dtype = torch.bfloat16 if bf16 else torch.float32
        self._half = bf16
        repo = DINOV3_REPOS[model_name]
        try:
            m = AutoModel.from_pretrained(repo, torch_dtype=self._dtype)
        except OSError as exc:
            raise DinoV3Unavailable(
                f"couldn't fetch {repo}: accept Meta's DINOv3 licence on huggingface.co/{repo} "
                f"and set the container's HF_TOKEN to a read token ({exc.__class__.__name__})") from exc
        self.model = m.eval().to(self.device)
        self.dim = int(m.config.hidden_size)
        self._build_transform()
        self._mean_t = torch.tensor(self._MEAN, device=self.device).view(1, 3, 1, 1)
        self._std_t = torch.tensor(self._STD, device=self.device).view(1, 3, 1, 1)

    def _forward(self, x):
        torch = self._torch
        out = self.model(pixel_values=x.to(self._dtype))
        feats = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
        feats = feats.float()
        bad = ~torch.isfinite(feats).all(dim=1)
        if bool(bad.any()):                      # never let a NaN frame into the cache
            feats[bad] = 0.0
        return torch.nn.functional.normalize(feats, dim=1)

    def embed_images(self, images: Sequence["Image"]) -> np.ndarray:
        torch = self._torch
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = torch.stack([self.transform(im.convert("RGB")) for im in images])
        with torch.no_grad():
            feats = self._forward(batch.to(self.device))
        return feats.cpu().numpy().astype(np.float32)

    def embed_array(self, frames: np.ndarray) -> np.ndarray:
        torch = self._torch
        if frames.shape[0] == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        t = torch.from_numpy(np.ascontiguousarray(frames))
        with torch.no_grad():
            t = t.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
            feats = self._forward((t - self._mean_t) / self._std_t)
        return feats.cpu().numpy().astype(np.float32)


class RadioUnavailable(RuntimeError):
    """C-RADIOv4 couldn't be fetched."""


# C-RADIOv4 (NVIDIA, 2026): one model taught by SigLIP 2, DINOv3 and SAM 3. It ships its own
# Python next to the weights. That was read at this revision, and only this revision is ever run.
RADIO_REPO = "nvidia/C-RADIOv4-SO400M"
RADIO_REVISION = "c0457f5dc26ca145f954cd4fc5bb6114e5705ad8"


class RadioEmbedder(Embedder):
    """C-RADIOv4: its summary of the whole frame. It has no middle-square path."""

    patch = 16

    def __init__(self, device: str | None = None):
        import torch  # lazy
        from transformers import AutoModel

        self._torch = torch
        self.name = "c-radiov4-so400m"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        gpu_fast_math(torch)
        try:
            m = AutoModel.from_pretrained(RADIO_REPO, revision=RADIO_REVISION, code_revision=RADIO_REVISION, trust_remote_code=True)
        except Exception as exc:  # noqa: BLE001 — no network, or a library too new for its code: say which
            raise RadioUnavailable(f"couldn't load {RADIO_REPO}: {type(exc).__name__}: {str(exc)[:300]}") from exc
        self.model = m.eval().to(self.device)
        with torch.no_grad():
            self.dim = int(self._whole(torch.zeros(1, 3, 224, 224, device=self.device)).shape[1])

    def embed_images(self, images: Sequence["Image"]) -> np.ndarray:
        return self.embed_whole(images, 416)

    def _whole(self, t):                      # it does its own colour scaling
        out = self.model(t)
        return (out[0] if isinstance(out, (tuple, list)) else out.summary).flatten(1)


CLAP_REPO = "laion/larger_clap_general"


class ClapAudioEmbedder:
    """CLAP: sound and words in one space (Hugging Face transformers, open
    weights). `embed_audio` takes mono float32 blocks at `sr`; `embed_text`
    takes prompts like "moaning" or "music". Both return unit vectors."""

    name = "clap-audio"

    def __init__(self, repo: str = CLAP_REPO, device: str | None = None):
        import torch  # lazy
        from transformers import ClapModel, ClapProcessor

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = ClapProcessor.from_pretrained(repo)
        self.model = ClapModel.from_pretrained(repo).eval().to(self.device)
        self.sr = int(self.processor.feature_extractor.sampling_rate)
        self.dim = int(self.model.config.projection_dim)

    def _norm(self, feats) -> np.ndarray:
        feats = self._torch.nn.functional.normalize(feats.float(), dim=1)
        return feats.cpu().numpy().astype(np.float32)

    def _embeds(self, out, kind: str):
        """The projected embeddings from get_{audio,text}_features. Older transformers
        return the tensor; newer ones return an output object (pooled output, maybe
        before the projection into the shared sound/words space)."""
        torch = self._torch
        if torch.is_tensor(out):
            return out
        feats = None
        for name in (f"{kind}_embeds", "pooler_output"):
            v = getattr(out, name, None)
            if v is not None:
                feats = v
                break
        if feats is None:
            h = getattr(out, "last_hidden_state", None)
            if h is None:
                h = out[0]
            feats = h.mean(dim=1) if h.dim() == 3 else h
        proj = getattr(self.model, f"{kind}_projection", None)
        if feats.shape[-1] != self.dim and proj is not None:   # not projected yet: same space as the other side
            feats = proj(feats)
        return feats

    def embed_audio(self, blocks: Sequence[np.ndarray]) -> np.ndarray:
        if not blocks:
            return np.zeros((0, self.dim), np.float32)
        arrs = [np.asarray(b, np.float32) for b in blocks]
        # the feature extractor directly: the processor's own call has renamed its audio
        # argument across transformers versions (audios= / audio=), the extractor hasn't
        inputs = self.processor.feature_extractor(arrs, sampling_rate=self.sr, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items() if hasattr(v, "to")}
        torch = self._torch
        with getattr(torch, "inference_mode", torch.no_grad)(), autocast_for(torch, self.device):
            out = self._embeds(self.model.get_audio_features(**inputs), "audio")
            return self._norm(out.float() if hasattr(out, "float") else out)

    def embed_text(self, prompts: Sequence[str]) -> np.ndarray:
        inputs = self.processor(text=list(prompts), return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items() if hasattr(v, "to")}
        with self._torch.no_grad():
            return self._norm(self._embeds(self.model.get_text_features(**inputs), "text"))

    def text_only(self) -> "ClapAudioEmbedder":
        """Drop the audio tower: sound search only ever asks for text vectors, so the
        instance kept for it holds the text tower alone (the audio side is the bulk)."""
        for name in ("audio_model", "audio_projection"):
            part = getattr(self.model, name, None)
            if part is not None:
                try:
                    setattr(self.model, name, None)
                    del part
                except Exception:  # noqa: BLE001
                    pass
        free_gpu()
        return self


class MotionUnavailable(RuntimeError):
    """The V-JEPA 2.1 video encoder couldn't be loaded (network, torch.hub)."""


VJEPA_ENTRY = "vjepa2_1_vit_large_384"
# Meta's hub code currently points its weights at http://localhost:8300 (a dev
# override left in src/hub/backbones.py, facebookresearch/vjepa2 issue #174), so
# Peaks fetches the checkpoint from the real host into torch.hub's cache first —
# the loader then finds it there and never asks localhost.
VJEPA_URL = "https://dl.fbaipublicfiles.com/vjepa2/"
VJEPA_WEIGHTS = {"vjepa2_1_vit_large_384": "vjepa2_1_vitl_dist_vitG_384.pt"}


def _ensure_vjepa_weights(torch, entry: str, log=None) -> None:
    """Put the entry's checkpoint in torch.hub's checkpoint cache (once)."""
    from pathlib import Path

    name = VJEPA_WEIGHTS.get(entry)
    if not name:
        return
    dest = Path(torch.hub.get_dir()) / "checkpoints" / name
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if log:
        log(f"fetching V-JEPA 2.1 weights ({name}, one time, ~1 GB)…")
    try:
        torch.hub.download_url_to_file(VJEPA_URL + name, str(dest), progress=False)
    except Exception as exc:  # noqa: BLE001
        raise MotionUnavailable(f"couldn't fetch the V-JEPA 2.1 weights {VJEPA_URL + name}: {exc} — check the "
                                f"container can reach dl.fbaipublicfiles.com") from exc


class MotionEmbedder:
    """V-JEPA 2.1 (Meta, self-supervised video): a clip of 16 frames → one
    vector of how it moves. Loaded through torch.hub like DINOv2 (weights cached
    in TORCH_HOME); fp16 on a GPU. Tokens are mean-pooled, then L2-normalised."""

    name = "vjepa21-l"
    size = 384
    _MEAN = (0.485, 0.456, 0.406)
    _STD = (0.229, 0.224, 0.225)

    def __init__(self, entry: str = VJEPA_ENTRY, device: str | None = None, log=None):
        import torch  # lazy

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        _ensure_vjepa_weights(torch, entry, log)
        try:
            out = torch.hub.load("facebookresearch/vjepa2", entry)
        except Exception as exc:  # noqa: BLE001 — network, missing deps, a renamed entry…
            hint = (f" (the weights {VJEPA_WEIGHTS[entry]} are already in torch.hub's cache, so this is the hub "
                    f"code itself — Meta's repo may have changed)" if entry in VJEPA_WEIGHTS else "")
            raise MotionUnavailable(f"couldn't load V-JEPA 2.1 ({entry}) through torch.hub: {exc}{hint}") from exc
        enc = out[0] if isinstance(out, (tuple, list)) else out      # some entries return (encoder, predictor)
        # mixed precision through autocast, not a half-precision model: parts of the
        # encoder (positions, attention) compute in float32, and a .half() model makes
        # query/key and value disagree on dtype
        self._half = self.device.startswith("cuda")
        self.model = enc.eval().to(self.device)
        self.dim = int(getattr(enc, "embed_dim", 0) or 1024)
        self._mean = torch.tensor(self._MEAN, device=self.device).view(1, 3, 1, 1, 1)
        self._std = torch.tensor(self._STD, device=self.device).view(1, 3, 1, 1, 1)

    def embed_clips(self, clips: Sequence[Sequence["Image"]]) -> np.ndarray:
        """Clips of equal length, each a list of size×size frames → (n, dim)."""
        torch = self._torch
        if not clips:
            return np.zeros((0, self.dim), np.float32)
        arr = np.stack([np.stack([np.asarray(im.convert("RGB").resize((self.size, self.size)), np.uint8)
                                  for im in clip]) for clip in clips])            # (B, T, H, W, C)
        x = torch.from_numpy(arr).to(self.device).permute(0, 4, 1, 2, 3).float().div_(255.0)   # (B, C, T, H, W)
        x = (x - self._mean) / self._std
        import contextlib

        amp = torch.autocast("cuda", dtype=torch.float16) if self._half else contextlib.nullcontext()
        with torch.no_grad(), amp:
            out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.dim() == 3:                                    # (B, tokens, D) → pooled
            out = out.mean(dim=1)
        out = torch.nn.functional.normalize(out.float(), dim=1)
        self.dim = int(out.shape[1])
        return out.cpu().numpy().astype(np.float32)


class OpenClipVisualEmbedder(Embedder):
    """An image-text model (SigLIP 2, Perception Encoder) as the visual backbone,
    through open_clip from the Hugging Face hub. Input size and normalisation come
    from the model's own preprocessing config; bfloat16 on a GPU that has it
    (float32 otherwise — never float16, whose range big ViTs overflow)."""

    def __init__(self, model_name: str, device: str | None = None):
        import torch  # lazy

        if model_name not in OPENCLIP_BACKBONES:
            raise ValueError(f"unknown image-text backbone: {model_name}")
        hub, label = OPENCLIP_BACKBONES[model_name]
        try:
            import open_clip  # lazy
            model, _, preprocess = open_clip.create_model_and_transforms(hub)
        except Exception as exc:  # noqa: BLE001 — old open_clip / no network: say which
            raise RuntimeError(
                f"couldn't load {label} ({hub}): {exc.__class__.__name__}: {exc} — it needs a recent "
                "open_clip (pip install -U 'open_clip_torch>=3.1' 'timm>=1.0.15') and network access "
                "to Hugging Face once") from exc
        self._torch = torch
        self.name = dino_cache_name(model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        bf16 = self.device.startswith("cuda") and bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        self._dtype = torch.bfloat16 if bf16 else torch.float32
        self.model = model.eval().to(self.device, dtype=self._dtype)
        self.preprocess = preprocess
        cfg = getattr(getattr(model, "visual", None), "preprocess_cfg", None) or {}
        size = cfg.get("size") or getattr(getattr(model, "visual", None), "image_size", 224)
        size = int(size[0] if isinstance(size, (tuple, list)) else size)
        self.raw_resize = self.raw_crop = size
        mean = tuple(cfg.get("mean") or (0.5, 0.5, 0.5))
        std = tuple(cfg.get("std") or (0.5, 0.5, 0.5))
        self._mean_t = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self._std_t = torch.tensor(std, device=self.device).view(1, 3, 1, 1)
        with torch.no_grad():
            probe = self.model.encode_image(torch.zeros(1, 3, size, size, device=self.device, dtype=self._dtype))
        self.dim = int(probe.shape[1])

    def _encode(self, x):
        torch = self._torch
        feats = self.model.encode_image(x.to(self._dtype)).float()
        bad = ~torch.isfinite(feats).all(dim=1)
        if bool(bad.any()):                      # never let a broken frame into the cache
            feats[bad] = 0.0
        return torch.nn.functional.normalize(feats, dim=1)

    def embed_images(self, images: Sequence["Image"]) -> np.ndarray:
        torch = self._torch
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = torch.stack([self.preprocess(im.convert("RGB")) for im in images])
        with torch.no_grad():
            feats = self._encode(batch.to(self.device))
        return feats.cpu().numpy().astype(np.float32)

    def embed_array(self, frames: np.ndarray) -> np.ndarray:
        torch = self._torch
        if frames.shape[0] == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        t = torch.from_numpy(np.ascontiguousarray(frames))
        with torch.no_grad():
            t = t.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
            feats = self._encode((t - self._mean_t) / self._std_t)
        return feats.cpu().numpy().astype(np.float32)


def free_gpu() -> None:
    """Hand GPU memory a finished job held back to the device, so the next job —
    and ffmpeg's own CUDA decoders — find it free. A no-op without torch/CUDA."""
    import gc
    import sys

    gc.collect()
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def make_dino(model_name: str = "dinov2_vits14", device: str | None = None) -> Embedder:
    """The visual channel for a backbone name — DINOv2 via torch.hub, DINOv3 via
    transformers, the image-text models (SigLIP 2, Perception Encoder) via open_clip."""
    if model_name in OPENCLIP_BACKBONES:
        return OpenClipVisualEmbedder(model_name, device=device)
    if model_name.startswith("dinov3_"):
        return DinoV3Embedder(model_name, device=device)
    return DinoV2Embedder(model_name, device=device)


def clip_cache_name(model_name: str) -> str:
    """Cache subdir for a CLIP variant. ViT-B-32 keeps the legacy "clip" name
    (backward compatible); every other variant gets its own dir so their
    different-dim vectors never collide (e.g. "clip-vit-l-14")."""
    if model_name == "ViT-B-32":
        return "clip"
    slug = model_name.lower().replace("/", "-").replace(" ", "")
    return f"clip-{slug}"


# The open_clip pretrained weights that pair with each variant, so the GUI can
# offer a bare variant name and we resolve the matching checkpoint for it.
_CLIP_PRETRAINED = {
    "ViT-B-32": "laion2b_s34b_b79k",
    "ViT-L-14": "laion2b_s32b_b82k",
    "ViT-H-14": "laion2b_s32b_b79k",
}


def default_pretrained(model_name: str) -> str:
    """Default open_clip checkpoint for a CLIP variant (falls back to the
    ViT-L-14 laion2b weights for anything unlisted)."""
    return _CLIP_PRETRAINED.get(model_name, "laion2b_s32b_b82k")


class ClipEmbedder(Embedder):
    """OpenCLIP image embedder. Also exposes text embedding for open-vocab
    attribute scoring (e.g. "high heels") used by attribute profiles later.
    """

    raw_resize = 224  # open_clip preprocess: Resize(224) + CenterCrop(224)
    raw_crop = 224
    patch = 14
    _MEAN = (0.48145466, 0.4578275, 0.40821073)  # CLIP normalization
    _STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(
        self,
        model_name: str = "ViT-L-14",
        pretrained: str = "laion2b_s32b_b82k",
        device: str | None = None,
    ):
        import open_clip  # lazy
        import torch  # lazy

        self._torch = torch
        self.name = clip_cache_name(model_name)  # cache namespaced by variant
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        gpu_fast_math(torch)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model.eval().to(self.device)
        self.patch = {"ViT-B-32": 32, "ViT-L-14": 14, "ViT-H-14": 14}.get(model_name, 0)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        with torch.no_grad():
            # tokens must follow the model onto its device (CUDA crash otherwise)
            dummy = self.model.encode_text(self.tokenizer(["x"]).to(self.device))
        self.dim = int(dummy.shape[1])
        self._mean_t = torch.tensor(self._MEAN, device=self.device).view(1, 3, 1, 1)
        self._std_t = torch.tensor(self._STD, device=self.device).view(1, 3, 1, 1)

    def embed_images(self, images: Sequence["Image"]) -> np.ndarray:
        torch = self._torch
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = torch.stack([self.preprocess(im.convert("RGB")) for im in images])
        with torch.inference_mode(), autocast_for(torch, self.device):
            feats = self.model.encode_image(batch.to(self.device)).float()
        feats = torch.nn.functional.normalize(feats, dim=1)
        return feats.cpu().numpy().astype(np.float32)

    def embed_array(self, frames: np.ndarray) -> np.ndarray:
        """Raw path: uint8 (n, 224, 224, 3) → normalize on device → model (bf16 autocast)."""
        torch = self._torch
        if frames.shape[0] == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        t = torch.from_numpy(np.ascontiguousarray(frames))
        with torch.inference_mode(), autocast_for(torch, self.device):
            t = t.to(self.device, non_blocking=True)
            t = t.permute(0, 3, 1, 2).float().div_(255.0)
            t = (t - self._mean_t) / self._std_t
            feats = self.model.encode_image(t).float()
            feats = torch.nn.functional.normalize(feats, dim=1)
        return feats.cpu().numpy().astype(np.float32)

    def _whole(self, t):
        """CLIP knows where things are only on its own square grid: that grid is stretched
        to the frame's for the call, then put back."""
        torch, v = self._torch, self.model.visual
        own = v.positional_embedding
        side, h, w = round((own.shape[0] - 1) ** 0.5), t.shape[2] // self.patch, t.shape[3] // self.patch
        grid = own[1:].reshape(1, side, side, -1).permute(0, 3, 1, 2).float()
        grid = torch.nn.functional.interpolate(grid, size=(h, w), mode="bicubic", align_corners=False)
        new = torch.cat([own[:1], grid.permute(0, 2, 3, 1).reshape(h * w, -1).to(own.dtype)])
        try:
            v.positional_embedding = torch.nn.Parameter(new, requires_grad=False)
            return self.model.encode_image((t - self._mean_t) / self._std_t)
        finally:
            v.positional_embedding = own

    def embed_text(self, prompts: Sequence[str]) -> np.ndarray:
        torch = self._torch
        tokens = self.tokenizer(list(prompts))
        with torch.inference_mode(), autocast_for(torch, self.device):
            feats = self.model.encode_text(tokens.to(self.device)).float()
        feats = torch.nn.functional.normalize(feats, dim=1)
        return feats.cpu().numpy().astype(np.float32)

    def text_only(self) -> "ClipEmbedder":
        """Drop the image tower: a text-search instance keeps a few hundred MB
        resident instead of the whole ViT (gigabytes) while it idles."""
        vis = getattr(self.model, "visual", None)
        if vis is not None:
            try:
                self.model.visual = None
                del vis
            except Exception:  # noqa: BLE001
                pass
        free_gpu()
        return self


_REGISTRY = {
    "fake": FakeEmbedder,
    "dino": make_dino,
    "dinov2": make_dino,
    "clip": ClipEmbedder,
}


# Canonical embedder name == the cache subdirectory it writes to. Lets train/
# score resolve the cache without instantiating a (torch-heavy) embedder.
_CANONICAL = {"fake": "fake", "dino": "dinov2", "dinov2": "dinov2", "clip": "clip"}


def canonical_name(alias: str) -> str:
    key = alias.lower()
    if key not in _CANONICAL:
        raise ValueError(f"unknown embedder {alias!r}; choices: {sorted(_REGISTRY)}")
    return _CANONICAL[key]


def model_cache_name(alias: str, cfg_embedding) -> str:
    """Backbone-aware cache name for a channel: resolves dino/clip to the dir
    for the *configured* variant (so bigger models get their own namespace)."""
    key = alias.lower()
    if key in ("dino", "dinov2"):
        return dino_cache_name(getattr(cfg_embedding, "dino_model", "dinov2_vits14"))
    if key == "clip":
        return clip_cache_name(getattr(cfg_embedding, "clip_model", "ViT-B-32"))
    return canonical_name(alias)


def gpu_fast_math(torch) -> None:
    """TF32 matmuls on Ampere+ (once): the same accuracy class as bf16 inference,
    at up to 2× the fp32 speed for anything left in fp32."""
    if getattr(torch, "_peaks_fast", False):
        return
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:  # noqa: BLE001
        pass
    torch._peaks_fast = True


def autocast_for(torch, device: str):
    """bf16 autocast on CUDA (fp16 where bf16 isn't supported), nothing on CPU."""
    import contextlib

    if not str(device).startswith("cuda"):
        return contextlib.nullcontext()
    try:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    except Exception:  # noqa: BLE001
        dtype = torch.float16
    return torch.autocast("cuda", dtype=dtype)


def pick_batch(default: int, frame_bytes: int = 224 * 224 * 3 * 4, per_frame_work: int = 48) -> int:
    """A batch size from the GPU's free memory: `default` on CPU or when it can't
    be read; otherwise about a tenth of what's free, between default and 128.
    (`per_frame_work`: activations are tens of times the input for a ViT-L.)"""
    try:
        import torch

        if not torch.cuda.is_available():
            return default
        free, _ = torch.cuda.mem_get_info()
    except Exception:  # noqa: BLE001
        return default
    fit = int(free * 0.10 // (frame_bytes * per_frame_work))
    return max(int(default), min(128, fit))


def cap_cpu_threads() -> None:
    """torch's CPU pool takes about half the cores (once): a scoring or training
    burst in the web process must never starve Stash or the page you're on."""
    import os

    try:
        import torch
    except ImportError:
        return
    if getattr(torch, "_peaks_capped", False):
        return
    try:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    except Exception:  # noqa: BLE001
        pass
    torch._peaks_capped = True


def get_embedder(name: str, **kwargs) -> Embedder:
    cap_cpu_threads()
    key = name.lower()
    if key not in _REGISTRY:
        raise ValueError(f"unknown embedder {name!r}; choices: {sorted(_REGISTRY)}")
    return _REGISTRY[key](**kwargs)
