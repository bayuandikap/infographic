"""Clay image generation for Claymaker.

Real mode uses Z-Image-Turbo (Apache 2.0) quantized to 4-bit NF4 with
bitsandbytes. On a free Colab T4 the compute dtype is float32 because Turing has
no native bfloat16 support and plain float16 can produce black images (NaN
latents). Every generated image is checked for that failure. If Z-Image still
fails, the pipeline falls back to FLUX.2 klein 4B (Apache 2.0).

Mock mode draws clay-like placeholder art with Pillow. It does not import torch,
diffusers, or rembg, so it works in Cloud Shell without model downloads.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFilter, ImageStat

from content import Infographic

STYLE_SUFFIX = (
    "handmade plasticine clay object, claymation stop-motion style, soft studio light, "
    "visible fingerprints and tool marks, pastel colors, plain light background, "
    "single centered subject, simple composition, no text, no letters, no words, "
    "no numbers, no logos, no watermark, no border"
)
NEGATIVE_PROMPT = (
    "text, letters, typography, words, numbers, caption, label, logo, watermark, "
    "signature, frame, border, split image, collage, photo, 3d render"
)
DEFAULT_SEED = 42
DEFAULT_IMAGE_SIZE = 768
CACHE_VERSION = "art-v2"
ZIMAGE_MODEL = "Tongyi-MAI/Z-Image-Turbo"
FLUX_MODEL = "black-forest-labs/FLUX.2-klein-4B"

OOM_FIX = (
    "GPU memory ran out.\n"
    "FIX: In Colab, choose Runtime > Disconnect and delete runtime, then Run all again. "
    "Close other GPU notebooks. Keep the image size at 768. If it still fails, use "
    "--mock or set MOCK=True for layout work. A bigger paid GPU is not required for this project."
)


class ArtError(RuntimeError):
    """Base error for image generation."""


class ArtOOMError(ArtError):
    """The GPU ran out of memory."""


class BlackImageError(ArtError):
    """The model returned an all-black or almost uniform image."""


@dataclass
class ArtAssets:
    """Paths to transparent PNG art used by the layout."""

    header: Path
    sections: list[Path]
    backend: str = "mock"
    cache_hits: int = 0
    generated: int = 0
    prompts: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Prompts and cache keys
# ---------------------------------------------------------------------------


def build_prompt(visual: str) -> str:
    """Add the shared clay style suffix to one English visual description."""
    subject = " ".join(str(visual).split()).strip().rstrip(".")
    return f"{subject}, {STYLE_SUFFIX}"


def header_prompt(infographic: Infographic, topic: str | None = None) -> str:
    return build_prompt(infographic.header_prompt_subject(topic))


def cache_key(prompt: str, seed: int, width: int, height: int) -> str:
    payload = json.dumps(
        {
            "version": CACHE_VERSION,
            "prompt": prompt,
            "seed": seed,
            "width": width,
            "height": height,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _is_black_image(image: Image.Image) -> bool:
    """Detect black or near-uniform dark images, the known FP16 failure."""
    gray = image.convert("L")
    stat = ImageStat.Stat(gray)
    mean = float(stat.mean[0])
    stddev = float(stat.stddev[0])
    low, high = gray.getextrema()
    if high <= 5:
        return True
    if mean < 8.0 and stddev < 3.0:
        return True
    return False


def _clear_cuda() -> None:
    try:
        import gc

        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _is_oom(exc: BaseException) -> bool:
    if type(exc).__name__ in {"OutOfMemoryError", "CudaOutOfMemoryError"}:
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cuda error: out of memory" in text


# ---------------------------------------------------------------------------
# Real generators (imported lazily)
# ---------------------------------------------------------------------------


def _torch_dtype(torch: Any, name: str) -> Any:
    mapping = {
        "auto": "auto",
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ArtError(f"Unknown dtype: {name}. Use auto, float16, float32, or bfloat16.")
    return mapping[name]


def choose_dtype(torch: Any, requested: str = "auto") -> tuple[Any, str]:
    """Pick a compute dtype that is safe for the current GPU.

    T4 (compute capability 7.5) has no native bfloat16. Z-Image in plain float16
    can make black images on Turing. Float32 compute with 4-bit weights is the
    safe default on T4. Ada and newer GPUs use bfloat16.
    """
    if requested and requested != "auto":
        dtype = _torch_dtype(torch, requested)
        return dtype, str(dtype).replace("torch.", "")
    major = torch.cuda.get_device_capability()[0]
    if major >= 8:
        return torch.bfloat16, "bfloat16"
    return torch.float32, "float32"


def _gpu_memory_line() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_memory / 2**30
            return f"{name}, {total:.1f} GB VRAM"
    except Exception:
        pass
    return "unknown GPU"


class _ZImageGenerator:
    name = "zimage"

    def __init__(self, weights_dir: str | None = None, dtype_request: str = "auto"):
        self.weights_dir = weights_dir
        self.dtype_request = dtype_request
        self.pipe: Any = None
        self.torch: Any = None
        self.dtype_name = ""
        self.dtype: Any = None

    def load(self, requested_dtype: str | None = None) -> None:
        if self.pipe is not None:
            return
        try:
            import torch
            from diffusers import ZImagePipeline
            from diffusers.quantizers import PipelineQuantizationConfig
        except ImportError as exc:
            raise ArtError(
                "GPU packages are missing. In Colab run the install cell. "
                "Do not use real mode in Cloud Shell; use --mock there."
            ) from exc
        if not torch.cuda.is_available():
            raise ArtError(
                "No GPU is available.\n"
                "FIX: In Colab choose Runtime > Change runtime type > T4 GPU, then Run all. "
                "For local checks without a GPU, use --mock (or MOCK=True in the notebook)."
            )
        self.torch = torch
        self.dtype, self.dtype_name = choose_dtype(torch, requested_dtype or self.dtype_request)
        print(
            f"[art] Loading {ZIMAGE_MODEL} in 4-bit NF4 (compute {self.dtype_name}) on {_gpu_memory_line()}...",
            flush=True,
        )
        quant = PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            components_to_quantize=["transformer", "text_encoder"],
            quant_kwargs={
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_compute_dtype": self.dtype,
            },
        )
        kwargs: dict[str, Any] = {
            "torch_dtype": self.dtype,
            "quantization_config": quant,
        }
        if self.weights_dir:
            kwargs["cache_dir"] = self.weights_dir
        try:
            self.pipe = ZImagePipeline.from_pretrained(ZIMAGE_MODEL, **kwargs)
            try:
                self.pipe.vae.enable_tiling()
            except Exception:
                pass
            self.pipe.to("cuda")
            self.pipe.set_progress_bar_config(disable=True)
        except Exception as exc:
            self.close()
            if _is_oom(exc):
                raise ArtOOMError(OOM_FIX) from exc
            raise ArtError(f"Could not load Z-Image-Turbo: {exc}") from exc
        print("[art] Z-Image-Turbo is ready.", flush=True)

    def generate(self, prompt: str, seed: int, width: int, height: int) -> Image.Image:
        self.load()
        torch = self.torch
        try:
            with torch.inference_mode():
                image = self.pipe(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    height=height,
                    width=width,
                    num_inference_steps=8,
                    guidance_scale=0.0,
                    generator=torch.Generator("cuda").manual_seed(seed),
                ).images[0]
        except Exception as exc:
            if _is_oom(exc):
                self.close()
                raise ArtOOMError(OOM_FIX) from exc
            raise ArtError(f"Z-Image-Turbo generation failed: {exc}") from exc
        return image.convert("RGB")

    def close(self) -> None:
        self.pipe = None
        _clear_cuda()


class _FluxKleinGenerator:
    name = "flux2-klein-4b"

    def __init__(self, weights_dir: str | None = None, dtype_request: str = "auto"):
        self.weights_dir = weights_dir
        self.dtype_request = dtype_request
        self.pipe: Any = None
        self.torch: Any = None
        self.dtype_name = ""
        self.dtype: Any = None

    def load(self, requested_dtype: str | None = None) -> None:
        if self.pipe is not None:
            return
        try:
            import torch
            from diffusers import Flux2KleinPipeline
            from diffusers.quantizers import PipelineQuantizationConfig
        except ImportError as exc:
            raise ArtError(
                "FLUX.2 klein needs diffusers 0.43 or newer. In Colab rerun the install cell."
            ) from exc
        if not torch.cuda.is_available():
            raise ArtError("No GPU is available for FLUX.2 klein fallback.")
        self.torch = torch
        self.dtype, self.dtype_name = choose_dtype(torch, requested_dtype or self.dtype_request)
        print(
            f"[art] Loading fallback {FLUX_MODEL} in 4-bit NF4 (compute {self.dtype_name})...",
            flush=True,
        )
        kwargs: dict[str, Any] = {"torch_dtype": self.dtype}
        if self.weights_dir:
            kwargs["cache_dir"] = self.weights_dir

        # First try the small 4-bit build. Some diffusers versions may not map
        # the text encoder name; then try normal loading with CPU offload.
        try:
            quant = PipelineQuantizationConfig(
                quant_backend="bitsandbytes_4bit",
                components_to_quantize=["transformer", "text_encoder"],
                quant_kwargs={
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_use_double_quant": True,
                    "bnb_4bit_compute_dtype": self.dtype,
                },
            )
            self.pipe = Flux2KleinPipeline.from_pretrained(
                FLUX_MODEL, quantization_config=quant, **kwargs
            )
            try:
                self.pipe.vae.enable_tiling()
            except Exception:
                pass
            self.pipe.to("cuda")
        except Exception as first_exc:
            self.close()
            if _is_oom(first_exc):
                raise ArtOOMError(OOM_FIX) from first_exc
            print(
                "[art] 4-bit fallback load failed; trying the standard build with CPU offload.",
                flush=True,
            )
            try:
                self.pipe = Flux2KleinPipeline.from_pretrained(FLUX_MODEL, **kwargs)
                try:
                    self.pipe.vae.enable_tiling()
                except Exception:
                    pass
                self.pipe.enable_model_cpu_offload()
            except Exception as exc:
                self.close()
                if _is_oom(exc):
                    raise ArtOOMError(OOM_FIX) from exc
                raise ArtError(f"Could not load FLUX.2 klein 4B fallback: {exc}") from exc
        try:
            self.pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass
        print("[art] FLUX.2 klein fallback is ready.", flush=True)

    def generate(self, prompt: str, seed: int, width: int, height: int) -> Image.Image:
        self.load()
        torch = self.torch
        try:
            with torch.inference_mode():
                image = self.pipe(
                    prompt=prompt,
                    height=height,
                    width=width,
                    num_inference_steps=4,
                    guidance_scale=1.0,
                    generator=torch.Generator("cuda").manual_seed(seed),
                ).images[0]
        except Exception as exc:
            if _is_oom(exc):
                self.close()
                raise ArtOOMError(OOM_FIX) from exc
            raise ArtError(f"FLUX.2 klein fallback generation failed: {exc}") from exc
        return image.convert("RGB")

    def close(self) -> None:
        self.pipe = None
        _clear_cuda()


class _GeneratorChain:
    """Try Z-Image-Turbo, retry in float32 after black images, then FLUX."""

    def __init__(
        self,
        backend: str = "auto",
        weights_dir: str | None = None,
        dtype: str = "auto",
    ):
        if backend not in {"auto", "zimage", "flux"}:
            raise ArtError("Unknown backend. Use auto, zimage, or flux.")
        self.backend = backend
        self.weights_dir = weights_dir
        self.dtype = dtype
        self.zimage: _ZImageGenerator | None = None
        self.flux: _FluxKleinGenerator | None = None
        self.failed_backends: set[str] = set()
        self.used_backends: set[str] = set()

    def _try_zimage(self, prompt: str, seed: int, width: int, height: int) -> Image.Image:
        if self.zimage is None:
            self.zimage = _ZImageGenerator(self.weights_dir, self.dtype)
        try:
            image = self.zimage.generate(prompt, seed, width, height)
            self.used_backends.add("zimage")
            return image
        except BlackImageError:
            raise
        except ArtOOMError:
            self.zimage.close()
            self.zimage = None
            raise

    def generate(self, prompt: str, seed: int, width: int, height: int) -> tuple[Image.Image, str]:
        want_z = self.backend in {"auto", "zimage"}
        want_flux = self.backend in {"auto", "flux"}
        errors: list[str] = []

        if want_z and "zimage" not in self.failed_backends:
            for attempt in range(2):
                try:
                    image = self._try_zimage(prompt, seed, width, height)
                    if _is_black_image(image):
                        raise BlackImageError(
                            "Z-Image-Turbo returned a black image (likely FP16 overflow)."
                        )
                    return image, "zimage"
                except BlackImageError as exc:
                    errors.append(str(exc))
                    dtype_name = self.zimage.dtype_name if self.zimage else ""
                    if attempt == 0 and self.dtype != "float32" and dtype_name != "float32":
                        print(
                            "[art] Black image detected. Reloading Z-Image-Turbo with float32 compute.",
                            flush=True,
                        )
                        if self.zimage:
                            self.zimage.close()
                        self.zimage = None
                        self.dtype = "float32"
                        continue
                    print("[art] Z-Image-Turbo keeps returning black images.", flush=True)
                    if self.zimage:
                        self.zimage.close()
                    self.zimage = None
                    self.failed_backends.add("zimage")
                    break
                except ArtOOMError as exc:
                    errors.append(str(exc))
                    print("[art] Z-Image-Turbo ran out of memory.", flush=True)
                    self.failed_backends.add("zimage")
                    break
                except ArtError as exc:
                    errors.append(str(exc))
                    print(f"[art] Z-Image-Turbo failed: {exc}", flush=True)
                    if self.zimage:
                        self.zimage.close()
                    self.zimage = None
                    self.failed_backends.add("zimage")
                    break

        if want_flux and self.backend != "zimage":
            print("[art] Trying FLUX.2 klein 4B fallback...", flush=True)
            try:
                if self.flux is None:
                    self.flux = _FluxKleinGenerator(self.weights_dir, self.dtype)
                image = self.flux.generate(prompt, seed, width, height)
                if _is_black_image(image):
                    raise BlackImageError("FLUX.2 klein returned a black image.")
                self.used_backends.add("flux")
                return image, "flux"
            except ArtError as exc:
                errors.append(str(exc))
                if self.flux:
                    self.flux.close()
                self.flux = None
                if isinstance(exc, ArtOOMError):
                    raise ArtOOMError(OOM_FIX) from exc

        detail = "\n".join(errors[-3:]) if errors else "No backend could generate the image."
        if self.backend == "zimage":
            raise ArtError(
                "Z-Image-Turbo failed and the FLUX fallback was disabled.\n" + detail
            )
        raise ArtError(
            "All image backends failed (Z-Image-Turbo and FLUX.2 klein 4B).\n"
            + detail
            + "\nFIX: Restart the Colab runtime, run the install cell and all cells again. "
            "If memory is low, close other notebooks."
        )

    def close(self) -> None:
        if self.zimage:
            self.zimage.close()
            self.zimage = None
        if self.flux:
            self.flux.close()
            self.flux = None


# ---------------------------------------------------------------------------
# Background removal and cache
# ---------------------------------------------------------------------------


def _crop_to_alpha(image: Image.Image, margin_ratio: float = 0.04) -> Image.Image:
    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    bbox = alpha.getbbox()
    if not bbox:
        return rgba
    cropped = rgba.crop(bbox)
    margin = int(max(cropped.size) * margin_ratio)
    out = Image.new("RGBA", (cropped.width + 2 * margin, cropped.height + 2 * margin), (0, 0, 0, 0))
    out.alpha_composite(cropped, (margin, margin))
    return out


def remove_background(image: Image.Image) -> Image.Image:
    """Remove the plain studio background with rembg and crop to the object."""
    try:
        from rembg import remove
    except ImportError as exc:
        raise ArtError(
            "rembg is missing. In Colab rerun the install cell: pip install -r requirements.txt"
        ) from exc
    try:
        cutout = remove(image.convert("RGB"))
    except Exception as exc:
        raise ArtError(f"Background removal failed: {exc}") from exc
    return _crop_to_alpha(cutout)


def _load_valid_image(path: Path) -> Image.Image | None:
    if not path.is_file():
        return None
    try:
        with Image.open(path) as image:
            image.load()
            return image.convert("RGBA")
    except Exception:
        return None


def _write_png_atomic(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    image.save(tmp, format="PNG", optimize=True)
    tmp.replace(path)


def _real_cutout(kind: str, prompt: str, cache_dir: Path, chain: _GeneratorChain, spec: "_ImageSpec") -> tuple[Path, str, bool]:
    """Return (cutout_path, backend, cache_hit)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key(prompt, spec.seed, spec.width, spec.height)
    raw_path = cache_dir / f"{kind}_{key}_raw.png"
    cut_path = cache_dir / f"{kind}_{key}_cutout.png"
    meta_path = cache_dir / f"{kind}_{key}.json"

    cached = _load_valid_image(cut_path)
    if cached is not None:
        return cut_path, "cache", True

    raw = _load_valid_image(raw_path)
    if raw is not None:
        raw_rgb = raw.convert("RGB")
        if _is_black_image(raw_rgb):
            print(f"[art] Cached raw image for {kind} is black; regenerating.", flush=True)
            raw = None
        else:
            cutout = remove_background(raw_rgb)
            _write_png_atomic(cutout, cut_path)
            return cut_path, "cache-raw", True

    started = time.time()
    print(f"[art] Generating {kind} ({spec.width}x{spec.height}, seed {spec.seed})...", flush=True)
    image, backend = chain.generate(prompt, spec.seed, spec.width, spec.height)
    if _is_black_image(image):
        raise ArtError("All image backends returned a black image. " + OOM_FIX)
    _write_png_atomic(image.convert("RGB"), raw_path)
    cutout = remove_background(image)
    _write_png_atomic(cutout, cut_path)
    try:
        meta_path.write_text(
            json.dumps(
                {
                    "kind": kind,
                    "backend": backend,
                    "prompt": prompt,
                    "seed": spec.seed,
                    "width": spec.width,
                    "height": spec.height,
                    "seconds": round(time.time() - started, 1),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass
    print(f"[art] Saved {kind} in {time.time() - started:.1f}s ({backend}).", flush=True)
    return cut_path, backend, False


@dataclass
class _ImageSpec:
    kind: str
    prompt: str
    seed: int
    width: int
    height: int


def build_art(
    infographic: Infographic,
    cache_dir: str | Path = "art_cache",
    *,
    mock: bool = False,
    seed: int = DEFAULT_SEED,
    topic: str | None = None,
    backend: str = "auto",
    width: int = DEFAULT_IMAGE_SIZE,
    height: int = DEFAULT_IMAGE_SIZE,
    weights_dir: str | None = None,
    dtype: str = "auto",
) -> ArtAssets:
    """Create or reuse all art for one infographic.

    The cache key depends only on the English visual prompt, seed, style suffix,
    and image size. Changing layout or human-readable text never reruns the GPU.
    """
    if width % 16 or height % 16:
        raise ArtError("Image width and height must be multiples of 16.")
    cache_path = Path(cache_dir)
    hp = header_prompt(infographic, topic)
    prompts = [hp] + [build_prompt(section.visual) for section in infographic.sections]

    if mock:
        return _build_mock_art(infographic, cache_path, seed)

    specs = [_ImageSpec("header", hp, seed, width, height)] + [
        _ImageSpec(f"section_{index:02d}", build_prompt(section.visual), seed, width, height)
        for index, section in enumerate(infographic.sections, start=1)
    ]
    chain = _GeneratorChain(backend=backend, weights_dir=weights_dir, dtype=dtype)
    cutouts: list[Path] = []
    hits = 0
    generated = 0
    try:
        for spec in specs:
            path, used, cache_hit = _real_cutout(spec.kind, spec.prompt, cache_path, chain, spec)
            cutouts.append(path)
            if cache_hit:
                hits += 1
            else:
                generated += 1
    except ArtOOMError:
        raise
    except ArtError:
        raise
    finally:
        chain.close()

    backend_label = "+".join(sorted(chain.used_backends)) or "cache"
    return ArtAssets(
        header=cutouts[0],
        sections=cutouts[1:],
        backend=backend_label,
        cache_hits=hits,
        generated=generated,
        prompts=prompts,
    )


# ---------------------------------------------------------------------------
# Mock placeholder art (Pillow only)
# ---------------------------------------------------------------------------

_PALETTES = [
    ("mint", (126, 203, 174), (92, 174, 146)),
    ("sky", (125, 178, 232), (86, 140, 205)),
    ("butter", (250, 201, 108), (224, 162, 64)),
    ("pink", (240, 163, 190), (212, 116, 152)),
    ("lilac", (177, 159, 232), (139, 118, 207)),
    ("peach", (247, 174, 132), (216, 130, 89)),
]
_WHITE = (255, 250, 243)
_INK = (77, 57, 50)


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(a[i] * (1 - t) + b[i] * t)) for i in range(3))  # type: ignore[return-value]


def _palette_for(prompt: str, seed: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    idx = int(hashlib.sha256(f"{seed}:{prompt}".encode("utf-8")).hexdigest(), 16) % len(_PALETTES)
    return _PALETTES[idx][1], _PALETTES[idx][2]


def _rng_for(prompt: str, seed: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{prompt}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _layer(size: tuple[int, int]) -> Image.Image:
    return Image.new("RGBA", size, (0, 0, 0, 0))


def _texture_layer(size: tuple[int, int], cx: float, cy: float, rx: float, ry: float, rng: random.Random) -> Image.Image:
    """Fingerprints, dents, and bright specks that make flat shapes feel clay-like."""
    layer = _layer(size)
    d = ImageDraw.Draw(layer)
    # Fingerprint arcs on the lower-left of the blob.
    fx, fy = cx - rx * 0.42, cy + ry * 0.30
    for radius in (rx * 0.065, rx * 0.105, rx * 0.145):
        start = 205 + rng.randint(-10, 10)
        end = 325 + rng.randint(-10, 10)
        d.arc(
            [fx - radius, fy - radius * 1.15, fx + radius, fy + radius * 1.15],
            start=start,
            end=end,
            fill=(255, 255, 255, 75),
            width=max(2, int(rx * 0.018)),
        )
        d.arc(
            [fx - radius + 4, fy - radius * 1.15 + 4, fx + radius + 4, fy + radius * 1.15 + 4],
            start=start + 8,
            end=end - 8,
            fill=(70, 45, 50, 42),
            width=max(2, int(rx * 0.012)),
        )
    # Soft bright specks.
    for _ in range(9):
        ang = rng.uniform(0, math.tau)
        dist = rng.uniform(0.15, 0.78)
        px = cx + math.cos(ang) * rx * dist
        py = cy + math.sin(ang) * ry * dist * 0.8
        r = rng.uniform(rx * 0.008, rx * 0.022)
        alpha = rng.randint(25, 55)
        d.ellipse([px - r, py - r, px + r, py + r], fill=(255, 255, 255, alpha))
    return layer.filter(ImageFilter.GaussianBlur(max(0.6, rx * 0.004)))


def _clay_blob(
    canvas: Image.Image,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    base: tuple[int, int, int],
    rng: random.Random,
) -> None:
    """Draw a lumpy handmade clay blob with shadow, shading, and texture."""
    width, height = canvas.size
    light = _mix(base, (255, 255, 255), 0.48)
    dark = _mix(base, (70, 45, 65), 0.22)

    # Ground shadow.
    shadow = _layer((width, height))
    sd = ImageDraw.Draw(shadow)
    sd.ellipse(
        [cx - rx * 1.04, cy + ry * 0.62, cx + rx * 1.04, cy + ry * 1.18],
        fill=(86, 62, 54, 74),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(max(4, rx * 0.07)))
    canvas.alpha_composite(shadow)

    # Lumpy silhouette: one big ellipse plus four bumps.
    base_layer = _layer((width, height))
    d = ImageDraw.Draw(base_layer)
    bumps = [
        (-0.58, -0.10, 0.50, 0.46),
        (0.56, -0.16, 0.52, 0.48),
        (-0.30, 0.42, 0.56, 0.46),
        (0.34, 0.38, 0.52, 0.43),
    ]
    for bx, by, brx, bry in bumps:
        d.ellipse(
            [cx + (bx - brx) * rx, cy + (by - bry) * ry, cx + (bx + brx) * rx, cy + (by + bry) * ry],
            fill=base,
        )
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=base)

    # Lower shade, inset so the silhouette stays clean.
    d.ellipse(
        [cx - rx * 0.90, cy - ry * 0.10, cx + rx * 0.90, cy + ry * 0.95],
        fill=dark,
    )
    # Main color again, shifted up, leaves a dark crescent at the bottom.
    d.ellipse([cx - rx * 0.95, cy - ry * 0.96, cx + rx * 0.95, cy + ry * 0.82], fill=base)

    # Top-left light pool.
    hi = _layer((width, height))
    hd = ImageDraw.Draw(hi)
    hd.ellipse(
        [cx - rx * 0.72, cy - ry * 0.82, cx + rx * 0.06, cy - ry * 0.18],
        fill=(*light, 165),
    )
    hd.ellipse(
        [cx - rx * 0.55, cy - ry * 0.72, cx - rx * 0.30, cy - ry * 0.56],
        fill=(255, 255, 255, 110),
    )
    hi = hi.filter(ImageFilter.GaussianBlur(max(2, rx * 0.035)))
    base_layer.alpha_composite(hi)
    base_layer.alpha_composite(_texture_layer((width, height), cx, cy, rx, ry, rng))
    canvas.alpha_composite(base_layer)


def _rrect(d: ImageDraw.ImageDraw, box: list[float], radius: float, fill: tuple[int, ...]) -> None:
    d.rounded_rectangle(box, radius=radius, fill=fill)


def _cloud(
    d: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    s: float,
    *,
    face: bool = True,
) -> None:
    """A puffy clay cloud, centered at cx, cy; s is half its width."""
    shadow = (93, 70, 72, 80)
    parts = [
        (cx - s * 0.72, cy + s * 0.05, s * 0.46),
        (cx - s * 0.28, cy - s * 0.28, s * 0.55),
        (cx + s * 0.24, cy - s * 0.20, s * 0.60),
        (cx + s * 0.70, cy + s * 0.08, s * 0.44),
    ]
    for off_y in (s * 0.09, 0):
        for px, py, pr in parts:
            d.ellipse([px - pr, py - pr + off_y, px + pr, py + pr + off_y], fill=shadow if off_y else _WHITE)
        d.rounded_rectangle(
            [cx - s * 0.95, cy + off_y - s * 0.03, cx + s * 0.95, cy + s * 0.42 + off_y],
            radius=s * 0.24,
            fill=shadow if off_y else _WHITE,
        )
    # Soft blue underside and highlight.
    d.ellipse(
        [cx - s * 0.72, cy + s * 0.14, cx + s * 0.66, cy + s * 0.42],
        fill=(206, 229, 247),
    )
    d.ellipse(
        [cx - s * 0.44, cy - s * 0.50, cx - s * 0.10, cy - s * 0.27],
        fill=(255, 255, 255),
    )
    if face:
        for ex in (-0.24, 0.24):
            d.ellipse(
                [cx + ex * s - s * 0.045, cy + s * 0.03 - s * 0.06, cx + ex * s + s * 0.045, cy + s * 0.03 + s * 0.06],
                fill=_INK,
            )
        d.arc(
            [cx - s * 0.16, cy - s * 0.02, cx + s * 0.16, cy + s * 0.22],
            start=20,
            end=160,
            fill=_INK,
            width=max(3, int(s * 0.035)),
        )
        for chx in (-0.42, 0.42):
            d.ellipse(
                [cx + chx * s - s * 0.075, cy + s * 0.14, cx + chx * s + s * 0.075, cy + s * 0.24],
                fill=(248, 173, 184),
            )


def _drop(d: ImageDraw.ImageDraw, cx: float, cy: float, r: float, fill: tuple[int, int, int]) -> None:
    dark = _mix(fill, (50, 65, 100), 0.25)
    for dx, dy, col in ((r * 0.14, r * 0.22, (70, 60, 80, 70)), (0, 0, fill)):
        # Triangle tip plus round bottom.
        d.polygon(
            [(cx + dx, cy - r * 1.55 + dy), (cx + dx - r * 0.82 + dy * 0.2, cy + dy), (cx + dx + r * 0.82, cy + dy)],
            fill=col,
        )
        d.ellipse([cx + dx - r, cy + dy - r * 0.86, cx + dx + r, cy + dy + r * 1.04], fill=col)
    d.ellipse(
        [cx - r * 0.55, cy - r * 0.30, cx - r * 0.18, cy + r * 0.08],
        fill=(255, 255, 255),
    )
    d.arc(
        [cx - r * 0.62, cy - r * 0.2, cx + r * 0.62, cy + r * 0.8],
        start=30,
        end=110,
        fill=dark,
        width=max(2, int(r * 0.10)),
    )


def _sun(d: ImageDraw.ImageDraw, cx: float, cy: float, s: float) -> None:
    sun = (255, 198, 88)
    ray = (250, 165, 72)
    for i in range(10):
        ang = math.tau * i / 10 + 0.15
        x1, y1 = cx + math.cos(ang) * s * 0.86, cy + math.sin(ang) * s * 0.86
        x2, y2 = cx + math.cos(ang) * s * 1.22, cy + math.sin(ang) * s * 1.22
        d.line([(x1 + s * 0.05, y1 + s * 0.07), (x2 + s * 0.05, y2 + s * 0.07)], fill=(110, 75, 55, 70), width=max(4, int(s * 0.19)))
        d.line([(x1, y1), (x2, y2)], fill=ray, width=max(4, int(s * 0.17)))
        rr = s * 0.095
        for px, py in ((x1, y1), (x2, y2)):
            d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=ray)
    d.ellipse([cx - s + s * 0.05, cy - s + s * 0.08, cx + s + s * 0.05, cy + s + s * 0.08], fill=(110, 75, 55, 65))
    d.ellipse([cx - s, cy - s, cx + s, cy + s], fill=sun)
    d.ellipse([cx - s * 0.74, cy - s * 0.8, cx + s * 0.15, cy - s * 0.15], fill=(255, 226, 143))
    d.ellipse([cx - s * 0.52, cy - s * 0.66, cx - s * 0.25, cy - s * 0.48], fill=(255, 245, 210))
    for ex in (-0.32, 0.32):
        d.ellipse([cx + ex * s - s * 0.06, cy - s * 0.05, cx + ex * s + s * 0.06, cy + s * 0.1], fill=_INK)
    d.arc([cx - s * 0.24, cy + s * 0.02, cx + s * 0.24, cy + s * 0.42], start=20, end=160, fill=_INK, width=max(3, int(s * 0.055)))
    for chx in (-0.52, 0.52):
        d.ellipse([cx + chx * s - s * 0.10, cy + s * 0.2, cx + chx * s + s * 0.10, cy + s * 0.34], fill=(244, 146, 116))


def _waves(d: ImageDraw.ImageDraw, cx: float, cy: float, half_w: float, accent: tuple[int, int, int]) -> None:
    for row in range(3):
        y = cy + row * half_w * 0.16
        offset = (row % 2) * half_w * 0.28
        for i in range(-2, 3):
            x = cx + i * half_w * 0.62 + offset
            w = half_w * 0.52
            d.arc(
                [x - w, y - w * 0.34, x + w, y + w * 0.34],
                start=185,
                end=355,
                fill=accent,
                width=max(4, int(half_w * 0.085)),
            )
            d.arc(
                [x - w, y - w * 0.34 + half_w * 0.05, x + w, y + w * 0.34 + half_w * 0.05],
                start=195,
                end=345,
                fill=(255, 255, 255),
                width=max(2, int(half_w * 0.03)),
            )


def _rain_scene(d: ImageDraw.ImageDraw, cx: float, cy: float, s: float, *, with_drops: bool = True) -> None:
    _cloud(d, cx, cy - s * 0.18, s, face=True)
    if with_drops:
        for i, (dx, dy, r) in enumerate(((-0.58, 0.62, 0.14), (0.0, 0.78, 0.18), (0.56, 0.58, 0.13))):
            _drop(d, cx + dx * s, cy + dy * s, r * s * 0.75, (112, 174, 232) if i != 1 else (93, 154, 221))


def _river_scene(d: ImageDraw.ImageDraw, cx: float, cy: float, s: float) -> None:
    green = (132, 201, 156)
    dark_green = (89, 166, 124)
    blue = (113, 180, 232)
    # Soft green hills.
    d.ellipse([cx - s * 1.0, cy + s * 0.12, cx - s * 0.02, cy + s * 1.0], fill=dark_green)
    d.ellipse([cx - s * 0.95, cy + s * 0.08, cx - s * 0.03, cy + s * 0.95], fill=green)
    d.ellipse([cx - s * 0.05, cy + s * 0.03, cx + s * 0.98, cy + s * 1.0], fill=dark_green)
    d.ellipse([cx + s * 0.02, cy - s * 0.01, cx + s * 1.02, cy + s * 0.96], fill=green)
    # Sun peeking out.
    d.ellipse([cx + s * 0.45, cy - s * 0.72, cx + s * 0.95, cy - s * 0.22], fill=(255, 202, 98))
    # Winding river.
    pts = [
        (cx + s * 0.08, cy - s * 0.20),
        (cx - s * 0.18, cy + s * 0.10),
        (cx + s * 0.22, cy + s * 0.34),
        (cx - s * 0.15, cy + s * 0.62),
        (cx - s * 0.33, cy + s * 0.93),
    ]
    d.line([(x + s * 0.06, y + s * 0.07) for x, y in pts], fill=(57, 95, 100, 80), width=max(8, int(s * 0.34)), joint="curve")
    d.line(pts, fill=blue, width=max(8, int(s * 0.31)), joint="curve")
    for x, y in pts:
        r = s * 0.155
        d.ellipse([x - r, y - r, x + r, y + r], fill=blue)
    d.line([(x - s * 0.035, y) for x, y in pts], fill=(210, 239, 255), width=max(3, int(s * 0.07)), joint="curve")
    # Little pond at the bottom.
    d.ellipse([cx - s * 0.58, cy + s * 0.70, cx - s * 0.08, cy + s * 0.96], fill=blue)
    d.ellipse([cx - s * 0.47, cy + s * 0.75, cx - s * 0.27, cy + s * 0.82], fill=(221, 244, 255))


def _soil_scene(d: ImageDraw.ImageDraw, cx: float, cy: float, s: float) -> None:
    brown = (181, 132, 99)
    dark = (142, 99, 76)
    green = (108, 190, 131)
    # Sprout.
    d.line([(cx, cy - s * 0.02), (cx + s * 0.02, cy - s * 0.72)], fill=(75, 142, 95), width=max(6, int(s * 0.09)))
    d.ellipse([cx - s * 0.56, cy - s * 0.98, cx - s * 0.01, cy - s * 0.54], fill=green)
    d.ellipse([cx + s * 0.02, cy - s * 1.15, cx + s * 0.62, cy - s * 0.66], fill=(124, 206, 145))
    d.arc([cx - s * 0.45, cy - s * 0.90, cx - s * 0.12, cy - s * 0.64], start=190, end=300, fill=(71, 137, 94), width=max(2, int(s * 0.035)))
    d.arc([cx + s * 0.16, cy - s * 1.05, cx + s * 0.5, cy - s * 0.78], start=200, end=310, fill=(71, 137, 94), width=max(2, int(s * 0.035)))
    # Soil block with rounded corners.
    d.rounded_rectangle([cx - s * 0.82, cy - s * 0.08, cx + s * 0.82, cy + s * 0.86], radius=s * 0.22, fill=dark)
    d.rounded_rectangle([cx - s * 0.82, cy - s * 0.14, cx + s * 0.82, cy + s * 0.78], radius=s * 0.22, fill=brown)
    # Underground water pool.
    d.ellipse([cx - s * 0.56, cy + s * 0.32, cx + s * 0.50, cy + s * 0.72], fill=(100, 174, 230))
    d.ellipse([cx - s * 0.36, cy + s * 0.40, cx - s * 0.06, cy + s * 0.50], fill=(215, 241, 255))
    # Roots.
    for pts in (
        [(cx + s * 0.02, cy - s * 0.04), (cx - s * 0.2, cy + s * 0.18), (cx - s * 0.42, cy + s * 0.34)],
        [(cx + s * 0.02, cy + s * 0.02), (cx + s * 0.25, cy + s * 0.2), (cx + s * 0.42, cy + s * 0.38)],
    ):
        d.line(pts, fill=(242, 221, 197), width=max(3, int(s * 0.055)), joint="curve")
    for dx in (-0.55, 0.45):
        d.ellipse([cx + dx * s, cy + s * 0.64, cx + dx * s + s * 0.10, cy + s * 0.74], fill=dark)


def _mountain_scene(d: ImageDraw.ImageDraw, cx: float, cy: float, s: float) -> None:
    base_y = cy + s * 0.72
    back = (150, 157, 203)
    front = (121, 132, 186)
    snow = (250, 250, 255)
    d.polygon([(cx - s * 0.95, base_y), (cx - s * 0.30, cy - s * 0.74), (cx + s * 0.42, base_y)], fill=back)
    d.polygon([(cx - s * 0.25, base_y), (cx + s * 0.35, cy - s * 0.30), (cx + s * 1.0, base_y)], fill=front)
    # Snow caps.
    d.polygon([(cx - s * 0.30, cy - s * 0.74), (cx - s * 0.54, cy - s * 0.34), (cx - s * 0.42, cy - s * 0.40), (cx - s * 0.30, cy - s * 0.28), (cx - s * 0.17, cy - s * 0.42), (cx - s * 0.07, cy - s * 0.34)], fill=snow)
    d.polygon([(cx + s * 0.35, cy - s * 0.30), (cx + s * 0.20, cy - s * 0.06), (cx + s * 0.32, cy - s * 0.12), (cx + s * 0.40, cy - s * 0.02), (cx + s * 0.50, cy - s * 0.14), (cx + s * 0.56, cy - s * 0.04)], fill=snow)
    # Little sun and snow dots.
    d.ellipse([cx - s * 1.02, cy - s * 0.88, cx - s * 0.62, cy - s * 0.48], fill=(255, 206, 102))
    for px, py, r in ((-0.15, -0.45, 0.035), (0.18, -0.52, 0.03), (0.62, -0.75, 0.035), (-0.72, -0.62, 0.03)):
        d.ellipse([cx + px * s - r * s, cy + py * s - r * s, cx + px * s + r * s, cy + py * s + r * s], fill=snow)


def _cycle_scene(d: ImageDraw.ImageDraw, cx: float, cy: float, s: float, accent: tuple[int, int, int]) -> None:
    w = max(10, int(s * 0.24))
    # Two thick clay arrows in a circle.
    d.arc([cx - s * 0.62 + s * 0.05, cy - s * 0.62 + s * 0.07, cx + s * 0.62 + s * 0.05, cy + s * 0.62 + s * 0.07], start=200, end=340, fill=(90, 70, 70, 65), width=w)
    d.arc([cx - s * 0.62 + s * 0.05, cy - s * 0.62 + s * 0.07, cx + s * 0.62 + s * 0.05, cy + s * 0.62 + s * 0.07], start=20, end=160, fill=(90, 70, 70, 65), width=w)
    d.arc([cx - s * 0.62, cy - s * 0.62, cx + s * 0.62, cy + s * 0.62], start=200, end=340, fill=accent, width=w)
    d.arc([cx - s * 0.62, cy - s * 0.62, cx + s * 0.62, cy + s * 0.62], start=20, end=160, fill=_mix(accent, (255, 255, 255), 0.25), width=w)
    for sign, col in ((1, accent), (-1, _mix(accent, (255, 255, 255), 0.25))):
        ax = cx + sign * s * 0.58
        d.polygon(
            [(ax + sign * s * 0.28, cy - s * 0.02), (ax - sign * s * 0.08, cy - s * 0.30), (ax - sign * s * 0.02, cy + s * 0.24)],
            fill=col,
        )
    d.ellipse([cx - s * 0.22, cy - s * 0.22, cx + s * 0.22, cy + s * 0.22], fill=(255, 220, 130))
    d.ellipse([cx - s * 0.12, cy - s * 0.15, cx - s * 0.02, cy - s * 0.05], fill=(255, 245, 210))


def _flower_scene(d: ImageDraw.ImageDraw, cx: float, cy: float, s: float, accent: tuple[int, int, int]) -> None:
    petal = _mix(accent, (255, 255, 255), 0.2)
    for i in range(6):
        ang = math.tau * i / 6
        px, py = cx + math.cos(ang) * s * 0.36, cy + math.sin(ang) * s * 0.36
        d.ellipse([px - s * 0.25, py - s * 0.25, px + s * 0.25, py + s * 0.25], fill=petal)
        d.ellipse([px - s * 0.17, py - s * 0.20, px - s * 0.02, py - s * 0.06], fill=(255, 255, 255, 150))
    d.ellipse([cx - s * 0.28, cy - s * 0.28, cx + s * 0.28, cy + s * 0.28], fill=(255, 211, 105))
    d.ellipse([cx - s * 0.17, cy - s * 0.20, cx - s * 0.03, cy - s * 0.07], fill=(255, 242, 190))


def _icon_kind(prompt: str) -> str:
    text = prompt.lower()
    if any(word in text for word in ("raindrop", "rain ", "raining", "precipitation", "snowflake", "hail")):
        return "rain"
    if any(word in text for word in ("sun", "sunlight", "solar", "heat", "warm")):
        return "sun"
    if any(word in text for word in ("cloud", "steam", "vapor", "vapour", "condensation", "fog", "mist")):
        return "cloud"
    if any(word in text for word in ("soil", "root", "sprout", "seed", "underground", "groundwater")):
        return "soil"
    if any(word in text for word in ("river", "stream", "lake", "pond", "ocean", "sea ", "wave", "water")):
        return "river"
    if any(word in text for word in ("mountain", "hill", "volcano", "snow", "ice", "glacier")):
        return "mountain"
    if any(word in text for word in ("cycle", "circle", "arrow", "loop", "recycle")):
        return "cycle"
    if any(word in text for word in ("flower", "leaf", "leaves", "plant", "tree", "garden")):
        return "flower"
    return "random"


def _section_image(prompt: str, seed: int, size: int = 640) -> Image.Image:
    """Draw one clay-like placeholder object on a transparent canvas."""
    scale = 2
    w = h = size * scale
    canvas = _layer((w, h))
    rng = _rng_for(prompt, seed)
    base, accent = _palette_for(prompt, seed)
    kind = _icon_kind(prompt)
    cx, cy = w * 0.5, h * 0.52
    rx, ry = w * 0.345, h * 0.335

    if kind == "sun":
        base, accent = (120, 181, 232), (218, 240, 255)
    elif kind == "rain" or kind == "cloud":
        base, accent = (184, 170, 230), (126, 174, 230)
    elif kind == "river" or kind == "mountain":
        base, accent = (148, 208, 172), (111, 180, 232)
    elif kind == "soil":
        base, accent = (236, 204, 163), (111, 180, 232)
    elif kind == "cycle":
        base, accent = (188, 176, 236), (252, 180, 120)

    _clay_blob(canvas, cx, cy, rx, ry, base, rng)
    layer = _layer((w, h))
    d = ImageDraw.Draw(layer)

    if kind == "rain":
        _rain_scene(d, cx, cy - ry * 0.06, rx * 0.60, with_drops=True)
    elif kind == "cloud":
        _cloud(d, cx, cy - ry * 0.06, rx * 0.62, face=True)
        for dx, dy, r in ((-0.48, 0.48, 0.10), (0.0, 0.58, 0.12), (0.48, 0.46, 0.09)):
            _drop(d, cx + dx * rx, cy + dy * ry, r * rx * 0.8, (112, 174, 232))
    elif kind == "sun":
        _sun(d, cx, cy - ry * 0.18, rx * 0.42)
        _waves(d, cx, cy + ry * 0.50, rx * 0.60, (224, 243, 255))
    elif kind == "soil":
        _soil_scene(d, cx, cy, rx * 0.72)
    elif kind == "river":
        _river_scene(d, cx, cy, rx * 0.74)
    elif kind == "mountain":
        _mountain_scene(d, cx, cy, rx * 0.72)
    elif kind == "cycle":
        _cycle_scene(d, cx, cy, rx * 0.62, accent)
    elif kind == "flower":
        _flower_scene(d, cx, cy, rx * 0.62, accent)
    else:
        pick = rng.choice(["flower", "cycle", "cloud"])
        if pick == "flower":
            _flower_scene(d, cx, cy, rx * 0.62, accent)
        elif pick == "cycle":
            _cycle_scene(d, cx, cy, rx * 0.62, accent)
        else:
            _cloud(d, cx, cy, rx * 0.62, face=True)

    canvas.alpha_composite(layer)
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def _header_image(seed: int, width: int = 900, height: int = 700) -> Image.Image:
    """Draw a cheerful clay water-cycle diorama placeholder on transparent."""
    scale = 2
    w, h = width * scale, height * scale
    canvas = _layer((w, h))
    rng = _rng_for("claymaker-header", seed)
    cx, cy = w * 0.5, h * 0.52
    rx, ry = w * 0.405, h * 0.385
    sky = (159, 211, 242)
    _clay_blob(canvas, cx, cy, rx, ry, sky, rng)

    # Scene clipped to an ellipse inside the blob.
    scene = _layer((w, h))
    d = ImageDraw.Draw(scene)
    # Inner sky wash.
    d.ellipse([cx - rx * 0.95, cy - ry * 0.94, cx + rx * 0.95, cy + ry * 0.90], fill=(190, 227, 247))
    # Sun, top-left.
    _sun(d, cx - rx * 0.50, cy - ry * 0.48, rx * 0.20)
    # Cloud, top-right.
    _cloud(d, cx + rx * 0.43, cy - ry * 0.43, rx * 0.35, face=True)
    # Gentle rain under the cloud.
    for dx, dy, r in ((0.28, -0.08, 0.07), (0.43, 0.03, 0.085), (0.59, -0.06, 0.065)):
        _drop(d, cx + dx * rx, cy + dy * ry, r * rx, (99, 161, 227))
    # Soft hills fill the bottom, clipped by the ellipse mask later.
    for (hx, hy, hrx, hry, col) in (
        (-0.55, 0.52, 0.75, 0.52, (127, 196, 151)),
        (0.50, 0.58, 0.80, 0.52, (109, 183, 139)),
    ):
        d.ellipse(
            [cx + hx * rx - hrx * rx, cy + hy * ry - hry * ry, cx + hx * rx + hrx * rx, cy + hy * ry + hry * ry],
            fill=col,
        )
    # Mountain in the middle.
    _mountain_scene(d, cx + rx * 0.02, cy + ry * 0.17, rx * 0.46)
    # River from the mountain down to the front.
    pts = [
        (cx + rx * 0.04, cy + ry * 0.30),
        (cx - rx * 0.17, cy + ry * 0.50),
        (cx + rx * 0.10, cy + ry * 0.67),
        (cx - rx * 0.20, cy + ry * 0.92),
    ]
    d.line([(x + rx * 0.025, y + ry * 0.03) for x, y in pts], fill=(46, 93, 105, 75), width=max(12, int(rx * 0.18)), joint="curve")
    d.line(pts, fill=(112, 179, 233), width=max(10, int(rx * 0.16)), joint="curve")
    for x, y in pts:
        r = rx * 0.08
        d.ellipse([x - r, y - r, x + r, y + r], fill=(112, 179, 233))
    # Small lake at the front-left.
    d.ellipse(
        [cx - rx * 0.78, cy + ry * 0.58, cx - rx * 0.28, cy + ry * 0.82],
        fill=(104, 173, 231),
    )
    d.ellipse(
        [cx - rx * 0.69, cy + ry * 0.64, cx - rx * 0.44, cy + ry * 0.72],
        fill=(215, 241, 255),
    )

    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    md.ellipse([cx - rx * 0.93, cy - ry * 0.92, cx + rx * 0.93, cy + ry * 0.88], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(max(1, rx * 0.012)))
    scene.putalpha(Image.composite(scene.getchannel("A"), Image.new("L", (w, h), 0), mask))
    canvas.alpha_composite(scene)

    # A few clay sparkles around the diorama.
    dots = _layer((w, h))
    dd = ImageDraw.Draw(dots)
    for _ in range(10):
        ang = rng.uniform(0, math.tau)
        dist = rng.uniform(1.04, 1.17)
        px, py = cx + math.cos(ang) * rx * dist, cy + math.sin(ang) * ry * dist
        r = rng.uniform(rx * 0.025, rx * 0.055)
        col = rng.choice([(255, 205, 110), (245, 160, 187), (255, 250, 243), (163, 214, 184)])
        dd.ellipse([px - r, py - r, px + r, py + r], fill=col)
        dd.ellipse([px - r * 0.55, py - r * 0.65, px - r * 0.05, py - r * 0.15], fill=(255, 255, 255, 180))
    canvas.alpha_composite(dots)
    return canvas.resize((width, height), Image.Resampling.LANCZOS)


def _build_mock_art(infographic: Infographic, cache_dir: Path, seed: int) -> ArtAssets:
    """Generate placeholder cutouts locally. No model download and no GPU."""
    digest_src = json.dumps(
        {"content": infographic.model_dump(), "seed": seed, "version": CACHE_VERSION},
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:12]
    folder = cache_dir / "mock" / digest
    folder.mkdir(parents=True, exist_ok=True)
    header = _header_image(seed)
    header_path = folder / "header.png"
    _write_png_atomic(header, header_path)
    paths: list[Path] = []
    prompts = [header_prompt(infographic)]
    for index, section in enumerate(infographic.sections, start=1):
        prompt = build_prompt(section.visual)
        prompts.append(prompt)
        path = folder / f"section_{index:02d}.png"
        _write_png_atomic(_section_image(prompt, seed), path)
        paths.append(path)
    return ArtAssets(
        header=header_path,
        sections=paths,
        backend="mock",
        cache_hits=0,
        generated=0,
        prompts=prompts,
    )


__all__ = [
    "ArtAssets",
    "ArtError",
    "ArtOOMError",
    "BlackImageError",
    "CACHE_VERSION",
    "DEFAULT_IMAGE_SIZE",
    "DEFAULT_SEED",
    "FLUX_MODEL",
    "NEGATIVE_PROMPT",
    "STYLE_SUFFIX",
    "ZIMAGE_MODEL",
    "build_art",
    "build_prompt",
    "cache_key",
    "header_prompt",
]
