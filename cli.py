#!/usr/bin/env python3
"""Command line entry point for Claymaker.

Local layout test (no GPU, no model download):
    python cli.py --mock --topic "Siklus Air" --out output/siklus_air.png

Real run (Colab GPU or another CUDA GPU):
    python cli.py --topic "Siklus Air" --out output/siklus_air.png

No API key? Use a hand-written JSON file:
    python cli.py --content-json examples/siklus_air.json --mock --out output/demo.png
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from art import DEFAULT_SEED, ArtError, build_art
from content import (
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    ContentError,
    MissingAPIKeyError,
    generate_content,
    load_infographic,
    mock_content,
)
from layout import LayoutError, normalize_size, render_png

ROOT = Path(__file__).resolve().parent


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug[:48] or "infographic"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="claymaker",
        description="Turn a topic into a clay-style infographic PNG.",
    )
    parser.add_argument("--topic", default="Siklus Air", help="Topic (default: Siklus Air)")
    parser.add_argument(
        "--language", default=DEFAULT_LANGUAGE, help="Content language (default: Indonesian)"
    )
    parser.add_argument(
        "--content-json",
        default=None,
        help="Use a hand-written JSON file instead of Gemini.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use Pillow placeholder art. No GPU, no model download, no API call.",
    )
    parser.add_argument(
        "--size",
        default="1080x1350",
        help="Canvas size: 1080x1350 (default) or 1080x1920.",
    )
    parser.add_argument("--out", default=None, help="Output PNG path.")
    parser.add_argument(
        "--cache-dir",
        default=str(ROOT / "art_cache"),
        help="Image cache folder (default: art_cache).",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help=f"Fixed seed (default: {DEFAULT_SEED})."
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
        help=f"Gemini model (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "zimage", "flux"],
        default="auto",
        help="Image backend (default: auto: Z-Image-Turbo, then FLUX.2 klein 4B fallback).",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "float32", "bfloat16"],
        default="auto",
        help="Compute dtype. auto uses float32 on T4 and bfloat16 on newer GPUs.",
    )
    parser.add_argument(
        "--weights-dir",
        default=None,
        help="Optional cache folder for model weights (for example a mounted Drive folder).",
    )
    parser.add_argument(
        "--save-json",
        default=None,
        help="Also save the validated content as JSON at this path.",
    )
    return parser


def _print_error(prefix: str, exc: BaseException) -> None:
    print(f"{prefix}: {exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        width, height, _ = normalize_size(args.size)
        size_key = f"{width}x{height}"
    except LayoutError as exc:
        _print_error("Size error", exc)
        return 2

    out_path = Path(args.out) if args.out else ROOT / "output" / f"{_slug(args.topic)}_{size_key}.png"

    try:
        if args.content_json:
            print(f"[content] Reading JSON: {args.content_json}", flush=True)
            infographic = load_infographic(args.content_json)
        elif args.mock:
            print(f"[content] Mock content for topic: {args.topic}", flush=True)
            infographic = mock_content(args.topic, args.language)
        else:
            print(
                f"[content] Asking Gemini ({args.model}) for topic: {args.topic}",
                flush=True,
            )
            infographic = generate_content(
                args.topic, args.language, api_key=os.environ.get("GEMINI_API_KEY"), model=args.model
            )
        print(
            f"[content] {infographic.title!r}: {len(infographic.sections)} sections, all valid.",
            flush=True,
        )

        if args.save_json:
            from content import dump_infographic

            saved = dump_infographic(infographic, args.save_json)
            print(f"[content] Saved JSON: {saved}", flush=True)

        print(
            f"[art] Mode: {'mock placeholders' if args.mock else 'GPU generation'}; "
            f"cache: {args.cache_dir}",
            flush=True,
        )
        assets = build_art(
            infographic,
            cache_dir=args.cache_dir,
            mock=args.mock,
            seed=args.seed,
            topic=args.topic,
            backend=args.backend,
            width=768,
            height=768,
            weights_dir=args.weights_dir,
            dtype=args.dtype,
        )
        if args.mock:
            print(f"[art] Mock art files: {assets.header.parent}", flush=True)
        else:
            source = []
            if assets.generated:
                source.append(f"{assets.generated} generated ({assets.backend})")
            if assets.cache_hits:
                source.append(f"{assets.cache_hits} from cache")
            print(f"[art] Art ready: {', '.join(source) or 'cache'}", flush=True)

        print(f"[layout] Rendering {size_key} PNG with Chromium...", flush=True)
        result = render_png(infographic, assets, out_path, size=size_key)
        print(f"[done] {result} ({size_key}, backend: {assets.backend})", flush=True)
        return 0
    except MissingAPIKeyError as exc:
        _print_error("API key needed", exc)
        return 2
    except ContentError as exc:
        _print_error("Content error", exc)
        return 2
    except ArtError as exc:
        _print_error("Art error", exc)
        return 3
    except LayoutError as exc:
        _print_error("Layout error", exc)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
