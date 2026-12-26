"""HTML/CSS layout -> PNG renderer for Claymaker.

All human-readable text is placed in the HTML template by code. Image models
never draw letters. Jinja fills the template, and Playwright screenshots the
finished 1080x1350 or 1080x1920 page with Chromium.
"""

from __future__ import annotations

import base64
import hashlib
import mimetypes
import os
import tempfile
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader
from PIL import Image

from art import ArtAssets
from content import Infographic

ROOT = Path(__file__).resolve().parent
TEMPLATES_DIR = ROOT / "templates"
FONT_DIR = TEMPLATES_DIR / "fonts"

SIZES: dict[str, tuple[int, int, str]] = {
    "1080x1350": (1080, 1350, "portrait"),
    "1080x1920": (1080, 1920, "tall"),
}
SIZE_ALIASES = {
    "default": "1080x1350",
    "portrait": "1080x1350",
    "post": "1080x1350",
    "story": "1080x1920",
    "tall": "1080x1920",
    "vertical": "1080x1920",
}
TONES = ["mint", "butter", "sky", "pink", "lilac", "peach"]


class LayoutError(RuntimeError):
    """Layout or rendering failed."""


def normalize_size(size: str | tuple[int, int] | list[int] | None = None) -> tuple[int, int, str]:
    """Return (width, height, variant). Only the two brief sizes are allowed."""
    if size is None:
        key = "1080x1350"
    elif isinstance(size, (tuple, list)) and len(size) == 2:
        key = f"{int(size[0])}x{int(size[1])}"
    else:
        raw = str(size).strip().lower().replace("×", "x").replace(" ", "")
        key = SIZE_ALIASES.get(raw, raw)
    if key not in SIZES:
        raise LayoutError(
            f"Unsupported size: {size!r}. Use 1080x1350 (default) or 1080x1920."
        )
    width, height, variant = SIZES[key]
    return width, height, variant


def _b64_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _image_data_uri(path: str | Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise LayoutError(f"Art file not found: {p}")
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    return f"data:{mime};base64,{_b64_file(p)}"


def _density(section_count: int, variant: str) -> str:
    """Choose the CSS spacing class from canvas and row count."""
    rows = max(1, (section_count + 1) // 2)
    if variant == "tall":
        available = 1920 - 38 - 34 - 470 - 2 * 24 - 66
        row_h = (available - (rows - 1) * 28) / rows
    else:
        available = 1350 - 34 - 26 - 330 - 2 * 22 - 58
        row_h = (available - (rows - 1) * 26) / rows
    if row_h < 330:
        return "compact"
    if row_h > 500:
        return "roomy"
    return "normal"


def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        # The template name ends in .j2, so select_autoescape would miss it.
        autoescape=True,
        trim_blocks=False,
        lstrip_blocks=False,
    )


def render_html(
    infographic: Infographic,
    assets: ArtAssets,
    size: str | tuple[int, int] = "1080x1350",
) -> str:
    """Build the complete, self-contained HTML page for an infographic."""
    width, height, variant = normalize_size(size)
    if len(assets.sections) != len(infographic.sections):
        raise LayoutError(
            f"Need {len(infographic.sections)} section images, got {len(assets.sections)}."
        )

    try:
        font_baloo = _b64_file(FONT_DIR / "Baloo2-Variable.ttf")
        font_nunito = _b64_file(FONT_DIR / "Nunito-Variable.ttf")
    except OSError as exc:
        raise LayoutError(f"Bundled font file is missing: {exc}") from exc

    count = len(infographic.sections)
    # Rotate the palette by title so different topics start with different colors.
    offset = int(hashlib.sha256(infographic.title.encode("utf-8")).hexdigest()[:8], 16) % len(TONES)
    cards: list[dict[str, Any]] = []
    for i, section in enumerate(infographic.sections):
        is_last_odd = (i == count - 1) and (count % 2 == 1)
        cards.append(
            {
                "index": i + 1,
                "number": str(i + 1),
                "heading": section.heading,
                "body": section.body,
                "tone": TONES[(i + offset) % len(TONES)],
                "span": is_last_odd,
                "image": _image_data_uri(assets.sections[i]),
            }
        )

    template = _env().get_template("infographic.html.j2")
    return template.render(
        width=width,
        height=height,
        variant=variant,
        density=_density(count, variant),
        title=infographic.title,
        subtitle=infographic.subtitle,
        footer=infographic.footer,
        cards=cards,
        hero_image=_image_data_uri(assets.header),
        font_baloo=font_baloo,
        font_nunito=font_nunito,
    )


def render_png(
    infographic: Infographic,
    assets: ArtAssets,
    out_path: str | Path,
    size: str | tuple[int, int] = "1080x1350",
    *,
    html_path: str | Path | None = None,
) -> Path:
    """Render the infographic and save a PNG. Also saves the HTML next to it."""
    width, height, _ = normalize_size(size)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = render_html(infographic, assets, size=size)
    debug_html = Path(html_path) if html_path else out.with_suffix(".html")
    debug_html.parent.mkdir(parents=True, exist_ok=True)
    debug_html.write_text(html, encoding="utf-8")

    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise LayoutError(
            "Playwright is missing. Run: pip install playwright && python -m playwright install chromium"
        ) from exc

    browser = None
    try:
        with sync_playwright() as p:
            # A small private fontconfig avoids crashes on stripped containers
            # where /etc/fonts is missing or the font cache is not writable.
            with tempfile.TemporaryDirectory(prefix="claymaker-fonts-") as fc_dir:
                fc_path = Path(fc_dir)
                font_dirs = [
                    "/usr/share/fonts",
                    "/usr/local/share/fonts",
                    str(Path.home() / ".fonts"),
                    str(Path.home() / ".local/share/fonts"),
                    str(FONT_DIR),
                ]
                existing_dirs = [d for d in font_dirs if Path(d).is_dir()]
                dirs_xml = "".join(f"<dir>{d}</dir>" for d in existing_dirs)
                fc_conf = fc_path / "fonts.conf"
                fc_conf.write_text(
                    '<?xml version="1.0"?>\n'
                    '<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">\n'
                    "<fontconfig>"
                    f"{dirs_xml}"
                    f"<cachedir>{fc_path / 'cache'}</cachedir>"
                    "</fontconfig>\n",
                    encoding="utf-8",
                )
                (fc_path / "cache").mkdir(parents=True, exist_ok=True)
                launch_env = os.environ.copy()
                launch_env["FONTCONFIG_FILE"] = str(fc_conf)
                launch_env["FONTCONFIG_PATH"] = str(fc_path)
                browser = p.chromium.launch(
                    args=[
                        "--no-sandbox",
                        "--disable-dev-shm-usage",
                        "--disable-gpu",
                        "--force-color-profile=srgb",
                        "--font-render-hinting=none",
                    ],
                    env=launch_env,
                )
                page = browser.new_page(
                    viewport={"width": width, "height": height},
                    device_scale_factor=1,
                )
                page.set_content(html, wait_until="load", timeout=60_000)
                page.wait_for_function("window.__claymakerFitted === true", timeout=20_000)
                overflow = page.evaluate("window.__claymakerOverflow || []")
                if overflow:
                    raise LayoutError(
                        "Text does not fit the canvas: " + ", ".join(str(x) for x in overflow)
                        + ". Shorten the title, headings, or body text."
                    )
                page.screenshot(path=str(out), full_page=False, type="png", timeout=30_000)
                browser.close()
                browser = None
    except PlaywrightError as exc:
        raise LayoutError(
            "Chromium could not render the page. Run: python -m playwright install chromium\n"
            f"Details: {exc}"
        ) from exc
    finally:
        if browser is not None:
            try:
                browser.close()
            except Exception:
                pass

    try:
        with Image.open(out) as image:
            actual = image.size
            if actual != (width, height):
                raise LayoutError(f"PNG size is {actual}, expected {(width, height)}.")
    except LayoutError:
        raise
    except Exception as exc:
        raise LayoutError(f"PNG was not written correctly: {exc}") from exc
    return out


__all__ = [
    "LayoutError",
    "SIZES",
    "TEMPLATES_DIR",
    "normalize_size",
    "render_html",
    "render_png",
]
