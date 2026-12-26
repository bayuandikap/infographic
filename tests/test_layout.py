"""Tests for the HTML/CSS layout and the mock CLI path."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from art import build_art
from content import SIKLUS_AIR, Infographic
from layout import LayoutError, normalize_size, render_html, render_png

ROOT = Path(__file__).resolve().parents[1]


def make_content() -> Infographic:
    return Infographic.model_validate(copy.deepcopy(SIKLUS_AIR))


def make_extreme_content() -> Infographic:
    sections = []
    for index in range(6):
        sections.append(
            {
                "heading": (f"Langkah Penting Nomor {index + 1} " * 4).strip()[:80],
                "body": " ".join(["Kata"] * 19 + ["terakhir"]),
                "visual": "a small handmade clay object with green leaves and a smiling face",
            }
        )
    data = {
        "title": ("Judul Panjang Sekali " * 4).strip()[:80],
        "subtitle": ("Subjudul yang cukup panjang untuk menguji tata letak " * 4).strip()[:160],
        "sections": sections,
        "footer": ("Footer panjang untuk menguji ruang bawah " * 4).strip()[:140],
        "header_visual": "a cheerful clay diorama with sun, cloud, hill, and a small house",
    }
    return Infographic.model_validate(data)


def test_normalize_size_accepts_only_the_two_brief_sizes():
    assert normalize_size("1080x1350") == (1080, 1350, "portrait")
    assert normalize_size("1080x1920") == (1080, 1920, "tall")
    assert normalize_size("portrait") == (1080, 1350, "portrait")
    assert normalize_size("story") == (1080, 1920, "tall")
    assert normalize_size((1080, 1920)) == (1080, 1920, "tall")
    with pytest.raises(LayoutError):
        normalize_size("800x600")


def test_render_html_has_text_images_fonts_and_density(tmp_path):
    content = make_content()
    assets = build_art(content, cache_dir=tmp_path, mock=True)
    for size, expected_class, image_count in (("1080x1350", "size-portrait density-compact", 6), ("1080x1920", "size-tall density-normal", 6)):
        html = render_html(content, assets, size=size)
        assert expected_class in html
        assert content.title in html
        assert content.subtitle in html
        assert content.footer in html
        for section in content.sections:
            assert section.heading in html
            assert section.body in html
        assert html.count("data:image/png;base64,") == image_count
        assert html.count("data:font/ttf;base64,") == 2
        assert "CLAYMAKER" in html
        assert "{{" not in html


def test_render_html_escapes_text_from_json(tmp_path):
    data = copy.deepcopy(SIKLUS_AIR)
    data["title"] = '<script>alert("x")</script>'
    content = Infographic.model_validate(data)
    assets = build_art(content, cache_dir=tmp_path, mock=True)
    html = render_html(content, assets)
    assert '<script>alert("x")</script>' not in html
    assert "&lt;script&gt;alert(&#34;x&#34;)&lt;/script&gt;" in html


def test_render_html_rejects_wrong_asset_count(tmp_path):
    content = make_content()
    assets = build_art(content, cache_dir=tmp_path, mock=True)
    assets.sections = assets.sections[:-1]
    with pytest.raises(LayoutError):
        render_html(content, assets)


@pytest.mark.parametrize(
    ("size", "expected"),
    [("1080x1350", (1080, 1350)), ("1080x1920", (1080, 1920))],
)
def test_render_png_mock_for_both_sizes(tmp_path, size, expected):
    content = make_content()
    assets = build_art(content, cache_dir=tmp_path / "cache", mock=True)
    out = tmp_path / f"mock_{size}.png"
    result = render_png(content, assets, out, size=size)
    assert result == out
    assert out.is_file()
    assert out.with_suffix(".html").is_file()
    with Image.open(out) as image:
        assert image.size == expected
        assert image.mode == "RGB"
        assert image.convert("L").getextrema()[0] < 100
        assert image.convert("L").getextrema()[1] > 180
    assert out.stat().st_size > 100_000


@pytest.mark.parametrize("size", ["1080x1350", "1080x1920"])
def test_extreme_valid_content_still_fits(tmp_path, size):
    content = make_extreme_content()
    assets = build_art(content, cache_dir=tmp_path / "cache", mock=True)
    out = tmp_path / f"extreme_{size}.png"
    render_png(content, assets, out, size=size)
    with Image.open(out) as image:
        assert image.size == normalize_size(size)[:2]


def test_cli_mock_creates_png(tmp_path):
    out = tmp_path / "cli_mock.png"
    cache = tmp_path / "cache"
    env = os.environ.copy()
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "cli.py"),
            "--mock",
            "--topic",
            "Siklus Air",
            "--size",
            "1080x1350",
            "--out",
            str(out),
            "--cache-dir",
            str(cache),
            "--save-json",
            str(tmp_path / "content.json"),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[done]" in proc.stdout
    assert out.is_file()
    assert (tmp_path / "content.json").is_file()
    saved = json.loads((tmp_path / "content.json").read_text(encoding="utf-8"))
    assert saved["title"] == "Siklus Air"
    with Image.open(out) as image:
        assert image.size == (1080, 1350)


def test_cli_mock_from_json(tmp_path):
    out = tmp_path / "from_json.png"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "cli.py"),
            "--mock",
            "--content-json",
            str(ROOT / "examples" / "siklus_air.json"),
            "--size",
            "1080x1920",
            "--out",
            str(out),
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    with Image.open(out) as image:
        assert image.size == (1080, 1920)


def test_cli_reports_bad_size_and_bad_json(tmp_path):
    bad_size = subprocess.run(
        [sys.executable, str(ROOT / "cli.py"), "--mock", "--size", "800x600"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert bad_size.returncode == 2
    assert "Unsupported size" in bad_size.stderr

    bad_file = tmp_path / "bad.json"
    bad_file.write_text('{"title": "x"}', encoding="utf-8")
    bad_json = subprocess.run(
        [
            sys.executable,
            str(ROOT / "cli.py"),
            "--mock",
            "--content-json",
            str(bad_file),
            "--out",
            str(tmp_path / "never.png"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert bad_json.returncode == 2
    assert "Content error" in bad_json.stderr
    assert not (tmp_path / "never.png").exists()

    missing = subprocess.run(
        [sys.executable, str(ROOT / "cli.py"), "--topic", "Siklus Air", "--out", str(tmp_path / "no.png")],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=60,
        env={k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"},
    )
    assert missing.returncode == 2
    assert "API key needed" in missing.stderr
    assert "Secrets" in missing.stderr
