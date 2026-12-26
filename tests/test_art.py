"""Tests for prompts, dtype choice, black-image detection, mock art, and cache."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

import art
from content import SIKLUS_AIR, Infographic


def make_content() -> Infographic:
    return Infographic.model_validate(copy.deepcopy(SIKLUS_AIR))


def test_style_suffix_has_all_required_clay_words():
    text = art.STYLE_SUFFIX.lower()
    for phrase in (
        "handmade plasticine",
        "soft studio light",
        "fingerprints",
        "pastel colors",
        "plain light background",
        "no text",
    ):
        assert phrase in text


def test_build_prompt_adds_shared_suffix_once():
    prompt = art.build_prompt("a smiling clay sun over a blue clay ocean.")
    assert prompt.startswith("a smiling clay sun over a blue clay ocean, ")
    assert prompt.endswith(art.STYLE_SUFFIX)
    assert prompt.count(art.STYLE_SUFFIX) == 1


def test_header_prompt_is_stable_when_human_text_changes():
    base = make_content()
    changed_data = copy.deepcopy(SIKLUS_AIR)
    changed_data["title"] = "Judul Baru"
    changed_data["subtitle"] = "Subjudul baru yang berbeda."
    changed_data["footer"] = "Footer baru"
    changed = Infographic.model_validate(changed_data)
    assert art.header_prompt(base, "Siklus Air") == art.header_prompt(changed, "Siklus Air")


def test_header_prompt_falls_back_to_title_when_visual_missing():
    data = copy.deepcopy(SIKLUS_AIR)
    data.pop("header_visual")
    base = Infographic.model_validate(data)
    changed_data = copy.deepcopy(data)
    changed_data["title"] = "Judul Lain"
    changed = Infographic.model_validate(changed_data)
    assert art.header_prompt(base) != art.header_prompt(changed)


def test_cache_key_only_depends_on_image_inputs():
    p = art.build_prompt("a clay cloud with blue raindrops")
    key = art.cache_key(p, 42, 768, 768)
    assert key == art.cache_key(p, 42, 768, 768)
    assert key != art.cache_key(p + " extra", 42, 768, 768)
    assert key != art.cache_key(p, 43, 768, 768)
    assert key != art.cache_key(p, 42, 1024, 768)
    # A section prompt contains no heading, body, title, or footer text.
    section = make_content().sections[2]
    assert section.heading not in art.build_prompt(section.visual)
    assert section.body not in art.build_prompt(section.visual)


def test_black_image_detection():
    assert art._is_black_image(Image.new("RGB", (64, 64), (0, 0, 0))) is True
    assert art._is_black_image(Image.new("RGB", (64, 64), (2, 2, 2))) is True
    assert art._is_black_image(Image.new("RGB", (64, 64), (190, 220, 210))) is False
    image = Image.new("RGB", (64, 64), (240, 225, 200))
    for x in range(10, 20):
        for y in range(10, 20):
            image.putpixel((x, y), (40, 80, 120))
    assert art._is_black_image(image) is False


def test_choose_dtype_uses_float32_on_t4_and_bfloat16_on_newer():
    class FakeCuda:
        def __init__(self, major: int):
            self.major = major

        def get_device_capability(self):
            return (self.major, 0)

    def fake_torch(major: int):
        return SimpleNamespace(
            float16="FP16",
            float32="FP32",
            bfloat16="BF16",
            cuda=FakeCuda(major),
        )

    assert art.choose_dtype(fake_torch(7), "auto") == ("FP32", "float32")
    assert art.choose_dtype(fake_torch(8), "auto") == ("BF16", "bfloat16")
    assert art.choose_dtype(fake_torch(7), "float16") == ("FP16", "FP16")


def test_mock_art_is_transparent_deterministic_and_seeded(tmp_path):
    content = make_content()
    first = art.build_art(content, cache_dir=tmp_path, mock=True, seed=42)
    assert first.backend == "mock"
    assert len(first.sections) == len(content.sections)
    assert first.header.is_file()
    assert art.DEFAULT_SEED == 42

    with Image.open(first.header) as header:
        assert header.mode == "RGBA"
        assert header.getchannel("A").getextrema() == (0, 255)
    for path in first.sections:
        with Image.open(path) as image:
            assert image.mode == "RGBA"
            assert image.getchannel("A").getextrema() == (0, 255)
            low, high = image.convert("L").getextrema()
            assert high > low

    second = art.build_art(content, cache_dir=tmp_path, mock=True, seed=42)
    assert first.header.read_bytes() == second.header.read_bytes()
    assert [p.read_bytes() for p in first.sections] == [p.read_bytes() for p in second.sections]

    other = art.build_art(content, cache_dir=tmp_path, mock=True, seed=7)
    assert other.header != first.header
    assert other.header.read_bytes() != first.header.read_bytes()


def test_cached_cutouts_skip_generation(tmp_path, monkeypatch):
    content = make_content()
    cache = tmp_path / "cache"
    cache.mkdir()
    prompts = [art.header_prompt(content, "Siklus Air")] + [
        art.build_prompt(section.visual) for section in content.sections
    ]
    kinds = ["header"] + [f"section_{i:02d}" for i in range(1, len(content.sections) + 1)]
    for kind, prompt in zip(kinds, prompts):
        key = art.cache_key(prompt, 42, 768, 768)
        Image.new("RGBA", (64, 64), (200, 160, 130, 255)).save(
            cache / f"{kind}_{key}_cutout.png"
        )

    def fail_generate(*args, **kwargs):
        raise AssertionError("GPU generation must not run when cutouts are cached")

    monkeypatch.setattr(art._GeneratorChain, "generate", fail_generate)
    assets = art.build_art(content, cache_dir=cache, mock=False, seed=42)
    assert assets.generated == 0
    assert assets.cache_hits == len(prompts)
    assert assets.backend == "cache"
    assert assets.header.is_file()
    assert all(path.is_file() for path in assets.sections)


def test_generation_is_cached_after_first_run(tmp_path, monkeypatch):
    calls: list[str] = []

    class FakeChain:
        def __init__(self, backend="auto", weights_dir=None, dtype="auto"):
            self.used_backends = set()

        def generate(self, prompt, seed, width, height):
            calls.append(prompt)
            self.used_backends.add("fake")
            return Image.new("RGB", (640, 640), (170, 210, 190)), "fake"

        def close(self):
            return None

    def fake_remove(image):
        assert image.mode == "RGB"
        return Image.new("RGBA", (600, 600), (170, 210, 190, 255))

    monkeypatch.setattr(art, "_GeneratorChain", FakeChain)
    monkeypatch.setattr(art, "remove_background", fake_remove)

    content = make_content()
    cache = tmp_path / "cache"
    first = art.build_art(content, cache_dir=cache, mock=False, seed=42)
    assert first.generated == len(content.sections) + 1
    assert first.cache_hits == 0
    assert first.backend == "fake"
    assert len(calls) == len(content.sections) + 1
    assert all(path.is_file() for path in [first.header, *first.sections])

    # Changing only human text must not generate images again.
    edited_data = copy.deepcopy(SIKLUS_AIR)
    edited_data["title"] = "Siklus Air (Edisi Baru)"
    edited_data["sections"][0]["body"] = "Teks baru yang lebih singkat untuk kartu pertama."
    edited_data["footer"] = "Footer baru"
    edited = Infographic.model_validate(edited_data)
    second = art.build_art(edited, cache_dir=cache, mock=False, seed=42)
    assert second.generated == 0
    assert second.cache_hits == len(content.sections) + 1
    assert len(calls) == len(content.sections) + 1
    assert second.header == first.header
    assert second.sections == first.sections


def test_changed_visual_prompt_uses_new_cache_key(tmp_path, monkeypatch):
    calls: list[str] = []

    class FakeChain:
        def __init__(self, backend="auto", weights_dir=None, dtype="auto"):
            self.used_backends = set()

        def generate(self, prompt, seed, width, height):
            calls.append(prompt)
            self.used_backends.add("fake")
            return Image.new("RGB", (640, 640), (170, 210, 190)), "fake"

        def close(self):
            return None

    monkeypatch.setattr(art, "_GeneratorChain", FakeChain)
    monkeypatch.setattr(
        art, "remove_background", lambda image: Image.new("RGBA", (600, 600), (170, 210, 190, 255))
    )
    content = make_content()
    cache = tmp_path / "cache"
    first = art.build_art(content, cache_dir=cache, mock=False, seed=42)
    edited_data = copy.deepcopy(SIKLUS_AIR)
    edited_data["sections"][0]["visual"] = "a different clay sun above a small clay lake"
    edited = Infographic.model_validate(edited_data)
    second = art.build_art(edited, cache_dir=cache, mock=False, seed=42)
    assert first.generated == len(content.sections) + 1
    assert second.generated == 1
    assert second.cache_hits == len(content.sections)
    assert len(calls) == len(content.sections) + 2
