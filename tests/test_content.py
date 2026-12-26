"""Tests for content validation and the Gemini content client (no network)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from content import (
    DEFAULT_MODEL,
    SIKLUS_AIR,
    ContentError,
    Infographic,
    MissingAPIKeyError,
    Section,
    build_prompt,
    count_words,
    generate_content,
    load_infographic,
    mock_content,
    parse_infographic,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "siklus_air.json"


class FakeInteractions:
    def __init__(self, replies: list[str] | Exception):
        self.replies = replies
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.replies, Exception):
            raise self.replies
        reply = self.replies.pop(0)
        return SimpleNamespace(output_text=reply)


class FakeClient:
    def __init__(self, replies):
        self.interactions = FakeInteractions(replies)


def test_example_json_matches_builtin_and_validates():
    item = load_infographic(EXAMPLE)
    builtin = Infographic.model_validate(SIKLUS_AIR)
    assert item.model_dump() == builtin.model_dump()
    assert item.title == "Siklus Air"
    assert 3 <= len(item.sections) <= 6
    assert all(count_words(section.body) <= 20 for section in item.sections)


def test_section_body_accepts_exactly_20_words():
    section = Section(
        heading="Uji",
        body=" ".join(["kata"] * 20),
        visual="a small blue clay water drop with a smiling face",
    )
    assert count_words(section.body) == 20


def test_section_body_rejects_21_words():
    with pytest.raises(ValidationError) as error:
        Section(
            heading="Uji",
            body=" ".join(["kata"] * 21),
            visual="a small blue clay water drop with a smiling face",
        )
    assert "21 words" in str(error.value)
    assert "limit is 20 words" in str(error.value)


def test_parse_infographic_reports_word_limit_as_content_error():
    data = copy.deepcopy(SIKLUS_AIR)
    data["sections"][0]["body"] = " ".join(["kata"] * 21)
    with pytest.raises(ContentError) as error:
        parse_infographic(data)
    assert "limit is 20 words" in str(error.value)


@pytest.mark.parametrize("count", [2, 7])
def test_section_count_is_limited_to_3_through_6(count):
    data = copy.deepcopy(SIKLUS_AIR)
    base = data["sections"][0]
    data["sections"] = []
    for index in range(count):
        section = copy.deepcopy(base)
        section["heading"] = f"Bagian {index + 1}"
        data["sections"].append(section)
    with pytest.raises(ValidationError):
        Infographic.model_validate(data)


def test_extra_fields_are_rejected():
    data = copy.deepcopy(SIKLUS_AIR)
    data["unexpected"] = "no"
    with pytest.raises(ContentError):
        parse_infographic(data)


def test_parse_accepts_json_in_code_fence_with_prose():
    raw = "Berikut hasilnya:\n```json\n" + json.dumps(SIKLUS_AIR, ensure_ascii=False) + "\n```\nSelesai."
    item = parse_infographic(raw)
    assert item.title == "Siklus Air"


def test_parse_rejects_empty_or_broken_json():
    with pytest.raises(ContentError):
        parse_infographic("   ")
    with pytest.raises(ContentError):
        parse_infographic("{not valid json")


def test_load_missing_file_has_clear_error(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(ContentError) as error:
        load_infographic(missing)
    assert "not found" in str(error.value)
    assert "examples/siklus_air.json" in str(error.value)


def test_generate_content_uses_current_interactions_api(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    client = FakeClient([json.dumps(SIKLUS_AIR, ensure_ascii=False)])
    item = generate_content("Siklus Air", "Indonesian", api_key="test-key", client=client)

    assert item.title == "Siklus Air"
    assert len(client.interactions.calls) == 1
    call = client.interactions.calls[0]
    assert call["model"] == DEFAULT_MODEL == "gemini-3.8-flash"
    assert call["store"] is False
    assert call["generation_config"]["thinking_level"] == "low"
    assert call["response_format"]["type"] == "text"
    assert call["response_format"]["mime_type"] == "application/json"
    schema = call["response_format"]["schema"]
    assert set(schema["properties"]) >= {"title", "subtitle", "sections", "footer"}
    assert "20 words" in build_prompt("Siklus Air", "Indonesian")
    assert "English only" in build_prompt("Siklus Air", "Indonesian")


def test_generate_content_repairs_one_invalid_answer():
    client = FakeClient(["not json at all", json.dumps(SIKLUS_AIR, ensure_ascii=False)])
    item = generate_content("Siklus Air", api_key="test-key", client=client)
    assert item.title == "Siklus Air"
    assert len(client.interactions.calls) == 2
    assert "failed validation" in client.interactions.calls[1]["input"]


def test_generate_content_fails_after_bad_repair():
    client = FakeClient(["not json", "still not json"])
    with pytest.raises(ContentError) as error:
        generate_content("Siklus Air", api_key="test-key", client=client)
    assert "still failed validation" in str(error.value)


def test_generate_content_does_not_leak_api_key_in_error():
    secret = "AIza-super-secret-value"
    client = FakeClient(RuntimeError(f"bad request with {secret}"))
    with pytest.raises(ContentError) as error:
        generate_content("Siklus Air", api_key=secret, client=client)
    assert secret not in str(error.value)
    assert "***" in str(error.value)


def test_missing_api_key_has_colab_fix(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError) as error:
        generate_content("Siklus Air")
    text = str(error.value)
    assert "GEMINI_API_KEY" in text
    assert "Secrets" in text
    assert "CONTENT_JSON" in text


def test_mock_content_other_topic_in_indonesian_and_english():
    indo = mock_content("Fotosintesis", "Indonesian")
    assert indo.title == "Fotosintesis"
    assert 3 <= len(indo.sections) <= 6
    assert all(count_words(section.body) <= 20 for section in indo.sections)

    english = mock_content("Fotosintesis", "English")
    assert "What is it?" in [section.heading for section in english.sections]
    assert all(count_words(section.body) <= 20 for section in english.sections)


def test_mock_content_water_cycle_in_english():
    item = mock_content("Siklus Air", "English")
    assert item.title == "The Water Cycle"
    assert item.sections[0].heading == "Evaporation"
    # Visual descriptions stay in English for the image model.
    assert "clay sun" in item.sections[0].visual.lower()
