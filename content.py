"""Content generation and validation for Claymaker.

The only required input is a topic. Gemini writes the content as JSON. The
result is always checked with Pydantic before any image is generated. A JSON
file can be used instead, so the project still works without an API key.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_LANGUAGE = "Indonesian"
MIN_SECTIONS = 3
MAX_SECTIONS = 6
MAX_BODY_WORDS = 20

# These limits keep the infographic inside the fixed canvas. The word limit for
# a section body is a hard rule from the project brief.
MAX_TITLE_CHARS = 80
MAX_SUBTITLE_CHARS = 160
MAX_HEADING_CHARS = 80
MAX_FOOTER_CHARS = 140
MAX_VISUAL_CHARS = 400


class ContentError(RuntimeError):
    """The content could not be read, generated, or validated."""


class MissingAPIKeyError(ContentError):
    """No Gemini API key was supplied."""


def count_words(text: str) -> int:
    """Count words the same way the validator does: split on whitespace."""
    return len(text.split())


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "root"
        lines.append(f"- {loc}: {err.get('msg', 'invalid value')}")
    return "\n".join(lines)


class Section(BaseModel):
    """One infographic card."""

    model_config = ConfigDict(extra="forbid")

    heading: str = Field(
        min_length=2,
        max_length=MAX_HEADING_CHARS,
        description="Short section heading in the requested language. At most 8 words.",
    )
    body: str = Field(
        description=(
            "Section body in the requested language. HARD LIMIT: 20 words or fewer. "
            "Prefer 10 to 16 words. Use one or two short sentences."
        ),
    )
    visual: str = Field(
        max_length=MAX_VISUAL_CHARS,
        description=(
            "English only. One clay object or small clay scene that shows this section. "
            "Describe shapes, colors, and action. Never ask for text, letters, numbers, "
            "labels, signs, logos, or watermarks."
        ),
    )

    @field_validator("heading", "body", "visual", mode="before")
    @classmethod
    def _must_be_text(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("must be a string")
        return _clean(value)

    @field_validator("heading")
    @classmethod
    def _heading_length(cls, value: str) -> str:
        if len(value) < 2:
            raise ValueError("heading is too short")
        if len(value) > MAX_HEADING_CHARS:
            raise ValueError(f"heading must be {MAX_HEADING_CHARS} characters or fewer")
        return value

    @field_validator("body")
    @classmethod
    def _body_word_limit(cls, value: str) -> str:
        words = count_words(value)
        if words == 0:
            raise ValueError("body must not be empty")
        if words > MAX_BODY_WORDS:
            raise ValueError(
                f"body has {words} words; the limit is {MAX_BODY_WORDS} words"
            )
        return value

    @field_validator("visual")
    @classmethod
    def _visual_rules(cls, value: str) -> str:
        if len(value) < 8:
            raise ValueError("visual description is too short")
        if len(value) > MAX_VISUAL_CHARS:
            raise ValueError(
                f"visual description must be {MAX_VISUAL_CHARS} characters or fewer"
            )
        if "\n" in value:
            raise ValueError("visual description must be one line")
        return value


class Infographic(BaseModel):
    """Validated content for one infographic."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(
        min_length=2,
        max_length=MAX_TITLE_CHARS,
        description="Short, catchy infographic title in the requested language.",
    )
    subtitle: str = Field(
        min_length=2,
        max_length=MAX_SUBTITLE_CHARS,
        description="One short introductory line in the requested language.",
    )
    sections: list[Section] = Field(
        min_length=MIN_SECTIONS,
        max_length=MAX_SECTIONS,
        description="3 to 6 sections, in a clear reading order.",
    )
    footer: str = Field(
        min_length=2,
        max_length=MAX_FOOTER_CHARS,
        description="One short closing line in the requested language.",
    )
    header_visual: str | None = Field(
        default=None,
        max_length=MAX_VISUAL_CHARS,
        description=(
            "Optional. English only. One cheerful clay diorama that represents the "
            "whole topic for the header image. Never ask for text, letters, numbers, "
            "labels, signs, logos, or watermarks."
        ),
    )

    @field_validator("title", "subtitle", "footer", "header_visual", mode="before")
    @classmethod
    def _clean_text(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("must be a string")
        return _clean(value)

    @field_validator("title")
    @classmethod
    def _title_length(cls, value: str) -> str:
        if len(value) < 2 or len(value) > MAX_TITLE_CHARS:
            raise ValueError(f"title must be 2 to {MAX_TITLE_CHARS} characters")
        return value

    @field_validator("subtitle")
    @classmethod
    def _subtitle_length(cls, value: str) -> str:
        if len(value) < 2 or len(value) > MAX_SUBTITLE_CHARS:
            raise ValueError(f"subtitle must be 2 to {MAX_SUBTITLE_CHARS} characters")
        return value

    @field_validator("footer")
    @classmethod
    def _footer_length(cls, value: str) -> str:
        if len(value) < 2 or len(value) > MAX_FOOTER_CHARS:
            raise ValueError(f"footer must be 2 to {MAX_FOOTER_CHARS} characters")
        return value

    @field_validator("header_visual")
    @classmethod
    def _header_visual_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if len(value) < 8:
            raise ValueError("header_visual is too short")
        if len(value) > MAX_VISUAL_CHARS:
            raise ValueError(
                f"header_visual must be {MAX_VISUAL_CHARS} characters or fewer"
            )
        return value

    def header_prompt_subject(self, topic: str | None = None) -> str:
        """Return a stable English subject for the header image.

        When header_visual is present, text edits to the title, subtitle, or
        footer do not change the image prompt. That lets the image cache work.
        """
        if self.header_visual:
            return self.header_visual
        subject = _clean(topic or self.title)
        return (
            f"a cheerful clay diorama that represents {subject}, with small colorful "
            "handmade clay objects arranged as an educational hero scene"
        )


def _extract_json_object(raw: str) -> str | None:
    """Return the first {...} block in a string, if there is one."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return raw[start : end + 1]


def _strip_code_fence(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_infographic(raw: str | bytes | dict[str, Any]) -> Infographic:
    """Validate JSON text, bytes, or a dict. Raise ContentError on failure."""
    if isinstance(raw, dict):
        try:
            return Infographic.model_validate(raw)
        except ValidationError as exc:
            raise ContentError(
                "Infographic JSON failed validation:\n" + _format_validation_error(exc)
            ) from exc

    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ContentError("Content file is not valid UTF-8 text.") from exc

    if not isinstance(raw, str) or not raw.strip():
        raise ContentError("Content JSON is empty. Provide JSON text or a JSON file.")

    text = _strip_code_fence(raw)
    try:
        return Infographic.model_validate_json(text)
    except ValidationError as exc:
        # Tolerate prose around the JSON object, but still validate the object.
        candidate = _extract_json_object(text)
        if candidate and candidate != text:
            try:
                return Infographic.model_validate_json(candidate)
            except ValidationError as inner:
                exc = inner
        raise ContentError(
            "Infographic JSON failed validation:\n" + _format_validation_error(exc)
        ) from exc


def load_infographic(path: str | os.PathLike[str]) -> Infographic:
    """Read and validate a hand-written JSON file."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise ContentError(
            f"Content JSON file not found: {p}\n"
            "Check CONTENT_JSON (or --content-json). Use examples/siklus_air.json as a template."
        )
    try:
        raw = p.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ContentError(f"Could not read content JSON file {p}: {exc}") from exc
    return parse_infographic(raw)


def build_prompt(topic: str, language: str = DEFAULT_LANGUAGE) -> str:
    """Build the Gemini prompt for one infographic."""
    return f"""You write content for a clay-style educational infographic.

Topic: {topic}
Language for title, subtitle, headings, bodies, and footer: {language}

Return one JSON object only. No Markdown, no code fence, no extra text.
Follow the JSON schema exactly.

Rules:
- title: 2 to 8 words, catchy and clear.
- subtitle: one short line that explains the topic.
- sections: 4 or 5 sections are best. Use 3 to 6 sections. Order them as a clear story.
- heading: short, at most 8 words.
- body: write in {language}. HARD LIMIT: 20 words or fewer. Count words separated by spaces. Aim for 12 to 17 words. Use one or two short, correct sentences.
- visual: write in English only. Describe one simple clay object or small clay scene that shows the section. Give shapes, colors, and action. The image must contain no text. Never ask for letters, numbers, labels, signs, logos, or watermarks.
- header_visual: write in English only. Describe one cheerful clay diorama that represents the whole topic. The image must contain no text.
- footer: one short closing line in {language}. You may end with "Claymaker".
- All facts must be correct and easy for a general audience to understand.
- Do not use newlines inside JSON strings.
"""


def _safe_error(exc: Exception, secret: str | None = None) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if secret:
        text = text.replace(secret, "***")
    return text[:900]


def _make_client(api_key: str):
    try:
        from google import genai
    except ImportError as exc:  # pragma: no cover - exercised only without dependency
        raise ContentError(
            "The google-genai package is missing. Run: pip install -r requirements.txt"
        ) from exc
    return genai.Client(api_key=api_key)


def _extract_text(interaction: Any) -> str:
    text = getattr(interaction, "output_text", None)
    if callable(text):
        text = text()
    if not text:
        raise ContentError("Gemini returned an empty answer. Try again or use a JSON file.")
    return str(text)


def generate_content(
    topic: str,
    language: str = DEFAULT_LANGUAGE,
    *,
    api_key: str | None = None,
    model: str | None = None,
    client: Any | None = None,
) -> Infographic:
    """Ask Gemini for infographic content and validate the answer.

    Uses the current Gemini Interactions API with a Pydantic-generated JSON
    schema. The API key is never logged or written to disk.
    """
    topic = _clean(topic or "")
    if not topic:
        raise ContentError("Topic is empty. Type a topic, for example: Siklus Air")
    language = _clean(language or DEFAULT_LANGUAGE)

    key = api_key or os.environ.get("GEMINI_API_KEY")
    if client is None and not key:
        raise MissingAPIKeyError(
            "GEMINI_API_KEY is missing.\n"
            "In Colab: open the key icon (Secrets), add GEMINI_API_KEY, enable notebook "
            "access, then Run all again. Or set CONTENT_JSON to use a JSON file instead."
        )

    model_name = _clean(model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL)
    if client is None:
        client = _make_client(key)  # type: ignore[arg-type]

    prompt = build_prompt(topic, language)
    response_format = {
        "type": "text",
        "mime_type": "application/json",
        "schema": Infographic.model_json_schema(),
    }

    def ask(input_text: str) -> str:
        interaction = client.interactions.create(
            model=model_name,
            input=input_text,
            response_format=response_format,
            generation_config={"max_output_tokens": 4096, "thinking_level": "low"},
            store=False,
        )
        return _extract_text(interaction)

    try:
        raw = ask(prompt)
    except Exception as exc:
        raise ContentError(
            "Gemini request failed: "
            + _safe_error(exc, key)
            + "\nCheck that GEMINI_API_KEY is valid, the model name is available on the "
            "free tier, and this notebook has network access. You can also use CONTENT_JSON."
        ) from exc

    try:
        return parse_infographic(raw)
    except ContentError as first_error:
        # One repair attempt with the validator errors included.
        repair_prompt = (
            prompt
            + "\n\nYour previous answer failed validation. Return a corrected JSON object "
            "only.\nPrevious answer:\n"
            + raw[:5000]
            + "\nValidation errors:\n"
            + str(first_error)
        )
        try:
            repaired = ask(repair_prompt)
        except Exception as exc:
            raise ContentError(
                "Gemini request failed during the JSON repair step: "
                + _safe_error(exc, key)
            ) from exc
        try:
            return parse_infographic(repaired)
        except ContentError as second_error:
            raise ContentError(
                "Gemini returned JSON that still failed validation.\n"
                f"{first_error}\nAfter repair:\n{second_error}"
            ) from second_error


# A hand-written demo. It is used by mock mode and by examples/siklus_air.json.
SIKLUS_AIR: dict[str, Any] = {
    "title": "Siklus Air",
    "subtitle": "Perjalanan air dari laut ke langit, lalu kembali ke bumi.",
    "sections": [
        {
            "heading": "Penguapan",
            "body": "Matahari memanaskan air di laut, danau, dan sungai. Air berubah menjadi uap yang naik ke udara.",
            "visual": "a smiling yellow clay sun warming a wavy blue clay ocean with tiny rising white steam curls",
        },
        {
            "heading": "Pengembunan",
            "body": "Uap air naik lalu mendingin. Uap berubah menjadi titik air kecil yang berkumpul membentuk awan.",
            "visual": "a fluffy white and pale blue clay cloud with tiny round water droplets forming inside it",
        },
        {
            "heading": "Hujan",
            "body": "Awan yang semakin berat melepaskan air. Air turun ke bumi sebagai hujan, salju, atau es.",
            "visual": "a plump pastel clay cloud dropping large blue teardrop-shaped clay raindrops",
        },
        {
            "heading": "Aliran Air",
            "body": "Air hujan mengalir di permukaan tanah menuju sungai, danau, dan akhirnya kembali ke laut.",
            "visual": "a winding turquoise clay river flowing between soft green clay hills toward a small blue lake",
        },
        {
            "heading": "Air Tanah",
            "body": "Sebagian air meresap ke dalam tanah. Akar tumbuhan menyerapnya dan menyimpannya untuk kehidupan.",
            "visual": "a cutaway clay block of brown soil with roots, a small green sprout, and a glowing blue underground water pool",
        },
    ],
    "footer": "Claymaker • Infografis pendidikan dalam bahasa Indonesia",
    "header_visual": "a cheerful clay diorama of the water cycle with a bright sun, fluffy cloud, blue raindrops, green mountain, winding river and ocean arranged in a circle",
}


def _generic_mock(topic: str, language: str) -> Infographic:
    topic = _clean(topic)
    is_english = language.strip().lower().startswith("english")
    if is_english:
        data: dict[str, Any] = {
            "title": topic.title()[:MAX_TITLE_CHARS] or "New Topic",
            "subtitle": "A simple mock infographic for checking the layout.",
            "sections": [
                {
                    "heading": "What is it?",
                    "body": f"{topic} is the main idea of this mock card. Replace it with real text later.",
                    "visual": "a round pastel clay light bulb with a small smiling face and soft fingerprints",
                },
                {
                    "heading": "Why it matters",
                    "body": "This second card shows why the topic is useful and interesting for readers.",
                    "visual": "a big coral clay heart with two small yellow clay stars beside it",
                },
                {
                    "heading": "How it works",
                    "body": "Three simple steps explain the idea. Each step fits into one short sentence.",
                    "visual": "three chunky clay arrow pieces in mint, blue, and pink pointing in a circle",
                },
                {
                    "heading": "In daily life",
                    "body": "Readers meet this topic at home, at school, and in the world around them.",
                    "visual": "a tiny handmade clay house with a green garden and a smiling orange sun",
                },
            ],
            "footer": "Claymaker • Mock content for layout checks",
            "header_visual": "a cheerful clay diorama with a bright sun, fluffy cloud, green hill, tiny house, and rainbow colored clay shapes",
        }
    else:
        short_topic = topic.title()[:56]
        data = {
            "title": short_topic or "Topik Baru",
            "subtitle": "Contoh konten mock untuk menguji tata letak infografis.",
            "sections": [
                {
                    "heading": f"Apa itu {topic}?",
                    "body": f"{topic} adalah topik utama pada kartu contoh ini. Ganti teksnya dengan penjelasan nyata.",
                    "visual": "a round pastel clay light bulb with a small smiling face and soft fingerprints",
                },
                {
                    "heading": "Mengapa penting?",
                    "body": "Kartu kedua menunjukkan alasan topik ini berguna dan menarik untuk dipelajari.",
                    "visual": "a big coral clay heart with two small yellow clay stars beside it",
                },
                {
                    "heading": "Bagaimana prosesnya?",
                    "body": "Tiga langkah sederhana menjelaskan ide utama. Setiap langkah ditulis dalam satu kalimat singkat.",
                    "visual": "three chunky clay arrow pieces in mint, blue, and pink pointing in a circle",
                },
                {
                    "heading": "Contoh sehari-hari",
                    "body": "Topik ini dapat ditemukan di rumah, di sekolah, dan di lingkungan sekitar kita.",
                    "visual": "a tiny handmade clay house with a green garden and a smiling orange sun",
                },
            ],
            "footer": "Claymaker • Konten mock untuk uji tata letak",
            "header_visual": "a cheerful clay diorama with a bright sun, fluffy cloud, green hill, tiny house, and rainbow colored clay shapes",
        }
    return Infographic.model_validate(data)


def mock_content(topic: str = "Siklus Air", language: str = DEFAULT_LANGUAGE) -> Infographic:
    """Return demo content without an API call or model download."""
    clean_topic = _clean(topic or "Siklus Air")
    if "siklus air" in clean_topic.lower() or "water cycle" in clean_topic.lower():
        if language.strip().lower().startswith("english"):
            return Infographic.model_validate(
                {
                    "title": "The Water Cycle",
                    "subtitle": "Water travels from the sea to the sky, then back to Earth.",
                    "sections": [
                        {
                            "heading": "Evaporation",
                            "body": "The sun warms water in oceans, lakes, and rivers. Water turns into vapor and rises into the air.",
                            "visual": "a smiling yellow clay sun warming a wavy blue clay ocean with tiny rising white steam curls",
                        },
                        {
                            "heading": "Condensation",
                            "body": "Water vapor rises and cools. It turns into tiny drops that gather together and form clouds.",
                            "visual": "a fluffy white and pale blue clay cloud with tiny round water droplets forming inside it",
                        },
                        {
                            "heading": "Precipitation",
                            "body": "Heavy clouds release water. It falls to Earth as rain, snow, or hail.",
                            "visual": "a plump pastel clay cloud dropping large blue teardrop-shaped clay raindrops",
                        },
                        {
                            "heading": "Runoff",
                            "body": "Rain flows over the ground into streams and rivers. The water travels back toward the sea.",
                            "visual": "a winding turquoise clay river flowing between soft green clay hills toward a small blue lake",
                        },
                        {
                            "heading": "Groundwater",
                            "body": "Some water soaks into the soil. Plant roots absorb it and store it for life.",
                            "visual": "a cutaway clay block of brown soil with roots, a small green sprout, and a glowing blue underground water pool",
                        },
                    ],
                    "footer": "Claymaker • Educational infographic",
                    "header_visual": SIKLUS_AIR["header_visual"],
                }
            )
        return Infographic.model_validate(SIKLUS_AIR)
    return _generic_mock(clean_topic, language)


def dump_infographic(infographic: Infographic, path: str | os.PathLike[str]) -> Path:
    """Write validated content as pretty JSON (no secrets are present)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = infographic.model_dump(exclude_none=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    # Small helper: python content.py examples/siklus_air.json
    import sys

    if len(sys.argv) != 2:
        print("Usage: python content.py <content.json>")
        raise SystemExit(2)
    try:
        item = load_infographic(sys.argv[1])
    except ContentError as exc:
        print(exc)
        raise SystemExit(1)
    print(f"OK: {item.title} ({len(item.sections)} sections)")
