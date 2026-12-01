"""Input validation for single generations and batch rows."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import (
    AVAILABLE_MODELS,
    CONTENT_TYPES,
    DEFAULT_AUDIENCE,
    DEFAULT_LENGTH,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_THINKING_LEVEL,
    DEFAULT_TONE,
    LENGTHS,
    MAX_AUDIENCE_CHARS,
    MAX_INPUT_CHARS,
    MAX_TEMPERATURE,
    MIN_TEMPERATURE,
    MODES,
    THINKING_LEVELS,
    TONES,
    get_default_model,
)


class ValidationError(ValueError):
    """Raised when a generation request or batch row is not usable."""


@dataclass(frozen=True)
class GenerationRequest:
    """A validated request that can be turned into a prompt and sent to Gemini."""

    mode: str
    content_type: str
    tone: str
    audience: str
    target_length: str
    brief: str = ""
    source_text: str = ""
    temperature: float = DEFAULT_TEMPERATURE
    thinking_level: str = DEFAULT_THINKING_LEVEL
    model: str = DEFAULT_MODEL


def _clean(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _require_choice(field: str, value: str, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        choices = ", ".join(allowed)
        raise ValidationError(f"Invalid {field} '{value}'. Expected one of: {choices}.")
    return value


def _require_text(field: str, value: str, *, max_chars: int) -> str:
    if not value:
        raise ValidationError(f"{field} is required.")
    if len(value) > max_chars:
        raise ValidationError(
            f"{field} is {len(value)} characters; the limit is {max_chars}."
        )
    return value


def _parse_temperature(value: object) -> float:
    if value is None or value == "":
        return DEFAULT_TEMPERATURE
    try:
        temperature = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Temperature must be a number.") from exc
    if temperature < MIN_TEMPERATURE or temperature > MAX_TEMPERATURE:
        raise ValidationError(
            f"Temperature must be between {MIN_TEMPERATURE} and {MAX_TEMPERATURE}."
        )
    return temperature


def validate_request(
    *,
    mode: str,
    content_type: str,
    tone: str = DEFAULT_TONE,
    audience: str = DEFAULT_AUDIENCE,
    target_length: str = DEFAULT_LENGTH,
    brief: str = "",
    source_text: str = "",
    temperature: object = DEFAULT_TEMPERATURE,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    model: str | None = None,
) -> GenerationRequest:
    """Validate and normalise a generation request.

    ``generate`` requires a brief. ``rewrite``, ``expand``, and ``shorten``
    require source text. An optional brief may be supplied as extra guidance
    when refining existing text.
    """
    mode = _require_choice("mode", _clean(mode), MODES)
    content_type = _require_choice("content_type", _clean(content_type), CONTENT_TYPES)
    tone = _require_choice("tone", _clean(tone) or DEFAULT_TONE, TONES)
    target_length = _require_choice(
        "target_length", _clean(target_length) or DEFAULT_LENGTH, LENGTHS
    )
    audience = _require_text(
        "Audience",
        _clean(audience),
        max_chars=MAX_AUDIENCE_CHARS,
    )
    brief = _clean(brief)
    source_text = _clean(source_text)
    if brief and len(brief) > MAX_INPUT_CHARS:
        raise ValidationError(
            f"Brief is {len(brief)} characters; the limit is {MAX_INPUT_CHARS}."
        )
    if source_text and len(source_text) > MAX_INPUT_CHARS:
        raise ValidationError(
            f"Source text is {len(source_text)} characters; "
            f"the limit is {MAX_INPUT_CHARS}."
        )

    if mode == "generate":
        _require_text("Brief", brief, max_chars=MAX_INPUT_CHARS)
    else:
        _require_text("Source text", source_text, max_chars=MAX_INPUT_CHARS)

    resolved_model = _clean(model) if model is not None else get_default_model()
    if not resolved_model:
        raise ValidationError("A model name is required.")
    # Allow the documented models, and also a custom value so the UI can be
    # pointed at a newer public Gemini model without a code change.
    if resolved_model not in AVAILABLE_MODELS and "/" not in resolved_model and "-" not in resolved_model:
        raise ValidationError(f"Invalid model name '{resolved_model}'.")

    thinking = _require_choice(
        "thinking_level",
        _clean(thinking_level) or DEFAULT_THINKING_LEVEL,
        THINKING_LEVELS,
    )

    return GenerationRequest(
        mode=mode,
        content_type=content_type,
        tone=tone,
        audience=audience,
        target_length=target_length,
        brief=brief,
        source_text=source_text,
        temperature=_parse_temperature(temperature),
        thinking_level=thinking,
        model=resolved_model,
    )
