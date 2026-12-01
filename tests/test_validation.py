"""Tests for request validation and normalisation."""

from __future__ import annotations

import pytest

from src.config import DEFAULT_MODEL, MAX_INPUT_CHARS
from src.validation import ValidationError, validate_request


def _valid(**overrides):
    payload = {
        "mode": "generate",
        "content_type": "professional_email",
        "tone": "formal",
        "audience": "hiring managers",
        "target_length": "medium",
        "brief": "Thank the interviewer and ask about next steps.",
        "source_text": "",
        "temperature": 0.4,
        "model": DEFAULT_MODEL,
    }
    payload.update(overrides)
    return validate_request(**payload)


def test_valid_generate_request_is_normalised() -> None:
    request = _valid(brief="  Thank the interviewer.  ", tone=" formal ")
    assert request.mode == "generate"
    assert request.brief == "Thank the interviewer."
    assert request.tone == "formal"
    assert request.model == DEFAULT_MODEL


def test_generate_requires_a_brief() -> None:
    with pytest.raises(ValidationError, match="Brief is required"):
        _valid(brief="   ")


def test_rewrite_requires_source_text() -> None:
    with pytest.raises(ValidationError, match="Source text is required"):
        _valid(mode="rewrite", brief="Make it shorter.", source_text="")


def test_refine_modes_accept_source_text() -> None:
    for mode in ("rewrite", "expand", "shorten"):
        request = _valid(
            mode=mode,
            brief="Keep the meeting request.",
            source_text="Please find time tomorrow to review the plan.",
        )
        assert request.mode == mode
        assert request.source_text.startswith("Please find")


def test_invalid_content_type_is_rejected() -> None:
    with pytest.raises(ValidationError, match="Invalid content_type"):
        _valid(content_type="poem")


def test_invalid_mode_is_rejected() -> None:
    with pytest.raises(ValidationError, match="Invalid mode"):
        _valid(mode="translate")


def test_invalid_tone_and_length_are_rejected() -> None:
    with pytest.raises(ValidationError, match="Invalid tone"):
        _valid(tone="sarcastic")
    with pytest.raises(ValidationError, match="Invalid target_length"):
        _valid(target_length="tiny")


def test_temperature_bounds() -> None:
    assert _valid(temperature="0.2").temperature == 0.2
    with pytest.raises(ValidationError, match="Temperature must be between"):
        _valid(temperature=2.5)
    with pytest.raises(ValidationError, match="Temperature must be a number"):
        _valid(temperature="warm")


def test_brief_length_limit() -> None:
    with pytest.raises(ValidationError, match="Brief is"):
        _valid(brief="x" * (MAX_INPUT_CHARS + 1))


def test_audience_is_required_and_limited() -> None:
    with pytest.raises(ValidationError, match="Audience"):
        _valid(audience="   ")
    with pytest.raises(ValidationError, match="Audience"):
        _valid(audience="a" * 201)


def test_empty_model_is_rejected() -> None:
    with pytest.raises(ValidationError, match="model name is required"):
        _valid(model="  ")


def test_invalid_thinking_level_is_rejected() -> None:
    with pytest.raises(ValidationError, match="Invalid thinking_level"):
        _valid(thinking_level="extreme")


def test_valid_thinking_level_is_accepted() -> None:
    assert _valid(thinking_level="medium").thinking_level == "medium"
