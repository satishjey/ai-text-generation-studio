"""Tests for the Gemini generator wrapper, with the API client mocked."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.config import DEFAULT_MODEL, model_supports_temperature
from src.generator import (
    MissingAPIKeyError,
    StreamDelta,
    TextGenerator,
    require_api_key,
)
from src.validation import validate_request


class FakeInteraction:
    def __init__(
        self,
        text: str,
        model: str = DEFAULT_MODEL,
        usage: object | None = None,
    ) -> None:
        self.output_text = text
        self.model = model
        self.usage = usage or SimpleNamespace(
            prompt_tokens=11,
            completion_tokens=29,
            total_tokens=40,
        )


class FakeDelta:
    def __init__(self, content: str | None, delta_type: str = "text") -> None:
        self.type = delta_type
        self.text = content


class FakeEvent:
    def __init__(
        self,
        event_type: str,
        *,
        text: str | None = None,
        interaction: object | None = None,
        delta_type: str = "text",
    ) -> None:
        self.event_type = event_type
        self.delta = FakeDelta(text, delta_type=delta_type) if text is not None or event_type == "step.delta" else None
        self.interaction = interaction


class FakeClient:
    def __init__(self, interaction=None, stream=None) -> None:
        self._interaction = interaction
        self._stream = stream or []
        self.calls: list[dict] = []
        self.interactions = SimpleNamespace(create=self.create)

    def create(self, **params):
        self.calls.append(params)
        if params.get("stream"):
            return iter(self._stream)
        return self._interaction


def _request(**overrides):
    payload = {
        "mode": "generate",
        "content_type": "product_description",
        "tone": "persuasive",
        "audience": "small business owners",
        "target_length": "short",
        "brief": "Describe an invoice app for freelancers in Hong Kong.",
        "model": DEFAULT_MODEL,
    }
    payload.update(overrides)
    return validate_request(**payload)


def test_generate_returns_text_model_and_usage() -> None:
    client = FakeClient(
        interaction=FakeInteraction("A clear product description.")
    )
    generator = TextGenerator(api_key="test-key", client=client)
    result = generator.generate(_request())
    assert result.text == "A clear product description."
    assert result.model == DEFAULT_MODEL
    assert result.prompt_tokens == 11
    assert result.completion_tokens == 29
    assert result.total_tokens == 40
    assert result.latency_ms >= 0
    params = client.calls[0]
    assert params["stream"] is False
    assert params["store"] is False
    assert params["model"] == DEFAULT_MODEL
    assert params["system_instruction"]
    assert "invoice app" in params["input"]
    assert params["generation_config"]["thinking_level"] == "low"
    assert params["generation_config"]["max_output_tokens"] == 400
    # gemini-3.8-flash is Gemini 3.6+, so temperature must not be sent.
    assert "temperature" not in params["generation_config"]


def test_temperature_is_sent_only_for_models_that_support_it() -> None:
    client = FakeClient(interaction=FakeInteraction("Draft.", model="gemini-2.5-flash"))
    generator = TextGenerator(api_key="test-key", client=client)
    generator.generate(_request(model="gemini-2.5-flash", temperature=0.4))
    config = client.calls[0]["generation_config"]
    assert config["temperature"] == 0.4


def test_generate_stream_yields_deltas_then_a_result() -> None:
    usage = SimpleNamespace(prompt_tokens=8, completion_tokens=6, total_tokens=14)
    final = FakeInteraction("Hello world.", usage=usage)
    client = FakeClient(
        stream=[
            FakeEvent("step.delta", text="Hello "),
            FakeEvent("step.delta", text="world."),
            FakeEvent("interaction.completed", interaction=final),
        ]
    )
    generator = TextGenerator(api_key="test-key", client=client)
    events = list(generator.generate_stream(_request()))
    deltas = [event.text for event in events if isinstance(event, StreamDelta)]
    results = [event for event in events if not isinstance(event, StreamDelta)]
    assert deltas == ["Hello ", "world."]
    assert len(results) == 1
    assert results[0].text == "Hello world."
    assert results[0].total_tokens == 14
    assert client.calls[0]["stream"] is True


def test_stream_ignores_non_text_deltas() -> None:
    client = FakeClient(
        stream=[
            FakeEvent("step.delta", text="hidden", delta_type="thought"),
            FakeEvent("step.delta", text="Visible draft."),
            FakeEvent("interaction.completed", interaction=FakeInteraction("Visible draft.")),
        ]
    )
    generator = TextGenerator(api_key="test-key", client=client)
    events = list(generator.generate_stream(_request()))
    deltas = [event.text for event in events if isinstance(event, StreamDelta)]
    assert deltas == ["Visible draft."]


def test_require_api_key_explains_the_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY is not set"):
        require_api_key()


def test_constructor_requires_a_key_when_no_client_is_injected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        TextGenerator()


def test_gemini_key_is_preferred_over_google_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-preferred")
    monkeypatch.setenv("GOOGLE_API_KEY", "google-fallback")
    assert require_api_key() == "gemini-preferred"


def test_google_api_key_is_accepted_as_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-fallback")
    assert require_api_key() == "google-fallback"


def test_model_supports_temperature_matches_official_docs() -> None:
    assert model_supports_temperature("gemini-2.5-flash") is True
    assert model_supports_temperature("gemini-3.5-flash") is True
    assert model_supports_temperature("gemini-3.8-flash") is False
    assert model_supports_temperature("gemini-4-hydrogen") is False
