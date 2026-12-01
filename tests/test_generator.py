"""Tests for the Gemini generator wrapper, with the API client mocked."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.config import DEFAULT_MODEL, fallback_chain, model_supports_temperature
from src.generator import (
    CapacityError,
    MissingAPIKeyError,
    StatusUpdate,
    StreamDelta,
    TextGenerator,
    is_auth_error,
    is_transient_capacity_error,
    require_api_key,
)
from src.validation import validate_request


class FakeAPIError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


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
        self.delta = (
            FakeDelta(text, delta_type=delta_type)
            if text is not None or event_type == "step.delta"
            else None
        )
        self.interaction = interaction


class ScriptedClient:
    """A fake Gemini client that returns a planned sequence of results or errors."""

    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.interactions = SimpleNamespace(create=self.create)

    def create(self, **params):
        self.calls.append(params)
        if not self.outcomes:
            raise AssertionError("Unexpected extra API call")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if params.get("stream"):
            return iter(outcome)
        return outcome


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
    client = ScriptedClient([FakeInteraction("A clear product description.")])
    sleeps: list[float] = []
    generator = TextGenerator(api_key="test-key", client=client, sleeper=sleeps.append)
    result = generator.generate(_request())
    assert result.text == "A clear product description."
    assert result.model == DEFAULT_MODEL
    assert result.prompt_tokens == 11
    assert result.completion_tokens == 29
    assert result.total_tokens == 40
    assert result.latency_ms >= 0
    assert result.retried is False
    assert result.fallback_used is False
    assert result.notes == ""
    assert sleeps == []
    params = client.calls[0]
    assert params["stream"] is False
    assert params["store"] is False
    assert params["model"] == DEFAULT_MODEL
    assert params["system_instruction"]
    assert "invoice app" in params["input"]
    assert params["generation_config"]["thinking_level"] == "low"
    assert params["generation_config"]["max_output_tokens"] == 400
    # gemini-3.5-flash-lite still honours temperature.
    assert params["generation_config"]["temperature"] == 0.6


def test_temperature_is_omitted_for_models_that_ignore_it() -> None:
    client = ScriptedClient(
        [FakeInteraction("Draft.", model="gemini-3.8-flash")]
    )
    generator = TextGenerator(api_key="test-key", client=client, sleeper=lambda _: None)
    generator.generate(_request(model="gemini-3.8-flash", temperature=0.4))
    config = client.calls[0]["generation_config"]
    assert "temperature" not in config


def test_temperature_is_sent_for_gemini_3_5() -> None:
    client = ScriptedClient([FakeInteraction("Draft.", model="gemini-3.5-flash")])
    generator = TextGenerator(api_key="test-key", client=client, sleeper=lambda _: None)
    generator.generate(_request(model="gemini-3.5-flash", temperature=0.4))
    assert client.calls[0]["generation_config"]["temperature"] == 0.4


def test_retries_after_503_then_succeeds_on_the_same_model() -> None:
    client = ScriptedClient(
        [
            FakeAPIError("The model is overloaded", status_code=503),
            FakeInteraction("Recovered draft.", model="gemini-4-hydrogen"),
        ]
    )
    sleeps: list[float] = []
    generator = TextGenerator(api_key="test-key", client=client, sleeper=sleeps.append)
    result = generator.generate(_request(model="gemini-4-hydrogen"))
    assert result.text == "Recovered draft."
    assert result.model == "gemini-4-hydrogen"
    assert result.retried is True
    assert result.fallback_used is False
    assert "retry" in result.notes.lower()
    assert sleeps == [1]
    assert [call["model"] for call in client.calls] == [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
    ]


def test_falls_back_to_flash_lite_after_persistent_503() -> None:
    # One initial attempt plus three retries (1s, 2s, 4s) on the selected model.
    failures = [
        FakeAPIError("service_unavailable", status_code=503) for _ in range(4)
    ]
    client = ScriptedClient(
        failures + [FakeInteraction("Lite draft.", model="gemini-3.5-flash-lite")]
    )
    sleeps: list[float] = []
    generator = TextGenerator(api_key="test-key", client=client, sleeper=sleeps.append)
    result = generator.generate(_request(model="gemini-4-hydrogen"))
    assert result.text == "Lite draft."
    assert result.model == "gemini-3.5-flash-lite"
    assert result.fallback_used is True
    assert result.requested_model == "gemini-4-hydrogen"
    assert "gemini-4-hydrogen" in result.notes
    assert "gemini-3.5-flash-lite" in result.notes
    assert sleeps == [1, 2, 4]
    assert [call["model"] for call in client.calls] == [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
    ]


def test_does_not_fallback_on_invalid_api_key() -> None:
    client = ScriptedClient(
        [FakeAPIError("API key not valid. Please pass a valid API key.", status_code=400)]
    )
    sleeps: list[float] = []
    generator = TextGenerator(api_key="test-key", client=client, sleeper=sleeps.append)
    with pytest.raises(FakeAPIError, match="API key not valid"):
        generator.generate(_request(model="gemini-4-hydrogen"))
    assert sleeps == []
    assert len(client.calls) == 1


def test_capacity_error_when_all_fallbacks_fail() -> None:
    # Selected model already in the fallback chain, so three models are tried.
    # Each gets 4 attempts.
    failures = [
        FakeAPIError("503 high demand", status_code=503) for _ in range(4 * 3)
    ]
    client = ScriptedClient(failures)
    sleeps: list[float] = []
    generator = TextGenerator(api_key="test-key", client=client, sleeper=sleeps.append)
    with pytest.raises(CapacityError, match="high-demand"):
        generator.generate(_request(model="gemini-3.5-flash-lite"))
    assert [call["model"] for call in client.calls] == (
        ["gemini-3.5-flash-lite"] * 4
        + ["gemini-3.6-flash"] * 4
        + ["gemini-3.8-flash"] * 4
    )
    assert sleeps == [1, 2, 4] * 3


def test_generate_stream_yields_status_then_fallback_text() -> None:
    failures = [FakeAPIError("503", status_code=503) for _ in range(4)]
    usage = SimpleNamespace(prompt_tokens=8, completion_tokens=6, total_tokens=14)
    final = FakeInteraction("Hello world.", model="gemini-3.5-flash-lite", usage=usage)
    client = ScriptedClient(
        failures
        + [
            [
                FakeEvent("step.delta", text="Hello "),
                FakeEvent("step.delta", text="world."),
                FakeEvent("interaction.completed", interaction=final),
            ]
        ]
    )
    generator = TextGenerator(api_key="test-key", client=client, sleeper=lambda _: None)
    events = list(generator.generate_stream(_request(model="gemini-4-neon")))
    statuses = [event.message for event in events if isinstance(event, StatusUpdate)]
    deltas = [event.text for event in events if isinstance(event, StreamDelta)]
    results = [
        event
        for event in events
        if not isinstance(event, (StreamDelta, StatusUpdate))
    ]
    assert any("Retrying in 1s" in message for message in statuses)
    assert any("Falling back to `gemini-3.5-flash-lite`" in message for message in statuses)
    assert deltas == ["Hello ", "world."]
    assert len(results) == 1
    assert results[0].text == "Hello world."
    assert results[0].fallback_used is True
    assert results[0].total_tokens == 14


def test_stream_ignores_non_text_deltas() -> None:
    client = ScriptedClient(
        [
            [
                FakeEvent("step.delta", text="hidden", delta_type="thought"),
                FakeEvent("step.delta", text="Visible draft."),
                FakeEvent(
                    "interaction.completed",
                    interaction=FakeInteraction("Visible draft."),
                ),
            ]
        ]
    )
    generator = TextGenerator(api_key="test-key", client=client, sleeper=lambda _: None)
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
    assert model_supports_temperature("gemini-3.5-flash") is True
    assert model_supports_temperature("gemini-3.5-flash-lite") is True
    assert model_supports_temperature("gemini-3.6-flash") is False
    assert model_supports_temperature("gemini-3.8-flash") is False
    assert model_supports_temperature("gemini-4-hydrogen") is False


def test_fallback_chain_skips_the_selected_model() -> None:
    assert fallback_chain("gemini-4-hydrogen") == (
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
    )
    assert fallback_chain("gemini-3.5-flash-lite") == (
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
    )


def test_error_classifiers() -> None:
    assert is_transient_capacity_error(FakeAPIError("busy", status_code=503))
    assert is_transient_capacity_error(FakeAPIError("service_unavailable"))
    assert is_auth_error(FakeAPIError("API key not valid", status_code=400))
    assert not is_transient_capacity_error(FakeAPIError("API key not valid", status_code=400))
    assert is_auth_error(FakeAPIError("denied", status_code=401))
    assert not is_transient_capacity_error(FakeAPIError("denied", status_code=401))
