"""Gemini client wrapper for single and streamed text generation."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from google import genai

from src.config import (
    API_KEY_HELP_URL,
    MAX_COMPLETION_TOKENS,
    get_api_key,
    model_supports_temperature,
)
from src.prompts import build_messages
from src.validation import GenerationRequest


class MissingAPIKeyError(RuntimeError):
    """Raised when a generation is requested without a Gemini API key."""

    def __init__(self) -> None:
        super().__init__(
            "GEMINI_API_KEY is not set. Copy .env.example to .env, add your "
            "Gemini API key, and restart the app. You can create a key in "
            f"Google AI Studio at {API_KEY_HELP_URL}. "
            "GOOGLE_API_KEY is also accepted if GEMINI_API_KEY is unset."
        )


@dataclass(frozen=True)
class GenerationResult:
    """The completed draft plus the metadata useful in a live demo."""

    text: str
    model: str
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class StreamDelta:
    """A partial piece of generated text."""

    text: str


def require_api_key() -> str:
    """Return the API key, or raise a clear error if it is missing."""
    key = get_api_key()
    if not key:
        raise MissingAPIKeyError()
    return key


class TextGenerator:
    """Thin Gemini Interactions API wrapper used by the UI and batch mode."""

    def __init__(
        self,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else require_api_key()
        self._client = client or genai.Client(api_key=self.api_key)

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate a complete draft and return it with latency and usage."""
        started = time.perf_counter()
        interaction = self._client.interactions.create(
            **self._params(request, stream=False)
        )
        latency_ms = _elapsed_ms(started)
        text = (getattr(interaction, "output_text", None) or "").strip()
        usage = getattr(interaction, "usage", None)
        return GenerationResult(
            text=text,
            model=getattr(interaction, "model", None) or request.model,
            latency_ms=latency_ms,
            prompt_tokens=_usage_field(usage, "prompt_tokens", "input_tokens"),
            completion_tokens=_usage_field(
                usage, "completion_tokens", "output_tokens", "candidates_tokens"
            ),
            total_tokens=_usage_field(usage, "total_tokens"),
        )

    def generate_stream(
        self, request: GenerationRequest
    ) -> Iterator[StreamDelta | GenerationResult]:
        """Yield text deltas, then a final GenerationResult."""
        started = time.perf_counter()
        stream = self._client.interactions.create(**self._params(request, stream=True))
        chunks: list[str] = []
        model = request.model
        usage = None
        final_text = ""
        for event in stream:
            event_type = getattr(event, "event_type", None)
            if event_type == "step.delta":
                piece = _delta_text(getattr(event, "delta", None))
                if piece:
                    chunks.append(piece)
                    yield StreamDelta(text=piece)
            elif event_type == "interaction.completed":
                interaction = getattr(event, "interaction", None)
                if interaction is not None:
                    model = getattr(interaction, "model", None) or model
                    usage = getattr(interaction, "usage", None)
                    final_text = (getattr(interaction, "output_text", None) or "").strip()
        latency_ms = _elapsed_ms(started)
        yield GenerationResult(
            text=final_text or "".join(chunks).strip(),
            model=model,
            latency_ms=latency_ms,
            prompt_tokens=_usage_field(usage, "prompt_tokens", "input_tokens"),
            completion_tokens=_usage_field(
                usage, "completion_tokens", "output_tokens", "candidates_tokens"
            ),
            total_tokens=_usage_field(usage, "total_tokens"),
        )

    def _params(self, request: GenerationRequest, *, stream: bool) -> dict[str, Any]:
        messages = build_messages(request)
        system = next(
            (message["content"] for message in messages if message["role"] == "system"),
            "",
        )
        user = next(
            (message["content"] for message in messages if message["role"] == "user"),
            "",
        )
        generation_config: dict[str, Any] = {
            "max_output_tokens": MAX_COMPLETION_TOKENS[request.target_length],
            "thinking_level": request.thinking_level,
        }
        # Gemini 4 and Gemini 3.6+ ignore temperature and warn if it is sent.
        if model_supports_temperature(request.model):
            generation_config["temperature"] = request.temperature
        return {
            "model": request.model,
            "system_instruction": system,
            "input": user,
            "generation_config": generation_config,
            "stream": stream,
            "store": False,
        }


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _delta_text(delta: Any) -> str:
    if delta is None:
        return ""
    delta_type = getattr(delta, "type", None)
    if delta_type not in {"text", "TEXT", None}:
        # Some SDK versions may return an enum; compare its value too.
        value = getattr(delta_type, "value", delta_type)
        if value not in {"text", "TEXT"}:
            return ""
    return getattr(delta, "text", None) or ""


def _usage_field(usage: Any, *names: str) -> int | None:
    if usage is None:
        return None
    for name in names:
        value = getattr(usage, name, None)
        if value is None and isinstance(usage, dict):
            value = usage.get(name)
        if value is not None:
            return int(value)
    return None
