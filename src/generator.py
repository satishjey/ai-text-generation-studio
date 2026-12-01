"""Gemini client wrapper for single and streamed text generation."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any

from google import genai

from src.config import (
    API_KEY_HELP_URL,
    MAX_COMPLETION_TOKENS,
    RETRY_BACKOFF_SECONDS,
    fallback_chain,
    get_api_key,
    model_supports_temperature,
)
from src.prompts import build_messages
from src.validation import GenerationRequest

Sleeper = Callable[[float], None]


class MissingAPIKeyError(RuntimeError):
    """Raised when a generation is requested without a Gemini API key."""

    def __init__(self) -> None:
        super().__init__(
            "GEMINI_API_KEY is not set. Copy .env.example to .env, add your "
            "Gemini API key, and restart the app. You can create a key in "
            f"Google AI Studio at {API_KEY_HELP_URL}. "
            "GOOGLE_API_KEY is also accepted if GEMINI_API_KEY is unset."
        )


class CapacityError(RuntimeError):
    """Raised when every retry and fallback model still returns a 503-style error."""

    def __init__(
        self,
        requested_model: str,
        tried: list[str],
        last_error: BaseException | None,
    ) -> None:
        tried_text = ", ".join(f"`{name}`" for name in _unique(tried))
        detail = f" Last error: {last_error}" if last_error is not None else ""
        super().__init__(
            "Gemini returned a high-demand (503) error after retries for every "
            f"model tried ({tried_text}), starting from `{requested_model}`. "
            "Wait a moment and try again, or pick a different model in the sidebar."
            f"{detail}"
        )
        self.requested_model = requested_model
        self.tried = tuple(tried)
        self.last_error = last_error


@dataclass(frozen=True)
class GenerationResult:
    """The completed draft plus the metadata useful in a live demo."""

    text: str
    model: str
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    requested_model: str | None = None
    retried: bool = False
    fallback_used: bool = False
    attempts: tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True)
class StreamDelta:
    """A partial piece of generated text."""

    text: str


@dataclass(frozen=True)
class StatusUpdate:
    """A retry or fallback notice for the UI."""

    message: str
    reset_output: bool = False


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
        sleeper: Sleeper | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else require_api_key()
        self._client = client or genai.Client(api_key=self.api_key)
        self._sleep: Sleeper = sleeper or time.sleep

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate a complete draft, with retries and fallback on 503 errors."""
        result: GenerationResult | None = None
        for event in self._execute(request, stream=False):
            if isinstance(event, GenerationResult):
                result = event
        if result is None:
            raise RuntimeError("The model returned no result.")
        return result

    def generate_stream(
        self, request: GenerationRequest
    ) -> Iterator[StreamDelta | StatusUpdate | GenerationResult]:
        """Yield status updates and text deltas, then a final GenerationResult."""
        yield from self._execute(request, stream=True)

    def _execute(
        self, request: GenerationRequest, *, stream: bool
    ) -> Iterator[StreamDelta | StatusUpdate | GenerationResult]:
        started = time.perf_counter()
        last_error: BaseException | None = None
        tried: list[str] = []
        retried = False
        chain = fallback_chain(request.model)

        for model_index, model in enumerate(chain):
            attempt_request = replace(request, model=model)
            for attempt in range(1 + len(RETRY_BACKOFF_SECONDS)):
                if attempt > 0:
                    retried = True
                    delay = RETRY_BACKOFF_SECONDS[attempt - 1]
                    yield StatusUpdate(
                        f"`{model}` returned a high-demand error (503). "
                        f"Retrying in {delay}s…",
                        reset_output=True,
                    )
                    self._sleep(delay)
                elif model_index > 0:
                    previous = chain[model_index - 1]
                    yield StatusUpdate(
                        f"`{previous}` stayed unavailable after retries. "
                        f"Falling back to `{model}`…",
                        reset_output=True,
                    )
                tried.append(model)
                try:
                    if stream:
                        collected: list[str] = []
                        final: GenerationResult | None = None
                        for event in self._stream_once(attempt_request, started):
                            if isinstance(event, StreamDelta):
                                collected.append(event.text)
                                yield event
                            else:
                                final = event
                        if final is None:
                            final = GenerationResult(
                                text="".join(collected).strip(),
                                model=model,
                                latency_ms=_elapsed_ms(started),
                            )
                    else:
                        final = self._generate_once(attempt_request, started)
                    yield _with_attempt_notes(
                        final,
                        requested_model=request.model,
                        used_model=model,
                        retried=retried,
                        tried=tried,
                    )
                    return
                except Exception as exc:
                    if is_auth_error(exc):
                        raise
                    if is_transient_capacity_error(exc):
                        last_error = exc
                        continue
                    raise

        raise CapacityError(request.model, tried, last_error)

    def _generate_once(
        self, request: GenerationRequest, started: float
    ) -> GenerationResult:
        interaction = self._client.interactions.create(
            **self._params(request, stream=False)
        )
        text = (getattr(interaction, "output_text", None) or "").strip()
        usage = getattr(interaction, "usage", None)
        return GenerationResult(
            text=text,
            model=getattr(interaction, "model", None) or request.model,
            latency_ms=_elapsed_ms(started),
            prompt_tokens=_usage_field(usage, "prompt_tokens", "input_tokens"),
            completion_tokens=_usage_field(
                usage, "completion_tokens", "output_tokens", "candidates_tokens"
            ),
            total_tokens=_usage_field(usage, "total_tokens"),
        )

    def _stream_once(
        self, request: GenerationRequest, started: float
    ) -> Iterator[StreamDelta | GenerationResult]:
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
        yield GenerationResult(
            text=final_text or "".join(chunks).strip(),
            model=model,
            latency_ms=_elapsed_ms(started),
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


def is_transient_capacity_error(exc: BaseException) -> bool:
    """Return True for 503 / UNAVAILABLE and similar temporary capacity errors."""
    if is_auth_error(exc):
        return False
    status = _exception_status(exc)
    if status in {429, 502, 503, 504}:
        return True
    text = _exception_text(exc)
    tokens = (
        "503",
        "service_unavailable",
        "service unavailable",
        "unavailable",
        "high demand",
        "high_demand",
        "overloaded",
        "resource_exhausted",
        "resource exhausted",
        "temporarily unavailable",
        "capacity",
    )
    return any(token in text for token in tokens)


def is_auth_error(exc: BaseException) -> bool:
    """Return True for missing, invalid, or unauthorised API key errors."""
    status = _exception_status(exc)
    if status in {401, 403}:
        return True
    text = _exception_text(exc)
    tokens = (
        "api key not valid",
        "invalid api key",
        "invalid_api_key",
        "unauthenticated",
        "permission_denied",
        "permission denied",
        "unauthorized",
    )
    return any(token in text for token in tokens)


def _with_attempt_notes(
    result: GenerationResult,
    *,
    requested_model: str,
    used_model: str,
    retried: bool,
    tried: list[str],
) -> GenerationResult:
    fallback_used = used_model != requested_model
    notes = ""
    if fallback_used:
        notes = (
            f"Succeeded on `{result.model or used_model}` after "
            f"`{requested_model}` stayed unavailable (503)."
        )
    elif retried:
        notes = f"Succeeded on `{result.model or used_model}` after a retry."
    return replace(
        result,
        requested_model=requested_model,
        retried=retried,
        fallback_used=fallback_used,
        attempts=tuple(tried),
        notes=notes,
    )


def _exception_status(exc: BaseException) -> int | None:
    for attr in ("status_code", "code", "status"):
        value = getattr(exc, attr, None)
        parsed = _as_status(value)
        if parsed is not None:
            return parsed
        if value is not None and not isinstance(value, (int, str)):
            parsed = _as_status(getattr(value, "value", None))
            if parsed is not None:
                return parsed
    response = getattr(exc, "response", None)
    if response is not None:
        parsed = _as_status(getattr(response, "status_code", None))
        if parsed is not None:
            return parsed
    return None


def _as_status(value: Any) -> int | None:
    if isinstance(value, int) and 100 <= value <= 599:
        return value
    if isinstance(value, str) and value.isdigit():
        number = int(value)
        if 100 <= number <= 599:
            return number
    return None


def _exception_text(exc: BaseException) -> str:
    parts = [str(exc), type(exc).__name__]
    for attr in ("message", "status", "reason", "code"):
        value = getattr(exc, attr, None)
        if value is not None:
            parts.append(str(value))
    return " ".join(parts).lower()


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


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
