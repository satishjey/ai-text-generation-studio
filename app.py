"""Streamlit entry point: a simple continuing chat with Gemini."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.chat import ChatError, ChatMessage, validate_user_message
from src.config import (
    API_KEY_HELP_URL,
    AVAILABLE_MODELS,
    DEFAULT_THINKING_LEVEL,
    THINKING_LEVELS,
    format_model_choice,
    get_api_key,
    get_default_model,
    model_description,
)
from src.generator import (
    CapacityError,
    ChatRequest,
    MissingAPIKeyError,
    StatusUpdate,
    StreamDelta,
    TextGenerator,
)

PAGE_TITLE = "AI Text Generation Studio"


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon="✎",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _init_session()
    api_key = get_api_key()
    controls = _render_sidebar(api_key_present=bool(api_key))

    st.title(PAGE_TITLE)
    st.caption(
        "Type a message, get a reply, and keep talking in the same thread."
    )

    if not api_key:
        st.warning(
            "**GEMINI_API_KEY is not set.** The chat is visible, but sending is "
            "disabled until you copy `.env.example` to `.env`, add your Gemini "
            "API key, and restart the app. "
            f"Create a key in [Google AI Studio]({API_KEY_HELP_URL}). "
            "GOOGLE_API_KEY is also accepted if GEMINI_API_KEY is unset."
        )

    messages: list[ChatMessage] = st.session_state.messages
    if not messages:
        st.info("Start the conversation by typing a message below.")

    for message in messages:
        _render_message(message)

    prompt = st.chat_input(
        "Type a message…",
        disabled=not api_key,
    )
    if not api_key:
        st.caption("Sending is disabled until GEMINI_API_KEY is set.")

    if prompt is None:
        return
    try:
        text = validate_user_message(prompt)
    except ChatError as exc:
        st.error(str(exc))
        return

    user_message = ChatMessage(role="user", content=text)
    st.session_state.messages.append(user_message)
    _render_message(user_message)
    _reply(list(st.session_state.messages), controls)


def _init_session() -> None:
    st.session_state.setdefault("messages", [])


def _render_sidebar(*, api_key_present: bool) -> dict[str, Any]:
    with st.sidebar:
        st.subheader("Chat settings")
        if api_key_present:
            st.success("Gemini API key loaded from `.env`.")
        else:
            st.error("No Gemini API key found.")

        if st.button("New chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        default_model = get_default_model()
        model_options = list(AVAILABLE_MODELS)
        if default_model not in model_options:
            model_options.append(default_model)
        model = st.selectbox(
            "Model",
            options=model_options,
            index=model_options.index(default_model),
            format_func=format_model_choice,
            help="If a model is busy, the app retries and then falls back to a "
            "lighter Flash model. The default, Gemini 3.5 Flash-Lite, is usually "
            "the most available choice.",
        )
        st.caption(model_description(model) or "")
        thinking_level = st.selectbox(
            "Thinking level",
            options=list(THINKING_LEVELS),
            index=list(THINKING_LEVELS).index(DEFAULT_THINKING_LEVEL),
            help="Controls how much internal reasoning Gemini uses. "
            "Low is usually best for a responsive chat.",
        )

        st.divider()
        st.markdown(
            "Built by [Satish Jeyabal](https://www.linkedin.com/in/satishjeyabal) "
            "· [GitHub](https://github.com/satishjey)"
        )
    return {"model": model, "thinking_level": thinking_level}


def _render_message(message: ChatMessage) -> None:
    with st.chat_message(message.role):
        st.markdown(message.content or "_No text was returned._")
        if message.role == "assistant":
            bits: list[str] = []
            if message.model:
                bits.append(f"Model: `{message.model}`")
            if message.latency_ms is not None:
                bits.append(f"Latency: **{message.latency_ms} ms**")
            if bits:
                st.caption("  ·  ".join(bits))
            if message.notes:
                st.info(message.notes)


def _reply(thread: list[ChatMessage], controls: dict[str, Any]) -> None:
    request = ChatRequest(
        messages=tuple(thread),
        model=controls["model"],
        thinking_level=controls["thinking_level"],
    )
    with st.chat_message("assistant"):
        status = st.empty()
        output = st.empty()
        meta = st.empty()
        pieces: list[str] = []
        try:
            generator = TextGenerator()
            result = None
            with st.spinner("Thinking…"):
                for event in generator.generate_stream(request):
                    if isinstance(event, StatusUpdate):
                        status.warning(event.message)
                        if event.reset_output:
                            pieces = []
                            output.markdown("")
                    elif isinstance(event, StreamDelta):
                        pieces.append(event.text)
                        output.markdown("".join(pieces) or "_…_")
                    else:
                        result = event
            if result is None:
                status.error("The model returned no result.")
                return
            text = result.text or "".join(pieces)
            output.markdown(text or "_No text was returned._")
            if result.notes:
                status.info(result.notes)
            else:
                status.empty()
            model_text = f"Model: `{result.model}`"
            if result.fallback_used and result.requested_model:
                model_text += f" (fell back from `{result.requested_model}`)"
            elif result.retried:
                model_text += " (after retry)"
            parts = [model_text, f"Latency: **{result.latency_ms} ms**"]
            if result.total_tokens is not None:
                parts.append(f"Tokens: {result.total_tokens}")
            meta.caption("  ·  ".join(parts))
            st.session_state.messages.append(
                ChatMessage(
                    role="assistant",
                    content=text,
                    model=result.model,
                    latency_ms=result.latency_ms,
                    notes=result.notes,
                )
            )
        except MissingAPIKeyError as exc:
            status.error(str(exc))
        except CapacityError as exc:
            status.error(str(exc))
        except Exception as exc:  # noqa: BLE001 — show API or network errors in the UI
            status.error(f"The reply failed: {exc}")


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
            .block-container { padding-top: 1.4rem; }
            h1 { letter-spacing: -0.02em; }
            div[data-testid="stAlert"] { border-radius: 0.4rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
