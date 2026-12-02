"""Tests for chat message validation and conversation-history formatting."""

from __future__ import annotations

import pytest

from src.chat import ChatError, ChatMessage, build_chat_input, validate_user_message
from src.config import MAX_MESSAGE_CHARS


def test_validate_user_message_strips_text() -> None:
    assert validate_user_message("  Hello there  ") == "Hello there"


def test_empty_message_is_rejected() -> None:
    with pytest.raises(ChatError, match="Please type a message"):
        validate_user_message("   ")


def test_overlong_message_is_rejected() -> None:
    with pytest.raises(ChatError, match="the limit is"):
        validate_user_message("x" * (MAX_MESSAGE_CHARS + 1))


def test_build_chat_input_includes_the_full_thread() -> None:
    messages = [
        ChatMessage(role="user", content="Hello"),
        ChatMessage(role="assistant", content="Hi — how can I help?"),
        ChatMessage(role="user", content="What did I just say?"),
    ]
    steps = build_chat_input(messages)
    assert steps == [
        {"type": "user_input", "content": [{"type": "text", "text": "Hello"}]},
        {
            "type": "model_output",
            "content": [{"type": "text", "text": "Hi — how can I help?"}],
        },
        {
            "type": "user_input",
            "content": [{"type": "text", "text": "What did I just say?"}],
        },
    ]


def test_build_chat_input_requires_a_final_user_turn() -> None:
    with pytest.raises(ChatError, match="latest message must come from the user"):
        build_chat_input([ChatMessage(role="assistant", content="Hello")])
    with pytest.raises(ChatError, match="no message"):
        build_chat_input([])
