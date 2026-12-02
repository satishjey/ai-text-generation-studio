"""Chat messages and the Interactions API history format."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.config import MAX_MESSAGE_CHARS

ChatRole = Literal["user", "assistant"]


class ChatError(ValueError):
    """Raised when a chat message cannot be sent."""


@dataclass(frozen=True)
class ChatMessage:
    """One turn in the visible conversation thread."""

    role: ChatRole
    content: str
    model: str | None = None
    latency_ms: int | None = None
    notes: str = ""


def validate_user_message(text: str) -> str:
    """Strip and check a message the user is about to send."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ChatError("Please type a message.")
    if len(cleaned) > MAX_MESSAGE_CHARS:
        raise ChatError(
            f"Message is {len(cleaned)} characters; the limit is {MAX_MESSAGE_CHARS}."
        )
    return cleaned


def build_chat_input(messages: list[ChatMessage]) -> list[dict[str, object]]:
    """Turn the thread into Interactions API steps, including earlier turns.

    The full history is sent on later turns so the model can use the
    conversation as context. store=False is used by the client, so this
    history is the source of truth.
    """
    if not messages:
        raise ChatError("There is no message to send.")
    if messages[-1].role != "user":
        raise ChatError("The latest message must come from the user.")

    steps: list[dict[str, object]] = []
    for message in messages:
        content = message.content.strip()
        if not content:
            continue
        if message.role == "user":
            step_type = "user_input"
        elif message.role == "assistant":
            step_type = "model_output"
        else:
            raise ChatError(f"Unknown message role '{message.role}'.")
        steps.append(
            {
                "type": step_type,
                "content": [{"type": "text", "text": content}],
            }
        )
    if not steps or steps[-1]["type"] != "user_input":
        raise ChatError("The latest message must come from the user.")
    return steps
