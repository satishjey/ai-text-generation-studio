"""Build chat messages from a validated generation request and a template."""

from __future__ import annotations

from src.prompts.templates import get_template
from src.validation import GenerationRequest


def build_messages(request: GenerationRequest) -> list[dict[str, str]]:
    """Return the system and user messages for a Gemini request."""
    template = get_template(request.content_type)
    return [
        {"role": "system", "content": template.system},
        {"role": "user", "content": _render_user_prompt(request)},
    ]


def preview_prompt(request: GenerationRequest) -> str:
    """Return a readable preview of the messages that will be sent."""
    messages = build_messages(request)
    parts = []
    for message in messages:
        label = message["role"].upper()
        parts.append(f"----- {label} -----\n{message['content']}")
    return "\n\n".join(parts)


def _render_user_prompt(request: GenerationRequest) -> str:
    template = get_template(request.content_type)
    length_guide = template.length.for_length(request.target_length)
    lines = [
        f"Content type: {template.name}",
        f"Task: {template.task_for(request.mode)}",
        f"Tone: {request.tone}",
        f"Audience: {request.audience}",
        f"Target length: {request.target_length} — {length_guide}",
        f"Output notes: {template.output_notes}",
    ]

    if request.mode == "generate":
        lines.append("Brief:")
        lines.append(_wrap("user_brief", request.brief))
    else:
        lines.append("Source text to revise:")
        lines.append(_wrap("source_text", request.source_text))
        if request.brief:
            lines.append("Additional guidance from the user:")
            lines.append(_wrap("user_brief", request.brief))

    lines.append("Now write the requested text and nothing else.")
    return "\n".join(lines)


def _wrap(tag: str, text: str) -> str:
    return f"<{tag}>\n{text}\n</{tag}>"
