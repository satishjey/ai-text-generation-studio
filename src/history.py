"""Optional local history of generations. Files are gitignored."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from src.config import HISTORY_DIR, HISTORY_FILE
from src.generator import GenerationResult
from src.validation import GenerationRequest

# Keep only a short preview of the input so history files stay small
# and do not accumulate large drafts.
_PREVIEW_CHARS = 280


def append_history(request: GenerationRequest, result: GenerationResult) -> None:
    """Append one generation to the local JSONL history file."""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": request.mode,
        "content_type": request.content_type,
        "tone": request.tone,
        "audience": request.audience,
        "target_length": request.target_length,
        "model": result.model,
        "latency_ms": result.latency_ms,
        "brief_preview": _preview(request.brief),
        "source_preview": _preview(request.source_text),
        "output": result.text,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
    }
    with HISTORY_FILE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_history(limit: int = 20) -> list[dict[str, Any]]:
    """Load the most recent history entries, newest first."""
    if not HISTORY_FILE.exists():
        return []
    lines = HISTORY_FILE.read_text(encoding="utf-8").splitlines()
    entries: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    entries.reverse()
    return entries


def _preview(text: str) -> str:
    text = text.strip()
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[:_PREVIEW_CHARS].rstrip() + "…"
