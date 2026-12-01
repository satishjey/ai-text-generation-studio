"""Application configuration and shared constants."""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT_DIR / ".env"

# Load .env from the project root so the app works regardless of the cwd.
load_dotenv(ENV_PATH)

# Current public Gemini model IDs, verified from the official models and
# text-generation docs on 1 December 2026:
# https://ai.google.dev/gemini-api/docs/models
# https://ai.google.dev/gemini-api/docs/text-generation
# https://aistudio.google.com/docs/latest-model
#
# gemini-3.8-flash is a current Flash model, suitable for a fast live demo.
# gemini-4-hydrogen is the documented general-purpose Gemini 4 model, used
# here as the optional stronger choice.
DEFAULT_MODEL = "gemini-3.8-flash"
AVAILABLE_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
)

DEFAULT_TEMPERATURE = 0.6
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 1.5

THINKING_LEVELS: tuple[str, ...] = ("low", "medium", "high")
DEFAULT_THINKING_LEVEL = "low"

MAX_INPUT_CHARS = 12_000
MAX_AUDIENCE_CHARS = 200
MAX_BATCH_ROWS = 50

DEFAULT_TONE = "formal"
DEFAULT_AUDIENCE = "working professionals"
DEFAULT_LENGTH = "medium"

# Modest completion caps keep drafts in range and avoid runaway responses.
MAX_COMPLETION_TOKENS = {
    "short": 400,
    "medium": 900,
    "long": 1_800,
}

HISTORY_DIR = ROOT_DIR / "outputs"
HISTORY_FILE = HISTORY_DIR / "history.jsonl"
SAMPLE_BATCH_CSV = ROOT_DIR / "data" / "sample_batch.csv"

CONTENT_TYPES: tuple[str, ...] = (
    "professional_email",
    "executive_summary",
    "blog_article",
    "product_description",
    "social_post",
)

CONTENT_TYPE_LABELS: dict[str, str] = {
    "professional_email": "Professional email",
    "executive_summary": "Executive summary",
    "blog_article": "Blog / article draft",
    "product_description": "Product description",
    "social_post": "Social post",
}

MODES: tuple[str, ...] = ("generate", "rewrite", "expand", "shorten")

MODE_LABELS: dict[str, str] = {
    "generate": "Generate from a brief",
    "rewrite": "Rewrite",
    "expand": "Expand",
    "shorten": "Shorten",
}

TONES: tuple[str, ...] = (
    "formal",
    "concise",
    "friendly",
    "persuasive",
    "neutral",
)

LENGTHS: tuple[str, ...] = ("short", "medium", "long")

AUDIENCE_PRESETS: tuple[str, ...] = (
    "working professionals",
    "hiring managers",
    "company directors",
    "customers",
    "technical teams",
    "investors",
    "small business owners",
    "general public",
)

API_KEY_ENV_PRIMARY = "GEMINI_API_KEY"
API_KEY_ENV_FALLBACK = "GOOGLE_API_KEY"
API_KEY_HELP_URL = "https://aistudio.google.com/apikey"


def get_api_key() -> str | None:
    """Return the Gemini API key, preferring GEMINI_API_KEY over GOOGLE_API_KEY."""
    for name in (API_KEY_ENV_PRIMARY, API_KEY_ENV_FALLBACK):
        key = os.getenv(name, "").strip()
        if key:
            return key
    return None


def get_default_model() -> str:
    """Return the configured default model, falling back to the project default."""
    model = os.getenv("GEMINI_MODEL", "").strip()
    return model or DEFAULT_MODEL


def model_supports_temperature(model: str) -> bool:
    """Return whether a model still honours a custom temperature.

    Official Gemini text-generation docs (December 2026) state that Gemini 4
    and Gemini 3.6+ ignore temperature, top_p, and top_k and return a
    deprecation warning header. Those parameters should not be sent.
    """
    name = model.strip().lower()
    if name.startswith("gemini-4"):
        return False
    match = re.match(r"gemini-3\.(\d+)", name)
    if match:
        return int(match.group(1)) < 6
    return True
