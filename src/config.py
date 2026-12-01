"""Application configuration and shared constants."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT_DIR / ".env"

# Load .env from the project root so the app works regardless of the cwd.
load_dotenv(ENV_PATH)

# Current public Gemini model IDs, verified from the official models list
# on 1 December 2026: https://ai.google.dev/gemini-api/docs/models
# Retired 2.5 and 2.0 models are not included.


@dataclass(frozen=True)
class ModelOption:
    """A public Gemini model shown in the sidebar."""

    id: str
    label: str
    description: str


MODEL_OPTIONS: tuple[ModelOption, ...] = (
    ModelOption(
        "gemini-3.5-flash-lite",
        "Gemini 3.5 Flash-Lite",
        "Fast, lower demand (good default for avoiding 503s)",
    ),
    ModelOption(
        "gemini-3.6-flash",
        "Gemini 3.6 Flash",
        "Everyday tasks and general multimodal work",
    ),
    ModelOption(
        "gemini-3.8-flash",
        "Gemini 3.8 Flash",
        "Previous-generation Flash",
    ),
    ModelOption(
        "gemini-4-hydrogen",
        "Gemini 4 Hydrogen",
        "Everyday Gemini 4",
    ),
    ModelOption(
        "gemini-4-neon",
        "Gemini 4 Neon",
        "General multimodal tasks when hydrogen is busy",
    ),
    ModelOption(
        "gemini-4-argon",
        "Gemini 4 Argon",
        "Deeper reasoning (may see higher demand or latency)",
    ),
    ModelOption(
        "gemini-4-carbon",
        "Gemini 4 Carbon",
        "Complex frontier reasoning (may see higher demand or latency)",
    ),
)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
AVAILABLE_MODELS: tuple[str, ...] = tuple(option.id for option in MODEL_OPTIONS)
MODEL_CATALOG: dict[str, ModelOption] = {option.id: option for option in MODEL_OPTIONS}

# If the selected model keeps returning 503, try these lighter models next.
FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
)
RETRY_BACKOFF_SECONDS: tuple[int, ...] = (1, 2, 4)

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


def format_model_choice(model_id: str) -> str:
    """Return a sidebar label that includes both the display name and the ID."""
    option = MODEL_CATALOG.get(model_id)
    if option is None:
        return model_id
    return f"{option.label} ({option.id})"


def model_description(model_id: str) -> str:
    """Return the short helper text for a model, if known."""
    option = MODEL_CATALOG.get(model_id)
    return option.description if option is not None else ""


def fallback_chain(selected_model: str) -> tuple[str, ...]:
    """Return the selected model followed by lighter fallbacks, without repeats."""
    chain = [selected_model]
    for model in FALLBACK_MODELS:
        if model not in chain:
            chain.append(model)
    return tuple(chain)
