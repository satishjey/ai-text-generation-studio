"""Import checks that do not require a Gemini API key."""

from __future__ import annotations

import importlib

import pytest


def test_app_module_imports_without_running_the_ui() -> None:
    module = importlib.import_module("app")
    assert callable(module.main)
    assert module.PAGE_TITLE == "AI Text Generation Studio"


def test_config_loads_without_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    from src.config import AVAILABLE_MODELS, DEFAULT_MODEL, get_api_key, get_default_model

    assert get_api_key() is None
    assert get_default_model() == DEFAULT_MODEL
    assert DEFAULT_MODEL == "gemini-3.5-flash-lite"
    assert "gemini-3.5-flash-lite" in AVAILABLE_MODELS
    assert "gemini-4-hydrogen" in AVAILABLE_MODELS
