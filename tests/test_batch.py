"""Tests for batch CSV parsing, execution, and output writing."""

from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path

import pytest

from src.batch import (
    OUTPUT_COLUMNS,
    BatchError,
    parse_batch_csv,
    results_to_dicts,
    run_batch,
    write_batch_csv,
)
from src.config import SAMPLE_BATCH_CSV
from src.generator import GenerationResult
from src.validation import GenerationRequest


SAMPLE_CSV = """mode,content_type,tone,audience,target_length,brief,source_text
generate,professional_email,formal,hiring managers,medium,Thank the interviewer.,
rewrite,executive_summary,concise,company directors,short,,Three projects were delayed.
"""


def test_sample_batch_file_parses_cleanly() -> None:
    parsed = parse_batch_csv(SAMPLE_BATCH_CSV)
    assert len(parsed.rows) == 5
    assert len(parsed.valid_rows) == 5
    assert parsed.invalid_rows == []
    modes = [row.request.mode for row in parsed.valid_rows]
    assert modes == ["generate", "generate", "rewrite", "expand", "shorten"]


def test_headers_are_normalised_and_rows_validated() -> None:
    csv_text = (
        "Mode,Content Type,Brief,Source Text\n"
        "generate,blog_article,Write about prompt templates,\n"
        "rewrite,social_post,,\n"
    )
    parsed = parse_batch_csv(csv_text)
    assert parsed.valid_rows[0].request.content_type == "blog_article"
    assert parsed.valid_rows[0].request.tone == "formal"
    assert len(parsed.invalid_rows) == 1
    assert "Source text is required" in (parsed.invalid_rows[0].error or "")


def test_missing_required_column_raises() -> None:
    with pytest.raises(BatchError, match="missing required column"):
        parse_batch_csv("brief,content_type\nHello,professional_email\n")


def test_empty_and_header_only_files_raise() -> None:
    with pytest.raises(BatchError, match="empty"):
        parse_batch_csv("   ")
    with pytest.raises(BatchError, match="no data rows"):
        parse_batch_csv("mode,content_type\n")


def test_empty_rows_are_skipped_with_a_warning() -> None:
    csv_text = SAMPLE_CSV + "\n,,,,,,\n"
    parsed = parse_batch_csv(csv_text)
    assert len(parsed.rows) == 2
    assert any("empty and was skipped" in warning for warning in parsed.warnings)


def test_unknown_columns_are_reported() -> None:
    csv_text = "mode,content_type,brief,colour\ngenerate,social_post,Announce a talk,blue\n"
    parsed = parse_batch_csv(csv_text)
    assert parsed.valid_rows
    assert any("colour" in warning for warning in parsed.warnings)


def test_duplicate_headers_raise() -> None:
    with pytest.raises(BatchError, match="duplicate"):
        parse_batch_csv("mode,content_type,mode\ngenerate,social_post,generate\n")


def test_row_limit_is_enforced() -> None:
    from src.config import MAX_BATCH_ROWS

    rows = ["mode,content_type,brief"]
    rows.extend(
        f"generate,social_post,Brief {index}" for index in range(MAX_BATCH_ROWS + 1)
    )
    with pytest.raises(BatchError, match="the limit is"):
        parse_batch_csv("\n".join(rows) + "\n")


def test_run_batch_uses_the_injected_generator_and_keeps_errors() -> None:
    parsed = parse_batch_csv(SAMPLE_CSV + "generate,not_a_type,formal,customers,short,Hello,\n")
    calls: list[GenerationRequest] = []

    def fake_generate(request: GenerationRequest) -> GenerationResult:
        calls.append(request)
        return GenerationResult(
            text=f"Draft for {request.content_type}",
            model="gemini-3.8-flash",
            latency_ms=42,
            total_tokens=20,
        )

    results = run_batch(parsed.rows, fake_generate)
    assert len(calls) == 2
    assert results[0].status == "ok"
    assert results[0].result is not None
    assert results[0].result.text.startswith("Draft for")
    assert results[2].status == "error"
    assert results[2].result is None
    assert "Invalid content_type" in (results[2].error or "")


def test_run_batch_records_generator_failures() -> None:
    parsed = parse_batch_csv(SAMPLE_CSV)

    def failing_generate(request: GenerationRequest) -> GenerationResult:
        raise RuntimeError("model unavailable")

    results = run_batch(parsed.valid_rows, failing_generate)
    assert all(item.status == "error" for item in results)
    assert results[0].error == "model unavailable"


def test_write_batch_csv_includes_outputs_and_errors(tmp_path: Path) -> None:
    parsed = parse_batch_csv(SAMPLE_CSV)

    def fake_generate(request: GenerationRequest) -> GenerationResult:
        return GenerationResult(
            text="A polished draft.",
            model=request.model,
            latency_ms=15,
        )

    results = run_batch(parsed.rows, fake_generate)
    destination = tmp_path / "results.csv"
    text = write_batch_csv(results, destination)
    assert destination.read_text(encoding="utf-8") == text

    rows = list(csv.DictReader(StringIO(text)))
    assert list(rows[0].keys()) == list(OUTPUT_COLUMNS)
    assert rows[0]["status"] == "ok"
    assert rows[0]["generated_text"] == "A polished draft."
    assert rows[0]["latency_ms"] == "15"
    assert results_to_dicts(results)[1]["mode"] == "rewrite"


def test_parse_accepts_a_file_object() -> None:
    handle = StringIO(SAMPLE_CSV)
    parsed = parse_batch_csv(handle)
    assert len(parsed.valid_rows) == 2
