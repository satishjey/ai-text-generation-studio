"""CSV batch generation: parse, validate, run, and write results."""

from __future__ import annotations

import csv
import io
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from src.config import (
    DEFAULT_AUDIENCE,
    DEFAULT_LENGTH,
    DEFAULT_THINKING_LEVEL,
    DEFAULT_TONE,
    MAX_BATCH_ROWS,
    get_default_model,
)
from src.generator import GenerationResult
from src.validation import GenerationRequest, ValidationError, validate_request

REQUIRED_COLUMNS = ("mode", "content_type")
OPTIONAL_COLUMNS = (
    "tone",
    "audience",
    "target_length",
    "brief",
    "source_text",
    "temperature",
    "thinking_level",
    "model",
)
ALL_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

OUTPUT_COLUMNS = (
    "row_number",
    "status",
    "mode",
    "content_type",
    "tone",
    "audience",
    "target_length",
    "brief",
    "source_text",
    "generated_text",
    "model",
    "latency_ms",
    "notes",
    "error",
)

GenerateFn = Callable[[GenerationRequest], GenerationResult]


@dataclass(frozen=True)
class BatchRow:
    """One parsed CSV row, either ready to generate or already invalid."""

    row_number: int
    request: GenerationRequest | None
    error: str | None
    raw: dict[str, str]

    @property
    def ok(self) -> bool:
        return self.request is not None and self.error is None


@dataclass(frozen=True)
class BatchParseResult:
    rows: list[BatchRow]
    warnings: list[str]

    @property
    def valid_rows(self) -> list[BatchRow]:
        return [row for row in self.rows if row.ok]

    @property
    def invalid_rows(self) -> list[BatchRow]:
        return [row for row in self.rows if not row.ok]


@dataclass(frozen=True)
class BatchResultRow:
    row_number: int
    status: str
    request: GenerationRequest | None
    raw: dict[str, str]
    result: GenerationResult | None
    error: str | None


class BatchError(ValueError):
    """Raised when a CSV cannot be parsed as a batch file."""


def parse_batch_csv(source: str | Path | TextIO) -> BatchParseResult:
    """Parse a batch CSV from a path, a file object, or a CSV string."""
    text = _read_source(source)
    if not text.strip():
        raise BatchError("The CSV file is empty.")

    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise BatchError("The CSV file has no header row.")

    fieldnames = [_normalise_header(name) for name in reader.fieldnames]
    if any(not name for name in fieldnames):
        raise BatchError("The CSV header contains an empty column name.")
    if len(set(fieldnames)) != len(fieldnames):
        raise BatchError("The CSV header contains duplicate column names.")
    reader.fieldnames = fieldnames

    missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
    if missing:
        raise BatchError(
            "The CSV is missing required column(s): " + ", ".join(missing) + "."
        )

    warnings: list[str] = []
    unknown = [
        name
        for name in fieldnames
        if name not in ALL_COLUMNS and name != ""
    ]
    if unknown:
        warnings.append(
            "Ignored unknown column(s): " + ", ".join(unknown) + "."
        )

    rows: list[BatchRow] = []
    for index, raw in enumerate(reader, start=2):
        cleaned = {key: (value or "").strip() for key, value in raw.items() if key}
        if not any(cleaned.values()):
            warnings.append(f"Row {index} is empty and was skipped.")
            continue
        rows.append(_parse_row(index, cleaned))

    if not rows:
        raise BatchError("The CSV has a header but no data rows.")
    if len(rows) > MAX_BATCH_ROWS:
        raise BatchError(
            f"The CSV has {len(rows)} data rows; the limit is {MAX_BATCH_ROWS}."
        )
    return BatchParseResult(rows=rows, warnings=warnings)


def run_batch(
    rows: Iterable[BatchRow],
    generate_fn: GenerateFn,
) -> list[BatchResultRow]:
    """Run generation for valid rows and pass through validation errors."""
    results: list[BatchResultRow] = []
    for row in rows:
        if not row.ok or row.request is None:
            results.append(
                BatchResultRow(
                    row_number=row.row_number,
                    status="error",
                    request=None,
                    raw=row.raw,
                    result=None,
                    error=row.error or "Invalid row.",
                )
            )
            continue
        try:
            generated = generate_fn(row.request)
            results.append(
                BatchResultRow(
                    row_number=row.row_number,
                    status="ok",
                    request=row.request,
                    raw=row.raw,
                    result=generated,
                    error=None,
                )
            )
        except Exception as exc:  # noqa: BLE001 — surface API errors in the output CSV
            results.append(
                BatchResultRow(
                    row_number=row.row_number,
                    status="error",
                    request=row.request,
                    raw=row.raw,
                    result=None,
                    error=str(exc),
                )
            )
    return results


def write_batch_csv(results: list[BatchResultRow], destination: str | Path | TextIO) -> str:
    """Write batch results to a path or file object and return the CSV text."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for item in results:
        request = item.request
        raw = item.raw
        result = item.result
        writer.writerow(
            {
                "row_number": item.row_number,
                "status": item.status,
                "mode": _value(request, "mode", raw),
                "content_type": _value(request, "content_type", raw),
                "tone": _value(request, "tone", raw),
                "audience": _value(request, "audience", raw),
                "target_length": _value(request, "target_length", raw),
                "brief": _value(request, "brief", raw),
                "source_text": _value(request, "source_text", raw),
                "generated_text": result.text if result else "",
                "model": result.model if result else "",
                "latency_ms": result.latency_ms if result else "",
                "notes": (result.notes if result else "") or "",
                "error": item.error or "",
            }
        )
    text = buffer.getvalue()
    if not isinstance(destination, (str, Path)):
        destination.write(text)
        return text
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def results_to_dicts(results: list[BatchResultRow]) -> list[dict[str, str]]:
    """Convert results into plain dictionaries for the Streamlit preview."""
    buffer = io.StringIO()
    write_batch_csv(results, buffer)
    buffer.seek(0)
    return list(csv.DictReader(buffer))


def _parse_row(row_number: int, raw: dict[str, str]) -> BatchRow:
    try:
        request = validate_request(
            mode=raw.get("mode", ""),
            content_type=raw.get("content_type", ""),
            tone=raw.get("tone") or DEFAULT_TONE,
            audience=raw.get("audience") or DEFAULT_AUDIENCE,
            target_length=raw.get("target_length") or DEFAULT_LENGTH,
            brief=raw.get("brief", ""),
            source_text=raw.get("source_text", ""),
            temperature=raw.get("temperature") or None,
            thinking_level=raw.get("thinking_level") or DEFAULT_THINKING_LEVEL,
            model=raw.get("model") or get_default_model(),
        )
    except ValidationError as exc:
        return BatchRow(row_number=row_number, request=None, error=str(exc), raw=raw)
    return BatchRow(row_number=row_number, request=request, error=None, raw=raw)


def _read_source(source: str | Path | TextIO) -> str:
    if isinstance(source, Path):
        if not source.exists():
            raise BatchError(f"CSV file not found: {source}")
        return source.read_text(encoding="utf-8-sig")
    if not isinstance(source, str) and hasattr(source, "read"):
        content = source.read()
        if isinstance(content, bytes):
            return content.decode("utf-8-sig")
        return str(content)
    if not isinstance(source, str):
        raise BatchError("Unsupported CSV source.")
    # Multi-line strings and header-like strings are treated as CSV content
    # so tests and the UI can pass text without writing a temporary file.
    stripped = source.lstrip("\ufeff")
    if "\n" in source or stripped.lower().startswith("mode"):
        return source
    path = Path(source)
    try:
        exists = path.exists()
    except OSError:
        return source
    if exists:
        return path.read_text(encoding="utf-8-sig")
    if source.endswith(".csv") or "/" in source or "\\" in source:
        raise BatchError(f"CSV file not found: {source}")
    return source


def _normalise_header(name: str | None) -> str:
    return (name or "").strip().lstrip("\ufeff").lower().replace(" ", "_")


def _value(request: GenerationRequest | None, field: str, raw: dict[str, str]) -> str:
    if request is not None:
        return str(getattr(request, field))
    return raw.get(field, "")
