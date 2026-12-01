"""Streamlit entry point for AI Text Generation Studio."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.batch import (
    BatchError,
    parse_batch_csv,
    results_to_dicts,
    run_batch,
    write_batch_csv,
)
from src.config import (
    API_KEY_HELP_URL,
    AUDIENCE_PRESETS,
    AVAILABLE_MODELS,
    CONTENT_TYPE_LABELS,
    CONTENT_TYPES,
    DEFAULT_TEMPERATURE,
    DEFAULT_THINKING_LEVEL,
    LENGTHS,
    MAX_BATCH_ROWS,
    MAX_TEMPERATURE,
    MIN_TEMPERATURE,
    MODE_LABELS,
    SAMPLE_BATCH_CSV,
    THINKING_LEVELS,
    TONES,
    format_model_choice,
    get_api_key,
    get_default_model,
    model_description,
    model_supports_temperature,
)
from src.generator import (
    CapacityError,
    MissingAPIKeyError,
    StatusUpdate,
    StreamDelta,
    TextGenerator,
)
from src.history import append_history, load_history
from src.prompts import list_templates, preview_prompt
from src.validation import GenerationRequest, ValidationError, validate_request

PAGE_TITLE = "AI Text Generation Studio"


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon="✎",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    api_key = get_api_key()
    controls = _render_sidebar(api_key_present=bool(api_key))

    st.title(PAGE_TITLE)
    st.caption(
        "Generate and refine professional writing with Gemini, "
        "a clear prompt-template library, and optional batch mode."
    )

    if not api_key:
        st.warning(
            "**GEMINI_API_KEY is not set.** The interface is fully available, "
            "but generation is disabled until you copy `.env.example` to `.env`, "
            "add your Gemini API key, and restart the app. "
            f"Create a key in [Google AI Studio]({API_KEY_HELP_URL}). "
            "GOOGLE_API_KEY is also accepted if GEMINI_API_KEY is unset."
        )

    generate_tab, refine_tab, batch_tab = st.tabs(
        ["Generate", "Refine", "Batch"]
    )
    with generate_tab:
        _render_generate_tab(controls, api_key_present=bool(api_key))
    with refine_tab:
        _render_refine_tab(controls, api_key_present=bool(api_key))
    with batch_tab:
        _render_batch_tab(controls, api_key_present=bool(api_key))

    _render_history()


def _render_sidebar(*, api_key_present: bool) -> dict[str, Any]:
    with st.sidebar:
        st.subheader("Studio controls")
        if api_key_present:
            st.success("Gemini API key loaded from `.env`.")
        else:
            st.error("No Gemini API key found.")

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
            "Low is usually best for a fast writing demo.",
        )
        temperature = st.slider(
            "Temperature",
            min_value=float(MIN_TEMPERATURE),
            max_value=float(MAX_TEMPERATURE),
            value=float(DEFAULT_TEMPERATURE),
            step=0.1,
            help="Lower values are more consistent. Higher values are more varied. "
            "Current Gemini 4 and Gemini 3.6+ models ignore this setting.",
        )
        if not model_supports_temperature(model):
            st.caption(
                "This model ignores temperature. Use thinking level to trade "
                "speed for more deliberate drafts."
            )
        tone = st.selectbox("Tone", options=list(TONES), index=list(TONES).index("formal"))
        length = st.selectbox(
            "Target length",
            options=list(LENGTHS),
            index=list(LENGTHS).index("medium"),
        )
        audience_choice = st.selectbox(
            "Audience",
            options=[*AUDIENCE_PRESETS, "Custom…"],
        )
        if audience_choice == "Custom…":
            audience = st.text_input(
                "Custom audience",
                placeholder="For example: first-time job applicants",
            )
        else:
            audience = audience_choice

        st.divider()
        st.markdown("**Prompt templates**")
        st.caption(
            "Each content type has a named template. Tone, audience, and "
            "length are applied as explicit constraints."
        )
        for template in list_templates():
            with st.expander(template.name):
                st.write(template.description)
                st.caption(template.task_generate)

        st.divider()
        st.markdown(
            "Built by [Satish Jeyabal](https://www.linkedin.com/in/satishjeyabal) "
            "· [GitHub](https://github.com/satishjey)"
        )
    return {
        "model": model,
        "temperature": temperature,
        "thinking_level": thinking_level,
        "tone": tone,
        "target_length": length,
        "audience": audience,
    }


def _render_generate_tab(controls: dict[str, Any], *, api_key_present: bool) -> None:
    st.markdown("Turn a short brief into a complete draft.")
    content_type = st.selectbox(
        "What do you want to write?",
        options=list(CONTENT_TYPES),
        format_func=lambda key: CONTENT_TYPE_LABELS[key],
        key="generate_content_type",
    )
    brief = st.text_area(
        "Brief",
        height=180,
        placeholder=(
            "Example: Thank a hiring manager after a first-round interview "
            "for a Generative AI Engineer role. Mention interest in production "
            "LLM applications and ask about the next step."
        ),
        key="generate_brief",
    )
    _run_single_form(
        form_key="generate_form",
        button_label="Generate draft",
        api_key_present=api_key_present,
        mode="generate",
        content_type=content_type,
        brief=brief,
        source_text="",
        controls=controls,
    )


def _render_refine_tab(controls: dict[str, Any], *, api_key_present: bool) -> None:
    st.markdown("Rewrite, expand, or shorten a draft you already have.")
    content_type = st.selectbox(
        "What kind of text is this?",
        options=list(CONTENT_TYPES),
        format_func=lambda key: CONTENT_TYPE_LABELS[key],
        key="refine_content_type",
    )
    action = st.radio(
        "Action",
        options=["rewrite", "expand", "shorten"],
        format_func=lambda key: MODE_LABELS[key],
        horizontal=True,
        key="refine_action",
    )
    source_text = st.text_area(
        "Source text",
        height=200,
        placeholder="Paste the email, summary, article, product copy, or post you want to refine.",
        key="refine_source",
    )
    brief = st.text_area(
        "Optional guidance",
        height=80,
        placeholder="For example: keep the meeting request, but make the tone more concise.",
        key="refine_brief",
    )
    _run_single_form(
        form_key="refine_form",
        button_label=f"{MODE_LABELS[action]} text",
        api_key_present=api_key_present,
        mode=action,
        content_type=content_type,
        brief=brief,
        source_text=source_text,
        controls=controls,
    )


def _run_single_form(
    *,
    form_key: str,
    button_label: str,
    api_key_present: bool,
    mode: str,
    content_type: str,
    brief: str,
    source_text: str,
    controls: dict[str, Any],
) -> None:
    try:
        request = validate_request(
            mode=mode,
            content_type=content_type,
            tone=controls["tone"],
            audience=controls["audience"],
            target_length=controls["target_length"],
            brief=brief,
            source_text=source_text,
            temperature=controls["temperature"],
            thinking_level=controls["thinking_level"],
            model=controls["model"],
        )
        request_error = None
    except ValidationError as exc:
        request = None
        request_error = str(exc)

    with st.expander("Preview the prompt that will be sent", expanded=False):
        if request is not None:
            st.code(preview_prompt(request), language="text")
        else:
            st.caption("Fill in the required fields to preview the prompt.")

    clicked = st.button(
        button_label,
        type="primary",
        key=form_key,
        disabled=not api_key_present,
    )
    if not api_key_present:
        st.caption("Generation is disabled until GEMINI_API_KEY is set.")

    if not clicked:
        return
    if request is None:
        st.error(request_error)
        return
    _generate_and_display(request)


def _generate_and_display(request: GenerationRequest) -> None:
    status = st.empty()
    output = st.empty()
    meta = st.empty()
    pieces: list[str] = []
    try:
        generator = TextGenerator()
        result = None
        with st.spinner("Generating…"):
            for event in generator.generate_stream(request):
                if isinstance(event, StatusUpdate):
                    status.warning(event.message)
                    if event.reset_output:
                        pieces = []
                        output.markdown("")
                elif isinstance(event, StreamDelta):
                    pieces.append(event.text)
                    output.markdown(_as_display("".join(pieces)))
                else:
                    result = event
        if result is None:
            st.error("The model returned no result.")
            return
        output.markdown(_as_display(result.text or "".join(pieces)))
        if result.notes:
            status.info(result.notes)
        else:
            status.empty()
        meta.info(_format_meta(result, request.model))
        st.session_state.setdefault("history_entries", [])
        st.session_state.history_entries.insert(
            0,
            {
                "mode": request.mode,
                "content_type": request.content_type,
                "tone": request.tone,
                "model": result.model,
                "latency_ms": result.latency_ms,
                "output": result.text,
            },
        )
        try:
            append_history(request, result)
        except OSError:
            # History is optional; a write failure should not break the demo.
            pass
    except MissingAPIKeyError as exc:
        st.error(str(exc))
    except CapacityError as exc:
        status.error(str(exc))
    except Exception as exc:  # noqa: BLE001 — show API or network errors in the UI
        st.error(f"Generation failed: {exc}")


def _render_batch_tab(controls: dict[str, Any], *, api_key_present: bool) -> None:
    st.markdown(
        f"Upload a CSV of briefs or source texts (up to {MAX_BATCH_ROWS} rows). "
        "Each valid row is generated in turn and returned as a downloadable CSV."
    )
    st.caption(
        "Required columns: `mode`, `content_type`. "
        "Optional columns: `tone`, `audience`, `target_length`, `brief`, "
        "`source_text`, `temperature`, `thinking_level`, `model`."
    )
    if SAMPLE_BATCH_CSV.exists():
        st.download_button(
            "Download sample CSV",
            data=SAMPLE_BATCH_CSV.read_text(encoding="utf-8"),
            file_name="sample_batch.csv",
            mime="text/csv",
            key="sample_csv_download",
        )

    uploaded = st.file_uploader("Batch CSV", type=["csv"], key="batch_upload")
    if uploaded is None:
        return

    try:
        parsed = parse_batch_csv(uploaded)
    except BatchError as exc:
        st.error(str(exc))
        return

    for warning in parsed.warnings:
        st.warning(warning)
    st.write(
        f"Parsed {len(parsed.rows)} row(s): "
        f"{len(parsed.valid_rows)} valid, {len(parsed.invalid_rows)} with errors."
    )
    preview_rows = []
    for row in parsed.rows:
        preview_rows.append(
            {
                "row": row.row_number,
                "status": "ready" if row.ok else "error",
                "mode": (row.request.mode if row.request else row.raw.get("mode", "")),
                "content_type": (
                    row.request.content_type if row.request else row.raw.get("content_type", "")
                ),
                "error": row.error or "",
            }
        )
    st.dataframe(preview_rows, hide_index=True, width="stretch")

    if not api_key_present:
        st.info("Batch generation is disabled until GEMINI_API_KEY is set.")
        return
    if not parsed.valid_rows and parsed.invalid_rows:
        st.error("There are no valid rows to generate.")
        return

    if st.button("Run batch generation", type="primary", key="run_batch"):
        try:
            generator = TextGenerator()

            def _generate(request: GenerationRequest):
                # Apply the sidebar model and controls when a row omits them,
                # except when the CSV already set a model other than the default.
                if request.model == get_default_model():
                    request = validate_request(
                        mode=request.mode,
                        content_type=request.content_type,
                        tone=request.tone,
                        audience=request.audience,
                        target_length=request.target_length,
                        brief=request.brief,
                        source_text=request.source_text,
                        temperature=controls["temperature"],
                        thinking_level=controls["thinking_level"],
                        model=controls["model"],
                    )
                return generator.generate(request)

            progress = st.progress(0, text="Starting batch…")
            completed = []
            total = len(parsed.rows)

            def generate_with_progress(request: GenerationRequest):
                result = _generate(request)
                completed.append(result)
                progress.progress(
                    min(len(completed) / max(total, 1), 1.0),
                    text=f"Generated {len(completed)} of {len(parsed.valid_rows)} valid row(s)…",
                )
                return result

            results = run_batch(parsed.rows, generate_with_progress)
            progress.progress(1.0, text="Batch complete.")
            table = results_to_dicts(results)
            st.dataframe(table, hide_index=True, width="stretch")
            csv_text = write_batch_csv(results, __import__("io").StringIO())
            ok_count = sum(1 for item in results if item.status == "ok")
            st.success(f"Finished: {ok_count} generated, {len(results) - ok_count} with errors.")
            st.download_button(
                "Download results CSV",
                data=csv_text,
                file_name="batch_results.csv",
                mime="text/csv",
                key="results_csv_download",
            )
        except MissingAPIKeyError as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Batch generation failed: {exc}")


def _render_history() -> None:
    st.divider()
    st.subheader("Recent generations")
    session_entries = st.session_state.get("history_entries") or []
    file_entries = []
    try:
        file_entries = load_history(limit=8)
    except OSError:
        file_entries = []
    entries = session_entries or file_entries
    if not entries:
        st.caption("Generated drafts from this session will appear here. History is stored locally and is not committed to git.")
        return
    for index, entry in enumerate(entries[:8]):
        label = (
            f"{entry.get('mode', '')} · "
            f"{CONTENT_TYPE_LABELS.get(entry.get('content_type', ''), entry.get('content_type', ''))} · "
            f"{entry.get('model', '')} · {entry.get('latency_ms', '—')} ms"
        )
        with st.expander(label, expanded=index == 0 and bool(session_entries)):
            st.markdown(_as_display(str(entry.get("output", ""))))


def _format_meta(result, requested_model: str) -> str:
    model_text = f"Model: `{result.model}`"
    if result.fallback_used and requested_model and requested_model != result.model:
        model_text += f" (fell back from `{requested_model}`)"
    elif result.retried:
        model_text += " (after retry)"
    parts = [model_text, f"Latency: **{result.latency_ms} ms**"]
    if result.total_tokens is not None:
        parts.append(f"Tokens: {result.total_tokens}")
    return "  ·  ".join(parts)


def _as_display(text: str) -> str:
    # Keep the draft readable in Streamlit without treating accidental
    # HTML as markup. Markdown headings in article drafts are intentional.
    return text or "_No text was returned._"


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
            .block-container { max-width: 1100px; padding-top: 1.4rem; }
            h1 { letter-spacing: -0.02em; }
            div[data-testid="stAlert"] { border-radius: 0.4rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
