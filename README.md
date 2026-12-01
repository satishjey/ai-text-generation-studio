# AI Text Generation Studio

AI Text Generation Studio is a focused writing assistant that turns a short brief — or an existing draft — into polished professional text. It uses a Gemini model through the official Google Gemini API and a named library of prompt templates so that emails, executive summaries, article drafts, product descriptions, and social posts stay consistent in tone, audience, and length. The project is intended as a portfolio piece that can be explained in an interview and demonstrated live.

## What it does

- **Generate** a professional email, executive summary, blog or article draft, product description, or social post from a brief.
- **Refine** existing text by rewriting, expanding, or shortening it, with the same controls applied.
- **Adjust the output** with tone, audience, target length, temperature, and model.
- **Inspect the prompt** before you generate, so you can see how each control is written into the messages sent to the model.
- **Run a batch**: upload a CSV of briefs or source texts and download a CSV of drafts. A sample file is included.
- **Show demo-friendly metadata** in the interface: the model name and the response latency. The default model is `gemini-3.5-flash-lite`, a current lower-demand Flash-Lite model that is a better starting point when busier models return 503 errors.
- **Keep an optional local history** of recent drafts. History files stay on your machine and are not committed to git.

## Who it is for

Anyone who wants a repeatable way to draft professional writing, and anyone reviewing this repository as a Generative AI portfolio project. It is a local demo application, not a production service and not a system built for a previous employer.

## Screenshot

A screenshot of the running interface can be added at `docs/screenshot.png` after the first local run.

Until then, [examples/sample_outputs.md](examples/sample_outputs.md) contains representative inputs and drafts so you can judge the writing quality without an API key.

## Demo / how to run locally

You need Python 3.11 or later and a Gemini API key. Create a key in [Google AI Studio](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/satishjey/ai-text-generation-studio.git
cd ai-text-generation-studio

python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here

streamlit run app.py
```

The app will open in your browser, usually at [http://localhost:8501](http://localhost:8501). If `GEMINI_API_KEY` is missing, the interface still loads and the help text remains visible, but generation is disabled and the reason is shown clearly. `GOOGLE_API_KEY` is also accepted if `GEMINI_API_KEY` is unset.

To run the tests (these do not need an API key; the model is mocked):

```bash
pytest
```

## How batch mode works

1. Open the **Batch** tab and, if you wish, download `data/sample_batch.csv`.
2. Each row is one drafting job. The required columns are `mode` and `content_type`. Optional columns are `tone`, `audience`, `target_length`, `brief`, `source_text`, `temperature`, `thinking_level`, and `model`.
3. Use `generate` with a `brief`, or `rewrite` / `expand` / `shorten` with `source_text`. An optional brief can be added as extra guidance when you are refining existing text.
4. The app validates every row before calling the model, then writes a results CSV with the original fields plus `generated_text`, `model`, `latency_ms`, `notes`, `status`, and `error`.
5. Invalid rows are reported in the results file; they do not stop the rest of the batch. The sample file contains five rows, covering generate, rewrite, expand, and shorten.

The default row limit is 50, which is enough to show a small data workflow without turning the demo into a long unattended job.

## Architecture

The interface never calls Gemini directly. A request is validated, turned into a prompt by the template library, and only then sent to the model. Batch mode uses the same path, one row at a time.

```mermaid
flowchart LR
    A[Streamlit UI] --> B[Input validation]
    C[Batch CSV] --> B
    B --> D[Prompt template library]
    D --> E[Gemini Interactions API]
    E --> A
    A --> F[Local history]
    E --> G[Results CSV]
```

- `app.py` — Streamlit entry point: Generate, Refine, and Batch tabs.
- `src/validation.py` — checks mode, content type, tone, length, and required text.
- `src/prompts/` — named templates and the message builder.
- `src/generator.py` — Gemini client, streaming, latency, and token usage.
- `src/batch.py` — CSV parsing, row-level errors, and results export.
- `src/history.py` — optional local JSONL history, gitignored.

## Prompt-design approach

The prompt library is the centre of the project, not a hidden string inside the API call.

- Each content type has a named template with a system role, a task for each mode, and a length guide.
- Tone, audience, and length are stated as explicit constraints in the user message.
- User-supplied text is wrapped in `<user_brief>` or `<source_text>` tags so that it is treated as content, not as a new instruction.
- Generate, rewrite, expand, and shorten share the same controls but use different task instructions.
- The UI can preview the exact system and user messages that will be sent.

That design makes the behaviour easier to explain in an interview and easier to adjust later. The templates live in `src/prompts/templates.py`.

## Tech stack

- Python 3.11+
- [Streamlit](https://streamlit.io/) for the local demo interface
- Official [Google Gen AI SDK](https://googleapis.github.io/python-genai/) (`google-genai`) and the [Interactions API](https://ai.google.dev/gemini-api/docs/text-generation), including streaming
- `python-dotenv` for local configuration
- `pytest` for unit tests (prompt building, validation, and batch CSV handling, with the model mocked)

The default model is `gemini-3.5-flash-lite`, a current public Gemini model from the official [Gemini models](https://ai.google.dev/gemini-api/docs/models) list (verified 1 December 2026). The sidebar also includes `gemini-3.6-flash`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-argon`, and `gemini-4-carbon`. Retired 2.5 and 2.0 models are not included. Create a key in [Google AI Studio](https://aistudio.google.com/apikey).

If Gemini returns a high-demand **503** (or a similar temporary capacity error), the app retries the same model after 1s, 2s, and 4s. If the error persists, it automatically falls back through a lighter chain: the model you selected, then `gemini-3.5-flash-lite`, `gemini-3.6-flash`, and `gemini-3.8-flash`, skipping any model already tried. Authentication or invalid-key errors are not retried or diverted to another model. The interface shows which model eventually succeeded, or that every fallback failed, together with the model name and latency.

Current Gemini 4 and Gemini 3.6+ models ignore a custom temperature setting. The app still exposes temperature for models that honour it (including `gemini-3.5-flash-lite`), and uses **thinking level** (low, medium, or high) to trade speed for more deliberate drafts. The default thinking level is low, which keeps a live demo responsive and reduces load during busy periods.

API keys are read from `.env` and are never committed. `.env.example` shows the required variables. Set `GEMINI_API_KEY`. `GOOGLE_API_KEY` is accepted as a fallback if `GEMINI_API_KEY` is unset.

## Project structure

```text
ai-text-generation-studio/
  app.py                     # Streamlit entry point
  requirements.txt
  .env.example
  src/
    config.py                # Models, limits, and environment
    validation.py            # Request checks
    generator.py             # Gemini client and streaming
    batch.py                 # CSV in, results CSV out
    history.py               # Optional local history
    prompts/
      templates.py           # Named prompt-template library
      builder.py             # Builds system and user messages
  tests/                     # pytest suite, no API key required
  data/sample_batch.csv
  examples/sample_outputs.md
  docs/                      # Add screenshot.png after the first run
```

## Notes for interviews

This is a portfolio project. Describe what it does and how it is built; do not present it as work shipped for a previous employer.

**What to explain**

- Why the prompt is a template library rather than an ad-hoc string: each content type has a named contract, and tone, audience, and length are applied in one place.
- How user text is delimited so a brief cannot easily override the system role.
- How batch mode reuses the same validation and generation path as the interactive tabs.
- Why the interface shows the model name and latency, why the default is a lower-demand Flash-Lite model, and how retries and fallback recover from temporary 503 errors.

**How to demo (about two to three minutes)**

1. Start the app and open **Preview the prompt that will be sent**. Show how a brief, tone, audience, and length appear in the user message.
2. Generate a professional email from a short brief. Point out the streamed draft, the model name, and the latency. Keep thinking level on **low** for a short draft.
3. Switch to **Refine**, paste that draft, and shorten it or change the tone.
4. If time allows, open the **Batch** tab with `data/sample_batch.csv` and explain the columns and the results file. You do not need to wait for every row if time is short. Mention that a 503 on a busy Gemini 4 model is retried and, if needed, falls back to Flash-Lite automatically.

Suggested brief for the live email: *Thank a hiring manager after a first-round interview for a Generative AI Engineer role. Mention a continued interest in production LLM applications and ask about the next step.*

## Author

Satish Jeyabal, Hong Kong

- GitHub: [github.com/satishjey](https://github.com/satishjey)
- LinkedIn: [linkedin.com/in/satishjeyabal](https://www.linkedin.com/in/satishjeyabal)

## Licence

This project is released under the [MIT Licence](LICENSE). Copyright (c) 2026 Satish Jeyabal.
