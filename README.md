# AI Text Generation Studio

AI Text Generation Studio is a simple continuing chat with Gemini. You type a message, the model streams a reply, and the whole thread stays on screen so later turns can use what was said earlier. It is a portfolio project that can be explained in an interview and demonstrated live.

## What it does

- **Chat in one thread.** Each message is shown in order, and the full conversation is sent back to Gemini on later turns.
- **Stream replies** as they arrive, then show the model name and response latency.
- **Start a new chat** from the sidebar to clear the thread and begin again.
- **Choose a model and thinking level** in the sidebar. The default model is `gemini-3.5-flash-lite`, a current lower-demand Flash-Lite model. Thinking level defaults to low, which keeps the chat responsive.
- **Recover from temporary 503 errors.** If Gemini is busy, the app retries the same model after 1s, 2s, and 4s, then falls back through lighter models if needed. The interface says which model eventually answered, or that every fallback failed.

## Who it is for

Anyone who wants a straightforward Gemini chat they can run locally, and anyone reviewing this repository as a Generative AI portfolio project. It is a local demo application, not a production service and not a system built for a previous employer.

## Screenshot

A screenshot of the running chat can be added at `docs/screenshot.png` after the first local run.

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

The app will open in your browser, usually at [http://localhost:8501](http://localhost:8501). If `GEMINI_API_KEY` is missing, the chat interface still loads and the help text remains visible, but sending is disabled and the reason is shown clearly. `GOOGLE_API_KEY` is also accepted if `GEMINI_API_KEY` is unset.

To run the tests (these do not need an API key; the model is mocked):

```bash
pytest
```

## Architecture

The chat screen never calls Gemini directly. A message is added to the thread, the full history is turned into Interactions API steps, and only then is the model called. If a model is busy, the same request is retried and, if needed, sent to a lighter fallback model.

```mermaid
flowchart LR
    A[Streamlit chat] --> B[Conversation thread]
    B --> C[Gemini Interactions API]
    C --> A
    C --> D[Retry and fallback]
    D --> C
```

- `app.py` — Streamlit chat: message list, input, and a New chat button.
- `src/chat.py` — message checks and the history format sent to Gemini.
- `src/generator.py` — Gemini client, streaming, retries, fallback, latency, and usage.
- `src/config.py` — models, the system prompt, limits, and environment.

The conversation is kept in the browser session only. Starting a new chat clears the thread. History is not written to disk.

## Models, retries, and fallback

The default model is `gemini-3.5-flash-lite`, a current public Gemini model from the official [Gemini models](https://ai.google.dev/gemini-api/docs/models) list (verified 1 December 2026). The sidebar also includes `gemini-3.6-flash`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-argon`, and `gemini-4-carbon`. Retired 2.5 and 2.0 models are not included.

If Gemini returns a high-demand **503** (or a similar temporary capacity error), the app retries the same model after 1s, 2s, and 4s. If the error persists, it automatically falls back through a lighter chain: the model you selected, then `gemini-3.5-flash-lite`, `gemini-3.6-flash`, and `gemini-3.8-flash`, skipping any model already tried. Authentication or invalid-key errors are not retried or diverted to another model.

Thinking level (low, medium, or high) controls how much internal reasoning Gemini uses. The default is low.

API keys are read from `.env` and are never committed. `.env.example` shows the required variables. Set `GEMINI_API_KEY`. `GOOGLE_API_KEY` is accepted as a fallback if `GEMINI_API_KEY` is unset. Create a key in [Google AI Studio](https://aistudio.google.com/apikey).

## Tech stack

- Python 3.11+
- [Streamlit](https://streamlit.io/) for the local chat interface
- Official [Google Gen AI SDK](https://googleapis.github.io/python-genai/) (`google-genai`) and the [Interactions API](https://ai.google.dev/gemini-api/docs/text-generation), including streaming
- `python-dotenv` for local configuration
- `pytest` for unit tests (chat history, retries, and fallback, with the model mocked)

## Project structure

```text
ai-text-generation-studio/
  app.py                     # Streamlit chat
  requirements.txt
  .env.example
  src/
    config.py                # Models, system prompt, and environment
    chat.py                  # Thread history sent to Gemini
    generator.py             # Gemini client, streaming, retries
  tests/                     # pytest suite, no API key required
  docs/                      # Add screenshot.png after the first run
```

## Notes for interviews

This is a portfolio project. Describe what it does and how it is built; do not present it as work shipped for a previous employer.

**What to explain**

- How the visible thread is also the history sent on later turns, so the model can refer to earlier messages.
- Why the default is a lower-demand Flash-Lite model, and how retries and fallback recover from temporary 503 errors.
- Why the interface shows the model name and latency after each reply.

**How to demo (about two minutes)**

1. Start the app and type a short question, such as *What is a 503 error in a web API?*
2. Point out the streamed reply, the model name, and the latency. Keep thinking level on **low**.
3. Ask a follow-up that depends on the first turn, such as *How would this chat recover from one?* Show that the model uses the earlier exchange.
4. Click **New chat** to clear the thread, then send a fresh message.

## Author

Satish Jeyabal, Hong Kong

- GitHub: [github.com/satishjey](https://github.com/satishjey)
- LinkedIn: [linkedin.com/in/satishjeyabal](https://www.linkedin.com/in/satishjeyabal)

## Licence

This project is released under the [MIT Licence](LICENSE). Copyright (c) 2026 Satish Jeyabal.
