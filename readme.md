# Self-Reflective Agent

A Streamlit demo that compares a baseline solver with critique-only and constraint-injected self-reflection. It includes deterministic Word-problem and stale-factual demo datasets, per-generation telemetry, a repair walkthrough, and judge calibration.

## Run locally with Docker

Prerequisites: Docker with Compose, and (for development) `uv`.

```bash
export OPENROUTER_API_KEY="your-key"  # required; never commit it
make app
```

Open <http://localhost:8501>. The app profile is the normal runtime. Use `make down` to stop it.

## Debug mode

```bash
make debug
```

Debug mode uses the same port, bind-mounts the source tree for live edits, and exposes debugpy on port `5678`. In VS Code, start the **Attach to Self-Reflective Agent debug container** configuration from `.vscode/launch.json`. Stop it with `make down`.

## Tests and checks

```bash
uv sync --all-groups
make test
make lint
make type
```

OpenRouter is the default backend and uses the OpenAI-compatible endpoint with model `openai/gpt-4.1-mini`. `OPENROUTER_API_KEY` is passed into the container from the host environment only; the app refuses to start an evaluation when it is missing.
