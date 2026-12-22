<p align="center">
  <img src="assets\readme-preview.svg" width="1000" />
</p>

<h1 align="center">LLMHub</h1>

<p align="center">
  Drop-in OpenAI-compatible self-hosted AI gateway: route requests between local Ollama and cloud APIs (Gemini, OpenAI) with automatic fallback, Redis caching, rate limiting, and built-in monitoring.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9+-blue" />
  <img src="https://img.shields.io/badge/fastapi-backend-green" />
  <img src="https://img.shields.io/badge/license-MIT-black" />
</p>

---

## Why LLMHub?

**The problem:** Every new AI app ends up rewriting the same boilerplate — API keys, timeouts, retries, fallbacks when a provider goes down, Redis caching, rate limits, and cost/latency tracking.

**LLMHub** is a single self-hosted FastAPI microservice you drop in front of your apps via the standard OpenAI SDK (`/v1/chat/completions`). It runs out of the box even in degraded mode (without Postgres/Redis) and scales up with full caching, rate limiting, and Postgres request logs when connected.

---

## 30-Second Demo

### 1. Start the server

```bash
pip install -r requirements.txt
cp .env.example .env   # add GEMINI_API_KEY / OPENAI_API_KEY or run local Ollama
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 2. Send a request via standard OpenAI SDK (or `curl`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
resp = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Explain caching in one sentence."}],
)
print(resp.choices[0].message.content)
```

### 3. Inspect live health & dashboard

- `http://127.0.0.1:8000/debug` — registered routes, DB & Redis readiness
- `http://127.0.0.1:8000/monitoring/dashboard` — latency, errors & provider breakdown
- `http://127.0.0.1:8000/docs` — interactive OpenAPI docs

---

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

Fill required keys.

### 3. Run server

```bash
uvicorn app.main:app --reload
```

Docs available at:

```
http://127.0.0.1:8000/docs
```

---

## Example Request

```json
{
	"message": "Hello",
	"preferred_provider": "auto",
	"max_cost_tier": "low",
	"timeout_ms": 120000
}
```

## Example Response

```json
{
	"answer": "string",
	"provider": "gemini",
	"model": "string",
	"latency_ms": 120,
	"request_id": "uuid",
	"fallback_used": false
}
```

---

## CLI

Install:

```bash
pip install -e .
```

Usage:

```bash
llmhub chat "Hello" --provider auto
llmhub serve --reload
```

---

## Routing Modes

### `rules`

- Fast
- Deterministic
- Based on heuristics

### `agent`

- Uses LLM (Gemini) for routing decisions
- More flexible, but adds latency and cost

---

## Configuration

Environment variables:

- `GEMINI_API_KEY`
- `GEMINI_MODEL`
- `OLLAMA_BASE_URL`
- `OLLAMA_MODEL`
- `ROUTER_MODE`
- `ROUTER_MODEL`

> `.env` must not be committed

---

## Troubleshooting

- **Ollama 404**

  ```bash
  ollama pull llama3:8b
  ```

- **Gemini 404**
  - Check available models via API

---

## Monitoring

Run service and open:

```
http://127.0.0.1:8000/monitoring/dashboard
```

Key endpoints:

- `/metrics` - Prometheus scrape endpoint
- `/monitoring/overview` - KPI snapshot for selected time window
- `/monitoring/timeseries` - request/error/latency series for charting
- `/monitoring/failures` - latest failed requests list

---

## Production / Railway Deploy

A [Procfile](Procfile) is included:

```
web: uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
```

Set `GEMINI_API_KEY` / `OPENAI_API_KEY` (and optionally `DATABASE_URL`, `REDIS_URL`) in your environment variables. If Postgres or Redis is temporarily unavailable, the gateway degrades gracefully instead of crashing on startup.

---

## License

MIT
