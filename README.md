<p align="center">
  <img src="assets/readme-preview.svg" width="1000" alt="LLMHub Preview" />
</p>

<h1 align="center">LLMHub</h1>

<p align="center">
  <strong>Self-hosted, OpenAI-compatible AI gateway</strong> — route requests across local Ollama and cloud APIs (Gemini, OpenAI, OpenRouter) with automatic fallback, Redis caching, rate limiting, and a built-in Monitoring Center.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/OpenAI_SDK-Compatible-10B981?style=flat-square" alt="OpenAI SDK Compatible" />
  <img src="https://img.shields.io/badge/PyPI-llmhub.ai-6366F1?style=flat-square" alt="PyPI llmhub.ai" />
  <img src="https://img.shields.io/badge/license-MIT-222227?style=flat-square" alt="MIT License" />
</p>

<p align="center">
  <a href="#30-second-quick-start">Quick Start</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#monitoring-center">Monitoring</a> •
  <a href="#configuration">Configuration</a> •
  <a href="#cli">CLI</a> •
  <a href="#production--railway-deploy">Deploy</a>
</p>

---

## Why LLMHub?

Every new AI app ends up rewriting the same infrastructure boilerplate — API keys, timeouts, retries, fallbacks when a provider goes down, Redis caching, rate limits, and cost/latency tracking.

**LLMHub** gives you a single self-hosted FastAPI gateway that speaks the standard **OpenAI SDK** (`POST /v1/chat/completions`) and **gracefully degrades** — it starts cleanly even without Postgres or Redis, and scales up to full caching, rate limiting, and analytics when connected.

---

## Key Features

| Capability | Details |
| :--- | :--- |
| **OpenAI-Compatible API** | Drop-in `/v1/chat/completions` (streaming & non-streaming) + `/v1/models` and `/chat` |
| **Resilient Fallback Chain** | Sequential routing across `Ollama` → `Gemini` → `OpenRouter` → `OpenAI` → `safe-mode` |
| **Smart Routing** | `rules` mode (fast deterministic heuristics) or `agent` mode (LLM-assisted routing) |
| **Redis Cache & Rate Limits** | Response caching + atomic Lua-based IP and global rate limiting |
| **Monitoring Center** | Live SVG traffic/P95 latency charts, provider error rates, request logs & Test Playground |
| **Observability** | Prometheus `/metrics`, PostgreSQL `request_logs`, and `/debug` route introspection |

---

## 30-Second Quick Start

### 1. Clone & Configure

```bash
git clone https://github.com/NivaroCodes/LLMHub.git
cd LLMHub
pip install -r requirements.txt
cp .env.example .env
```

Add at least one provider key in `.env` (for example `GEMINI_API_KEY` or `OPENAI_API_KEY`, or run local Ollama).

### 2. Start the Gateway

**Windows (automated Docker + Postgres + Redis + FastAPI):**
```powershell
.\start.ps1
```

**Manual / Linux / macOS:**
```bash
docker compose up -d          # optional: starts Postgres, Redis & Prometheus
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 3. Send a Request

Using the standard **OpenAI Python SDK**:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")

resp = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Explain caching in one sentence."}],
)
print(resp.choices[0].message.content)
```

Or via `curl`:

```bash
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello!"}]}'
```

---

## Architecture

```mermaid
flowchart LR
    Client["App / OpenAI SDK / CLI"] --> API["FastAPI Gateway"]
    API --> RL["Redis Rate Limiter"]
    RL --> Cache["Redis Response Cache"]
    Cache -->|Miss| Router["Router (rules / agent)"]
    Router --> Chain["Linear Fallback Chain"]
    Chain --> Ollama["Ollama (Local)"]
    Chain --> Gemini["Google Gemini"]
    Chain --> OpenRouter["OpenRouter"]
    Chain --> OpenAI["OpenAI"]
    Chain -->|All failed| Safe["Safe-Mode Fallback"]
    API --> PG["PostgreSQL (request_logs)"]
    API --> Prom["Prometheus (/metrics)"]
```

---

## Monitoring Center

Open **`http://127.0.0.1:8000/monitoring/dashboard`** for the built-in telemetry UI:

- **KPI Strip** — `Requests`, `Success Rate`, `P95 Latency`, `Cache Hit`, `Fallback Rate`, `Window Cost`
- **Traffic & Reliability Chart** — interactive SVG chart with `Requests`, `Errors`, and `P95 Latency` overlay
- **Test Playground** — send live requests to `/v1/chat/completions` directly from the browser
- **Providers & Recent Failures** — per-provider error rates, average latency, cost, and latest failure details
- **Recent Requests Log** — filterable live request table (`All`, `OK`, `Errors`, `Cached`, `Fallback`)

### Operational Endpoints

| Endpoint | Description |
| :--- | :--- |
| `GET /monitoring/dashboard` | Interactive web monitoring UI |
| `GET /monitoring/overview` | KPI & per-provider summary for a time window |
| `GET /monitoring/timeseries` | Time-bucketed request, error, and latency series |
| `GET /monitoring/requests` | Recent request logs (`ok` and `error`) |
| `GET /monitoring/failures` | Latest failed requests |
| `GET /metrics` | Prometheus scrape endpoint |
| `GET /health` | Gateway & Redis health status |
| `GET /debug` | Registered routes, DB & Redis readiness |
| `GET /docs` | Interactive OpenAPI (Swagger) documentation |

---

## Configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | — | Google AI Studio / Gemini API key |
| `GEMINI_MODEL` | `gemini-3.6-flash` | Default Gemini model |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | Default OpenAI model |
| `OPENROUTER_API_KEY` | — | OpenRouter API key |
| `OPENROUTER_MODEL` | `openai/gpt-4o-mini` | Default OpenRouter model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server URL |
| `OLLAMA_MODEL` | `llama3:8b` | Default local Ollama model |
| `ROUTER_MODE` | `rules` | Routing strategy (`rules` or `agent`) |
| `ROUTER_MODEL` | `gemini-3.6-flash` | Model used when `ROUTER_MODE=agent` |
| `REMOTE_TIMEOUT_MS` | `20000` | Per-provider timeout for cloud APIs (ms) |
| `LOCAL_TIMEOUT_MS` | `15000` | Timeout for local Ollama calls (ms) |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `DATABASE_URL` | `postgresql://llmhub:llmhub@localhost:5433/llmhub` | PostgreSQL connection URL |

> Never commit `.env` to version control.

---

## CLI

Install locally or from PyPI:

```bash
pip install llmhub.ai
# or from source:
pip install -e .
```

Usage:

```bash
llmhub chat "Hello" --provider auto
llmhub serve --reload
```

---

## Production / Railway Deploy

A [Procfile](Procfile) is included:

```text
web: uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
```

Set your provider keys (`GEMINI_API_KEY`, `OPENAI_API_KEY`, etc.) and optional `DATABASE_URL` / `REDIS_URL` in your platform's environment variables. If Postgres or Redis is unavailable during startup, the gateway starts cleanly in degraded mode instead of crashing.

---

## Troubleshooting

- **Ollama 404** — pull the configured model first:
  ```bash
  ollama pull llama3:8b
  ```
- **Provider timeouts (`safe-mode`)** — increase `REMOTE_TIMEOUT_MS` in `.env` (e.g. `20000`) if your chosen cloud model takes longer than 7s to respond.

---

## License

[MIT](LICENSE)
