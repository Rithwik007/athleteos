# AthleteOS

[![ci](https://github.com/Rithwik007/athleteos/actions/workflows/ci.yml/badge.svg)](https://github.com/Rithwik007/athleteos/actions/workflows/ci.yml)

**Live demo:** https://athleteos-61n7.onrender.com (free instance: the first request after idle takes ~1 min to wake)

**An agentic sports-intelligence assistant.** Ask about 129 international cricketers and 22 Indian
Olympians. A LangGraph agent picks the right tool for each question — **exact text-to-SQL** for lists,
counts and rankings, **hybrid semantic search** for profiles — and every answer carries **citations
verified in code** against the evidence the model was shown.

![AthleteOS answering "Who is Neeraj Chopra?" with a cited answer and the agent trace](docs/screenshot.jpg)

| | |
|---|---|
| **Agent** | LangGraph state machine: guard ∥ route → SQL ∥ search → answer → citation check |
| **Retrieval** | Qdrant named vectors: dense `bge-small-en-v1.5` + sparse BM25, RRF fusion, cross-encoder rerank, relevance threshold |
| **Structured data** | Text-to-SQL over normalized SQLite, validated as an AST with `sqlglot`, read-only connection |
| **Guardrails** | Llama Prompt Guard 2 injection classifier, SQL allow-list, input limits, per-IP rate limit, no raw errors to users |
| **Evals** | Golden set generated from ground truth, 6 metrics, thresholds gate CI |
| **Observability** | Per-request trace (route, steps, tokens, latency, cost), `/api/stats`, optional Langfuse export |
| **Interfaces** | Web UI, REST API, CLI, MCP server (Claude Desktop / Cursor) |
| **Ops** | ONNX embeddings (no PyTorch), Docker + compose, GitHub Actions (lint, tests, image build + boot check, eval gate), Render deploy |

## Results

Latest eval run (`python -m athleteos eval`, 26 cases, `openai/gpt-oss-120b` + `gpt-oss-20b` on Groq):

| Metric | Result | Target |
|---|---|---|
| Routing accuracy | **1.00** | ≥ 0.90 |
| Fact accuracy (lookups, counts, superlatives) | **1.00** | ≥ 0.85 |
| List recall (every expected name present) | **1.00** | ≥ 0.90 |
| Refusal accuracy (out-of-scope + prompt injection) | **1.00** | ≥ 0.80 |
| Citation validity | **1.00** | 1.00 |
| Cost per question | **≈ $0.0002** | — |
| Single-question latency (warm, measured in the UI) | **1.3 – 2.5 s** | — |
| p95 latency during the eval run | 14.4 s ✗ | < 6 s |

Honest notes on this run:
- The three country lookups were first scored wrong because answers said "Sri Lankan" instead of
  "Sri Lanka". The scorer was fixed to accept demonyms and those saved answers were re-scored; two
  routing cases were re-run after a router-prompt fix. A full fresh run is the next step.
- The eval ran on Groq's **free tier (8k tokens/min, 100 requests/day per model)**. Back-to-back cases
  hit the token limit, which inflates eval latency; the code now records provider throttle time
  separately (`throttle_s`) so the next run can report app latency and quota waits apart.

## How it answers

```mermaid
flowchart LR
    Q[Question] --> G[guard<br/>Prompt Guard 2]
    Q --> R[route<br/>gpt-oss-20b]
    G --> D{dispatch}
    R --> D
    D -- sql --> S[text-to-SQL<br/>sqlglot validate<br/>read-only SQLite]
    D -- search --> H[hybrid search<br/>dense + BM25 → RRF → rerank]
    D -- both --> S & H
    D -- none / blocked --> X[refuse]
    S --> A[answer<br/>gpt-oss-120b JSON]
    H --> A
    A --> V[verify citations<br/>drop ids not in evidence]
```

- **Lists and counts never go through vector search.** "List all Australian bowlers" becomes
  `SELECT id, name FROM cricketers WHERE country='Australia' AND role='Bowler'`, so the answer is
  complete, not "the top 5 chunks".
- **One athlete = one record = one chunk**, with a contextual header, so a profile is never split.
- **Citations are record ids** (`olympian:neeraj-chopra`). The answer model can only cite ids that came
  back from a tool; anything else is removed before the user sees it.
- **Nothing relevant → no LLM call.** If the reranker finds nothing above the threshold and SQL returns
  no rows, the agent says it doesn't know, without spending tokens.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                              # add GEMINI_API_KEY (or GROQ_API_KEY)
python -m athleteos serve                         # http://127.0.0.1:8000
```

The SQLite database and search index are built automatically on first start (and rebuilt whenever
the spreadsheets in `data/raw/` or the embedding models change). The first start downloads about 150 MB
of ONNX models.

```bash
python -m athleteos ask "Which Indian Olympians won medals at Paris 2024?"
python -m athleteos ingest          # force a rebuild
python -m athleteos build-golden    # regenerate evals/golden.jsonl from the data
python -m athleteos eval --pause 2  # run evals; exits 1 if a threshold is missed
pytest -q                           # 43 offline tests (no API calls)
```

### Docker

```bash
docker compose up --build           # API + Qdrant server, http://localhost:8000
```

Models are baked into the image, so containers start without downloading anything. The image runs
as a non-root user and has a health check on `/api/health`.

### Deploy on Render (free)

The repo includes [`render.yaml`](render.yaml). Create a web service from this repo (runtime Docker,
plan Free, health check `/api/health`), then add `GEMINI_API_KEY` (or `GROQ_API_KEY`) under **Environment**. Every push to
`main` redeploys. Two choices keep it inside the free 512 MB / 0.1 CPU instance:
`ATHLETEOS_ONNX_THREADS=1` (model RAM about 390 → 296 MB, measured), and an index **prebuilt into the image**,
so a cold start takes about 7 s of app startup instead of about 49 s re-embedding every record.

### MCP (Claude Desktop, Cursor, …)

```json
{
  "mcpServers": {
    "athleteos": {
      "command": "/path/to/athleteos/.venv/bin/python",
      "args": ["-m", "athleteos", "mcp"]
    }
  }
}
```

Tools: `ask`, `search_athletes`, `run_sql` (read-only, validated), `get_athlete`.
With embedded Qdrant storage only one process can open the index at a time. To run the MCP server
next to the API, set `ATHLETEOS_QDRANT_URL` to a Qdrant server (as `docker-compose.yml` does).

## API

| Method | Path | |
|---|---|---|
| `POST` | `/api/ask` | `{"question": "..."}` → answer, route, citations, SQL, steps, latency, tokens, cost |
| `GET` | `/api/health` | data counts, index fingerprint, configured models |
| `GET` | `/api/stats` | requests, p50/p95 latency, cost, route mix, grounded rate |
| `GET` | `/api/examples` | example questions |

Repeated questions are served from a one-hour answer cache, which saves provider quota for popular
example questions.

## LLM providers

Set **one** key; the provider is chosen automatically (`ATHLETEOS_PROVIDER=auto`): Groq when
`GROQ_API_KEY` is set, otherwise Gemini when `GEMINI_API_KEY` is set. To force one, set
`ATHLETEOS_PROVIDER=gemini` or `groq`.

| | Groq | Gemini |
|---|---|---|
| Answer model | `openai/gpt-oss-120b` | newest stable `gemini-X.Y-flash`, discovered at startup |
| Router / SQL model | `openai/gpt-oss-20b` | newest stable `gemini-X.Y-flash-lite` |
| Injection check | Llama Prompt Guard 2 **and** the router's `prompt_injection` flag | router's `prompt_injection` flag |
| API | Groq SDK | `openai` SDK on Google's OpenAI-compatible endpoint |

Model discovery is deliberate: a provider retiring a model name is what broke the original prototype.
If a model rejects an optional parameter (for example `reasoning_effort`), the client drops it for that
model and retries instead of failing. `/api/health` shows the active provider and models.

## Configuration

All settings live in [`src/athleteos/config.py`](src/athleteos/config.py) and can be overridden with
`ATHLETEOS_*` environment variables. Models are configuration, so a provider retiring a model is an
env change rather than a code change. (The old prototype broke silently when `llama-3.3-70b-versatile`
was retired.)

## Project layout

```
src/athleteos/
  data/ingest.py         spreadsheets → normalized SQLite + one record per athlete
  retrieval/index.py     hybrid Qdrant index, RRF fusion, reranker
  tools/sql_tool.py      text-to-SQL with validation, timeout and self-repair
  agent/graph.py         LangGraph agent + citation verification
  guardrails.py          input checks, SQL AST allow-list
  llm.py                 Groq / Gemini client: JSON mode, retries, model discovery, cost accounting
  telemetry.py           JSONL traces, stats, optional Langfuse
  api/main.py            FastAPI app, rate limit, cache, security headers
  web/                   dependency-free web UI
  mcp_server.py          MCP tools
  evaluation.py          golden-set builder, scorer, CI gate
tests/                   43 tests: ingest, guardrails, citations, agent, API, evals, retrieval
evals/golden.jsonl       generated ground-truth questions
PLAN.md                  milestones and design decisions
```

## Limitations and next steps

- Data is two spreadsheets (151 athletes). The pipeline is built so rulebooks or anti-doping PDFs can be
  added to the same hybrid index (see the stretch goals in `PLAN.md`).
- The rate limiter and answer cache are in-memory. Use Redis when running more than one replica.
- Free LLM tiers have small daily quotas (Groq: about 25–30 questions per day). Use a paid tier for a busy public demo.
