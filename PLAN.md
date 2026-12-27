# AthleteOS — Build Plan

An agentic sports-intelligence assistant for coaches, scouts and federation staff.
It answers questions about athletes using **the right tool for each question**:
exact SQL for stats/lists/counts, hybrid semantic search for descriptive questions,
and returns **verified citations** for every claim.

This plan was written from scratch after auditing the earlier `2_Asgardians` RAG
prototype. Every design decision below fixes a concrete failure found in that audit.

---

## 1. Why this project (job-market fit)

2026 AI-engineer postings consistently ask for: LLM APIs, **agents/tool calling**,
**RAG**, **evals**, **observability**, **guardrails**, **deployment**, clean Python.
AthleteOS is designed so that each of those is a visible, measurable part of the repo.

| Hiring signal | Where it lives in AthleteOS |
|---|---|
| Agents + tool calling | `agent/graph.py` — LangGraph router → SQL / search tools |
| Production RAG | `retrieval/` — dense + BM25 hybrid, RRF fusion, cross-encoder rerank |
| Structured data + LLM | `tools/sql_tool.py` — text-to-SQL with AST validation |
| Evals gated in CI | `evals/` — golden set built from ground truth, thresholds fail CI |
| Guardrails & security | `guardrails.py` — prompt-injection model, read-only SQL, rate limits |
| Observability & cost | `telemetry.py` — per-request trace, tokens, latency, $ estimate |
| MCP | `mcp_server.py` — tools usable from Claude Desktop / Cursor |
| Deployment | `Dockerfile`, `docker-compose.yml`, GitHub Actions |

## 2. Lessons from the old prototype → design rules

| Old failure | Rule in AthleteOS |
|---|---|
| Spreadsheet rows were split mid-record by a 500-char splitter | **One record = one chunk**, with a contextual header |
| "List all Australian bowlers" can't be answered from 3 chunks | Lists/counts/filters go to **SQL**, never to vector search |
| Substring keyword matching (`"it"` in "with", `"all"` in "football") | Routing is done by a small LLM with a JSON schema, tested by evals |
| Dense-only search missed exact names | **Hybrid** dense + BM25 with RRF, then a reranker |
| No relevance threshold → irrelevant context | Reranker score threshold; "I don't know" when nothing passes |
| Citations were "Page 1" | Citations are **record IDs**, verified against what was retrieved |
| Each Streamlit session reloaded model + locked local Qdrant | One process-wide index built at startup; API is stateless |
| Deployed DB was empty (gitignored) | Index is **built automatically at startup** if missing/outdated |
| Retired model (`llama-3.3-70b-versatile`) broke the app silently | Models are config; `/api/health` checks the provider; evals catch it |
| RAGAS needed OpenAI, never ran, returned first row only | Own deterministic eval metrics + optional LLM judge on Groq |
| Dead/unused deps (fastapi, anthropic, full torch, langchain) | ONNX embeddings (fastembed) — no torch; every dependency is used |
| Template leftovers (HR/IT/VPN) | Domain-specific prompts, examples and tests only |

## 3. Architecture

```
            ┌──────────── Web UI (static, served by FastAPI) / MCP clients
            ▼
      FastAPI  /api/ask ── rate limit ── input guard (length + Prompt-Guard model)
            │
            ▼
   LangGraph agent
     guard → route ──► sql   : text-to-SQL → sqlglot validate → read-only SQLite
                  ├──► search: hybrid (dense+BM25, RRF) → rerank → threshold
                  └──► both
            → answer (gpt-oss-120b, JSON with cited record IDs)
            → verify citations (drop any ID not retrieved)
            │
            ▼
   Telemetry: trace per request (route, tools, tokens, latency, cost) → JSONL (+ Langfuse optional)
```

Data model (SQLite, built from the spreadsheets):
- `cricketers(id, name, country, role, style, era, era_start, era_end, achievements, background)`
- `olympians(id, name, sport, event, medals, gold, silver, bronze, total_medals, games, home_state, born_year, background)`
- `olympic_medals(olympian_id, games, year, medal)` — one row per medal, aligned with games

Every record has a stable ID (`cricketer:<slug>`, `olympian:<slug>`) used as the citation key
in both SQL results and the vector index.

## 4. Milestones (each has a definition of done)

### M1 — Foundation & data layer
- Package layout under `src/athleteos`, typed config, JSON logging, pytest, ruff.
- Ingest spreadsheets → normalized SQLite (+ medal table) and `AthleteRecord` objects.
- **Done when:** unit tests prove row counts (129 cricketers, 22 olympians), medal parsing
  (`Gold; Silver` + `Tokyo 2020; Paris 2024` → 2 aligned medal rows), era parsing.

### M2 — Hybrid retrieval
- fastembed dense (`BAAI/bge-small-en-v1.5`) + sparse (`Qdrant/bm25`) named vectors in Qdrant.
- One point per record, contextual header, deterministic UUIDs, collection rebuilt when the
  data fingerprint changes. Prefetch both → RRF fusion → cross-encoder rerank → threshold.
- **Done when:** "Who is Neeraj Chopra?" returns `olympian:neeraj-chopra` at rank 1;
  off-topic queries return nothing above threshold.

### M3 — Agent
- LangGraph: `guard → route → tools → answer → verify`.
- Router (gpt-oss-20b, JSON) picks `sql`, `search`, `both` or `none`.
- SQL tool: schema-aware prompt, sqlglot validation (single SELECT, allowed tables, LIMIT),
  read-only connection, one self-repair retry on error.
- Answer model returns `{answer, citations[]}`; citations not in the evidence are removed.
- **Done when:** list/count questions are answered completely from SQL; descriptive ones from search.

### M4 — Product surface
- FastAPI: `/api/ask`, `/api/health`, `/api/stats`, static web UI with chat, citations,
  route/latency/cost badges, and example questions that actually run.
- MCP server exposing `ask`, `search_athletes`, `run_sql`, `get_athlete`.
- **Done when:** UI works end-to-end locally; MCP server lists and runs its tools.

### M5 — Quality: guardrails, evals, observability
- Guardrails: max length, prompt-injection classifier (Llama Prompt Guard 2), SQL allow-list,
  per-IP rate limit, no raw exceptions to users.
- Golden eval set generated **from ground truth** (SQL over the source data), so expected
  answers are exact. Metrics: routing accuracy, answer correctness / list recall,
  citation validity, refusal on out-of-scope, latency p50/p95, cost per query.
- CI: lint + unit tests always; evals run when `GROQ_API_KEY` secret exists and fail the
  build below thresholds.
- **Done when:** `python -m athleteos eval` prints a report and exits non-zero on regression.

### M6 — Ship
- Dockerfile (models pre-downloaded at build), docker-compose, README with real eval numbers,
  architecture diagram, demo instructions, deploy guide (Render / Railway / Fly / any VM).
- **Done when:** a clean clone + `.env` + `docker compose up` gives a working app.

### Stretch (after M6)
- Document ingestion (PDF rulebooks, anti-doping list) into the same hybrid index.
- Action tools with human approval (scouting-report PDF, email draft).
- Next.js frontend, Postgres, multilingual (Telugu/Hindi) questions.

## 5. Targets (checked by evals)

| Metric | Target |
|---|---|
| Routing accuracy | ≥ 0.90 |
| Answer correctness (fact questions) | ≥ 0.85 |
| List recall (list questions) | ≥ 0.90 |
| Citation validity | 1.00 (enforced in code) |
| Out-of-scope refusal | ≥ 0.80 |
| p95 latency | < 6 s |

## 6. Status (2026-12-28)

| Milestone | Status | Evidence |
|---|---|---|
| M1 Foundation & data | ✅ done | `tests/test_ingest.py` (129 / 22 / medal alignment) |
| M2 Hybrid retrieval | ✅ done | `tests/test_retrieval.py`; off-topic → no hits |
| M3 Agent | ✅ done | `tests/test_agent.py` (11 scenarios), live eval routing 1.00 |
| M4 API, UI, MCP | ✅ done | `tests/test_api.py`; UI checked in a browser; MCP checked with a real stdio client |
| M5 Guardrails, evals, observability | ✅ built; eval latency gate open | quality metrics 1.00; p95 14 s on the free tier (throttle time now tracked separately) |
| M6 Ship | ✅ deployed, waiting for the key | GitHub repo with green CI (tests + Docker build/boot); live on Render at https://athleteos-61n7.onrender.com |

Owner actions left: add `GROQ_API_KEY` in Render (Environment) and as a GitHub Actions secret (enables
the eval job); run a fresh full eval once the Groq daily quota resets and update the README numbers.
