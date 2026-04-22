# hipaa-qa-mvp

RAG assistant that answers questions about the HIPAA combined PDF (Parts 160, 162, 164).
Given a user question, the service retrieves the most relevant sub-paragraphs from the indexed
document and asks an LLM to produce a grounded answer together with exact quotes and
references to the original sub-paragraph / section.

## Design principles

Three rules frame this repo.

1. **Layering.** Fixed dependency direction
   `router → processor → pipeline → package manager → operations`, with an
   optional per-package `processor` for pre/post-processing between a pipeline
   and a manager. Error handling is confined to `operations.py`; every layer
   above only propagates. See *Architecture: layers and conventions* below for
   the full rules.
2. **Scalability through composition.** Follows directly from (1): adding a
   capability — another retrieval channel, a reranker, an extra LLM hop —
   means dropping in a new package (`manager.py` + `operations.py`) and wiring
   it into a performer. No upper layer needs to change, because no upper layer
   knows about operations.
3. **Any model, any provider via the OpenAI SDK + uniform JSON output.** All
   LLM and embedding calls go through `openai.AsyncOpenAI` with a configurable
   `base_url` + `api_key`, and every chat call uses the same contract:
   `response_format={"type": "json_object"}` with the shape declared at the
   end of each prompt. No tool-calling, no function-calling, no
   provider-specific structured-output dialects — the only thing a backend
   needs to support is chat-completions with JSON mode.

## Stack

| Layer            | Technology                                                   |
| ---------------- | ------------------------------------------------------------ |
| LLM              | OpenRouter (chat + embedding models, configurable via env)   |
| Database         | PostgreSQL 16 with the `pgvector` extension                  |
| Backend          | Async FastAPI on uvicorn                                     |
| Database driver  | `asyncpg` + raw SQL files in `core/sql/queries/`             |
| PDF parsing      | PyMuPDF (`fitz`) — tables and images are explicitly skipped  |
| Frontend         | Gradio `ChatInterface`, HTTP client to the backend           |
| Reverse proxy    | NGINX — single HTTP entry point in front of the UI and API   |
| Public access    | `cloudflared` Trycloudflare tunnel                           |
| Orchestration    | Docker Compose (`postgres`, `api`, `ui`, `nginx`, `tunnel`)  |

## Services

Five containers on a single internal Docker network. Only `nginx` (port 80) and
`tunnel` (outbound only) touch anything outside the compose network:

```
User ──► cloudflared tunnel ──► nginx ─┬─► ui  (Gradio)  ──► api (FastAPI)
                                       └─► api (FastAPI) ──► postgres
                                                         └─► LLM Cloud API
```

Runtime configuration is a single `.env` file consumed by both `docker-compose`
and `pydantic-settings` — see `.env.example` for the full set of variables.

## Architecture: layers and conventions

Dependency direction is fixed:

    api/routers  →  api/processors  →  algo/pipelines  →  algo/<pkg>/manager  →  algo/<pkg>/operations

- **Router** (`api/routers/*.py`) — FastAPI endpoint; validates the payload
  DTO and hands off to a processor.
- **Processor** (`api/processors/*.py`) — adapts transport to the pipeline:
  builds inputs from `app.state` + settings, calls the performer, translates
  domain `RuntimeError` into `HTTPException`.
- **Pipeline** (`algo/pipelines/*_performer.py`) — `async def *_performer`
  that orchestrates package managers end-to-end. Imports only managers;
  never reaches into `operations.py` across package boundaries.
- **Package** (`algo/<name>/`) — unit of domain work. At most `manager.py`
  over `operations.py`, plus an optional `processor.py` when data flowing
  between a pipeline and a manager needs pre/post-processing that belongs
  to neither side.
  - `operations.py` — flat `async def` functions. **The only layer that does
    `try/except`.** Each op wraps its body and raises `RuntimeError` with a
    structured `Location - <module>. ... Error - <exc>.` message.
  - `manager.py` — thin public API over `operations.py`. No error handling.
    Omitted when the package is a bag of pure helpers.

Errors propagate upward unchanged through managers, performers and routers;
the processor is the single place that maps `RuntimeError` → `HTTPException`.

## Repository layout

```
hipaa-qa-mvp/
├── docker/                          # Dockerfiles + nginx.conf
├── docker-compose.yml
├── .env.example
├── requirements.txt, requirements-ui.txt
├── main.py                          # FastAPI app; lifespan wires asyncpg pool,
│                                    # pgvector codec, AsyncOpenAI clients,
│                                    # prompt YAMLs, document_map (rag_context)
│
├── api/
│   ├── routers/                     # /api/v1/{health, chat, admin/{init-db, ingest}}
│   ├── processors/                  # transport ↔ pipeline glue; RuntimeError → HTTPException
│   └── schemas.py                   # pydantic DTOs
│
├── ui/
│   └── gradio_app.py                # Gradio ChatInterface → POST /api/v1/chat
│
├── core/
│   ├── config.py                    # pydantic-settings
│   ├── db.py                        # create_pool(), pgvector codec registration
│   └── sql/
│       ├── schema.sql               # DDL: extensions, tables, indexes
│       └── queries/                 # vector_search / fts_search / chunks_by_ord / insert_chunks / truncate_chunks
│
└── algo/
    ├── types.py                     # shared dataclasses (SearchPlan, Hit, RetrievalConfig, …)
    ├── pdf_parser/                  # PyMuPDF → hierarchical Part/Subpart/§/(a)/(1)/(i) blocks
    ├── chunker/                     # one chunk per sub-paragraph, with path/page/ord
    ├── embedder/                    # batched OpenAI-SDK embedding calls
    ├── indexer/                     # TRUNCATE + bulk INSERT of chunks (idempotent)
    ├── ontology_writer/             # writes toc_overall.json / toc_<part>.json for the UI
    ├── retriever/                   # vector + FTS + RRF + neighbour expansion + subpart filter
    ├── query_planner/               # validate LLM plan JSON → SearchPlan
    ├── rag_context/                 # loads document_map + section→subpart map at startup
    ├── prompt_manager/              # load YAML templates, fill vars, pick per-prompt LLM_DATA
    │   └── storage/chat/            # query_planner.yaml, chat_answer.yaml
    ├── prompt_parser/               # parse JSON LLM output, extract declared fields
    ├── passage_scanner/             # extract enumeration markers from retrieved text
    ├── llm_engine/                  # AsyncOpenAI chat.completions with JSON mode
    └── pipelines/
        ├── chat_performer.py        # plan → retrieve → answer
        └── ingest_performer.py      # parse → chunk → embed → index
```

## Data model

For the MVP everything lives in a single denormalized `chunks` table — enough
for one-document ingestion and readable end-to-end. For a real system the
schema has to be derived from the shape and format of the source files and
from the back-end flows that consume them (multi-document, per-tenant,
versioning, chat history, etc.).

DB access is intentionally simple: plain `asyncpg` + hand-written SQL files
in `core/sql/queries/`, no ORM. Queries stay readable and reviewable.

## HTTP API (v1)

All endpoints live under `/api/v1`. Request/response shapes are defined by
pydantic DTOs in `api/schemas.py`; what follows is an operational summary.

### `GET /api/v1/health`

Liveness + database reachability probe. Acquires a connection from the pool
and runs `SELECT 1`.

- **200** — `{"status": "ok", "db": "ok"}`.
- **503** — database unreachable (pool acquisition or `SELECT 1` failed).

### `POST /api/v1/admin/init-db`

Applies `core/sql/schema.sql` to Postgres. Non-destructive and idempotent
(`CREATE ... IF NOT EXISTS`), safe to call repeatedly.

- **Request:** `{}`.
- **Response:** `{"applied": true}`.
- **Not a migration.** If the schema file changes after the first apply (new
  columns, different `EMBEDDING_DIM`, altered indexes), the changes are
  silently skipped — the table has to be dropped or migrated by hand.

### `POST /api/v1/admin/ingest`

Ingests one HIPAA PDF end-to-end. **Destructive** — replaces the corpus.

- **Request:** `{"pdf_path": "/data/hipaa-combined.pdf"}` — path is resolved
  inside the `api` container's filesystem, not the client's. The PDF is
  mounted into the container as a read-only volume at `/data/`.
- **Response:** `{"chunks": <N>, "toc_files": ["toc_overall.json", ...]}`.
- **Flow:** parse PDF → write TOC ontology JSON files into `ONTOLOGIES_DIR`
  → chunk sections → embed chunks → `TRUNCATE chunks` + bulk `INSERT` the
  new batch. On success the in-memory `document_map` and section→subpart
  map are rebuilt, so `/chat` picks up the new corpus without a restart.
- **Prerequisite:** `/admin/init-db` must have been applied first.

### `POST /api/v1/chat`

Main RAG endpoint: one user turn → grounded answer with citations.

- **Request:**
  ```json
  {
    "session_id": "optional-uuid",
    "messages": [
      {"role": "user" | "assistant" | "system", "content": "..."}
    ]
  }
  ```
  `messages` carries the full conversation so far. The **last** message must
  be `role=user` with non-empty content (otherwise **400**). `session_id` is
  an opaque client-side handle, generated server-side if absent; the server
  does **not** persist chat history — history is reconstructed from the
  `messages` array on every call.
- **Response:**
  ```json
  {
    "session_id": "uuid",
    "answer": "markdown-friendly text with inline (§ NNN.NNN, p. N) citations",
    "citations": [
      {"section_code": "164.502", "section_title": "...", "page": 42}
    ]
  }
  ```
  Inline citations live inside `answer` in the canonical
  `(§ NNN.NNN, p. N)` form and are produced by the LLM. `citations` is a
  deduplicated list of the retrieval hits that actually backed the answer
  (one entry per distinct `section_code`), exposed for client-side features
  like a source sidebar or a PDF-page jump — **optional to consume**: the
  `answer` string is self-contained and a minimal client can ignore
  `citations` entirely.

## Running (to be added as implementation lands)

1. `cp .env.example .env` and fill in `CHAT_API_KEY` and `EMBEDDING_API_KEY`.
2. `docker compose up -d --build`.
3. `curl -X POST http://localhost/api/v1/admin/init-db`.
4. `curl -X POST http://localhost/api/v1/admin/ingest -H 'content-type: application/json' -d '{"pdf_path":"/data/hipaa-combined.pdf"}'`.
5. Open `http://localhost/` for the Gradio chat UI (served through NGINX).
6. `docker compose logs tunnel | grep trycloudflare` — copy the printed
   `https://<random>.trycloudflare.com` URL to share the app publicly over HTTPS.

## Roadmap

Possible directions for the next iterations. Each item is a self-contained
slice and can be picked up independently.

- **Reliability hardening.** Error handling today is intentionally basic —
  every `operations.py` wraps into a generic `RuntimeError`. Next step is a
  richer domain exception hierarchy (retryable vs terminal, rate-limit vs
  bad input vs upstream outage), targeted fallbacks on flaky links
  (LLM / embedder / vector search), and a circuit breaker around the LLM
  provider. Paired with a proper test suite: unit tests on pure helpers
  and async contract tests with stubbed `AsyncOpenAI` / `asyncpg`.
- **Multi-document / upload flow.** Today the corpus is exactly one
  hard-mounted PDF. Next step: first-class file upload, multi-document
  ingestion, per-document metadata and scoping. A substantial rework of
  the retrieval side (schema, filters, per-document TOC, possibly
  per-tenant), but by design it **should not touch the answer-generation
  side**.
- **Observability.** Two complementary layers:
  - *Tracing* of LLM/embedding calls and pipeline stages via Langfuse or
    MLflow — per-stage latency, token usage, prompt/response diffs,
    retrieval stats over time. Lands in `llm_engine` and `retriever`.
  - *Error & log shipping* to a monitoring system (Sentry or similar):
    structured logs from the pipeline, wrapped `RuntimeError`s captured
    with context (prompt name, plan, retrieval stats), alerting on
    spikes and upstream outages.
- **Prompt versioning.** Move prompts out of plain YAML in the repo into
  stored versions with metadata (author, created_at, active/archived,
  eval score). Pairs with observability —
  every trace references the prompt version that produced it.
- **System evaluation.** A reproducible quality harness in-repo: a curated
  benchmark with reference answers, automatic scoring (retrieval
  recall/precision @k, grounding, completeness, citation accuracy) and a
  regression gate so prompt/retrieval changes land on evidence rather than
  inspection.
