# hipaa-qa-mvp

RAG assistant that answers questions about the HIPAA combined PDF (Parts 160, 162, 164).
Given a user question, the service retrieves the most relevant sub-paragraphs from the indexed
document and asks an LLM to produce a grounded answer together with exact quotes and
references to the original sub-paragraph / section.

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

- `postgres` — `pgvector/pgvector:pg16`, persistent volume, `pg_isready` healthcheck.
- `api` — FastAPI + uvicorn; internal only.
- `ui` — Gradio; internal only. Talks to `api` at `http://api:8000`.
- `nginx` — `nginx:1.27-alpine`; single public HTTP entry point. Routes `/api/*`
  to `api`, everything else (including WebSockets and the `/gradio_api/file=` route
  used by the embedded PDF viewer) to `ui`.
- `tunnel` — `cloudflare/cloudflared:latest`; runs `cloudflared tunnel --url http://nginx:80`
  and prints an anonymous `*.trycloudflare.com` public URL on startup. Retrieve it
  with `docker compose logs tunnel`.

Configuration lives in a single `.env` file consumed by both `docker-compose`
and `pydantic-settings` (`POSTGRES_*`, `CHAT_*`, `EMBEDDING_*`, `NGINX_PORT`, and
UI/API binding variables).

## Architecture: layers and conventions

The codebase follows the `module → pipelines → packages` pattern. The layering is **logical** (dependency direction), not
deep physical nesting:

- A **module** is a top-level directory that contains both packages and a `pipelines/`
  folder next to them. Here the single module is `algo/`.
- A **package** is a directory with at most two files: `manager.py` and `operations.py`.
  - `operations.py` — a flat file containing one or more `async def` functions. This is
    the only place where `try/except` lives; each operation wraps its body, formats a
    structured `detail` string and raises `fastapi.HTTPException` on failure.
  - `manager.py` — a thin public API that imports only from its own `operations.py` and
    composes operations into a higher-level async function. No error handling.
  - `manager.py` may be omitted for packages that are a bag of pure helpers with no
    orchestration — in that case `operations.py` is the public API of the package.
- A **pipeline** is an `async def` function named `*_performer` living in
  `algo/pipelines/`. A performer imports **only** package managers (or a package's
  `operations.py` if the package has no manager) and never calls operations across
  package boundaries directly.
- A **processor** (`processor.py` inside a package) is optional. It is added only when
  data flowing between a pipeline and a package manager needs pre- or post-processing
  that does not belong to either side. None is needed for the MVP.

Error handling rule:

- Every function in `operations.py` wraps its body in `try/except` and raises
  `HTTPException` with a `detail` message that includes the call site and the
  request `uuid`.
- `manager.py`, `*_performer.py` and `api/routers/*` never catch exceptions — they
  propagate to FastAPI's default handler.

## Repository layout

```
hipaa-qa-mvp/
├── docker/
│   ├── api.Dockerfile
│   ├── ui.Dockerfile
│   └── nginx/
│       └── nginx.conf           # reverse-proxy config for / (UI) and /api (API)
├── docker-compose.yml
├── .env.example
├── requirements.txt
├── requirements-ui.txt
├── main.py                      # FastAPI app, lifespan (asyncpg pool + pgvector codec)
│
├── api/
│   ├── routers/
│   │   ├── health.py            # GET  /api/v1/health
│   │   ├── admin.py             # POST /api/v1/admin/init-db, /admin/ingest
│   │   └── chat.py              # POST /api/v1/chat
│   └── schemas.py               # pydantic DTOs
│
├── ui/
│   └── gradio_app.py
│
├── core/
│   ├── config.py                # pydantic-settings
│   ├── db.py                    # create_pool(), pgvector codec registration
│   ├── sql/
│   │   ├── schema.sql           # DDL: extensions, tables, indexes
│   │   └── queries/             # *.sql files consumed by operations
│   └── prompts/
│       └── qa_system.yaml       # system prompt for the QA pipeline
│
└── algo/
    ├── pdf_parser/              # manager.py + operations.py
    ├── chunker/                 # manager.py + operations.py
    ├── embedder/                # manager.py + operations.py
    ├── indexer/                 # manager.py + operations.py (schema init + TRUNCATE/INSERT of chunks)
    ├── retriever/               # manager.py + operations.py (embed / vector / lexical / fuse / expand)
    ├── prompt_builder/          # manager.py + operations.py (format context, build messages)
    ├── llm_engine/              # manager.py + operations.py (client, chat completion, structured parse)
    ├── citation_formatter/      # manager.py + operations.py (resolve paths, render citations)
    └── pipelines/
        ├── init_db_performer.py
        ├── ingest_performer.py
        └── answer_performer.py
```

## Data model

Single table, fully denormalized — the service ingests exactly one document, so
there is no need for document / section tables or chat-history persistence.

- `chunks(id, ord unique, section_code, section_title, path, page, text, embedding vector(N), tsv tsvector)`
  where `N` is the embedding dimension of the configured model (`EMBEDDING_DIM` in `.env`).

Indexes:

- `hnsw` on `chunks.embedding` with `vector_cosine_ops` — semantic search.
- `gin` on `chunks.tsv` — lexical search via `websearch_to_tsquery`.
- btree on `chunks.path` — anti-hallucination lookup for inline citations.
- btree on `chunks.section_code` — pulling the full text of a §section.

`path` stores the full hierarchical address of a sub-paragraph, for example
`164.502(a)(1)(iii)`, which is the value cited back to the user. `ord` is a
document-wide sequence number, so neighbour expansion is a simple
`WHERE ord BETWEEN $1 - 1 AND $1 + 1`.

Chat requests carry a `session_id` as an opaque client-side handle; the server
does not persist chat history.

## Pipelines

### `init_db_performer(pool)`

Runs `core/sql/schema.sql` once. Idempotent (`CREATE ... IF NOT EXISTS`).

### `ingest_performer(pool, pdf_path)`

1. `pdf_parser.manager.extract_hierarchy(pdf_path)` — PyMuPDF extracts text blocks per
   page, drops table and image regions, then regex-based detection assigns every block
   to the correct level of `Part → Subpart → § Section → (a) → (1) → (i)`.
2. `chunker.manager.build_chunks(sections)` — one chunk per sub-paragraph; too-small
   neighbours inside the same section are merged; too-large ones are split by
   sentences with a small overlap. Every chunk keeps its full `path`, `page`,
   `section_code`, `section_title` and a document-wide `ord`.
3. `embedder.manager.embed_chunks(chunks)` — batched calls to the embedding model.
4. `indexer.manager.replace_chunks(pool, chunks)` — `TRUNCATE chunks` followed by a
   single `INSERT` of the new batch, making the pipeline idempotent.

### `answer_performer(pool, session_id, message)`

1. `retriever.manager.retrieve(pool, message)`:
   - embed the query,
   - run vector search (cosine, top-K) and lexical search (`websearch_to_tsquery`) in
     parallel,
   - fuse the two result lists with Reciprocal Rank Fusion,
   - expand each top hit with its neighbour sub-paragraphs inside the same section —
     critical for "quote the full text of §..." requests.
2. `prompt_builder.manager.build(message, chunks)` — composes the messages. The system
   prompt instructs the model to answer strictly from the provided context, to quote
   the source verbatim when the user asks for exact text, and to embed each citation
   inline in the answer using the canonical `§<section>(<para>)(<sub>)` form.
3. `llm_engine.manager.complete(messages)` — chat completion with a JSON-schema
   response format (for example `{"answer": "..."}`). The inline citations are
   produced by the model inside the `answer` string, guided by the prompt; the JSON
   wrapper is kept only to get a deterministic, machine-parseable envelope.
4. `citation_formatter.manager.verify(pool, answer)` — extracts every §-citation
   from the `answer` text with a regex, checks each one against `chunks.path` and
   drops or flags citations that do not exist (anti-hallucination guard). Returns
   the cleaned answer text.
5. Return the DTO. The `session_id` is echoed back to the client unchanged; no
   chat history is stored.

## HTTP API (v1)

```
GET  /api/v1/health                 -> {"status": "ok", "db": "ok"}

POST /api/v1/admin/init-db          body: {}
                                    -> {"applied": true}

POST /api/v1/admin/ingest           body: {"pdf_path": "/data/hipaa-combined.pdf"}
                                    -> {"chunks": M}

POST /api/v1/chat                   body: {"session_id": "uuid?", "message": "..."}
                                    -> {"session_id": "uuid", "answer": "..."}

                                    Citations are embedded directly in `answer`
                                    using the canonical §<section>(<para>)(<sub>)
                                    form, for example §164.502(a)(1)(iii).
```

The PDF is mounted into the `api` container as a read-only volume at
`/data/hipaa-combined.pdf`, so ingestion is triggered by a single `curl` call after
`docker compose up`.

## Running (to be added as implementation lands)

1. `cp .env.example .env` and fill in `CHAT_API_KEY` and `EMBEDDING_API_KEY`.
2. `docker compose up -d --build`.
3. `curl -X POST http://localhost/api/v1/admin/init-db`.
4. `curl -X POST http://localhost/api/v1/admin/ingest -H 'content-type: application/json' -d '{"pdf_path":"/data/hipaa-combined.pdf"}'`.
5. Open `http://localhost/` for the Gradio chat UI (served through NGINX).
6. `docker compose logs tunnel | grep trycloudflare` — copy the printed
   `https://<random>.trycloudflare.com` URL to share the app publicly over HTTPS.

## Roadmap (implementation order)

1. Skeleton: `docker-compose.yml`, Dockerfiles, `.env.example`, `requirements*.txt`,
   `core/config.py`, `core/db.py`, `main.py` with `/api/v1/health`.
2. `core/sql/schema.sql` + `indexer` package + `init_db_performer` + `POST /admin/init-db`.
3. `pdf_parser` + `chunker` on the real PDF.
4. `embedder` + `indexer.replace_chunks` + `ingest_performer` + `POST /admin/ingest`.
5. `retriever` (vector + lexical + RRF + neighbour expansion) with raw SQL.
6. `prompt_builder` + `llm_engine` + `citation_formatter` + `answer_performer` +
   `POST /api/v1/chat`.
7. Gradio `ChatInterface` wired to `POST /api/v1/chat`.
