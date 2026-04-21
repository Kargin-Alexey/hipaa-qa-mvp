"""Admin endpoints for DB bootstrap and document ingestion."""

from fastapi import APIRouter, Request

from api.processors import ingest as ingest_processor
from api.processors import init_db as init_db_processor
from api.schemas import IngestRequest, IngestResponse, InitDbResponse


router = APIRouter(prefix="/api/v1/admin", tags=["admin"])


@router.post("/init-db", response_model=InitDbResponse)
async def init_db(request: Request) -> InitDbResponse:
    """Apply schema.sql to Postgres (CREATE ... IF NOT EXISTS).
    Non-destructive: existing data in `chunks` is preserved, repeated calls
    are safe. BUT this is not a migration: if the schema in the file changes
    after the first apply (new columns, different `EMBEDDING_DIM`, modified
    indexes), those changes will be silently skipped — the table has to be
    dropped or migrated manually.
    """
    return await init_db_processor.run(
        settings=request.app.state.settings,
        pool=request.app.state.pool,
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest(payload: IngestRequest, request: Request) -> IngestResponse:
    """Ingest a single HIPAA PDF end-to-end. DESTRUCTIVE: replaces the corpus.
    Pipeline: parse PDF -> write ontology JSON files (toc_overall.json,
    toc_<part>.json) to `ontologies_dir` -> chunk sections -> embed chunks ->
    TRUNCATE `chunks` and insert the new ones. After a successful run the
    in-memory `document_map` and `section_to_subpart` are rebuilt so /chat
    picks up the new corpus without a restart.
    `pdf_path` is resolved inside the api container's filesystem, not the
    client's. Requires /admin/init-db to have been applied.
    """
    return await ingest_processor.run(
        payload=payload,
        settings=request.app.state.settings,
        pool=request.app.state.pool,
        app_state=request.app.state,
    )
