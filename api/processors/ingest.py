"""Transport-layer processor for /admin/ingest: validate input, run pipeline, refresh app_state."""

from pathlib import Path

import asyncpg
from fastapi import HTTPException
from starlette.datastructures import State

from algo.pipelines.ingest_performer import perform_ingest
from api.schemas import IngestRequest, IngestResponse
from core.config import Settings


async def run(
    payload: IngestRequest,
    settings: Settings,
    pool: asyncpg.Pool,
    app_state: State,
) -> IngestResponse:
    pdf_path = Path(payload.pdf_path)
    if not pdf_path.is_file():
        raise HTTPException(
            status_code=400,
            detail=f"pdf_path is not a file: {payload.pdf_path}",
        )

    try:
        written_chunks, toc_files, document_map, section_to_subpart = await perform_ingest(
            pdf_path=pdf_path,
            pool=pool,
            ontologies_dir=settings.ontologies_dir,
            max_chunk_tokens=settings.max_chunk_tokens,
            tiktoken_encoding=settings.tiktoken_encoding,
            embedding_api_key=settings.embedding_api_key,
            embedding_base_url=settings.embedding_base_url,
            embedding_model=settings.embedding_model,
            embedding_batch_size=settings.embedding_batch_size,
            truncate_chunks_sql_path=settings.truncate_chunks_sql_path,
            insert_chunks_sql_path=settings.insert_chunks_sql_path,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    app_state.document_map = document_map
    app_state.section_to_subpart = section_to_subpart

    return IngestResponse(chunks=written_chunks, toc_files=toc_files)
