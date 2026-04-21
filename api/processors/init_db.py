"""Transport-layer processor for /admin/init-db: launch manager, translate errors to HTTP."""

import asyncpg
from fastapi import HTTPException

from algo.indexer import manager as indexer_manager
from api.schemas import InitDbResponse
from core.config import Settings


async def run(settings: Settings, pool: asyncpg.Pool) -> InitDbResponse:
    try:
        await indexer_manager.init_schema(
            pool, settings.schema_sql_path, settings.embedding_dim
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return InitDbResponse(applied=True)
