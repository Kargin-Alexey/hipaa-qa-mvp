"""Public indexer API."""

from pathlib import Path

import asyncpg

from algo.indexer import operations
from algo.types import Chunk


async def init_schema(pool: asyncpg.Pool, schema_sql_path: Path, embedding_dim: int) -> None:
    """Apply `schema.sql` (idempotent via `IF NOT EXISTS`; not a migrator)."""
    await operations.init_schema(pool, schema_sql_path, embedding_dim)


async def replace_chunks(
    pool: asyncpg.Pool,
    chunks: list[Chunk],
    truncate_sql_path: Path,
    insert_sql_path: Path,
) -> int:
    """Atomically replace the `chunks` table (TRUNCATE + batch INSERT).

    Returns:
        Number of inserted rows.
    """
    return await operations.replace_chunks(pool, chunks, truncate_sql_path, insert_sql_path)
