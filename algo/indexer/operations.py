"""Indexer operations.

Responsible for schema bootstrap and chunk replacement. All SQL text
lives in `core/sql/**` and is loaded lazily.
"""

from pathlib import Path

import asyncpg
from pgvector.asyncpg import HalfVector, register_vector

from algo.types import Chunk


def load_sql(path: Path) -> str:
    return path.read_text(encoding="utf-8")


async def ensure_vector_codec(conn: asyncpg.Connection) -> None:
    """Register the `pgvector`/`halfvec` codecs on `conn`.

    asyncpg caches codecs per-connection, so this must be called on every
    connection acquired from the pool before binding `HalfVector` values.
    """
    await register_vector(conn)


async def init_schema(
    pool: asyncpg.Pool,
    schema_sql_path: Path,
    embedding_dim: int,
) -> None:
    """Apply the schema file, substituting the embedding dimension placeholder.

    The whole file is executed on a single connection so `CREATE EXTENSION
    vector` is visible to the subsequent `CREATE TABLE ... vector(N)`.
    """
    if not schema_sql_path.is_file():
        raise RuntimeError(
            f"[indexer.init_schema] schema.sql is missing: {schema_sql_path}"
        )
    try:
        sql = load_sql(schema_sql_path).replace("__EMBEDDING_DIM__", str(embedding_dim))
        async with pool.acquire() as conn:
            await conn.execute(sql)
    except Exception as exc:
        raise RuntimeError(
            f"[indexer.init_schema dim={embedding_dim}] {exc}"
        ) from exc


async def replace_chunks(
    pool: asyncpg.Pool,
    chunks: list[Chunk],
    truncate_sql_path: Path,
    insert_sql_path: Path,
) -> int:
    """Atomically replace the contents of the `chunks` table.

    Runs `TRUNCATE` and the batch `INSERT` inside a single transaction so
    partial failures roll back.
    """
    try:
        truncate_sql = load_sql(truncate_sql_path)
        insert_sql = load_sql(insert_sql_path)
        # Materialize rows before opening the transaction so a bad chunk fails
        # outside the TX and the previous corpus stays intact.
        rows = [
            (
                c.ord, c.section_code, c.section_title, c.path, c.page, c.text,
                HalfVector(c.embedding),
            )
            for c in chunks
        ]
        async with pool.acquire() as conn:
            await ensure_vector_codec(conn)
            async with conn.transaction():
                await conn.execute(truncate_sql)
                # `executemany` sends one prepared statement with a parameter
                # batch — faster than N round-trips and still one TX.
                if rows:
                    await conn.executemany(insert_sql, rows)
        return len(rows)
    except Exception as exc:
        raise RuntimeError(
            f"[indexer.replace_chunks n={len(chunks)}] {exc}"
        ) from exc
