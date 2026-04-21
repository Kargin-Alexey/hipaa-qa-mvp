"""asyncpg pool lifecycle and pgvector codec registration"""

import asyncpg
from pgvector.asyncpg import register_vector

from core.config import Settings


VECTOR_TYPE_EXISTS_SQL = "SELECT 1 FROM pg_type WHERE typname = 'vector'"


async def init_pool_connection(conn: asyncpg.Connection) -> None:
    row = await conn.fetchrow(VECTOR_TYPE_EXISTS_SQL)
    if row is not None:
        await register_vector(conn)


async def create_pool(settings: Settings) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        dsn=settings.postgres_dsn,
        min_size=settings.pool_min_size,
        max_size=settings.pool_max_size,
        init=init_pool_connection,
    )
