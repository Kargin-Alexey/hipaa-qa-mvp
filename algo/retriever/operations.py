"""Retriever operations.

Provides vector and full-text search over the `chunks` table, result fusion
via Reciprocal Rank Fusion, and neighbour expansion by `ord`.
All SQL lives in `core/sql/queries/`.
"""

from pathlib import Path

import asyncpg
from openai import AsyncOpenAI
from pgvector.asyncpg import HalfVector

from algo.types import Filters, Hit


def load_sql(path: Path) -> str:
    """Read a SQL query file from disk."""
    return path.read_text(encoding="utf-8")


async def embed_queries(
    client: AsyncOpenAI,
    model: str,
    texts: list[str],
) -> list[list[float]]:
    """Embed several query strings in a single API call."""
    if not texts:
        return []
    try:
        resp = await client.embeddings.create(model=model, input=texts)
        return [item.embedding for item in resp.data]
    except Exception as exc:
        raise RuntimeError(
            f"[retriever.embed_queries model={model} n={len(texts)}] {exc}"
        ) from exc


def row_to_hit(row: asyncpg.Record) -> Hit:
    """Build a `Hit` from a search-query row (missing `score` defaults to 0)."""
    return Hit(
        id=row["id"],
        ord=row["ord"],
        section_code=row["section_code"],
        section_title=row["section_title"] or "",
        path=row["path"],
        page=row["page"] or 0,
        text=row["text"],
        score=float(row["score"]) if "score" in row.keys() else 0.0,
    )


async def vector_search(
    pool: asyncpg.Pool,
    sql_path: Path,
    qvec: list[float],
    filters: Filters,
    limit: int,
) -> list[Hit]:
    """Run pgvector KNN search with optional part/section_code filters."""
    sql = load_sql(sql_path)
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                sql, HalfVector(qvec), filters.part, filters.section_code, limit
            )
    except Exception as exc:
        raise RuntimeError(f"[retriever.vector_search limit={limit}] {exc}") from exc
    return [row_to_hit(r) for r in rows]


async def fts_search(
    pool: asyncpg.Pool,
    sql_path: Path,
    query: str,
    filters: Filters,
    limit: int,
) -> list[Hit]:
    """Run Postgres full-text search with optional part/section_code filters."""
    sql = load_sql(sql_path)
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                sql, query, filters.part, filters.section_code, limit
            )
    except Exception as exc:
        raise RuntimeError(
            f"[retriever.fts_search q={query!r} limit={limit}] {exc}"
        ) from exc
    return [row_to_hit(r) for r in rows]


async def fetch_by_ord(
    pool: asyncpg.Pool,
    sql_path: Path,
    ords: list[int],
) -> list[Hit]:
    """Fetch chunks by their `ord` values (used for neighbour expansion)."""
    if not ords:
        return []
    sql = load_sql(sql_path)
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(sql, ords)
    except Exception as exc:
        raise RuntimeError(f"[retriever.fetch_by_ord n={len(ords)}] {exc}") from exc
    return [
        Hit(
            id=r["id"],
            ord=r["ord"],
            section_code=r["section_code"],
            section_title=r["section_title"] or "",
            path=r["path"],
            page=r["page"] or 0,
            text=r["text"],
            score=0.0,
        )
        for r in rows
    ]


def rrf_fuse(ranked_lists: list[list[Hit]], k: int, top_n: int) -> list[Hit]:
    """Merge ranked lists via Reciprocal Rank Fusion.

    For each chunk id, sum `1/(k + rank)` across lists it appears in. `k`
    dampens the contribution of head positions — typical values are 40-60.
    Returns `top_n` hits sorted by fused score desc.
    """
    scores: dict[int, float] = {}
    best_hit: dict[int, Hit] = {}
    for ranked in ranked_lists:
        for rank, hit in enumerate(ranked):
            # `rank + 1` because `enumerate` is 0-based but RRF expects 1-based ranks.
            scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (k + rank + 1)
            # Keep the first-seen Hit for metadata; score below will be overwritten.
            best_hit.setdefault(hit.id, hit)
    merged: list[Hit] = []
    for hit_id, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        hit = best_hit[hit_id]
        merged.append(
            Hit(
                id=hit.id, ord=hit.ord, section_code=hit.section_code,
                section_title=hit.section_title, path=hit.path, page=hit.page,
                text=hit.text, score=score,
            )
        )
    return merged[:top_n]


def apply_subpart_filter(
    hits: list[Hit],
    subpart: str | None,
    section_to_subpart: dict[str, str],
) -> list[Hit]:
    """Keep only hits whose section_code maps to `subpart`; no-op if `subpart` is None."""
    if not subpart or not section_to_subpart:
        return hits
    return [h for h in hits if section_to_subpart.get(h.section_code) == subpart]


def neighbor_ords(hits: list[Hit], radius: int) -> list[int]:
    """Build a deduplicated list of ord values (hits plus ±radius neighbours)."""
    seen: set[int] = set()
    for hit in hits:
        for offset in range(-radius, radius + 1):
            value = hit.ord + offset
            if value >= 0:
                seen.add(value)
    return sorted(seen)


def merge_with_neighbors(hits: list[Hit], neighbours: list[Hit]) -> list[Hit]:
    """Union `hits` and their fetched neighbours, preserving scores, sorted by `ord`.

    Original hits keep their RRF score; pure neighbours keep their zero score
    (set by `fetch_by_ord`). The second loop overwrites any neighbour row
    whose ord collides with an original hit, so scores are never lost.
    """
    by_ord: dict[int, Hit] = {n.ord: n for n in neighbours}
    for hit in hits:
        by_ord[hit.ord] = hit
    return sorted(by_ord.values(), key=lambda h: h.ord)
