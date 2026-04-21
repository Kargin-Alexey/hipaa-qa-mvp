"""Public retriever API."""

from dataclasses import dataclass
from pathlib import Path

import asyncpg
from openai import AsyncOpenAI

from algo.retriever import operations
from algo.types import Filters, Hit, RetrievalConfig, SearchPlan


@dataclass
class RetrieverSqlPaths:
    vector_search: Path
    fts_search: Path
    chunks_by_ord: Path


async def run_searches(
    pool: asyncpg.Pool,
    sql_paths: RetrieverSqlPaths,
    filters: Filters,
    embed_queries: list[str],
    fts_queries: list[str],
    embed_client: AsyncOpenAI,
    embed_model: str,
    cfg: RetrievalConfig,
) -> list[Hit]:
    """
    Embed the textual queries, run vector + FTS searches for each query,
    and merge the ranked lists via Reciprocal Rank Fusion.
    """
    qvecs = await operations.embed_queries(
        client=embed_client, model=embed_model, texts=embed_queries
    )

    ranked_lists: list[list[Hit]] = []
    for qvec in qvecs:
        hits = await operations.vector_search(
            pool=pool,
            sql_path=sql_paths.vector_search,
            qvec=qvec,
            filters=filters,
            limit=cfg.top_k_vec,
        )
        ranked_lists.append(hits)

    for query in fts_queries:
        if not query.strip():
            continue
        hits = await operations.fts_search(
            pool=pool,
            sql_path=sql_paths.fts_search,
            query=query,
            filters=filters,
            limit=cfg.top_k_fts,
        )
        ranked_lists.append(hits)

    return operations.rrf_fuse(
        ranked_lists=ranked_lists, k=cfg.rrf_k, top_n=cfg.top_k_final
    )


async def retrieve(
    pool: asyncpg.Pool,
    plan: SearchPlan,
    sql_paths: RetrieverSqlPaths,
    embed_client: AsyncOpenAI,
    embed_model: str,
    cfg: RetrievalConfig,
    section_to_subpart: dict[str, str],
) -> list[Hit]:
    """
    End-to-end retrieval for a single user turn.

    Flow:
      1. Run hybrid search (vector + FTS) under the planner's filters.
      2. Apply subpart post-filter (derived from the ontology).
      3. Fallback once with relaxed filters if the result is empty.
      4. Expand with neighbour chunks (±radius by ord) and sort by ord ASC.
    """
    filters = Filters(
        part=plan.part, subpart=plan.subpart, section_code=plan.section_code
    )
    fused = await run_searches(
        pool=pool,
        sql_paths=sql_paths,
        filters=filters,
        embed_queries=plan.embed_queries,
        fts_queries=plan.fts_queries,
        embed_client=embed_client,
        embed_model=embed_model,
        cfg=cfg,
    )
    filtered = operations.apply_subpart_filter(
        hits=fused, subpart=plan.subpart, section_to_subpart=section_to_subpart
    )

    if not filtered and (filters.part or filters.section_code or plan.subpart):
        relaxed = await run_searches(
            pool=pool,
            sql_paths=sql_paths,
            filters=Filters(),
            embed_queries=plan.embed_queries,
            fts_queries=plan.fts_queries,
            embed_client=embed_client,
            embed_model=embed_model,
            cfg=cfg,
        )
        filtered = relaxed

    ords = operations.neighbor_ords(hits=filtered, radius=cfg.neighbor_radius)
    neighbours = await operations.fetch_by_ord(
        pool=pool, sql_path=sql_paths.chunks_by_ord, ords=ords
    )
    return operations.merge_with_neighbors(hits=filtered, neighbours=neighbours)
