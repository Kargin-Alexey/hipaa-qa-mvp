"""`ingest` pipeline: parse PDF → dump ontology → chunk → embed → index →
rebuild RAG context. DESTRUCTIVE: replaces the `chunks` table.
"""

from pathlib import Path

import asyncpg

from algo.chunker import manager as chunker_manager
from algo.embedder import manager as embedder_manager
from algo.indexer import manager as indexer_manager
from algo.ontology_writer import manager as ontology_manager
from algo.pdf_parser import manager as parser_manager
from algo.rag_context import manager as rag_context_manager


async def perform_ingest(
    pdf_path: Path,
    pool: asyncpg.Pool,
    ontologies_dir: Path,
    max_chunk_tokens: int,
    tiktoken_encoding: str,
    embedding_api_key: str,
    embedding_base_url: str,
    embedding_model: str,
    embedding_batch_size: int,
    truncate_chunks_sql_path: Path,
    insert_chunks_sql_path: Path,
) -> tuple[int, list[str], str, dict[str, str]]:
    """Run the full ingest and return state needed by `/chat`.

    RAG context is rebuilt from the ontology files written earlier in
    the same call, so the order of steps below matters.
    """
    # 1. Single PDF pass → three views
    toc_entries, chapters, sections = await parser_manager.parse_document(str(pdf_path))

    # 2. Dump TOC JSON — on-disk source of truth for the RAG context
    toc_files = await ontology_manager.write_ontologies(
        ontologies_dir, toc_entries, chapters,
    )

    # 3. Token-bounded chunks
    chunks = await chunker_manager.build_chunks(
        sections,
        max_chunk_tokens=max_chunk_tokens,
        encoding_name=tiktoken_encoding,
    )
    # 4. Embed in batches via the OpenAI-compatible endpoint
    chunks = await embedder_manager.embed_chunks(
        chunks,
        api_key=embedding_api_key,
        base_url=embedding_base_url,
        model=embedding_model,
        batch_size=embedding_batch_size,
    )
    # 5. Atomic TRUNCATE + INSERT of the whole corpus
    written = await indexer_manager.replace_chunks(
        pool, chunks, truncate_chunks_sql_path, insert_chunks_sql_path,
    )

    # 6. Rebuild in-memory RAG lookups from the files written in step 2
    document_map, section_to_subpart = await rag_context_manager.build_rag_context(
        ontologies_dir
    )
    return written, toc_files, document_map, section_to_subpart
