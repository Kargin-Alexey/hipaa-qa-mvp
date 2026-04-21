"""FastAPI entry point for the HIPAA QA backend."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from openai import AsyncOpenAI

from algo.prompt_manager.operations import load_prompts_from_disk
from algo.rag_context import manager as rag_context_manager
from algo.retriever.manager import RetrieverSqlPaths
from api.routers import admin as admin_router
from api.routers import chat as chat_router
from api.routers import health as health_router
from core.config import get_settings
from core.db import create_pool


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings

    app.state.pool = await create_pool(settings)
    app.state.prompts = load_prompts_from_disk(settings.prompts_storage_dir)
    app.state.retriever_sql_paths = RetrieverSqlPaths(
        vector_search=settings.vector_search_sql_path,
        fts_search=settings.fts_search_sql_path,
        chunks_by_ord=settings.chunks_by_ord_sql_path,
    )

    if settings.toc_overall_path.is_file():
        document_map, section_to_subpart = await rag_context_manager.build_rag_context(
            settings.ontologies_dir
        )
        app.state.document_map = document_map
        app.state.section_to_subpart = section_to_subpart
    else:
        app.state.document_map = ""
        app.state.section_to_subpart = {}

    app.state.embedder_client = AsyncOpenAI(
        base_url=settings.embedding_base_url, api_key=settings.embedding_api_key
    )
    app.state.chat_client = AsyncOpenAI(
        base_url=settings.chat_base_url, api_key=settings.chat_api_key
    )

    try:
        yield
    finally:
        await app.state.embedder_client.close()
        await app.state.chat_client.close()
        await app.state.pool.close()


app = FastAPI(title="hipaa-qa-mvp", version="0.1.0", lifespan=lifespan)
app.include_router(health_router.router)
app.include_router(admin_router.router)
app.include_router(chat_router.router)
