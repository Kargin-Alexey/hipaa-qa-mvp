"""Transport-layer processor for /chat: unpack settings, run pipeline, shape response."""

import uuid as uuid_lib

from fastapi import HTTPException
from starlette.datastructures import State

from algo.pipelines.chat_performer import perform_chat
from algo.types import RetrievalConfig
from api.schemas import ChatCitation, ChatRequest, ChatResponse
from core.config import Settings


async def run(
    payload: ChatRequest,
    settings: Settings,
    app_state: State,
) -> ChatResponse:
    if not settings.toc_overall_path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Corpus not ingested. Run POST /api/v1/admin/ingest first.",
        )

    session_id = payload.session_id or str(uuid_lib.uuid4())
    retrieval_cfg = RetrievalConfig(
        top_k_vec=settings.top_k_vec,
        top_k_fts=settings.top_k_fts,
        top_k_final=settings.top_k_final,
        neighbor_radius=settings.neighbor_radius,
        rrf_k=settings.rrf_k,
    )

    try:
        answer, citation_hits = await perform_chat(
            messages=[m.model_dump() for m in payload.messages],
            pool=app_state.pool,
            prompts=app_state.prompts,
            document_map=app_state.document_map,
            section_to_subpart=app_state.section_to_subpart,
            embedder_client=app_state.embedder_client,
            embedding_model=settings.embedding_model,
            chat_client=app_state.chat_client,
            retrieval_cfg=retrieval_cfg,
            sql_paths=app_state.retriever_sql_paths,
            history_window=settings.history_window,
            language=settings.chat_language,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ChatResponse(
        session_id=session_id,
        answer=answer,
        citations=[
            ChatCitation(
                section_code=h.section_code,
                section_title=h.section_title,
                page=h.page,
            )
            for h in citation_hits
        ],
    )
