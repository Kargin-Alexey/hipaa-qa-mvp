"""POST /api/v1/chat — RAG answer over the HIPAA corpus."""

from fastapi import APIRouter, HTTPException, Request

from api.processors import chat as chat_processor
from api.schemas import ChatRequest, ChatResponse


router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    if not payload.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty.")
    last = payload.messages[-1]
    if last.role != "user" or not last.content.strip():
        raise HTTPException(
            status_code=400,
            detail="The last message must be a non-empty role=user turn.",
        )

    return await chat_processor.run(
        payload=payload,
        settings=request.app.state.settings,
        app_state=request.app.state,
    )
