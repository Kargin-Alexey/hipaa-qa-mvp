"""HTTP DTOs for the FastAPI layer."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    db: str


class InitDbResponse(BaseModel):
    applied: bool


class IngestRequest(BaseModel):
    pdf_path: str = Field(..., description="Absolute path to the PDF inside the api container.")


class IngestResponse(BaseModel):
    chunks: int
    toc_files: list[str]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    session_id: str | None = Field(
        default=None,
        description="Stable session identifier from the UI. Generated on the server if absent.",
    )
    messages: list[ChatMessage] = Field(
        ...,
        description="Full conversation so far. The last message MUST be role=user.",
    )


class ChatCitation(BaseModel):
    section_code: str
    section_title: str
    page: int


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[ChatCitation] = Field(default_factory=list)
