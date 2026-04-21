"""Shared dataclasses passed between algo packages."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Block:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


@dataclass
class Page:
    page: int
    blocks: list[Block]


TocEntryType = Literal["part", "subpart", "section"]


@dataclass
class TocEntry:
    part: str
    type: TocEntryType
    code: str
    title: str
    page: int


@dataclass
class ChapterContents:
    part: str
    entries: list[TocEntry]


@dataclass
class Section:
    part: str
    subpart: str | None
    section_code: str
    section_title: str
    page: int
    text: str


@dataclass
class Chunk:
    ord: int
    section_code: str
    section_title: str
    path: str
    page: int
    text: str
    embedding: list[float] = field(default_factory=list)


@dataclass
class Hit:
    id: int
    ord: int
    section_code: str
    section_title: str
    path: str
    page: int
    text: str
    score: float = 0.0


@dataclass
class SearchPlan:
    part: str | None
    subpart: str | None
    section_code: str | None
    embed_queries: list[str]
    fts_queries: list[str]


@dataclass
class Filters:
    part: str | None = None
    subpart: str | None = None
    section_code: str | None = None


@dataclass
class RetrievalConfig:
    top_k_vec: int
    top_k_fts: int
    top_k_final: int
    neighbor_radius: int
    rrf_k: int
