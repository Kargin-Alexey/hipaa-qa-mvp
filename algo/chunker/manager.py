"""Public chunker API."""

from algo.chunker import operations
from algo.types import Chunk, Section


async def build_chunks(
    sections: list[Section],
    max_chunk_tokens: int,
    encoding_name: str,
) -> list[Chunk]:
    """Split sections into token-bounded chunks, preserving `§` headers.

    Sections up to `2 * max_chunk_tokens` stay as one chunk; larger ones
    are split by sentences into near-equal pieces.
    """
    return await operations.build_chunks(sections, max_chunk_tokens, encoding_name)
