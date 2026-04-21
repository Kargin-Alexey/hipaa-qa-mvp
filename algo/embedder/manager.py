"""Public embedder API."""

from algo.embedder import operations
from algo.types import Chunk


async def embed_chunks(
    chunks: list[Chunk],
    api_key: str,
    base_url: str,
    model: str,
    batch_size: int,
) -> list[Chunk]:
    """Populate `chunk.embedding` in place via an OpenAI-compatible endpoint."""
    client = await operations.build_client(api_key, base_url)
    return await operations.embed_chunks(chunks, model, batch_size, client)
