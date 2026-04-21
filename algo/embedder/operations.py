"""Embedding operations.

Uses the `openai` SDK in its OpenAI-compatible mode, configured with a
custom `base_url` so the same client works against an actual OpenAI
endpoint or a self-hosted drop-in replacement.
"""

from openai import AsyncOpenAI

from algo.types import Chunk


async def build_client(api_key: str, base_url: str) -> AsyncOpenAI:
    """Build an OpenAI-compatible async client (fails fast on empty key)."""
    try:
        if not api_key:
            raise ValueError("embedding_api_key is empty")
        return AsyncOpenAI(api_key=api_key, base_url=base_url)
    except Exception as exc:
        raise RuntimeError(
            f"[embedder.build_client base_url={base_url}] {exc}"
        ) from exc


async def embed_texts(
    client: AsyncOpenAI,
    model: str,
    texts: list[str],
) -> list[list[float]]:
    """Fetch embeddings for a single batch in one API call."""
    try:
        resp = await client.embeddings.create(model=model, input=texts)
        return [item.embedding for item in resp.data]
    except Exception as exc:
        raise RuntimeError(
            f"[embedder.embed_texts model={model} n={len(texts)}] {exc}"
        ) from exc


async def embed_chunks(
    chunks: list[Chunk],
    model: str,
    batch_size: int,
    client: AsyncOpenAI,
) -> list[Chunk]:
    """Populate `chunk.embedding` for every chunk, batching API calls.

    Mutates `chunks` in place and returns the same reference.
    """
    try:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            vectors = await embed_texts(client, model, [c.text for c in batch])
            # `strict=True` guards against provider returning fewer/more vectors
            # than inputs, which would otherwise silently misalign embeddings.
            for chunk, vec in zip(batch, vectors, strict=True):
                chunk.embedding = vec
        return chunks
    except Exception as exc:
        raise RuntimeError(f"[embedder.embed_chunks model={model}] {exc}") from exc
