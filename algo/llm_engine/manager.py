from typing import Any

from openai import AsyncOpenAI

from algo.llm_engine.operations import (
    get_client,
    get_content,
    get_gen_id,
    get_response,
    get_tokens,
)


async def llm_request(
    messages: list[dict[str, str]],
    model: str,
    provider: str,
    temperature: float,
    timeout: float,
    optional_provider: Any = None,
    litellm: bool = False,
    base_url: str | None = None,
    api_key: str | None = None,
    client: AsyncOpenAI | None = None,
) -> dict[str, Any]:
    """Send a JSON-mode chat completion and return `content`, `tokens`, `gen_id`.

    Either a pre-built `client` or (`base_url` + `api_key`) must be provided.
    """
    if client is None:
        client = await get_client(base_url=base_url or "", api_key=api_key or "")
    response = await get_response(
        client=client,
        messages=messages,
        provider=provider,
        litellm=litellm,
        model=model,
        temperature=temperature,
        timeout=timeout,
        optional_provider=optional_provider,
    )
    content = await get_content(response=response)
    tokens = await get_tokens(response=response)
    gen_id = await get_gen_id(response=response)
    return {"content": content, "tokens": tokens, "gen_id": gen_id}
