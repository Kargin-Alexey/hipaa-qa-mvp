"""LLM engine operations.

Thin wrapper around the `openai` async client for chat-completions. Uses
`response_format={"type": "json_object"}` — every prompt in this project
produces JSON. All provider-specific `openai.*Error`s are translated into
`RuntimeError` with a stable message shape so upper layers stay provider-agnostic.
"""

from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)


async def get_client(base_url: str, api_key: str) -> AsyncOpenAI:
    """Build an OpenAI-compatible async client (OpenRouter uses the same contract)."""
    loc_info = f"Location - {__name__}."
    input_info = f"Base url - {base_url}."
    try:
        client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    except Exception as error:
        raise RuntimeError(
            f"{loc_info} Failed to create LLM client. Error - {error}. {input_info}"
        ) from error
    return client


async def get_response(
    client: AsyncOpenAI,
    messages: list[dict[str, str]],
    provider: str,
    litellm: bool,
    model: str,
    temperature: float,
    timeout: float,
    optional_provider: Any,
) -> Any:
    """Call chat.completions.create with JSON response_format and return raw response."""
    loc_info = f"Location - {__name__}."
    input_info = (
        f"Model - {model}. Provider - {provider}. Temperature - {temperature}. "
        f"Timeout - {timeout}. Optional provider - {optional_provider}."
    )
    target_model = f"{provider}/{model}" if litellm else model
    extra_body: dict[str, Any] = {"usage": {"include": True}}
    if optional_provider is not None:
        extra_body["provider"] = optional_provider
    try:
        response = await client.chat.completions.create(
            model=target_model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=temperature,
            extra_body=extra_body,
            timeout=timeout,
        )
    except APIConnectionError as error:
        raise RuntimeError(
            f"{loc_info} LLM API connection failed. Error - {error}. {input_info}"
        ) from error
    except RateLimitError as error:
        raise RuntimeError(
            f"{loc_info} LLM rate limit exceeded. Error - {error}. {input_info}"
        ) from error
    except BadRequestError as error:
        raise RuntimeError(
            f"{loc_info} Invalid request to LLM API. Error - {error}. {input_info}"
        ) from error
    except AuthenticationError as error:
        raise RuntimeError(
            f"{loc_info} Invalid LLM API key. Error - {error}. {input_info}"
        ) from error
    except PermissionDeniedError as error:
        raise RuntimeError(
            f"{loc_info} No permission to access LLM resource. Error - {error}. {input_info}"
        ) from error
    except NotFoundError as error:
        raise RuntimeError(
            f"{loc_info} LLM resource not found. Error - {error}. {input_info}"
        ) from error
    except ConflictError as error:
        raise RuntimeError(
            f"{loc_info} Conflict in LLM API request. Error - {error}. {input_info}"
        ) from error
    except UnprocessableEntityError as error:
        raise RuntimeError(
            f"{loc_info} Unprocessable LLM API request. Error - {error}. {input_info}"
        ) from error
    except APIStatusError as error:
        raise RuntimeError(
            f"{loc_info} LLM API status error: HTTP {error.status_code}. Error - {error}. {input_info}"
        ) from error
    except APIError as error:
        raise RuntimeError(
            f"{loc_info} LLM API internal error. Error - {error}. {input_info}"
        ) from error
    except Exception as error:
        raise RuntimeError(
            f"{loc_info} Unexpected LLM error. Error - {error}. {input_info}"
        ) from error
    return response


async def get_content(response: Any) -> str:
    """Return `choices[0].message.content` or raise on empty/missing content."""
    loc_info = f"Location - {__name__}."
    try:
        content = response.choices[0].message.content
    except Exception as error:
        raise RuntimeError(
            f"{loc_info} Failed to get content from response. Error - {error}."
        ) from error
    if not isinstance(content, str) or not content:
        raise RuntimeError(f"{loc_info} LLM returned empty content.")
    return content


async def get_tokens(response: Any) -> dict[str, int | None]:
    """Return prompt/completion token counts; `{None, None}` if the provider omits `usage`."""
    try:
        return {
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
        }
    except Exception:
        return {"input": None, "output": None}


async def get_gen_id(response: Any) -> str | None:
    """Return provider-assigned generation id or None if not exposed."""
    try:
        return response.id
    except Exception:
        return None
