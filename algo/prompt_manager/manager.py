from typing import Any

from algo.prompt_manager import operations
from algo.types import Hit


async def get_messages(
    prompts: dict[str, dict[str, dict[str, Any]]],
    language: str,
    task: str,
    name: str,
    all_vars: dict[str, Any],
) -> list[dict[str, str]]:
    """Build filled chat messages for the given prompt (task, name, language).

    Keeps only required vars from `all_vars` and renders `{{var}}` placeholders.
    """
    bundle = operations.get_prompt(prompts=prompts, task=task, name=name, language=language)
    template_vars = {k: v for k, v in all_vars.items() if k in bundle["required_vars"]}
    messages = await operations.fill_prompt(
        task=task,
        template=bundle["template"],
        template_vars=template_vars,
    )
    return messages


async def get_llm_data(
    prompts: dict[str, dict[str, dict[str, Any]]],
    task: str,
    name: str,
    language: str,
    stage: str = "main",
) -> dict[str, Any]:
    """Return LLM_DATA for the given prompt and stage."""
    bundle = operations.get_prompt(prompts=prompts, task=task, name=name, language=language)
    return operations.select_llm_data(
        bundle=bundle, stage=stage, task=task, name=name, language=language
    )


def last_user_message(messages: list[dict[str, str]]) -> str:
    """Content of the latest non-empty `role=user` turn."""
    return operations.last_user_message(messages=messages)


def format_history(messages: list[dict[str, str]], window: int) -> str:
    """Prior turns (excluding the latest user one) rendered as `ROLE: text` lines."""
    return operations.format_history(messages=messages, window=window)


def format_passages(hits: list[Hit]) -> str:
    """Retrieved hits rendered as an ordered passage block for the LLM."""
    return operations.format_passages(hits=hits)
