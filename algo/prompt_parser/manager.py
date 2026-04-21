import json
from typing import Any

from algo.prompt_parser import operations
from algo.prompt_parser.operations import (
    clean_content,
    execute_strategy,
    extract_json,
    get_strategies,
)


async def parse_content(content: str) -> Any:
    """Parse LLM content as JSON, trying repair strategies if direct load fails."""
    loc_info = f"Location - {__name__}."
    input_info = f"Content head - {content[:200]}..."

    cleaned = await clean_content(content=content)
    extracted = await extract_json(content=cleaned)

    try:
        return json.loads(extracted)
    except json.JSONDecodeError:
        pass

    strategies = await get_strategies()
    for name, function in strategies.items():
        result = await execute_strategy(
            json_object=extracted, name=name, function=function
        )
        if result["status"]:
            return result["content"]

    raise RuntimeError(f"{loc_info} All JSON parsing strategies failed. {input_info}")


def extract_string_field(parsed: Any, field: str) -> str:
    """Return a non-empty stripped string `field` from a parsed JSON object."""
    return operations.extract_string_field(parsed=parsed, field=field)
