"""Prompt parser operations.

Extract a JSON payload from a raw LLM response. Non-strict models tend to
return JSON wrapped in `<think>…</think>` blocks or with small syntactic
slips (unquoted keys, single quotes, trailing commas). This module
strips the think-block, isolates the JSON substring, and — if `json.loads`
still fails upstream — provides a set of best-effort repair strategies.
"""

import json
import re
from typing import Any, Callable


THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
JSON_OBJECT_RE = re.compile(r"(\{.*\}|\[.*\])", re.DOTALL)


async def clean_content(content: str) -> str:
    """Remove <think>...</think> blocks if present."""
    loc_info = f"Location - {__name__}."
    input_info = f"Content head - {content[:200]}..."
    try:
        match = THINK_RE.search(content)
    except Exception as error:
        raise RuntimeError(
            f"{loc_info} Failed to scan for think tag. Error - {error}. {input_info}"
        ) from error
    if match is None:
        return content
    try:
        return content.replace(match.group(1), "")
    except Exception as error:
        raise RuntimeError(
            f"{loc_info} Failed to strip think content. Error - {error}. {input_info}"
        ) from error


async def extract_json(content: str) -> str:
    """Extract the first JSON object or array substring from content."""
    loc_info = f"Location - {__name__}."
    input_info = f"Content head - {content[:200]}..."
    match = JSON_OBJECT_RE.search(content)
    if match is None:
        raise RuntimeError(f"{loc_info} No JSON object found in content. {input_info}")
    return match.group(1)


def fix_unquoted_keys(source: str) -> str:
    """Wrap bare-word object keys in double quotes (`foo:` → `"foo":`)."""
    return re.sub(r"(\w+):", r'"\1":', source)


def fix_single_quotes(source: str) -> str:
    """Replace every single quote with a double quote."""
    return source.replace("'", '"')


def fix_both_quotes_and_keys(source: str) -> str:
    """Compose `fix_unquoted_keys` then `fix_single_quotes`."""
    return fix_single_quotes(fix_unquoted_keys(source))


def remove_trailing_commas(source: str) -> str:
    """Drop dangling commas before `]` / `}`."""
    return re.sub(r",\s*]", "]", re.sub(r",\s*}", "}", source))


def fix_none_string(source: str) -> str:
    """Turn Python-style `"None"` string values into JSON `null`."""
    return re.sub(r':\s*"None"', ": null", source)


async def get_strategies() -> dict[str, Callable[[str], str]]:
    """Return the ordered map of repair strategies tried by `execute_strategy`."""
    return {
        "Fix unquoted keys": fix_unquoted_keys,
        "Fix single quotes to double quotes": fix_single_quotes,
        "Fix both unquoted keys and single quotes": fix_both_quotes_and_keys,
        "Remove trailing commas": remove_trailing_commas,
        "Fix None string to null": fix_none_string,
    }


def extract_string_field(parsed: Any, field: str) -> str:
    """Pull a non-empty string `field` from a parsed JSON object."""
    loc_info = f"Location - {__name__}."
    input_info = f"Field - {field}."
    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"{loc_info} Expected JSON object with '{field}' key. {input_info}"
        )
    value = parsed.get(field)
    if not isinstance(value, str):
        raise RuntimeError(
            f"{loc_info} Field '{field}' missing or not a string. {input_info}"
        )
    stripped = value.strip()
    if not stripped:
        raise RuntimeError(f"{loc_info} Field '{field}' is empty. {input_info}")
    return stripped


async def execute_strategy(
    json_object: str,
    name: str,
    function: Callable[[str], str],
) -> dict[str, Any]:
    """Apply a repair strategy and try to json.loads the result."""
    loc_info = f"Location - {__name__}."
    input_info = f"Strategy - {name}. Head - {json_object[:200]}..."
    try:
        fixed = function(json_object)
    except Exception as error:
        raise RuntimeError(
            f"{loc_info} Parsing strategy failed. Error - {error}. {input_info}"
        ) from error
    try:
        return {"content": json.loads(fixed), "status": True}
    except json.JSONDecodeError:
        return {"content": None, "status": False}
