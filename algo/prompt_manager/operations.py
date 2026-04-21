"""Prompt manager operations.

Loads YAML prompt bundles, fills `{{var}}` placeholders, and prepares the
raw values (chat history, retrieved passages, latest user turn) that feed
into those placeholders. A bundle groups templates per language plus optional
`VARS` (required variables) and `LLM_DATA` (provider/model hints).
"""

import copy
import re
from functools import partial
from pathlib import Path
from typing import Any

import yaml

from algo.types import Hit


TEMPLATE_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


def load_prompts_from_disk(storage_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """
    Walk storage_dir and load every YAML file as a prompt bundle.
    Layout on disk: <storage_dir>/<task>/<name>.yaml.
    Returns nested dict: prompts[task][name] = {
        "template_by_language": {"en": [...], ...},
        "required_vars": [...],
        "llm_data": {...},
    }.
    """
    loc_info = f"Location - {__name__}."
    if not storage_dir.is_dir():
        raise RuntimeError(
            f"{loc_info} Prompts storage directory not found. Path - {storage_dir}."
        )

    result: dict[str, dict[str, dict[str, Any]]] = {}
    for yaml_path in sorted(storage_dir.rglob("*.yaml")):
        task = yaml_path.parent.name
        name = yaml_path.stem
        try:
            with yaml_path.open("r", encoding="utf-8") as file:
                raw = yaml.safe_load(file.read())
        except Exception as error:
            raise RuntimeError(
                f"{loc_info} Failed to read prompt file. Path - {yaml_path}. Error - {error}."
            ) from error

        if not isinstance(raw, dict):
            raise RuntimeError(
                f"{loc_info} Prompt file is not a YAML mapping. Path - {yaml_path}."
            )

        templates = raw.get("TEMPLATES")
        if not isinstance(templates, dict) or not templates:
            raise RuntimeError(
                f"{loc_info} Prompt file missing TEMPLATES mapping. Path - {yaml_path}."
            )

        bundle: dict[str, Any] = {
            "template_by_language": templates,
            "required_vars": raw.get("VARS") or [],
            "llm_data": raw.get("LLM_DATA") or {},
        }
        result.setdefault(task, {})[name] = bundle
    return result


def select_llm_data(bundle: dict[str, Any], stage: str, task: str, name: str, language: str) -> dict[str, Any]:
    """Pick the per-stage LLM config from a loaded bundle (raises if missing)."""
    llm_data = bundle.get("llm_data", {}).get(stage)
    if not isinstance(llm_data, dict):
        raise RuntimeError(
            f"Location - {__name__}. Missing LLM_DATA stage. "
            f"Task - {task}. Name - {name}. Language - {language}. Stage - {stage}."
        )
    return llm_data


def get_prompt(
    prompts: dict[str, dict[str, dict[str, Any]]],
    task: str,
    name: str,
    language: str,
) -> dict[str, Any]:
    """Resolve a prompt bundle by task/name/language."""
    loc_info = f"Location - {__name__}."
    input_info = f"Task - {task}. Name - {name}. Language - {language}."

    task_bucket = prompts.get(task)
    if task_bucket is None:
        available = list(prompts.keys())
        raise RuntimeError(
            f"{loc_info} Task not found in prompts. Available - {available}. {input_info}"
        )

    bundle = task_bucket.get(name)
    if bundle is None:
        available = list(task_bucket.keys())
        raise RuntimeError(
            f"{loc_info} Prompt name not found. Available - {available}. {input_info}"
        )

    template = bundle["template_by_language"].get(language)
    if template is None:
        available = list(bundle["template_by_language"].keys())
        raise RuntimeError(
            f"{loc_info} Language not found for prompt. Available - {available}. {input_info}"
        )

    return {
        "template": template,
        "required_vars": bundle["required_vars"],
        "llm_data": bundle["llm_data"],
    }


def resolve_template_var(template_vars: dict[str, Any], match: re.Match[str]) -> str:
    """Substitute a single `{{name}}` match; raises `KeyError` if `name` is not provided.

    Kept as a separate function so it can be bound via `functools.partial`
    and used as an `re.sub` replacement callable.
    """
    name = match.group(1)
    if name not in template_vars:
        raise KeyError(name)
    return str(template_vars[name])


async def fill_prompt(
    task: str,
    template: list[dict[str, Any]],
    template_vars: dict[str, Any],
) -> list[dict[str, str]]:
    """Replace {{var}} placeholders inside every message content."""
    loc_info = f"Location - {__name__}."
    input_info = f"Task - {task}."

    if not isinstance(template, list):
        raise RuntimeError(f"{loc_info} Template is not a list of messages. {input_info}")

    filled = copy.deepcopy(template)
    for message in filled:
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError(
                f"{loc_info} Template message missing string content. {input_info}"
            )
        resolver = partial(resolve_template_var, template_vars)
        try:
            message["content"] = TEMPLATE_VAR_RE.sub(resolver, content)
        except KeyError as error:
            raise RuntimeError(
                f"{loc_info} Missing template variable. Var - {error}. {input_info}"
            ) from error
        except Exception as error:
            raise RuntimeError(
                f"{loc_info} Failed to fill template. Error - {error}. {input_info}"
            ) from error
    return filled


def last_user_message(messages: list[dict[str, str]]) -> str:
    """Return the content of the latest non-empty `role=user` message."""
    loc_info = f"Location - {__name__}."
    for item in reversed(messages):
        if item.get("role") == "user":
            content = item.get("content") or ""
            stripped = content.strip()
            if stripped:
                return stripped
    raise RuntimeError(f"{loc_info} Messages must end with a non-empty user turn.")


def format_history(messages: list[dict[str, str]], window: int) -> str:
    """Render the last `window` turns preceding the current question as `ROLE: text` lines.

    The latest user message is excluded (it goes into `question`). `window <= 0`
    means "unlimited". Returns `(no prior turns)` if nothing remains.
    """
    trimmed = list(messages)
    if trimmed and trimmed[-1].get("role") == "user":
        trimmed = trimmed[:-1]
    if not trimmed:
        return "(no prior turns)"
    tail = trimmed[-window:] if window > 0 else trimmed
    lines: list[str] = []
    for msg in tail:
        role = str(msg.get("role", "user")).upper()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(no prior turns)"


def format_passages(hits: list[Hit]) -> str:
    """Render retriever hits as an ordered passage block for the LLM."""
    if not hits:
        return "(no relevant passages were found)"
    blocks: list[str] = []
    for hit in hits:
        header = (
            f"[\u00a7 {hit.section_code} | {hit.section_title or 'Untitled'} "
            f"| p. {hit.page}]"
        )
        blocks.append(f"{header}\n{hit.text.strip()}")
    return "\n\n".join(blocks)
