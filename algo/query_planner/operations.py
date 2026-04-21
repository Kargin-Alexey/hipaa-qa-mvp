"""Query planner operations.

Validation helpers for the raw JSON returned by the planner LLM. Turn the
loosely-typed fields (part / subpart / section_code, query lists) into a
well-formed `SearchPlan` the retriever can trust.

Chat-history and passage-formatting helpers live in `algo.prompt_manager`.
"""

import re
from typing import Any

from algo.types import SearchPlan


VALID_PARTS = {"160", "162", "164"}
SUBPART_RE = re.compile(r"^[A-Za-z]$")
SECTION_CODE_RE = re.compile(r"^\d{3}\.\d+[a-zA-Z]?$")

MAX_EMBED_QUERIES = 4
MAX_FTS_QUERIES = 4


def coerce_string_list(value: Any, max_items: int) -> list[str]:
    """Keep up to `max_items` non-empty stripped strings from `value`; `[]` on any mismatch."""
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        stripped = item.strip()
        if stripped:
            result.append(stripped)
        if len(result) >= max_items:
            break
    return result


def coerce_part(value: Any) -> str | None:
    """Return `value` if it is one of the whitelisted HIPAA parts, else None."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped if stripped in VALID_PARTS else None


def coerce_subpart(value: Any) -> str | None:
    """Return `value.upper()` if it is a single letter subpart code, else None."""
    if not isinstance(value, str):
        return None
    stripped = value.strip().upper()
    return stripped if SUBPART_RE.match(stripped) else None


def coerce_section_code(value: Any) -> str | None:
    """Return `value` if it matches `NNN.NNN[a-z]?`, else None."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped if SECTION_CODE_RE.match(stripped) else None


def validate_plan(raw: Any, fallback_question: str) -> SearchPlan:
    """Convert the raw JSON from the planner LLM into a `SearchPlan`.

    * Unknown/invalid values for part / subpart / section_code are dropped.
    * If `embed_queries` is empty after sanitation, fall back to the original
      user question so retrieval always has at least one vector query.
    """
    loc_info = f"Location - {__name__}."
    if not isinstance(raw, dict):
        raise RuntimeError(
            f"{loc_info} Planner returned non-object JSON: {type(raw).__name__}."
        )

    embed_queries = coerce_string_list(raw.get("embed_queries"), MAX_EMBED_QUERIES)
    if not embed_queries:
        embed_queries = [fallback_question]

    fts_queries = coerce_string_list(raw.get("fts_queries"), MAX_FTS_QUERIES)

    return SearchPlan(
        part=coerce_part(raw.get("part")),
        subpart=coerce_subpart(raw.get("subpart")),
        section_code=coerce_section_code(raw.get("section_code")),
        embed_queries=embed_queries,
        fts_queries=fts_queries,
    )
