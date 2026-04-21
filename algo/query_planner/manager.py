"""Public query planner API.

Thin facade over `operations.validate_plan` — the planner package only owns
JSON validation. The full plan → retrieve → answer orchestration lives in
the `chat` pipeline.
"""

from typing import Any

from algo.query_planner import operations
from algo.types import SearchPlan


def validate_plan(raw: Any, fallback_question: str) -> SearchPlan:
    """Validate raw planner JSON into a `SearchPlan`."""
    return operations.validate_plan(raw=raw, fallback_question=fallback_question)
