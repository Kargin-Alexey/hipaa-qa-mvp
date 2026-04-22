"""Public facade for passage-scanning operations.

The scanner bridges retrieval and answer generation: it converts the free
text of retrieved `Hit`s into deterministic structural facts that can be
injected into the answer prompt as a must-mention checklist.
"""

from algo.passage_scanner import operations
from algo.types import Hit


async def extract_subclauses(hits: list[Hit]) -> dict[str, list[str]]:
    """Return enumeration markers present in each section's passages."""
    return await operations.extract_subclauses(hits=hits)


async def format_subclause_hints(hits: list[Hit]) -> str:
    """Return a compact human-readable subclause block for the answer prompt."""
    return await operations.format_subclause_hints(hits=hits)
