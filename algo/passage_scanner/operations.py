"""Structural operations over retrieved passage text.

The scanner parses the body of each `Hit` to extract deterministic facts
that the answering LLM can rely on as a must-mention checklist. Keeping
this step outside the LLM turns soft completeness requirements into hard,
provable coverage — the prompt can then cite markers by name instead of
asking the model to spot them itself.

Currently the scanner extracts enumeration markers (e.g. `(a)`, `(b)(1)`,
`(f)(2)(i)(A)`) grouped by section code. Bare one-level markers like `(1)`
or `(i)` are dropped because, after chunking, their parent letter is not
recoverable from text alone.
"""

import re
from collections import defaultdict

from algo.types import Hit


# Anchored on a lowercase letter so that cross-references like
# "paragraph (a)(1) of this section" are captured, while continuation
# fragments like "(1)" / "(i)" / "(A)" on their own are ignored.
MARKER_RE = re.compile(
    r"\(([a-z])\)"                       # letter, e.g. (a)
    r"(?:\((\d{1,2})\))?"                # optional number, e.g. (1)
    r"(?:\(([ivx]{1,5})\))?"             # optional roman, e.g. (iv)
    r"(?:\(([A-Z])\))?"                  # optional uppercase, e.g. (A)
)


ROMAN_MAP = {
    "i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5,
    "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10,
    "xi": 11, "xii": 12, "xiii": 13, "xiv": 14, "xv": 15,
}


def marker_sort_key(marker: str) -> tuple:
    """Natural sort key for enumeration markers (`(a)(2)(iv)` etc.).

    Treats letter / number / roman / uppercase tiers as distinct levels so
    that `(a) < (a)(1) < (a)(2) < (a)(2)(i) < (b)` holds.
    """
    parts = re.findall(r"\(([^)]+)\)", marker)
    key: list[tuple] = []
    for part in parts:
        if part.isdigit():
            key.append((1, int(part), part))
        elif len(part) == 1 and part.isupper():
            key.append((3, ord(part), part))
        elif len(part) == 1 and part.islower():
            key.append((0, ord(part), part))
        elif all(c in "ivx" for c in part):
            key.append((2, ROMAN_MAP.get(part, 99), part))
        else:
            key.append((9, 0, part))
    return tuple(key)


async def extract_subclauses(hits: list[Hit]) -> dict[str, list[str]]:
    """Collect unique enumeration markers from each hit's text, grouped by section.

    Args:
        hits: Retrieved passages; only `section_code` and `text` are read.

    Returns:
        Mapping from section code (e.g. `"164.512"`) to a naturally sorted list
        of markers present in any hit of that section.
    """
    try:
        by_section: dict[str, set[str]] = defaultdict(set)
        for hit in hits:
            for match in MARKER_RE.finditer(hit.text):
                parts = [p for p in match.groups() if p is not None]
                marker = "".join(f"({p})" for p in parts)
                by_section[hit.section_code].add(marker)
        return {
            code: sorted(markers, key=marker_sort_key)
            for code, markers in sorted(by_section.items())
        }
    except Exception as exc:
        raise RuntimeError(f"[passage_scanner.extract_subclauses] {exc}") from exc


async def format_subclause_hints(hits: list[Hit]) -> str:
    """Render extracted subclauses as a compact, prompt-ready block.

    Output format is one line per section with its sorted markers:
        `- § 164.512: (a), (b), (b)(1), (b)(1)(i), ...`
    """
    try:
        by_section = await extract_subclauses(hits=hits)
        if not by_section:
            return "(no enumerated subclauses detected in retrieved Passages)"
        lines = [
            f"- § {code}: {', '.join(markers)}"
            for code, markers in by_section.items()
        ]
        return "\n".join(lines)
    except Exception as exc:
        raise RuntimeError(f"[passage_scanner.format_subclause_hints] {exc}") from exc
