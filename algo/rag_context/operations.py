"""RAG context operations.

Load the on-disk ontology (`toc_overall.json`) and turn it into derived
structures used by `/chat` at request time: the hierarchical document map
string and the `section_code -> subpart` lookup.
"""

import json
from pathlib import Path
from typing import Any


def load_toc_entries(ontologies_dir: Path) -> list[dict[str, Any]]:
    """Read toc_overall.json and return the raw `entries` list."""
    loc_info = f"Location - {__name__}."
    path = ontologies_dir / "toc_overall.json"
    if not path.is_file():
        raise RuntimeError(f"{loc_info} Missing toc_overall.json. Path - {path}.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise RuntimeError(
            f"{loc_info} Failed to read toc_overall.json. Error - {error}."
        ) from error
    entries = payload.get("entries") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise RuntimeError(f"{loc_info} toc_overall.json has no 'entries' list.")
    return entries


def build_document_map_from_entries(entries: list[dict[str, Any]]) -> str:
    """Full hierarchical outline (Part -> Subpart -> Sections) rendered as a
    single string. Section titles disambiguate where rules, factors and
    definitions live (e.g. § 160.401 "Definitions" under Subpart D vs.
    § 160.103 "Definitions" under Subpart A).
    """
    lines: list[str] = ["# HIPAA Regulation Map"]
    for entry in entries:
        kind = entry.get("type")
        code = str(entry.get("code", "")).strip()
        title = str(entry.get("title", "")).strip()
        page = entry.get("page")
        if kind == "part":
            lines.append(f"\n## PART {code} — {title} (p. {page})")
        elif kind == "subpart":
            lines.append(f"\n### Subpart {code} — {title} (p. {page})")
        elif kind == "section" and code:
            lines.append(f"  - § {code} {title} (p. {page})")
    return "\n".join(lines).strip()


def build_section_to_subpart_from_entries(
    entries: list[dict[str, Any]],
) -> dict[str, str]:
    """Walk TOC entries and map every `§ NNN.NNN` to the subpart letter it
    belongs to, using the order in the file. A `part` resets the running
    subpart to None.
    """
    result: dict[str, str] = {}
    current_subpart: str | None = None
    for entry in entries:
        kind = entry.get("type")
        code = str(entry.get("code", "")).strip()
        if kind == "part":
            current_subpart = None
        elif kind == "subpart":
            current_subpart = code.upper() if code else None
        elif kind == "section" and current_subpart and code:
            result[code] = current_subpart
    return result
