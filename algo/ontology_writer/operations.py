"""Ontology writer operations.

Serializes the overall TOC and per-chapter TOCs to JSON files inside the
configured ontologies directory. The resulting files are consumed as
LLM context ("document map") during answer generation — they are **not**
indexed in the database.
"""

import json
from dataclasses import asdict
from pathlib import Path

from algo.types import ChapterContents, TocEntry


async def ensure_directory(directory: Path) -> None:
    """Create `directory` (with parents) if missing."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        raise RuntimeError(
            f"[ontology_writer.ensure_directory dir={directory}] {exc}"
        ) from exc


async def write_json(path: Path, payload: object) -> None:
    """Write `payload` as pretty-printed UTF-8 JSON (`ensure_ascii=False`)."""
    try:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        raise RuntimeError(
            f"[ontology_writer.write_json path={path}] {exc}"
        ) from exc


async def write_overall_toc(directory: Path, entries: list[TocEntry]) -> Path:
    """Serialize the flat TOC to `toc_overall.json` and return its path."""
    path = directory / "toc_overall.json"
    payload = {"entries": [asdict(e) for e in entries]}
    await write_json(path, payload)
    return path


async def write_chapter_toc(directory: Path, chapter: ChapterContents) -> Path:
    """Serialize one PART's contents to `toc_<part>.json` and return its path."""
    path = directory / f"toc_{chapter.part}.json"
    payload = {
        "part": chapter.part,
        "entries": [asdict(e) for e in chapter.entries],
    }
    await write_json(path, payload)
    return path
