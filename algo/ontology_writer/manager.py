"""Public ontology-writer API."""

from pathlib import Path

from algo.ontology_writer import operations
from algo.types import ChapterContents, TocEntry


async def write_ontologies(
    directory: Path,
    toc_entries: list[TocEntry],
    chapters: list[ChapterContents],
) -> list[str]:
    """Write `toc_overall.json` and one `toc_<part>.json` per chapter.

    Returns:
        Filenames written, relative to `directory`.
    """
    await operations.ensure_directory(directory)
    written: list[str] = []
    overall_path = await operations.write_overall_toc(directory, toc_entries)
    written.append(overall_path.name)
    for chapter in chapters:
        path = await operations.write_chapter_toc(directory, chapter)
        written.append(path.name)
    return written
