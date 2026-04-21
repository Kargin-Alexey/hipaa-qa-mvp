"""Public API of the `pdf_parser` package."""

from algo.pdf_parser import operations
from algo.types import ChapterContents, Section, TocEntry


async def parse_document(
    pdf_path: str,
) -> tuple[list[TocEntry], list[ChapterContents], list[Section]]:
    """Parse the PDF in a single pass into TOC entries, chapter contents, and sections."""
    pages = await operations.extract_pages(pdf_path)
    toc_entries = await operations.extract_toc_entries(pages)
    chapter_contents = await operations.extract_chapter_contents(toc_entries)
    sections = await operations.extract_sections(pages)
    return toc_entries, chapter_contents, sections
