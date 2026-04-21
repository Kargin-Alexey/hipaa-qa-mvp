"""Public rag_context API."""

from pathlib import Path

from algo.rag_context import operations


async def build_rag_context(
    ontologies_dir: Path,
) -> tuple[str, dict[str, str]]:
    """Build the document map and section→subpart lookup from `toc_overall.json`."""
    entries = operations.load_toc_entries(ontologies_dir)
    return (
        operations.build_document_map_from_entries(entries),
        operations.build_section_to_subpart_from_entries(entries),
    )
