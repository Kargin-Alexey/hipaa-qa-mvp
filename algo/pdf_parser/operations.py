"""Atomic PDF parsing operations.

The PDF uses a two-column layout. On the first page of each PART, the
left column hosts a "Contents" sidebar that lists every § section inside
that PART. Subsequent pages use both columns for flowing body text.

These operations therefore work at the block level: each page is extracted
as a list of positioned text blocks, and sidebar blocks are detected via
the `Contents` label and filtered out before body reconstruction.

Error-handling convention: every public `async def` wraps its body in
try/except, builds a structured `detail` string and raises `RuntimeError`
on failure. Transport-level converters translate that into HTTP.
"""

import re

import fitz

from algo.types import Block, ChapterContents, Page, Section, TocEntry


PART_RE = re.compile(r"^PART\s+(\d+)\s*[—–-]\s*(.+?)\s*$", re.IGNORECASE)
SUBPART_RE = re.compile(r"^SUBPART\s+([A-Z])\s*[—–-]\s*(.+?)\s*$", re.IGNORECASE)
SECTION_RE = re.compile(r"^§\s*(\d{3}\.\d+[A-Za-z]?)\s+(.*)$")

PAGE_HEADER_RE = re.compile(r"^(HIPAA Administrative Simplification.*|March 2013|\d{1,3})$")
DOT_LEADER_RE = re.compile(r"\.{5,}")
BRACKET_CITE_RE = re.compile(r"^\[[^\]]{3,}\]\s*$")

TOC_ENTRY_TAIL_RE = re.compile(r"^(.*?)\s*\.{5,}\s*(\d{1,3})\s*$")

CONTENTS_LABEL = "contents"
COLUMN_TOLERANCE = 25.0
# Any block enumerating two or more §-codes is part of the per-chapter sidebar.
SIDEBAR_CODE_RE = re.compile(r"§\s*\d{3}\.\d+")
# On a first-page-of-PART the sidebar fills the two left columns; body text
# always starts in the rightmost column at x0 ≈ 408.
BODY_COLUMN_MIN_X = 400.0


def is_noise_line(line: str) -> bool:
    """Return True for running headers, page numbers, and bracketed citations."""
    if not line:
        return True
    if PAGE_HEADER_RE.match(line):
        return True
    if BRACKET_CITE_RE.match(line):
        return True
    return False


def normalize_text(s: str) -> str:
    """Collapse all runs of whitespace into single spaces and strip ends."""
    return re.sub(r"\s+", " ", s).strip()


def normalize_block_text(block_text: str) -> str:
    """Strip surrounding whitespace but preserve internal `\\n` line breaks.

    PyMuPDF returns multi-line block text; keeping the newlines lets the
    downstream line-based regex identify separate §-markers inside one
    sidebar or paragraph block.
    """
    lines = [ln.strip() for ln in block_text.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)


def classify_title(title: str) -> tuple[str, str, str] | None:
    """Detect PART / SUBPART / § headers and return `(kind, code, cleaned_title)`.

    Returns None for anything that is not a structural header (plain body
    text, TOC noise, etc.).
    """
    m_part = PART_RE.match(title)
    if m_part:
        return ("part", m_part.group(1), m_part.group(2).strip())
    m_subpart = SUBPART_RE.match(title)
    if m_subpart:
        return ("subpart", m_subpart.group(1), m_subpart.group(2).strip().rstrip("."))
    m_section = SECTION_RE.match(title)
    if m_section:
        return ("section", m_section.group(1), m_section.group(2).strip().rstrip("."))
    return None


def looks_like_section_header(section_title_tail: str) -> bool:
    """A genuine §-header title starts with an uppercase letter, digit, `[` or is empty.

    Cross-references such as `§ 160.103 of this subchapter)` are rejected
    because the title tail begins with a lowercase word.
    """
    tail = section_title_tail.strip()
    if not tail:
        return True
    first = tail[0]
    return first.isupper() or first.isdigit() or first == "["


def find_contents_label(page_blocks: list[Block]) -> Block | None:
    """Return the `Contents` label block if the page has one, else None.

    Presence of this label marks first-page-of-PART, where body text is
    confined to the rightmost column.
    """
    for b in page_blocks:
        if b.text.strip().lower() == CONTENTS_LABEL:
            return b
    return None


def is_sidebar_block(block: Block) -> bool:
    """A block is sidebar if it enumerates two or more distinct § codes."""
    codes = set(SIDEBAR_CODE_RE.findall(block.text))
    return len(codes) >= 2


def filter_content_blocks(page_blocks: list[Block]) -> list[Block]:
    """Drop blocks that belong to the per-chapter `Contents` sidebar.

    Two complementary rules:
      * a block with two or more distinct § codes is always sidebar;
      * on a first-page-of-PART (the page carries a `Contents` label) body
        text sits only in the rightmost column, so any block with
        `x0 < BODY_COLUMN_MIN_X` there is sidebar too — this removes the
        single-code fragments PyMuPDF occasionally emits from the sidebar.
    """
    has_contents_label = find_contents_label(page_blocks) is not None
    kept: list[Block] = []
    for b in page_blocks:
        if is_sidebar_block(b):
            continue
        if has_contents_label and b.x0 < BODY_COLUMN_MIN_X:
            continue
        kept.append(b)
    return kept


def order_content_blocks(blocks: list[Block]) -> list[Block]:
    """Reading order for two-column body: left column top-to-bottom, then right.

    Columns are split by the median x0 of the blocks on the page. Blocks
    with the same column are sorted by y0.
    """
    if not blocks:
        return []
    xs = sorted(b.x0 for b in blocks)
    mid_x = xs[len(xs) // 2]

    def column_index(b: Block) -> int:
        return 0 if b.x0 <= mid_x - 1 else 1

    return sorted(blocks, key=lambda b: (column_index(b), b.y0))


async def extract_pages(pdf_path: str) -> list[Page]:
    """Open the PDF and extract positioned text blocks per page."""
    try:
        doc = fitz.open(pdf_path)
        pages: list[Page] = []
        for i in range(doc.page_count):
            raw_blocks = doc[i].get_text("blocks")
            blocks: list[Block] = []
            for x0, y0, x1, y1, text, _bno, btype in raw_blocks:
                if btype != 0:
                    continue
                cleaned = normalize_block_text(text)
                if not cleaned:
                    continue
                blocks.append(Block(
                    page=i + 1, x0=float(x0), y0=float(y0),
                    x1=float(x1), y1=float(y1), text=cleaned,
                ))
            pages.append(Page(page=i + 1, blocks=blocks))
        doc.close()
        return pages
    except Exception as exc:
        raise RuntimeError(
            f"[pdf_parser.extract_pages pdf_path={pdf_path}] {exc}"
        ) from exc


async def extract_toc_entries(pages: list[Page]) -> list[TocEntry]:
    """Parse the dot-leader overall TOC (pp. 2-9) into tagged entries."""
    try:
        entries: list[TocEntry] = []
        current_part: str | None = None
        # Titles can wrap across several lines before the dot-leader + page
        # number line; accumulate fragments here until the tail arrives.
        pending: list[str] = []
        started = False

        for p in pages:
            page_has_leader = any(DOT_LEADER_RE.search(b.text) for b in p.blocks)
            # TOC spans a contiguous page range. Enter on first leader page,
            # exit on the first post-TOC page once `pending` has been flushed.
            if page_has_leader:
                started = True
            elif started and not pending:
                break
            elif not started:
                continue

            for block in p.blocks:
                for raw in block.text.splitlines():
                    line = raw.strip()
                    if is_noise_line(line):
                        continue
                    if line.lower() == CONTENTS_LABEL or line.lower() == "table of contents":
                        continue
                    if line in ("Page", "Section"):
                        continue

                    m_tail = TOC_ENTRY_TAIL_RE.match(line)
                    if m_tail:
                        # Tail line holds the final title fragment + page number.
                        pending.append(m_tail.group(1).strip())
                        full_title = normalize_text(" ".join(pending))
                        pending = []
                        parsed = classify_title(full_title)
                        if parsed is None:
                            continue
                        kind, code, clean = parsed
                        if kind == "part":
                            current_part = code
                        # Section codes encode the part in the first 3 digits
                        # (`160.103` → part `160`); fall back to the running
                        # part for subparts.
                        part_ctx = (
                            code if kind == "part"
                            else (code.split(".")[0] if kind == "section" else (current_part or ""))
                        )
                        entries.append(TocEntry(
                            part=part_ctx, type=kind,  # type: ignore[arg-type]
                            code=code, title=clean,
                            page=int(m_tail.group(2)),
                        ))
                        continue
                    pending.append(line)
        return entries
    except Exception as exc:
        raise RuntimeError(
            f"[pdf_parser.extract_toc_entries] {exc}"
        ) from exc


async def extract_chapter_contents(toc_entries: list[TocEntry]) -> list[ChapterContents]:
    """Partition the overall TOC by PART to get per-chapter contents.

    The overall TOC already enumerates every SUBPART and § section with its
    owning PART; grouping by `TocEntry.part` avoids re-parsing the visual
    sidebar, which has an idiosyncratic multi-column layout.
    """
    try:
        by_part: dict[str, list[TocEntry]] = {}
        for entry in toc_entries:
            if not entry.part:
                continue
            by_part.setdefault(entry.part, []).append(entry)
        return [ChapterContents(part=k, entries=v) for k, v in by_part.items()]
    except Exception as exc:
        raise RuntimeError(
            f"[pdf_parser.extract_chapter_contents] {exc}"
        ) from exc


async def extract_sections(pages: list[Page]) -> list[Section]:
    """Walk content blocks (sidebar + TOC filtered out) and emit one Section per §."""
    try:
        sections: list[Section] = []
        current_part: str | None = None
        current_subpart: str | None = None
        in_toc = True

        active_code: str | None = None
        active_title_parts: list[str] = []
        active_page: int | None = None
        active_body: list[str] = []
        collecting_title = False

        for p in pages:
            page_has_leader = any(DOT_LEADER_RE.search(b.text) for b in p.blocks)
            if page_has_leader:
                continue

            # Detect PART/SUBPART headers across the whole page first, before
            # the sidebar filter discards their left-column blocks on the
            # first-page-of-PART.
            for block in p.blocks:
                first_line = block.text.splitlines()[0].strip() if block.text else ""
                m_part = PART_RE.match(first_line)
                if m_part:
                    flush_section(sections, current_part, current_subpart,
                                  active_code, active_title_parts, active_page, active_body)
                    active_code = None
                    active_title_parts = []
                    active_body = []
                    active_page = None
                    collecting_title = False
                    current_part = m_part.group(1)
                    current_subpart = None
                    in_toc = False

            content_blocks = order_content_blocks(filter_content_blocks(p.blocks))

            for block in content_blocks:
                for raw in block.text.splitlines():
                    line = raw.strip()
                    if is_noise_line(line):
                        continue
                    if DOT_LEADER_RE.search(line):
                        continue

                    m_part = PART_RE.match(line)
                    if m_part:
                        flush_section(sections, current_part, current_subpart,
                                      active_code, active_title_parts, active_page, active_body)
                        active_code = None
                        active_title_parts = []
                        active_body = []
                        active_page = None
                        collecting_title = False
                        current_part = m_part.group(1)
                        current_subpart = None
                        in_toc = False
                        continue

                    m_subpart = SUBPART_RE.match(line)
                    if m_subpart:
                        flush_section(sections, current_part, current_subpart,
                                      active_code, active_title_parts, active_page, active_body)
                        active_code = None
                        active_title_parts = []
                        active_body = []
                        active_page = None
                        collecting_title = False
                        current_subpart = m_subpart.group(1)
                        continue

                    if in_toc:
                        continue

                    m_section = SECTION_RE.match(line)
                    if m_section and looks_like_section_header(m_section.group(2)):
                        flush_section(sections, current_part, current_subpart,
                                      active_code, active_title_parts, active_page, active_body)
                        active_code = m_section.group(1)
                        rest = m_section.group(2).strip()
                        active_title_parts = [rest]
                        active_page = p.page
                        active_body = []
                        collecting_title = not rest.endswith(".")
                        continue

                    if active_code is None:
                        continue

                    if collecting_title:
                        active_title_parts.append(line)
                        if line.endswith("."):
                            collecting_title = False
                        continue

                    active_body.append(line)

        flush_section(sections, current_part, current_subpart,
                      active_code, active_title_parts, active_page, active_body)
        return sections
    except Exception as exc:
        raise RuntimeError(
            f"[pdf_parser.extract_sections] {exc}"
        ) from exc


def flush_section(
    sections: list[Section],
    part: str | None,
    subpart: str | None,
    code: str | None,
    title_parts: list[str],
    page: int | None,
    body: list[str],
) -> None:
    """Emit the currently-accumulating section to `sections` if complete.

    No-op when any of `code` / `page` / `part` is missing — this happens at
    the very start of the document (before the first § header) and between
    PART/SUBPART transitions, and is expected.
    """
    if code is None or page is None or part is None:
        return
    title = normalize_text(" ".join(title_parts)).rstrip(".")
    body_text = normalize_text(" ".join(body))
    # Section text always carries the `§ code title.` header so chunks stay
    # self-describing even after the upstream splitter drops context.
    full_text = (
        f"§ {code} {title}. {body_text}".strip()
        if body_text
        else f"§ {code} {title}."
    )
    sections.append(Section(
        part=part,
        subpart=subpart,
        section_code=code,
        section_title=title,
        page=page,
        text=full_text,
    ))
