"""Chunking operations.

A chunk corresponds to a whole `§ N.NNN` section text. If that text is at
least twice the configured token budget, it is split into N equal parts
by sentences, where N is `ceil(section_tokens / max_chunk_tokens)`.

Token counts are computed with `tiktoken` using the configured encoding.
"""

import math
import re

import tiktoken

from algo.types import Chunk, Section


# End of a sentence: `.`, `!`, `?` followed by whitespace and a clause starter
# (capital letter, digit, `[`, `§`, or `(`). The lookbehind/lookahead keep the
# punctuation with the preceding sentence.
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[§(])")


async def split_into_sentences(text: str) -> list[str]:
    """Return a list of non-empty sentences from `text`."""
    try:
        parts = SENTENCE_SPLIT_RE.split(text.strip())
        return [p.strip() for p in parts if p.strip()]
    except Exception as exc:
        raise RuntimeError(f"[chunker.split_into_sentences] {exc}") from exc


async def partition_sentences(sentences: list[str], parts: int) -> list[list[str]]:
    """Partition `sentences` into `parts` contiguous groups of roughly equal size."""
    try:
        return partition_sentences_even(sentences, parts)
    except Exception as exc:
        raise RuntimeError(
            f"[chunker.partition_sentences parts={parts}] {exc}"
        ) from exc


def partition_sentences_even(sentences: list[str], parts: int) -> list[list[str]]:
    """Split `sentences` into `parts` contiguous groups with size differing by ≤1.

    The first `rem = n % parts` groups get one extra sentence, the rest get
    `base = n // parts`. Empty groups (happen when `parts > n`) are dropped,
    so the caller may receive fewer than `parts` groups.
    """
    n = len(sentences)
    base, rem = divmod(n, parts)
    groups: list[list[str]] = []
    i = 0
    for k in range(parts):
        size = base + (1 if k < rem else 0)
        groups.append(sentences[i:i + size])
        i += size
    return [g for g in groups if g]


async def build_chunks(
    sections: list[Section],
    max_chunk_tokens: int,
    encoding_name: str,
) -> list[Chunk]:
    """Materialize the final chunk list for the whole document.

    * If a section's body fits in a single chunk (`< 2 * max_chunk_tokens`),
      emit one `Chunk` with the section text.
    * Otherwise split the section into `ceil(tokens / max_chunk_tokens)`
      parts by sentences; prepend `§ code title` to every piece so each
      chunk keeps its hierarchical context.
    """
    try:
        # One encoder instance reused across all sections (BPE tables are heavy to load).
        enc = tiktoken.get_encoding(encoding_name)
        chunks: list[Chunk] = []
        ord_counter = 0
        for section in sections:
            tokens = len(enc.encode(section.text))
            path = f"\u00a7{section.section_code}"

            # Threshold is `2 * max_chunk_tokens`, not `max_chunk_tokens`:
            # splitting a slightly-over-budget section into two halves produces
            # chunks near the budget anyway, so the split adds noise without
            # real benefit.
            if tokens < 2 * max_chunk_tokens:
                chunks.append(Chunk(
                    ord=ord_counter, section_code=section.section_code,
                    section_title=section.section_title, path=path,
                    page=section.page, text=section.text,
                ))
                ord_counter += 1
                continue

            # At least 2 parts because the section is too big.
            sentences = await split_into_sentences(section.text)
            parts = max(2, math.ceil(tokens / max_chunk_tokens))
            groups = await partition_sentences(sentences, parts)

            # Prepend `§ code title` so each piece stays self-describing for
            # retrieval. Skip if the piece already starts with `§` (happens
            # when a sentence opens with the next subsection marker).
            header = f"\u00a7 {section.section_code} {section.section_title}."
            for group in groups:
                body = " ".join(group).strip()
                text = body if body.startswith("\u00a7") else f"{header} {body}"
                chunks.append(Chunk(
                    ord=ord_counter, section_code=section.section_code,
                    section_title=section.section_title, path=path,
                    page=section.page, text=text,
                ))
                ord_counter += 1
        return chunks
    except Exception as exc:
        raise RuntimeError(f"[chunker.build_chunks] {exc}") from exc
