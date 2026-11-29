"""Character-based text chunking with natural boundary preference.

Each page from the ingestion pipeline is chunked independently so
that every ``TextChunk`` carries unambiguous ``(source, page_number)``
provenance. Text from different pages is never merged.

Boundary preference order (highest to lowest):
  1. Paragraph boundary  (double newline: ``\\n\\n``)
  2. Line boundary       (single newline: ``\\n``)
  3. Sentence boundary   (``. ``, ``! ``, ``? `` followed by a space)
  4. Whitespace boundary (any single space)
  5. Hard character cut  (last resort — no clean boundary found)

Overlap is applied by back-tracking into the previous chunk's tail so
consecutive chunks share context, aiding retrieval without boundary loss.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.chunking.text_preprocessor import normalize_text

if TYPE_CHECKING:
    from src.ml_compass.ingestion.models import ExtractedPage


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

# Ordered split delimiters: each entry is (delimiter_string, include_delimiter).
# The delimiter is kept at the end of the left part when ``include_delimiter``
# is True (e.g. we keep sentence-ending punctuation with its sentence).
_BOUNDARY_DELIMITERS: tuple[tuple[str, bool], ...] = (
    ("\n\n", False),  # paragraph break — delimiter consumed
    ("\n", False),    # line break     — delimiter consumed
    (". ", True),     # sentence end   — keep ". " with the left part
    ("! ", True),
    ("? ", True),
    (" ", False),     # any whitespace — delimiter consumed
)


def _find_split_position(text: str, limit: int) -> int:
    """Return the best split index within ``text[:limit]``.

    Tries each boundary delimiter from highest to lowest priority. If none
    is found (or a delimiter only appears at index 0 with zero kept length),
    the hard character position ``limit`` is returned.

    Args:
        text:  The current text window to be split.
        limit: Maximum number of characters in the left part (exclusive).

    Returns:
        Positive index into ``text`` at which to split (exclusive end of left
        part), guaranteed to satisfy ``1 <= result <= limit`` when ``limit > 0``.
    """
    for delimiter, keep in _BOUNDARY_DELIMITERS:
        # Search backwards from the limit for the delimiter.
        idx = text.rfind(delimiter, 0, limit)
        if idx != -1:
            split_pos = idx + (len(delimiter) if keep else 0)
            if split_pos > 0:
                return split_pos
    # No clean boundary found — hard cut.
    return limit


def _align_overlap_start(text: str, start: int, end: int, candidate: int) -> int:
    """Adjust ``candidate`` (``end - chunk_overlap``) to a word boundary.

    When overlap is enabled, ``end - chunk_overlap`` can land inside a word.
    This helper prefers stepping backwards to the beginning of that word so
    the next chunk includes the complete word rather than a partial word.

    Invariants guaranteed:
    - Always returns a position strictly greater than ``start`` (forward progress).
    - Never returns a position beyond ``end`` (no text loss).
    - For continuous tokens with no whitespace in ``[start, end)``, falls back
      safely to ``candidate`` (or ``start + 1``) without inventing characters.
    """
    if candidate <= start:
        return start + 1

    # Already at whitespace (leading-whitespace skip will advance to next word)
    # or already at the exact first character of a word.
    if text[candidate].isspace() or text[candidate - 1].isspace():
        return candidate

    # Walk backwards to find the start of the word containing `candidate`.
    pos = candidate
    while pos > start and not text[pos - 1].isspace():
        pos -= 1

    # Found a word boundary strictly after `start` — include the complete word.
    if pos > start:
        return pos

    # No whitespace between `start` and `candidate` (e.g. a very long
    # continuous token). Try advancing forward to the next word boundary
    # before `end`; otherwise fall back to `candidate`.
    forward = candidate
    while forward < end and not text[forward].isspace():
        forward += 1
    while forward < end and text[forward].isspace():
        forward += 1
    if forward < end:
        return forward

    return candidate


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split ``text`` into a list of chunks of at most ``chunk_size`` chars.

    Consecutive chunks share up to ``chunk_overlap`` characters from the end
    of the preceding chunk to preserve cross-boundary context.

    The function is guaranteed to make forward progress on every iteration
    (the cursor always advances by at least 1 character), so infinite loops
    are impossible.

    Empty or whitespace-only splits are discarded.

    Args:
        text:          Preprocessed text to split.
        chunk_size:    Maximum characters per chunk.
        chunk_overlap: Characters of overlap between consecutive chunks.

    Returns:
        List of non-empty chunk strings, preserving order.
    """
    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        # Skip leading whitespace (e.g. after a consumed delimiter or overlap
        # landing on whitespace) so we do not waste chunk capacity or create
        # whitespace-only slices.
        while start < length and text[start].isspace():
            start += 1
        if start >= length:
            break

        end = min(start + chunk_size, length)

        if end == length:
            # We can reach the end of the text — take everything remaining.
            segment = text[start:end]
        else:
            # Search only within the current window so boundary offsets are
            # relative to text[start:end] and never exceed chunk_size.
            window = text[start:end]
            split_at_rel = _find_split_position(window, len(window))
            split_at = start + max(split_at_rel, 1)
            segment = text[start:split_at]
            end = split_at  # real end for next iteration

        segment = segment.strip()
        if segment:
            chunks.append(segment)

        if end >= length:
            break

        # Advance start, stepping back by overlap for context continuity.
        # When overlap > 0, align to a natural word boundary so chunks do not
        # begin mid-word. Ensure we always advance by at least 1.
        if chunk_overlap == 0:
            start = end
        else:
            start = _align_overlap_start(text, start, end, end - chunk_overlap)

    return chunks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chunk_pages(
    pages: Iterable[ExtractedPage],
    *,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
    document_id: str | None = None,
) -> tuple[TextChunk, ...]:
    """Preprocess and chunk an iterable of ``ExtractedPage`` objects.

    Each page is processed independently: its text is normalised, split into
    retrieval-sized segments, and wrapped in ``TextChunk`` dataclasses that
    carry the original ``source`` filename and ``page_number``. Chunks from
    different pages are never merged.

    ``chunk_index`` restarts at ``1`` for each new page.

    Pages whose text is empty or whitespace-only after normalisation are
    silently skipped (they carry no useful retrieval content).

    Args:
        pages:         Iterable of ``ExtractedPage`` objects, typically
                       ``PDFIngestionResult.pages``.
        chunk_size:    Maximum number of characters per chunk. Must be > 0.
        chunk_overlap: Number of characters of overlapping context shared
                       between consecutive chunks within the same page. Must
                       be >= 0 and < ``chunk_size``.

    Returns:
        An immutable ``tuple`` of ``TextChunk`` objects in document order
        (page order preserved; chunks within each page in text order).

    Raises:
        ValueError: If ``chunk_size <= 0``, ``chunk_overlap < 0``, or
                    ``chunk_overlap >= chunk_size``.

    Example::

        from src.ml_compass.ingestion import extract_pdf_pages
        from src.ml_compass.chunking import chunk_pages

        result = extract_pdf_pages("paper.pdf")
        chunks = chunk_pages(result.pages, chunk_size=1500, chunk_overlap=200)
        for chunk in chunks:
            print(chunk.source, chunk.page_number, chunk.chunk_index)
            print(chunk.text[:80])
    """
    # --- Configuration validation -------------------------------------------
    if chunk_size <= 0:
        raise ValueError(
            f"chunk_size must be greater than zero, got {chunk_size!r}."
        )
    if chunk_overlap < 0:
        raise ValueError(
            f"chunk_overlap must be non-negative, got {chunk_overlap!r}."
        )
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap!r}) must be smaller than "
            f"chunk_size ({chunk_size!r})."
        )

    # --- Chunking -----------------------------------------------------------
    all_chunks: list[TextChunk] = []

    for page in pages:
        normalized = normalize_text(page.text)

        # Skip pages that are blank after normalisation.
        if not normalized:
            continue

        # Pages shorter than chunk_size produce exactly one chunk.
        if len(normalized) <= chunk_size:
            all_chunks.append(
                TextChunk(
                    text=normalized,
                    source=page.source,
                    page_number=page.page_number,
                    chunk_index=1,
                    document_id=document_id,
                )
            )
            continue

        # Split longer pages into overlapping segments.
        segments = _split_text(normalized, chunk_size, chunk_overlap)

        for chunk_index, segment in enumerate(segments, start=1):
            all_chunks.append(
                TextChunk(
                    text=segment,
                    source=page.source,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    document_id=document_id,
                )
            )

    return tuple(all_chunks)
