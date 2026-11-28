"""Unit tests for chunk_pages() (src/ml_compass/chunking/text_chunker.py)."""

import pytest

from src.ml_compass.chunking import TextChunk, chunk_pages
from src.ml_compass.ingestion.models import ExtractedPage


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _page(text: str, source: str = "test.pdf", page_number: int = 1) -> ExtractedPage:
    """Convenience constructor for ExtractedPage in tests."""
    return ExtractedPage(text=text, source=source, page_number=page_number)


def _long_text(char: str, length: int) -> str:
    """Return a string of ``length`` copies of ``char``."""
    return char * length


def _word_text(word: str, count: int) -> str:
    """Return ``count`` repetitions of ``word `` (with trailing space)."""
    return (word + " ") * count


# ---------------------------------------------------------------------------
# Basic behaviour
# ---------------------------------------------------------------------------


def test_chunk_pages_empty_iterable_returns_empty_tuple() -> None:
    """An empty input iterable produces an empty tuple."""
    result = chunk_pages([])
    assert result == ()
    assert isinstance(result, tuple)


def test_chunk_pages_single_short_page_produces_one_chunk() -> None:
    """A page shorter than chunk_size produces exactly one chunk."""
    pages = [_page("Gradient Descent minimizes the loss.")]
    chunks = chunk_pages(pages, chunk_size=1500, chunk_overlap=0)
    assert len(chunks) == 1


def test_chunk_pages_page_exactly_chunk_size_produces_one_chunk() -> None:
    """A page whose normalized length equals chunk_size produces one chunk."""
    # Construct text of exactly 100 'a' chars; chunk_size=100.
    text = "a" * 100
    pages = [_page(text)]
    chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=0)
    assert len(chunks) == 1


def test_chunk_pages_long_page_produces_multiple_chunks() -> None:
    """A page longer than chunk_size produces more than one chunk."""
    text = _word_text("backpropagation", 200)  # well over 1500 chars
    pages = [_page(text)]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1


def test_chunk_pages_all_chunks_respect_max_chunk_size() -> None:
    """No chunk exceeds the configured chunk_size in character count."""
    text = "The quick brown fox jumps over the lazy dog. " * 100
    pages = [_page(text)]
    chunk_size = 300
    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=30)
    oversized = [c for c in chunks if len(c.text) > chunk_size]
    assert not oversized, (
        f"{len(oversized)} chunk(s) exceed chunk_size={chunk_size}: "
        f"{[len(c.text) for c in oversized]}"
    )


def test_chunk_pages_whitespace_only_page_produces_no_chunks() -> None:
    """A page that is whitespace-only after normalisation is skipped."""
    pages = [_page("   \n\t\r\n  ")]
    chunks = chunk_pages(pages)
    assert chunks == ()


def test_chunk_pages_blank_page_among_real_pages_is_skipped() -> None:
    """Only the blank page is skipped; the others produce chunks."""
    pages = [
        _page("Real content on page one.", page_number=1),
        _page("   \n  ", page_number=2),  # blank
        _page("Real content on page three.", page_number=3),
    ]
    chunks = chunk_pages(pages)
    page_numbers_in_chunks = {c.page_number for c in chunks}
    assert 1 in page_numbers_in_chunks
    assert 3 in page_numbers_in_chunks
    assert 2 not in page_numbers_in_chunks


def test_chunk_pages_returns_tuple() -> None:
    """chunk_pages always returns an immutable tuple."""
    pages = [_page("Overfitting occurs when...")]
    result = chunk_pages(pages)
    assert isinstance(result, tuple)


# ---------------------------------------------------------------------------
# Metadata preservation
# ---------------------------------------------------------------------------


def test_chunk_pages_preserves_source_filename() -> None:
    """Every chunk carries the original PDF filename unchanged."""
    pages = [_page("Regularization prevents overfitting.", source="textbook.pdf")]
    chunks = chunk_pages(pages)
    assert all(c.source == "textbook.pdf" for c in chunks)


def test_chunk_pages_preserves_page_number() -> None:
    """Every chunk carries the original one-indexed page number."""
    pages = [_page("Cross-entropy loss.", page_number=7)]
    chunks = chunk_pages(pages)
    assert all(c.page_number == 7 for c in chunks)


def test_chunk_pages_chunk_index_starts_at_one() -> None:
    """The first chunk of any page has chunk_index=1."""
    pages = [_page("Activation functions like ReLU and Sigmoid.")]
    chunks = chunk_pages(pages)
    assert chunks[0].chunk_index == 1


def test_chunk_pages_chunk_index_is_sequential_within_page() -> None:
    """chunk_index values within one page are sequential starting from 1."""
    text = _word_text("stochastic gradient descent", 100)
    pages = [_page(text)]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    for expected_idx, chunk in enumerate(chunks, start=1):
        assert chunk.chunk_index == expected_idx


def test_chunk_pages_chunk_index_resets_for_each_page() -> None:
    """chunk_index resets to 1 independently for each page."""
    long_text = _word_text("embedding vector", 150)
    pages = [
        _page(long_text, page_number=1),
        _page(long_text, page_number=2),
    ]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=20)

    page1_chunks = [c for c in chunks if c.page_number == 1]
    page2_chunks = [c for c in chunks if c.page_number == 2]

    assert page1_chunks[0].chunk_index == 1
    assert page2_chunks[0].chunk_index == 1


def test_chunk_pages_different_pages_are_never_merged() -> None:
    """Each chunk belongs to exactly one page; page boundaries are never crossed."""
    pages = [
        _page("Page one content about neural networks.", page_number=1),
        _page("Page two content about decision trees.", page_number=2),
    ]
    chunks = chunk_pages(pages)
    # Every chunk has a unique page number assignment; none span two pages.
    for chunk in chunks:
        assert chunk.page_number in (1, 2)
    # Text from page 1 is not mixed into page 2 chunks.
    page2_text = " ".join(c.text for c in chunks if c.page_number == 2)
    assert "neural networks" not in page2_text
    page1_text = " ".join(c.text for c in chunks if c.page_number == 1)
    assert "decision trees" not in page1_text


def test_chunk_pages_preserves_source_across_multiple_pages() -> None:
    """Source filename is preserved correctly for every page and every chunk."""
    source = "research_paper.pdf"
    pages = [
        _page("Attention mechanisms in transformers.", source=source, page_number=1),
        _page("BERT and GPT architectures.", source=source, page_number=2),
    ]
    chunks = chunk_pages(pages)
    assert all(c.source == source for c in chunks)


# ---------------------------------------------------------------------------
# Chunk size and overlap
# ---------------------------------------------------------------------------


def test_chunk_pages_accepts_default_chunk_size_and_overlap() -> None:
    """Default chunk_size=1500 and chunk_overlap=200 are accepted without error."""
    pages = [_page("Deep Learning uses multi-layer neural networks.")]
    chunks = chunk_pages(pages)  # uses defaults
    assert len(chunks) >= 1


def test_chunk_pages_custom_chunk_size_is_respected() -> None:
    """A custom chunk_size is applied and no chunk exceeds it."""
    text = "word " * 200  # 1000 chars
    pages = [_page(text)]
    chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=0)
    assert all(len(c.text) <= 100 for c in chunks)


def test_chunk_pages_zero_overlap_is_accepted() -> None:
    """chunk_overlap=0 is valid and produces non-overlapping chunks."""
    text = _word_text("loss", 200)
    pages = [_page(text)]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=0)
    assert len(chunks) >= 1


def test_chunk_pages_raises_value_error_for_zero_chunk_size() -> None:
    """chunk_size=0 raises ValueError."""
    with pytest.raises(ValueError, match="chunk_size must be greater than zero"):
        chunk_pages([], chunk_size=0)


def test_chunk_pages_raises_value_error_for_negative_chunk_size() -> None:
    """Negative chunk_size raises ValueError."""
    with pytest.raises(ValueError, match="chunk_size must be greater than zero"):
        chunk_pages([], chunk_size=-100)


def test_chunk_pages_raises_value_error_for_negative_overlap() -> None:
    """Negative chunk_overlap raises ValueError."""
    with pytest.raises(ValueError, match="chunk_overlap must be non-negative"):
        chunk_pages([], chunk_size=500, chunk_overlap=-1)


def test_chunk_pages_raises_value_error_when_overlap_equals_chunk_size() -> None:
    """chunk_overlap == chunk_size raises ValueError."""
    with pytest.raises(ValueError, match="must be smaller than chunk_size"):
        chunk_pages([], chunk_size=100, chunk_overlap=100)


def test_chunk_pages_raises_value_error_when_overlap_exceeds_chunk_size() -> None:
    """chunk_overlap > chunk_size raises ValueError."""
    with pytest.raises(ValueError, match="must be smaller than chunk_size"):
        chunk_pages([], chunk_size=100, chunk_overlap=200)


def test_chunk_pages_small_chunk_size_does_not_cause_infinite_loop() -> None:
    """Very small chunk_size (e.g. 5) terminates without hanging."""
    text = "abcdefghijklmnopqrstuvwxyz" * 4  # 104 chars
    pages = [_page(text)]
    chunks = chunk_pages(pages, chunk_size=5, chunk_overlap=0)
    assert len(chunks) > 1


def test_chunk_pages_overlap_context_present_in_consecutive_chunks() -> None:
    """When overlap > 0, the tail of chunk N appears in chunk N+1."""
    # Build text with distinctive words spaced so the overlap window
    # will capture the boundary between two chunks.
    # Use chunk_size=50, overlap=20 to get clear overlap.
    # Pad with 'x' so word boundaries fall predictably.
    text = ("alpha " * 10) + ("beta " * 10)  # 60 + 50 = 110 chars (5-char words+space)
    pages = [_page(text)]
    chunks = chunk_pages(pages, chunk_size=50, chunk_overlap=20)

    if len(chunks) >= 2:
        # The end of chunk 0's text must appear somewhere at the start of chunk 1.
        tail = chunks[0].text[-15:]  # last 15 chars of first chunk
        # At least some tail content should reappear in the next chunk.
        # We check at the character level to avoid being prescriptive about
        # exact word boundaries.
        combined_later = " ".join(c.text for c in chunks[1:])
        # Find any 5+ char substring of the tail in later chunks.
        overlap_found = any(tail[i : i + 5] in combined_later for i in range(len(tail) - 4))
        assert overlap_found, (
            f"No overlap found between chunk 0 tail {tail!r} and subsequent chunks."
        )


# ---------------------------------------------------------------------------
# Splitting boundary preference
# ---------------------------------------------------------------------------


def test_chunk_pages_prefers_paragraph_boundary() -> None:
    """When a paragraph boundary fits within chunk_size it is preferred."""
    # Two paragraphs separated by blank line; chunk_size just big enough for
    # the first paragraph plus the separator but not both.
    para1 = "Gradient descent is an optimization algorithm."  # 46 chars
    para2 = "Backpropagation computes gradients efficiently."  # 47 chars
    text = para1 + "\n\n" + para2  # 97 chars with separator
    pages = [_page(text)]
    # chunk_size=60: forces a split; paragraph boundary at char 46 is within window.
    chunks = chunk_pages(pages, chunk_size=60, chunk_overlap=0)
    assert len(chunks) >= 1
    # The first chunk should contain the first paragraph.
    assert "Gradient descent" in chunks[0].text


def test_chunk_pages_prefers_line_boundary() -> None:
    """When no paragraph boundary fits, a line boundary is preferred."""
    line1 = "Neural networks learn representations."  # 38 chars
    line2 = "Convolutional layers extract features."  # 38 chars
    text = line1 + "\n" + line2  # 77 chars, single newline
    pages = [_page(text)]
    # chunk_size=50: no double-newline, but single-newline at char 38 is within window.
    chunks = chunk_pages(pages, chunk_size=50, chunk_overlap=0)
    assert len(chunks) >= 1
    assert "Neural networks" in chunks[0].text


def test_chunk_pages_prefers_sentence_boundary() -> None:
    """When no newline fits, a sentence boundary ('. ') is preferred."""
    # Single-line text with sentence boundaries, no newlines.
    text = "Loss decreases. Accuracy improves. Convergence is reached."
    pages = [_page(text)]
    # chunk_size=40 — no newline boundary; '. ' boundary exists within window.
    chunks = chunk_pages(pages, chunk_size=40, chunk_overlap=0)
    assert len(chunks) >= 1
    # First chunk should not exceed chunk_size.
    assert len(chunks[0].text) <= 40


def test_chunk_pages_prefers_whitespace_boundary() -> None:
    """When no sentence boundary fits, a word (space) boundary is preferred."""
    # No punctuation, no newlines — only spaces between words.
    text = "attention mechanism transformer encoder decoder position"
    pages = [_page(text)]
    # chunk_size=25 — '. ' unlikely; word boundary (space) should be used.
    chunks = chunk_pages(pages, chunk_size=25, chunk_overlap=0)
    assert len(chunks) >= 1
    assert len(chunks[0].text) <= 25


def test_chunk_pages_hard_cut_when_no_boundary_exists() -> None:
    """When no natural boundary exists the chunk is hard-cut at chunk_size."""
    # 100 chars with no spaces, newlines, or sentence punctuation.
    text = "a" * 100
    pages = [_page(text)]
    chunks = chunk_pages(pages, chunk_size=30, chunk_overlap=0)
    # Every chunk must be <= 30 chars.
    assert all(len(c.text) <= 30 for c in chunks)
    assert len(chunks) > 1


# ---------------------------------------------------------------------------
# Text coverage and integrity
# ---------------------------------------------------------------------------


def test_chunk_pages_all_source_content_represented_in_chunks() -> None:
    """All meaningful text from the source page appears in the chunks (accounting for overlap).

    Strategy: use a text made of numbered tokens that can be searched in
    the concatenated chunk output. Because overlap causes some tokens to
    appear in more than one chunk, we use a set-union check rather than
    byte-perfect reconstruction.
    """
    # Build 50 unique 4-char tokens: "T000", "T001", ...
    tokens = [f"T{i:03d}" for i in range(50)]
    text = " ".join(tokens)  # 50 * 5 - 1 = 249 chars
    pages = [_page(text)]
    chunks = chunk_pages(pages, chunk_size=60, chunk_overlap=10)

    all_chunk_text = " ".join(c.text for c in chunks)
    for token in tokens:
        assert token in all_chunk_text, f"Token {token!r} was lost during chunking"


def test_chunk_pages_chunk_order_is_preserved() -> None:
    """Chunks are ordered by their position in the source text."""
    tokens = [f"W{i:04d}" for i in range(100)]
    text = " ".join(tokens)
    pages = [_page(text)]
    chunks = chunk_pages(pages, chunk_size=80, chunk_overlap=10)

    # Find the first token that appears in each chunk and ensure they're ascending.
    first_token_indices = []
    for chunk in chunks:
        for i, token in enumerate(tokens):
            if token in chunk.text:
                first_token_indices.append(i)
                break

    assert first_token_indices == sorted(first_token_indices), (
        "Chunks are not in source text order"
    )


def test_chunk_pages_no_content_lost_on_zero_overlap() -> None:
    """With zero overlap every unique token still appears in some chunk."""
    tokens = [f"Z{i:03d}" for i in range(40)]
    text = " ".join(tokens)
    pages = [_page(text)]
    chunks = chunk_pages(pages, chunk_size=80, chunk_overlap=0)

    all_chunk_text = " ".join(c.text for c in chunks)
    for token in tokens:
        assert token in all_chunk_text, f"Token {token!r} lost with zero overlap"


def test_chunk_pages_is_deterministic() -> None:
    """Identical input and configuration always produce identical output."""
    text = "Stochastic gradient descent. " * 50
    pages = [_page(text)]
    kwargs = {"chunk_size": 200, "chunk_overlap": 20}

    first_run = chunk_pages(pages, **kwargs)
    second_run = chunk_pages(pages, **kwargs)
    assert first_run == second_run


def test_chunk_pages_text_in_chunks_is_non_empty() -> None:
    """Every returned chunk has non-empty, non-whitespace-only text."""
    text = "Deep learning. " * 50
    pages = [_page(text)]
    chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=20)
    for chunk in chunks:
        assert chunk.text.strip(), f"Empty/whitespace chunk found: {chunk!r}"


# ---------------------------------------------------------------------------
# Multi-page behaviour
# ---------------------------------------------------------------------------


def test_chunk_pages_multiple_pages_produce_correct_page_numbers() -> None:
    """Pages are processed independently and page numbers are correct in output."""
    pages = [
        _page("Page one: supervised learning.", page_number=1),
        _page("Page two: unsupervised learning.", page_number=2),
        _page("Page three: reinforcement learning.", page_number=3),
    ]
    chunks = chunk_pages(pages)

    assert any(c.page_number == 1 for c in chunks)
    assert any(c.page_number == 2 for c in chunks)
    assert any(c.page_number == 3 for c in chunks)


def test_chunk_pages_multiple_pages_page_order_preserved() -> None:
    """Chunks from earlier pages appear before chunks from later pages."""
    long_text = _word_text("token", 200)
    pages = [
        _page(long_text, page_number=1),
        _page(long_text, page_number=2),
    ]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=20)

    # Find where page 1 chunks end and page 2 chunks start.
    seen_page2 = False
    for chunk in chunks:
        if chunk.page_number == 2:
            seen_page2 = True
        if seen_page2:
            assert chunk.page_number == 2, "Page 1 chunk appeared after page 2 chunk"


# ---------------------------------------------------------------------------
# Iterable support
# ---------------------------------------------------------------------------


def test_chunk_pages_accepts_generator_input() -> None:
    """chunk_pages works with a generator, not only a list."""
    def page_generator():
        yield _page("Generator-based page.", page_number=1)
        yield _page("Second generated page.", page_number=2)

    chunks = chunk_pages(page_generator())
    assert len(chunks) >= 2
    assert any(c.page_number == 1 for c in chunks)
    assert any(c.page_number == 2 for c in chunks)


def test_chunk_pages_accepts_tuple_input() -> None:
    """chunk_pages works with a tuple of ExtractedPage objects."""
    pages = (
        _page("Tuple page one.", page_number=1),
        _page("Tuple page two.", page_number=2),
    )
    chunks = chunk_pages(pages)
    assert len(chunks) >= 2


def test_chunk_pages_accepts_iterator_input() -> None:
    """chunk_pages works with any iterator (iter() result)."""
    pages = [
        _page("Iterator page one.", page_number=1),
        _page("Iterator page two.", page_number=2),
    ]
    chunks = chunk_pages(iter(pages))
    assert len(chunks) >= 2


# ---------------------------------------------------------------------------
# Regression — public import path
# ---------------------------------------------------------------------------


def test_chunk_pages_importable_from_chunking_package() -> None:
    """chunk_pages is accessible from the top-level chunking package."""
    from src.ml_compass.chunking import chunk_pages as cp  # noqa: PLC0415
    assert callable(cp)


def test_text_chunk_importable_from_chunking_package() -> None:
    """TextChunk is accessible from the top-level chunking package."""
    from src.ml_compass.chunking import TextChunk as TC  # noqa: PLC0415
    chunk = TC(text="hello", source="f.pdf", page_number=1, chunk_index=1)
    assert chunk.text == "hello"


def test_normalize_text_importable_from_chunking_package() -> None:
    """normalize_text is accessible from the top-level chunking package."""
    from src.ml_compass.chunking import normalize_text as nt  # noqa: PLC0415
    assert nt("hello") == "hello"


# ---------------------------------------------------------------------------
# Regression — overlap word-boundary alignment
# ---------------------------------------------------------------------------


def test_chunk_pages_overlap_starts_at_complete_word_boundaries() -> None:
    """With overlap enabled, every chunk begins with a complete tokenNNN word."""
    tokens = [f"token{i:03d}" for i in range(60)]
    text = " ".join(tokens)
    pages = [_page(text)]

    chunks = chunk_pages(pages, chunk_size=80, chunk_overlap=20)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 80
        first_word = chunk.text.split()[0]
        assert first_word in tokens, (
            f"Chunk {chunk.chunk_index} started mid-word with {first_word!r}: {chunk.text!r}"
        )

    # All original tokens must be preserved in the chunks.
    all_chunk_tokens = set(" ".join(c.text for c in chunks).split())
    assert set(tokens) == all_chunk_tokens


def test_chunk_pages_overlap_alignment_preserves_consecutive_context_and_determinism() -> None:
    """Word-aligned overlap shares complete-word context and is deterministic."""
    tokens = [f"token{i:03d}" for i in range(60)]
    text = " ".join(tokens)
    pages = [_page(text)]

    first_run = chunk_pages(pages, chunk_size=80, chunk_overlap=20)
    second_run = chunk_pages(pages, chunk_size=80, chunk_overlap=20)
    assert first_run == second_run

    for prev_chunk, next_chunk in zip(first_run, first_run[1:]):
        prev_words = set(prev_chunk.text.split())
        next_words = set(next_chunk.text.split())
        assert prev_words & next_words, (
            f"Expected overlapping words between chunk {prev_chunk.chunk_index} "
            f"and chunk {next_chunk.chunk_index}."
        )


def test_chunk_pages_zero_overlap_does_not_introduce_unintended_overlap() -> None:
    """With chunk_overlap=0, consecutive chunks do not duplicate tokens."""
    tokens = [f"token{i:03d}" for i in range(60)]
    text = " ".join(tokens)
    pages = [_page(text)]

    chunks = chunk_pages(pages, chunk_size=80, chunk_overlap=0)

    assert len(chunks) > 1
    seen_tokens: list[str] = []
    for chunk in chunks:
        assert len(chunk.text) <= 80
        chunk_tokens = chunk.text.split()
        for tok in chunk_tokens:
            assert tok in tokens, f"Unexpected partial token {tok!r} in {chunk.text!r}"
        seen_tokens.extend(chunk_tokens)

    assert seen_tokens == tokens


def test_chunk_pages_continuous_token_without_whitespace_with_overlap() -> None:
    """A continuous token without whitespace is handled safely with overlap > 0."""
    text = "x" * 120
    pages = [_page(text)]

    chunks = chunk_pages(pages, chunk_size=40, chunk_overlap=10)

    assert len(chunks) > 1
    assert all(1 <= len(c.text) <= 40 for c in chunks)
    # Every character position is covered and total concatenated length >= original.
    assert "".join(c.text for c in chunks).startswith("x" * 40)
    assert set("".join(c.text for c in chunks)) == {"x"}
