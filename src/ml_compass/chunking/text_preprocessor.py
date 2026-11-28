"""Conservative text normalization for ML Compass chunking.

The goal is to clean extraction artefacts introduced by PyMuPDF
(such as carriage returns and non-breaking spaces) while keeping all
meaningful content intact: headings, punctuation, mathematical symbols,
hyphens, code-like identifiers, and technical terminology.

No text is lowercased, aggressively stripped, or semantically altered.
"""

import re


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Non-breaking space (U+00A0) and other Unicode horizontal space characters
# that should be normalised to a plain ASCII space.
_UNICODE_SPACES = re.compile(r"[\u00a0\u2000-\u200b\u202f\u205f\u3000]")

# Two or more consecutive blank lines collapsed to exactly two newlines
# (one blank line = one paragraph separator).
_EXCESSIVE_BLANK_LINES = re.compile(r"\n{3,}")

# Horizontal whitespace runs: tab plus any number of spaces/tabs but NOT
# newlines — normalised to a single space.
_HORIZONTAL_WHITESPACE = re.compile(r"[ \t]+")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Conservatively normalise a text string for downstream chunking.

    Transformations applied (in order):

    1. Normalise CRLF (``\\r\\n``) and bare CR (``\\r``) line endings to LF.
    2. Replace Unicode non-breaking and non-standard horizontal spaces with a
       plain ASCII space (U+0020).
    3. Normalise horizontal whitespace runs (tabs and repeated spaces) to a
       single space — applied per line to preserve indentation intent without
       inflating chunk sizes.
    4. Strip trailing horizontal whitespace from every line.
    5. Collapse three or more consecutive blank lines to exactly two newlines
       (preserving one blank-line paragraph separators).
    6. Strip leading and trailing whitespace from the whole string.

    What is intentionally **not** changed:

    - Case is preserved (no lowercasing).
    - Hyphens, en-dashes, and em-dashes are untouched.
    - Mathematical symbols, subscripts, superscripts, and Greek letters
      extracted as Unicode are kept.
    - Punctuation, brackets, and code-like tokens are kept.
    - Single blank lines (paragraph breaks) are kept.
    - Internal newlines within paragraphs are kept.

    Args:
        text: Raw text string, typically the ``text`` field of an
              ``ExtractedPage``.

    Returns:
        Normalised text string. Returns an empty string if ``text`` is
        empty or becomes empty after normalisation.
    """
    if not text:
        return ""

    # Step 1 — Normalise line endings.
    result = text.replace("\r\n", "\n").replace("\r", "\n")

    # Step 2 — Replace non-breaking / non-standard horizontal spaces.
    result = _UNICODE_SPACES.sub(" ", result)

    # Step 3 & 4 — Per-line: collapse horizontal whitespace, strip trailing.
    lines = result.split("\n")
    lines = [_HORIZONTAL_WHITESPACE.sub(" ", line).rstrip() for line in lines]
    result = "\n".join(lines)

    # Step 5 — Collapse 3+ consecutive newlines to 2 (one blank line).
    result = _EXCESSIVE_BLANK_LINES.sub("\n\n", result)

    # Step 6 — Strip outer whitespace.
    return result.strip()
