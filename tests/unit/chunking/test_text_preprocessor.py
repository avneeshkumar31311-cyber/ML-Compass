"""Unit tests for normalize_text() (src/ml_compass/chunking/text_preprocessor.py)."""

import pytest

from src.ml_compass.chunking.text_preprocessor import normalize_text


# ---------------------------------------------------------------------------
# Line-ending normalisation
# ---------------------------------------------------------------------------


def test_normalize_text_converts_crlf_to_lf() -> None:
    """CRLF line endings are converted to LF."""
    result = normalize_text("Gradient Descent\r\nBackpropagation")
    assert "\r" not in result
    assert "Gradient Descent" in result
    assert "Backpropagation" in result


def test_normalize_text_converts_bare_cr_to_lf() -> None:
    """Bare CR line endings are converted to LF."""
    result = normalize_text("Line one\rLine two")
    assert "\r" not in result
    assert "Line one" in result
    assert "Line two" in result


def test_normalize_text_preserves_existing_lf() -> None:
    """LF-only line endings are left intact."""
    text = "First line\nSecond line"
    result = normalize_text(text)
    assert result == text


# ---------------------------------------------------------------------------
# Non-breaking and Unicode spaces
# ---------------------------------------------------------------------------


def test_normalize_text_replaces_non_breaking_space() -> None:
    """Non-breaking space (U+00A0) is replaced with a regular space."""
    result = normalize_text("f(x)\u00a0=\u00a0x\u00b2")
    assert "\u00a0" not in result
    assert "f(x)" in result


def test_normalize_text_replaces_unicode_hair_space() -> None:
    """Unicode hair space and similar characters are normalised."""
    # U+200A is a hair space within the _UNICODE_SPACES range.
    result = normalize_text("X_train\u200aand\u200ay_pred")
    assert "\u200a" not in result
    assert "X_train" in result
    assert "y_pred" in result


# ---------------------------------------------------------------------------
# Horizontal whitespace normalisation
# ---------------------------------------------------------------------------


def test_normalize_text_collapses_repeated_spaces() -> None:
    """Multiple consecutive spaces on a line are collapsed to one."""
    result = normalize_text("theta   =   0.01")
    assert "  " not in result
    assert "theta = 0.01" in result


def test_normalize_text_converts_tabs_to_space() -> None:
    """Tabs are replaced with a single space."""
    result = normalize_text("alpha\t=\t0.1")
    assert "\t" not in result
    assert "alpha" in result


def test_normalize_text_collapses_mixed_tabs_and_spaces() -> None:
    """Mixed tabs and spaces on a line are collapsed to a single space."""
    result = normalize_text("Loss:\t  0.42")
    assert "\t" not in result
    assert "  " not in result
    assert "Loss:" in result
    assert "0.42" in result


# ---------------------------------------------------------------------------
# Trailing whitespace
# ---------------------------------------------------------------------------


def test_normalize_text_strips_trailing_spaces_per_line() -> None:
    """Trailing spaces at the end of each line are removed."""
    text = "Backpropagation   \nActivation function   "
    result = normalize_text(text)
    for line in result.split("\n"):
        assert not line.endswith(" "), f"Trailing space found on line: {line!r}"


def test_normalize_text_strips_leading_and_trailing_outer_whitespace() -> None:
    """Leading and trailing whitespace around the full string is removed."""
    result = normalize_text("   Gradient Descent   ")
    assert result == "Gradient Descent"


# ---------------------------------------------------------------------------
# Blank-line handling
# ---------------------------------------------------------------------------


def test_normalize_text_collapses_triple_blank_lines_to_one() -> None:
    """Three or more consecutive blank lines are collapsed to one blank line (two newlines)."""
    text = "Paragraph one.\n\n\n\nParagraph two."
    result = normalize_text(text)
    assert "\n\n\n" not in result
    assert "Paragraph one." in result
    assert "Paragraph two." in result


def test_normalize_text_preserves_single_paragraph_break() -> None:
    """A single blank line (paragraph separator) is preserved."""
    text = "Section A.\n\nSection B."
    result = normalize_text(text)
    assert "\n\n" in result
    assert "Section A." in result
    assert "Section B." in result


def test_normalize_text_preserves_single_newline_within_paragraph() -> None:
    """A single newline within a paragraph is kept."""
    text = "Line one.\nLine two."
    result = normalize_text(text)
    assert "\n" in result
    assert "Line one." in result
    assert "Line two." in result


# ---------------------------------------------------------------------------
# Case preservation
# ---------------------------------------------------------------------------


def test_normalize_text_preserves_case() -> None:
    """Text is not lowercased; original case is preserved."""
    text = "Gradient Descent and Backpropagation."
    result = normalize_text(text)
    assert "Gradient" in result
    assert "Descent" in result
    assert "Backpropagation" in result
    assert result == result  # trivially true; real check: uppercase preserved
    assert "gradient" not in result  # no lowercasing


def test_normalize_text_preserves_mixed_case_identifiers() -> None:
    """Mixed-case ML identifiers like X_train and y_pred are unchanged."""
    text = "X_train and y_pred are common ML variable names."
    result = normalize_text(text)
    assert "X_train" in result
    assert "y_pred" in result


# ---------------------------------------------------------------------------
# Punctuation and technical content
# ---------------------------------------------------------------------------


def test_normalize_text_preserves_punctuation() -> None:
    """Periods, commas, colons, and brackets are unchanged."""
    text = "Loss: L(θ) = -Σ[y·log(ŷ)]."
    result = normalize_text(text)
    # Core punctuation characters must survive
    for ch in (":", "(", ")", "[", "]", ".", "-"):
        assert ch in result, f"Character {ch!r} was removed"


def test_normalize_text_preserves_mathematical_symbols() -> None:
    """Greek letters and mathematical operators survive normalisation."""
    text = "θ, α, β, Σ, f(x) = x² + 1"
    result = normalize_text(text)
    for symbol in ("θ", "α", "β", "Σ", "f(x)", "x²"):
        assert symbol in result, f"Symbol {symbol!r} was removed"


def test_normalize_text_preserves_hyphens() -> None:
    """Hyphens in compound technical terms are not removed."""
    text = "Back-propagation uses gradient-based optimization."
    result = normalize_text(text)
    assert "Back-propagation" in result
    assert "gradient-based" in result


def test_normalize_text_preserves_code_like_tokens() -> None:
    """Code-like identifiers (underscores, brackets) survive normalisation."""
    text = "model.fit(X_train, y_train, epochs=10, batch_size=32)"
    result = normalize_text(text)
    assert "X_train" in result
    assert "y_train" in result
    assert "batch_size=32" in result


def test_normalize_text_preserves_ml_terminology() -> None:
    """Core ML terms remain intact after normalisation."""
    terms = [
        "Gradient Descent",
        "Backpropagation",
        "Stochastic",
        "Regularization",
        "Overfitting",
        "Cross-Entropy",
    ]
    text = ". ".join(terms)
    result = normalize_text(text)
    for term in terms:
        assert term in result, f"Term {term!r} was lost"


# ---------------------------------------------------------------------------
# Empty / whitespace-only input
# ---------------------------------------------------------------------------


def test_normalize_text_returns_empty_string_for_empty_input() -> None:
    """An empty string input returns an empty string."""
    assert normalize_text("") == ""


def test_normalize_text_returns_empty_string_for_spaces_only() -> None:
    """Whitespace-only input returns an empty string."""
    assert normalize_text("     ") == ""


def test_normalize_text_returns_empty_string_for_newlines_only() -> None:
    """Newline-only input returns an empty string."""
    assert normalize_text("\n\n\n") == ""


def test_normalize_text_returns_empty_string_for_mixed_whitespace() -> None:
    """Mixed whitespace input returns an empty string."""
    assert normalize_text(" \t \r\n  ") == ""


# ---------------------------------------------------------------------------
# Idempotency / determinism
# ---------------------------------------------------------------------------


def test_normalize_text_is_idempotent() -> None:
    """Calling normalize_text twice on the same input produces the same result."""
    text = "  Stochastic\r\nGradient  Descent\n\n\n\nalpha\t=\t0.01  "
    first = normalize_text(text)
    second = normalize_text(first)
    assert first == second


def test_normalize_text_is_deterministic() -> None:
    """Repeated calls on identical input produce identical output."""
    text = "Loss function: L(θ) = MSE(y, ŷ).\n\nOptimizer: Adam."
    results = {normalize_text(text) for _ in range(5)}
    assert len(results) == 1
