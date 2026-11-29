"""Unit tests for generation models (src/ml_compass/generation/models.py)."""

from dataclasses import FrozenInstanceError

import pytest

from src.ml_compass.chunking.models import TextChunk
from src.ml_compass.generation.models import GroundedAnswer, SourceCitation
from src.ml_compass.retrieval.models import RetrievedChunk


def _sample_citation() -> SourceCitation:
    return SourceCitation(
        marker="[S1]",
        chunk_id="opt.pdf::p4::c1",
        source="opt.pdf",
        page_number=4,
        chunk_index=1,
    )


def _sample_retrieved() -> RetrievedChunk:
    return RetrievedChunk(
        id="opt.pdf::p4::c1",
        chunk=TextChunk(
            text="Gradient descent minimizes loss.",
            source="opt.pdf",
            page_number=4,
            chunk_index=1,
        ),
        rank=1,
        distance=0.18,
        similarity_score=0.82,
    )


def test_source_citation_valid_construction_and_immutability() -> None:
    """SourceCitation stores fields and is immutable."""
    citation = _sample_citation()
    assert citation.marker == "[S1]"
    assert citation.source == "opt.pdf"
    assert citation.page_number == 4
    assert citation.chunk_index == 1

    with pytest.raises(FrozenInstanceError):
        citation.page_number = 5  # type: ignore[misc]


def test_source_citation_rejects_invalid_fields() -> None:
    """Empty strings, booleans, and non-positive page/chunk numbers raise ValueError."""
    with pytest.raises(ValueError, match="marker"):
        SourceCitation("", "c1", "a.pdf", 1, 1)
    with pytest.raises(ValueError, match="page_number"):
        SourceCitation("[S1]", "c1", "a.pdf", 0, 1)
    with pytest.raises(ValueError, match="chunk_index"):
        SourceCitation("[S1]", "c1", "a.pdf", 1, True)  # type: ignore[arg-type]


def test_grounded_answer_valid_construction_and_immutability() -> None:
    """GroundedAnswer stores fields and rejects abstentions with citations."""
    citation = _sample_citation()
    retrieved = _sample_retrieved()
    answer = GroundedAnswer(
        question="What is gradient descent?",
        answer="Gradient descent minimizes loss [S1].",
        citations=(citation,),
        retrieved_chunks=(retrieved,),
        is_abstention=False,
        model_name="gemini-3.8-flash",
    )
    assert answer.citations == (citation,)
    assert answer.is_abstention is False

    with pytest.raises(FrozenInstanceError):
        answer.answer = "Changed"  # type: ignore[misc]

    with pytest.raises(ValueError, match="citations must be empty"):
        GroundedAnswer(
            question="What is gradient descent?",
            answer="Insufficient context.",
            citations=(citation,),
            retrieved_chunks=(retrieved,),
            is_abstention=True,
            model_name="gemini-3.8-flash",
        )

    with pytest.raises(ValueError, match="citations must not be empty"):
        GroundedAnswer(
            question="What is gradient descent?",
            answer="Gradient descent minimizes loss.",
            citations=(),
            retrieved_chunks=(retrieved,),
            is_abstention=False,
            model_name="gemini-3.8-flash",
        )

    with pytest.raises(ValueError, match="SourceCitation"):
        GroundedAnswer(
            question="What is gradient descent?",
            answer="Gradient descent minimizes loss [S1].",
            citations=("not-a-citation",),  # type: ignore[arg-type]
            retrieved_chunks=(retrieved,),
            is_abstention=False,
            model_name="gemini-3.8-flash",
        )

    with pytest.raises(ValueError, match="RetrievedChunk"):
        GroundedAnswer(
            question="What is gradient descent?",
            answer="Gradient descent minimizes loss [S1].",
            citations=(citation,),
            retrieved_chunks=("not-a-chunk",),  # type: ignore[arg-type]
            is_abstention=False,
            model_name="gemini-3.8-flash",
        )


def test_grounded_answer_accepts_out_of_order_valid_citations() -> None:
    """Citations appearing out of numerical order ([S2], [S1]) are accepted if provenance matches."""
    r1 = _sample_retrieved()
    r2 = RetrievedChunk(
        id="dl.pdf::p8::c2",
        chunk=TextChunk(
            text="Backpropagation computes gradients.",
            source="dl.pdf",
            page_number=8,
            chunk_index=2,
        ),
        rank=2,
        distance=0.25,
        similarity_score=0.75,
    )
    c1 = _sample_citation()
    c2 = SourceCitation("[S2]", "dl.pdf::p8::c2", "dl.pdf", 8, 2)

    answer = GroundedAnswer(
        question="Explain GD and backprop",
        answer="Backprop [S2] and GD [S1].",
        citations=(c2, c1),
        retrieved_chunks=(r1, r2),
        is_abstention=False,
        model_name="gemini-3.8-flash",
    )
    assert answer.citations == (c2, c1)


@pytest.mark.parametrize(
    "bad_citation",
    [
        SourceCitation("[S2]", "opt.pdf::p4::c1", "opt.pdf", 4, 1),  # out of range
        SourceCitation("S1", "opt.pdf::p4::c1", "opt.pdf", 4, 1),    # malformed
        SourceCitation("[S0]", "opt.pdf::p4::c1", "opt.pdf", 4, 1),  # malformed index 0
        SourceCitation("[S1]", "wrong.pdf::p4::c1", "opt.pdf", 4, 1),  # chunk_id mismatch
        SourceCitation("[S1]", "opt.pdf::p4::c1", "wrong.pdf", 4, 1),  # source mismatch
        SourceCitation("[S1]", "opt.pdf::p4::c1", "opt.pdf", 99, 1),   # page mismatch
        SourceCitation("[S1]", "opt.pdf::p4::c1", "opt.pdf", 4, 99),   # chunk_index mismatch
    ],
)
def test_grounded_answer_rejects_malformed_unknown_and_mismatched_citations(
    bad_citation: SourceCitation,
) -> None:
    """Malformed, out-of-range, or provenance-mismatched citations raise ValueError."""
    with pytest.raises(ValueError):
        GroundedAnswer(
            question="What is gradient descent?",
            answer="Gradient descent minimizes loss.",
            citations=(bad_citation,),
            retrieved_chunks=(_sample_retrieved(),),
            is_abstention=False,
            model_name="gemini-3.8-flash",
        )


def test_grounded_answer_rejects_duplicate_citation_markers() -> None:
    """Duplicate citation markers in GroundedAnswer.citations raise ValueError."""
    c1 = _sample_citation()
    with pytest.raises(ValueError, match="Duplicate citation marker"):
        GroundedAnswer(
            question="What is gradient descent?",
            answer="Gradient descent minimizes loss [S1].",
            citations=(c1, c1),
            retrieved_chunks=(_sample_retrieved(),),
            is_abstention=False,
            model_name="gemini-3.8-flash",
        )
