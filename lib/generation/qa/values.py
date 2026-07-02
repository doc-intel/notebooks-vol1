"""Value primitives for the QA typed-answer family — Article 8 §2.1.

Moved from `lib.generation.values` to `lib.generation.qa.values`
in the 2026-06-01 refactor : these classes are part of the QA-intent
generation pipeline (they back the typed `Answer.items` of Article 8) and
belong inside the QA subpackage. Audit at move time confirmed no other
intent (summarization, comparison, redaction, translation, proofreading)
imports them.

Each ``<Value>`` class is the structured representation of one answer
**type**, the value axis of Article 6's parsed question. Downstream code
never re-parses a string : an `Amount` carries `(value, currency, unit)` ;
a `DateValue` carries both the ISO normalisation and the original phrasing
as it appeared in the document. The companion `Span` carries one
contiguous evidence range with an optional verbatim quote.

The Item wrappers in `items.py` bundle each Value with its evidence Spans.
The Answer classes in `schemas.py` collect a `list[Item]` plus the shared
`AnswerBase` self-assessment + pipeline-feedback fields.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class Span(BaseModel):
    """A contiguous range of supporting lines, with an optional verbatim quote.

    ``page_start`` / ``page_end`` are optional for backward compatibility :
    the original line-only spans (single-page or globally-numbered docs)
    still validate. The composite extraction path (Article 8 §8.x,
    ``generation/qa/fields.py``) requires both to be populated so the
    app can highlight the exact page+line range that supports each field.
    """
    page_start: int | None = Field(
        default=None,
        description="First page of this span (1-based). None for line-only spans.",
    )
    page_end: int | None = Field(
        default=None,
        description="Last page of this span (1-based). None for line-only spans.",
    )
    line_start: int = Field(..., description="First line of this span, 0 if NA.")
    line_end:   int = Field(..., description="Last line of this span, 0 if NA.")
    quote: str | None = Field(
        None,
        description=(
            "Verbatim snippet from these lines. Validation-only: the cited "
            "text itself is reconstructable from line_df + (page_start, "
            "line_start..line_end), so this field is NOT a duplicate "
            "payload. It exists so the validator can detect paraphrase-"
            "while-pretending-to-quote (Article 8c §3): the model's claim "
            "of what's verbatim, checked against what actually sits in "
            "the cited lines."
        ),
    )


class Amount(BaseModel):
    """Monetary or numeric value with explicit currency and unit."""
    value: float
    currency: str = Field(..., description="ISO 4217 code: 'EUR', 'USD', 'GBP', ...")
    unit: str | None = Field(None, description="e.g. 'per claim', 'per month'.")


class DateValue(BaseModel):
    """Date carrying both ISO normalisation and the document's original phrasing."""
    iso: str = Field(..., description="ISO 8601 date: 'YYYY-MM-DD'.")
    original: str = Field(..., description="The phrasing as written in the document.")


class TableValue(BaseModel):
    """A genuine 2D table, not pipe-separated text."""
    headers: list[str]
    rows: list[list[str]]


class Address(BaseModel):
    """Postal address broken into four explicit fields."""
    street: str
    postal_code: str
    city: str
    country: str
