"""Pydantic output schemas for the QA-intent generation brick.

Moved from `lib.generation.schemas` to `lib.generation.qa.schemas`
in the 2026-06-01 refactor : every class in this file is QA-specific
(the Article 1 `AnswerWithEvidence`, the Article 8 typed Answer family,
the Article 11 cross-reference loop schemas). Audit at move time
confirmed no other intent imports them.

The schema is the contract : it forces the LLM to commit to verifiable
evidence spans and a confidence rather than free-form prose. Article 8
extends this with a family of typed Answer classes (one per
``answer_shape``) sharing `AnswerBase`'s self-assessment +
pipeline-feedback fields. Downstream Article 13 reads those feedback
fields to decide whether to iterate.

Layout :
- `AnswerWithEvidence` — Article 1's minimal schema (kept verbatim ;
  Article 8 introduces sibling typed Answers and does NOT replace this).
- `AnswerBase` — Article 8 §2.3 ; the shared self-assessment +
  pipeline-feedback fields.
- `TextAnswer`, `AmountAnswer`, `DateAnswer`, `BooleanAnswer`,
  `TableAnswer`, `AddressAnswer` — one per shape (Article 8 §2.4).
- `ListAnswer` — alias for `TextAnswer` (a list of free-text items).
- `ANSWER_REGISTRY` — shape label → Answer class lookup used by the
  dispatcher (Article 8 §3.4).
- `GenerationResult` — dataclass holding the LLM-facing `answer` plus the
  pipeline-only `meta` trace (kept off the LLM-facing schema so structured
  decoding's `additionalProperties: false` constraint stays satisfied).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from lib.generation.qa.items import (
    AddressItem,
    AmountItem,
    BooleanItem,
    DateItem,
    TableItem,
    TextItem,
)


# ---------------------------------------------------------------------------
# Article 1 — minimal verifiable answer
# ---------------------------------------------------------------------------

class AnswerWithEvidence(BaseModel):
    """Minimal verifiable answer schema: claim + evidence span + caveats.

    Carries the Article 8 feedback fields as optional extras with sensible
    defaults. The orchestrator (Article 14) reads them to decide whether to
    re-iterate; Article 1 callers don't populate them and the defaults
    behave like "the answer is final".

    No top-level verbatim ``quotes`` field: the cited text is uniquely
    determined by ``(start_page_num, start_line_num) .. (end_page_num,
    end_line_num)`` against ``line_df``. Anchored verbatim claims live
    on ``Span.quote`` inside the per-item schemas; validation reads them
    there (Article 8c).
    """
    answer: str = Field(..., description="Direct answer to the question, or NA if not found.")
    start_page_num: int | None = Field(..., description="Page where evidence starts.")
    start_line_num: int | None = Field(..., description="Line where evidence starts.")
    end_page_num: int | None = Field(..., description="Page where evidence ends.")
    end_line_num: int | None = Field(..., description="Line where evidence ends.")
    confidence: float = Field(..., ge=0.0, le=1.0)
    justification: str = Field(..., description="Why these lines support the answer.")
    caveats: list[str] = Field(default_factory=list)

    # ---- Article 8 feedback fields (read by Article 13's feedback loops) ----
    complete_answer_found: bool = Field(
        default=True,
        description=(
            "Set False whenever the provided lines cover only PART of what the "
            "question asks. Be conservative and self-consistent: if your answer "
            "or any caveat says something is missing, not stated in these lines, "
            "or only partially covered, OR if you assert a count (e.g. 'three "
            "types') but enumerate fewer, this MUST be False. True only when the "
            "lines fully answer the question. False triggers a deeper retrieval "
            "pass (vocabulary expansion) in the loop."
        ),
    )
    context_structured: bool = Field(
        default=True,
        description=(
            "False when the retrieved context looks scrambled (OCR garble, "
            "flattened table, broken column order). Triggers adaptive parsing."
        ),
    )
    llm_discovered_keywords: list[str] = Field(
        default_factory=list,
        description=(
            "Document wording the LLM noticed but the user did not use "
            "(e.g. user said 'deductible', document says 'excess')."
        ),
    )


# ---------------------------------------------------------------------------
# Article 8 §2.3 — shared self-assessment + pipeline-feedback base
# ---------------------------------------------------------------------------

class AnswerBase(BaseModel):
    """Self-assessment + pipeline-feedback fields shared by every typed Answer.

    The LLM populates these directly. The dispatcher (Article 13) and the
    orchestrator read them to decide whether to retry, expand, re-parse, or
    surface "not found".
    """
    extraction_method: Literal["verbatim", "computed", "inferred", "na"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    caveats: list[str] = Field(default_factory=list)
    answer_found: bool
    complete_answer_found: bool
    context_completeness_weak: float = Field(..., ge=0.0, le=1.0)
    context_structured: bool
    llm_discovered_keywords: list[str] = Field(default_factory=list)
    keywords_found: list[str] = Field(default_factory=list)
    conflicting_evidence: bool
    suggested_clarification: str | None = None


# ---------------------------------------------------------------------------
# Article 8 §2.4 — typed Answer family
# ---------------------------------------------------------------------------

class TextAnswer(AnswerBase):
    items: list[TextItem] = Field(default_factory=list)


class AmountAnswer(AnswerBase):
    items: list[AmountItem] = Field(default_factory=list)


class DateAnswer(AnswerBase):
    items: list[DateItem] = Field(default_factory=list)


class BooleanAnswer(AnswerBase):
    items: list[BooleanItem] = Field(default_factory=list)


class TableAnswer(AnswerBase):
    items: list[TableItem] = Field(default_factory=list)


class AddressAnswer(AnswerBase):
    items: list[AddressItem] = Field(default_factory=list)


# `ListAnswer` is the cardinality form of `TextAnswer` — same schema, just
# named differently when the caller wants to emphasise that the answer is a
# list rather than one piece of free text.
ListAnswer = TextAnswer


# ---------------------------------------------------------------------------
# Article 8 §3.4 — registry consulted by the dispatcher
# ---------------------------------------------------------------------------

ANSWER_REGISTRY: dict[str, type[AnswerBase]] = {
    "text":    TextAnswer,
    "amount":  AmountAnswer,
    "date":    DateAnswer,
    "boolean": BooleanAnswer,
    "table":   TableAnswer,
    "list":    ListAnswer,
    "address": AddressAnswer,
}


# ---------------------------------------------------------------------------
# Article 8 §2.5 — dispatcher's return wrapper
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    """Wrapper holding the LLM-facing `answer` plus the pipeline-only `meta` trace.

    Kept as a dataclass (NOT a Pydantic model) so the `meta: dict[str, Any]`
    free-form field never travels through `responses.parse`'s structured-output
    constraint (which requires every object schema to declare
    ``additionalProperties: false``). The dispatcher fills `meta` from the
    runtime context the model never sees ; `answer` is what the LLM returned.
    """
    answer: AnswerBase
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Article 11 — Cross-reference loop schemas
# ---------------------------------------------------------------------------

class Citation(BaseModel):
    """Line-level provenance for an answer.

    Carried by `ReferenceAwareAnswer.citations` ; each citation names the
    page-line span the LLM used and the retrieval channel that fetched it
    (`primary` for the original top-k pass, `reference` for a pass triggered
    by reference resolution, …).
    """
    page: int
    line_start: int
    line_end: int
    retrieved_via: str = Field(
        ...,
        description="Channel name : 'primary', 'reference', 'toc', 'keyword', ...",
    )


class PendingReference(BaseModel):
    """One unresolved pointer the LLM flagged in its first pass — Article 11 §3.

    The LLM populates this when the answer references a passage retrieval
    did not bring back. The orchestrator reads the list and routes the
    pipeline to `resolve_pending` for the second pass.
    """
    raw_text: str = Field(
        ...,
        description='As written : "Section 5.2", "Table 3 row (E)", "SP 800-161r1".',
    )
    ref_type: Literal["section", "table", "figure", "annex", "bib", "external"] = Field(
        ...,
        description="The category of the reference, used to pick the resolver.",
    )
    origin_page: int = Field(..., description="Page where the reference was mentioned.")
    origin_line: int = Field(..., description="Line where the reference was mentioned.")


class ReferenceAwareAnswer(BaseModel):
    """Generation schema with the two cross-reference feedback fields — Article 11 §3.

    Sits alongside the typed Answer family rather than extending `AnswerBase` :
    Article 11's narrative keeps the schema flat so the LLM sees one direct
    contract per pass. The orchestrator reads `answer_completeness` to decide
    whether to trigger a second pass, and walks `pending_references` to know
    what to resolve.
    """
    answer: str = Field(..., description="The prose answer.")
    citations: list[Citation] = Field(
        default_factory=list,
        description="Line-level provenance for the answer's claims.",
    )
    pending_references: list[PendingReference] = Field(
        default_factory=list,
        description="Unresolved pointers the LLM flagged ; the loop trigger.",
    )
    answer_completeness: Literal["complete", "references_unresolved", "partial"] = Field(
        ...,
        description=(
            "Routing signal the orchestrator reads. 'complete' returns the "
            "answer ; 'references_unresolved' triggers `resolve_pending` ; "
            "'partial' surfaces the best-effort answer with a caveat."
        ),
    )


class ResolvedReference(BaseModel):
    """The output of `resolve_pending` — one pending reference, resolved.

    The resolver classifies the pending reference and emits where to look
    next : a TOC entry, an object-registry hit, an external pointer that
    cannot be resolved in-corpus, or an LLM-guessed section.
    """
    pending: PendingReference
    resolution: Literal["toc", "object_registry", "external", "llm_guess", "unresolved"]
    target_page: int | None = Field(
        default=None,
        description="Page where the resolved target lives ; None for external/unresolved.",
    )
    target_section_id: str | None = Field(
        default=None,
        description="toc_df section_id when the resolution is via TOC.",
    )
    sub_selector: str | None = Field(
        default=None,
        description='Optional refinement, e.g. "row (E)" for "Table 3 row (E)".',
    )
    note: str = Field(default="", description="Free-form note (LLM rationale, external URL, ...).")
