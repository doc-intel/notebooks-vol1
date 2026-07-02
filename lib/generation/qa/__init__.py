"""Generation — QA intent.

The generation brick for the question-answering intent. Article 1 ships
`llm_answer_with_evidence` as the minimal LLM call ; Article 8 introduces
the typed Answer family (`TextAnswer`, `AmountAnswer`, `DateAnswer`,
`BooleanAnswer`, `TableAnswer`, `AddressAnswer`) and the shape-dispatched
generator built on top of it ; Article 11 adds the cross-reference loop
schemas (`ReferenceAwareAnswer`, `PendingReference`, `ResolvedReference`).

The other generation intents are siblings :

  - `lib.generation.summarization`   (Article 11)
  - `lib.generation.translation`     (Volume 2)
  - `lib.generation.comparison`      (Volume 2)
  - `lib.generation.redaction`       (Volume 2 / B05)
  - `lib.generation.proofreading`    (Volume 2 / B01)

This subpackage holds, after the 2026-06-01 split :

  - `values.py`   — value primitives (`Span`, `Amount`, `DateValue`, `TableValue`, `Address`)
  - `items.py`    — per-shape `<X>Item` wrappers (`TextItem`, `AmountItem`, …)
  - `schemas.py`  — the Answer family + `ANSWER_REGISTRY` + cross-ref schemas
  - `llm_answer_with_evidence.py` — the Article 1 minimal LLM call
  - `composite.py` — per-FIELD evidence composite extraction (T_composite_per_field_evidence)
"""
from __future__ import annotations

from lib.generation.qa.fields import (
    FIELDS_SYSTEM_PROMPT,
    FIELDS_USER_TEMPLATE,
    FieldsAnswer,
    FieldItem,
    llm_fields_extraction,
)
from lib.generation.qa.items import (
    AddressItem,
    AmountItem,
    BooleanItem,
    DateItem,
    TableItem,
    TextItem,
)
from lib.generation.qa.llm_answer_with_evidence import (
    ANSWER_SYSTEM_PROMPT,
    ANSWER_USER_TEMPLATE,
    llm_answer_with_evidence,
)
from lib.generation.qa.schemas import (
    ANSWER_REGISTRY,
    AddressAnswer,
    AmountAnswer,
    AnswerBase,
    AnswerWithEvidence,
    BooleanAnswer,
    Citation,
    DateAnswer,
    GenerationResult,
    ListAnswer,
    PendingReference,
    ReferenceAwareAnswer,
    ResolvedReference,
    TableAnswer,
    TextAnswer,
)
from lib.generation.qa.values import (
    Address,
    Amount,
    DateValue,
    Span,
    TableValue,
)

__all__ = [
    # LLM call + prompts (Article 1 minimal)
    "ANSWER_SYSTEM_PROMPT",
    "ANSWER_USER_TEMPLATE",
    "llm_answer_with_evidence",
    # Composite extraction (per-FIELD evidence — T_composite_per_field_evidence)
    "FIELDS_SYSTEM_PROMPT",
    "FIELDS_USER_TEMPLATE",
    "FieldsAnswer",
    "FieldItem",
    "llm_fields_extraction",
    # Article 1 + 8 schemas
    "AnswerWithEvidence",
    "AnswerBase",
    "TextAnswer",
    "AmountAnswer",
    "DateAnswer",
    "BooleanAnswer",
    "TableAnswer",
    "AddressAnswer",
    "ListAnswer",
    "ANSWER_REGISTRY",
    "GenerationResult",
    # Article 11 — cross-reference loop
    "Citation",
    "PendingReference",
    "ReferenceAwareAnswer",
    "ResolvedReference",
    # Items (Article 8 §2.2)
    "TextItem",
    "AmountItem",
    "DateItem",
    "BooleanItem",
    "TableItem",
    "AddressItem",
    # Values (Article 8 §2.1)
    "Span",
    "Amount",
    "DateValue",
    "TableValue",
    "Address",
]
