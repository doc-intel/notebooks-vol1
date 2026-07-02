"""Generation — Brick 4 : filtered passages → typed JSON answer with citations.

Two layers, both shipped :

- **Article 1 minimal** : `AnswerWithEvidence` schema + `llm_answer_with_evidence`
  call. One LLM call, one structured answer with an evidence span.

- **Article 8 typed family** : a registry of typed Answer schemas (`TextAnswer`,
  `AmountAnswer`, `DateAnswer`, `BooleanAnswer`, `TableAnswer`, `AddressAnswer`)
  built on top of `AnswerBase`'s self-assessment + pipeline-feedback fields, with
  per-shape Items (`TextItem`, `AmountItem`, ...) wrapping the typed Values
  (`Amount`, `DateValue`, `TableValue`, `Address`, plus the shared `Span`). The
  dispatcher consults `ANSWER_REGISTRY` to pick the right Answer class per
  parsed-question shape ; `GenerationResult` is the dataclass envelope holding
  the LLM-facing answer alongside the pipeline-only meta trace.

The dispatcher itself (`build_system_prompt`, `build_user_prompt`, `generate`)
and the validator (`validate_answer`) remain inline in Article 8 for now ; they
will land in this module on a follow-up promotion.
"""

# Article 1 minimal — QA intent ; lives under generation/qa/ since the
# 2026-06-01 refactor (one subpackage per intent, mirroring pipeline/).
from lib.generation.qa.fields import (
    FIELDS_SYSTEM_PROMPT,
    FIELDS_USER_TEMPLATE,
    FieldsAnswer,
    FieldItem,
    llm_fields_extraction,
)
from lib.generation.qa.llm_answer_with_evidence import (
    ANSWER_SYSTEM_PROMPT,
    ANSWER_USER_TEMPLATE,
    llm_answer_with_evidence,
)

# Schemas, Items, Values (Article 8 typed family) — moved under generation/qa/
# in the 2026-06-01 refactor (every class here is QA-intent ; audit
# confirmed no other intent imports them). Top-level re-exports stay so
# `from lib.generation import AnswerWithEvidence` keeps working.
from lib.generation.qa.schemas import (
    AnswerWithEvidence,
    AnswerBase,
    TextAnswer,
    AmountAnswer,
    DateAnswer,
    BooleanAnswer,
    TableAnswer,
    AddressAnswer,
    ListAnswer,
    ANSWER_REGISTRY,
    GenerationResult,
    # Article 11 — cross-reference loop
    Citation,
    PendingReference,
    ReferenceAwareAnswer,
    ResolvedReference,
)
from lib.generation.qa.items import (
    TextItem,
    AmountItem,
    DateItem,
    BooleanItem,
    TableItem,
    AddressItem,
)
from lib.generation.qa.values import (
    Span,
    Amount,
    DateValue,
    TableValue,
    Address,
)

__all__ = [
    # Article 1 minimal
    "ANSWER_SYSTEM_PROMPT",
    "ANSWER_USER_TEMPLATE",
    "AnswerWithEvidence",
    "llm_answer_with_evidence",
    # Composite extraction (per-FIELD evidence)
    "FIELDS_SYSTEM_PROMPT",
    "FIELDS_USER_TEMPLATE",
    "FieldsAnswer",
    "FieldItem",
    "llm_fields_extraction",
    # Article 8 — base + Answer family + registry + result envelope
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
    # Article 11 — cross-reference loop
    "Citation",
    "PendingReference",
    "ReferenceAwareAnswer",
    "ResolvedReference",
]
