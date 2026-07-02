"""Backward-compatibility shim.

The QA Answer family (`AnswerWithEvidence`, `AnswerBase`, `TextAnswer`,
`AmountAnswer`, `DateAnswer`, `BooleanAnswer`, `TableAnswer`, `AddressAnswer`,
`ListAnswer`, `ANSWER_REGISTRY`, `GenerationResult`) and the Article 11
cross-reference loop schemas (`Citation`, `PendingReference`,
`ReferenceAwareAnswer`, `ResolvedReference`) moved to
`lib.generation.qa.schemas` in the 2026-06-01 refactor (every class
in this file is QA-intent ; audit at move time confirmed no other intent
imports them).

Old import paths kept working :

    from lib.generation.schemas import AnswerWithEvidence, TextAnswer, ...

New canonical import paths :

    from lib.generation.qa.schemas import AnswerWithEvidence, ...
    from lib.generation.qa     import AnswerWithEvidence, ...
    from lib.generation        import AnswerWithEvidence, ...
"""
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

__all__ = [
    "ANSWER_REGISTRY",
    "AddressAnswer",
    "AmountAnswer",
    "AnswerBase",
    "AnswerWithEvidence",
    "BooleanAnswer",
    "Citation",
    "DateAnswer",
    "GenerationResult",
    "ListAnswer",
    "PendingReference",
    "ReferenceAwareAnswer",
    "ResolvedReference",
    "TableAnswer",
    "TextAnswer",
]
