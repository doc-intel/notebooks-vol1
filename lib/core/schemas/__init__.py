"""Pydantic schemas shared across bricks.

V1 ships :class:`DocContext` (typed projection on the parsing-summary
semantic zone) and :class:`PromptContext` (aggregator threaded through
every LLM brick).

V2 adds :class:`CorpusContext` — the deterministic aggregated view a
corpus (or a grouping subtree) of its member documents — and will plug
it into :class:`PromptContext` when the consumer wiring lands.
"""

from lib.core.schemas.corpus_context import (
    CorpusContext,
    build_user_facing_description,
)
from lib.core.schemas.doc_context import DocContext
from lib.core.schemas.prompt_context import PromptContext

__all__ = [
    "CorpusContext",
    "DocContext",
    "PromptContext",
    "build_user_facing_description",
]
