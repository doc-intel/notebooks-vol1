"""Aggregated context threaded into the user content of every LLM brick.

Why an aggregator
-----------------

V1 produces a per-document :class:`DocContext`. V2 adds a corpus-level
:class:`CorpusContext`. V6 adds a project-level ``ProjectContext``. Without
an aggregator, every LLM brick grows a separate kwarg per layer (``doc_context``,
``corpus_context``, ``project_context``, ...), and the signature churns every
time a new layer is added.

:class:`PromptContext` is that single typed kwarg. Bricks take one optional
``context: PromptContext | None = None``. The helper
:func:`lib.core.prompts.render_context_block` renders the non-``None``
sub-contexts as a compact JSON block injected at the head of the user content.

Field ordering is frozen now (``doc_context`` first, then ``corpus_context``,
then ``project_context``) so the V2 / V6 sessions only need to uncomment the
field they own ; no Pydantic migration, no signature churn.
"""
from __future__ import annotations

from pydantic import BaseModel

from lib.core.schemas.corpus_context import CorpusContext
from lib.core.schemas.doc_context import DocContext


class PromptContext(BaseModel):
    """All upstream context that flows into an LLM call.

    Every field is optional and defaults to ``None`` so a caller that does
    not yet have a given layer can still build the aggregator without
    knowing what V2 / V6 will add.
    """

    doc_context:    DocContext    | None = None
    corpus_context: CorpusContext | None = None    # V2 — wired 2026-06-04
    # project_context: ProjectContext | None = None  # V6 — reserved

    def is_empty(self) -> bool:
        """True when every sub-context is ``None`` — caller can skip injection."""
        return self.doc_context is None and self.corpus_context is None
        # When V6 lands ``project_context``, extend with `and project_context is None`.


__all__ = ["PromptContext"]
