"""Typed projection over the semantic zone of ``parsing_summary``.

Background — the 2026-06-04 folding decision
--------------------------------------------

The original :class:`DocContext` Pydantic was deleted (cf. addendum of
fields folded into the dict ``parsing_summary`` that every PDF engine
produces alongside the per-row tables. The parsing brick still owns one
artefact, not two.

This module reintroduces :class:`DocContext` as a **typed projection** on
top of that dict — created on the fly by :meth:`DocContext.from_parsing_summary`,
threaded through the LLM bricks via :class:`PromptContext`, never persisted.
No ``doc_context.json`` on disk. The dict stays the source of truth ; the
Pydantic is the consumer-side surface so the bricks can rely on a stable
typed shape instead of poking dict keys.

V2 will add a sibling :class:`CorpusContext` projection over the aggregated
corpus summary ; V6 will add :class:`ProjectContext` ; both flow through
the same :class:`PromptContext` aggregator.
"""
from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, Field


class DocContext(BaseModel):
    """Document-level context the LLM bricks consume.

    Created on the fly from the ``parsing_summary`` dict produced by the
    parsing brick. The four fields are the semantic zone of that dict ;
    every other zone (mechanics, layout, routing) is intentionally absent
    so the JSON injected in the user content stays compact (≤ 200 tokens).
    """

    schema_version: Literal["1"] = "1"

    doc_type: str | None = Field(
        default=None,
        description="Coarse document family (resume / contract / "
                    "academic_paper / invoice / memo / annual_report / "
                    "contract_amendment / unknown). Heuristic from parsing.",
    )
    n_pages: int | None = Field(
        default=None,
        description="Page count of the document.",
    )
    typical_fields: list[str] = Field(
        default_factory=list,
        description="Field names a question about a document of this type "
                    "is most likely to target (e.g. ['name', 'email', ...] "
                    "for a resume). Looked up from doc_type. Empty list when "
                    "the doc_type is unknown.",
    )
    summary: str | None = Field(
        default=None,
        description="Short factual paragraph describing the document, built by "
                    "one cached LLM call against the first pages plus the TOC "
                    "(lib.parsing.pdf.build_summary). None when "
                    "summarization is skipped or the call is unavailable.",
    )

    # The keys we read out of ``parsing_summary``. Kept here so the
    # contract is documented once, on the consumer side. ``ClassVar`` so
    # Pydantic does not try to interpret it as a model field.
    _PARSING_SUMMARY_KEYS: ClassVar[tuple[str, ...]] = (
        "doc_type",
        "n_pages",
        "typical_fields",
        "summary",
    )

    @classmethod
    def from_parsing_summary(cls, parsing_summary: dict | None) -> "DocContext | None":
        """Project the four semantic fields out of ``parsing_summary``.

        Returns ``None`` when the input is ``None`` or carries none of the
        four keys with a non-empty value — so the caller can pass the
        result through to :class:`PromptContext` without an explicit guard.

        Empty lists and ``None`` field values are dropped : the projection
        is meant to be compact (consumer-side helper trims tokens too).
        """
        if not parsing_summary:
            return None
        payload: dict = {}
        for key in cls._PARSING_SUMMARY_KEYS:
            value = parsing_summary.get(key)
            if value is None:
                continue
            if isinstance(value, list) and not value:
                continue
            payload[key] = value
        if not payload:
            return None
        return cls(**payload)

    def as_prompt_json(self) -> str:
        """Serialise the doc-context as a compact JSON string.

        Drops ``schema_version`` (internal, not informative to the model)
        and any field still at its default (``None`` / empty list) so the
        token count stays minimal.
        """
        import json as _json

        payload: dict = {}
        for key in self._PARSING_SUMMARY_KEYS:
            value = getattr(self, key)
            if value is None:
                continue
            if isinstance(value, list) and not value:
                continue
            payload[key] = value
        return _json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


__all__ = ["DocContext"]
