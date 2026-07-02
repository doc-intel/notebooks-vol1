"""Pydantic shape for the aggregated context of a corpus or grouping subtree.

The producer side (this module + `lib.corpus.build_corpus_context`)
aggregates per-document `parsing_summary` dicts into a single
:class:`CorpusContext`. The producer is deterministic, no LLM.

The consumer side (wiring into `parse_question` / `llm_answer_with_evidence`)
waits on V1 sibling tickets `code_user_prompt_convention` (`PromptContext`
aggregator) before the field can be threaded through prompt assembly. Until
then, the producer ships in isolation : the Pydantic, the aggregator, the
persistence, the user-facing description.

The same type covers two scopes :
- ``scope="corpus"`` : the whole corpus (root grouping).
- ``scope="grouping"`` : one grouping subtree. ``scope_id`` carries the
  grouping_id.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import ClassVar, Literal

from pydantic import BaseModel, Field


class CorpusContext(BaseModel):
    """Deterministic aggregated view of a corpus or grouping subtree.

    Every field is derived from the per-document ``parsing_summary`` dicts
    by :func:`lib.corpus.build_corpus_context.build_corpus_context`.
    No LLM is involved.
    """

    schema_version: Literal["1"] = "1"

    scope:    Literal["corpus", "grouping"] = "corpus"
    scope_id: str | None = Field(
        default=None,
        description="corpus_id when scope='corpus', grouping_id when scope='grouping'.",
    )
    name:     str | None = Field(
        default=None,
        description="Human label, e.g. 'ACME Renouvellement 2026'.",
    )

    n_docs:            int   = 0
    total_pages:       int   = 0
    avg_pages_per_doc: float = 0.0

    doc_types_distribution: dict[str, int] = Field(default_factory=dict)
    dominant_doc_type:      str | None     = None

    has_structured_subset: bool = Field(
        default=False,
        description=(
            "True when at least one document carries a TOC or a named object "
            "(table / figure / annex). Derived from parsing_summary fields "
            "`has_toc` and `n_named_objects`."
        ),
    )

    # ---------------------------------------------------------------------
    # Deferred fields — empty / None today, populated when per-doc producers
    # ship the underlying data. Kept on the schema so consumers can rely on
    # the keys being present and tests can pin the deferred surface.
    # ---------------------------------------------------------------------
    languages_distribution: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Per-doc language counts. Empty today : parsing_summary does not "
            "yet carry a `language` field. Wired by V1 ticket "
            "`code_user_prompt_convention` (DocContext)."
        ),
    )
    dominant_layout: str | None = Field(
        default=None,
        description="Empty today : no per-doc layout field in parsing_summary yet.",
    )
    vocabulary_signature: list[str] = Field(
        default_factory=list,
        description="Empty today : no per-doc vocabulary aggregation pipeline yet.",
    )
    time_range_start: date | None = Field(
        default=None,
        description="Empty today : no per-doc date extraction yet.",
    )
    time_range_end: date | None = Field(
        default=None,
        description="Empty today : no per-doc date extraction yet.",
    )

    built_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # ---------------------------------------------------------------------
    # Derived
    # ---------------------------------------------------------------------

    @property
    def multilingual(self) -> bool:
        """True when more than one language is represented. False today
        because :attr:`languages_distribution` is empty pending V1."""
        return len(self.languages_distribution) > 1

    # Keys serialised into the prompt-injected JSON. The user-facing fields
    # (``name``, ``scope``, ``scope_id``, ``schema_version``, ``built_at``)
    # are dropped — the model needs orientation signal, not identity.
    _PROMPT_JSON_KEYS: ClassVar[tuple[str, ...]] = (
        "n_docs",
        "total_pages",
        "doc_types_distribution",
        "dominant_doc_type",
        "languages_distribution",
        "dominant_layout",
        "has_structured_subset",
    )

    def as_prompt_json(self) -> str:
        """Serialise the corpus context as a compact JSON for prompt injection.

        Mirrors :meth:`DocContext.as_prompt_json` so the
        :func:`lib.core.prompts.render_context_block` helper treats
        every sub-context the same way. Drops fields whose value is
        ``None``, ``0`` for counters, or an empty dict / list — the
        injection should be ≤ ~300 tokens.
        """
        import json as _json

        payload: dict = {}
        for key in self._PROMPT_JSON_KEYS:
            value = getattr(self, key)
            if value is None:
                continue
            if isinstance(value, (dict, list)) and not value:
                continue
            if isinstance(value, (int, float)) and value == 0:
                continue
            payload[key] = value
        return _json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# User-facing description (consumed by V5 / V6 panels — "what's in this corpus")
# ---------------------------------------------------------------------------

_DOC_TYPE_LABELS_FR: dict[str, str] = {
    "resume":             "CV",
    "contract":           "contrat",
    "contract_amendment": "avenant",
    "invoice":            "facture",
    "academic_paper":     "paper",
    "memo":               "memo",
    "annual_report":      "rapport annuel",
    "unknown":            "doc",
}


def _pluralise(label: str, count: int) -> str:
    if count <= 1:
        return label
    return label + ("s" if not label.endswith("s") else "")


def build_user_facing_description(ctx: CorpusContext, *, lang: Literal["fr", "en"] = "fr") -> str:
    """Return the multi-line text the UI shows at the top of a corpus panel.

    Pure f-string assembly on the :class:`CorpusContext` fields — no LLM,
    no I/O. The output mirrors the example in the V2 ticket :

    ::

        Corpus "ACME Renouvellement 2026"
        52 documents · 487 pages au total · 9 pages par doc en moyenne
        Composition : 32 CVs · 12 contrats · 6 avenants · 2 emails
    """
    lines: list[str] = []
    header_prefix = "Corpus" if ctx.scope == "corpus" else "Grouping"
    name = f'"{ctx.name}"' if ctx.name else (ctx.scope_id or "")
    if name:
        lines.append(f"{header_prefix} {name}")
    else:
        lines.append(header_prefix)

    if ctx.n_docs == 0:
        lines.append("0 documents")
        return "\n".join(lines)

    stats_bits = [
        f"{ctx.n_docs} documents",
        f"{ctx.total_pages} pages au total" if lang == "fr" else f"{ctx.total_pages} pages total",
        (
            f"{ctx.avg_pages_per_doc:.1f} pages par doc en moyenne"
            if lang == "fr"
            else f"{ctx.avg_pages_per_doc:.1f} pages per doc on average"
        ),
    ]
    lines.append(" · ".join(stats_bits))

    if ctx.doc_types_distribution:
        labels = _DOC_TYPE_LABELS_FR if lang == "fr" else None
        composition_bits = []
        for doc_type, count in sorted(
            ctx.doc_types_distribution.items(), key=lambda kv: -kv[1]
        ):
            label = (labels.get(doc_type, doc_type) if labels else doc_type)
            composition_bits.append(f"{count} {_pluralise(label, count)}")
        lead = "Composition" if lang == "fr" else "Mix"
        lines.append(f"{lead} : " + " · ".join(composition_bits))

    if ctx.languages_distribution:
        lang_bits = [f"{k.upper()} ({v})" for k, v in ctx.languages_distribution.items()]
        lead = "Langues" if lang == "fr" else "Languages"
        lines.append(f"{lead} : " + ", ".join(lang_bits))

    if ctx.time_range_start and ctx.time_range_end:
        lead = "Période" if lang == "fr" else "Period"
        lines.append(f"{lead} : {ctx.time_range_start.isoformat()} → {ctx.time_range_end.isoformat()}")

    return "\n".join(lines)


__all__ = [
    "CorpusContext",
    "build_user_facing_description",
]
