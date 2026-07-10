"""Question parsing — Brick 2: turn the raw question into a structured object.

Article 1 keeps a single field, `keywords`: 3 to 5 short phrases the document
is likely to use. The minimal retriever (`lib.retrieval.retrieve_pages`)
takes this list as input. Article 6 enriches the schema with intent,
decomposition, and `expected_answer_shape`.

Prompt assembly (cf. tickets ``code_system_prompt_convention.md`` and
``code_user_prompt_convention.md``) :

* ``PARSE_QUESTION_SYSTEM_PROMPT`` — fixed system message (the role, the
  extraction rules, the examples). Cached across calls by the LLM
  provider's prompt cache. Override via the kwarg ``system_prompt``.

* ``PARSE_QUESTION_USER_TEMPLATE`` — user-message template with two
  placeholders : ``{context_block}`` (rendered from ``PromptContext`` by
  ``lib.core.prompts.render_context_block``) and ``{question}``.
  Override via the kwarg ``user_template``.

The legacy kwarg ``parsing_summary: dict`` is replaced by
``context: PromptContext | None``. The caller (``pipeline.qa.pdf.pdf_qa``)
projects the parsing-summary dict through :meth:`DocContext.from_parsing_summary`
before the call.
"""
from __future__ import annotations

from openai import OpenAI
from pydantic import BaseModel, Field

from lib.core.llm import llm_parse
from lib.core.prompts import render_context_block
from lib.core.schemas import PromptContext


class RetrievalQuery(BaseModel):
    """The retrieval-side view of a parsed question.

    Article 6 introduces this nested object; the dispatcher (Article 14)
    reads `section_hint` and `layout_hint` to decide which patterns to fire.
    All fields default to empty / None so Article 1 callers can ignore them.
    """
    main_query: str | None = None
    rewrites: list[str] = Field(default_factory=list)
    anchor_keywords: list[str] = Field(
        default_factory=list,
        description="Stable terms preserved across iterations. The feedback "
                    "loop (Article 13) augments but never replaces these.",
    )
    section_hint: str | None = Field(
        default=None,
        description="A section name or number the question targets (e.g. '5.4').",
    )
    layout_hint: str | None = Field(
        default=None,
        description="A layout element the question targets ('table', 'figure', "
                    "'glossary'); flips the dispatcher's two-hop pattern on.",
    )


class StructuralHints(BaseModel):
    """Operator-side structural hints carried by the question phrasing.

    The user-phrasing-controls-pipeline pattern : when a feature can be
    expressed in natural language inside the question, V1 carries it via
    this object rather than adding a new flag / kwarg / chunk_strategy.
    Article 8 § 8.8 documents the short-doc case (CV, single-page invoice)
    where the operator phrases ``"extract X from page 1 of this CV"`` and
    ``pages_hint=[1]`` lets retrieval scope the search space to that page.

    Three sibling fields, one per format the series covers :

    - ``pages_hint`` for PDF (Volume 1, this code path).
    - ``sheets_hint`` for XLSX (Volume 2). Same role, sheet-scoped.
    - ``slides_hint`` for PPTX (Volume 2). Same role, slide-scoped.

    Single page, range, and list phrasings are all flattened to an explicit
    list at parse time (``"page 1"`` → ``[1]`` ; ``"pages 3 to 5"`` →
    ``[3, 4, 5]`` ; ``"pages 2 and 7"`` → ``[2, 7]``). Retrieval then filters
    with ``.isin(pages_hint)`` — single, range, and list share one code path.
    """
    pages_hint: list[int] | None = Field(
        default=None,
        description="(PDF) One or more page numbers the user pinned in the "
                    "question. Single page ('on page 3' -> [3]), range "
                    "('pages 5 to 7' -> [5, 6, 7]), or explicit list "
                    "('pages 1, 4, and 10' -> [1, 4, 10]). Always returned "
                    "as a flat list. Retrieval restricts the search space "
                    "to these pages when set.",
    )
    sheets_hint: list[str] | None = Field(
        default=None,
        description="(XLSX, Volume 2) Sheet name(s) the user pinned in the "
                    "question (e.g. 'on the Pricing sheet'). Same scoping "
                    "role as pages_hint, applied to Excel parsing.",
    )
    slides_hint: list[int] | None = Field(
        default=None,
        description="(PPTX, Volume 2) Slide number(s) the user pinned. "
                    "Same scoping role as pages_hint, applied to slide decks.",
    )


class ParsedQuestion(BaseModel):
    """The output of question parsing — Brick 2.

    Article 1 uses only `original_question` + `keywords`. Article 6 enriches
    with `intent` and the nested `RetrievalQuery`. Article 14's dispatcher
    reads those new fields to decide which patterns fire.
    """
    original_question: str
    keywords: list[str] = Field(
        ...,
        description=(
            "1 to 3 content noun phrases extracted literally from the question. "
            "No invented variants, no question framing words."
        ),
    )

    # ---- Article 6 extensions (default-safe for Article 1 callers) ----
    intent: str | None = Field(
        default=None,
        description=(
            "Question shape: 'factual' | 'listing' | 'section_retrieval' | "
            "'open_scoped' | 'open_corpus_wide'. Read by the dispatcher."
        ),
    )
    retrieval: RetrievalQuery | None = Field(
        default=None,
        description="Retrieval-side hints. None for Article 1; populated from "
                    "Article 6 onwards.",
    )
    structural_hints: StructuralHints | None = Field(
        default=None,
        description="Operator-side hints carried by the question phrasing "
                    "(page_hint, ...). None when the question carries no "
                    "structural pointer ; populated when the user pins a page.",
    )


PARSE_QUESTION_SYSTEM_PROMPT = (
    "You extract content noun phrases from the user's question for searching a document "
    "(typically a research paper or technical PDF).\n"
    "\n"
    "Rules:\n"
    "- First fix obvious spelling mistakes and typos, then work from the corrected "
    "wording. The keywords you output must be correctly spelled "
    "(e.g. 'posiitional' -> 'positional', 'optoins' -> 'options').\n"
    "- Use only content words that appear in the question after that correction. Do "
    "not invent synonyms, plurals, or compound forms the question did not use.\n"
    "- Drop question framing words: what, how, is, are, the, of, for, to, options, "
    "types, methods, techniques, value, mentioned, discussed, described, available.\n"
    "- Keep only the content noun phrase(s) — the actual topic. In research-paper-style "
    "questions, this is usually a technical term, an acronym, a named entity, or a "
    "variable name (e.g. 'label smoothing', 'BLEU', 'd_k').\n"
    "- Output 1 to 3 keywords. One is often enough.\n"
    "\n"
    "Structural hints (separate, do NOT mix with keywords) :\n"
    "- If the question pins one or more pages (e.g. 'on page 3', 'page 1 of "
    "this CV', 'pages 5 to 7', 'pages 2 and 9'), set structural_hints.pages_hint "
    "to a FLAT LIST of integers. Single page -> [N]. Range -> expand to every "
    "integer in the range, both ends included. Explicit list -> the listed "
    "integers. Do NOT add 'page' or the numbers to keywords.\n"
    "- For Excel-style questions pinning a sheet ('on the Pricing sheet', "
    "'in the Q3 tab'), set structural_hints.sheets_hint to the list of "
    "sheet name strings.\n"
    "- For PowerPoint-style questions pinning a slide ('on slide 4', "
    "'slides 7 to 9'), set structural_hints.slides_hint to a flat list of "
    "integers, same rules as pages_hint.\n"
    "- If the question does not mention any structural pointer, leave "
    "structural_hints null.\n"
    "\n"
    "Examples:\n"
    '- "What are the options mentioned for positional encoding?" -> '
    'keywords=["positional encoding"], structural_hints=null\n'
    '- "What are the optoins for posiitional encoding?" -> '
    'keywords=["positional encoding"], structural_hints=null\n'
    '- "What is the value of epsilon used in label smoothing?" -> '
    'keywords=["epsilon", "label smoothing"], structural_hints=null\n'
    '- "Extract the email and phone from page 1 of this CV" -> '
    'keywords=["email", "phone"], structural_hints={"pages_hint": [1]}\n'
    '- "On page 3, what is the invoice total ?" -> '
    'keywords=["invoice total"], structural_hints={"pages_hint": [3]}\n'
    '- "Summarize pages 5 to 7" -> '
    'keywords=["summarize"], structural_hints={"pages_hint": [5, 6, 7]}\n'
    '- "Compare page 2 and page 9" -> '
    'keywords=["compare"], structural_hints={"pages_hint": [2, 9]}\n'
    '- "On the Pricing sheet, what is the unit cost ?" -> '
    'keywords=["unit cost"], structural_hints={"sheets_hint": ["Pricing"]}\n'
    '- "On slide 4, what is the headline number ?" -> '
    'keywords=["headline number"], structural_hints={"slides_hint": [4]}'
)

# Backward-compat alias — kept so external callers that imported the old
# name keep working. The system_prompt convention asks for the
# ``_SYSTEM_PROMPT`` suffix going forward.
PARSE_QUESTION_PROMPT = PARSE_QUESTION_SYSTEM_PROMPT


PARSE_QUESTION_USER_TEMPLATE = (
    "{context_block}"
    "Question:\n{question}"
)


# ---------------------------------------------------------------------------
# Auto-scope for short documents (V2 ticket
# `T_v2.parse_question_auto_scope_short_docs`)
# ---------------------------------------------------------------------------
#
# When the document is known to fit on a couple of pages (CV, single-page
# invoice, short memo) and the question carries no page reference, the LLM
# usually returns ``structural_hints=null``. Retrieval then falls back to
# keyword matching, which misses if no keyword from the question appears in
# the document ("Quel est le nom du candidat ?" → keyword "nom du candidat"
# absent of the CV → 0 page → NA).
#
# This post-LLM step inspects the ``doc_context`` carried by the
# :class:`PromptContext` and, when the document looks short, pins
# ``pages_hint = [1..n_pages]`` so retrieval scans the whole document.
# Deterministic, zero token cost.

SHORT_DOC_TYPES: frozenset[str] = frozenset({"resume", "invoice", "memo"})
SHORT_DOC_PAGE_THRESHOLD: int = 3


def _auto_scope_short_doc(
    parsed: "ParsedQuestion",
    context: PromptContext | None,
) -> "ParsedQuestion":
    """Pin ``structural_hints.pages_hint=[1..n_pages]`` for short docs.

    No-op when any of these holds :

    - ``context`` or ``context.doc_context`` is ``None``.
    - ``doc_context.n_pages`` is unknown / 0 / negative.
    - Neither ``doc_type ∈ SHORT_DOC_TYPES`` nor ``n_pages ≤ threshold``.
    - The LLM already pinned ``pages_hint`` from the question phrasing —
      the user's intent has priority over the heuristic.
    """
    if context is None or context.doc_context is None:
        return parsed
    dc = context.doc_context
    n_pages = dc.n_pages
    if not n_pages or n_pages <= 0:
        return parsed
    is_short_type = dc.doc_type in SHORT_DOC_TYPES
    is_short_count = n_pages <= SHORT_DOC_PAGE_THRESHOLD
    if not (is_short_type or is_short_count):
        return parsed

    current = parsed.structural_hints
    if current is not None and current.pages_hint:
        # LLM already pinned a page from the question — leave the user's
        # intent alone.
        return parsed

    pages_hint = list(range(1, n_pages + 1))
    new_hints = (
        StructuralHints(pages_hint=pages_hint)
        if current is None
        else current.model_copy(update={"pages_hint": pages_hint})
    )
    return parsed.model_copy(update={"structural_hints": new_hints})


def parse_question(
    question: str,
    system_prompt: str = PARSE_QUESTION_SYSTEM_PROMPT,
    client: OpenAI | None = None,
    model: str | None = None,
    *,
    context: PromptContext | None = None,
    user_template: str = PARSE_QUESTION_USER_TEMPLATE,
) -> ParsedQuestion:
    """Tiny LLM call that turns the raw question into retrieval-friendly keywords.

    `system_prompt` (Family A) defaults to the research-paper-tuned
    ``PARSE_QUESTION_SYSTEM_PROMPT`` but can be overridden by callers
    working on contracts, technical specs, or any other domain. The system
    message is FIXED across calls (no per-call mutation) so the LLM
    provider's prompt cache stays warm.

    `user_template` (Family B) is the user-message template. It carries
    two named placeholders : ``{context_block}`` (rendered from
    ``context`` by :func:`lib.core.prompts.render_context_block`)
    and ``{question}`` (the user's raw question). Override the kwarg to
    plug a different layout without forking the function.

    `context` (keyword-only) is the typed aggregator threaded across every
    LLM brick (cf. :class:`lib.core.schemas.PromptContext`). In V1 it
    carries the ``doc_context`` projection of the parsing-summary semantic
    zone ; V2 adds ``corpus_context`` ; V6 adds ``project_context``. The
    helper :func:`render_context_block` injects the non-``None`` layers
    as a compact JSON block at the head of the user message.
    """
    user_msg = user_template.format(
        context_block=render_context_block(context),
        question=question,
    )
    parsed = llm_parse(
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        text_format=ParsedQuestion,
        client=client,
        model=model,
        label="question.parse",
    )
    # Auto-scope short documents : the LLM does not always volunteer a
    # pages_hint when the question carries no page reference. Pin it here
    # when ``doc_context`` says the document is short. See
    # :func:`_auto_scope_short_doc`.
    return _auto_scope_short_doc(parsed, context)
