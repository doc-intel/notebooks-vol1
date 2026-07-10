"""LLM-routed TOC retrieval — Article 7B §3.2's `reason_on_toc`.

The substring matcher in `retrieve_by_toc.py` only fires when a question
keyword is **literally present in a TOC title**. That misses every real
case where the author phrased the question differently from how the
document organises itself : *"what happens if we exit early?"* doesn't
match *"Termination"* literally, *"Detect / Respond"* doesn't match *"CSF
Core"*, *"the premium"* doesn't match *"Summary of the contract"*.

`reason_on_toc` hands the **entire TOC** plus the question to a single LLM
call and asks for the relevant section ids with a one-sentence reason.
The TOC is small (typically 20-100 entries) so the prompt is cheap ; the
result is cached by ``core.llm.llm_parse`` so identical calls run once
ever.

This is the function Article 7B §3.2 derives as a standalone helper, and
the same logic Article 7C's `llm_rank` arbiter folds in when it sees the
TOC alongside keyword / embedding hits. Promoted from the article QMD per
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from pydantic import BaseModel, Field

from lib.core.llm import llm_parse

if TYPE_CHECKING:
    from openai import OpenAI


class SectionSelection(BaseModel):
    """The LLM's verdict on which TOC sections answer the question."""

    section_ids: list[str] = Field(
        default_factory=list,
        description=(
            "TOC entry identifiers the LLM picked. Each id is the bare integer "
            "from the `[id=N]` markers in the prompt — i.e. `str(toc_idx)`. "
            "Empty list means the LLM saw no relevant section."
        ),
    )
    reasoning: str = Field(
        default="",
        description=(
            "One- or two-sentence justification. Goes straight into the "
            "audit trail so downstream tools (Démarche panel, compliance "
            "exports) can show *why* these sections were picked."
        ),
    )


_PROMPT_TEMPLATE = (
    "Given this question and the document's table of contents, "
    "identify which sections most likely contain the answer. "
    "Consider implications and related concepts, not just keyword overlap.\n\n"
    "Each entry may list its size (lines) and which of the question's keywords "
    "appear inside it, with counts. Use that map to reason about WHERE a term "
    "lives: a term that appears many times in a substantive section is the "
    "answer's home, while the same term appearing once in a 'Glossary' or "
    "'Definitions' section is only being defined there. Pick the section(s) "
    "that actually develop the answer, and prefer a section large enough to "
    "hold a full listing when the question asks to enumerate.\n\n"
    "IMPORTANT: return the value inside the [id=...] brackets — just the bare integer, "
    'e.g. "9" not "id=9" and not "5.2".\n\n'
    "Question: {question}\n\n"
    "Table of contents:\n{toc_text}"
)


def reason_on_toc(
    question: str,
    toc_df: pd.DataFrame,
    *,
    section_signals: dict[str, str] | None = None,
    client: "OpenAI | None" = None,
    model: str | None = None,
    cache: bool = True,
) -> SectionSelection:
    """Ask an LLM which TOC sections most likely contain the answer.

    Parameters
    ----------
    question
        The user's natural-language question.
    toc_df
        Per-section table from `build_toc_df` (Article 5). Expected columns :
        ``toc_idx`` (or ``section_id``), ``level``, ``title``, ``start_page``,
        ``end_page``. ``breadcrumb`` is read if present and appended to the
        title for additional context.
    section_signals
        Optional per-section annotation, keyed by ``str(section_id)``. The
        value is a short string the caller computed (e.g. ``"432 lines; "
        "keywords: GOVERN×6, subcategory×4"``) and gets appended inside the
        section's parenthetical in the prompt. This is how the keyword
        detector's per-section tally reaches the router, so the LLM can tell
        where a term is defined from where it is developed. ``None`` keeps the
        title-only prompt (backward-compatible).
    client
        Optional OpenAI-compatible client. ``None`` → ``core.llm`` default.
    model
        Optional model override. ``None`` → ``core.llm`` default.
    cache
        Persistent cache for the LLM call. Default ``True`` : identical
        ``(question, toc_df, model)`` reuses the prior response.

    Returns
    -------
    SectionSelection
        Picked ``section_ids`` (strings matching ``toc_df.toc_idx``) plus a
        one-sentence ``reasoning``. Both empty when the LLM sees no
        relevant section.

    Notes
    -----
    The function does NOT expand sections to pages — the caller decides
    whether to read ``toc_df[toc_df["toc_idx"].astype(str).isin(sel.section_ids)]``
    and union the ``[start_page, end_page]`` ranges into a page list, or
    to pass the sections to ``llm_rank`` as candidate briefs first. The
    typical single-doc dispatcher pattern is :

    >>> sel = reason_on_toc(question, toc_df, client=client)
    >>> picked = toc_df[toc_df["toc_idx"].astype(str).isin(sel.section_ids)]
    >>> pages = sorted({
    ...     p
    ...     for _, sec in picked.iterrows()
    ...     for p in range(int(sec["start_page"]), int(sec["end_page"]) + 1)
    ... })

    On an empty ``toc_df`` (doc with no native TOC), returns an empty
    ``SectionSelection`` without calling the LLM — the caller should
    short-circuit to keyword retrieval upstream.
    """
    if len(toc_df) == 0:
        return SectionSelection(section_ids=[], reasoning="")

    id_col = "section_id" if "section_id" in toc_df.columns else "toc_idx"
    has_breadcrumb = "breadcrumb" in toc_df.columns

    toc_text_lines: list[str] = []
    for row in toc_df.itertuples():
        sid = str(getattr(row, id_col))
        title = getattr(row, "title")
        level = int(getattr(row, "level"))
        start_page = int(getattr(row, "start_page"))
        end_page = int(getattr(row, "end_page"))
        meta = f"level {level}, pp. {start_page}-{end_page}"
        if section_signals and sid in section_signals and section_signals[sid]:
            meta += f", {section_signals[sid]}"
        line = f"[id={sid}] {title} ({meta})"
        if has_breadcrumb:
            crumb = getattr(row, "breadcrumb", None)
            if crumb and crumb != title:
                line += f" — {crumb}"
        toc_text_lines.append(line)
    toc_text = "\n".join(toc_text_lines)

    prompt = _PROMPT_TEMPLATE.format(question=question, toc_text=toc_text)
    return llm_parse(
        input=prompt,
        text_format=SectionSelection,
        client=client,
        model=model,
        label="retrieval.reason_on_toc",
        cache=cache,
    )
