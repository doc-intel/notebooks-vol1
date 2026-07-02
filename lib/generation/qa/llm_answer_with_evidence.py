"""LLM call that produces a structured AnswerWithEvidence from filtered lines.

Brick 4 (Generation) for the QA intent. Article 1 introduces this as the
minimal verifiable-answer call : one LLM invocation, one structured payload
with answer + evidence span + quotes + confidence + caveats. Article 8
extends the surrounding registry with the typed Answer family for the
shape-dispatched variant.

Moved to `generation/qa/` in the 2026-06-01 refactor so the generation
brick is organised by intent (qa / summarization / translation / comparison
/ redaction / proofreading) the same way `pipeline/` is.
"""
from __future__ import annotations

import pandas as pd
from openai import OpenAI

from lib.core.llm import llm_parse
from lib.core.prompts import render_context_block
from lib.core.schemas import PromptContext
from lib.generation.schemas import AnswerWithEvidence
from lib.prompts import get_default, resolve_prompt


# Canonical default lives in the prompt catalogue (id ``qa_answer_system``) so
# the app's prompt editor can surface and override it per project. Single source
# of truth — the constant derives from the catalogue, it is not a second literal.
ANSWER_SYSTEM_PROMPT = get_default("qa_answer_system").default


LLM_ANSWER_WITH_EVIDENCE_USER_TEMPLATE = (
    "{context_block}"
    "Lines (tab-separated):\n{lines}\n\n"
    "Question:\n{question}\n\n"
    "Pick a contiguous evidence span (start/end page+line) from the lines."
)

# Backward-compat alias — old name, kept so external callers that imported
# ``ANSWER_USER_TEMPLATE`` keep working through the rename.
ANSWER_USER_TEMPLATE = LLM_ANSWER_WITH_EVIDENCE_USER_TEMPLATE


# Bbox columns added to the TSV when ``include_bbox=True``. Kept as a
# module-level tuple so callers can introspect the contract without reading
# the formatter body. Defined in the natural reading order
# (top-left to bottom-right) so the LLM sees ``x0, y0, x1, y1`` consistently.
_BBOX_COLUMNS: tuple[str, ...] = ("x0", "y0", "x1", "y1")


def _format_lines_as_prompt(
    filtered_line_df: pd.DataFrame,
    *,
    include_bbox: bool = False,
) -> str:
    """Serialise ``filtered_line_df`` as a TSV the LLM can read.

    The header is always present so the model knows which column is which.
    By default three columns ship — ``page_num`` / ``line_num`` / ``text`` —
    sufficient for prose-heavy documents. Pass ``include_bbox=True`` to
    append the bounding-box columns (``x0, y0, x1, y1``) at the end of each
    row : useful for layout-sensitive cases (tables, forms, multi-column
    CV with a sidebar) where the LLM benefits from the spatial signal.

    Defense in depth: fitz_pdf_to_line_df and load_parsed both already
    guarantee text is non-null string, but a legacy parquet/xlsx cache
    written before the invariant was enforced (or a future caller that
    hand-builds line_df) might still ship NaN. .fillna("") makes the
    join unconditionally safe.
    """
    columns: list[str] = ["page_num", "line_num", "text"]
    if include_bbox:
        columns.extend(_BBOX_COLUMNS)
    header = "\t".join(columns)
    if filtered_line_df.empty:
        return f"{header}\n(no lines retrieved)"
    return "\n".join(
        [header]
        + filtered_line_df[columns]
        .fillna("").astype(str).agg("\t".join, axis=1).tolist()
    )


def llm_answer_with_evidence(
    question: str,
    filtered_line_df: pd.DataFrame,
    system_prompt: str | None = None,
    user_template: str = LLM_ANSWER_WITH_EVIDENCE_USER_TEMPLATE,
    client: OpenAI | None = None,
    *,
    context: PromptContext | None = None,
    include_bbox: bool = False,
    project_id: str | None = None,
) -> AnswerWithEvidence:
    """Ask the LLM to answer using only the provided lines, returning the parsed schema.

    The system prompt is always a parameter, never hard-coded : ``system_prompt``
    (an explicit override) wins, else the project override for ``qa_answer_system``
    (``project_id``), else the catalogue default :data:`ANSWER_SYSTEM_PROMPT`.
    ``user_template`` likewise defaults to a module constant but is a kwarg:
    callers can swap them to test prompt variants without forking this function. The
    user template must contain `{context_block}`, `{lines}`, and `{question}`
    placeholders, filled via `str.format`. The ``{context_block}`` collapses to ``""``
    when no context is provided.

    ``context`` (keyword-only) is the typed aggregator threaded across every
    LLM brick (cf. :class:`lib.core.schemas.PromptContext`). In V1 it
    carries the doc-context projection of parsing_summary ; V2 adds the
    corpus-context ; V6 adds the project-context. The helper
    :func:`lib.core.prompts.render_context_block` injects the non-``None``
    layers as a compact JSON block at the head of the user message.

    ``include_bbox`` (keyword-only, default ``False``) extends the TSV with
    four bbox columns ``x0, y0, x1, y1`` so the model can reason about
    spatial relationships (label vs amount alignment in a contract schedule,
    sidebar vs main column in a CV, header vs body of a table). Off by
    default to keep the prompt small for prose-heavy documents where the
    coordinates would only add noise.

    If `client` is None, ``llm_parse`` builds one from API_KEY / BASE_URL env vars.
    Retry, fallback, and context-length detection live in ``llm_parse`` ; this
    function is now just prompt assembly + delegation.
    """
    effective_system = system_prompt or resolve_prompt(project_id, "qa_answer_system")
    lines_text = _format_lines_as_prompt(filtered_line_df, include_bbox=include_bbox)
    user_msg = user_template.format(
        context_block=render_context_block(context),
        lines=lines_text,
        question=question,
    )
    return llm_parse(
        input=[
            {"role": "system", "content": effective_system},
            {"role": "user", "content": user_msg},
        ],
        text_format=AnswerWithEvidence,
        client=client,
        label="qa.answer_with_evidence",
    )
