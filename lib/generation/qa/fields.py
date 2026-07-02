"""Multi-field extraction — one structured LLM call, per-FIELD evidence.

Background
----------

A *multi-field* question targets several heterogeneous fields in one shot —
e.g. a resume → ``{name, title, years_experience, email, city, …}``. The
existing path (:func:`lib.generation.qa.llm_answer_with_evidence`)
returns a single :class:`AnswerWithEvidence` with ONE global span shared
by every field — the app cannot then highlight the specific passage that
supports each field.

This module ships the per-field analogue : one LLM call, one structured
response, with each declared field carrying its own value + spans +
justification + confidence + ``answer_found`` flag.

Surface
-------

- :class:`FieldItem` — the per-field record (the per-item evidence
  pattern from ``items.py`` applied to a single field).
- :class:`FieldsAnswer` — the wrapper : ``fields: dict[str, FieldItem]``.
- :func:`llm_fields_extraction` — the LLM call ; takes the question,
  the filtered lines, the list of field names, and returns a typed
  :class:`FieldsAnswer`.

Naming
------

``FieldItem`` mirrors ``TextItem`` / ``AmountItem`` / ... from
``items.py`` — same pattern, applied to a heterogeneous field bag instead
of a homogeneous list. The wrapper name ``FieldsAnswer`` parallels
``TextAnswer`` / ``AmountAnswer`` / ... from the typed Answer family.
Distinct from the V6 cascade ``FieldExtraction`` dataclass in
``corpus/runner.py`` (different intent : corpus typed extraction with
provenance fields ; that one is not a Pydantic).
"""
from __future__ import annotations

import pandas as pd
from openai import OpenAI
from pydantic import BaseModel, Field

from lib.core.llm import llm_parse
from lib.core.prompts import render_context_block
from lib.core.schemas import PromptContext
from lib.generation.qa.llm_answer_with_evidence import _format_lines_as_prompt
from lib.generation.qa.values import Span
from lib.prompts import get_default, resolve_prompt


class FieldItem(BaseModel):
    """One extracted field with its own evidence and self-assessment.

    The multi-field analogue of ``items.py`` 's ``TextItem`` /
    ``AmountItem`` / ... : same per-item evidence pattern, applied to one
    field of a heterogeneous bag.
    """
    value: str | None = Field(
        ...,
        description="The extracted value, serialised as a string. None when "
                    "the field could not be located in the provided lines.",
    )
    spans: list[Span] = Field(
        default_factory=list,
        description="Source spans (page + line range) supporting this value. "
                    "Empty when answer_found is False.",
    )
    justification: str = Field(
        ...,
        description="Short explanation of why these lines support this field's "
                    "value, or why the field could not be located.",
    )
    confidence: float = Field(..., ge=0.0, le=1.0)
    answer_found: bool = Field(
        ...,
        description="False when the value could not be located in the lines.",
    )


class FieldsAnswer(BaseModel):
    """Per-field evidence for a multi-field extraction.

    Each key in :attr:`fields` is one of the field names the caller
    declared ; the value is a :class:`FieldItem` carrying that field's
    extracted value plus its own evidence spans.

    The structured-output JSON schema does NOT constrain dict keys, so a
    declared field can in principle be missing or an extra one slip in.
    :func:`llm_fields_extraction` reconciles after the call : missing
    fields are inserted as ``FieldItem(value=None, answer_found=False,
    ...)`` and extras are dropped, so the returned object always has
    exactly the requested keys.
    """
    fields: dict[str, FieldItem] = Field(
        default_factory=dict,
        description="Per-field extraction. Keys are the declared field names.",
    )


# Canonical default lives in the prompt catalogue (id ``qa_fields_system``)
# so the app's prompt editor can surface and override it per project. Single
# source of truth — the constant derives from the catalogue, not a 2nd literal.
FIELDS_SYSTEM_PROMPT = get_default("qa_fields_system").default


FIELDS_USER_TEMPLATE = (
    "{context_block}"
    "Lines (tab-separated):\n{lines}\n\n"
    "Question:\n{question}\n\n"
    "Requested fields (return one FieldItem per name, in a JSON object "
    "keyed by these names) :\n{field_list}"
)


def _reconcile_fields(
    raw: FieldsAnswer, requested: list[str],
) -> FieldsAnswer:
    """Drop extras + insert missing fields as answer_found=False entries.

    The structured-output schema cannot constrain dict keys, so the LLM
    can return more or fewer fields than asked. We trim to exactly the
    requested set so the caller sees a predictable shape.
    """
    requested_set = set(requested)
    kept: dict[str, FieldItem] = {
        name: item for name, item in raw.fields.items() if name in requested_set
    }
    for name in requested:
        if name not in kept:
            kept[name] = FieldItem(
                value=None,
                spans=[],
                justification=f"Field '{name}' was not present in the LLM response.",
                confidence=0.0,
                answer_found=False,
            )
    return FieldsAnswer(fields=kept)


def llm_fields_extraction(
    question: str,
    filtered_line_df: pd.DataFrame,
    *,
    fields: list[str],
    system_prompt: str | None = None,
    user_template: str = FIELDS_USER_TEMPLATE,
    client: OpenAI | None = None,
    context: PromptContext | None = None,
    include_bbox: bool = False,
    project_id: str | None = None,
) -> FieldsAnswer:
    """One structured LLM call extracting the requested ``fields`` with per-field evidence.

    Use this when a single question targets several heterogeneous fields
    (resume → name + email + years_experience + ...). Each field comes
    back with its own value AND its own page+line spans, so the app can
    highlight the specific passage that supports each field.

    Parameters
    ----------
    question
        The multi-field question (typically already phrased to list the
        fields). Surfaced verbatim in the user content.
    filtered_line_df
        The lines passed to the LLM (output of the retrieval brick).
        Same shape as :func:`llm_answer_with_evidence` consumes.
    fields
        The field names to extract. Each name appears as a key in the
        returned :attr:`FieldsAnswer.fields` dict. Missing fields are
        backfilled with ``answer_found=False`` ; extras are dropped.
    system_prompt / user_template
        Follow the standard convention (cf. ``code_system_prompt_convention.md``
        / ``code_user_prompt_convention.md``). The user template carries
        four placeholders : ``{context_block}``, ``{lines}``, ``{question}``,
        ``{field_list}``.
    context
        Optional :class:`PromptContext` aggregator threaded across every
        LLM brick. Rendered as a compact JSON block at the head of the
        user content via :func:`lib.core.prompts.render_context_block`.
    include_bbox
        When True, the TSV passed to the LLM carries the four bbox columns
        (``x0, y0, x1, y1``) — useful for layout-sensitive multi-field cases
        (CV with sidebar, contract schedule, table-as-image).

    Returns
    -------
    FieldsAnswer
        With ``fields`` containing exactly the keys listed in
        ``fields=`` (missing entries backfilled, extras dropped).
    """
    if not fields:
        raise ValueError("llm_fields_extraction requires at least one field name.")

    effective_system = system_prompt or resolve_prompt(project_id, "qa_fields_system")
    lines_text = _format_lines_as_prompt(filtered_line_df, include_bbox=include_bbox)
    field_list_text = "\n".join(f"- {name}" for name in fields)
    user_msg = user_template.format(
        context_block=render_context_block(context),
        lines=lines_text,
        question=question,
        field_list=field_list_text,
    )
    raw = llm_parse(
        input=[
            {"role": "system", "content": effective_system},
            {"role": "user", "content": user_msg},
        ],
        text_format=FieldsAnswer,
        client=client,
        label="qa.fields_extraction",
    )
    return _reconcile_fields(raw, fields)


__all__ = [
    "FIELDS_SYSTEM_PROMPT",
    "FIELDS_USER_TEMPLATE",
    "FieldsAnswer",
    "FieldItem",
    "llm_fields_extraction",
]
