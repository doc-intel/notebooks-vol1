"""Cross-brick prompt-assembly helpers.

The two rules this module encodes :

1. **System prompt is FIXED across calls** (cf. ticket
   ``code_system_prompt_convention.md``). Per-call context goes in the user
   content. Reason : role semantics, prompt caching (~10× cheaper on a
   stable system prefix), composition stability.

2. **All per-call context lives in :class:`PromptContext`** (cf. ticket
   ``code_user_prompt_convention.md``). Bricks take one typed kwarg ; this
   helper renders it as a compact text block to inject in the user
   message via the ``{context_block}`` placeholder.

The helper is intentionally trivial — its job is to give every brick the
same shape of injected block so the model sees a consistent prefix
regardless of which brick called it.
"""
from __future__ import annotations

from lib.core.schemas.prompt_context import PromptContext


def render_context_block(context: PromptContext | None) -> str:
    """Serialise the non-``None`` sub-contexts of ``context`` as a user block.

    Returns ``""`` (empty string) when :

    * ``context`` is ``None`` ; or
    * ``context`` is a :class:`PromptContext` with every field at ``None``.

    Otherwise returns a short text block, one line per sub-context, each
    introduced by a short label and carrying the compact JSON payload.
    Ends with a trailing ``"\\n"`` so the next piece of the user message
    (typically ``"Question:\\n..."``) starts on its own line.

    The bricks plug this block into their user template via the
    ``{context_block}`` placeholder. When the block is empty the
    placeholder collapses ; the rendered user message just opens on the
    question / data section.
    """
    if context is None:
        return ""

    parts: list[str] = []

    if context.doc_context is not None:
        parts.append(
            "Document context (JSON):\n"
            + context.doc_context.as_prompt_json()
        )

    if context.corpus_context is not None:
        parts.append(
            "Corpus context (JSON):\n"
            + context.corpus_context.as_prompt_json()
        )

    # V6 — project_context :
    # if context.project_context is not None:
    #     parts.append(
    #         "Project context (JSON):\n"
    #         + context.project_context.as_prompt_json()
    #     )

    if not parts:
        return ""
    return "\n\n".join(parts) + "\n\n"


__all__ = ["render_context_block"]
