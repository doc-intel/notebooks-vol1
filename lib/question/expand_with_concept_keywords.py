"""Expert-dictionary expansion of question keywords.

The LLM parse already returns corrected, document-vocabulary keywords in one
call, so no separate spell-correction pass is needed. This module adds the
layer on top: it pulls in the related terms a domain expert curated, so the
retriever can match *"non-employee labor"* even when the question only says
*"contractor"*.

Two functions share the same job, different inputs :

- `expand_with_concept_keywords(corrected, concept_keywords_df)` is the
  canonical Article 6 form. The expert curates a DataFrame keyed on
  `(concept, language, keyword)` ; each row is one variant. The function
  walks the corrected keywords, looks up which concept they belong to, and
  emits every other variant of the same concept.

- `expand_with_expert(corrected, expert_dict)` is the Article 9 minimal
  form, where the dictionary is a plain `dict[str, list[str]]` mapping a
  keyword to its synonyms. Cheaper to maintain on tiny corpora ; promoted
  here so the inline Article 9 definition can be replaced with an import.

Both return the corrected keywords PLUS the expansion, with duplicates
collapsed and order preserved.
"""
from __future__ import annotations

import pandas as pd


def expand_with_concept_keywords(
    corrected: list[str],
    concept_keywords_df: pd.DataFrame,
) -> list[str]:
    """Expand each corrected keyword with the other keywords in its concept.

    Expected schema of ``concept_keywords_df`` (per Article 6 §2.5 and the
    function map §2.5) :

        concept           : str — the canonical concept name
        language          : str — language tag (e.g. "en", "fr")
        keyword           : str — one variant of the concept
        keyword_priority  : int — optional, kept verbatim if present
        weight            : float — optional, kept verbatim if present

    The function is language-agnostic at this layer ; callers that need
    language filtering pass an already-filtered DataFrame. Lookup is
    case-insensitive on `keyword`.
    """
    if "keyword" not in concept_keywords_df.columns or "concept" not in concept_keywords_df.columns:
        return list(corrected)
    kw_lower = concept_keywords_df["keyword"].astype(str).str.lower()
    concepts_hit: set[str] = set()
    for kw in corrected:
        rows = concept_keywords_df.loc[kw_lower == kw.lower(), "concept"]
        concepts_hit.update(rows.tolist())
    if not concepts_hit:
        return list(corrected)
    extras = concept_keywords_df.loc[
        concept_keywords_df["concept"].isin(concepts_hit), "keyword"
    ].astype(str).tolist()
    out: list[str] = list(corrected)
    seen = {k.lower() for k in out}
    for k in extras:
        if k.lower() not in seen:
            out.append(k)
            seen.add(k.lower())
    return out


def expand_with_expert(corrected: list[str], expert_dict: dict) -> list[str]:
    """Dict-form expansion for the Article 9 minimal pipeline.

    ``expert_dict`` maps a lowercase keyword to a list of related terms.
    Use `expand_with_concept_keywords` for the canonical DataFrame form ;
    this helper exists so Article 9's inline definition can be replaced
    with an import without disturbing the pedagogy.
    """
    extras: list[str] = []
    for kw in corrected:
        extras.extend(expert_dict.get(kw.lower(), []))
    return corrected + [k for k in extras if k not in corrected]


def cascade_keywords(
    direct: list[str],
    llm_rewrites: list[str] | None = None,
    expert_extras: list[str] | None = None,
) -> list[dict]:
    """Merge the three keyword sources into one ordered list, keeping
    provenance per keyword. Article 6B § "where do keywords come from".

    Article 6B argues retrieval reads keywords from three layers, in
    increasing cost / specificity :

      1. **Direct extraction** — the verbatim noun phrases the question
         parser pulled from the user's wording (cheapest, always present).
      2. **LLM rewrites** — paraphrases the LLM proposed (the
         ``RetrievalQuery.rewrites`` field on the parsed question).
      3. **Expert dictionary** — domain-curated synonyms (the rows in
         ``concept_keywords_df`` or the dict-form fallback) that pull in
         vocabulary the user did NOT use literally.

    The retriever consumes the merged list, but the demo / audit view
    needs to see *which source produced each keyword* (so the user sees
    that "transformer" came from the expert dict, not the question).
    This function returns one record per unique keyword, in cascade order
    (direct first), with the ``sources`` list naming every layer that
    contributed it.

    Lookup is case-insensitive ; the first surface form wins.
    """
    direct = list(direct or [])
    llm_rewrites = list(llm_rewrites or [])
    expert_extras = list(expert_extras or [])
    cascade: dict[str, dict] = {}
    for kw in direct:
        cascade.setdefault(kw.lower(), {"keyword": kw, "sources": []})
        if "direct" not in cascade[kw.lower()]["sources"]:
            cascade[kw.lower()]["sources"].append("direct")
    for kw in llm_rewrites:
        cascade.setdefault(kw.lower(), {"keyword": kw, "sources": []})
        if "llm" not in cascade[kw.lower()]["sources"]:
            cascade[kw.lower()]["sources"].append("llm")
    for kw in expert_extras:
        cascade.setdefault(kw.lower(), {"keyword": kw, "sources": []})
        if "expert" not in cascade[kw.lower()]["sources"]:
            cascade[kw.lower()]["sources"].append("expert")
    return list(cascade.values())
