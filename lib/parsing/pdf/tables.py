"""PDF table extraction with multi-page fragment grouping.

Financial reports, contracts with schedules of fees, and long tabular
appendices routinely spill a single logical table across several PDF pages :
the header row repeats (or not), the body continues. Naively extracted with
``pdfplumber.page.extract_tables()`` these come back as N distinct fragments,
one per page. This module walks the PDF, runs the per-page extractor, then
groups fragments whose column sets match above a similarity threshold.

Two entry points :

  - :func:`extract_all_tables` — raw pdfplumber output, one row per
    page-scoped table with bbox + DataFrame.
  - :func:`detect_fragmented_tables` — grouped output, one consolidated
    DataFrame per logical table (fragments merged in page order).

pdfplumber-only, no LLM. Ported from
``doc_intelligence/src/docpipeline/parsing/pdf/tables.py`` (commit
``d814347``), adapted to docintel conventions : Pydantic result for
:func:`extract_all_tables` so the wire layer can carry it directly, and
the ``pdf_to_excel`` convenience wrapper is dropped (callers use
``pd.DataFrame.to_excel`` themselves — no orchestration duty inside the
parser brick).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict


class PdfTableFragment(BaseModel):
    """One page-scoped table as pdfplumber extracted it.

    A "fragment" because a logical table can span several pages ; only
    :func:`detect_fragmented_tables` groups them into one DataFrame.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    page_num: int                                          # 1-based
    bbox: tuple[float, float, float, float]                # pdfplumber page bbox
    df: pd.DataFrame


def extract_all_tables(pdf_path: str | Path) -> list[PdfTableFragment]:
    """Extract every table pdfplumber finds, one row per page-scoped hit.

    Empty tables and header-only fragments are dropped.
    """
    import pdfplumber

    fragments: list[PdfTableFragment] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            for raw in page.extract_tables():
                if not raw:
                    continue
                df = _raw_table_to_df(raw)
                if df.empty:
                    continue
                fragments.append(PdfTableFragment(
                    page_num=page_num,
                    bbox=tuple(round(float(v), 2) for v in page.bbox),   # type: ignore[arg-type]
                    df=df,
                ))
    return fragments


def detect_fragmented_tables(
    pdf_path: str | Path,
    *,
    column_similarity_threshold: float = 0.75,
) -> list[pd.DataFrame]:
    """Group page-scoped fragments into logical tables.

    Two fragments merge when :

      - Their column-name Jaccard similarity is ≥ ``column_similarity_threshold``.
      - OR they have the same number of columns (a common ``continuation``
        signature where pdfplumber didn't detect the repeated header).

    Returns one concatenated DataFrame per detected logical table, in
    encounter order.
    """
    fragments = extract_all_tables(pdf_path)
    if not fragments:
        return []

    groups: list[list[PdfTableFragment]] = []
    for fragment in fragments:
        matched_existing = False
        for group in groups:
            if _columns_compatible(
                group[-1].df, fragment.df,
                threshold=column_similarity_threshold,
            ):
                group.append(fragment)
                matched_existing = True
                break
        if not matched_existing:
            groups.append([fragment])

    consolidated: list[pd.DataFrame] = []
    for group in groups:
        merged = pd.concat([g.df for g in group], ignore_index=True)
        merged = merged.dropna(how="all").reset_index(drop=True)
        consolidated.append(merged)
    return consolidated


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _raw_table_to_df(raw: list[list[Any]]) -> pd.DataFrame:
    """Turn a pdfplumber raw grid (list-of-lists) into a header-cell DataFrame."""
    if not raw:
        return pd.DataFrame()
    header = [
        str(cell) if cell is not None else f"col_{idx}"
        for idx, cell in enumerate(raw[0])
    ]
    return pd.DataFrame(raw[1:], columns=header)


def _columns_compatible(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    threshold: float,
) -> bool:
    """Jaccard similarity on column name sets, with a same-count shortcut."""
    cols_a = set(df_a.columns)
    cols_b = set(df_b.columns)
    if not cols_a or not cols_b:
        return False
    # Continuation without header repeat : same column count is enough signal.
    if len(cols_a) == len(cols_b):
        return True
    union = cols_a | cols_b
    intersection = cols_a & cols_b
    return len(intersection) / len(union) >= threshold
