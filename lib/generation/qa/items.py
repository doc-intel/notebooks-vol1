"""Item wrappers — one per answer shape — Article 8 §2.2.

Moved from `lib.generation.items` to `lib.generation.qa.items`
in the 2026-06-01 refactor : Items belong to the QA-intent generation
pipeline alongside the typed Answer family.

An `Item` bundles a single typed Value with the list of evidence `Span`s
that support it. The `<X>Answer` classes in `schemas.py` collect a
`list[<X>Item]` plus the shared `AnswerBase` fields.

Multi-span citations come from the `spans: list[Span]` field on each
Item : a single answer-item supported by two non-contiguous pages
(definition on p. 5 plus an example on p. 23) lives as one Item with
two Spans.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from lib.generation.qa.values import (
    Address,
    Amount,
    DateValue,
    Span,
    TableValue,
)


class TextItem(BaseModel):
    text: str
    spans: list[Span] = Field(default_factory=list)


class AmountItem(BaseModel):
    amount: Amount
    spans: list[Span] = Field(default_factory=list)


class DateItem(BaseModel):
    date: DateValue
    spans: list[Span] = Field(default_factory=list)


class BooleanItem(BaseModel):
    boolean: bool
    spans: list[Span] = Field(default_factory=list)


class TableItem(BaseModel):
    table: TableValue
    spans: list[Span] = Field(default_factory=list)


class AddressItem(BaseModel):
    address: Address
    spans: list[Span] = Field(default_factory=list)
