"""Batch enrichment inputs without consuming the full iterable."""

from collections.abc import Iterable, Iterator
from itertools import islice
from typing import TypeVar

_T = TypeVar("_T")


def batches(values: Iterable[_T], size: int) -> Iterator[list[_T]]:
    items = iter(values)
    while batch := list(islice(items, size)):
        yield batch
