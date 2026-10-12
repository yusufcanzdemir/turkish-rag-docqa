"""Parsing citation markers such as [1], [2][3] or [1, 3] in generated answers."""

import re
from dataclasses import dataclass

from rag_assistant.vectorstore.base import SearchResult

_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class Citation:
    """A source the answer refers to.

    Attributes:
        number: Marker number used in the answer ([1] -> 1).
        result: The retrieved chunk behind that number.
    """

    number: int
    result: SearchResult


def cited_numbers(text: str) -> list[int]:
    """All marker numbers in order of first appearance, without duplicates."""
    numbers: list[int] = []
    for match in _MARKER.finditer(text):
        for part in match.group(1).split(","):
            number = int(part)
            if number not in numbers:
                numbers.append(number)
    return numbers


def resolve_citations(text: str, results: list[SearchResult]) -> tuple[list[Citation], list[int]]:
    """Map the markers of an answer to the retrieved chunks.

    Args:
        text: Generated answer.
        results: Chunks given to the LLM, numbered from 1 in this order.

    Returns:
        Valid citations in order of first appearance, and marker numbers that point
        to no retrieved chunk (e.g. [7] when only 5 chunks were given).
    """
    valid: list[Citation] = []
    invalid: list[int] = []
    for number in cited_numbers(text):
        if 1 <= number <= len(results):
            valid.append(Citation(number=number, result=results[number - 1]))
        else:
            invalid.append(number)
    return valid, invalid
