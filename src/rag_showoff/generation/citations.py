"""Citation parsing and programmatic validation.

Grounded answers must cite numbered context chunks as ``[1]``, ``[2]``, ...
(or ``[1, 2]``).  Every cited number must resolve to a chunk that was
actually given to the model, and an answer is acceptable only if it either
contains at least one valid citation or is an explicit refusal.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from rag_showoff.generation.prompt import REFUSAL_TEXTS

CITATION_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")

_REFUSAL_MARKERS: tuple[str, ...] = (
    "cannot answer",
    "can't answer",
    "unable to answer",
    "cannot be answered",
    "not enough information",
    "insufficient information",
    "lack sufficient information",
    "does not contain enough information",
    "cannot be determined from",
    "kann diese frage nicht",
    "nicht beantworten",
    "nicht genug informationen",
    "keine ausreichenden informationen",
    "ne peux pas repondre",
    "ne peut pas repondre",
    "pas assez d'informations",
    "informations insuffisantes",
)


@dataclass(frozen=True)
class CitationValidation:
    """Result of validating an answer's bracketed citations."""

    valid: bool
    citations: list[int]
    invalid_citations: list[int]
    has_citation: bool
    is_refusal: bool
    reason: str | None = None


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(without_accents.split())


def parse_citations(text: str) -> list[int]:
    """Return cited indices in order of first appearance (deduplicated)."""
    seen: set[int] = set()
    ordered: list[int] = []
    for match in CITATION_RE.finditer(text):
        for part in match.group(1).split(","):
            index = int(part.strip())
            if index not in seen:
                seen.add(index)
                ordered.append(index)
    return ordered


def detect_refusal(text: str) -> bool:
    """Return True when ``text`` is an explicit refusal/insufficient-info reply."""
    normalized = _normalize(text)
    if not normalized:
        return False
    markers = tuple(_normalize(phrase) for phrase in REFUSAL_TEXTS.values())
    return any(marker in normalized for marker in markers + _REFUSAL_MARKERS)


def validate_citations(text: str, num_chunks: int) -> CitationValidation:
    """Validate citations against ``num_chunks`` available context chunks."""
    citations = parse_citations(text)
    is_refusal = detect_refusal(text)
    has_citation = bool(citations)

    if not text.strip():
        return CitationValidation(
            valid=False,
            citations=[],
            invalid_citations=[],
            has_citation=False,
            is_refusal=False,
            reason="empty answer",
        )

    invalid = [index for index in citations if index < 1 or index > num_chunks]
    if invalid:
        return CitationValidation(
            valid=False,
            citations=citations,
            invalid_citations=invalid,
            has_citation=has_citation,
            is_refusal=is_refusal,
            reason="invalid citation index",
        )

    if is_refusal:
        return CitationValidation(
            valid=True,
            citations=citations,
            invalid_citations=[],
            has_citation=has_citation,
            is_refusal=True,
            reason=None,
        )

    if not citations:
        return CitationValidation(
            valid=False,
            citations=[],
            invalid_citations=[],
            has_citation=False,
            is_refusal=False,
            reason="missing citation",
        )

    return CitationValidation(
        valid=True,
        citations=citations,
        invalid_citations=[],
        has_citation=True,
        is_refusal=False,
        reason=None,
    )
