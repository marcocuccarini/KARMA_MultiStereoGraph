"""Shared validity checks for [subject, relation, object] triples.

Used at THREE points in the pipeline so a malformed triple can never survive
end-to-end: when the concept graph is built/saved (``concept_kg.pipeline``),
when candidate facts are retrieved and selected during held-out explanation
(``implicit_explanation.retrieval`` / ``implicit_explanation.explainer``),
and when results are judged (``judge_kg_explanations_ollama.py``).

This closes a real, observed failure mode: retrieval/refinement candidates
that contain a stringified Python/JSON container (e.g. an accidentally
serialized nested list of triples) instead of a short natural-language
concept. Those are near-certain corruption, not legitimate graph content,
and previously reached the refinement LLM as if they were real support facts.
"""
from __future__ import annotations

import re
from typing import Iterable

# A component containing brackets, braces, or escaped quotes is almost
# certainly a stringified Python/JSON container (or leaked discourse
# metadata), not a short natural-language concept. Deliberately conservative:
# false positives just discard one string, false negatives let corruption
# reach the model.
_SERIALIZED_STRUCTURE = re.compile(r"(?:\[|\]|\{|\}|\\\"|\\')")

# A legitimate concept-graph node/relation is a short phrase, not a sentence
# or paragraph. A very long component is a strong sign that a whole nested
# structure (or several sentences of prose) got flattened into one field.
_MAX_COMPONENT_CHARS = 200


def is_valid_triple_component(value: str) -> bool:
    """Return whether a single subject/relation/object string looks legitimate."""
    text = str(value or "").strip()
    if not text:
        return False
    if len(text) > _MAX_COMPONENT_CHARS:
        return False
    if _SERIALIZED_STRUCTURE.search(text):
        return False
    return True


def is_valid_triple(triple: Iterable[object]) -> bool:
    """Return whether a (subject, relation, object)-shaped value is well-formed."""
    parts = list(triple)
    if len(parts) != 3:
        return False
    return all(is_valid_triple_component(part) for part in parts)


def filter_valid_triples(triples: Iterable[Iterable[object]]) -> list[tuple[str, str, str]]:
    """Drop any triple that fails :func:`is_valid_triple`, preserving order."""
    out: list[tuple[str, str, str]] = []
    for triple in triples:
        parts = list(triple)
        if is_valid_triple(parts):
            out.append((str(parts[0]).strip(), str(parts[1]).strip(), str(parts[2]).strip()))
    return out
