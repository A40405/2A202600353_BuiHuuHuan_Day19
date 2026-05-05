"""Question entity extraction with exact and fuzzy matching."""

from __future__ import annotations

import difflib


class EntityExtractor:
    """Extract graph entities from a user question."""

    def __init__(self, known_entities: list[str] | None = None) -> None:
        """Initialize with an optional entity vocabulary."""

        self.known_entities = known_entities or []

    def extract(self, question: str, candidates: list[str] | None = None, top_k: int = 3) -> list[str]:
        """Return entity names mentioned in the question.

        Exact substring matching is preferred. If no exact match exists, a simple
        fuzzy match is used so misspellings still retrieve a nearby graph node.
        """

        names = candidates or self.known_entities
        lowered = question.lower()
        exact = [name for name in names if name.lower() in lowered]
        if exact:
            return sorted(exact, key=len, reverse=True)[:top_k]
        return difflib.get_close_matches(question, names, n=top_k, cutoff=0.25)
