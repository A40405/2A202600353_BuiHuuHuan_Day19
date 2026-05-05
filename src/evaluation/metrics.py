"""Simple keyword-based benchmark metrics."""

from __future__ import annotations

import re


def keyword_score(answer: str, expected_keywords: list[str]) -> float:
    """Score an answer from 0 to 1 by expected keyword coverage."""

    if not expected_keywords:
        return 0.0
    normalized = re.sub(r"\s+", " ", answer.lower())
    hits = sum(1 for keyword in expected_keywords if keyword.lower() in normalized)
    return round(hits / len(expected_keywords), 4)


def choose_winner(flat_score: float, graph_score: float) -> str:
    """Choose the winning method from two scores."""

    if abs(flat_score - graph_score) < 0.05:
        return "Tie"
    return "GraphRAG" if graph_score > flat_score else "FlatRAG"
