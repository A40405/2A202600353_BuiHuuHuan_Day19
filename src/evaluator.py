"""Benchmark evaluation utilities."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

import pandas as pd


STOPWORDS = {
    "the", "and", "for", "with", "was", "were", "is", "are", "into", "that", "this",
    "which", "who", "what", "how", "company", "companies", "in", "of", "to", "by", "a", "an",
}


def _tokens(text: str) -> list[str]:
    """Tokenize text for lightweight scoring."""

    return [tok.lower() for tok in re.findall(r"[A-Za-z0-9]+", text) if tok.lower() not in STOPWORDS]


def evaluate_answer(predicted: str, expected: str) -> dict:
    """Evaluate an answer using keyword coverage and sequence similarity."""

    predicted_tokens = set(_tokens(predicted))
    expected_tokens = set(_tokens(expected))
    if not expected_tokens:
        keyword_score = 0.0
    else:
        keyword_score = len(predicted_tokens & expected_tokens) / len(expected_tokens)
    semantic_score = SequenceMatcher(None, predicted.lower(), expected.lower()).ratio()
    score = round((0.7 * keyword_score) + (0.3 * semantic_score), 4)
    contains_expected_keywords = keyword_score >= 0.45
    hallucination_flag = bool(predicted_tokens and len(predicted_tokens & expected_tokens) == 0)
    return {
        "contains_expected_keywords": contains_expected_keywords,
        "semantic_score": round(semantic_score, 4),
        "score": score,
        "hallucination_flag": hallucination_flag,
    }


def run_evaluation(benchmark: list[dict], flat_engine, graph_engine) -> pd.DataFrame:
    """Run benchmark questions against FlatRAG and GraphRAG."""

    rows: list[dict] = []
    for item in benchmark:
        flat = flat_engine.answer(item["question"])
        graph = graph_engine.answer(item["question"])
        flat_eval = evaluate_answer(flat["answer"], item["expected_answer"])
        graph_eval = evaluate_answer(graph["answer"], item["expected_answer"])
        if abs(flat_eval["score"] - graph_eval["score"]) < 0.03:
            winner = "Tie"
        else:
            winner = "GraphRAG" if graph_eval["score"] > flat_eval["score"] else "FlatRAG"
        notes = []
        if flat_eval["hallucination_flag"]:
            notes.append("flat_hallucination_flag")
        if graph_eval["hallucination_flag"]:
            notes.append("graph_hallucination_flag")
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "type": item["type"],
                "expected_answer": item["expected_answer"],
                "flat_answer": flat["answer"],
                "graph_answer": graph["answer"],
                "flat_score": flat_eval["score"],
                "graph_score": graph_eval["score"],
                "winner": winner,
                "notes": "; ".join(notes) or "ok",
            }
        )
    return pd.DataFrame(rows)
