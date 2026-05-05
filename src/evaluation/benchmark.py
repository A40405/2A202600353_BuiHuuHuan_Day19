"""Benchmark runner for Flat RAG versus GraphRAG."""

from __future__ import annotations

import time

import pandas as pd

from src.evaluation.metrics import choose_winner, keyword_score


def run_benchmark(questions: list[dict], flat_rag, graph_rag) -> tuple[pd.DataFrame, dict]:
    """Run all benchmark questions and collect timing plus scores."""

    rows: list[dict] = []
    flat_times: list[float] = []
    graph_times: list[float] = []
    for item in questions:
        expected_keywords = item.get("expected_answer_keywords") or item.get("expected_keywords") or []
        flat_start = time.perf_counter()
        flat = flat_rag.answer(item["question"])
        flat_times.append(time.perf_counter() - flat_start)

        graph_start = time.perf_counter()
        graph = graph_rag.answer(item["question"])
        graph_times.append(time.perf_counter() - graph_start)

        flat_score = keyword_score(flat["answer"], expected_keywords)
        graph_score = keyword_score(graph["answer"], expected_keywords)
        winner = choose_winner(flat_score, graph_score)
        notes = []
        if winner == "GraphRAG" and item.get("type") in {"multi-hop", "ambiguous", "hallucination_trap", "comparison"}:
            notes.append("GraphRAG benefits from 2-hop traversal")
        if flat_score < graph_score:
            notes.append("Flat RAG missed at least one expected keyword")
        if not notes:
            notes.append("ok")
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "type": item["type"],
                "flat_rag_answer": flat["answer"],
                "graph_rag_answer": graph["answer"],
                "expected_keywords": ", ".join(expected_keywords),
                "flat_rag_score": flat_score,
                "graph_rag_score": graph_score,
                "winner": winner,
                "notes": "; ".join(notes),
            }
        )
    stats = {
        "avg_flat_query_time_seconds": sum(flat_times) / len(flat_times) if flat_times else 0.0,
        "avg_graph_query_time_seconds": sum(graph_times) / len(graph_times) if graph_times else 0.0,
    }
    return pd.DataFrame(rows), stats
