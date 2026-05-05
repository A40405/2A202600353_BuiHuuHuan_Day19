"""Markdown report generation."""

from __future__ import annotations


def _escape_cell(value) -> str:
    """Escape a value for a compact markdown table cell."""

    text = str(value).replace("\n", " ").replace("|", "\\|")
    return text[:240] + "..." if len(text) > 240 else text


def _dataframe_to_markdown(df) -> str:
    """Render a DataFrame to markdown without optional tabulate dependency."""

    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_escape_cell(row[col]) for col in columns) + " |")
    return "\n".join(lines)


def generate_benchmark_markdown(df, output_path: str) -> None:
    """Generate a benchmark results markdown file with observations."""

    summary = df["winner"].value_counts().to_dict()
    graph_wins = df[df["winner"] == "GraphRAG"]
    graph_win_columns = ["id", "question", "type", "flat_rag_score", "graph_rag_score", "notes"]
    graph_win_table = (
        _dataframe_to_markdown(graph_wins[graph_win_columns])
        if not graph_wins.empty
        else "No GraphRAG-only wins in this run."
    )
    lines = [
        "# Benchmark Results",
        "",
        "## Summary",
        "",
        f"- Questions: {len(df)}",
        f"- GraphRAG wins: {summary.get('GraphRAG', 0)}",
        f"- FlatRAG wins: {summary.get('FlatRAG', 0)}",
        f"- Ties: {summary.get('Tie', 0)}",
        "",
        "## Results Table",
        "",
        _dataframe_to_markdown(df),
        "",
        "## Flat RAG Failure Cases",
        "",
        "These rows are real benchmark outputs where Flat RAG missed expected keywords while GraphRAG answered better from 2-hop graph traversal. In offline mode this is recorded as retrieval miss / hallucination risk, not fabricated generated hallucination.",
        "",
        graph_win_table,
        "",
        "## Nhan xet",
        "",
        "- GraphRAG thuong tot hon o cau hoi multi-hop vi no duyet quan he giua node.",
        "- Flat RAG tot o cau hoi single-hop khi chunk chua truc tiep cau tra loi.",
        "- Flat RAG de sai khi cau hoi can noi nhieu quan he tu nhieu doan khac nhau.",
        "- Cac dong co notes 'Flat RAG missed...' la nhung case Flat RAG thieu keyword ky vong so voi GraphRAG.",
        "",
    ]
    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def generate_cost_report(stats: dict, output_path: str) -> None:
    """Generate a markdown cost and runtime report."""

    rows = [
        ("Student ID", stats.get("student_id", "2A202600353")),
        ("Student name", stats.get("student_name", "Bùi Hữu Huấn")),
        ("Corpus source", stats.get("corpus_source", "data/tech_company_corpus.jsonl")),
        ("Corpus paragraphs", stats.get("corpus_paragraphs", 0)),
        ("Triples extracted", stats.get("triples_extracted", 0)),
        ("Graph nodes", stats.get("graph_nodes", 0)),
        ("Graph edges", stats.get("graph_edges", 0)),
        ("Retrieval mode", stats.get("retrieval_mode", "tfidf")),
        ("Vector store backend", stats.get("vector_store_backend", "sklearn")),
        ("Embedding model", stats.get("embedding_model", "sklearn:TfidfVectorizer")),
        ("Embedding dimension", stats.get("embedding_dimension", "N/A")),
        ("Indexing time seconds", f"{stats.get('indexing_time_seconds', 0):.4f}"),
        ("Benchmark time seconds", f"{stats.get('benchmark_time_seconds', 0):.4f}"),
        ("Average Flat RAG query seconds", f"{stats.get('avg_flat_query_time_seconds', 0):.4f}"),
        ("Average GraphRAG query seconds", f"{stats.get('avg_graph_query_time_seconds', 0):.4f}"),
        ("Graph construction token usage", stats.get("graph_construction_token_usage", "N/A")),
        ("Chat prompt tokens", stats.get("prompt_tokens", "N/A")),
        ("Chat completion tokens", stats.get("completion_tokens", "N/A")),
        ("Total token usage", stats.get("token_usage", "N/A")),
        ("GitHub input price per 1M tokens", stats.get("github_input_price_per_1m", "N/A")),
        ("GitHub output price per 1M tokens", stats.get("github_output_price_per_1m", "N/A")),
        ("Estimated GitHub Models cost USD", stats.get("estimated_github_cost_usd", "N/A")),
        ("Cost note", stats.get("cost_note", "LLM disabled, rule-based fallback used")),
    ]
    lines = ["# Cost Report", "", "| Metric | Value |", "|---|---:|"]
    lines.extend([f"| {metric} | {value} |" for metric, value in rows])
    lines.append("")
    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
