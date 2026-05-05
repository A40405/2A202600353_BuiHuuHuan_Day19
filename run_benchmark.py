"""Run Flat RAG versus GraphRAG benchmark for Lab Day 19."""

from __future__ import annotations

import argparse
import time

from src.data_loader import load_benchmark, load_corpus
from src.evaluation.benchmark import run_benchmark
from src.extraction.triple_extractor import TripleExtractor
from src.graph_backends.base import GraphBackend
from src.graph_backends.neo4j_backend import Neo4jBackend
from src.graph_backends.networkx_backend import NetworkXBackend
from src.graph_backends.noderag_backend import NodeRAGBackend
from src.graph_builder import save_triples_csv
from src.llm_client import LLMClient
from src.rag.flat_rag import FlatRAG
from src.rag.graph_rag import GraphRAG
from src.report import generate_benchmark_markdown, generate_cost_report
from src.utils import config


def create_backend(name: str) -> GraphBackend:
    """Create the requested graph backend."""

    if name == "neo4j":
        return Neo4jBackend()
    if name == "noderag":
        return NodeRAGBackend()
    return NetworkXBackend()


def corpus_input_path(corpus_arg: str = "auto") -> str:
    """Resolve a corpus argument to a real file path."""
    return str(config.CORPUS_JSONL_PATH if config.CORPUS_JSONL_PATH.exists() else config.CORPUS_PATH)


def main() -> None:
    """Build indexes, run benchmark, and write reports."""

    parser = argparse.ArgumentParser(description="Run Lab Day 19 benchmark.")
    parser.add_argument("--backend", choices=["networkx", "neo4j", "noderag"], default="networkx")
    parser.add_argument("--corpus", default="auto", help="auto, web, or path to .jsonl/.json/.txt corpus")
    args = parser.parse_args()

    config.ensure_dirs()
    indexing_start = time.perf_counter()
    corpus_path = corpus_input_path(args.corpus)
    paragraphs = load_corpus(corpus_path)
    questions = load_benchmark(str(config.BENCHMARK_PATH))
    extraction_client = LLMClient() if config.USE_LLM_EXTRACTION else None
    triples = TripleExtractor(llm_client=extraction_client).extract(paragraphs)
    save_triples_csv(triples, str(config.TRIPLES_CSV_PATH))

    backend = create_backend(args.backend)
    backend.build_from_triples(triples)
    if args.backend in {"networkx", "noderag"}:
        backend.visualize(str(config.GRAPH_NETWORKX_PATH))

    llm_client = extraction_client or (LLMClient() if config.USE_LLM_ANSWER else None)
    flat_rag = FlatRAG(paragraphs, llm_client)
    graph_rag = GraphRAG(backend, llm_client)
    indexing_time = time.perf_counter() - indexing_start

    benchmark_start = time.perf_counter()
    df, query_stats = run_benchmark(questions, flat_rag, graph_rag)
    benchmark_time = time.perf_counter() - benchmark_start

    df.to_csv(config.BENCHMARK_CSV_PATH, index=False, encoding="utf-8")
    generate_benchmark_markdown(df, str(config.BENCHMARK_MD_PATH))
    generate_cost_report(
        {
            "corpus_paragraphs": len(paragraphs),
            "student_id": config.STUDENT_ID,
            "student_name": config.STUDENT_NAME,
            "corpus_source": corpus_path,
            "triples_extracted": len(triples),
            "graph_nodes": getattr(backend, "number_of_nodes", 0),
            "graph_edges": getattr(backend, "number_of_edges", 0),
            "indexing_time_seconds": indexing_time,
            "benchmark_time_seconds": benchmark_time,
            "avg_flat_query_time_seconds": query_stats["avg_flat_query_time_seconds"],
            "avg_graph_query_time_seconds": query_stats["avg_graph_query_time_seconds"],
            "graph_construction_token_usage": 0 if not config.USE_LLM_EXTRACTION else "included in token usage",
            "retrieval_mode": flat_rag.retrieval_mode,
            "vector_store_backend": flat_rag.vector_store_backend,
            "embedding_model": flat_rag.embedding_model_name,
            "embedding_dimension": flat_rag.embedding_dimension,
            "prompt_tokens": llm_client.prompt_tokens if llm_client else "N/A",
            "completion_tokens": llm_client.completion_tokens if llm_client else "N/A",
            "token_usage": llm_client.token_usage if llm_client and (config.USE_LLM_EXTRACTION or config.USE_LLM_ANSWER) else "N/A",
            "github_input_price_per_1m": f"${config.GITHUB_INPUT_PRICE_PER_1M:.2f}",
            "github_output_price_per_1m": f"${config.GITHUB_OUTPUT_PRICE_PER_1M:.2f}",
            "estimated_github_cost_usd": f"${llm_client.estimated_cost_usd:.6f}" if llm_client else "N/A",
            "cost_note": (
                "Estimated with GitHub Models usage returned by the API; failed 429/fallback requests are not counted, and actual billed amount can be lower if free quota applies"
                if config.USE_LLM_ANSWER and not config.USE_LLM_EXTRACTION and not config.USE_OPENAI_EMBEDDINGS
                else "LLM API enabled for configured extraction/answer/embedding steps"
                if (config.USE_LLM_EXTRACTION or config.USE_LLM_ANSWER or config.USE_OPENAI_EMBEDDINGS)
                else "LLM disabled, rule-based fallback used"
            ),
        },
        str(config.COST_REPORT_PATH),
    )

    print("Benchmark complete")
    print(f"Backend: {args.backend}")
    print(f"Rows: {len(df)}")
    print(f"CSV: {config.BENCHMARK_CSV_PATH}")
    print(f"Markdown: {config.BENCHMARK_MD_PATH}")
    print(f"Cost report: {config.COST_REPORT_PATH}")
    backend.close()


if __name__ == "__main__":
    main()
