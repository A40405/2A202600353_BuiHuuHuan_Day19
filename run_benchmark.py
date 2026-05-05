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

    if corpus_arg == "web":
        web_path = config.DATA_DIR / "web_tech_company_corpus.jsonl"
        return str(web_path if web_path.exists() else config.CORPUS_JSONL_PATH)
    if corpus_arg not in {"auto", "default"}:
        return corpus_arg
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
    llm_client = LLMClient()
    triples = TripleExtractor(llm_client=llm_client).extract(paragraphs)
    save_triples_csv(triples, str(config.TRIPLES_CSV_PATH))

    backend = create_backend(args.backend)
    backend.build_from_triples(triples)
    if args.backend in {"networkx", "noderag"}:
        backend.visualize(str(config.GRAPH_NETWORKX_PATH))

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
            "retrieval_mode": flat_rag.retrieval_mode,
            "vector_store_backend": flat_rag.vector_store_backend,
            "embedding_model": flat_rag.embedding_model_name,
            "embedding_dimension": flat_rag.embedding_dimension,
            "token_usage": llm_client.token_usage if (config.USE_LLM_EXTRACTION or config.USE_LLM_ANSWER) else "N/A",
            "cost_note": (
                "OpenAI enabled by USE_LLM_EXTRACTION/USE_LLM_ANSWER"
                if (config.USE_LLM_EXTRACTION or config.USE_LLM_ANSWER)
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
