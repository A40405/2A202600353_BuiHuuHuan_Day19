"""CLI demo for Lab Day 19 GraphRAG with selectable graph backends."""

from __future__ import annotations

import argparse
import time
import unicodedata

from src.data_loader import load_corpus
from src.extraction.triple_extractor import TripleExtractor
from src.graph_backends.base import GraphBackend
from src.graph_backends.neo4j_backend import Neo4jBackend
from src.graph_backends.networkx_backend import NetworkXBackend
from src.graph_backends.noderag_backend import NodeRAGBackend
from src.graph_builder import save_triples_csv
from src.llm_client import LLMClient
from src.rag.graph_rag import GraphRAG
from src.utils import config


DEMO_QUESTIONS = [
    "How is Microsoft connected to GitHub?",
    "Which company owns YouTube and DeepMind?",
    "What companies are connected to OpenAI through founders or investments?",
]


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


def console_safe(value: str) -> str:
    """Return a string that prints safely on legacy Windows consoles."""

    try:
        value.encode("cp1252")
        return value
    except UnicodeEncodeError:
        normalized = unicodedata.normalize("NFKD", value)
        return normalized.encode("ascii", errors="ignore").decode("ascii")


def main() -> None:
    """Run extraction, graph construction, visualization, and sample GraphRAG queries."""

    parser = argparse.ArgumentParser(description="Run GraphRAG demo.")
    parser.add_argument("--backend", choices=["networkx", "neo4j", "noderag"], default="networkx")
    parser.add_argument("--corpus", default="auto", help="auto, web, or path to .jsonl/.json/.txt corpus")
    args = parser.parse_args()

    config.ensure_dirs()
    start = time.perf_counter()
    corpus_path = corpus_input_path(args.corpus)
    paragraphs = load_corpus(corpus_path)
    llm_client = LLMClient()
    triples = TripleExtractor(llm_client=llm_client).extract(paragraphs)
    save_triples_csv(triples, str(config.TRIPLES_CSV_PATH))

    backend = create_backend(args.backend)
    backend.build_from_triples(triples)
    if args.backend == "networkx":
        backend.visualize(str(config.GRAPH_NETWORKX_PATH))
    elif args.backend == "noderag":
        backend.visualize(str(config.GRAPH_NETWORKX_PATH))

    graph_rag = GraphRAG(backend, llm_client)
    node_count = getattr(backend, "number_of_nodes", "N/A")
    edge_count = getattr(backend, "number_of_edges", "N/A")

    print("LAB Day 19 GraphRAG Demo")
    print(f"Backend: {args.backend}")
    print(f"Student: {console_safe(config.STUDENT_NAME)} ({config.STUDENT_ID})")
    print(f"Corpus source: {corpus_path}")
    print(f"Corpus paragraphs: {len(paragraphs)}")
    print(f"Triples extracted: {len(triples)}")
    print(f"Graph nodes: {node_count}")
    print(f"Graph edges: {edge_count}")
    print(f"Triples CSV: {config.TRIPLES_CSV_PATH}")
    if args.backend in {"networkx", "noderag"}:
        print(f"NetworkX graph image: {config.GRAPH_NETWORKX_PATH}")
    print(f"Indexing seconds: {time.perf_counter() - start:.3f}")
    print()

    for question in DEMO_QUESTIONS:
        result = graph_rag.answer(question)
        print(f"Q: {question}")
        print(f"A: {result['answer']}")
        print(f"Retrieved facts: {len(result['retrieved_facts'])}")
        print()

    backend.close()


if __name__ == "__main__":
    main()
