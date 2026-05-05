"""Project configuration and environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

CORPUS_PATH = DATA_DIR / "tech_company_corpus.txt"
CORPUS_JSONL_PATH = DATA_DIR / "tech_company_corpus.jsonl"
BENCHMARK_PATH = DATA_DIR / "benchmark_questions.json"

GRAPH_NETWORKX_PATH = OUTPUT_DIR / "graph_networkx.png"
GRAPH_IMAGE_PATH = GRAPH_NETWORKX_PATH
TRIPLES_CSV_PATH = OUTPUT_DIR / "graph_triples.csv"
BENCHMARK_CSV_PATH = OUTPUT_DIR / "benchmark_results.csv"
BENCHMARK_MD_PATH = OUTPUT_DIR / "benchmark_results.md"
COST_REPORT_PATH = OUTPUT_DIR / "cost_report.md"

load_dotenv(ROOT_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
USE_LLM_EXTRACTION = os.getenv("USE_LLM_EXTRACTION", "false").lower() == "true"
USE_LLM_ANSWER = os.getenv("USE_LLM_ANSWER", "false").lower() == "true"
USE_OPENAI_EMBEDDINGS = os.getenv("USE_OPENAI_EMBEDDINGS", "false").lower() == "true"
RETRIEVAL_BACKEND = os.getenv("RETRIEVAL_BACKEND", "auto").lower()
VECTOR_STORE_BACKEND = os.getenv("VECTOR_STORE_BACKEND", "auto").lower()
LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

STUDENT_ID = os.getenv("STUDENT_ID", "2A202600353")
STUDENT_NAME = os.getenv("STUDENT_NAME", "Bùi Hữu Huấn")

NEO4J_URI = os.getenv("NEO4J_URI", "").strip()
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", os.getenv("NEO4J_USER", "")).strip()
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "").strip()


def ensure_dirs() -> None:
    """Create project data and output directories."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def ensure_output_dir() -> None:
    """Backward-compatible alias for older modules."""

    ensure_dirs()
