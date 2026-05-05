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


def _env(name: str, default: str = "") -> str:
    """Read an environment value while ignoring template placeholders."""

    value = os.getenv(name, default).strip()
    if value.lower().startswith("your_") or value.lower() in {"changeme", "none", "null"}:
        return ""
    return value


def _env_bool(name: str, default: str = "false") -> bool:
    """Read a conventional boolean environment variable."""

    return _env(name, default).lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: str) -> float:
    """Read a numeric environment variable with a safe fallback."""

    try:
        return float(_env(name, default))
    except ValueError:
        return float(default)


OPENAI_API_KEY = _env("OPENAI_API_KEY")
OPENAI_MODEL = _env("OPENAI_MODEL", "gpt-4o-mini") or "gpt-4o-mini"
GITHUB_API_KEY = _env("GITHUB_API_KEY")
GITHUB_MODELS_BASE_URL = _env("GITHUB_MODELS_BASE_URL", "https://models.inference.ai.azure.com") or "https://models.inference.ai.azure.com"
LLM_PROVIDER = _env("LLM_PROVIDER", "auto").lower() or "auto"
GITHUB_INPUT_PRICE_PER_1M = _env_float("GITHUB_INPUT_PRICE_PER_1M", "0.15")
GITHUB_OUTPUT_PRICE_PER_1M = _env_float("GITHUB_OUTPUT_PRICE_PER_1M", "0.60")
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "text-embedding-3-small") or "text-embedding-3-small"
USE_LLM_EXTRACTION = _env_bool("USE_LLM_EXTRACTION")
USE_LLM_ANSWER = _env_bool("USE_LLM_ANSWER")
USE_OPENAI_EMBEDDINGS = _env_bool("USE_OPENAI_EMBEDDINGS")
RETRIEVAL_BACKEND = _env("RETRIEVAL_BACKEND", "auto").lower() or "auto"
VECTOR_STORE_BACKEND = _env("VECTOR_STORE_BACKEND", "auto").lower() or "auto"
LOCAL_EMBEDDING_MODEL = _env("LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2") or "sentence-transformers/all-MiniLM-L6-v2"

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
