"""Data loading utilities."""

from __future__ import annotations

import json
from pathlib import Path


def load_corpus(path: str) -> list[str]:
    """Load corpus from txt, json, or jsonl.

    The lab spec keeps a txt corpus for compatibility, but this project also
    supports a structured JSONL corpus with a ``text`` field per record.
    """

    corpus_path = Path(path)
    if corpus_path.suffix.lower() == ".jsonl":
        documents: list[str] = []
        for line in corpus_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            documents.append(str(item.get("text", "")).strip())
        return [document for document in documents if document]
    if corpus_path.suffix.lower() == ".json":
        data = json.loads(corpus_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(item.get("text", item)).strip() for item in data if str(item.get("text", item)).strip()]

    text = corpus_path.read_text(encoding="utf-8")
    return [part.strip() for part in text.split("\n\n") if part.strip()]


def load_benchmark(path: str) -> list[dict]:
    """Load benchmark questions from a JSON file."""

    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("Benchmark JSON must contain a list of question objects.")
    return data
