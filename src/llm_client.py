"""Optional OpenAI client with safe offline fallback behavior."""

from __future__ import annotations

import json
from typing import Any

from src import config


class LLMClient:
    """Small wrapper around OpenAI chat calls used by extraction and QA."""

    def __init__(self) -> None:
        """Initialize the client only when an API key is available."""

        self.api_key = config.OPENAI_API_KEY
        self.model = config.OPENAI_MODEL
        self.embedding_model = config.EMBEDDING_MODEL
        self.token_usage = 0
        self.client: Any | None = None
        if self.api_key:
            try:
                from openai import OpenAI

                self.client = OpenAI(api_key=self.api_key)
            except Exception:
                self.client = None

    @property
    def available(self) -> bool:
        """Return True when an OpenAI client is ready."""

        return self.client is not None

    def extract_triples(self, text: str) -> list[dict]:
        """Extract triples from text using an LLM, returning [] on any failure."""

        if not self.available:
            return []

        prompt = (
            "Extract factual knowledge graph triples from the text. Return only a JSON array "
            'like [{"subject":"OpenAI","relation":"FOUNDED_BY","object":"Sam Altman"}]. '
            "Use relation labels such as FOUNDED_BY, FOUNDED_IN, ACQUIRED, INVESTED_IN, "
            "CREATED, OWNS, CEO_OF, PARTNERED_WITH, and INTEGRATED_WITH.\n\n"
            f"Text:\n{text}"
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            usage = getattr(response, "usage", None)
            if usage and getattr(usage, "total_tokens", None):
                self.token_usage += int(usage.total_tokens)
            content = response.choices[0].message.content or "[]"
            parsed = json.loads(content)
            if not isinstance(parsed, list):
                return []
            return [item for item in parsed if isinstance(item, dict)]
        except Exception:
            return []

    def answer(self, question: str, context: str) -> str:
        """Answer a question from context, using a deterministic fallback offline."""

        if not self.available:
            first_line = next((line for line in context.splitlines() if line.strip()), "")
            return first_line or "I don't know based on the provided context."

        prompt = (
            "You are a factual QA assistant. Answer the question using ONLY the provided context.\n"
            'If the answer is not present in the context, say: "I don\'t know based on the provided context."\n\n'
            f"Question:\n{question}\n\nContext:\n{context}\n\n"
            "Answer in Vietnamese if the question is Vietnamese, otherwise answer in English."
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            usage = getattr(response, "usage", None)
            if usage and getattr(usage, "total_tokens", None):
                self.token_usage += int(usage.total_tokens)
            return (response.choices[0].message.content or "").strip()
        except Exception:
            first_line = next((line for line in context.splitlines() if line.strip()), "")
            return first_line or "I don't know based on the provided context."

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Create OpenAI embeddings for a list of texts."""

        if not self.available:
            return []
        try:
            response = self.client.embeddings.create(model=self.embedding_model, input=texts)
            usage = getattr(response, "usage", None)
            if usage and getattr(usage, "total_tokens", None):
                self.token_usage += int(usage.total_tokens)
            return [item.embedding for item in response.data]
        except Exception as exc:
            print(f"[WARNING] OpenAI embedding failed; fallback will be used. Reason: {exc}")
            return []
