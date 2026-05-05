"""Optional OpenAI client with safe offline fallback behavior."""

from __future__ import annotations

import json
import logging
from typing import Any

from src import config

logger = logging.getLogger(__name__)


class LLMClient:
    """Small wrapper around OpenAI chat calls used by extraction and QA."""

    def __init__(self) -> None:
        """Initialize the client only when an API key is available."""

        self.provider = self._select_provider()
        self.api_key = config.GITHUB_API_KEY if self.provider == "github" else config.OPENAI_API_KEY
        self.base_url = config.GITHUB_MODELS_BASE_URL if self.provider == "github" else None
        self.model = config.OPENAI_MODEL
        self.embedding_model = config.EMBEDDING_MODEL
        self.token_usage = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.client: Any | None = None
        self._warned_failure = False
        if self.api_key:
            try:
                from openai import OpenAI

                kwargs = {"api_key": self.api_key}
                if self.base_url:
                    kwargs["base_url"] = self.base_url
                self.client = OpenAI(**kwargs)
            except Exception as e:
                print(f"[WARNING] Failed to initialize OpenAI client: {e}")
                self.client = None

    def _select_provider(self) -> str:
        """Choose the LLM provider from config, preferring OpenAI in auto mode."""

        if config.LLM_PROVIDER == "github":
            return "github" if config.GITHUB_API_KEY else "openai"
        if config.LLM_PROVIDER == "openai":
            return "openai" if config.OPENAI_API_KEY else "github"
        if config.OPENAI_API_KEY:
            return "openai"
        return "github"

    @property
    def available(self) -> bool:
        """Return True when an OpenAI client is ready."""

        return self.client is not None

    def handle_failure(self, exc: Exception, operation: str) -> None:
        """Log one concise LLM warning and disable the client for auth failures."""

        status_code = getattr(exc, "status_code", None)
        message = str(exc)
        if status_code in {401, 403}:
            self.client = None
        if self._warned_failure:
            return
        self._warned_failure = True
        provider = "GitHub Models" if self.provider == "github" else "OpenAI"
        if status_code:
            logger.warning("%s failed with %s from %s. Falling back to offline rules.", operation, status_code, provider)
        else:
            logger.warning("%s failed from %s. Falling back to offline rules. Reason: %s", operation, provider, message)

    def record_usage(self, usage: Any) -> None:
        """Accumulate token usage returned by GitHub Models/OpenAI-compatible APIs."""

        if not usage:
            return
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.token_usage += total_tokens or prompt_tokens + completion_tokens

    @property
    def estimated_cost_usd(self) -> float:
        """Estimate GitHub Models cost from input/output token prices."""

        input_cost = self.prompt_tokens * config.GITHUB_INPUT_PRICE_PER_1M / 1_000_000
        output_cost = self.completion_tokens * config.GITHUB_OUTPUT_PRICE_PER_1M / 1_000_000
        return input_cost + output_cost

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
            self.record_usage(getattr(response, "usage", None))
            content = response.choices[0].message.content or "[]"
            parsed = json.loads(content)
            if not isinstance(parsed, list):
                return []
            return [item for item in parsed if isinstance(item, dict)]
        except Exception as exc:
            self.handle_failure(exc, "LLM triple extraction")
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
            self.record_usage(getattr(response, "usage", None))
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            self.handle_failure(exc, "LLM answer generation")
            first_line = next((line for line in context.splitlines() if line.strip()), "")
            return first_line or "I don't know based on the provided context."

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Create OpenAI embeddings for a list of texts."""

        if not self.available:
            return []
        try:
            response = self.client.embeddings.create(model=self.embedding_model, input=texts)
            self.record_usage(getattr(response, "usage", None))
            return [item.embedding for item in response.data]
        except Exception as exc:
            self.handle_failure(exc, "OpenAI embedding")
            return []
