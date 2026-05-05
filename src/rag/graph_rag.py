"""GraphRAG query engine built on the backend abstraction."""

from __future__ import annotations

from src.extraction.entity_extractor import EntityExtractor
from src.graph_backends.base import GraphBackend
from src.llm_client import LLMClient
from src.rag.textualizer import textualize_facts
from src.utils import config


class GraphRAG:
    """Retrieve a two-hop graph neighborhood and answer from textualized facts."""

    def __init__(self, backend: GraphBackend, llm_client: LLMClient | None = None) -> None:
        """Initialize with a graph backend and optional LLM client."""

        self.backend = backend
        self.llm_client = llm_client or (LLMClient() if config.USE_LLM_ANSWER else None)

    def _candidate_entities(self) -> list[str]:
        """Return backend node names when the backend exposes a NetworkX graph."""

        from src.extraction.triple_extractor import KNOWN_ENTITIES

        graph = getattr(self.backend, "graph", None)
        if graph is not None:
            return [str(node) for node in graph.nodes]
        fallback = getattr(self.backend, "fallback", None)
        graph = getattr(fallback, "graph", None)
        return [str(node) for node in graph.nodes] if graph is not None else KNOWN_ENTITIES

    def extract_query_entities(self, question: str) -> list[str]:
        """Extract likely graph entities from the question."""

        extractor = EntityExtractor(self._candidate_entities())
        return extractor.extract(question)

    def retrieve_subgraph(self, question: str, hops: int = 2) -> list[dict]:
        """Retrieve facts around all detected entities."""

        facts: list[dict] = []
        seen: set[tuple[str, str, str]] = set()
        for entity in self.extract_query_entities(question):
            canonical = self.backend.search_entity(entity) or entity
            for fact in self.backend.get_neighbors(canonical, hops=hops):
                key = (
                    str(fact.get("subject", "")).lower(),
                    str(fact.get("relation", "")),
                    str(fact.get("object", "")).lower(),
                )
                if key not in seen:
                    facts.append(fact)
                    seen.add(key)
        return facts

    def _offline_answer(self, question: str, facts: list[dict]) -> str:
        """Build a deterministic extractive answer from scored graph facts."""

        if not facts:
            return "I don't know based on the provided context."
        question_lower = question.lower()
        required_relations: set[str] = set()
        if "invest" in question_lower:
            required_relations.add("INVESTED_IN")
        if "found" in question_lower:
            required_relations.update({"FOUNDED_BY", "FOUNDED_IN", "FOUNDED_ON"})
        if required_relations and not any(str(fact.get("relation", "")).upper() in required_relations for fact in facts):
            return "I don't know based on the provided context."
        tokens = {token.strip("?,.").lower() for token in question.split() if len(token) > 2}
        entity_names = {entity.lower() for entity in self.extract_query_entities(question)}
        relation_boosts = {
            "own": {"OWNS": 7, "ACQUIRED_BY": 3},
            "acquir": {"ACQUIRED_BY": 7, "OWNS": 3},
            "found": {"FOUNDED_BY": 7, "FOUNDED_IN": 5},
            "ceo": {"CEO_OF": 7},
            "invest": {"INVESTED_IN": 7},
            "partner": {"PARTNERED_WITH": 7},
            "develop": {"DEVELOPED": 7},
            "created": {"DEVELOPED": 7},
            "headquarter": {"HEADQUARTERED_IN": 7},
            "compet": {"COMPETES_WITH": 7},
            "connect": {"OWNS": 2, "ACQUIRED_BY": 2, "INVESTED_IN": 2, "PARTNERED_WITH": 2, "FOUNDED_BY": 2},
        }

        def score(fact: dict) -> int:
            subject = str(fact.get("subject", "")).lower()
            relation = str(fact.get("relation", "")).upper()
            obj = str(fact.get("object", "")).lower()
            endpoints = f"{subject} {obj}"
            source = str(fact.get("source_text", "")).lower()
            value = 0
            value += 5 * sum(1 for token in tokens if token in endpoints)
            value += sum(1 for token in tokens if token in source)
            value += 4 * sum(1 for entity in entity_names if entity in endpoints)
            if len(entity_names) >= 2 and sum(1 for entity in entity_names if entity in endpoints) >= 2:
                value += 10
            for hint, boosts in relation_boosts.items():
                if hint in question.lower():
                    value += boosts.get(relation, 0)
            return value

        ranked = sorted(facts, key=score, reverse=True)[:5]
        return " ".join(textualize_facts(ranked).splitlines())

    def answer(self, question: str) -> dict:
        """Answer a question with GraphRAG."""

        facts = self.retrieve_subgraph(question, hops=2)
        context = textualize_facts(facts, include_source=True)
        answer = (
            self.llm_client.answer(question, context)
            if config.USE_LLM_ANSWER and self.llm_client and self.llm_client.available
            else self._offline_answer(question, facts)
        )
        return {
            "question": question,
            "answer": answer,
            "retrieved_facts": facts,
            "context": context,
            "method": "GraphRAG",
        }


GraphRAGQueryEngine = GraphRAG
