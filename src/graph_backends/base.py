"""Abstract graph backend contract."""

from __future__ import annotations

from abc import ABC, abstractmethod


class GraphBackend(ABC):
    """Common interface for GraphRAG graph storage backends."""

    @abstractmethod
    def add_triple(self, subject: str, relation: str, object: str, metadata: dict | None = None) -> None:
        """Add one graph triple."""

    def build_from_triples(self, triples: list[dict]) -> None:
        """Build the backend graph from extracted triples."""

        for triple in triples:
            self.add_triple(
                triple["subject"],
                triple["relation"],
                triple["object"],
                {
                    "source_text": triple.get("source_text", ""),
                    "confidence": triple.get("confidence", 1.0),
                },
            )

    @abstractmethod
    def get_neighbors(self, entity: str, hops: int = 2) -> list[dict]:
        """Return facts around an entity within a hop cutoff."""

    @abstractmethod
    def search_entity(self, entity_name: str) -> str | None:
        """Find the canonical backend entity name."""

    @abstractmethod
    def visualize(self, output_path: str) -> None:
        """Visualize the graph if the backend supports it."""

    @abstractmethod
    def close(self) -> None:
        """Release backend resources."""
