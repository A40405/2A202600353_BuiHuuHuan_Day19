"""Experimental NodeRAG backend wrapper with NetworkX fallback."""

from __future__ import annotations

from src.graph_backends.base import GraphBackend
from src.graph_backends.networkx_backend import NetworkXBackend
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class NodeRAGBackend(GraphBackend):
    """Demo NodeRAG adapter.

    NodeRAG APIs may vary by version. This wrapper tries to import the package,
    records availability, and delegates to NetworkX so the lab never crashes.
    """

    def __init__(self) -> None:
        """Initialize NodeRAG if importable, otherwise fallback to NetworkX."""

        self.fallback = NetworkXBackend()
        self.noderag = None
        self.available = False
        try:
            import noderag  # type: ignore

            self.noderag = noderag
            self.available = True
            LOGGER.info("NodeRAG import succeeded; demo wrapper still uses NetworkX-compatible storage.")
        except Exception as exc:
            LOGGER.warning("NodeRAG unavailable or API mismatch; using NetworkX fallback. Reason: %s", exc)

    def add_triple(self, subject: str, relation: str, object: str, metadata: dict | None = None) -> None:
        """Add triple to fallback graph."""

        self.fallback.add_triple(subject, relation, object, metadata)

    def build_from_triples(self, triples: list[dict]) -> None:
        """Build fallback graph from triples."""

        self.fallback.build_from_triples(triples)

    def get_neighbors(self, entity: str, hops: int = 2) -> list[dict]:
        """Retrieve neighbors via fallback graph."""

        return self.fallback.get_neighbors(entity, hops)

    def search_entity(self, entity_name: str) -> str | None:
        """Search entity via fallback graph."""

        return self.fallback.search_entity(entity_name)

    def visualize(self, output_path: str) -> None:
        """Visualize fallback graph."""

        self.fallback.visualize(output_path)

    def close(self) -> None:
        """Close fallback resources."""

        self.fallback.close()

    @property
    def number_of_nodes(self) -> int:
        """Return node count."""

        return self.fallback.number_of_nodes

    @property
    def number_of_edges(self) -> int:
        """Return edge count."""

        return self.fallback.number_of_edges
