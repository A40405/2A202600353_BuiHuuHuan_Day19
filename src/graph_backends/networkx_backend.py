"""NetworkX graph backend used as the default offline implementation."""

from __future__ import annotations

import difflib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx

from src.graph_backends.base import GraphBackend


class NetworkXBackend(GraphBackend):
    """In-memory MultiDiGraph backend with Matplotlib visualization."""

    def __init__(self) -> None:
        """Create an empty MultiDiGraph."""

        self.graph = nx.MultiDiGraph()

    def add_triple(self, subject: str, relation: str, object: str, metadata: dict | None = None) -> None:
        """Add a triple as nodes and a directed labeled edge."""

        metadata = metadata or {}
        self.graph.add_node(subject, label=subject)
        self.graph.add_node(object, label=object)
        self.graph.add_edge(
            subject,
            object,
            relation=relation,
            source_text=metadata.get("source_text", ""),
            confidence=float(metadata.get("confidence", 1.0)),
        )

    def get_neighbors(self, entity: str, hops: int = 2) -> list[dict]:
        """Return all edge facts inside a BFS subgraph around entity."""

        canonical = self.search_entity(entity)
        if canonical is None:
            return []
        undirected = self.graph.to_undirected()
        nodes = set(nx.single_source_shortest_path_length(undirected, canonical, cutoff=hops).keys())
        facts: list[dict] = []
        seen: set[tuple[str, str, str]] = set()
        for source, target, data in self.graph.edges(data=True):
            if source in nodes and target in nodes:
                key = (str(source).lower(), str(data.get("relation", "")), str(target).lower())
                if key not in seen:
                    facts.append(
                        {
                            "subject": source,
                            "relation": data.get("relation", ""),
                            "object": target,
                            "source_text": data.get("source_text", ""),
                            "confidence": data.get("confidence", 1.0),
                        }
                    )
                    seen.add(key)
        return facts

    def search_entity(self, entity_name: str) -> str | None:
        """Find an exact or fuzzy matching node."""

        nodes = [str(node) for node in self.graph.nodes]
        for node in nodes:
            if node.lower() == entity_name.lower():
                return node
        for node in nodes:
            if entity_name.lower() in node.lower() or node.lower() in entity_name.lower():
                return node
        matches = difflib.get_close_matches(entity_name, nodes, n=1, cutoff=0.35)
        return matches[0] if matches else None

    def visualize(self, output_path: str) -> None:
        """Render the graph to a PNG image."""

        plt.figure(figsize=(18, 13))
        simple = nx.DiGraph()
        edge_labels: dict[tuple[str, str], str] = {}
        for source, target, data in self.graph.edges(data=True):
            simple.add_node(source)
            simple.add_node(target)
            simple.add_edge(source, target)
            key = (source, target)
            relation = str(data.get("relation", ""))
            edge_labels[key] = relation if key not in edge_labels else f"{edge_labels[key]}/{relation}"
        pos = nx.spring_layout(simple, seed=42, k=0.85)
        nx.draw_networkx_nodes(simple, pos, node_size=1200, node_color="#d9f0ff", edgecolors="#24536b", linewidths=0.8)
        nx.draw_networkx_edges(simple, pos, arrows=True, arrowstyle="-|>", edge_color="#69737d", alpha=0.65)
        nx.draw_networkx_labels(simple, pos, font_size=8, font_weight="bold")
        nx.draw_networkx_edge_labels(simple, pos, edge_labels=edge_labels, font_size=6)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_path, dpi=180)
        plt.close()

    def close(self) -> None:
        """No external resources are held by NetworkX."""

    @property
    def number_of_nodes(self) -> int:
        """Return graph node count."""

        return self.graph.number_of_nodes()

    @property
    def number_of_edges(self) -> int:
        """Return graph edge count."""

        return self.graph.number_of_edges()
