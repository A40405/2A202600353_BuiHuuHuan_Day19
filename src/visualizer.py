"""Graph visualization utilities."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx


def visualize_graph(graph: nx.MultiDiGraph, output_path: str) -> None:
    """Render a readable knowledge graph image to disk."""

    plt.figure(figsize=(18, 13))
    simple = nx.DiGraph()
    edge_labels: dict[tuple[str, str], str] = {}
    for source, target, data in graph.edges(data=True):
        simple.add_node(source)
        simple.add_node(target)
        simple.add_edge(source, target)
        key = (source, target)
        relation = data.get("relation", "")
        edge_labels[key] = relation if key not in edge_labels else f"{edge_labels[key]}/{relation}"

    pos = nx.spring_layout(simple, seed=42, k=0.8)
    nx.draw_networkx_nodes(simple, pos, node_size=1200, node_color="#d9f0ff", edgecolors="#24536b", linewidths=0.8)
    nx.draw_networkx_edges(simple, pos, arrows=True, arrowstyle="-|>", width=1.0, edge_color="#6c757d", alpha=0.65)
    nx.draw_networkx_labels(simple, pos, font_size=8, font_weight="bold")
    nx.draw_networkx_edge_labels(simple, pos, edge_labels=edge_labels, font_size=6, label_pos=0.55)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
