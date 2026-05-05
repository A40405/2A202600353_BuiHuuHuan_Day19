"""Knowledge graph construction helpers."""

from __future__ import annotations

import pandas as pd
import networkx as nx


def build_graph(triples: list[dict]) -> nx.MultiDiGraph:
    """Build a NetworkX MultiDiGraph from triples."""

    graph = nx.MultiDiGraph()
    for triple in triples:
        subject = triple["subject"]
        obj = triple["object"]
        graph.add_node(subject, label=subject)
        graph.add_node(obj, label=obj)
        graph.add_edge(subject, obj, relation=triple["relation"], source_text=triple.get("source_text", ""))
    return graph


def save_triples_csv(triples: list[dict], path: str) -> None:
    """Save triples to CSV."""

    pd.DataFrame(triples, columns=["subject", "relation", "object", "source_text", "confidence"]).to_csv(
        path, index=False, encoding="utf-8"
    )
