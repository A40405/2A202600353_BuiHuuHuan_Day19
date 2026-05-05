"""Optional Neo4j backend for graph database demonstrations."""

from __future__ import annotations

import re

from src.graph_backends.base import GraphBackend
from src.utils import config
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


def _rel_type(relation: str) -> str:
    """Convert a relation label to a safe Cypher relationship type."""

    safe = re.sub(r"[^A-Z0-9_]", "_", relation.upper())
    return safe or "RELATED_TO"


class Neo4jBackend(GraphBackend):
    """Neo4j adapter that skips gracefully when config or driver is missing."""

    def __init__(self) -> None:
        """Connect to Neo4j when environment variables are present."""

        self.driver = None
        self.available = False
        if not (config.NEO4J_URI and config.NEO4J_USERNAME and config.NEO4J_PASSWORD):
            LOGGER.warning("Neo4j config missing; Neo4j backend will skip writes.")
            return
        try:
            from neo4j import GraphDatabase

            self.driver = GraphDatabase.driver(
                config.NEO4J_URI,
                auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD),
            )
            self.driver.verify_connectivity()
            self.available = True
        except Exception as exc:
            LOGGER.warning("Neo4j unavailable; skipping writes. Reason: %s", exc)

    def add_triple(self, subject: str, relation: str, object: str, metadata: dict | None = None) -> None:
        """MERGE one triple into Neo4j if connected."""

        if not self.available or self.driver is None:
            return
        metadata = metadata or {}
        query = (
            "MERGE (s:Entity {name: $subject}) "
            "MERGE (o:Entity {name: $object}) "
            f"MERGE (s)-[r:{_rel_type(relation)}]->(o) "
            "SET r.source_text = $source_text, r.confidence = $confidence"
        )
        with self.driver.session() as session:
            session.run(
                query,
                subject=subject,
                object=object,
                source_text=metadata.get("source_text", ""),
                confidence=float(metadata.get("confidence", 1.0)),
            )

    def get_neighbors(self, entity: str, hops: int = 2) -> list[dict]:
        """Fetch up to two-hop facts around an entity from Neo4j."""

        if not self.available or self.driver is None:
            return []
        query = (
            "MATCH (start:Entity {name: $entity})-[r*1..2]-(n:Entity) "
            "UNWIND r AS rel "
            "WITH DISTINCT startNode(rel) AS s, rel, endNode(rel) AS o "
            "RETURN s.name AS subject, type(rel) AS relation, o.name AS object, "
            "rel.source_text AS source_text, rel.confidence AS confidence LIMIT 100"
        )
        with self.driver.session() as session:
            rows = session.run(query, entity=entity, hops=hops)
            return [dict(row) for row in rows]

    def search_entity(self, entity_name: str) -> str | None:
        """Find a Neo4j Entity by case-insensitive exact match."""

        if not self.available or self.driver is None:
            return None
        query = "MATCH (e:Entity) WHERE toLower(e.name)=toLower($name) RETURN e.name AS name LIMIT 1"
        with self.driver.session() as session:
            row = session.run(query, name=entity_name).single()
            return row["name"] if row else None

    def visualize(self, output_path: str) -> None:
        """Neo4j visualization is done in Browser/Bloom, not via PNG here."""

        LOGGER.info("Use Neo4j Browser MATCH (n)-[r]->(m) RETURN n,r,m for visualization.")

    def export_cypher_queries(self, triples: list[dict]) -> list[str]:
        """Return example Cypher MERGE queries for reporting/debugging."""

        queries = []
        for triple in triples:
            rel = _rel_type(triple["relation"])
            queries.append(
                "MERGE (s:Entity {name: '%s'}) MERGE (o:Entity {name: '%s'}) MERGE (s)-[:%s]->(o);"
                % (triple["subject"].replace("'", "\\'"), triple["object"].replace("'", "\\'"), rel)
            )
        return queries

    def close(self) -> None:
        """Close the Neo4j driver if it exists."""

        if self.driver is not None:
            self.driver.close()
