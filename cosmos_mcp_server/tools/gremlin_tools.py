"""Gremlin-based graph MCP tools.

These tools provide native graph database operations via Azure Cosmos DB
Gremlin API, enabling entity search, relationship lookup, multi-hop traversal,
shortest path, neighbor queries, and knowledge persistence (self-growth).
"""

from __future__ import annotations

import structlog

from cosmos_mcp_server.db.gremlin_client import GremlinManager

logger = structlog.get_logger(__name__)


def gremlin_traverse(
    gremlin: GremlinManager,
    *,
    start_entity_id: str,
    max_depth: int = 3,
    relationship_types: list[str] | None = None,
) -> dict:
    """Native multi-hop graph traversal using Gremlin engine.

    Unlike the SQL-based traversal, this uses Cosmos DB Gremlin API
    for true graph database traversal with simplePath() dedup.

    Args:
        start_entity_id: Starting vertex ID.
        max_depth: Maximum hops (1-5). Default 3.
        relationship_types: Filter for edge types. None = all.

    Returns:
        Dict with nodes, edges, paths, and metadata.
    """
    return gremlin.traverse(
        start_entity_id=start_entity_id,
        max_depth=max_depth,
        relationship_types=relationship_types,
    )


def gremlin_neighbors(
    gremlin: GremlinManager,
    *,
    entity_id: str,
    direction: str = "both",
) -> dict:
    """Get immediate neighbors of an entity via Gremlin.

    Args:
        entity_id: Vertex ID.
        direction: 'out', 'in', or 'both'. Default 'both'.

    Returns:
        Dict with neighbors and connecting edges.
    """
    return gremlin.neighbors(entity_id=entity_id, direction=direction)


def gremlin_shortest_path(
    gremlin: GremlinManager,
    *,
    source_id: str,
    target_id: str,
    max_depth: int = 5,
) -> dict:
    """Find the shortest path between two entities via Gremlin.

    Args:
        source_id: Starting vertex ID.
        target_id: Ending vertex ID.
        max_depth: Maximum hops to search. Default 5.

    Returns:
        Dict with path nodes, found flag, and hop count.
    """
    return gremlin.shortest_path(
        source_id=source_id,
        target_id=target_id,
        max_depth=max_depth,
    )


def gremlin_graph_stats(gremlin: GremlinManager) -> dict:
    """Get Gremlin graph statistics (vertex/edge counts, labels).

    Returns:
        Dict with vertex_count, edge_count, vertex_labels, edge_labels.
    """
    return gremlin.get_stats()


def gremlin_search_entities(
    gremlin: GremlinManager,
    *,
    name_contains: str | None = None,
    entity_type: str | None = None,
    limit: int = 20,
) -> dict:
    """Search entities (vertices) in the Gremlin graph by name or type.

    Args:
        name_contains: Partial name match (case-insensitive).
        entity_type: Filter by entity type (e.g. Technology, Concept).
        limit: Max results (1-100). Default 20.

    Returns:
        Dict with 'entities' list.
    """
    return gremlin.search_vertices(
        name_contains=name_contains,
        entity_type=entity_type,
        limit=limit,
    )


def gremlin_search_relationships(
    gremlin: GremlinManager,
    *,
    entity_id: str,
    relationship_type: str | None = None,
    direction: str = "both",
) -> dict:
    """Search relationships (edges) for a specific entity in the Gremlin graph.

    Args:
        entity_id: Vertex ID to search from.
        relationship_type: Filter by edge label.
        direction: 'out', 'in', or 'both'. Default 'both'.

    Returns:
        Dict with 'relationships' list.
    """
    return gremlin.search_edges(
        entity_id=entity_id,
        relationship_type=relationship_type,
        direction=direction,
    )


def gremlin_store_knowledge(
    gremlin: GremlinManager,
    *,
    entities: list[dict],
    relationships: list[dict] | None = None,
) -> dict:
    """Store new entities and relationships into the Gremlin graph (self-growth).

    Args:
        entities: List of dicts with keys: id, name, entity_type, description.
        relationships: Optional list of dicts with keys: source_id, target_id,
                       relationship_type, description.

    Returns:
        Dict with counts of stored entities and relationships.
    """
    stored_entities = 0
    stored_rels = 0
    errors = []

    for entity in entities:
        try:
            eid = entity.get("id", "")
            name = entity.get("name", "")
            etype = entity.get("entity_type", "Concept")
            desc = entity.get("description", "")
            if not eid or not name:
                continue
            gremlin.add_vertex(
                entity_id=eid,
                name=name,
                entity_type=etype,
                description=desc,
                partition_key=etype.lower(),
            )
            stored_entities += 1
        except Exception as exc:
            errors.append(f"entity {entity.get('id')}: {exc}")

    for rel in (relationships or []):
        try:
            src = rel.get("source_id", "")
            tgt = rel.get("target_id", "")
            rtype = rel.get("relationship_type", "RELATED_TO")
            desc = rel.get("description", "")
            if not src or not tgt:
                continue
            gremlin.add_edge(
                source_id=src,
                target_id=tgt,
                relationship_type=rtype,
                description=desc,
            )
            stored_rels += 1
        except Exception as exc:
            errors.append(f"rel {src}->{tgt}: {exc}")

    logger.info(
        "gremlin.knowledge_stored",
        entities=stored_entities,
        relationships=stored_rels,
        errors=len(errors),
    )

    return {
        "stored_entities": stored_entities,
        "stored_relationships": stored_rels,
        "errors": errors[:5] if errors else [],
    }
