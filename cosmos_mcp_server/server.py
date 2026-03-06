"""Cosmos DB GraphRAG MCP Server — main entry point.

Exposes knowledge graph operations via FastMCP Streamable HTTP transport.
All graph data lives in Azure Cosmos DB Gremlin API.

Tools:
    - gremlin_search_entities: Search entities by name/type
    - gremlin_search_relationships: Search relationships for an entity
    - gremlin_store_knowledge: Store new entities/relationships (self-growth)
    - gremlin_traverse: Multi-hop graph traversal
    - gremlin_neighbors: Get immediate neighbors
    - gremlin_shortest_path: Find shortest path between entities
    - gremlin_graph_stats: Graph statistics
"""

from __future__ import annotations

import structlog
from fastmcp import FastMCP

from cosmos_mcp_server.config import MCPServerSettings
from cosmos_mcp_server.tools import gremlin_tools as grt

structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
)
logger = structlog.get_logger(__name__)

# --- Bootstrap ----------------------------------------------------------------

settings = MCPServerSettings()

# Gremlin client (primary and only graph store)
gremlin = None
if settings.gremlin_enabled:
    from cosmos_mcp_server.db.gremlin_client import GremlinManager
    try:
        gremlin = GremlinManager(
            host=settings.gremlin_host,
            key=settings.gremlin_key,
            database=settings.gremlin_database,
            graph=settings.gremlin_graph,
        )
    except Exception as exc:
        logger.warning("gremlin.init_failed", error=str(exc))
        gremlin = None

mcp = FastMCP(
    name="CosmosGraphRAG",
    instructions=(
        "Cosmos DB GraphRAG MCP server. "
        "All operations use Azure Cosmos DB Gremlin API for graph queries, "
        "entity search, relationship lookup, traversal, and knowledge storage."
    ),
)


# --- Tools (Gremlin — primary graph store) ------------------------------------

if gremlin:

    @mcp.tool
    def gremlin_search_entities(
        name_contains: str | None = None,
        entity_type: str | None = None,
        limit: int = 20,
    ) -> dict:
        """Search entities in the knowledge graph by name or type.

        Args:
            name_contains: Partial name match (case-insensitive).
            entity_type: Filter by entity type (Technology, Concept, Process, Service, Feature, etc.).
            limit: Max results (1-100). Default 20.
        """
        return grt.gremlin_search_entities(
            gremlin,
            name_contains=name_contains,
            entity_type=entity_type,
            limit=limit,
        )

    @mcp.tool
    def gremlin_search_relationships(
        entity_id: str,
        relationship_type: str | None = None,
        direction: str = "both",
    ) -> dict:
        """Search relationships for a specific entity in the knowledge graph.

        Args:
            entity_id: Entity (vertex) ID.
            relationship_type: Filter by relationship type (USES, DEPENDS_ON, PART_OF, etc.).
            direction: 'out', 'in', or 'both'. Default 'both'.
        """
        return grt.gremlin_search_relationships(
            gremlin,
            entity_id=entity_id,
            relationship_type=relationship_type,
            direction=direction,
        )


    @mcp.tool
    def gremlin_store_knowledge(
        entities: list[dict],
        relationships: list[dict] | None = None,
    ) -> dict:
        """Store new knowledge (entities and relationships) into the Gremlin graph.

        Used by the agent to persist learned facts from external research,
        enabling the knowledge graph to grow over time (self-growth).

        Args:
            entities: List of entity dicts with keys: id, name, entity_type, description.
            relationships: Optional list of relationship dicts with keys: source_id, target_id, relationship_type, description.

        Returns:
            Dict with counts of stored entities and relationships.
        """
        return grt.gremlin_store_knowledge(
            gremlin,
            entities=entities,
            relationships=relationships,
        )

    @mcp.tool
    def gremlin_traverse(
        start_entity_id: str,
        max_depth: int = 3,
        relationship_types: list[str] | None = None,
    ) -> dict:
        """Multi-hop graph traversal using Gremlin.

        Args:
            start_entity_id: Starting vertex ID.
            max_depth: Maximum hops (1-5). Default 3.
            relationship_types: Filter edge types. None = all.
        """
        return grt.gremlin_traverse(
            gremlin,
            start_entity_id=start_entity_id,
            max_depth=max_depth,
            relationship_types=relationship_types,
        )

    @mcp.tool
    def gremlin_neighbors(
        entity_id: str,
        direction: str = "both",
    ) -> dict:
        """Get immediate neighbors of an entity.

        Args:
            entity_id: Vertex ID.
            direction: 'out', 'in', or 'both'. Default 'both'.
        """
        return grt.gremlin_neighbors(
            gremlin,
            entity_id=entity_id,
            direction=direction,
        )

    @mcp.tool
    def gremlin_shortest_path(
        source_id: str,
        target_id: str,
        max_depth: int = 5,
    ) -> dict:
        """Find shortest path between two entities.

        Args:
            source_id: Starting entity ID.
            target_id: Target entity ID.
            max_depth: Maximum hops. Default 5.
        """
        return grt.gremlin_shortest_path(
            gremlin,
            source_id=source_id,
            target_id=target_id,
            max_depth=max_depth,
        )

    @mcp.tool
    def gremlin_graph_stats() -> dict:
        """Get graph statistics (vertex/edge counts)."""
        return grt.gremlin_graph_stats(gremlin)


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request):
    """Health check with Gremlin connectivity status."""
    from starlette.responses import JSONResponse

    gremlin_ok = False
    if gremlin:
        gremlin_ok = gremlin.is_healthy()

    status = "healthy" if gremlin_ok else "degraded"
    code = 200 if gremlin_ok else 503

    return JSONResponse(
        {
            "status": status,
            "service": "CosmosGraphRAG MCP",
            "gremlin_connected": gremlin_ok,
        },
        status_code=code,
    )
