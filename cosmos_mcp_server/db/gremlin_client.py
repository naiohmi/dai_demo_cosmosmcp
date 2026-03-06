"""Gremlin client for Azure Cosmos DB Gremlin API.

Provides native graph traversal operations (multi-hop, shortest path, etc.)
that complement the NoSQL API's vector search capabilities.
"""

from __future__ import annotations

import os
from typing import Any

import structlog
from gremlin_python.driver import client as gremlin_client, serializer

logger = structlog.get_logger(__name__)

# Gremlin Python uses asyncio internally; allow nested loops for compatibility
import nest_asyncio
nest_asyncio.apply()


class GremlinManager:
    """Manages connections and queries to Azure Cosmos DB Gremlin API."""

    def __init__(
        self,
        host: str | None = None,
        key: str | None = None,
        database: str | None = None,
        graph: str | None = None,
    ) -> None:
        self.host = host or os.getenv("GREMLIN_HOST", "")
        self.key = key or os.getenv("GREMLIN_KEY", "")
        self.database = database or os.getenv("GREMLIN_DATABASE", "graphrag_graph")
        self.graph = graph or os.getenv("GREMLIN_GRAPH", "knowledge_graph")

        endpoint = f"wss://{self.host}:443/"
        username = f"/dbs/{self.database}/colls/{self.graph}"

        self._client = gremlin_client.Client(
            endpoint,
            "g",
            username=username,
            password=self.key,
            message_serializer=serializer.GraphSONSerializersV2d0(),
        )
        logger.info("gremlin.connected", host=self.host, database=self.database)

    def submit(self, query: str, bindings: dict | None = None) -> list[Any]:
        """Submit a Gremlin query with timeout."""
        import concurrent.futures

        try:
            future = self._client.submitAsync(
                query, bindings=bindings,
            )
            results = future.result(
                timeout=15,
            ).all().result()
        except concurrent.futures.TimeoutError:
            logger.error(
                "gremlin.timeout", query=query[:80],
            )
            raise ConnectionError(
                "Gremlin query timed out (15s)"
            )
        except Exception as exc:
            logger.error(
                "gremlin.query_error",
                query=query[:80],
                error=str(exc),
            )
            raise
        logger.debug(
            "gremlin.query",
            query=query[:80],
            result_count=len(results),
        )
        return results

    def is_healthy(self) -> bool:
        """Check if Gremlin connection is alive (5s timeout)."""
        import concurrent.futures
        import threading

        result = [False]

        def _check():
            try:
                future = self._client.submitAsync(
                    "g.V().count()",
                )
                future.result(timeout=5).all().result()
                result[0] = True
            except Exception:
                result[0] = False

        t = threading.Thread(target=_check, daemon=True)
        t.start()
        t.join(timeout=5)
        return result[0]

    def close(self) -> None:
        """Close the Gremlin connection."""
        self._client.close()

    # -- Vertex operations -----------------------------------------------------

    def add_vertex(
        self,
        entity_id: str,
        name: str,
        entity_type: str,
        description: str = "",
        partition_key: str = "default",
    ) -> list:
        """Add or update a vertex (entity) in the graph.

        Args:
            entity_id: Unique entity identifier.
            name: Entity name.
            entity_type: Entity type label.
            description: Entity description.
            partition_key: Partition key value.
        """
        query = (
            "g.V(eid).fold().coalesce("
            "  unfold(),"
            "  addV(label).property('id', eid).property('partitionKey', pk)"
            ")"
            ".property('name', name)"
            ".property('entity_type', etype)"
            ".property('description', desc)"
        )
        return self.submit(query, {
            "eid": entity_id,
            "label": entity_type,
            "pk": partition_key,
            "name": name,
            "etype": entity_type,
            "desc": description,
        })

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        relationship_type: str,
        description: str = "",
        weight: float = 1.0,
    ) -> list:
        """Add an edge (relationship) between two vertices.

        Args:
            source_id: Source vertex ID.
            target_id: Target vertex ID.
            relationship_type: Edge label.
            description: Edge description.
            weight: Edge weight.
        """
        query = (
            "g.V(src).as('a')"
            ".V(tgt).as('b')"
            ".coalesce("
            "  select('a').outE(relType).where(inV().as('b')),"
            "  addE(relType).from('a').to('b')"
            ")"
            ".property('description', desc)"
            ".property('weight', w)"
        )
        return self.submit(query, {
            "src": source_id,
            "tgt": target_id,
            "relType": relationship_type,
            "desc": description,
            "w": weight,
        })

    # -- Traversal operations --------------------------------------------------

    def traverse(
        self,
        start_entity_id: str,
        max_depth: int = 2,
        relationship_types: list[str] | None = None,
    ) -> dict:
        """Native multi-hop graph traversal using Gremlin.

        Args:
            start_entity_id: Starting vertex ID.
            max_depth: Maximum traversal depth (1-5).
            relationship_types: Filter for edge labels. None = all.

        Returns:
            Dict with nodes, edges, and paths.
        """
        max_depth = max(1, min(max_depth, 5))

        if relationship_types:
            edge_filter = ",".join(f"'{rt}'" for rt in relationship_types)
            query = (
                f"g.V(startId)"
                f".repeat(outE({edge_filter}).inV().simplePath())"
                f".times({max_depth})"
                f".path()"
                f".by(valueMap(true))"
                f".limit(100)"
            )
        else:
            query = (
                f"g.V(startId)"
                f".repeat(outE().inV().simplePath())"
                f".times({max_depth})"
                f".path()"
                f".by(valueMap(true))"
                f".limit(100)"
            )

        try:
            results = self.submit(query, {"startId": start_entity_id})
        except Exception as exc:
            logger.error("gremlin.traverse_error", error=str(exc))
            return {"nodes": [], "edges": [], "paths": [], "metadata": {
                "start_entity_id": start_entity_id, "error": str(exc),
            }}

        nodes, edges, paths = _parse_paths(results, start_entity_id)

        return {
            "nodes": nodes,
            "edges": edges,
            "paths": paths,
            "metadata": {
                "start_entity_id": start_entity_id,
                "max_depth": max_depth,
                "total_nodes": len(nodes),
                "total_edges": len(edges),
                "total_paths": len(paths),
            },
        }

    def neighbors(self, entity_id: str, direction: str = "both") -> dict:
        """Get immediate neighbors of an entity.

        Args:
            entity_id: Vertex ID.
            direction: 'out', 'in', or 'both'.

        Returns:
            Dict with neighboring vertices and connecting edges.
        """
        dir_fn = {"out": "outE", "in": "inE", "both": "bothE"}.get(direction, "bothE")
        query = f"g.V(eid).{dir_fn}().as('e').otherV().as('v').select('e','v').by(valueMap(true)).limit(50)"

        try:
            results = self.submit(query, {"eid": entity_id})
        except Exception as exc:
            logger.error("gremlin.neighbors_error", error=str(exc))
            return {"neighbors": [], "edges": [], "error": str(exc)}

        neighbors = []
        edges = []
        seen_ids = set()

        for r in results:
            v = r.get("v", {})
            e = r.get("e", {})
            vid = _extract_id(v)
            if vid and vid not in seen_ids:
                seen_ids.add(vid)
                neighbors.append({
                    "id": vid,
                    "name": _extract_prop(v, "name"),
                    "entity_type": _extract_prop(v, "entity_type"),
                    "description": _extract_prop(v, "description"),
                })
            edges.append({
                "type": _extract_prop(e, "label", e.get("label", "")),
                "description": _extract_prop(e, "description"),
                "weight": _extract_prop(e, "weight", 1.0),
            })

        return {"neighbors": neighbors, "edges": edges, "total": len(neighbors)}

    def shortest_path(
        self,
        source_id: str,
        target_id: str,
        max_depth: int = 5,
    ) -> dict:
        """Find shortest path between two entities.

        Args:
            source_id: Start vertex ID.
            target_id: End vertex ID.
            max_depth: Maximum hops to search.

        Returns:
            Dict with path vertices and edges.
        """
        query = (
            "g.V(src)"
            f".repeat(both().simplePath()).until(hasId(tgt)).times({max_depth})"
            ".path()"
            ".by(valueMap(true))"
            ".limit(1)"
        )

        try:
            results = self.submit(query, {"src": source_id, "tgt": target_id})
        except Exception as exc:
            return {"path": [], "found": False, "error": str(exc)}

        if not results:
            return {"path": [], "found": False, "hops": 0}

        path_data = results[0] if results else {}
        path_nodes = []
        if isinstance(path_data, dict) and "objects" in path_data:
            for obj in path_data["objects"]:
                path_nodes.append({
                    "id": _extract_id(obj),
                    "name": _extract_prop(obj, "name"),
                    "entity_type": _extract_prop(obj, "entity_type"),
                })
        elif isinstance(path_data, list):
            for obj in path_data:
                path_nodes.append({
                    "id": _extract_id(obj),
                    "name": _extract_prop(obj, "name"),
                    "entity_type": _extract_prop(obj, "entity_type"),
                })

        return {
            "path": path_nodes,
            "found": len(path_nodes) > 0,
            "hops": max(0, len(path_nodes) - 1),
        }

    def get_stats(self) -> dict:
        """Get graph statistics."""
        try:
            vertex_count = self.submit("g.V().count()")[0]
            edge_count = self.submit("g.E().count()")[0]
            labels = self.submit("g.V().label().dedup()")
            edge_labels = self.submit("g.E().label().dedup()")
        except Exception as exc:
            return {"error": str(exc)}

        return {
            "vertex_count": vertex_count,
            "edge_count": edge_count,
            "vertex_labels": labels,
            "edge_labels": edge_labels,
        }

    def search_vertices(
        self,
        name_contains: str | None = None,
        entity_type: str | None = None,
        limit: int = 20,
    ) -> dict:
        """Search vertices by name (case-insensitive contains) and/or entity type.

        Args:
            name_contains: Partial name match (case-insensitive).
            entity_type: Vertex label / entity_type filter.
            limit: Max results.

        Returns:
            Dict with 'entities' list.
        """
        limit = max(1, min(limit, 100))

        # Cosmos Gremlin TextP.containing is case-sensitive.
        # Entity names are stored in title case (e.g., "Graphrag").
        # Try both the original search term and title-cased version.
        name_variants = []
        if name_contains:
            name_variants = list({name_contains, name_contains.title(), name_contains.lower(), name_contains.upper()})

        if entity_type and name_variants:
            # OR across case variants using union()
            has_clauses = ", ".join(
                f"__.has('name', TextP.containing('{v}'))" for v in name_variants
            )
            query = (
                f"g.V().has('entity_type', etype)"
                f".or({has_clauses})"
                f".valueMap(true).limit({limit})"
            )
            bindings = {"etype": entity_type}
        elif entity_type:
            query = f"g.V().has('entity_type', etype).valueMap(true).limit({limit})"
            bindings = {"etype": entity_type}
        elif name_variants:
            has_clauses = ", ".join(
                f"__.has('name', TextP.containing('{v}'))" for v in name_variants
            )
            query = (
                f"g.V().or({has_clauses})"
                f".valueMap(true).limit({limit})"
            )
            bindings = {}
        else:
            query = f"g.V().valueMap(true).limit({limit})"
            bindings = {}

        try:
            results = self.submit(query, bindings)
        except Exception as exc:
            logger.error("gremlin.search_vertices_error", error=str(exc))
            return {"entities": [], "error": str(exc)}

        entities = []
        for r in results:
            entities.append({
                "id": _extract_id(r),
                "name": _extract_prop(r, "name"),
                "entity_type": _extract_prop(r, "entity_type"),
                "description": _extract_prop(r, "description"),
            })

        return {"entities": entities, "total": len(entities)}

    def search_edges(
        self,
        entity_id: str,
        relationship_type: str | None = None,
        direction: str = "both",
    ) -> dict:
        """Search edges connected to a vertex.

        Args:
            entity_id: Vertex ID.
            relationship_type: Filter by edge label.
            direction: 'out', 'in', or 'both'.

        Returns:
            Dict with 'relationships' list.
        """
        dir_fn = {"out": "outE", "in": "inE", "both": "bothE"}.get(direction, "bothE")

        if relationship_type:
            query = (
                f"g.V(eid).{dir_fn}(relType)"
                f".as('e').otherV().as('v')"
                f".select('e','v').by(valueMap(true)).limit(50)"
            )
            bindings = {"eid": entity_id, "relType": relationship_type}
        else:
            query = (
                f"g.V(eid).{dir_fn}()"
                f".as('e').otherV().as('v')"
                f".select('e','v').by(valueMap(true)).limit(50)"
            )
            bindings = {"eid": entity_id}

        try:
            results = self.submit(query, bindings)
        except Exception as exc:
            logger.error("gremlin.search_edges_error", error=str(exc))
            return {"relationships": [], "error": str(exc)}

        relationships = []
        for r in results:
            e = r.get("e", {})
            v = r.get("v", {})
            relationships.append({
                "relationship_type": _extract_prop(e, "label", e.get("label", "")),
                "description": _extract_prop(e, "description"),
                "weight": _extract_prop(e, "weight", 1.0),
                "connected_entity": {
                    "id": _extract_id(v),
                    "name": _extract_prop(v, "name"),
                    "entity_type": _extract_prop(v, "entity_type"),
                },
            })

        return {"relationships": relationships, "total": len(relationships)}


# -- Helpers -------------------------------------------------------------------

def _parse_paths(path_results: list, start_id: str) -> tuple[list, list, list]:
    """Parse Gremlin path results into nodes, edges, and paths."""
    nodes_map: dict[str, dict] = {}
    edges: list[dict] = []
    paths: list[list[str]] = []

    for path_obj in path_results:
        path_list: list[str] = []
        items = path_obj if isinstance(path_obj, list) else path_obj.get("objects", [])

        for i, item in enumerate(items):
            item_id = _extract_id(item)
            if not item_id:
                continue

            if i % 2 == 0:  # Vertex (even positions)
                if item_id not in nodes_map:
                    nodes_map[item_id] = {
                        "id": item_id,
                        "name": _extract_prop(item, "name"),
                        "entity_type": _extract_prop(item, "entity_type"),
                        "description": _extract_prop(item, "description"),
                    }
                path_list.append(item_id)
            else:  # Edge (odd positions)
                edges.append({
                    "type": _extract_prop(item, "label", ""),
                    "description": _extract_prop(item, "description"),
                    "weight": _extract_prop(item, "weight", 1.0),
                })

        if path_list:
            paths.append(path_list)

    return list(nodes_map.values()), edges, paths


def _extract_id(obj: Any) -> str:
    """Extract ID from a Gremlin valueMap result."""
    if isinstance(obj, dict):
        raw = obj.get("id", obj.get("T.id", ""))
        if isinstance(raw, list):
            return str(raw[0]) if raw else ""
        return str(raw)
    return str(obj)


def _extract_prop(obj: Any, key: str, default: Any = "") -> Any:
    """Extract a property from a Gremlin valueMap result (values are lists)."""
    if not isinstance(obj, dict):
        return default
    val = obj.get(key, default)
    if isinstance(val, list):
        return val[0] if val else default
    return val
