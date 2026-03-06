"""Integration tests for the Gremlin MCP server tools."""

import pytest

from cosmos_mcp_server.db.gremlin_client import GremlinManager


@pytest.fixture(scope="module")
def gremlin():
    """Create a GremlinManager connected to the real DB."""
    g = GremlinManager()
    yield g
    g.close()


@pytest.mark.integration
class TestGremlinConnection:
    """Test Gremlin connectivity and basic operations."""

    def test_get_stats(self, gremlin):
        stats = gremlin.get_stats()
        assert "vertex_count" in stats
        assert "edge_count" in stats
        assert isinstance(stats["vertex_count"], int)

    def test_add_and_search_vertex(self, gremlin):
        # Add a test vertex
        gremlin.add_vertex(
            entity_id="test_entity_001",
            name="Test Entity",
            entity_type="Concept",
            description="A test entity for integration testing",
            partition_key="concept",
        )

        # Search by name
        result = gremlin.search_vertices(
            name_contains="Test Entity",
        )
        assert result["total"] >= 1
        names = [e["name"] for e in result["entities"]]
        assert "Test Entity" in names

        # Cleanup
        gremlin.submit(
            "g.V(eid).drop()",
            {"eid": "test_entity_001"},
        )

    def test_add_edge_and_neighbors(self, gremlin):
        # Add two vertices and an edge
        gremlin.add_vertex(
            entity_id="test_src",
            name="Source",
            entity_type="Concept",
            partition_key="concept",
        )
        gremlin.add_vertex(
            entity_id="test_tgt",
            name="Target",
            entity_type="Concept",
            partition_key="concept",
        )
        gremlin.add_edge(
            source_id="test_src",
            target_id="test_tgt",
            relationship_type="RELATED_TO",
            description="test relationship",
        )

        # Check neighbors
        result = gremlin.neighbors(
            entity_id="test_src",
            direction="out",
        )
        assert result["total"] >= 1

        # Cleanup
        gremlin.submit("g.V('test_src').drop()")
        gremlin.submit("g.V('test_tgt').drop()")

    def test_search_by_type(self, gremlin):
        result = gremlin.search_vertices(
            entity_type="Technology",
            limit=5,
        )
        # May be empty if graph is truncated
        assert "entities" in result
        assert isinstance(result["entities"], list)
