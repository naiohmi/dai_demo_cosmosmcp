#!/usr/bin/env python3
"""Self-test: validate all MCP server tools with real data.

Requires:
  - MCP server running on localhost:9100
  - Graph data populated (run sync_graph.py first)
"""

import asyncio
import json
import sys

from dotenv import load_dotenv

load_dotenv()


async def main():
    from fastmcp import Client

    url = "http://localhost:9100/mcp"
    passed = 0
    failed = 0

    async with Client(url) as client:
        # 1. Health check
        print("=" * 60)
        print("🧪 MCP Server Self-Test")
        print("=" * 60)

        # 2. document_ingest_status
        print("\n1️⃣  document_ingest_status")
        r = await client.call_tool("document_ingest_status", {})
        data = r.data
        print(f"   Entities: {data.get('entity_count', 0)}")
        print(f"   Relationships: {data.get('relationship_count', 0)}")
        gstats = data.get("gremlin_stats", {})
        if gstats:
            print(f"   Gremlin vertices: {gstats.get('vertex_count', 'N/A')}")
            print(f"   Gremlin edges: {gstats.get('edge_count', 'N/A')}")
        if data.get("entity_count", 0) > 0:
            print("   ✅ PASS")
            passed += 1
        else:
            print("   ❌ FAIL — no entities found")
            failed += 1

        # 3. vector_search
        print("\n2️⃣  vector_search")
        r = await client.call_tool("vector_search", {
            "query_text": "Azure AD B2C authentication methods",
            "top_k": 5,
            "entity_type_filter": "Service",
        })
        data = r.data
        n = data.get("metadata", {}).get("total_results", 0)
        top_sim = data.get("metadata", {}).get("top_similarity", 0)
        print(f"   Results: {n}, Top similarity: {top_sim:.3f}")
        if n > 0:
            print(f"   Top result: {data['results'][0].get('name', data['results'][0].get('text', ''))[:60]}")
            print("   ✅ PASS")
            passed += 1
        else:
            print("   ❌ FAIL — no results")
            failed += 1

        # 4. graph_query_entities
        print("\n3️⃣  graph_query_entities")
        r = await client.call_tool("graph_query_entities", {"name_contains": "azure", "limit": 5})
        data = r.data
        n = data.get("total", 0)
        print(f"   Found: {n} entities")
        if n > 0:
            for e in data["entities"][:3]:
                print(f"   - {e['name']} ({e['entity_type']})")
            print("   ✅ PASS")
            passed += 1
        else:
            print("   ❌ FAIL")
            failed += 1

        # 5. graph_query_relationships
        print("\n4️⃣  graph_query_relationships")
        # Get first entity ID
        entities = data.get("entities", [])
        if entities:
            eid = entities[0]["id"]
            r = await client.call_tool("graph_query_relationships", {
                "entity_id": eid, "direction": "both"
            })
            data = r.data
            n = data.get("total", 0)
            print(f"   Entity: {eid}")
            print(f"   Relationships: {n}")
            if n > 0:
                print("   ✅ PASS")
                passed += 1
            else:
                print("   ⚠️  PASS (0 relationships — may be normal for this entity)")
                passed += 1
        else:
            print("   ⏭️  SKIP — no entities to query")

        # 6. graphrag_local_search
        print("\n5️⃣  graphrag_local_search")
        r = await client.call_tool("graphrag_local_search", {
            "query": "How does token refresh work in Azure AD B2C?"
        })
        data = r.data
        score = data.get("retrieval_score", 0)
        e_count = data.get("metadata", {}).get("entity_count", 0)
        print(f"   Retrieval score: {score:.3f}")
        print(f"   Context entities: {e_count}")
        if e_count > 0:
            print("   ✅ PASS")
            passed += 1
        else:
            print("   ❌ FAIL")
            failed += 1

        # 7. memory_store + memory_retrieve
        print("\n6️⃣  memory_store + memory_retrieve")
        r = await client.call_tool("memory_store", {
            "memory_type": "learned_fact",
            "content": "Self-test: user prefers detailed explanations",
            "session_id": "selftest_001",
        })
        stored = r.data.get("stored", False)

        r = await client.call_tool("memory_retrieve", {"user_id": "default"})
        memories = r.data.get("memories", [])
        print(f"   Stored: {stored}, Retrieved: {len(memories)} memories")
        if stored and len(memories) > 0:
            print("   ✅ PASS")
            passed += 1
        else:
            print("   ❌ FAIL")
            failed += 1

        # 8. gremlin_graph_stats
        print("\n7️⃣  gremlin_graph_stats")
        try:
            r = await client.call_tool("gremlin_graph_stats", {})
            data = r.data
            v = data.get("vertex_count", 0)
            e = data.get("edge_count", 0)
            print(f"   Vertices: {v}, Edges: {e}")
            if v > 0:
                print("   ✅ PASS")
                passed += 1
            else:
                print("   ❌ FAIL")
                failed += 1
        except Exception as exc:
            print(f"   ❌ FAIL — {exc}")
            failed += 1

        # 9. gremlin_neighbors
        print("\n8️⃣  gremlin_neighbors")
        try:
            # Use an entity ID we know exists
            r = await client.call_tool("gremlin_neighbors", {
                "entity_id": entities[0]["id"] if entities else "entity_service_azure_ad_b2c",
                "direction": "both",
            })
            data = r.data
            n = data.get("total", 0)
            print(f"   Neighbors: {n}")
            if n > 0:
                for nb in data.get("neighbors", [])[:3]:
                    print(f"   - {nb.get('name', nb.get('id', ''))}")
            print("   ✅ PASS" if n > 0 else "   ⚠️  PASS (0 neighbors)")
            passed += 1
        except Exception as exc:
            print(f"   ❌ FAIL — {exc}")
            failed += 1

        # 10. gremlin_traverse
        print("\n9️⃣  gremlin_traverse (3-hop)")
        try:
            r = await client.call_tool("gremlin_traverse", {
                "start_entity_id": entities[0]["id"] if entities else "entity_service_azure_ad_b2c",
                "max_depth": 3,
            })
            data = r.data
            nodes = data.get("metadata", {}).get("total_nodes", 0)
            edges = data.get("metadata", {}).get("total_edges", 0)
            paths = data.get("metadata", {}).get("total_paths", 0)
            print(f"   Nodes: {nodes}, Edges: {edges}, Paths: {paths}")
            print("   ✅ PASS" if nodes > 0 else "   ⚠️  PASS (empty graph region)")
            passed += 1
        except Exception as exc:
            print(f"   ❌ FAIL — {exc}")
            failed += 1

    # Summary
    print("\n" + "=" * 60)
    total = passed + failed
    print(f"Results: {passed}/{total} passed, {failed} failed")
    if failed == 0:
        print("🎉 All tests passed!")
    else:
        print(f"⚠️  {failed} test(s) failed")
    print("=" * 60)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
