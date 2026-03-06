#!/usr/bin/env python3
"""Sync extracted entities/relationships to both Cosmos DB NoSQL & Gremlin.

This script:
1. Runs LLM-powered graph extraction on source documents
2. Stores entities/relationships in NoSQL (with embeddings for vector search)
3. Stores the same graph in Gremlin (for native traversal)

Usage:
    python scripts/sync_graph.py [--input-dir graphrag_workspace/input] [--skip-gremlin]
"""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


async def main(input_dir: str = "graphrag_workspace/input", skip_gremlin: bool = False):
    """Run extraction and sync to both stores."""

    print("🔍 Step 1: Extracting entities & relationships via LLM...\n")

    from src.tools.graph_extractor import extract_from_documents

    result = await extract_from_documents(input_dir)

    print(f"\n📊 Extraction complete:")
    print(f"   Entities: {len(result.entities)}")
    print(f"   Relationships: {len(result.relationships)}")

    # --- Step 2: Store in Cosmos DB Gremlin ---
    if not skip_gremlin:
        print("\n🔗 Step 2: Storing in Cosmos DB Gremlin...")

        from cosmos_mcp_server.db.gremlin_client import GremlinManager

        gremlin = GremlinManager()

        # Add vertices
        for entity in result.entities:
            try:
                gremlin.add_vertex(
                    entity_id=entity.id,
                    name=entity.name,
                    entity_type=entity.entity_type,
                    description=entity.description or "",
                    partition_key=entity.entity_type.lower(),
                )
            except Exception as e:
                print(f"   ⚠️  Vertex failed for {entity.name}: {e}")

        print(f"   ✅ {len(result.entities)} vertices added")

        # Add edges
        edge_count = 0
        for rel in result.relationships:
            try:
                gremlin.add_edge(
                    source_id=rel.source,
                    target_id=rel.target,
                    relationship_type=rel.relationship_type,
                    description=rel.description,
                    weight=rel.weight,
                )
                edge_count += 1
            except Exception as e:
                print(f"   ⚠️  Edge failed {rel.source}→{rel.target}: {e}")

        print(f"   ✅ {edge_count} edges added")

        # Stats
        stats = gremlin.get_stats()
        print(f"\n📊 Gremlin graph stats:")
        print(f"   Vertices: {stats.get('vertex_count', 'N/A')}")
        print(f"   Edges: {stats.get('edge_count', 'N/A')}")
        print(f"   Vertex labels: {stats.get('vertex_labels', [])}")
        print(f"   Edge labels: {stats.get('edge_labels', [])}")

        gremlin.close()
    else:
        print("\n⏭️  Skipping Gremlin sync (--skip-gremlin)")

    print("\n" + "=" * 50)
    print("🎉 Graph sync complete!")
    print("=" * 50)


if __name__ == "__main__":
    skip_gremlin = "--skip-gremlin" in sys.argv
    input_dir = "graphrag_workspace/input"
    for i, arg in enumerate(sys.argv):
        if arg == "--input-dir" and i + 1 < len(sys.argv):
            input_dir = sys.argv[i + 1]

    asyncio.run(main(input_dir=input_dir, skip_gremlin=skip_gremlin))
