#!/usr/bin/env python3
"""Truncate all data in the Cosmos DB Gremlin graph.

Removes all vertices and edges from the knowledge_graph
container, leaving it empty for a fresh demo start.

Usage:
    python scripts/truncate_graph.py
    python scripts/truncate_graph.py --confirm   # skip prompt
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))


def truncate():
    """Drop all vertices (cascades edges) in Gremlin."""
    from cosmos_mcp_server.db.gremlin_client import GremlinManager

    gremlin = GremlinManager()
    stats = gremlin.get_stats()

    v_count = stats.get("vertex_count", 0)
    e_count = stats.get("edge_count", 0)

    print(f"Current graph: {v_count} vertices, {e_count} edges")

    if v_count == 0:
        print("Graph is already empty.")
        gremlin.close()
        return

    if "--confirm" not in sys.argv:
        answer = input(
            f"Delete all {v_count} vertices and "
            f"{e_count} edges? [y/N]: "
        )
        if answer.lower() != "y":
            print("Cancelled.")
            gremlin.close()
            return

    print("Truncating graph...")
    # Drop vertices in batches (Gremlin has RU limits)
    total_deleted = 0
    while True:
        result = gremlin.submit(
            "g.V().limit(100).drop()"
        )
        count = gremlin.submit("g.V().count()")[0]
        batch = min(100, v_count - total_deleted)
        total_deleted += batch
        print(f"  Deleted batch... remaining: {count}")
        if count == 0:
            break

    final = gremlin.get_stats()
    print(
        f"\nDone: {final['vertex_count']} vertices, "
        f"{final['edge_count']} edges"
    )
    gremlin.close()


if __name__ == "__main__":
    truncate()
