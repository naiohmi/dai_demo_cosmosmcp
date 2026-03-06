"""MCP client adapter for LangGraph agents.

Provides LangChain-compatible tool bindings from the Cosmos DB MCP server
using langchain-mcp-adapters.
"""

from __future__ import annotations

import os

import structlog
from langchain_mcp_adapters.client import MultiServerMCPClient

logger = structlog.get_logger(__name__)


async def get_mcp_tools(server_url: str | None = None) -> list:
    """Get LangChain-compatible tool bindings from the MCP server.

    Creates a fresh connection each time. The caller should cache if needed.

    Args:
        server_url: MCP server URL. Defaults to env ``COSMOS_MCP_SERVER_URL``.

    Returns:
        List of LangChain tool objects bound to the MCP server.
    """
    url = server_url or os.getenv(
        "COSMOS_MCP_SERVER_URL",
        "http://localhost:9100/mcp",
    )

    from typing import Any
    servers: dict[str, Any] = {
        "cosmos_graphrag": {
            "url": url,
            "transport": "streamable_http",
        }
    }
    client = MultiServerMCPClient(servers)

    tools = await client.get_tools()
    logger.info(
        "mcp_client.connected",
        tools_available=len(tools),
        url=url,
    )
    return tools
