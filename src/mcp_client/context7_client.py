"""MCP client adapter for Context7 documentation search.

Provides LangChain-compatible tool bindings from the Context7 MCP
server — free library documentation lookup, no API key required.
"""

from __future__ import annotations

from typing import Any

import structlog
from langchain_mcp_adapters.client import MultiServerMCPClient

logger = structlog.get_logger(__name__)

# Context7 MCP server URL (public, free, no API key)
CONTEXT7_URL = "https://mcp.context7.com/mcp"


async def get_context7_mcp_tools() -> list:
    """Get LangChain-compatible tools from Context7 MCP.

    Returns:
        List of LangChain tool objects for library doc lookup.
    """
    servers: dict[str, Any] = {
        "context7": {
            "url": CONTEXT7_URL,
            "transport": "streamable_http",
        }
    }
    client = MultiServerMCPClient(servers)

    tools = await client.get_tools()
    logger.info(
        "context7_mcp_client.connected",
        tools_available=len(tools),
    )
    return tools
