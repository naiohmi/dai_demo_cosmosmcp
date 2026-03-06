"""MCP client adapter for Tavily web search.

Provides LangChain-compatible tool bindings from the Tavily MCP server
using langchain-mcp-adapters — same pattern as cosmos_client.py.

Tavily MCP server: https://mcp.tavily.com/mcp/?tavilyApiKey=<KEY>
"""

from __future__ import annotations

import os

import structlog
from langchain_mcp_adapters.client import MultiServerMCPClient

logger = structlog.get_logger(__name__)


async def get_tavily_mcp_tools(api_key: str | None = None) -> list:
    """Get LangChain-compatible tool bindings from the Tavily MCP server.

    Args:
        api_key: Tavily API key. Defaults to env ``TAVILY_API_KEY``.

    Returns:
        List of LangChain tool objects bound to the Tavily MCP server.
    """
    key = api_key or os.getenv("TAVILY_API_KEY", "")
    if not key:
        raise ValueError("TAVILY_API_KEY is required for Tavily MCP")

    url = f"https://mcp.tavily.com/mcp/?tavilyApiKey={key}"

    client = MultiServerMCPClient(
        {
            "tavily": {
                "url": url,
                "transport": "streamable_http",
            }
        }
    )

    tools = await client.get_tools()
    logger.info("tavily_mcp_client.connected", tools_available=len(tools))
    return tools
