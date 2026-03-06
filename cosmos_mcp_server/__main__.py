"""Allow running the MCP server as a module: python -m cosmos_mcp_server"""

from cosmos_mcp_server.server import mcp, settings

if __name__ == "__main__":
    mcp.run(transport="streamable-http", host=settings.mcp_host, port=settings.mcp_port)
