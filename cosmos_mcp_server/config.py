"""MCP Server configuration.

Loads settings from environment variables with managed identity support.
"""

from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MCPServerSettings(BaseSettings):
    """Settings for the Cosmos DB MCP server.

    Primary store: Gremlin API (required).
    NoSQL and embeddings are no longer used by the MCP server at runtime.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Server
    mcp_host: str = Field(default="0.0.0.0", alias="MCP_SERVER_HOST")
    mcp_port: int = Field(default=9100, alias="MCP_SERVER_PORT")

    # Gremlin (primary graph store — required)
    gremlin_host: Optional[str] = Field(default=None, alias="GREMLIN_HOST")
    gremlin_key: Optional[str] = Field(default=None, alias="GREMLIN_KEY")
    gremlin_database: str = Field(default="graphrag_graph", alias="GREMLIN_DATABASE")
    gremlin_graph: str = Field(default="knowledge_graph", alias="GREMLIN_GRAPH")

    @property
    def gremlin_enabled(self) -> bool:
        """True when Gremlin host and key are configured."""
        return bool(self.gremlin_host and self.gremlin_key)
