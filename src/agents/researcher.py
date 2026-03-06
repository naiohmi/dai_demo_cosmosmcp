"""Researcher Agent — gathers information via Context7 + Tavily MCP."""

from __future__ import annotations

import json

import structlog

from src.mcp_client.context7_client import get_context7_mcp_tools
from src.mcp_client.tavily_client import get_tavily_mcp_tools
from src.models.state import AgentState, ResearchItem, ResearchResult
from src.utils.llm import get_llm

logger = structlog.get_logger(__name__)

RESEARCHER_SYSTEM_PROMPT = """You are a Researcher Agent.

## AVAILABLE TOOLS

### Context7 (FREE — try first for any library/SDK/framework)
- context7_resolve-library-id(libraryName): Find the library ID
- context7_get-library-docs(context7CompatibleLibraryID, topic, tokens): Get official docs

### Tavily (PAID — use when Context7 doesn't cover it)
- tavily_search(query, max_results): Web search

## RESEARCH STRATEGY
1. For Azure/Microsoft topics → Context7 first (try library names like "azure-cosmos-db", "azure-functions", "langchain", "langgraph")
2. For Azure/Microsoft topics where Context7 has no library → tavily_search with "site:learn.microsoft.com" in the query for official docs
3. For general/broad topics → tavily_search
4. You can combine both: Context7 for technical details + Tavily for broader context

## RELIABILITY
- "high": Official docs (Context7, learn.microsoft.com)
- "medium": Expert blogs, StackOverflow
- "low": Forum posts, unverified sources

## OUTPUT FORMAT
Return ONLY a JSON object:
{
  "research_item_id": "research_001",
  "finding": "The OAuth 2.0 refresh token flow...",
  "source_url": "https://learn.microsoft.com/...",
  "reliability": "high"
}

## RULES
1. Max 3 tool calls per item
2. Prefer Context7 for library docs — free and authoritative
3. For Microsoft/Azure: add "site:learn.microsoft.com" to Tavily queries
4. Always include source URL
5. Do NOT hallucinate — only report what tools returned
"""


async def researcher_node(state: AgentState) -> dict:
    """Researcher agent — searches external sources for one research item via Tavily MCP.

    Runs once per research item (dispatched in parallel via Send).

    Input:
        - research_item: the specific ResearchItem to research

    Output:
        - research_results: appended with one ResearchResult
    """

    llm = get_llm(temperature=0.1)

    research_item: ResearchItem = state["research_item"]

    # Load tools from both MCP servers
    # Context7 (free docs) + Tavily (paid web search)
    tools = []
    try:
        c7_tools = await get_context7_mcp_tools()
        tools.extend(c7_tools)
    except Exception as exc:
        logger.warning(
            "researcher.context7_unavailable",
            error=str(exc),
        )

    try:
        tavily_tools = await get_tavily_mcp_tools()
        tools.extend(tavily_tools)
    except Exception as exc:
        logger.warning(
            "researcher.tavily_unavailable",
            error=str(exc),
        )

    if not tools:
        logger.error("researcher.no_tools_available")
        return {
            "research_results": [
                ResearchResult(
                    research_item_id=research_item.id,
                    finding="No research tools available",
                    source_url="",
                    reliability="low",
                )
            ]
        }

    llm_with_tools = llm.bind_tools(tools)

    messages = [
        {"role": "system", "content": RESEARCHER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Research this topic:\n"
                f"  ID: {research_item.id}\n"
                f"  Topic: {research_item.topic}\n"
                f"  Suggested Source: {research_item.suggested_source}\n\n"
                f"Perform the research and provide your findings as JSON."
            ),
        },
    ]

    # ReAct loop (max 3 MCP tool calls for researcher)
    response = None
    tool_usage: dict[str, int] = {}
    for _ in range(3):
        try:
            response = await llm_with_tools.ainvoke(messages)
        except Exception as exc:
            logger.error("researcher.llm_error", error=str(exc))
            break

        messages.append(response)

        if not response.tool_calls:
            break

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_usage[tool_name] = tool_usage.get(tool_name, 0) + 1
            for t in tools:
                if t.name == tool_name:
                    try:
                        result = await t.ainvoke(tool_call["args"])
                    except Exception as exc:
                        result = {"error": str(exc)}
                    messages.append(
                        {
                            "role": "tool",
                            "content": json.dumps(result) if isinstance(result, (dict, list)) else str(result),
                            "tool_call_id": tool_call["id"],
                        }
                    )
                    break

    # Parse result
    content = response.content if response else ""
    research_result = _parse_research_result(content, research_item.id)
    logger.info(
        "researcher.result",
        item_id=research_item.id,
        reliability=research_result.reliability,
        tools_used=tool_usage,
    )

    return {"research_results": [research_result]}


def _parse_research_result(llm_response: str, research_item_id: str) -> ResearchResult:
    """Parse LLM response into a structured ResearchResult."""
    try:
        data = json.loads(llm_response)
        return ResearchResult(**data)
    except (json.JSONDecodeError, ValueError):
        return ResearchResult(
            research_item_id=research_item_id,
            finding=llm_response,
            source_url="",
            reliability="low",
        )
