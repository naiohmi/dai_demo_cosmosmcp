"""Answer Query Agent — retrieves answers from the knowledge graph via MCP tools."""

from __future__ import annotations

import json

import structlog

from src.models.state import AgentState, QueryResult, SMARTAction
from src.mcp_client.cosmos_client import get_mcp_tools
from src.utils.llm import get_llm

logger = structlog.get_logger(__name__)

ANSWER_QUERY_SYSTEM_PROMPT = """You are an Answer Query Agent — a data retrieval specialist.

## YOUR ROLE
You receive a single SMART action and must find the answer from the knowledge graph using Gremlin MCP tools.

## AVAILABLE MCP TOOLS (all Gremlin-based)
1. gremlin_search_entities(name_contains, entity_type, limit) — Search entities by name or type
2. gremlin_search_relationships(entity_id, relationship_type, direction) — Get relationships for an entity
3. gremlin_traverse(start_entity_id, max_depth, relationship_types) — Multi-hop graph traversal
4. gremlin_neighbors(entity_id, direction) — Get immediate neighbors
5. gremlin_shortest_path(source_id, target_id, max_depth) — Find shortest path

## SEARCH STRATEGY
1. **Always start with gremlin_search_entities** — find relevant entities by name
2. If entities found → use gremlin_search_relationships to find connected info
3. For deeper exploration → use gremlin_neighbors or gremlin_traverse
4. For connection questions ("how is X related to Y") → gremlin_shortest_path

## OUTPUT FORMAT
After gathering enough data, provide your final answer as JSON:
{
  "action_id": "<from the SMART action>",
  "answer": "Based on the knowledge graph...",
  "confidence": 0.85,
  "retrieval_score": 0.82,
  "sources": ["entity_id_1", "chunk_id_2"],
  "needs_research": false,
  "research_topic": null
}

Set needs_research=true when:
- Vector search returns 0 results or top similarity < 0.3
- Cannot formulate a meaningful answer from available data

## RULES
1. ONLY use MCP tools to retrieve data — never make up facts
2. Always cite source IDs in your answer
3. If data is partial, provide what you have and flag gaps
"""


async def answer_query_node(state: AgentState) -> dict:
    """Answer Query agent — retrieves data via MCP tools for one SMART action.

    Runs once per SMART action (dispatched in parallel via Send).

    Input:
        - smart_action: the specific SMARTAction to answer

    Output:
        - query_results: appended with one QueryResult
    """

    llm = get_llm(temperature=0.0)

    smart_action: SMARTAction = state["smart_action"]

    try:
        mcp_tools = await get_mcp_tools()
        llm_with_tools = llm.bind_tools(mcp_tools)
    except Exception as exc:
        logger.error("answer_query.mcp_error", error=str(exc))
        return {
            "query_results": [
                QueryResult(
                    action_id=smart_action.id,
                    answer=f"Failed to connect to MCP server: {exc}",
                    confidence=0.0,
                    retrieval_score=0.0,
                    sources=[],
                    needs_research=True,
                    research_topic=smart_action.specific,
                )
            ],
        }

    messages = [
        {"role": "system", "content": ANSWER_QUERY_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"SMART Action:\n"
                f"  ID: {smart_action.id}\n"
                f"  Specific: {smart_action.specific}\n"
                f"  Measurable: {smart_action.measurable}\n"
                f"  Original Query: {smart_action.original_query_part}\n\n"
                f"Use the MCP tools to find the answer. "
                f"After gathering data, provide your final structured JSON response."
            ),
        },
    ]

    # ReAct-style tool-calling loop (max 5 iterations)
    tool_usage: dict[str, int] = {}
    for _ in range(5):
        response = await llm_with_tools.ainvoke(messages)
        messages.append(response)

        if not response.tool_calls:
            break

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_usage[tool_name] = tool_usage.get(tool_name, 0) + 1
            logger.info("answer_query.tool_call", tool=tool_name, action_id=smart_action.id)
            result = await _execute_tool(tool_name, tool_call["args"], mcp_tools)
            messages.append(
                {
                    "role": "tool",
                    "content": json.dumps(result) if isinstance(result, (dict, list)) else str(result),
                    "tool_call_id": tool_call["id"],
                }
            )

    # Parse the final LLM response
    query_result = _parse_query_result(response.content, smart_action.id)
    logger.info(
        "answer_query.result",
        action_id=smart_action.id,
        confidence=query_result.confidence,
        needs_research=query_result.needs_research,
        tools_used=tool_usage,
    )

    return {"query_results": [query_result]}


async def _execute_tool(tool_name: str, tool_args: dict, mcp_tools: list) -> dict:
    """Execute an MCP tool by name with error handling."""
    import asyncio

    for t in mcp_tools:
        if t.name == tool_name:
            try:
                return await asyncio.wait_for(t.ainvoke(tool_args), timeout=15.0)
            except asyncio.TimeoutError:
                return {"error": f"Tool '{tool_name}' timed out"}
            except Exception as exc:
                return {"error": f"Tool call failed: {exc}"}
    return {"error": f"Unknown tool: {tool_name}"}


def _parse_query_result(llm_response: str, action_id: str) -> QueryResult:
    """Parse LLM response into a structured QueryResult."""
    try:
        data = json.loads(llm_response)
        return QueryResult(**data)
    except (json.JSONDecodeError, ValueError):
        return QueryResult(
            action_id=action_id,
            answer=llm_response,
            confidence=0.5,
            retrieval_score=0.0,
            sources=[],
            needs_research=True,
            research_topic=f"Could not properly retrieve data for {action_id}",
        )
