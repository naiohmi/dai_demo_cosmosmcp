"""Knowledge Store Agent — persists research findings to Gremlin graph (self-growth)."""

from __future__ import annotations

import json
import re

import structlog

from src.mcp_client.cosmos_client import get_mcp_tools
from src.models.state import AgentState
from src.utils.llm import get_llm

logger = structlog.get_logger(__name__)

EXTRACT_KNOWLEDGE_PROMPT = """You are a knowledge extraction specialist.

Given a question and its researched answer, extract ALL meaningful entities
and relationships that should be stored in the knowledge graph.

## RULES
1. Extract ALL key entities mentioned — do not limit the count
2. Extract ALL relationships between entities
3. Entity IDs must be lowercase with underscores: entity_<type>_<name>
4. Entity types: Technology, Concept, Process, Service, Feature, Organization
5. Only extract factual, reusable knowledge — not opinions
6. Descriptions must be detailed (2-3 sentences minimum) — they are the primary content used for answering future questions
7. Include specific details, use cases, and distinguishing characteristics in descriptions

## OUTPUT FORMAT
Return ONLY a JSON object:
{
  "entities": [
    {"id": "entity_concept_artificial_intelligence", "name": "Artificial Intelligence", "entity_type": "Concept", "description": "Artificial Intelligence (AI) is a branch of computer science focused on creating systems that can perform tasks requiring human intelligence, including learning, reasoning, problem-solving, and decision-making. AI encompasses subfields such as machine learning, natural language processing, and computer vision."}
  ],
  "relationships": [
    {"source_id": "entity_concept_ai", "target_id": "entity_concept_ml", "relationship_type": "INCLUDES", "description": "Machine Learning is a core subfield of Artificial Intelligence focused on learning from data."}
  ]
}
"""


async def store_knowledge_node(state: AgentState) -> dict:
    """Extract and store new knowledge from research findings into Gremlin.

    Only runs when research was performed (research_results is non-empty).
    This enables the agent to self-grow its knowledge graph.

    Input:
        - user_query, consolidated_answer, research_results

    Output:
        - (no state changes — side effect only: Gremlin writes via MCP)
    """
    research_results = state.get("research_results", [])
    if not research_results:
        return {}

    user_query = state.get("user_query", "")
    answer = state.get("consolidated_answer", "")

    logger.info("store_knowledge.extracting", query=user_query[:50])

    # Step 1: Extract structured knowledge from the answer
    llm = get_llm(temperature=0.0)

    try:
        response = await llm.ainvoke([
            {"role": "system", "content": EXTRACT_KNOWLEDGE_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Question: {user_query}\n\n"
                    f"Answer: {answer[:3000]}\n\n"
                    f"Extract entities and relationships to store in the knowledge graph."
                ),
            },
        ])

        # Parse JSON from response (handle markdown code blocks)
        content = response.content
        json_match = re.search(r'```(?:json)?\s*(.*?)```', content, re.DOTALL)
        if json_match:
            content = json_match.group(1)

        knowledge = json.loads(content)
        entities = knowledge.get("entities", [])
        relationships = knowledge.get("relationships", [])

    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning("store_knowledge.parse_error", error=str(exc))
        return {}

    if not entities:
        logger.info("store_knowledge.no_entities")
        return {}

    # Step 2: Store via MCP gremlin_store_knowledge tool
    logger.info("store_knowledge.saving", entities=len(entities), relationships=len(relationships))
    try:
        mcp_tools = await get_mcp_tools()
        store_tool = next((t for t in mcp_tools if t.name == "gremlin_store_knowledge"), None)

        if store_tool:
            raw_result = await store_tool.ainvoke({
                "entities": entities,
                "relationships": relationships,
            })
            # Parse MCP response (may be list, dict, or string)
            result: dict = {}
            if isinstance(raw_result, dict):
                result = raw_result
            elif isinstance(raw_result, list):
                # FastMCP wraps in [{type, text}]
                for item in raw_result:
                    if isinstance(item, dict):
                        text = item.get("text", "")
                        if text:
                            try:
                                result = json.loads(text)
                                break
                            except (ValueError, TypeError):
                                pass
                        # Direct dict result
                        if "stored_entities" in item:
                            result = item
                            break
            elif isinstance(raw_result, str):
                try:
                    result = json.loads(raw_result)
                except (ValueError, TypeError):
                    result = {}

            stored_e = (
                result.get("stored_entities", 0)
                if isinstance(result, dict) else 0
            )
            stored_r = (
                result.get("stored_relationships", 0)
                if isinstance(result, dict) else 0
            )
            logger.info(
                "store_knowledge.stored",
                entities=stored_e,
                relationships=stored_r,
                query=user_query[:50],
            )
        else:
            logger.warning("store_knowledge.tool_not_found")

    except Exception as exc:
        logger.error("store_knowledge.error", error=str(exc))

    return {}
