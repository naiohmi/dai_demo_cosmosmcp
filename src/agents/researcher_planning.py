"""Researcher Planning Agent — decomposes research topics into search items."""

from __future__ import annotations

import json

import structlog

from src.models.state import AgentState, ResearchItem
from src.utils.llm import get_llm

logger = structlog.get_logger(__name__)

RESEARCHER_PLANNING_SYSTEM_PROMPT = """You are the Researcher Planning Agent.

## YOUR ROLE
Decompose research topics into specific, searchable items.

## RULES
1. Create ONLY the items needed: 1 item for simple topics, up to 5 for complex ones
2. Do NOT split a simple topic into multiple items unnecessarily
3. Each item should be a single, specific search query
4. Assign priority (1=highest, 5=lowest)
5. Suggest best source:
   - "context7": library/framework docs, API references, SDKs (FREE, prefer this)
   - "tavily": current/recent info, comparisons, general knowledge (PAID)
6. De-duplicate overlapping items

## OUTPUT FORMAT
Return ONLY a JSON array:
[
  {
    "id": "research_001",
    "topic": "Azure Cosmos DB Gremlin API features",
    "priority": 1,
    "suggested_source": "context7",
    "status": "pending"
  }
]
"""


async def researcher_planning_node(state: AgentState) -> dict:
    """Researcher Planning agent — creates research items from topics.

    Input:
        - research_topics: list[dict] with action_id and topic

    Output:
        - research_items, current_phase, iteration_count++
    """

    llm = get_llm(temperature=0.2)

    research_topics = state.get("research_topics", [])

    topics_text = "\n".join(f"- [{t['action_id']}] {t['topic']}" for t in research_topics)

    response = await llm.ainvoke([
        {"role": "system", "content": RESEARCHER_PLANNING_SYSTEM_PROMPT},
        {"role": "user", "content": f"Decompose these research topics:\n{topics_text}"},
    ])

    try:
        raw_items = json.loads(response.content)
        research_items = [ResearchItem(**item) for item in raw_items]
    except (json.JSONDecodeError, ValueError):
        research_items = [
            ResearchItem(
                id=f"research_{i:03d}",
                topic=t["topic"],
                priority=i + 1,
                suggested_source="tavily",
                status="pending",
            )
            for i, t in enumerate(research_topics)
        ]

    logger.info("researcher_planning.items", count=len(research_items))

    return {
        "research_items": research_items,
        "current_phase": "researching",
        "iteration_count": state.get("iteration_count", 0) + 1,
    }
