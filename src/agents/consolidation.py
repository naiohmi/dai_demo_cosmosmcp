"""Final Consolidation Agent — merges query answers with research findings."""

from __future__ import annotations

import structlog

from src.models.state import AgentState
from src.utils.llm import get_llm

logger = structlog.get_logger(__name__)


async def final_consolidation_node(state: AgentState) -> dict:
    """Merge knowledge-graph answers with research findings into the final response.

    Input:
        - consolidated_answer: current answer from knowledge graph
        - research_results: findings from researchers (may be empty)
        - user_query: original question

    Output:
        - consolidated_answer (enriched), current_phase
    """

    research_results = state.get("research_results", [])

    if not research_results:
        # No research was done — keep existing answer
        return {"current_phase": "final_response"}

    llm = get_llm(temperature=0.2)

    original_query = state.get("user_query", "")
    consolidated = state.get("consolidated_answer", "")

    research_text = "\n".join(
        f"- [{r.research_item_id}] {r.finding} "
        f"(source: {r.source_url}, reliability: {r.reliability})"
        for r in research_results
    )

    response = await llm.ainvoke([
        {
            "role": "system",
            "content": (
                "You are a consolidation specialist. "
                "Merge the existing answer with new research findings into a single, "
                "coherent response. Clearly mark which parts come from the knowledge "
                "graph vs external research. Keep the original structure but enrich it.\n\n"
                "After merging, assess the overall confidence (0.0-1.0) of the final answer.\n"
                "Consider: completeness, source reliability, consistency across sources.\n\n"
                "Return ONLY a JSON object:\n"
                '{"answer": "...", "confidence": 0.85}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Original question: {original_query}\n\n"
                f"Existing answer (from knowledge graph):\n{consolidated}\n\n"
                f"New research findings:\n{research_text}\n\n"
                f"Produce the final, merged answer with confidence score."
            ),
        },
    ])

    logger.info("consolidation.merged", research_count=len(research_results))

    # Parse structured response
    try:
        import json
        data = json.loads(response.content)
        merged_answer = data.get("answer", response.content)
        confidence = float(data.get("confidence", 0.7))
    except (json.JSONDecodeError, ValueError, TypeError):
        merged_answer = response.content
        confidence = 0.7  # default when research was used

    return {
        "consolidated_answer": merged_answer,
        "overall_confidence": confidence,
        "current_phase": "final_response",
    }
