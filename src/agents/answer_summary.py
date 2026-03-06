"""Answer Summary Agent — evaluates and consolidates query results."""

from __future__ import annotations

import json

import structlog

from src.models.state import AgentState
from src.utils.llm import get_llm

logger = structlog.get_logger(__name__)

ANSWER_SUMMARY_SYSTEM_PROMPT = """You are the Answer Summary Agent — a quality controller and consolidator.

## YOUR ROLE
You receive results from Answer Query agents and must:
1. Evaluate each result's quality and confidence
2. Consolidate good results into a unified answer
3. Identify results needing external research

## CONFIDENCE EVALUATION
Final Score = (0.4 × retrieval_score) + (0.6 × your_assessment)
Threshold: 0.80 (80%)

## CONSOLIDATION RULES
1. ALL results ≥ 0.80 → merge into one coherent response, set overall_confidence = average
2. SOME < 0.80 → consolidate passing, emit RESEARCH_NEEDED for failing
3. ALL < 0.80 → still consolidate what you have, emit RESEARCH_NEEDED for all

## OUTPUT FORMAT
Return ONLY a JSON object:
{
  "consolidated_answer": "Based on the knowledge graph...",
  "overall_confidence": 0.85,
  "per_item_scores": [
    {"action_id": "action_001", "final_score": 0.87, "status": "accepted"},
    {"action_id": "action_002", "final_score": 0.65, "status": "research_needed"}
  ],
  "research_needed_topics": [
    {"action_id": "action_002", "topic": "Token refresh mechanism details"}
  ]
}

## RULES
1. NEVER invent information — only consolidate what was provided
2. Note contradictions and flag for research
3. Include source citations from original results
"""


async def answer_summary_node(state: AgentState) -> dict:
    """Answer Summary agent — evaluates quality and consolidates.

    Input:
        - query_results: list[QueryResult] from all Answer Query agents
        - smart_actions: the original SMART actions

    Output:
        - consolidated_answer, overall_confidence, needs_research, research_topics
    """

    llm = get_llm(temperature=0.1)

    query_results = state["query_results"]
    smart_actions = state["smart_actions"]

    # Build context
    results_text = ""
    for qr in query_results:
        matching = next((a for a in smart_actions if a.id == qr.action_id), None)
        results_text += (
            f"\n--- Result for {qr.action_id} ---\n"
            f"Original Question: {matching.original_query_part if matching else 'N/A'}\n"
            f"SMART Measurable: {matching.measurable if matching else 'N/A'}\n"
            f"Answer: {qr.answer}\n"
            f"Retrieval Score: {qr.retrieval_score}\n"
            f"Confidence: {qr.confidence}\n"
            f"Sources: {', '.join(qr.sources)}\n"
            f"Needs Research: {qr.needs_research}\n"
        )

    response = await llm.ainvoke([
        {"role": "system", "content": ANSWER_SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": f"Evaluate and consolidate:\n{results_text}"},
    ])

    try:
        data = json.loads(response.content)
    except json.JSONDecodeError:
        data = {
            "consolidated_answer": response.content,
            "overall_confidence": 0.5,
            "per_item_scores": [],
            "research_needed_topics": [],
        }

    needs_research = len(data.get("research_needed_topics", [])) > 0

    logger.info(
        "answer_summary.result",
        confidence=data.get("overall_confidence", 0),
        needs_research=needs_research,
    )

    return {
        "consolidated_answer": data["consolidated_answer"],
        "overall_confidence": data.get("overall_confidence", 0.5),
        "needs_research": needs_research,
        "research_topics": data.get("research_needed_topics", []),
        "current_phase": "research_planning" if needs_research else "final_response",
    }
