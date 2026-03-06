"""Conversation Summary Agent (memory node) — summarizes and persists context."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import structlog

from src.models.state import AgentState, ConversationSummary
from src.utils.llm import get_llm

logger = structlog.get_logger(__name__)


async def summarize_conversation_node(state: AgentState) -> dict:
    """Summarize the conversation and update memory.

    Runs at the END of every query cycle. Updates the conversation_summary
    which will be fed back into the orchestrator on the next turn.

    Input:
        - messages, conversation_summary, consolidated_answer, user_query

    Output:
        - conversation_summary (updated ConversationSummary)
    """

    messages = state["messages"]
    prev_summary = state.get("conversation_summary")
    final_answer = state.get("consolidated_answer", "")
    user_query = state.get("user_query", "")

    # Skip if very few messages and already have a summary
    if len(messages) <= 4 and prev_summary is not None:
        return {}

    llm = get_llm(temperature=0.1)

    # Generate summary
    response = await llm.ainvoke([
        {
            "role": "system",
            "content": (
                "Create a concise conversation summary. Include:\n"
                "1. What the user asked\n"
                "2. What was answered (key facts only)\n"
                "3. Any unresolved items\n"
                "4. Key entities/concepts mentioned\n"
                "Format: 2-4 sentences maximum."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Previous summary: {prev_summary.summary if prev_summary else 'None'}\n"
                f"Latest question: {user_query}\n"
                f"Latest answer: {final_answer[:500]}\n"
                f"Summarize the conversation so far."
            ),
        },
    ])

    summary_text = response.content

    # Extract key entities
    entities_response = await llm.ainvoke([
        {
            "role": "system",
            "content": "Extract key entity names from this text. Return ONLY a JSON array of strings.",
        },
        {"role": "user", "content": summary_text},
    ])

    try:
        key_entities = json.loads(entities_response.content)
        if not isinstance(key_entities, list):
            key_entities = []
    except json.JSONDecodeError:
        key_entities = []

    new_summary = ConversationSummary(
        summary=summary_text,
        key_entities=key_entities,
        turn_count=len(messages),
        last_updated=datetime.now(timezone.utc).isoformat(),
    )

    logger.info(
        "memory.summarized",
        turn_count=new_summary.turn_count,
        entities=len(key_entities),
    )

    return {"conversation_summary": new_summary}
