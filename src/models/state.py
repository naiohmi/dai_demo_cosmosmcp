"""State schema and Pydantic models for the LangGraph multi-agent system.

Defines the root AgentState TypedDict and all sub-models used for
structured communication between agent nodes.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Pydantic models for structured agent communication
# ---------------------------------------------------------------------------


class SMARTAction(BaseModel):
    """A single SMART-formatted action item derived from user query."""

    id: str = Field(description="Unique identifier e.g. 'action_001'")
    specific: str = Field(description="What exactly to find")
    measurable: str = Field(description="Success criteria")
    achievable: bool = Field(description="Can be answered from available data")
    relevant: str = Field(description="Domain relevance")
    time_bound: int = Field(default=30, description="Max seconds to spend")
    original_query_part: str = Field(description="The part of user query this addresses")


class QueryResult(BaseModel):
    """Result from an Answer Query Agent."""

    action_id: str = Field(description="Links back to SMARTAction.id")
    answer: str = Field(description="The answer text")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    retrieval_score: float = Field(default=0.0, ge=0.0, le=1.0)
    sources: list[str] = Field(default_factory=list, description="Source entity/chunk IDs")
    needs_research: bool = Field(default=False)
    research_topic: str | None = Field(default=None)


class ResearchItem(BaseModel):
    """A single research task for the Researcher Agent."""

    id: str
    topic: str
    priority: int = Field(default=1, ge=1, le=5, description="1 = highest")
    suggested_source: str = Field(default="tavily", description="tavily | context7 | wikipedia")
    status: Literal["pending", "completed", "failed"] = "pending"


class ResearchResult(BaseModel):
    """Result from a Researcher Agent."""

    research_item_id: str
    finding: str
    source_url: str = ""
    reliability: Literal["high", "medium", "low"] = "low"


class ConversationSummary(BaseModel):
    """Compressed conversation history for token efficiency."""

    summary: str = Field(description="Natural language summary")
    key_entities: list[str] = Field(default_factory=list)
    turn_count: int = Field(default=0)
    last_updated: str = Field(default="")


# ---------------------------------------------------------------------------
# LangGraph state
# ---------------------------------------------------------------------------


class AgentState(TypedDict):
    """Root state for the LangGraph multi-agent graph.

    List fields that receive parallel writes use ``operator.add`` reducer
    so multiple Send() results are merged instead of conflicting.
    """

    # User interaction
    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    conversation_summary: ConversationSummary | None

    # Orchestrator outputs
    smart_actions: list[SMARTAction]
    current_phase: str  # intent_analysis | query_execution | ... | final_response
    is_greeting: bool  # True if user input is a greeting, not a question

    # Answer pipeline — uses operator.add for parallel Send() writes
    query_results: Annotated[list[QueryResult], operator.add]
    consolidated_answer: str | None
    overall_confidence: float

    # Research pipeline — uses operator.add for parallel Send() writes
    research_items: list[ResearchItem]
    research_results: Annotated[list[ResearchResult], operator.add]
    research_topics: list[dict]

    # Control flow
    needs_research: bool
    iteration_count: int
    max_iterations: int


def create_initial_state(user_message: str) -> dict:
    """Create a properly initialised state dict for a new query.

    Args:
        user_message: The raw user question.

    Returns:
        A dict compatible with :class:`AgentState`.
    """
    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(content=user_message)],
        "user_query": "",
        "conversation_summary": None,
        "smart_actions": [],
        "current_phase": "intent_analysis",
        "is_greeting": False,
        "query_results": [],
        "consolidated_answer": None,
        "overall_confidence": 0.0,
        "research_items": [],
        "research_results": [],
        "research_topics": [],
        "needs_research": False,
        "iteration_count": 0,
        "max_iterations": 3,
    }
