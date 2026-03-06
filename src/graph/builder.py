"""LangGraph workflow builder — wires all agents into the multi-agent graph."""

from __future__ import annotations

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from src.models.state import AgentState
from src.agents.orchestrator import orchestrator_node
from src.agents.answer_query import answer_query_node
from src.agents.answer_summary import answer_summary_node
from src.agents.researcher_planning import researcher_planning_node
from src.agents.researcher import researcher_node
from src.agents.consolidation import final_consolidation_node
from src.agents.store_knowledge import store_knowledge_node
from src.agents.memory import summarize_conversation_node


def build_graph() -> StateGraph:
    """Build the multi-agent graph.

    Flow::

        START → orchestrator → [answer_query × N] → answer_summary
            ├─ all_answered → final_consolidation → store_knowledge → summarize → END
            └─ research_needed → researcher_planning → [researcher × M]
                                 → final_consolidation → store_knowledge → summarize → END

    Returns:
        A compiled StateGraph ready for ``ainvoke()``.
    """
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("answer_query", answer_query_node)
    builder.add_node("answer_summary", answer_summary_node)
    builder.add_node("researcher_planning", researcher_planning_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("final_consolidation", final_consolidation_node)
    builder.add_node("store_knowledge", store_knowledge_node)
    builder.add_node("summarize_conversation", summarize_conversation_node)

    # Edges
    builder.add_edge(START, "orchestrator")
    builder.add_conditional_edges("orchestrator", _route_after_orchestrator)
    builder.add_edge("answer_query", "answer_summary")
    builder.add_conditional_edges(
        "answer_summary",
        _route_after_summary,
        {
            "research_needed": "researcher_planning",
            "all_answered": "final_consolidation",
        },
    )
    builder.add_conditional_edges("researcher_planning", _route_to_researchers)
    builder.add_edge("researcher", "final_consolidation")
    builder.add_edge("final_consolidation", "store_knowledge")
    builder.add_edge("store_knowledge", "summarize_conversation")
    builder.add_edge("summarize_conversation", END)

    return builder


# ---------------------------------------------------------------------------
# Routing functions
# ---------------------------------------------------------------------------


def _route_after_orchestrator(state: AgentState) -> list[Send] | str:
    """Route based on intent: greeting → END, question → parallel answer queries."""
    if state.get("is_greeting", False):
        return END

    return [
        Send("answer_query", {**state, "smart_action": action})
        for action in state["smart_actions"]
    ]


def _route_after_summary(state: AgentState) -> str:
    """Route based on research needs and iteration budget."""
    if (
        state.get("needs_research", False)
        and state.get("iteration_count", 0) < state.get("max_iterations", 3)
    ):
        return "research_needed"
    return "all_answered"


def _route_to_researchers(state: AgentState) -> list[Send]:
    """Spawn parallel Researcher agents — one per research item."""
    return [
        Send(
            "researcher",
            {**state, "research_item": item},
        )
        for item in state.get("research_items", [])
    ]
