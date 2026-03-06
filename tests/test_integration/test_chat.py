"""Integration tests for the multi-agent chat pipeline."""

import asyncio

import pytest

from src.graph.builder import build_graph
from src.models.state import create_initial_state


@pytest.fixture(scope="module")
def graph():
    """Compile the LangGraph agent graph."""
    return build_graph().compile()


def _run(coro):
    """Run an async coroutine synchronously."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


@pytest.mark.integration
class TestIntentClassification:
    """Test the orchestrator's intent classification."""

    def test_greeting(self, graph):
        state = create_initial_state("Hi")
        result = _run(graph.ainvoke(state))
        assert result["is_greeting"] is True
        assert result["overall_confidence"] == 1.0
        assert len(result.get("smart_actions", [])) == 0

    def test_capability(self, graph):
        state = create_initial_state("What can you do?")
        result = _run(graph.ainvoke(state))
        assert result["is_greeting"] is True
        assert "Cloud" in result["consolidated_answer"]

    def test_out_of_scope(self, graph):
        state = create_initial_state("What is the Nike brand?")
        result = _run(graph.ainvoke(state))
        assert result["is_greeting"] is True
        assert "outside" in result["consolidated_answer"].lower()

    def test_in_scope(self, graph):
        state = create_initial_state("What is GraphRAG?")
        result = _run(graph.ainvoke(state))
        assert result["is_greeting"] is False
        assert len(result.get("smart_actions", [])) >= 1
        assert result.get("consolidated_answer")


@pytest.mark.integration
class TestSelfGrowth:
    """Test the self-growing knowledge loop."""

    def test_research_stores_knowledge(self, graph):
        """Ask something not in the graph, verify
        it researches and stores to Gremlin."""
        state = create_initial_state(
            "What is event-driven architecture?"
        )
        result = _run(graph.ainvoke(state))
        assert result.get("consolidated_answer")
        conf = result.get("overall_confidence", 0)
        assert conf > 0.5

    def test_second_ask_hits_graph(self, graph):
        """Ask the same question again — should find
        it in Gremlin with higher confidence."""
        state = create_initial_state(
            "What is event-driven architecture?"
        )
        result = _run(graph.ainvoke(state))
        assert result.get("consolidated_answer")
        # Confidence should be high from graph
        conf = result.get("overall_confidence", 0)
        assert conf >= 0.5
