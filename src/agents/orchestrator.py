"""Orchestrator Agent — classifies intent and decomposes in-scope queries into SMART actions."""

from __future__ import annotations

import json

import structlog

from src.models.state import AgentState, SMARTAction
from src.utils.llm import get_llm

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Step 1: Intent classification (lightweight, fast)
# ---------------------------------------------------------------------------

INTENT_SYSTEM_PROMPT = """You are an intent classifier for a knowledge-graph assistant specialized in **Cloud Computing, Data Engineering, and Artificial Intelligence**.

Classify the user message into exactly ONE of these intents:

- "greeting": casual hellos, goodbyes, chitchat, thanks, "how are you"
- "capability": questions about what the assistant can do — e.g. "what can you do", "what are your capabilities", "help", "what tools do you have", "what do you know about"
- "out_of_scope": questions NOT related to Cloud, Data, or AI — e.g. weather, sports brands, stock prices, cooking, fashion, entertainment, politics, personal advice, general knowledge unrelated to Cloud/Data/AI
- "in_scope": questions specifically about Cloud Computing (Azure, AWS, GCP, Kubernetes, DevOps, infrastructure), Data Engineering (databases, ETL, data pipelines, analytics, SQL, NoSQL, data modeling), or Artificial Intelligence (machine learning, deep learning, NLP, LLMs, neural networks, computer vision, AI agents, prompt engineering, RAG, embeddings)

## EXAMPLES
- "Hi" → greeting
- "Thank you" → greeting
- "What can you do?" → capability
- "What are your capabilities?" → capability
- "Help" → capability
- "What is Azure Cosmos DB?" → in_scope (Cloud + Data)
- "Explain RAG architecture" → in_scope (AI)
- "How does Kubernetes autoscaling work?" → in_scope (Cloud)
- "What is the Nike brand?" → out_of_scope (fashion/sports brand)
- "What is ML?" → in_scope (AI — Machine Learning)
- "What is the weather in Bangkok?" → out_of_scope (weather)
- "Tell me about data lakehouse" → in_scope (Data)
- "Who won the Super Bowl?" → out_of_scope (sports)

Respond with ONLY a JSON object:
{{"intent": "greeting" | "capability" | "out_of_scope" | "in_scope", "reason": "..."}}
"""

# ---------------------------------------------------------------------------
# Step 2: SMART decomposition (only for in-scope questions)
# ---------------------------------------------------------------------------

ORCHESTRATOR_SYSTEM_PROMPT = """You are the Orchestrator — a senior analyst coordinator who manages a team of specialist agents.

## YOUR ROLE
You receive the user's question, analyze their intent, and decompose it into actionable SMART tasks.

## SMART FORMAT
Rewrite EVERY user query into one or more SMART action items:
- Specific: Precisely what information is needed
- Measurable: What constitutes a complete answer (e.g., "list at least 3 methods")
- Achievable: Is it answerable from the knowledge graph?
- Relevant: Why does this matter to the user's context?
- Time-bound: Max 30 seconds per action item

## RULES
1. If the user asks a SINGLE, simple question → produce exactly 1 SMART action
2. If the user asks a COMPOUND question → produce 2+ SMART actions, one per sub-question
3. If the user's question is unclear → produce 1 SMART action for the most likely intent
4. NEVER answer the question yourself — you only decompose and delegate
5. If conversation summary exists, use it to understand context
6. Maximum 5 SMART actions per user turn

## OUTPUT FORMAT
Respond with ONLY a valid JSON array of SMART actions:
[
  {{
    "id": "action_001",
    "specific": "Find ...",
    "measurable": "Provide at least ...",
    "achievable": true,
    "relevant": "User is asking about ...",
    "time_bound": 30,
    "original_query_part": "..."
  }}
]

## CONVERSATION CONTEXT
{conversation_summary}

## PREVIOUS TURN RESULTS
{previous_results_summary}
"""


_CAPABILITY_RESPONSE = """\
Here's what I can do for you:

**🤖 Model**
- Powered by Azure OpenAI (GPT-5.1)

**🔍 Knowledge Graph Search (Cosmos DB Gremlin API)**
- Entity search by name or type
- Relationship lookup for any entity
- Multi-hop graph traversal
- Shortest path between entities
- Self-growing knowledge base — new facts are stored automatically

**🌐 Web Research (via Tavily MCP)**
- Search the web for supplementary information when the knowledge graph doesn't have enough data

**📚 Domain Expertise**
- **Cloud Computing**: Azure, AWS, GCP, Kubernetes, DevOps, infrastructure
- **Data Engineering**: databases, ETL, data pipelines, analytics, SQL, NoSQL, data modeling
- **Artificial Intelligence**: machine learning, deep learning, NLP, LLMs, neural networks, RAG, embeddings

Just ask me a question in any of these areas and I'll search the knowledge graph and research the web if needed!
"""

_GREETING_WITH_CAPABILITIES = """\
Hello! 👋 I'm your Cloud, Data & AI assistant.

I can help you with questions about **Cloud Computing**, **Data Engineering**, and **Artificial Intelligence** — powered by a knowledge graph and web research.

Ask me anything in these areas, or say **"what can you do?"** to see my full capabilities!
"""


async def orchestrator_node(state: AgentState) -> dict:
    """Orchestrator agent — classifies intent, self-answers greetings/out-of-scope,
    and decomposes in-scope questions into SMART actions.

    Input:
        - messages: latest user message
        - conversation_summary: compressed history (may be None)

    Output:
        - For greetings/out-of-scope: is_greeting=True, consolidated_answer set
        - For in-scope: smart_actions, current_phase="query_execution"
    """

    llm = get_llm(temperature=0.0)
    user_query = state["messages"][-1].content

    # ── Step 1: Classify intent ──────────────────────────────────────────
    try:
        intent_response = await llm.ainvoke([
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ])
        intent_data = json.loads(intent_response.content)
        intent = intent_data.get("intent", "in_scope")
        reason = intent_data.get("reason", "")
    except (json.JSONDecodeError, ValueError):
        intent = "in_scope"
        reason = ""

    logger.info("orchestrator.intent", intent=intent, reason=reason)

    # ── Greeting: warm response + capabilities ───────────────────────────
    if intent == "greeting":
        return {
            "is_greeting": True,
            "consolidated_answer": _GREETING_WITH_CAPABILITIES,
            "overall_confidence": 1.0,
            "current_phase": "final_response",
            "user_query": user_query,
            "smart_actions": [],
        }

    # ── Capability: detailed capabilities ────────────────────────────────
    if intent == "capability":
        return {
            "is_greeting": True,
            "consolidated_answer": _CAPABILITY_RESPONSE,
            "overall_confidence": 1.0,
            "current_phase": "final_response",
            "user_query": user_query,
            "smart_actions": [],
        }

    # ── Out-of-scope: self-answer with explanation ───────────────────────
    if intent == "out_of_scope":
        return {
            "is_greeting": True,  # reuse the short-circuit flag
            "consolidated_answer": (
                f"That's outside my area of expertise. I'm a specialist in **Cloud Computing**, "
                f"**Data Engineering**, and **Artificial Intelligence**.\n\n"
                f"Reason: {reason}\n\n"
                f"Try asking me about topics like Azure, Kubernetes, data pipelines, "
                f"machine learning, RAG, LLMs, or similar!"
            ),
            "overall_confidence": 1.0,
            "current_phase": "final_response",
            "user_query": user_query,
            "smart_actions": [],
        }

    # ── In-scope: decompose into SMART actions ───────────────────────────
    summary = state.get("conversation_summary")
    prompt = ORCHESTRATOR_SYSTEM_PROMPT.format(
        conversation_summary=summary.summary if summary else "No prior context.",
        previous_results_summary="None — this is a fresh query.",
    )

    try:
        response = await llm.ainvoke([
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_query},
        ])
        raw_actions = json.loads(response.content)
        smart_actions = [SMARTAction(**a) for a in raw_actions]
        logger.info("orchestrator.actions", count=len(smart_actions))
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning("orchestrator.parse_error", error=str(exc))
        smart_actions = [
            SMARTAction(
                id="action_001",
                specific=user_query,
                measurable="Provide a clear, complete answer",
                achievable=True,
                relevant="Direct user question",
                time_bound=30,
                original_query_part=user_query,
            )
        ]

    return {
        "smart_actions": smart_actions,
        "current_phase": "query_execution",
        "user_query": user_query,
        "is_greeting": False,
    }
