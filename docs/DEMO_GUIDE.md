# Demo Guide — GraphRAG Multi-Agent System

This guide walks through the live demo scenario for presenting the self-growing GraphRAG system to customers.

---

## Demo Overview

This demo showcases an **AI agent system** that uses Azure Cosmos DB Gremlin API as a **self-growing knowledge graph**, exposed via the **Model Context Protocol (MCP)**. The agents learn from every conversation — when they can't answer from the graph, they research using **Context7** (free library docs) and **Tavily** (web search), then store findings back, making the system smarter over time.

### What You'll Show

1. **Agent architecture** — 8 specialized agents working together
2. **Cosmos DB Gremlin as knowledge store** — graph queries via MCP
3. **Self-growth in action** — ask → research (Context7 + Tavily) → store → re-ask
4. **Observability** — Langfuse traces showing agent decisions and tool calls

---

## Pre-Demo Setup

```bash
# 1. Truncate graph for a clean start
python scripts/truncate_graph.py --confirm

# 2. (Optional) Seed initial knowledge
python scripts/sync_graph.py

# 3. Start MCP server
python -m cosmos_mcp_server &

# 4. Verify
curl http://localhost:9100/health
```

---

## Demo Flow

### Scene 1: Agent Introduction

> **Say**: "Let me show you our AI agent system. It's a multi-agent pipeline built with LangGraph that uses Azure Cosmos DB Gremlin as its knowledge graph."

```bash
python main.py chat -v --no-mcp
```

**Input**: `Hi`

**Expected**: Greeting with capability description — model name, tools, domains.

**Input**: `What can you do?`

**Expected**: Detailed capability listing showing Gremlin graph tools, Context7 + Tavily research, and Cloud/Data/AI domain expertise.

**Key talking points**:
- 4-way intent classification (greeting / capability / out-of-scope / in-scope)
- No LLM call wasted on greetings — instant static responses

---

### Scene 2: Scope Boundaries

> **Say**: "The agent knows its boundaries. Watch what happens with an off-topic question."

**Input**: `What is the Nike brand?`

**Expected**: Polite rejection — "outside my area of expertise... Cloud, Data, AI"

**Key talking points**:
- Intent classifier with concrete examples in the system prompt
- Fast short-circuit — no MCP tools called, no research triggered

---

### Scene 3: Knowledge Graph Query (Gremlin)

> **Say**: "Now let's ask something in scope. The agent will search the knowledge graph using Cosmos DB Gremlin API."

**Input**: `What is GraphRAG?`

**Expected output in logs**:
```
orchestrator.intent    intent=in_scope
orchestrator.actions   count=1
mcp_client.connected   tools_available=7
answer_query.tool_call tool=gremlin_search_entities
answer_query.tool_call tool=gremlin_search_relationships
answer_query.result    confidence=0.85 needs_research=False
```

**Key talking points**:
- Agent uses `gremlin_search_entities` to find "GraphRAG" vertex
- Then `gremlin_search_relationships` to get connected entities
- All via MCP protocol — no direct Gremlin SDK in the agent code
- Show the Gremlin query in Cosmos Data Explorer:

```groovy
g.V().has('name', TextP.containing('Graphrag')).as('v').bothE().as('e').otherV().as('n').select('v','e','n').by(valueMap(true))
```

---

### Scene 4: Self-Growth (Research → Store)

> **Say**: "Now watch what happens when I ask about something NOT in the knowledge graph."

**Step 1**: Check vertex count before
```groovy
g.V().count()  -- e.g., 120
```

**Input**: `What is event-driven architecture?`

**Expected output in logs**:
```
answer_query.result          confidence=0.0 needs_research=True
researcher_planning.items    count=2
context7_mcp_client.connected tools_available=2
tavily_mcp_client.connected  tools_available=5
researcher.result            reliability=high tools_used={'context7_get-library-docs': 1}
consolidation.merged         research_count=2
store_knowledge.extracting   query=What is event-driven architecture?
store_knowledge.saving       entities=8 relationships=6
store_knowledge.stored       entities=8 relationships=6
```

> **Say**: "The agent researched the web via Tavily MCP, answered the user, AND stored the learned entities and relationships into the Gremlin graph."

**Step 2**: Check vertex count after
```groovy
g.V().count()  -- e.g., 124 (+4 new entities)
```

**Step 3**: Verify stored entities
```groovy
g.V().has('name', TextP.containing('Event')).valueMap(true)
```

---

### Scene 5: Self-Growth Proof (Re-ask)

> **Say**: "Now I'll ask the same question again. This time, it should answer directly from the graph — no research needed."

**Input**: `What is event-driven architecture?`

**Expected output in logs**:
```
answer_query.tool_call  tool=gremlin_search_entities
answer_query.result     confidence=0.9 needs_research=False
```

> **Say**: "95% confidence, zero research, answered purely from the knowledge graph. The system learned."

---

### Scene 6: Langfuse Observability

> **Say**: "Let me show you how we observe agent behavior."

Open Langfuse dashboard → navigate to the session.

**Show**:
- **Trace view**: Single trace per question with nested agent spans
- **Agent hierarchy**: orchestrator → answer_query → answer_summary → ...
- **Tool calls**: `gremlin_search_entities` arguments and responses
- **Token costs**: Per-agent LLM costs
- **Session view**: All questions in the same conversation

---

### Scene 7: Complex Query (Multi-SMART)

**Input**: `Compare Agentic RAG, Naive RAG, and Adaptive RAG`

**Expected**:
```
orchestrator.actions  count=3  -- 3 SMART actions
mcp_client.connected  tools_available=7
mcp_client.connected  tools_available=7
mcp_client.connected  tools_available=7
```

> **Say**: "The orchestrator decomposed this into 3 parallel SMART actions — one per RAG type. Each runs its own answer_query agent in parallel."

---

## Architecture Diagram (for slides)

```mermaid
graph TD
    User[👤 User] --> CLI[CLI Chat]
    CLI --> ORC[🧠 Orchestrator]
    
    ORC -->|greeting| END1[Direct Response]
    ORC -->|out_of_scope| END2[Polite Rejection]
    ORC -->|in_scope| AQ[🔍 Answer Query ×N]
    
    AQ -->|MCP| GMCP[Gremlin MCP Server]
    GMCP --> GDB[(Cosmos DB Gremlin)]
    
    AQ --> AS[📊 Answer Summary]
    AS -->|sufficient| FC[🔗 Final Consolidation]
    AS -->|needs_research| RP[📋 Research Planning]
    RP --> RES[🌐 Researcher ×M]
    RES -->|MCP| TMCP[Tavily MCP Server]
    RES --> FC
    
    FC --> SK[💾 Store Knowledge]
    SK -->|MCP| GMCP
    SK --> SC[📝 Summarize]
    SC --> END3[Answer to User]
    
    LF[📊 Langfuse] -.->|traces| CLI
    
    style GDB fill:#4CAF50,color:white
    style GMCP fill:#2196F3,color:white
    style TMCP fill:#FF9800,color:white
    style SK fill:#E91E63,color:white
```

---

## Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Knowledge Graph | Azure Cosmos DB Gremlin API | Entity/relationship storage |
| LLM | Azure OpenAI GPT-5.1 | Reasoning engine |
| Agent Framework | LangGraph | Multi-agent orchestration |
| MCP Server | FastMCP 3.x | Tool protocol server |
| Web Research | Context7 MCP (free docs) + Tavily MCP (web) | External knowledge retrieval |
| Observability | Langfuse v3 | Tracing and cost tracking |
| CLI | Typer + Rich | User interface |
| Auth | Azure Managed Identity | Passwordless authentication |
| Networking | Private Endpoints | Secure VNet connectivity |

---

## Gremlin Data Model

```
┌──────────────┐     SUBFIELD_OF     ┌──────────────┐
│  Artificial  │◄────────────────────│   Machine    │
│ Intelligence │                     │  Learning    │
│  (Concept)   │                     │  (Concept)   │
└──────┬───────┘                     └──────┬───────┘
       │ INCLUDES_PROCESS                   │ TYPE_OF
       ▼                                    ▼
┌──────────────┐                     ┌──────────────┐
│   Learning   │                     │   Neural     │
│  (Process)   │                     │  Networks    │
└──────────────┘                     │ (Technology) │
                                     └──────────────┘
```

Vertices have properties: `id`, `name`, `entity_type`, `description`, `partitionKey`

Edges have properties: `label` (relationship type), `description`, `weight`

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `tools_available=0` | Restart MCP server: `python -m cosmos_mcp_server` |
| Gremlin connection refused | Check VPN / private endpoint connectivity |
| 429 Rate Limit | Wait 60s — Azure OpenAI TPM quota |
| `confidence=0%` | Run `scripts/sync_graph.py` to seed initial data |
| No Langfuse traces | Check `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` |
