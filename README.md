# GraphRAG Multi-Agent System with Azure Cosmos DB Gremlin + MCP

A **self-growing knowledge graph** powered by Azure Cosmos DB Gremlin API, exposed as an MCP server, and orchestrated by a multi-agent system built with LangGraph.

The system learns from every question: when the knowledge graph lacks an answer, agents research using **Context7 MCP** (free library docs) and **Tavily MCP** (web search), then **store the learned entities and relationships back into Gremlin** — so the next time the same topic is asked, it answers directly from the graph.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    CLI Chat (main.py)                    │
│              Langfuse Tracing + Session                  │
└────────────────────────┬────────────────────────────────┘
                         │
              ┌──────────▼──────────┐
              │  LangGraph Pipeline │
              │    (8 Agent Nodes)  │
              └──────────┬──────────┘
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
   ┌────────────┐ ┌────────────┐ ┌────────────┐
   │ Cosmos DB  │ │ Context7 + │ │ Azure      │
   │ Gremlin    │ │ Tavily MCP │ │ OpenAI     │
   │ MCP Server │ │ (Research) │ │ (GPT-5.1)  │
   │ (7 tools)  │ │ (7 tools)  │ │            │
   └─────┬──────┘ └────────────┘ └────────────┘
         │
   ┌─────▼──────┐
   │ Azure      │
   │ Cosmos DB  │
   │ Gremlin API│
   └────────────┘
```

## Key Features

- **Self-Growing Knowledge Graph**: Research findings are auto-stored as vertices/edges in Gremlin
- **MCP-First Architecture**: All data access via MCP protocol — no direct SDK calls from agents
- **Gremlin-Primary**: All graph data in Azure Cosmos DB Gremlin API
- **Multi-Agent Pipeline**: 8 specialized LangGraph nodes with parallel execution
- **Intent Classification**: Greeting / Capability / Out-of-Scope / In-Scope routing
- **Observability**: Langfuse v3 tracing with session-level hierarchy
- **Scoped Expertise**: Cloud Computing, Data Engineering, and AI domain focus

---

## Project Structure

```
dai_demo_cosmosmcp/
├── main.py                          # CLI entry point (chat, mcp-server)
├── pyproject.toml                   # Dependencies & project config
├── .env.example                     # Environment template
│
├── cosmos_mcp_server/               # MCP Server (Gremlin-only)
│   ├── server.py                    # FastMCP server with 7 tools
│   ├── config.py                    # Server settings (Gremlin config)
│   ├── db/
│   │   └── gremlin_client.py        # Gremlin client (search, traverse, store)
│   └── tools/
│       └── gremlin_tools.py         # MCP tool implementations
│
├── src/                             # Agent Application
│   ├── agents/                      # 8 LangGraph agent nodes
│   │   ├── orchestrator.py          # Intent classification + SMART decomposition
│   │   ├── answer_query.py          # Gremlin graph search via MCP
│   │   ├── answer_summary.py        # Quality evaluation + confidence scoring
│   │   ├── researcher_planning.py   # Research task planning
│   │   ├── researcher.py            # Research via Context7 + Tavily MCP
│   │   ├── consolidation.py         # Merge KG + research answers
│   │   ├── store_knowledge.py       # Self-growth: store to Gremlin
│   │   └── memory.py                # Conversation summarization
│   ├── graph/
│   │   └── builder.py               # LangGraph workflow wiring
│   ├── mcp_client/
│   │   ├── cosmos_client.py          # MCP client for Cosmos Gremlin
│   │   ├── context7_client.py         # MCP client for Context7 docs (free)
│   │   └── tavily_client.py          # MCP client for Tavily search
│   ├── models/
│   │   └── state.py                  # AgentState TypedDict + Pydantic models
│   ├── tools/
│   │   └── graph_extractor.py        # LLM-based entity extraction
│   └── utils/
│       └── llm.py                    # Azure OpenAI factory
│
├── scripts/
│   ├── sync_graph.py                # Seed Gremlin from documents
│   ├── truncate_graph.py            # Clear all graph data
│   └── self_test.py                 # MCP server self-test
│
├── graphrag_workspace/              # Initial knowledge documents
│   ├── input/
│   │   ├── azure_ad_b2c.txt
│   │   ├── cosmos_db_overview.txt
│   │   ├── graphrag_concepts.txt
│   │   ├── azure_kubernetes_service.txt
│   │   ├── data_lakehouse.txt
│   │   └── llm_and_agents.txt
│   └── settings.yaml
│
├── tests/                           # Integration tests
│   ├── test_mcp_server/
│   │   └── test_gremlin.py          # Gremlin connectivity + CRUD
│   └── test_integration/
│       └── test_chat.py             # End-to-end chat pipeline
│
├── docker/
│   ├── Dockerfile.mcp               # MCP server container
│   └── docker-compose.yml           # Docker Compose config
│
└── docs/
    ├── ARCHITECTURE.md              # Technical architecture
    └── DEMO_GUIDE.md                # Demo walkthrough & scenarios
```

---

## Prerequisites

| Service | Purpose | Required |
|---------|---------|----------|
| Azure Cosmos DB Gremlin API | Knowledge graph store | Yes |
| Azure OpenAI (GPT-5.1) | LLM reasoning | Yes |
| Tavily API Key | Web research (fallback) | Yes |
| Context7 | Library documentation (free) | Automatic |
| Langfuse Account | Observability (optional) | Recommended |
| Python 3.11-3.12 | Runtime | Yes |

---

## Quick Start

### 1. Clone & Install

```bash
git clone <repo-url>
cd dai_demo_cosmosmcp
python -m venv .venv && source .venv/bin/activate
uv sync  # or: pip install -e ".[dev]"
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env with your Azure credentials
```

### 3. Seed Initial Knowledge Graph (Optional)

```bash
# Extract entities from documents → store in Gremlin
python scripts/sync_graph.py
```

### 4. Start MCP Server

```bash
# Local:
python -m cosmos_mcp_server

# Or Docker:
docker compose -f docker/docker-compose.yml up -d
```

### 5. Chat

```bash
python main.py chat -v --no-mcp
```

The `--no-mcp` flag assumes the MCP server is already running.

---

## MCP Tools (7)

| Tool | Description |
|------|-------------|
| `gremlin_search_entities` | Search vertices by name or entity type |
| `gremlin_search_relationships` | Get edges connected to a vertex |
| `gremlin_store_knowledge` | Store new entities & relationships (self-growth) |
| `gremlin_traverse` | Multi-hop graph traversal |
| `gremlin_neighbors` | Get immediate neighbors of a vertex |
| `gremlin_shortest_path` | Find shortest path between two vertices |
| `gremlin_graph_stats` | Get vertex/edge counts and labels |

---

## Agent Pipeline (8 Nodes)

```
START → orchestrator ─┬─ greeting/capability/out_of_scope → END
                      └─ in_scope → [answer_query × N] → answer_summary
                                    ├─ sufficient → final_consolidation
                                    └─ research_needed → researcher_planning
                                                        → [researcher × M]
                                                        → final_consolidation
                                    → store_knowledge → summarize_conversation → END
```

| Node | Role |
|------|------|
| `orchestrator` | Classify intent (4 types), decompose to SMART actions |
| `answer_query` | Query Gremlin via MCP tools |
| `answer_summary` | Evaluate confidence, decide if research needed |
| `researcher_planning` | Plan research tasks |
| `researcher` | Execute research via Context7 + Tavily MCP |
| `final_consolidation` | Merge KG + research into final answer |
| `store_knowledge` | Extract entities/relationships → store to Gremlin |
| `summarize_conversation` | Compress conversation history |

---

## Self-Growth Loop

The system's defining feature: **the knowledge graph grows with every question**.

1. User asks "What is event-driven architecture?"
2. `answer_query` searches Gremlin → not found (0 results)
3. `researcher` checks Context7 for library docs (free), then Tavily for web search
4. `consolidation` merges into answer → shown to user
5. `store_knowledge` extracts ALL entities and relationships → stores to Gremlin via `gremlin_store_knowledge`
6. Next time anyone asks → `answer_query` finds it in Gremlin directly (no research needed)

Verify in Cosmos DB Data Explorer:
```groovy
g.V().count()  -- increases after each new topic
g.V().has('name', TextP.containing('Event')).valueMap(true)
```

---

## Gremlin Queries for Data Explorer

```groovy
-- All entities
g.V().valueMap(true).limit(20)

-- Search by name
g.V().has('name', TextP.containing('GraphRAG')).valueMap(true)

-- Entity with relationships
g.V('entity_concept_artificial_intelligence').as('v').bothE().as('e').otherV().as('n').select('v','e','n').by(valueMap(true))

-- Graph stats
g.V().count()
g.E().count()
g.V().groupCount().by('entity_type')
```

---

## Testing

```bash
# Run integration tests (requires Azure services)
pytest tests/ -m integration -v

# Run specific test
pytest tests/test_mcp_server/test_gremlin.py -v
pytest tests/test_integration/test_chat.py -v
```

---

## Docker

```bash
# Build
docker build -f docker/Dockerfile.mcp -t graphrag-mcp:latest .

# Run
docker compose -f docker/docker-compose.yml up -d

# Check health
curl http://localhost:9100/health
```

---

## Observability (Langfuse)

When configured, every chat query creates a single Langfuse trace showing:
- All agent nodes as nested spans
- LLM calls with token counts and costs
- MCP tool calls (which tools, arguments, results)
- Session grouping across conversation turns

Access at: https://cloud.langfuse.com

---

## Utilities

```bash
# Truncate graph (fresh start)
python scripts/truncate_graph.py

# Seed initial knowledge from documents
python scripts/sync_graph.py

# Self-test MCP server
python scripts/self_test.py
```

---

## Disclaimer

This project is provided as a **reference implementation and demo** for educational purposes. It is **not an official Microsoft product** and is not supported by Microsoft Support. Use at your own risk.

- This is sample code, not production-ready software
- No SLA or warranty is provided
- Azure service costs may apply when running this project
- Review and adapt the code for your own security and compliance requirements before using in production

## License

This project is licensed under the [MIT License](LICENSE).
