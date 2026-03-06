# System Requirements — Self-Growing GraphRAG with Cosmos DB Gremlin + MCP

## 1. Project Goal

Build a **multi-agent AI assistant** that maintains a **self-growing knowledge graph** in Azure Cosmos DB Gremlin API. The system answers questions about Cloud Computing, Data Engineering, and Artificial Intelligence. When it cannot answer from the graph, it researches the web, answers the user, and **stores the learned knowledge back into the graph** — making itself smarter over time.

All data access must go through the **Model Context Protocol (MCP)** — agents never call database SDKs directly.

---

## 2. Technology Stack

| Component | Technology |
|-----------|-----------|
| Knowledge Graph | Azure Cosmos DB Gremlin API |
| LLM | Azure OpenAI (GPT-5.x) |
| Agent Framework | LangGraph |
| Tool Protocol | MCP (Model Context Protocol) via FastMCP |
| Web Research | Context7 MCP (free docs) + Tavily MCP (web search) |
| Observability | Langfuse |
| Authentication | Azure Managed Identity (DefaultAzureCredential) |
| CLI | Python + Typer + Rich |
| Networking | Azure Private Endpoints |

---

## 3. Functional Requirements

### FR-01: Intent Classification

The orchestrator must classify every user message into exactly one of four intents:

| Intent | Trigger Examples | Behavior |
|--------|-----------------|----------|
| `greeting` | "Hi", "Thanks", "Hello" | Respond with warm greeting + brief capability summary |
| `capability` | "What can you do?", "Help" | Respond with full tool and domain listing |
| `out_of_scope` | "Nike brand", "Weather", "Stock price" | Polite rejection explaining the system covers Cloud, Data, and AI only |
| `in_scope` | "What is RAG?", "Explain Kubernetes" | Decompose into SMART actions and run the full agent pipeline |

The intent classifier must include few-shot examples for each category.

### FR-02: SMART Decomposition

For `in_scope` questions, the orchestrator must decompose the query into one or more SMART actions:

- **S**pecific: what information is needed
- **M**easurable: what constitutes a complete answer
- **A**chievable: can it be answered from the knowledge graph?
- **R**elevant: why it matters
- **T**ime-bound: max 30 seconds per action

Compound questions (e.g., "Compare AI, ML and RPA") must produce multiple SMART actions executed in parallel.

### FR-03: Knowledge Graph Search via Gremlin MCP

The system must search the Cosmos DB Gremlin knowledge graph using MCP tools:

1. Search entities by name (case-insensitive partial match) or type
2. Search relationships connected to a specific entity
3. Multi-hop graph traversal from any starting entity
4. Find immediate neighbors of an entity
5. Find shortest path between two entities
6. Get graph statistics (vertex/edge counts, labels)

All Gremlin queries must be exposed as MCP tools — agents must not import the Gremlin SDK directly.

### FR-04: External Research via MCP

When the knowledge graph confidence is below 80%, the system must:

1. Plan research tasks dynamically (1-5 items based on complexity, not always 5)
2. For each research task, the researcher agent has access to both:
   - **Context7 MCP** (free, no API key): `resolve-library-id` + `get-library-docs` for library/framework documentation
   - **Tavily MCP** (paid): `tavily_search` for general web search
3. Research strategy:
   - For Azure/Microsoft topics → Context7 first, Tavily with `site:learn.microsoft.com` as fallback
   - For library/framework topics → Context7 first
   - For general/broad topics → Tavily
4. The LLM decides which tool to use per research item

No Python SDKs allowed — all research must go through MCP protocol.

### FR-05: Self-Growing Knowledge Graph

After answering a question that required external research, the system must:

1. Use the LLM to extract structured entities and relationships from the research findings
2. Store them into the Gremlin graph via a `gremlin_store_knowledge` MCP tool
3. Entity format: `{id, name, entity_type, description}`
4. Relationship format: `{source_id, target_id, relationship_type, description}`

**Verification**: Ask the same question twice. The first time triggers research + store. The second time must answer directly from the graph with no research.

### FR-06: Confidence Scoring

Every answer must include a confidence score (0.0 to 1.0):

- Answer from knowledge graph: confidence based on entity match quality
- After research enrichment: confidence re-assessed by the consolidation agent
- Displayed as percentage with color coding: green (≥80%), yellow (≥50%), red (<50%)

### FR-07: Conversation Memory

The system must maintain conversation context across turns within a session:

- After each answer, compress the conversation into a summary
- Feed the summary into the orchestrator on the next turn
- Memory is in-code (LangGraph state) — not exposed as MCP tools

### FR-08: Multi-Agent Parallel Execution

When the orchestrator produces multiple SMART actions:

- Each action must be handled by a separate agent instance running in parallel
- Parallel results must be merged correctly using list reducers (no write conflicts)
- Research tasks must also run in parallel across multiple researcher agents

---

## 4. MCP Server Specification

### Server Configuration

- Transport: Streamable HTTP
- Default port: 9100
- Health check endpoint: `GET /health`
- Only dependency: Azure Cosmos DB Gremlin API (no NoSQL, no embeddings)

### Tools (7)

#### `gremlin_search_entities`
Search vertices in the knowledge graph by name or entity type.

**Arguments:**
- `name_contains` (string, optional): Partial name match, case-insensitive
- `entity_type` (string, optional): Filter by type (Technology, Concept, Process, Service, Feature, Protocol, Organization)
- `limit` (int, default 20): Max results

**Returns:** `{entities: [{id, name, entity_type, description}], total: int}`

#### `gremlin_search_relationships`
Get edges connected to a specific vertex.

**Arguments:**
- `entity_id` (string, required): Vertex ID
- `relationship_type` (string, optional): Filter by edge label
- `direction` (string, default "both"): "out", "in", or "both"

**Returns:** `{relationships: [{relationship_type, description, weight, connected_entity: {id, name, entity_type}}], total: int}`

#### `gremlin_store_knowledge`
Store new entities and relationships into the graph (self-growth).

**Arguments:**
- `entities` (list[dict], required): Each dict has `{id, name, entity_type, description}`
- `relationships` (list[dict], optional): Each dict has `{source_id, target_id, relationship_type, description}`

**Returns:** `{stored_entities: int, stored_relationships: int, errors: list}`

#### `gremlin_traverse`
Multi-hop graph traversal using Gremlin `repeat().simplePath()`.

**Arguments:**
- `start_entity_id` (string, required): Starting vertex ID
- `max_depth` (int, default 3): Maximum hops (1-5)
- `relationship_types` (list[string], optional): Filter edge labels

**Returns:** `{nodes: list, edges: list, paths: list, metadata: dict}`

#### `gremlin_neighbors`
Get immediate neighbors of a vertex.

**Arguments:**
- `entity_id` (string, required): Vertex ID
- `direction` (string, default "both"): "out", "in", or "both"

**Returns:** `{neighbors: [{id, name, entity_type, description}], edges: list, total: int}`

#### `gremlin_shortest_path`
Find shortest path between two vertices.

**Arguments:**
- `source_id` (string, required): Start vertex
- `target_id` (string, required): End vertex
- `max_depth` (int, default 5): Max hops

**Returns:** `{path: [{id, name, entity_type}], found: bool, hops: int}`

#### `gremlin_graph_stats`
Get graph database statistics.

**Returns:** `{vertex_count: int, edge_count: int, vertex_labels: list, edge_labels: list}`

---

## 5. Agent Pipeline Specification

### Pipeline Flow

```
START
  └→ orchestrator (intent classification + SMART decomposition)
       ├→ greeting/capability/out_of_scope → direct response → END
       └→ in_scope → answer_query ×N (parallel, one per SMART action)
                      └→ answer_summary (evaluate confidence)
                           ├→ confidence ≥ 0.8 → final_consolidation
                           └→ confidence < 0.8 → researcher_planning
                                                   └→ researcher ×M (parallel)
                                                        └→ final_consolidation
                                                             └→ store_knowledge (self-growth)
                                                                  └→ summarize_conversation → END
```

### Agent Nodes (8)

| Node | Purpose | MCP Tools Used |
|------|---------|----------------|
| orchestrator | Classify intent, create SMART actions | None |
| answer_query | Search knowledge graph for one SMART action | `gremlin_search_entities`, `gremlin_search_relationships`, `gremlin_traverse` |
| answer_summary | Evaluate confidence, decide if research needed | None |
| researcher_planning | Plan research tasks from low-confidence items | None |
| researcher | Execute one research task via Context7 + Tavily MCP | `context7_resolve-library-id`, `context7_get-library-docs`, `tavily_search` |
| final_consolidation | Merge KG answer with research findings, re-score confidence | None |
| store_knowledge | Extract ALL entities/relationships → store to Gremlin (no count limit) | `gremlin_store_knowledge` |
| summarize_conversation | Compress conversation history for next turn | None |

### State Schema

The shared state must include:

| Field | Type | Purpose |
|-------|------|---------|
| `messages` | list of chat messages | Conversation history (with message reducer) |
| `user_query` | string | Current question |
| `conversation_summary` | object or null | Compressed prior context |
| `smart_actions` | list of SMART actions | Decomposed tasks |
| `is_greeting` | boolean | Short-circuit flag for non-pipeline intents |
| `query_results` | list of query results | KG answers (with `operator.add` reducer for parallel writes) |
| `consolidated_answer` | string or null | Final answer text |
| `overall_confidence` | float | Answer confidence score |
| `research_items` | list of research items | Research tasks |
| `research_results` | list of research results | Web research findings (with `operator.add` reducer) |
| `needs_research` | boolean | Whether to trigger research |

---

## 6. Data Model (Cosmos DB Gremlin)

### Vertex Properties

| Property | Type | Example |
|----------|------|---------|
| `id` | string | `entity_concept_rag` |
| `name` | string | `Retrieval-Augmented Generation` |
| `entity_type` | string | `Concept` |
| `description` | string | `An AI technique that retrieves external data to augment LLM generation.` |
| `partitionKey` | string | `concept` (lowercase entity_type) |

### Edge Properties

| Property | Type | Example |
|----------|------|---------|
| `label` | string | `SUBFIELD_OF` |
| `description` | string | `Machine Learning is a subfield of AI` |
| `weight` | float | `1.0` |

### Entity Types

Technology, Concept, Process, Service, Feature, Protocol, Organization, Standard, Api

### Common Relationship Types

USES, DEPENDS_ON, PART_OF, SUBFIELD_OF, IMPLEMENTS, SUPPORTS, INTEGRATES_WITH, INCLUDES_PROCESS, TYPE_OF, RELATED_TO

---

## 7. Observability Requirements

- Every user question must produce **one trace** in Langfuse
- All agent nodes must appear as **nested spans** within the trace
- MCP tool calls must be visible with arguments and responses
- LLM calls must show token counts and costs
- All turns in a chat session must share the same `session_id` for grouped analysis
- The Langfuse callback handler must be created once per session and passed via LangGraph config — not attached per-LLM instance

---

## 8. Security Requirements

- No API keys in source code
- Azure OpenAI authentication via Managed Identity (DefaultAzureCredential)
- Gremlin authentication via account key (stored in `.env`, gitignored)
- Cosmos DB accounts must use Private Endpoints (no public IP access)
- `.env.example` must contain only placeholder values

---

## 9. Initial Knowledge Seed Documents

The project must include sample documents that can be extracted into the initial knowledge graph via an LLM-based entity extraction pipeline. Topics:

| Document | Topics Covered |
|----------|---------------|
| Azure AD B2C | Authentication, OAuth 2.0, OpenID Connect, identity providers |
| Cosmos DB Overview | NoSQL, consistency levels, partitioning, global distribution |
| GraphRAG Concepts | RAG, GraphRAG, entity extraction, communities, knowledge graphs |
| Azure Kubernetes Service | AKS, containers, auto-scaling, KEDA, Helm |
| Data Lakehouse | Medallion architecture, Delta Lake, Spark, data governance |
| LLM & AI Agents | Transformers, prompt engineering, AI agents, MCP, LangGraph |

---

## 10. CLI Requirements

The chat CLI must display on startup:

- Model deployment name
- Langfuse status (enabled/disabled + host URL)
- Session ID

After each answer (in verbose mode):

- Number of SMART actions
- Whether research was triggered
- Iteration count
- Langfuse traces URL

Logging during execution must show:

- Each MCP tool call with tool name and action ID
- Final result with confidence and tools used summary (e.g., `tools_used={'gremlin_search_entities': 1, 'gremlin_search_relationships': 1}`)
- NOT the full available tools list on every MCP connection

---

## 11. Docker Requirements

- Single Dockerfile for the MCP server
- Docker Compose for local development
- Health check on `/health` endpoint
- Azure CLI credentials volume mount for Managed Identity in containers
- Image must contain only the MCP server — no agent code running inside
