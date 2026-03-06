# Architecture — GraphRAG Multi-Agent System

## System Architecture

```mermaid
C4Context
    title System Context
    
    Person(user, "User", "Asks Cloud/Data/AI questions")
    
    System(chat, "GraphRAG Agent System", "Multi-agent pipeline with self-growing knowledge graph")
    
    System_Ext(openai, "Azure OpenAI", "GPT-5.1 LLM")
    System_Ext(gremlin, "Cosmos DB Gremlin", "Knowledge graph store")
    System_Ext(tavily, "Context7 + Tavily MCP", "Research (docs + web)")
    System_Ext(langfuse, "Langfuse", "Observability")
    
    Rel(user, chat, "Asks questions")
    Rel(chat, openai, "LLM reasoning")
    Rel(chat, gremlin, "Graph queries via MCP")
    Rel(chat, tavily, "Research via MCP")
    Rel(chat, langfuse, "Traces")
```

---

## Agent Pipeline

```mermaid
stateDiagram-v2
    [*] --> orchestrator
    
    orchestrator --> END: greeting / capability / out_of_scope
    orchestrator --> answer_query: in_scope (parallel × N)
    
    answer_query --> answer_summary
    
    answer_summary --> final_consolidation: sufficient confidence
    answer_summary --> researcher_planning: needs research
    
    researcher_planning --> researcher: parallel × M
    researcher --> final_consolidation
    
    final_consolidation --> store_knowledge
    store_knowledge --> summarize_conversation
    summarize_conversation --> [*]
```

### Node Descriptions

| Node | Input | Output | Tools Used |
|------|-------|--------|------------|
| **orchestrator** | User message | Intent + SMART actions | None (LLM only) |
| **answer_query** | 1 SMART action | QueryResult (answer, confidence) | `gremlin_search_entities`, `gremlin_search_relationships`, `gremlin_traverse` |
| **answer_summary** | All QueryResults | Consolidated answer + research decision | None (LLM only) |
| **researcher_planning** | Low-confidence items | ResearchItems list | None (LLM only) |
| **researcher** | 1 ResearchItem | ResearchResult (finding, source) | `context7_resolve-library-id`, `context7_get-library-docs`, `tavily_search` |
| **final_consolidation** | KG answer + research | Merged answer + confidence | None (LLM only) |
| **store_knowledge** | Answer with research | (side effect: Gremlin writes) | `gremlin_store_knowledge` |
| **summarize_conversation** | Full state | ConversationSummary | None (LLM only) |

---

## MCP Server Architecture

```mermaid
graph LR
    subgraph "MCP Server (FastMCP)"
        T1[gremlin_search_entities]
        T2[gremlin_search_relationships]
        T3[gremlin_store_knowledge]
        T4[gremlin_traverse]
        T5[gremlin_neighbors]
        T6[gremlin_shortest_path]
        T7[gremlin_graph_stats]
    end
    
    subgraph "Gremlin Client"
        GC[GremlinManager]
    end
    
    subgraph "Azure Cosmos DB"
        DB[(Gremlin API)]
    end
    
    T1 & T2 & T3 & T4 & T5 & T6 & T7 --> GC
    GC --> DB
```

The server exposes 7 tools via Streamable HTTP transport on port 9100. No NoSQL dependency at runtime — the MCP server connects only to Gremlin.

---

## Data Flow: Self-Growth Cycle

```mermaid
sequenceDiagram
    actor User
    participant ORC as Orchestrator
    participant AQ as Answer Query
    participant AS as Answer Summary
    participant RP as Research Planning
    participant RES as Researcher
    participant FC as Consolidation
    participant SK as Store Knowledge
    participant GMCP as Gremlin MCP
    participant C7MCP as Context7 MCP
    participant TMCP as Tavily MCP
    participant GDB as Cosmos DB Gremlin

    User->>ORC: "What is event-driven architecture?"
    ORC->>ORC: Classify: in_scope
    ORC->>AQ: SMART Action
    
    AQ->>GMCP: gremlin_search_entities("event-driven")
    GMCP->>GDB: g.V().has('name', TextP.containing('Event'))
    GDB-->>GMCP: 0 results
    GMCP-->>AQ: empty
    AQ-->>AS: confidence=0.0, needs_research=True
    
    AS->>RP: Research needed
    RP->>RES: ResearchItem (1-5 dynamic)
    RES->>C7MCP: resolve-library-id (free, try first)
    C7MCP-->>RES: Library docs (or not found)
    RES->>TMCP: tavily_search (fallback)
    TMCP-->>RES: Web results
    RES-->>FC: ResearchResult
    
    FC->>FC: Merge answer
    FC-->>User: "Event-driven architecture is..."
    
    FC->>SK: Extract knowledge
    SK->>SK: LLM extracts ALL entities (no count limit)
    SK->>GMCP: gremlin_store_knowledge(entities, relationships)
    GMCP->>GDB: g.addV() / g.addE()
    GDB-->>GMCP: stored
    
    Note over GDB: Graph grows: +4 vertices, +3 edges
    
    User->>ORC: "What is event-driven architecture?" (again)
    ORC->>AQ: SMART Action
    AQ->>GMCP: gremlin_search_entities("event-driven")
    GMCP->>GDB: g.V().has('name', TextP.containing('Event'))
    GDB-->>GMCP: 4 results!
    GMCP-->>AQ: entities + descriptions
    AQ-->>AS: confidence=0.95, needs_research=False
    AS-->>User: Answer from graph (no research needed)
```

---

## Intent Classification

```mermaid
graph TD
    MSG[User Message] --> IC{Intent Classifier}
    
    IC -->|"Hi", "Thanks"| G[Greeting]
    IC -->|"What can you do?"| C[Capability]
    IC -->|"Nike brand", "Weather"| O[Out of Scope]
    IC -->|"What is RAG?"| I[In Scope]
    
    G --> SR1[Static Response + Capabilities]
    C --> SR2[Full Tool/Domain Description]
    O --> SR3[Polite Rejection + Scope Hint]
    I --> SMART[SMART Decomposition → Pipeline]
    
    style G fill:#4CAF50,color:white
    style C fill:#2196F3,color:white
    style O fill:#FF9800,color:white
    style I fill:#9C27B0,color:white
```

**In-scope domains**: Cloud Computing, Data Engineering, Artificial Intelligence

---

## Gremlin Data Model

```mermaid
graph TD
    subgraph Vertices
        V1[Technology]
        V2[Concept]
        V3[Process]
        V4[Service]
        V5[Feature]
        V6[Protocol]
        V7[Organization]
        V8[Standard]
        V9[Api]
    end
    
    V2 -->|SUBFIELD_OF| V2
    V1 -->|USES| V2
    V4 -->|SUPPORTS| V5
    V4 -->|IMPLEMENTS| V6
    V3 -->|DEPENDS_ON| V1
    V1 -->|PART_OF| V4
```

### Vertex Properties

| Property | Type | Description |
|----------|------|-------------|
| `id` | string | Unique ID (e.g., `entity_concept_rag`) |
| `name` | string | Display name (e.g., "Retrieval-Augmented Generation") |
| `entity_type` | string | Type label (Technology, Concept, etc.) |
| `description` | string | Full description |
| `partitionKey` | string | Partition key (lowercase entity_type) |

### Edge Properties

| Property | Type | Description |
|----------|------|-------------|
| `label` | string | Relationship type (USES, SUBFIELD_OF, etc.) |
| `description` | string | Relationship description |
| `weight` | float | Importance weight (default 1.0) |

---

## Networking

```mermaid
graph LR
    subgraph "Developer Machine"
        CLI[Chat CLI]
        MCP[MCP Server]
    end
    
    subgraph "Azure VNet (10.1.0.0/16)"
        PE1[Private Endpoint<br/>10.1.4.8]
        PE2[Private Endpoint<br/>10.1.4.10]
    end
    
    subgraph "Azure Services"
        GDB[(Cosmos Gremlin)]
        OAI[Azure OpenAI]
    end
    
    CLI -->|VPN| MCP
    MCP -->|Private Endpoint| PE1
    PE1 --> GDB
    CLI -->|Managed Identity| OAI
```

Both Cosmos DB accounts use private endpoints — no public IP exposure.

---

## Observability (Langfuse)

Each chat query produces a single Langfuse trace:

```
query: "What is RAG?"                    ← trace name
├── orchestrator                          ← span
│   ├── AzureChatOpenAI (intent)         ← LLM call
│   └── AzureChatOpenAI (SMART)          ← LLM call
├── answer_query                          ← span
│   ├── AzureChatOpenAI                  ← LLM call
│   ├── gremlin_search_entities          ← tool call
│   └── gremlin_search_relationships     ← tool call
├── answer_summary                        ← span
│   └── AzureChatOpenAI                  ← LLM call
├── final_consolidation                   ← span
├── store_knowledge                       ← span
│   ├── AzureChatOpenAI (extract)        ← LLM call
│   └── gremlin_store_knowledge          ← tool call
└── summarize_conversation                ← span
    └── AzureChatOpenAI                  ← LLM call
```

All turns in a session share the same `session_id` for grouped analysis.
