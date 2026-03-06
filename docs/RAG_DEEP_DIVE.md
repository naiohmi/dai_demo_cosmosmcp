# Understanding RAG — From Traditional to Graph RAG

A deep dive into Retrieval-Augmented Generation architectures, designed to ground the audience before the live demo.

---

## What Problem Does RAG Solve?

Large Language Models (LLMs) are powerful but have critical limitations:

| Limitation | Example |
|-----------|---------|
| **Knowledge cutoff** | "What happened after my training data?" |
| **Hallucination** | Confidently generates incorrect facts |
| **No private data** | Cannot access your company's internal documents |
| **Stale information** | Training data is months/years old |

**RAG solves this** by giving the LLM access to external, up-to-date, and private knowledge **at query time** — before generating an answer.

```
Without RAG:  User → LLM → Answer (from training data only)
With RAG:     User → Retrieve relevant data → LLM + Context → Answer (grounded in facts)
```

---

## The Three Generations of RAG

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Traditional    │    │    Vector       │    │    Graph        │
│     RAG         │ →  │     RAG         │ →  │     RAG         │
│                 │    │                 │    │                 │
│  Keyword search │    │  Semantic       │    │  Knowledge      │
│  BM25 / TF-IDF  │    │  similarity     │    │  graph +        │
│                 │    │  Embeddings     │    │  Relationships  │
│  "Find exact    │    │  "Find meaning- │    │  "Understand    │
│   word matches" │    │   similar docs" │    │   connections"  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
      2020                  2022                   2024+
```

---

## 1. Traditional RAG (Keyword-Based)

### How It Works

```
┌──────────┐     ┌──────────────┐     ┌─────────┐     ┌──────────┐
│  User    │────▶│  Keyword     │────▶│  Top-K  │────▶│  LLM     │
│  Query   │     │  Search      │     │  Chunks │     │  Answer  │
└──────────┘     │  (BM25)      │     └─────────┘     └──────────┘
                 └──────────────┘
                       │
                 ┌─────▼─────┐
                 │ Document  │
                 │ Chunks    │
                 │ (plain    │
                 │  text)    │
                 └───────────┘
```

1. **Chunk** documents into fixed-size text blocks (e.g., 500 tokens)
2. **Index** chunks using keyword-based search (BM25, TF-IDF, Elasticsearch)
3. **Retrieve** top-K chunks that match the query keywords
4. **Generate** answer using LLM with retrieved chunks as context

### Strengths
- Simple to implement
- Fast retrieval
- Works well for exact keyword matches
- No embedding model needed

### Weaknesses
- **No semantic understanding** — "car" won't match "automobile"
- **Flat retrieval** — all chunks are independent, no relationships
- **Poor synthesis** — can't connect information across documents
- **Keyword mismatch** — user phrasing must match document phrasing

### Example
> **Query**: "How does OAuth work in Azure?"
>
> **BM25 retrieves**: Chunks containing the words "OAuth", "Azure"
>
> **Misses**: A chunk about "authentication flows" that doesn't mention "OAuth" by name

---

## 2. Vector RAG (Embedding-Based)

### How It Works

```
┌──────────┐     ┌──────────────┐     ┌─────────┐     ┌──────────┐
│  User    │────▶│  Embed       │────▶│  Top-K  │────▶│  LLM     │
│  Query   │     │  Query       │     │  Chunks │     │  Answer  │
└──────────┘     └──────┬───────┘     └─────────┘     └──────────┘
                        │
                 ┌──────▼───────┐
                 │  Vector      │
                 │  Similarity  │
                 │  Search      │
                 │  (cosine)    │
                 └──────┬───────┘
                        │
                 ┌──────▼───────┐
                 │  Vector DB   │
                 │  (embedded   │
                 │   chunks)    │
                 └──────────────┘
```

1. **Chunk** documents into text blocks
2. **Embed** each chunk into a high-dimensional vector (e.g., 3072-dim with text-embedding-3-large)
3. **Store** vectors in a vector database (Cosmos DB DiskANN, Pinecone, Weaviate, pgvector)
4. **At query time**: embed the user's question → find nearest vectors by cosine similarity → retrieve those chunks
5. **Generate** answer using LLM with semantically relevant chunks

### Strengths
- **Semantic understanding** — "car" matches "automobile"
- **Language-agnostic** — works across phrasings and languages
- **Better recall** — finds relevant content even without keyword overlap
- **Industry standard** — most production RAG systems use this approach

### Weaknesses
- **Still flat** — chunks are independent, no relationships between them
- **Lost context** — a chunk about "GraphRAG" doesn't know it's connected to "Cosmos DB"
- **No multi-hop reasoning** — can't answer "What tools does the technology that uses knowledge graphs depend on?"
- **Embedding quality dependency** — garbage embeddings = garbage retrieval
- **Chunk size dilemma** — too small = lost context, too large = noise

### Example
> **Query**: "How does OAuth work in Azure?"
>
> **Vector search finds**: Chunks about "authentication protocols", "Azure AD token flows", "OAuth 2.0 authorization" — even without exact keyword match
>
> **Still misses**: The relationship between OAuth → Azure AD B2C → User Flows → Custom Policies

### Common Vector Databases

| Database | Notes |
|----------|-------|
| Azure Cosmos DB (DiskANN) | Integrated vector index, no separate service |
| Pinecone | Managed, serverless |
| Weaviate | Open source, hybrid search |
| pgvector | PostgreSQL extension |
| Qdrant | High performance, Rust-based |
| ChromaDB | Lightweight, local development |

---

## 3. Graph RAG (Knowledge Graph-Based)

### How It Works

```
┌──────────┐     ┌──────────────┐     ┌─────────────────┐     ┌──────────┐
│  User    │────▶│  Search      │────▶│  Entities +     │────▶│  LLM     │
│  Query   │     │  Graph       │     │  Relationships  │     │  Answer  │
└──────────┘     └──────┬───────┘     │  + Neighbors    │     └──────────┘
                        │             │  + Paths         │
                 ┌──────▼───────┐     └─────────────────┘
                 │  Knowledge   │
                 │  Graph       │
                 │              │
                 │  ┌───┐ USES  │
                 │  │ A │──────▶│
                 │  └───┘  ┌───┐│
                 │         │ B ││
                 │    ┌───┐└───┘│
                 │    │ C │     │
                 │    └───┘     │
                 └──────────────┘
```

1. **Extract** entities and relationships from documents using LLM
2. **Build** a knowledge graph: entities as vertices, relationships as edges
3. **Store** in a graph database (Cosmos DB Gremlin, Neo4j, Neptune)
4. **At query time**: search entities by name → traverse relationships → gather connected context
5. **Generate** answer using LLM with structured graph context (entities + relationships + descriptions)

### Strengths
- **Relationship awareness** — knows that "ML is a subfield of AI"
- **Multi-hop reasoning** — can answer "What are the processes included in Artificial Intelligence?"
- **Structured knowledge** — entities have types, relationships have labels
- **Holistic answers** — synthesizes information from connected entities across multiple documents
- **Self-growing** — new knowledge can be added as entities/edges without re-embedding
- **Explainable** — can show exactly which entities and relationships contributed to the answer
- **Community detection** — can identify clusters of related concepts

### Weaknesses
- **Higher complexity** — requires entity extraction pipeline
- **LLM dependency for extraction** — quality depends on extraction LLM
- **No fuzzy matching** (without vector layer) — entity search is text-based
- **Graph construction cost** — initial setup is more expensive than chunking

### Example
> **Query**: "How does OAuth work in Azure?"
>
> **Graph RAG finds**:
> - Entity: `OAuth 2.0` (Protocol) — "An authorization framework..."
> - Edge: `Azure AD B2C` → IMPLEMENTS → `OAuth 2.0`
> - Edge: `OAuth 2.0` → PRODUCES → `Access Tokens`
> - Neighbor: `OpenID Connect` (extends OAuth 2.0)
> - 2-hop: `Azure AD B2C` → SUPPORTS → `User Flows` → CONFIGURES → `Token Lifetime`
>
> The LLM receives the full relationship context and generates a comprehensive, connected answer.

---

## Side-by-Side Comparison

| Aspect | Traditional RAG | Vector RAG | Graph RAG |
|--------|----------------|------------|-----------|
| **Search method** | Keyword (BM25) | Semantic (cosine similarity) | Entity + relationship traversal |
| **Data structure** | Flat text chunks | Embedded vectors | Knowledge graph (vertices + edges) |
| **Understands meaning?** | No | Yes | Yes + relationships |
| **Multi-hop reasoning?** | No | No | Yes |
| **Cross-document synthesis?** | Poor | Limited | Strong |
| **Explainability** | Low (which chunk matched) | Medium (similarity score) | High (entity → edge → entity path) |
| **Self-growing?** | Re-chunk + re-index | Re-embed + re-index | Add vertex + edge |
| **Setup complexity** | Low | Medium | Higher |
| **Best for** | FAQ, simple lookup | General Q&A, semantic search | Complex queries, connected knowledge |
| **Storage** | Elasticsearch, SQL | Vector DB (Pinecone, DiskANN) | Graph DB (Gremlin, Neo4j) |

---

## When to Use What?

```
                    Simple keyword lookup?
                    ┌─── Yes → Traditional RAG
                    │
    Does your       │    Need semantic understanding?
    use case ───────┤    ┌─── Yes, but no relationships → Vector RAG
    need...?        │    │
                    │    │    Need to understand connections
                    └────┤    between concepts?
                         └─── Yes → Graph RAG
```

| Use Case | Best RAG Type | Why |
|----------|--------------|-----|
| Customer support FAQ | Traditional / Vector | Simple lookup, exact answers |
| Legal document search | Vector | Semantic matching across legal language |
| Medical knowledge base | Graph | Drug interactions, symptom-disease relationships |
| Enterprise knowledge management | Graph | Cross-department information synthesis |
| Code documentation search | Vector | Semantic code/concept matching |
| Research paper analysis | Graph | Citation networks, concept relationships |
| Product recommendation | Graph | Product-feature-category relationships |

---

## How This Demo Uses Graph RAG

This project implements **Graph RAG with self-growth** using:

| Component | Technology | Role |
|-----------|-----------|------|
| Knowledge Graph | Azure Cosmos DB **Gremlin API** | Store entities and relationships as vertices/edges |
| Graph Queries | **MCP Server** (7 Gremlin tools) | Search, traverse, store via MCP protocol |
| LLM | Azure OpenAI **GPT-5.1** | Intent classification, entity extraction, answer generation |
| Web Research | **Tavily MCP** | Supplement graph with external knowledge |
| Self-Growth | `store_knowledge` agent | Automatically add new entities from research back to graph |
| Observability | **Langfuse** | Trace every agent decision and tool call |

### The Self-Growth Innovation

Unlike traditional RAG systems that require manual re-indexing, this Graph RAG system **learns from every conversation**:

```
Turn 1: "What is AI?"
  → Graph: empty for "AI"
  → Research: Tavily finds definition
  → Answer: delivered to user
  → Store: AI entity + ML relationship + Neural Networks → saved to Gremlin
  → Graph: now has AI knowledge

Turn 2: "What is AI?"
  → Graph: found! "Artificial Intelligence" entity with relationships
  → Answer: directly from graph, no research needed
  → Faster, cheaper, and the knowledge persists
```

### Gremlin Query Example

After the self-growth cycle, you can verify in Cosmos DB Data Explorer:

```groovy
-- See the AI entity and all its connections
g.V().has('name', TextP.containing('Artificial Intelligence'))
  .as('v').bothE().as('e').otherV().as('n')
  .select('v','e','n').by(valueMap(true))
```

---

## Key Takeaway

> **Traditional RAG** finds documents by keywords.
> **Vector RAG** finds documents by meaning.
> **Graph RAG** understands the relationships between concepts — and gets smarter every time you use it.

This demo shows Graph RAG in action: a knowledge graph that starts empty, learns from conversations, and answers future questions from its own growing intelligence.

---

*This project was developed in 1 day using GitHub Copilot as the AI pair programmer — from requirements to production-ready code, documentation, tests, Docker, and observability.*
