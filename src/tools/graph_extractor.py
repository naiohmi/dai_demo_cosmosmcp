"""LLM-powered entity & relationship extraction pipeline.

Uses LangChain's LLMGraphTransformer to extract structured triples from
text documents, then enriches with a second pass for cross-chunk inference.
"""

from __future__ import annotations

import json
from pathlib import Path

import structlog
from langchain_core.documents import Document
from langchain_experimental.graph_transformers import LLMGraphTransformer
from pydantic import BaseModel, Field

from src.utils.llm import get_llm

logger = structlog.get_logger(__name__)


class Entity(BaseModel):
    """Extracted entity."""
    id: str
    name: str
    entity_type: str
    description: str = ""
    properties: dict = Field(default_factory=dict)


class Relationship(BaseModel):
    """Extracted relationship."""
    source: str
    target: str
    relationship_type: str
    description: str = ""
    weight: float = 1.0


class ExtractionResult(BaseModel):
    """Result of entity/relationship extraction."""
    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    source_file: str = ""


async def extract_from_documents(
    input_dir: str = "graphrag_workspace/input",
    *,
    allowed_entity_types: list[str] | None = None,
    allowed_relationship_types: list[str] | None = None,
) -> ExtractionResult:
    """Extract entities and relationships from all text files in a directory.

    Uses LLMGraphTransformer (Pass 1) for per-chunk extraction, then
    a deepening pass (Pass 2) to infer multi-hop relationships.

    Args:
        input_dir: Directory containing .txt source files.
        allowed_entity_types: Entity types to extract.
        allowed_relationship_types: Relationship types to extract.

    Returns:
        ExtractionResult with all entities and relationships.
    """
    llm = get_llm(temperature=0.0)

    entity_types = allowed_entity_types or [
        "TECHNOLOGY", "CONCEPT", "PROTOCOL", "API", "SERVICE",
        "FEATURE", "ORGANIZATION", "PROCESS", "STANDARD",
    ]
    rel_types = allowed_relationship_types or [
        "USES", "DEPENDS_ON", "PART_OF", "IMPLEMENTS", "SUPPORTS",
        "AUTHENTICATES_WITH", "CONFIGURES", "INTEGRATES_WITH",
        "PRODUCES", "CONSUMES", "EXTENDS", "ALTERNATIVE_TO",
    ]

    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=entity_types,
        allowed_relationships=rel_types,
        node_properties=["description"],
    )

    # Load documents
    input_path = Path(input_dir)
    documents: list[Document] = []
    for txt_file in sorted(input_path.glob("*.txt")):
        text = txt_file.read_text(encoding="utf-8")
        # Chunk into ~1200 char segments with 100 char overlap
        chunks = _chunk_text(text, chunk_size=1200, overlap=100)
        for i, chunk in enumerate(chunks):
            documents.append(Document(
                page_content=chunk,
                metadata={"source": txt_file.name, "chunk_index": i},
            ))

    logger.info("extraction.loaded", doc_count=len(documents))

    # Pass 1: Per-chunk extraction via LLMGraphTransformer
    graph_documents = await transformer.aconvert_to_graph_documents(documents)

    all_entities: dict[str, Entity] = {}
    all_relationships: list[Relationship] = []

    for gdoc in graph_documents:
        for node in gdoc.nodes:
            eid = _make_entity_id(node.id, node.type)
            if eid not in all_entities:
                all_entities[eid] = Entity(
                    id=eid,
                    name=node.id,
                    entity_type=node.type,
                    description=node.properties.get("description", ""),
                    properties=node.properties,
                )
            elif node.properties.get("description"):
                # Merge descriptions
                existing = all_entities[eid]
                if node.properties["description"] not in existing.description:
                    existing.description += " " + node.properties["description"]

        for edge in gdoc.relationships:
            src_id = _make_entity_id(edge.source.id, edge.source.type)
            tgt_id = _make_entity_id(edge.target.id, edge.target.type)
            all_relationships.append(Relationship(
                source=src_id,
                target=tgt_id,
                relationship_type=edge.type,
                description=getattr(edge, "properties", {}).get("description", ""),
                weight=1.0,
            ))

    logger.info(
        "extraction.pass1_complete",
        entities=len(all_entities),
        relationships=len(all_relationships),
    )

    # Pass 2: Deepening — infer 2-hop relationships
    inferred = await _deepen_relationships(
        list(all_entities.values()),
        all_relationships,
        llm=llm,
        max_depth=2,
    )
    all_relationships.extend(inferred)

    logger.info(
        "extraction.pass2_complete",
        inferred_relationships=len(inferred),
        total_relationships=len(all_relationships),
    )

    return ExtractionResult(
        entities=list(all_entities.values()),
        relationships=all_relationships,
    )


async def _deepen_relationships(
    entities: list[Entity],
    relationships: list[Relationship],
    *,
    llm,
    max_depth: int = 2,
) -> list[Relationship]:
    """Infer multi-hop relationships by checking 2-hop paths.

    For each A→B→C path, asks the LLM if A and C have a direct relationship.

    Args:
        entities: All extracted entities.
        relationships: Existing 1-hop relationships.
        llm: LLM instance.
        max_depth: How deep to look (2 = check 2-hop paths).

    Returns:
        List of newly inferred relationships.
    """
    # Build adjacency map
    entity_map = {e.id: e for e in entities}
    adj: dict[str, list[str]] = {}
    for r in relationships:
        adj.setdefault(r.source, []).append(r.target)

    # Find 2-hop paths: A→B→C where A≠C
    two_hop_paths: list[tuple[str, str, str]] = []
    for a, bs in adj.items():
        for b in bs:
            for c in adj.get(b, []):
                if c != a and (a, b, c) not in two_hop_paths:
                    two_hop_paths.append((a, b, c))

    if not two_hop_paths:
        return []

    logger.info("extraction.deepening", paths_to_check=len(two_hop_paths))

    # Check paths in batches
    inferred: list[Relationship] = []
    existing_pairs = {(r.source, r.target) for r in relationships}

    # Limit to avoid excessive LLM calls
    paths_to_check = two_hop_paths[:50]

    for a_id, b_id, c_id in paths_to_check:
        if (a_id, c_id) in existing_pairs:
            continue  # Direct relationship already exists

        a = entity_map.get(a_id)
        c = entity_map.get(c_id)
        b = entity_map.get(b_id)
        if not all([a, b, c]):
            continue

        try:
            response = await llm.ainvoke([
                {
                    "role": "system",
                    "content": (
                        "You determine if two entities have a direct relationship. "
                        "Respond with JSON: {\"has_relationship\": true/false, "
                        "\"type\": \"RELATIONSHIP_TYPE\", \"description\": \"...\"} "
                        "Only say true if you can identify a meaningful, direct relationship."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Entity A: {a.name} ({a.entity_type}) - {a.description}\n"
                        f"Connected via: {b.name} ({b.entity_type})\n"
                        f"Entity C: {c.name} ({c.entity_type}) - {c.description}\n\n"
                        f"Is there a direct relationship between '{a.name}' and '{c.name}'?"
                    ),
                },
            ])

            result = json.loads(response.content)
            if result.get("has_relationship"):
                inferred.append(Relationship(
                    source=a_id,
                    target=c_id,
                    relationship_type=result.get("type", "INFERRED"),
                    description=result.get("description", ""),
                    weight=0.7,  # Lower weight for inferred relationships
                ))
                existing_pairs.add((a_id, c_id))

        except (json.JSONDecodeError, Exception) as exc:
            logger.debug("extraction.deepen_error", a=a_id, c=c_id, error=str(exc))
            continue

    return inferred


def _chunk_text(text: str, chunk_size: int = 1200, overlap: int = 100) -> list[str]:
    """Split text into chunks with overlap."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start = end - overlap
    return chunks


def _make_entity_id(name: str, entity_type: str) -> str:
    """Create a deterministic entity ID from name and type.

    Cosmos DB IDs cannot contain: / \\ # ? or control characters.
    """
    import re
    clean_name = name.lower().replace(" ", "_").replace(".", "_")
    clean_name = re.sub(r'[/\\#?\x00-\x1f]', '', clean_name)
    clean_name = re.sub(r'[^a-z0-9_-]', '_', clean_name)
    clean_name = re.sub(r'_+', '_', clean_name).strip('_')
    clean_type = entity_type.lower()
    return f"entity_{clean_type}_{clean_name}"
