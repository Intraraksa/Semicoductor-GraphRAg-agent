# GraphRAG: From Foundations to Production
### A Practitioner's Curriculum for Financial & Legal Document Intelligence
**Stack:** LangChain · LangGraph · Neo4j · Python 3.11+  
**Dataset:** SEC 10-K Filings + Financial News Corpus  
**Assumed baseline:** Python async, LangChain basics, vector RAG experience

---

## Curriculum Map

```
MODULE 0 ──► Mental Model: Why Graph Changes Everything
MODULE 1 ──► Neo4j & Cypher for RAG Engineers
MODULE 2 ──► Entity Extraction & Knowledge Graph Construction
MODULE 3 ──► Basic GraphRAG with LangChain
MODULE 4 ──► Hybrid Vector + Graph Retrieval
MODULE 5 ──► LangGraph-Orchestrated GraphRAG Agents
MODULE 6 ──► Multi-hop Reasoning & Temporal Graphs
MODULE 7 ──► Production Architecture & Observability
MODULE 8 ──► Advanced: Community Detection + Microsoft GraphRAG Pattern
```

---

## MODULE 0 — Mental Model: Why Graph Changes Everything

### The Core Limitation of Vector RAG

Vector RAG answers: *"What chunks are semantically similar to this query?"*

This breaks on **relational questions**:
- "Which companies that Apple supplies also compete with Tesla?"  
- "What risk factors did Company X share with its bankrupt peer in 2019 before the filing?"
- "Trace the ownership chain from this hedge fund to this CEO's former employer."

These require **traversal**, not similarity. The answer doesn't live in any single chunk — it lives in the *connections between chunks*.

### The Knowledge Graph Shift

```
Vector RAG Mental Model:
  query → embedding → cosine similarity → top-k chunks → LLM

GraphRAG Mental Model:
  query → entity recognition → graph traversal → subgraph → LLM
                             ↕ (hybrid)
                         vector similarity for chunk context
```

### When to Use What

| Query Type | Vector RAG | GraphRAG | Hybrid |
|---|---|---|---|
| "Summarize Apple's Q3 results" | ✅ | | |
| "Who are Apple's top 5 suppliers?" | | ✅ | |
| "What risks do Apple and its suppliers share?" | | | ✅ |
| "How did Apple's supplier network change post-COVID?" | | ✅ (temporal) | |
| "Explain semiconductor supply chains" | ✅ | | |

### The Financial Use Case Architecture

For this curriculum, we'll build an **SEC Filing Intelligence System** — a system that answers complex questions about public companies using:

- **Nodes:** `Company`, `Person`, `RiskFactor`, `Subsidiary`, `Competitor`, `Product`, `Geography`
- **Relationships:** `SUPPLIES`, `COMPETES_WITH`, `SUBSIDIARY_OF`, `FILED_BY`, `MENTIONS_RISK`, `EMPLOYED_AT`, `OPERATES_IN`
- **Grounding:** Original 10-K text chunks linked to graph nodes via `SOURCED_FROM` edges

**Sample questions this system will answer by Module 7:**
1. "What supply chain risks did companies with >$50B revenue mention in 2022 that weren't mentioned in 2021?"
2. "Find all companies in Apple's supply chain that also appear in Samsung's 10-K risk factors."
3. "Which executives moved between companies that share competitor relationships?"

---

## MODULE 1 — Neo4j & Cypher for RAG Engineers

### 1.1 Environment Setup

```bash
# Docker Compose for local dev
# docker-compose.yml
services:
  neo4j:
    image: neo4j:5.15-community
    ports:
      - "7474:7474"   # Browser UI
      - "7687:7687"   # Bolt protocol
    environment:
      NEO4J_AUTH: neo4j/password123
      NEO4J_PLUGINS: '["apoc", "graph-data-science"]'
      NEO4J_dbms_memory_heap_max__size: 2G
    volumes:
      - neo4j_data:/data
      - neo4j_logs:/logs
```

```bash
pip install neo4j langchain-neo4j langchain-anthropic langchain-community \
            langgraph python-dotenv sec-edgar-api sentence-transformers
```

### 1.2 Cypher Fundamentals for GraphRAG

Understanding these 6 patterns covers ~90% of GraphRAG query needs:

#### Pattern 1: Node Lookup
```cypher
-- Find company by name
MATCH (c:Company {name: "Apple Inc."})
RETURN c.name, c.ticker, c.industry, c.revenue
```

#### Pattern 2: Relationship Traversal (1-hop)
```cypher
-- What companies does Apple supply to?
MATCH (apple:Company {ticker: "AAPL"})-[:SUPPLIES]->(customer:Company)
RETURN customer.name, customer.ticker
ORDER BY customer.revenue DESC
```

#### Pattern 3: Multi-hop Traversal (the GraphRAG killer feature)
```cypher
-- Find all companies 2 hops from Apple in supply chain
MATCH (apple:Company {ticker: "AAPL"})-[:SUPPLIES*1..2]->(downstream:Company)
RETURN DISTINCT downstream.name, downstream.ticker

-- Variable-length paths (careful with large graphs - add LIMIT)
MATCH path = (apple:Company {ticker: "AAPL"})-[:SUPPLIES*]->(end:Company)
WHERE NOT (end)-[:SUPPLIES]->()
RETURN path LIMIT 10
```

#### Pattern 4: Common Neighbors (overlap detection)
```cypher
-- Risk factors shared between Apple and Samsung
MATCH (apple:Company {ticker: "AAPL"})-[:MENTIONS_RISK]->(risk:RiskFactor)
MATCH (samsung:Company {ticker: "005930.KS"})-[:MENTIONS_RISK]->(risk)
RETURN risk.category, risk.description, risk.severity
ORDER BY risk.severity DESC
```

#### Pattern 5: Aggregation for Context Building
```cypher
-- Top risk factors by how many companies mention them
MATCH (c:Company)-[:MENTIONS_RISK]->(r:RiskFactor)
WITH r, COUNT(c) AS mention_count, COLLECT(c.name)[..5] AS example_companies
WHERE mention_count > 3
RETURN r.category, r.description, mention_count, example_companies
ORDER BY mention_count DESC
LIMIT 20
```

#### Pattern 6: Temporal Queries
```cypher
-- Risk factors that appeared in 2022 but NOT in 2021 filings
MATCH (c:Company)-[:MENTIONS_RISK {year: 2022}]->(r:RiskFactor)
WHERE NOT EXISTS {
  MATCH (c)-[:MENTIONS_RISK {year: 2021}]->(r)
}
RETURN c.name, r.category, r.description
```

### 1.3 Schema Design Principles for RAG

**Golden rule:** Design your schema around the *questions you need to answer*, not the *structure of your source documents*.

```python
# BAD schema (document-centric)
# Nodes: Document, Section, Paragraph
# Relationships: HAS_SECTION, HAS_PARAGRAPH

# GOOD schema (question-centric)
# Nodes: Company, Person, RiskFactor, Product, Geography
# Relationships: COMPETES_WITH, SUPPLIES, MENTIONS_RISK, EMPLOYED_AT
# With Document/Chunk nodes LINKED to entities for grounding

SCHEMA_DESIGN = """
// Core business entities
(:Company {name, ticker, industry, revenue, employees, fiscal_year})
(:Person {name, title, company_history})
(:RiskFactor {category, description, severity, year_first_mentioned})
(:Product {name, category, revenue_contribution})
(:Geography {name, type})  // country, region, city

// Source grounding nodes (critical for RAG citation)
(:Filing {cik, year, type})       // 10-K, 10-Q
(:Chunk {text, embedding, page, section})

// Relationships
(Company)-[:COMPETES_WITH {since_year, basis}]->(Company)
(Company)-[:SUPPLIES {product, revenue_pct}]->(Company)
(Company)-[:SUBSIDIARY_OF]->(Company)
(Person)-[:EMPLOYED_AT {role, start_year, end_year}]->(Company)
(Company)-[:MENTIONS_RISK {year, frequency, severity}]->(RiskFactor)
(Company)-[:FILED]->(Filing)
(Filing)-[:CONTAINS]->(Chunk)
(Chunk)-[:MENTIONS_ENTITY]->(Company|Person|RiskFactor)  // grounding
"""
```

**Key design insight for RAG:** Always maintain the `Chunk → Entity` link. This lets you retrieve:
1. Graph context (entity relationships)
2. Exact source text (for citation and grounding the LLM)

### 1.4 LangChain Neo4j Integration

```python
from langchain_community.graphs import Neo4jGraph
from langchain_neo4j import Neo4jVector
from langchain_anthropic import ChatAnthropic
import os

# Graph connection (schema-aware)
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    username=os.getenv("NEO4J_USER", "neo4j"),
    password=os.getenv("NEO4J_PASSWORD", "password123"),
    enhanced_schema=True  # Extracts property types, indexes, constraints
)

# Print schema — paste this into your prompts
print(graph.schema)

# Direct Cypher execution
results = graph.query("""
    MATCH (c:Company)-[:MENTIONS_RISK]->(r:RiskFactor)
    WHERE c.ticker = $ticker
    RETURN r.category, r.description
    LIMIT 10
""", params={"ticker": "AAPL"})

print(results)
```

---

## MODULE 2 — Entity Extraction & Knowledge Graph Construction

### 2.1 Dataset: SEC EDGAR 10-K Filings

```python
import requests
import json
from pathlib import Path

class SECEdgarLoader:
    """
    Load 10-K filings from SEC EDGAR for our financial knowledge graph.
    Free, real data. Use this for all exercises.
    """
    BASE_URL = "https://data.sec.gov/api/xbrl/companyfacts"
    SUBMISSIONS_URL = "https://data.sec.gov/submissions"

    # Sample CIKs for our curriculum
    COMPANIES = {
        "AAPL": "0000320193",   # Apple
        "MSFT": "0000789019",   # Microsoft
        "NVDA": "0001045810",   # Nvidia
        "TSM":  "0001046179",   # TSMC
        "QCOM": "0000804328",   # Qualcomm
        "INTC": "0000050863",   # Intel
        "AMD":  "0000002488",   # AMD
        "AMZN": "0001018724",   # Amazon
    }

    def __init__(self):
        self.headers = {
            "User-Agent": "GraphRAG-Curriculum researcher@example.com"
        }

    def get_filing_text(self, cik: str, filing_type: str = "10-K") -> list[dict]:
        """Fetch recent 10-K filing text sections."""
        url = f"{self.SUBMISSIONS_URL}/CIK{cik.zfill(10)}.json"
        resp = requests.get(url, headers=self.headers)
        data = resp.json()

        filings = data["filings"]["recent"]
        results = []

        for i, form in enumerate(filings["form"]):
            if form == filing_type:
                results.append({
                    "cik": cik,
                    "accession": filings["accessionNumber"][i],
                    "date": filings["filingDate"][i],
                    "primary_doc": filings["primaryDocument"][i],
                })
                if len(results) >= 3:  # Last 3 years
                    break

        return results

    def load_sample_texts(self) -> list[dict]:
        """
        For the curriculum, we'll use curated excerpts from real 10-K filings.
        These are the 'Risk Factors' and 'Competition' sections.
        """
        # In practice, fetch with requests — here's the pattern:
        sample_texts = [
            {
                "company": "Apple Inc.",
                "ticker": "AAPL",
                "year": 2023,
                "section": "Risk Factors",
                "text": """
                    We face intense competition across all our markets. The markets for our products
                    and services are highly competitive and characterized by aggressive price cutting,
                    with resulting downward pressure on gross margins, frequent introduction of new
                    products, short product life cycles, and continual improvement in product price
                    and performance characteristics. Our competitors include Samsung Electronics,
                    Google, Microsoft, and many others. Our primary supplier for advanced
                    semiconductors is Taiwan Semiconductor Manufacturing Company (TSMC).
                    Supply chain disruptions could materially affect our ability to manufacture
                    and deliver products. We depend on component and product manufacturing and
                    logistical services provided by third parties, many of which are located outside
                    of the U.S., particularly in Asia.
                """
            },
            {
                "company": "Nvidia Corporation",
                "ticker": "NVDA",
                "year": 2023,
                "section": "Risk Factors",
                "text": """
                    We depend on TSMC to manufacture substantially all of our products. Our GPUs
                    compete with Intel's integrated graphics solutions and AMD's discrete GPUs.
                    Microsoft, Amazon, and Google are both our largest customers and increasingly
                    develop their own competing AI accelerator chips. Export restrictions on
                    advanced semiconductors to China represent a material risk to our data center
                    revenue. Our supply chain concentration in Taiwan creates geopolitical risk
                    that could disrupt production.
                """
            },
        ]
        return sample_texts
```

### 2.2 LLM-Based Entity Extraction Pipeline

The heart of GraphRAG construction: converting unstructured text into structured graph data.

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
import json

# --- Output Schema ---

class Entity(BaseModel):
    name: str
    type: str  # Company | Person | RiskFactor | Product | Geography
    properties: dict = {}

class Relationship(BaseModel):
    source: str       # entity name
    source_type: str
    target: str
    target_type: str
    type: str         # COMPETES_WITH | SUPPLIES | MENTIONS_RISK | etc.
    properties: dict = {}

class ExtractionResult(BaseModel):
    entities: list[Entity]
    relationships: list[Relationship]

# --- Extraction Prompt ---

EXTRACTION_PROMPT = """You are a financial knowledge graph extraction system.

Extract all entities and relationships from the text below.

ENTITY TYPES:
- Company: Any named corporation, company, or business entity
- Person: Named individuals (executives, board members)
- RiskFactor: Specific business/operational risks mentioned
- Product: Named products, services, or product categories
- Geography: Countries, regions, cities mentioned as operational locations

RELATIONSHIP TYPES:
- COMPETES_WITH: Direct competition relationship
- SUPPLIES: Supplier → Customer direction (A supplies B means A SUPPLIES B)
- SUBSIDIARY_OF: Subsidiary → Parent direction
- MENTIONS_RISK: Company → RiskFactor (company mentions this risk)
- EMPLOYED_AT: Person → Company
- OPERATES_IN: Company → Geography
- DEPENDS_ON: Company → Company (non-supply dependency)

RULES:
1. Only extract explicitly stated relationships, never infer
2. Normalize company names (use official names, not pronouns)
3. For RiskFactor entities, use a SHORT category name (e.g., "Supply Chain Concentration", "Geopolitical Risk")
4. Include year in relationship properties when mentioned

TEXT CONTEXT:
Company: {company}
Ticker: {ticker}  
Year: {year}
Section: {section}

TEXT:
{text}

Respond ONLY with valid JSON matching this schema:
{{
  "entities": [
    {{"name": "string", "type": "Company|Person|RiskFactor|Product|Geography", "properties": {{}}}}
  ],
  "relationships": [
    {{"source": "string", "source_type": "string", "target": "string", "target_type": "string", 
      "type": "string", "properties": {{}}}}
  ]
}}
"""

class EntityExtractor:
    def __init__(self, model: str = "claude-sonnet-4-5"):
        self.llm = ChatAnthropic(model=model, temperature=0)
        self.prompt = ChatPromptTemplate.from_template(EXTRACTION_PROMPT)
        self.parser = JsonOutputParser()
        self.chain = self.prompt | self.llm | self.parser

    async def extract(self, doc: dict) -> ExtractionResult:
        """Extract entities and relationships from a filing text section."""
        raw = await self.chain.ainvoke({
            "company": doc["company"],
            "ticker": doc["ticker"],
            "year": doc["year"],
            "section": doc["section"],
            "text": doc["text"]
        })

        # Validate with Pydantic
        return ExtractionResult(
            entities=[Entity(**e) for e in raw.get("entities", [])],
            relationships=[Relationship(**r) for r in raw.get("relationships", [])]
        )

    async def extract_batch(self, docs: list[dict]) -> list[ExtractionResult]:
        """Process multiple documents concurrently."""
        import asyncio
        tasks = [self.extract(doc) for doc in docs]
        return await asyncio.gather(*tasks)
```

### 2.3 Graph Ingestion

```python
from neo4j import AsyncGraphDatabase
from typing import Optional

class GraphIngester:
    """
    Ingests extracted entities and relationships into Neo4j.
    Uses MERGE to avoid duplicates — idempotent by design.
    """

    def __init__(self, uri: str, user: str, password: str):
        self.driver = AsyncGraphDatabase.driver(uri, auth=(user, password))

    async def setup_constraints(self):
        """Create uniqueness constraints for performance and data integrity."""
        constraints = [
            "CREATE CONSTRAINT company_ticker IF NOT EXISTS FOR (c:Company) REQUIRE c.ticker IS UNIQUE",
            "CREATE CONSTRAINT company_name IF NOT EXISTS FOR (c:Company) REQUIRE c.name IS UNIQUE",
            "CREATE CONSTRAINT risk_factor IF NOT EXISTS FOR (r:RiskFactor) REQUIRE r.category IS UNIQUE",
            "CREATE INDEX company_industry IF NOT EXISTS FOR (c:Company) ON (c.industry)",
        ]
        async with self.driver.session() as session:
            for constraint in constraints:
                await session.run(constraint)

    async def ingest_extraction(
        self,
        result: ExtractionResult,
        source_doc: dict
    ):
        """Ingest one extraction result into Neo4j."""
        async with self.driver.session() as session:
            async with session.begin_transaction() as tx:
                # Ingest entities
                for entity in result.entities:
                    await self._merge_entity(tx, entity, source_doc)

                # Ingest relationships
                for rel in result.relationships:
                    await self._merge_relationship(tx, rel, source_doc)

    async def _merge_entity(self, tx, entity: Entity, source: dict):
        """MERGE entity node — creates if not exists, updates if exists."""
        query = f"""
        MERGE (e:{entity.type} {{name: $name}})
        SET e += $properties
        SET e.last_seen_year = $year
        """
        # Add ticker for companies
        props = dict(entity.properties)
        if entity.type == "Company" and "ticker" not in props:
            props["ticker"] = source.get("ticker", "")

        await tx.run(query, name=entity.name, properties=props, year=source["year"])

    async def _merge_relationship(self, tx, rel: Relationship, source: dict):
        """MERGE relationship — avoids duplicates while allowing property updates."""
        query = f"""
        MATCH (source:{rel.source_type} {{name: $source_name}})
        MATCH (target:{rel.target_type} {{name: $target_name}})
        MERGE (source)-[r:{rel.type}]->(target)
        SET r += $properties
        SET r.year = $year
        SET r.source_filing = $filing_type
        """
        await tx.run(
            query,
            source_name=rel.source,
            target_name=rel.target,
            properties=rel.properties,
            year=source["year"],
            filing_type=source["section"]
        )

    async def ingest_chunk_with_grounding(
        self,
        chunk_text: str,
        embedding: list[float],
        entities: list[str],
        filing_id: str
    ):
        """
        Store text chunk AND link it to the entities it mentions.
        This is the critical 'grounding' step for citation in RAG.
        """
        async with self.driver.session() as session:
            # Create chunk node with embedding
            result = await session.run("""
                CREATE (chunk:Chunk {
                    text: $text,
                    embedding: $embedding,
                    filing_id: $filing_id,
                    created_at: datetime()
                })
                RETURN elementId(chunk) AS chunk_id
            """, text=chunk_text, embedding=embedding, filing_id=filing_id)
            chunk_id = (await result.single())["chunk_id"]

            # Link chunk to entities it mentions
            for entity_name in entities:
                await session.run("""
                    MATCH (chunk:Chunk) WHERE elementId(chunk) = $chunk_id
                    MATCH (entity {name: $entity_name})
                    MERGE (chunk)-[:MENTIONS_ENTITY]->(entity)
                """, chunk_id=chunk_id, entity_name=entity_name)
```

---

## MODULE 3 — Basic GraphRAG with LangChain

### 3.1 Text-to-Cypher: Natural Language → Graph Query

The simplest GraphRAG pattern: let an LLM translate a natural language question into a Cypher query, execute it, and use the result as context.

```python
from langchain_community.graphs import Neo4jGraph
from langchain.chains import GraphCypherQAChain
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate

CYPHER_GENERATION_TEMPLATE = """You are an expert in converting natural language questions 
about financial filings into Cypher queries for Neo4j.

SCHEMA:
{schema}

IMPORTANT RULES:
1. Only use node labels and relationship types from the schema
2. Always add LIMIT 25 unless the question requires all results
3. Use CASE-INSENSITIVE matching: WHERE toLower(c.name) CONTAINS toLower($name)
4. For year-based queries, use relationship properties: (c)-[:MENTIONS_RISK {{year: 2022}}]->(r)
5. Never use DELETE, CREATE, or MERGE — read-only queries only

EXAMPLES:
Question: Who are Apple's main competitors?
Cypher: MATCH (apple:Company {{ticker: "AAPL"}})-[:COMPETES_WITH]-(competitor:Company)
        RETURN competitor.name, competitor.ticker LIMIT 10

Question: What supply chain risks did semiconductor companies mention in 2023?
Cypher: MATCH (c:Company)-[:MENTIONS_RISK {{year: 2023}}]->(r:RiskFactor)
        WHERE r.category CONTAINS "Supply"
        RETURN c.name, r.category, r.description LIMIT 20

Question: {question}
Cypher:"""

CYPHER_GENERATION_PROMPT = PromptTemplate(
    input_variables=["schema", "question"],
    template=CYPHER_GENERATION_TEMPLATE
)

def create_graphrag_chain(graph: Neo4jGraph, llm: ChatAnthropic):
    """Create a Text-to-Cypher GraphRAG chain."""
    return GraphCypherQAChain.from_llm(
        llm=llm,
        graph=graph,
        verbose=True,
        validate_cypher=True,           # Syntax-check before execution
        cypher_prompt=CYPHER_GENERATION_PROMPT,
        return_intermediate_steps=True, # Returns the generated Cypher
        top_k=10,
        allow_dangerous_requests=True   # Required flag in newer LangChain versions
    )

# Usage
graph = Neo4jGraph(url="bolt://localhost:7687", username="neo4j", password="password123")
llm = ChatAnthropic(model="claude-sonnet-4-5", temperature=0)
chain = create_graphrag_chain(graph, llm)

result = chain.invoke({"query": "What companies compete with Nvidia in the GPU market?"})
print(result["result"])
print("\nGenerated Cypher:")
print(result["intermediate_steps"][0]["query"])
```

### 3.2 Direct Cypher Retrieval with Context Building

Sometimes you want fine-grained control over the Cypher rather than auto-generation:

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

class DirectCypherRetriever:
    """
    Execute pre-defined Cypher queries and format results as LLM context.
    Use when you know the query structure but not the parameters.
    """

    QUERY_TEMPLATES = {
        "company_competitors": """
            MATCH (c:Company {ticker: $ticker})-[:COMPETES_WITH]-(competitor:Company)
            RETURN competitor.name AS name, competitor.industry AS industry,
                   competitor.revenue AS revenue
            ORDER BY competitor.revenue DESC LIMIT 10
        """,
        "supply_chain": """
            MATCH (c:Company {ticker: $ticker})-[:SUPPLIES*1..2]-(partner:Company)
            WITH DISTINCT partner,
                 CASE WHEN (c)-[:SUPPLIES]->(partner) THEN 'customer'
                      ELSE 'supplier' END AS role
            RETURN partner.name, role, partner.ticker LIMIT 20
        """,
        "shared_risks": """
            MATCH (a:Company {ticker: $ticker_a})-[:MENTIONS_RISK]->(r:RiskFactor)
            MATCH (b:Company {ticker: $ticker_b})-[:MENTIONS_RISK]->(r)
            WITH r, count(*) AS mentions
            RETURN r.category AS risk_category, r.description AS description,
                   mentions ORDER BY mentions DESC LIMIT 15
        """,
        "executive_history": """
            MATCH (p:Person)-[e:EMPLOYED_AT]->(c:Company)
            WHERE c.ticker = $ticker
            RETURN p.name, e.role, e.start_year, e.end_year
            ORDER BY e.start_year DESC LIMIT 20
        """
    }

    def __init__(self, graph: Neo4jGraph):
        self.graph = graph

    def retrieve(self, query_name: str, params: dict) -> str:
        """Execute a named query and format results as text context."""
        cypher = self.QUERY_TEMPLATES[query_name]
        results = self.graph.query(cypher, params=params)

        if not results:
            return f"No results found for {query_name} with params {params}"

        # Format as readable context for LLM
        lines = [f"Results for {query_name}:"]
        for row in results:
            lines.append("  " + " | ".join(f"{k}: {v}" for k, v in row.items()))
        return "\n".join(lines)
```

---

## MODULE 4 — Hybrid Vector + Graph Retrieval

### 4.1 Neo4j Vector Index Setup

```python
from langchain_neo4j import Neo4jVector
from langchain_anthropic import ChatAnthropic
from langchain_community.embeddings import HuggingFaceEmbeddings
import os

# Use a financial-domain embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2",
    # For production: "yiyanghkust/finbert-tone" or OpenAI embeddings
)

def setup_neo4j_vector_index(graph_uri: str, user: str, pwd: str):
    """
    Create a vector index on Chunk nodes in Neo4j.
    This enables semantic search WITHIN the graph database.
    """
    vector_store = Neo4jVector.from_existing_graph(
        embedding=embeddings,
        url=graph_uri,
        username=user,
        password=pwd,
        index_name="chunk_embeddings",
        node_label="Chunk",
        text_node_properties=["text"],
        embedding_node_property="embedding",
    )
    return vector_store
```

### 4.2 The Hybrid Retriever

The key insight: **start with vectors to find relevant chunks, then expand via graph to find related entities and their chunks.**

```python
from langchain_community.graphs import Neo4jGraph
from langchain_neo4j import Neo4jVector
from langchain_core.documents import Document
from dataclasses import dataclass

@dataclass
class HybridContext:
    vector_chunks: list[str]      # Semantically similar text
    graph_entities: list[dict]    # Directly queried entity data
    graph_chunks: list[str]       # Text chunks linked to graph entities
    entity_names: list[str]       # Entities found in the query

class HybridGraphRetriever:
    """
    Two-stage retrieval:
    Stage 1: Vector search → find semantically relevant chunks
    Stage 2: Entity extraction from query → graph traversal → expand context

    This captures both semantic similarity AND structural relationships.
    """

    def __init__(
        self,
        vector_store: Neo4jVector,
        graph: Neo4jGraph,
        llm: ChatAnthropic,
        top_k: int = 5
    ):
        self.vector_store = vector_store
        self.graph = graph
        self.llm = llm
        self.top_k = top_k

    async def retrieve(self, query: str) -> HybridContext:
        """Full hybrid retrieval."""
        # Stage 1: Vector retrieval
        vector_docs = await self.vector_store.asimilarity_search(query, k=self.top_k)
        vector_chunks = [doc.page_content for doc in vector_docs]

        # Stage 2: Extract entities from query
        entity_names = await self._extract_query_entities(query)

        # Stage 3: Graph traversal from found entities
        graph_entities = []
        graph_chunks = []

        for entity_name in entity_names:
            # Get entity context (relationships)
            entity_data = self._get_entity_context(entity_name)
            graph_entities.extend(entity_data)

            # Get text chunks that mention this entity
            linked_chunks = self._get_entity_chunks(entity_name)
            graph_chunks.extend(linked_chunks)

        return HybridContext(
            vector_chunks=vector_chunks,
            graph_entities=graph_entities,
            graph_chunks=list(set(graph_chunks)),  # Deduplicate
            entity_names=entity_names
        )

    async def _extract_query_entities(self, query: str) -> list[str]:
        """Use LLM to extract company names and entities from the query."""
        from langchain_core.prompts import ChatPromptTemplate

        prompt = ChatPromptTemplate.from_template("""
        Extract the names of any companies, people, or specific financial entities 
        mentioned in this query. Return ONLY a JSON array of name strings.
        
        Query: {query}
        
        JSON array:
        """)
        chain = prompt | self.llm
        result = await chain.ainvoke({"query": query})

        try:
            import json
            entities = json.loads(result.content.strip())
            return entities if isinstance(entities, list) else []
        except:
            return []

    def _get_entity_context(self, entity_name: str) -> list[dict]:
        """Get 1-2 hop graph context for an entity."""
        return self.graph.query("""
            MATCH (e {name: $name})
            OPTIONAL MATCH (e)-[r1]-(neighbor1)
            OPTIONAL MATCH (neighbor1)-[r2]-(neighbor2)
            WHERE neighbor2 <> e
            RETURN e.name AS entity,
                   type(r1) AS rel_type,
                   neighbor1.name AS neighbor,
                   labels(neighbor1)[0] AS neighbor_type,
                   type(r2) AS rel2_type,
                   neighbor2.name AS neighbor2
            LIMIT 20
        """, params={"name": entity_name})

    def _get_entity_chunks(self, entity_name: str) -> list[str]:
        """Get text chunks that mention this entity (grounding)."""
        results = self.graph.query("""
            MATCH (chunk:Chunk)-[:MENTIONS_ENTITY]->(e {name: $name})
            RETURN chunk.text AS text
            ORDER BY chunk.created_at DESC
            LIMIT 5
        """, params={"name": entity_name})
        return [r["text"] for r in results]

    def format_context(self, ctx: HybridContext) -> str:
        """Format hybrid context for LLM consumption."""
        sections = []

        if ctx.graph_entities:
            sections.append("=== GRAPH RELATIONSHIPS ===")
            for item in ctx.graph_entities[:15]:
                parts = [f"- {item.get('entity', '')}"]
                if item.get('rel_type') and item.get('neighbor'):
                    parts.append(f"  --[{item['rel_type']}]-->  {item['neighbor']} ({item.get('neighbor_type', '')})")
                if item.get('rel2_type') and item.get('neighbor2'):
                    parts.append(f"      --[{item['rel2_type']}]-->  {item['neighbor2']}")
                sections.append("\n".join(parts))

        if ctx.vector_chunks:
            sections.append("\n=== RELEVANT TEXT (Semantic Search) ===")
            for i, chunk in enumerate(ctx.vector_chunks, 1):
                sections.append(f"[{i}] {chunk[:500]}...")

        if ctx.graph_chunks:
            sections.append("\n=== ENTITY-LINKED SOURCE TEXT ===")
            for i, chunk in enumerate(ctx.graph_chunks, 1):
                sections.append(f"[{i}] {chunk[:500]}...")

        return "\n".join(sections)
```

### 4.3 Hybrid RAG Chain

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

HYBRID_RAG_PROMPT = """You are a financial analyst with access to a knowledge graph 
of SEC filings and company relationships.

Answer the question using the context below. The context includes:
1. Graph relationships (structured data from the knowledge graph)
2. Relevant text chunks (from semantic search over filing documents)
3. Entity-linked source text (text directly mentioning the companies in the question)

When citing facts, note whether they come from graph relationships or source text.
If you cannot answer from the context, say so explicitly.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

async def hybrid_rag_answer(
    question: str,
    retriever: HybridGraphRetriever,
    llm: ChatAnthropic
) -> dict:
    """Full hybrid RAG pipeline."""
    # Retrieve
    ctx = await retriever.retrieve(question)
    formatted_context = retriever.format_context(ctx)

    # Generate
    prompt = ChatPromptTemplate.from_template(HYBRID_RAG_PROMPT)
    chain = prompt | llm | StrOutputParser()

    answer = await chain.ainvoke({
        "context": formatted_context,
        "question": question
    })

    return {
        "answer": answer,
        "entities_found": ctx.entity_names,
        "context_sources": {
            "vector_chunks": len(ctx.vector_chunks),
            "graph_entities": len(ctx.graph_entities),
            "graph_chunks": len(ctx.graph_chunks)
        }
    }
```

---

## MODULE 5 — LangGraph-Orchestrated GraphRAG Agent

### 5.1 The Multi-Strategy Agent Architecture

A production GraphRAG agent needs to decide WHICH retrieval strategy to use per question. This is where LangGraph shines.

```
                    ┌─────────────────┐
                    │   User Query    │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │ Query Analyzer  │  ← Classify: structural, semantic, hybrid, temporal
                    └────────┬────────┘
              ┌──────────────┼──────────────┐──────────────┐
              │              │              │              │
    ┌─────────▼──┐  ┌────────▼─────┐ ┌────▼────┐  ┌──────▼──────┐
    │  Graph     │  │ Hybrid       │ │ Vector  │  │  Temporal   │
    │  Traversal │  │ Retrieval    │ │ Search  │  │  Query      │
    └─────────┬──┘  └────────┬─────┘ └────┬────┘  └──────┬──────┘
              └──────────────┴─────────────┴──────────────┘
                                   │
                          ┌────────▼────────┐
                          │ Context Fusion  │  ← Deduplicate, rank, truncate
                          └────────┬────────┘
                                   │
                          ┌────────▼────────┐
                          │  LLM Generator  │
                          └────────┬────────┘
                                   │
                          ┌────────▼────────┐
                          │  Hallucination  │  ← Verify answer against sources
                          │  Checker        │
                          └────────┬────────┘
                                   │
                             Final Answer
```

### 5.2 LangGraph State & Nodes

```python
from langgraph.graph import StateGraph, START, END
from langchain_anthropic import ChatAnthropic
from typing import TypedDict, Annotated, Literal
import operator

# --- State Definition ---

class GraphRAGState(TypedDict):
    question: str
    query_type: Literal["structural", "semantic", "hybrid", "temporal", "unknown"]
    entities: list[str]
    cypher_query: str | None
    graph_results: list[dict]
    vector_results: list[str]
    combined_context: str
    answer: str
    verification_passed: bool
    iterations: Annotated[int, operator.add]  # Auto-increment

# --- Node Implementations ---

class GraphRAGNodes:
    def __init__(self, graph: Neo4jGraph, retriever: HybridGraphRetriever, llm: ChatAnthropic):
        self.graph = graph
        self.retriever = retriever
        self.llm = llm

    async def analyze_query(self, state: GraphRAGState) -> GraphRAGState:
        """Classify the query to route to the right retrieval strategy."""
        prompt = ChatPromptTemplate.from_template("""
        Classify this financial research question into ONE category:
        
        - structural: Asks about relationships between entities 
          (who supplies whom, who competes, ownership, board membership)
        - semantic: General factual question answerable from text 
          (what is X's revenue model, explain Y's strategy)
        - hybrid: Requires BOTH relationship data AND text context 
          (compare risk factors between competitors)
        - temporal: Asks about changes over time 
          (how did X change between 2021 and 2023)
        
        Also extract the main company/entity names mentioned.
        
        Question: {question}
        
        Respond with JSON: {{"type": "...", "entities": ["..."]}}
        """)

        chain = prompt | self.llm
        result = await chain.ainvoke({"question": state["question"]})

        import json
        parsed = json.loads(result.content.strip())

        return {
            "query_type": parsed.get("type", "hybrid"),
            "entities": parsed.get("entities", []),
            "iterations": 1
        }

    async def graph_retrieval(self, state: GraphRAGState) -> GraphRAGState:
        """Pure graph traversal for structural queries."""
        results = []
        for entity in state["entities"][:3]:  # Limit entity lookups
            entity_context = self.retriever._get_entity_context(entity)
            results.extend(entity_context)

        # Also try auto-generated Cypher for complex structural queries
        cypher_prompt = ChatPromptTemplate.from_template("""
        Write a Cypher query for Neo4j to answer this question.
        Schema: {schema}
        Question: {question}
        Return ONLY the Cypher query, nothing else.
        """)
        chain = cypher_prompt | self.llm
        cypher_result = await chain.ainvoke({
            "schema": self.graph.schema,
            "question": state["question"]
        })

        cypher = cypher_result.content.strip()
        try:
            cypher_results = self.graph.query(cypher)
            results.extend(cypher_results)
        except Exception as e:
            print(f"Cypher execution failed: {e}")

        return {
            "graph_results": results,
            "cypher_query": cypher
        }

    async def vector_retrieval(self, state: GraphRAGState) -> GraphRAGState:
        """Semantic vector search for text-based queries."""
        docs = await self.retriever.vector_store.asimilarity_search(
            state["question"], k=5
        )
        return {"vector_results": [doc.page_content for doc in docs]}

    async def hybrid_retrieval(self, state: GraphRAGState) -> GraphRAGState:
        """Full hybrid: both graph traversal and vector search."""
        ctx = await self.retriever.retrieve(state["question"])
        return {
            "graph_results": ctx.graph_entities,
            "vector_results": ctx.vector_chunks + ctx.graph_chunks,
            "entities": ctx.entity_names
        }

    async def temporal_retrieval(self, state: GraphRAGState) -> GraphRAGState:
        """Time-aware queries using relationship year properties."""
        results = []
        for entity in state["entities"][:2]:
            temporal_data = self.graph.query("""
                MATCH (c:Company {name: $name})-[r:MENTIONS_RISK]->(risk:RiskFactor)
                WITH risk, COLLECT(DISTINCT r.year) AS years
                RETURN risk.category, risk.description, years
                ORDER BY size(years) DESC
                LIMIT 15
            """, params={"name": entity})
            results.extend(temporal_data)

        return {"graph_results": results}

    async def fuse_context(self, state: GraphRAGState) -> GraphRAGState:
        """Combine and format all retrieved context."""
        sections = [f"QUESTION: {state['question']}\n"]

        if state.get("graph_results"):
            sections.append("=== GRAPH RELATIONSHIPS ===")
            for item in state["graph_results"][:20]:
                sections.append(str(item))

        if state.get("vector_results"):
            sections.append("\n=== SOURCE TEXT ===")
            for i, text in enumerate(state["vector_results"][:5], 1):
                sections.append(f"[Source {i}]: {text[:400]}")

        return {"combined_context": "\n".join(sections)}

    async def generate_answer(self, state: GraphRAGState) -> GraphRAGState:
        """Generate final answer from fused context."""
        prompt = ChatPromptTemplate.from_template("""
        You are a financial research analyst. Answer based solely on the provided context.
        
        Context:
        {context}
        
        Question: {question}
        
        Provide a clear, specific answer. Cite specific data points from the context.
        If the context is insufficient, acknowledge the gap explicitly.
        
        Answer:
        """)
        chain = prompt | self.llm
        result = await chain.ainvoke({
            "context": state["combined_context"],
            "question": state["question"]
        })
        return {"answer": result.content}

    async def verify_answer(self, state: GraphRAGState) -> GraphRAGState:
        """Check if the answer is grounded in the provided context."""
        prompt = ChatPromptTemplate.from_template("""
        Check if this answer is fully supported by the context.
        
        Context: {context}
        Answer: {answer}
        
        Reply with JSON: {{"grounded": true/false, "issues": "..."}}
        """)
        chain = prompt | self.llm
        result = await chain.ainvoke({
            "context": state["combined_context"][:2000],  # Truncate for this check
            "answer": state["answer"]
        })

        import json
        try:
            check = json.loads(result.content.strip())
            return {"verification_passed": check.get("grounded", True)}
        except:
            return {"verification_passed": True}


# --- Router Function ---

def route_by_query_type(state: GraphRAGState) -> str:
    """Conditional edge: route to appropriate retrieval node."""
    query_type = state.get("query_type", "hybrid")
    routing = {
        "structural": "graph_retrieval",
        "semantic": "vector_retrieval",
        "hybrid": "hybrid_retrieval",
        "temporal": "temporal_retrieval",
        "unknown": "hybrid_retrieval"
    }
    return routing.get(query_type, "hybrid_retrieval")

def should_retry(state: GraphRAGState) -> str:
    """Retry if answer not grounded and under iteration limit."""
    if not state.get("verification_passed", True) and state.get("iterations", 0) < 2:
        return "hybrid_retrieval"  # Fallback to hybrid on failure
    return END


# --- Graph Assembly ---

def build_graphrag_agent(nodes: GraphRAGNodes) -> StateGraph:
    builder = StateGraph(GraphRAGState)

    # Add nodes
    builder.add_node("analyze_query", nodes.analyze_query)
    builder.add_node("graph_retrieval", nodes.graph_retrieval)
    builder.add_node("vector_retrieval", nodes.vector_retrieval)
    builder.add_node("hybrid_retrieval", nodes.hybrid_retrieval)
    builder.add_node("temporal_retrieval", nodes.temporal_retrieval)
    builder.add_node("fuse_context", nodes.fuse_context)
    builder.add_node("generate_answer", nodes.generate_answer)
    builder.add_node("verify_answer", nodes.verify_answer)

    # Routing
    builder.add_edge(START, "analyze_query")
    builder.add_conditional_edges("analyze_query", route_by_query_type, {
        "graph_retrieval": "graph_retrieval",
        "vector_retrieval": "vector_retrieval",
        "hybrid_retrieval": "hybrid_retrieval",
        "temporal_retrieval": "temporal_retrieval",
    })

    # All retrieval paths lead to fusion
    for node in ["graph_retrieval", "vector_retrieval", "hybrid_retrieval", "temporal_retrieval"]:
        builder.add_edge(node, "fuse_context")

    builder.add_edge("fuse_context", "generate_answer")
    builder.add_edge("generate_answer", "verify_answer")
    builder.add_conditional_edges("verify_answer", should_retry, {
        "hybrid_retrieval": "hybrid_retrieval",
        END: END
    })

    return builder.compile()
```

---

## MODULE 6 — Multi-hop Reasoning & Temporal Graphs

### 6.1 Multi-hop Query Patterns

Multi-hop reasoning is GraphRAG's core advantage over vector RAG. These patterns cover the most common enterprise needs:

```python
class MultiHopQueryEngine:
    """
    Advanced query patterns for multi-hop reasoning over the financial knowledge graph.
    These go beyond simple 1-hop relationship lookups.
    """

    def __init__(self, graph: Neo4jGraph):
        self.graph = graph

    def competitor_supply_chain_overlap(self, company_ticker: str) -> list[dict]:
        """
        MULTI-HOP PATTERN: Find companies that are BOTH in X's supply chain
        AND mentioned as competitors by X's direct competitors.
        
        Business question: "Which of our suppliers are cozying up to our competitors?"
        """
        return self.graph.query("""
            MATCH (company:Company {ticker: $ticker})
            
            // Hop 1: Find company's suppliers
            MATCH (company)<-[:SUPPLIES]-(supplier:Company)
            
            // Hop 2: Find company's competitors
            MATCH (company)-[:COMPETES_WITH]-(competitor:Company)
            
            // Hop 3: Check if supplier also supplies to competitors
            MATCH (supplier)-[:SUPPLIES]->(competitor)
            
            RETURN supplier.name AS dual_role_supplier,
                   supplier.ticker AS ticker,
                   COLLECT(DISTINCT competitor.name) AS also_supplies_to
            ORDER BY SIZE(COLLECT(DISTINCT competitor.name)) DESC
        """, params={"ticker": company_ticker})

    def risk_contagion_path(self, source_ticker: str, risk_category: str) -> list[dict]:
        """
        MULTI-HOP PATTERN: Find how a risk factor could propagate through supply chain.
        
        Business question: "If TSMC has a supply disruption, which of our portfolio 
        companies are affected, and at what degree of separation?"
        """
        return self.graph.query("""
            MATCH (source:Company {ticker: $ticker})-[:MENTIONS_RISK]->(risk:RiskFactor)
            WHERE risk.category CONTAINS $risk_category
            
            // Find all downstream companies in supply chain (variable length)
            MATCH path = (source)-[:SUPPLIES*1..3]->(downstream:Company)
            
            // Check if downstream companies share this risk
            OPTIONAL MATCH (downstream)-[:MENTIONS_RISK]->(shared_risk:RiskFactor)
            WHERE shared_risk.category CONTAINS $risk_category
            
            RETURN downstream.name AS affected_company,
                   downstream.ticker AS ticker,
                   LENGTH(path) AS supply_chain_hops,
                   shared_risk.category IS NOT NULL AS also_mentions_risk,
                   [n IN nodes(path) | n.name] AS exposure_path
            ORDER BY supply_chain_hops ASC
        """, params={"ticker": source_ticker, "risk_category": risk_category})

    def executive_network_analysis(self, company_ticker: str) -> list[dict]:
        """
        MULTI-HOP PATTERN: Map executive career paths across competitor companies.
        
        Business question: "Which executives have worked at our direct competitors? 
        What insider knowledge might they have?"
        """
        return self.graph.query("""
            MATCH (company:Company {ticker: $ticker})
            MATCH (company)-[:COMPETES_WITH]-(competitor:Company)
            MATCH (person:Person)-[:EMPLOYED_AT]->(competitor)
            MATCH (person)-[:EMPLOYED_AT]->(company)
            
            RETURN person.name AS executive,
                   COLLECT(DISTINCT competitor.name) AS competitor_history,
                   COLLECT(DISTINCT company.name) AS current_company
            ORDER BY SIZE(COLLECT(DISTINCT competitor.name)) DESC
        """, params={"ticker": company_ticker})

    def geographic_risk_cluster(self, geography: str) -> list[dict]:
        """
        MULTI-HOP PATTERN: Find all companies exposed to risk in a specific geography,
        plus their interconnections.
        
        Business question: "Build a risk map for all companies in our portfolio 
        with Taiwan exposure."
        """
        return self.graph.query("""
            // Find companies that operate in the geography
            MATCH (geo:Geography {name: $geography})
            MATCH (exposed:Company)-[:OPERATES_IN]->(geo)
            
            // Find companies that supply to those exposed companies  
            MATCH (indirect:Company)-[:SUPPLIES]->(exposed)
            
            // Find risk factors mentioned in this context
            MATCH (exposed)-[:MENTIONS_RISK]->(risk:RiskFactor)
            WHERE risk.category CONTAINS "Geographic" OR risk.category CONTAINS "Geopolitical"
            
            RETURN exposed.name AS directly_exposed,
                   COLLECT(DISTINCT indirect.name) AS indirect_exposure,
                   COLLECT(DISTINCT risk.category) AS related_risks
            ORDER BY exposed.revenue DESC
        """, params={"geography": geography})
```

### 6.2 Temporal Graph Analysis

```python
class TemporalGraphAnalyzer:
    """
    Analyze how the knowledge graph changes over time.
    Critical for financial analysis (risk emergence, relationship changes).
    """

    def __init__(self, graph: Neo4jGraph):
        self.graph = graph

    def risk_emergence_timeline(self, company_ticker: str) -> list[dict]:
        """Track when specific risk factors first appeared in filings."""
        return self.graph.query("""
            MATCH (c:Company {ticker: $ticker})-[r:MENTIONS_RISK]->(risk:RiskFactor)
            WITH risk, MIN(r.year) AS first_mentioned, MAX(r.year) AS last_mentioned,
                 COUNT(r) AS total_mentions
            RETURN risk.category,
                   first_mentioned,
                   last_mentioned,
                   total_mentions,
                   (last_mentioned - first_mentioned + 1) AS years_mentioned
            ORDER BY first_mentioned DESC
        """, params={"ticker": company_ticker})

    def new_risks_by_year(self, year: int, industry: str = None) -> list[dict]:
        """Find risk factors that first appeared in a specific year."""
        query = """
            MATCH (c:Company)-[r:MENTIONS_RISK]->(risk:RiskFactor)
            WHERE r.year = $year
            AND NOT EXISTS {
                MATCH (any_company)-[prev:MENTIONS_RISK]->(risk)
                WHERE prev.year < $year
            }
        """
        if industry:
            query += " AND c.industry CONTAINS $industry"
        query += """
            RETURN risk.category,
                   risk.description,
                   COUNT(DISTINCT c) AS companies_mentioning,
                   COLLECT(DISTINCT c.name)[..5] AS example_companies
            ORDER BY companies_mentioning DESC
            LIMIT 20
        """
        params = {"year": year}
        if industry:
            params["industry"] = industry
        return self.graph.query(query, params=params)

    def relationship_evolution(self, company_a: str, company_b: str) -> list[dict]:
        """Track how the relationship between two companies changed over time."""
        return self.graph.query("""
            MATCH (a:Company {ticker: $ticker_a})
            MATCH (b:Company {ticker: $ticker_b})
            MATCH (a)-[r]-(b)
            RETURN type(r) AS relationship_type,
                   r.year AS year,
                   properties(r) AS details
            ORDER BY r.year ASC
        """, params={"ticker_a": company_a, "ticker_b": company_b})
```

---

## MODULE 7 — Production Architecture & Observability

### 7.1 Production System Design

```
┌─────────────────────────────────────────────────────────┐
│                   PRODUCTION GRAPHRAG                     │
│                                                           │
│  ┌──────────────┐    ┌──────────────┐    ┌────────────┐  │
│  │  INGESTION   │    │   SERVING    │    │  MONITOR   │  │
│  │  PIPELINE    │    │   LAYER      │    │            │  │
│  │              │    │              │    │ LangSmith  │  │
│  │ SEC EDGAR    │    │ FastAPI      │    │ Neo4j Aura │  │
│  │     │        │    │ endpoints    │    │ Metrics    │  │
│  │ Extraction   │    │     │        │    └────────────┘  │
│  │     │        │    │ LangGraph    │                     │
│  │ Neo4j +      │    │ Agent        │                     │
│  │ VectorIdx    │    │     │        │                     │
│  └──────────────┘    │ Redis Cache  │                     │
│                      └──────────────┘                     │
└─────────────────────────────────────────────────────────┘
```

### 7.2 Caching Layer

```python
import hashlib
import json
from redis.asyncio import Redis

class GraphRAGCache:
    """
    Two-level cache:
    1. Cypher query result cache (graph results change slowly)
    2. Full response cache (for identical questions)
    """

    def __init__(self, redis_client: Redis):
        self.redis = redis_client
        self.CYPHER_TTL = 3600       # 1 hour for graph query results
        self.RESPONSE_TTL = 86400    # 24 hours for full responses

    def _hash(self, content: str) -> str:
        return hashlib.md5(content.encode()).hexdigest()

    async def get_cypher_result(self, cypher: str, params: dict) -> list | None:
        key = f"cypher:{self._hash(cypher + json.dumps(params, sort_keys=True))}"
        cached = await self.redis.get(key)
        if cached:
            return json.loads(cached)
        return None

    async def set_cypher_result(self, cypher: str, params: dict, results: list):
        key = f"cypher:{self._hash(cypher + json.dumps(params, sort_keys=True))}"
        await self.redis.setex(key, self.CYPHER_TTL, json.dumps(results))

    async def get_response(self, question: str) -> dict | None:
        key = f"response:{self._hash(question)}"
        cached = await self.redis.get(key)
        if cached:
            return json.loads(cached)
        return None

    async def set_response(self, question: str, response: dict):
        key = f"response:{self._hash(question)}"
        await self.redis.setex(key, self.RESPONSE_TTL, json.dumps(response))
```

### 7.3 LangSmith Observability

```python
import os
from langsmith import traceable

# Set up LangSmith
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGCHAIN_PROJECT"] = "graphrag-financial"

@traceable(name="graphrag-retrieval", run_type="retriever")
async def traced_retrieval(question: str, retriever: HybridGraphRetriever) -> dict:
    """Retrieval with automatic LangSmith tracing."""
    ctx = await retriever.retrieve(question)
    return {
        "vector_results": len(ctx.vector_chunks),
        "graph_results": len(ctx.graph_entities),
        "entities": ctx.entity_names
    }

@traceable(name="graphrag-generation", run_type="llm")
async def traced_generation(context: str, question: str, llm: ChatAnthropic) -> str:
    """Generation with automatic LangSmith tracing."""
    prompt = ChatPromptTemplate.from_template(HYBRID_RAG_PROMPT)
    chain = prompt | llm | StrOutputParser()
    return await chain.ainvoke({"context": context, "question": question})
```

### 7.4 FastAPI Serving Layer

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Financial GraphRAG API")

class QueryRequest(BaseModel):
    question: str
    use_cache: bool = True

class QueryResponse(BaseModel):
    answer: str
    entities_found: list[str]
    query_type: str
    context_sources: dict
    cypher_generated: str | None = None

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    # Check cache
    if request.use_cache:
        cached = await cache.get_response(request.question)
        if cached:
            return QueryResponse(**cached, cypher_generated=None)

    # Run agent
    result = await graphrag_agent.ainvoke({
        "question": request.question,
        "query_type": "unknown",
        "entities": [],
        "graph_results": [],
        "vector_results": [],
        "combined_context": "",
        "answer": "",
        "verification_passed": False,
        "iterations": 0
    })

    response = QueryResponse(
        answer=result["answer"],
        entities_found=result["entities"],
        query_type=result["query_type"],
        context_sources={
            "graph": len(result["graph_results"]),
            "vector": len(result["vector_results"])
        },
        cypher_generated=result.get("cypher_query")
    )

    # Cache the result
    if request.use_cache:
        await cache.set_response(request.question, response.dict())

    return response

@app.get("/graph/company/{ticker}")
async def get_company_subgraph(ticker: str):
    """Get the full graph context for a company."""
    results = graph.query("""
        MATCH (c:Company {ticker: $ticker})
        OPTIONAL MATCH (c)-[r]-(neighbor)
        RETURN c, TYPE(r) AS rel, neighbor LIMIT 50
    """, params={"ticker": ticker.upper()})
    return {"company": ticker, "graph": results}
```

---

## MODULE 8 — Advanced: Community Detection + Global Summarization

### 8.1 Graph Data Science for Community Detection

```python
# Using Neo4j Graph Data Science (GDS) library
# This is the core technique behind Microsoft's GraphRAG approach

class CommunityDetector:
    """
    Detect communities in the financial knowledge graph.
    Communities reveal hidden clusters: semiconductor supply chains,
    cloud computing ecosystems, pharmaceutical networks, etc.
    """

    def __init__(self, graph: Neo4jGraph):
        self.graph = graph

    def run_louvain_community_detection(self):
        """
        Louvain algorithm: detect clusters based on relationship density.
        Requires Neo4j GDS plugin.
        """
        # Step 1: Project graph into GDS memory
        self.graph.query("""
            CALL gds.graph.project(
                'company-graph',
                'Company',
                {
                    COMPETES_WITH: {orientation: 'UNDIRECTED'},
                    SUPPLIES: {orientation: 'NATURAL'}
                }
            )
        """)

        # Step 2: Run Louvain
        self.graph.query("""
            CALL gds.louvain.write(
                'company-graph',
                {writeProperty: 'community_id'}
            )
            YIELD communityCount, modularity
        """)

        # Step 3: Get community summaries
        communities = self.graph.query("""
            MATCH (c:Company)
            WITH c.community_id AS community, COLLECT(c.name) AS companies,
                 COUNT(*) AS size
            WHERE size > 2
            RETURN community, companies, size
            ORDER BY size DESC
            LIMIT 20
        """)

        return communities

    async def generate_community_summary(
        self,
        community_id: int,
        llm: ChatAnthropic
    ) -> str:
        """
        Generate an LLM summary for a detected community.
        This is the core of Microsoft's GraphRAG global search approach.
        """
        # Get community members and their relationships
        members = self.graph.query("""
            MATCH (c:Company {community_id: $community_id})
            OPTIONAL MATCH (c)-[:COMPETES_WITH]-(competitor:Company {community_id: $community_id})
            OPTIONAL MATCH (c)-[:SUPPLIES]-(partner:Company {community_id: $community_id})
            OPTIONAL MATCH (c)-[:MENTIONS_RISK]->(risk:RiskFactor)
            RETURN c.name AS company, c.industry AS industry,
                   COLLECT(DISTINCT competitor.name) AS competitors,
                   COLLECT(DISTINCT partner.name) AS supply_partners,
                   COLLECT(DISTINCT risk.category)[..5] AS top_risks
        """, params={"community_id": community_id})

        prompt = ChatPromptTemplate.from_template("""
        You are a financial analyst. Based on this group of interconnected companies,
        write a 3-4 sentence summary describing:
        1. What industry cluster this represents
        2. The key companies and their roles
        3. Shared risk themes
        
        Data: {community_data}
        
        Summary:
        """)
        chain = prompt | llm
        result = await chain.ainvoke({"community_data": json.dumps(members, indent=2)})
        return result.content
```

### 8.2 Global Search (Community-Aware Answers)

```python
class GlobalSearchEngine:
    """
    Answer questions that require understanding the ENTIRE corpus,
    not just specific entities. Uses pre-computed community summaries.
    
    Analogous to Microsoft's GraphRAG global search.
    """

    def __init__(self, graph: Neo4jGraph, llm: ChatAnthropic):
        self.graph = graph
        self.llm = llm

    async def answer_global_query(self, question: str) -> str:
        """
        For questions like "What are the main themes in these filings?"
        or "What systemic risks are most prevalent?"
        """
        # Get all community summaries
        community_summaries = self.graph.query("""
            MATCH (c:Company)
            WHERE c.community_summary IS NOT NULL
            WITH c.community_id AS community_id,
                 c.community_summary AS summary,
                 COUNT(*) AS size
            RETURN community_id, summary, size
            ORDER BY size DESC
            LIMIT 15
        """)

        # Map-reduce pattern: summarize each community's relevance
        map_results = []
        for community in community_summaries:
            prompt = ChatPromptTemplate.from_template("""
            Community summary: {summary}
            
            Question: {question}
            
            Rate relevance 1-10 and extract key points relevant to the question.
            JSON: {{"relevance": N, "key_points": ["..."]}}
            """)
            chain = prompt | self.llm
            result = await chain.ainvoke({
                "summary": community["summary"],
                "question": question
            })
            try:
                parsed = json.loads(result.content)
                if parsed["relevance"] >= 5:
                    map_results.append({
                        "community_id": community["community_id"],
                        "relevance": parsed["relevance"],
                        "key_points": parsed["key_points"]
                    })
            except:
                pass

        # Reduce: synthesize across relevant communities
        reduce_prompt = ChatPromptTemplate.from_template("""
        Based on evidence from {n_communities} company clusters, answer this question.
        
        Evidence:
        {evidence}
        
        Question: {question}
        
        Provide a comprehensive answer that synthesizes patterns across all clusters.
        """)
        chain = reduce_prompt | self.llm
        result = await chain.ainvoke({
            "n_communities": len(map_results),
            "evidence": json.dumps(map_results, indent=2),
            "question": question
        })
        return result.content
```

---

## Appendix A — Project Setup & Requirements

```
# requirements.txt
langchain>=0.3.0
langchain-anthropic>=0.3.0
langchain-community>=0.3.0
langchain-neo4j>=0.3.0
langgraph>=0.2.0
neo4j>=5.15.0
fastapi>=0.110.0
uvicorn>=0.29.0
redis>=5.0.0
pydantic>=2.6.0
sentence-transformers>=2.7.0
python-dotenv>=1.0.0
langsmith>=0.1.0
httpx>=0.27.0
```

```bash
# .env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password123
ANTHROPIC_API_KEY=sk-ant-...
LANGSMITH_API_KEY=ls__...
REDIS_URL=redis://localhost:6379
```

---

## Appendix B — Exercises by Module

| Module | Exercise | Dataset | Deliverable |
|--------|----------|---------|-------------|
| 1 | Write Cypher to find all companies in Apple's 2-hop supply chain | SEC filings | Cypher query + results |
| 2 | Extract entities from 5 10-K filings and ingest into Neo4j | EDGAR AAPL, NVDA, MSFT, AMD, INTC | Populated Neo4j instance |
| 3 | Build a Text-to-Cypher chain that answers "What risks do Company X and Y share?" | Same | Working chain |
| 4 | Compare pure vector vs hybrid retrieval on 10 benchmark questions | Same | Precision/recall table |
| 5 | Build the full LangGraph agent and test routing accuracy | Same | Working agent |
| 6 | Multi-hop: "Which TSMC customers also mention TSMC supply risk in their own filings?" | Same | Query + narrative |
| 7 | Add Redis cache + LangSmith tracing + latency benchmarks | Same | Production-ready service |
| 8 | Run community detection, generate summaries, answer global question | Same | Community map + global answers |

---

## Appendix C — Key Mental Models

**1. Graph = The "connective tissue" between chunks**  
Vector RAG gives you relevant passages. GraphRAG gives you the reasoning *between* those passages.

**2. Always maintain chunk→entity links**  
The `(Chunk)-[:MENTIONS_ENTITY]->(Entity)` relationship is what lets you go from "I found Apple" (graph) back to "here's the exact sentence that says this" (grounding).

**3. Schema design is product design**  
The entities and relationships you model determine what questions you can answer. Design for questions, not documents.

**4. Community detection = emergent intelligence**  
You didn't program "semiconductor supply chain cluster" — Louvain found it from the data. This is the key to answering questions you didn't anticipate.

**5. Hybrid always beats pure graph or pure vector**  
Graph catches structural questions vector misses. Vector catches semantic questions graph misses. Hybrid wins on both.
