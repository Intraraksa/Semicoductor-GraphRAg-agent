# Neo4j with Real Semiconductor Data
### GraphRAG on the ETO Supply Chain Dataset

**Dataset:** Georgetown CSET — [ETO ChipExplorer](https://eto.tech/dataset-docs/chipexplorer/)
**Files:** `inputs.csv` · `providers.csv` · `provision.csv` · `sequence.csv` · `stages.csv`
**Prerequisite:** Completed `neo4j-101.md`

---

## 1. Understanding the Raw Data First

Before touching Neo4j, understand what pandas told us about the 5 CSV files.

### inputs.csv — The "things" in the supply chain

144 rows. Every tool, material, process, and design resource needed to make a logic chip.

| Column | What it means |
|---|---|
| `input_id` | Unique ID (N0, N1, …) |
| `input_name` | Human name ("EUV lithography tools") |
| `type` | Category — one of 5 values |
| `stage_id` | Which production stage (S1/S2/S3), **null for resources** |
| `description` | Long text — future LLM embedding target |
| `market_share_chart_global_market_size_info` | Global market size string |

**5 input types** → these become Neo4j node labels:

```
process          11   ← the pipeline steps (Chip design, Photolithography, …)
tool_resource    90   ← physical equipment (EUV scanner, CMP tool, …)
material_resource 17  ← chemicals, wafers, gases, …
design_resource   7   ← EDA software, IP cores, CPU/GPU designs
ultimate_output   1   ← Finished logic chip
```

### providers.csv — Who makes what

398 rows. Companies and countries that supply inputs.

```
organization    374   ← actual companies (ASML, TSMC, Applied Materials, …)
country          23   ← aggregate national capacity (CHN, USA, JPN, …)
```

Top represented countries among org providers: **CHN (93), USA (82), JPN (75), KOR (42), TWN (20)**

### provision.csv — The market share edges

1,305 rows. This is the **relationship table**: who supplies what, and how much of the market they hold.

| Column | What it means |
|---|---|
| `provider_id` | FK → providers.csv |
| `provided_id` | FK → inputs.csv |
| `share_provided` | Market share % (0–100), null for 254 rows |
| `year` | Data year (mostly 2024) |

### sequence.csv — How inputs connect to each other

140 rows. Two mutually exclusive relationship types per row:

| Relationship type | Count | Meaning |
|---|---|---|
| `goes_into` | 53 | A is used in / leads to B (pipeline flow) |
| `is_type_of` | 86 | A is a subtype of B (taxonomy hierarchy) |

### stages.csv — The 3 production stages

```
S1  Design
S2  Fabrication
S3  Assembly, testing, and packaging (ATP)
```

115 of 144 inputs have **no stage_id** — they are resources/tools that belong to stages via the process they support, not directly.

---

## 2. Designing the Graph Schema

Translate the 5 CSVs into a property graph.

### Nodes

```
(:Input {input_id, input_name, type, description, market_size})
(:Stage {stage_id, stage_name, description})
(:Provider {provider_id, provider_name, provider_type, country})
```

### Relationships

```
(:Input)-[:GOES_INTO]->(:Input)         ← from sequence.csv, goes_into rows
(:Input)-[:IS_TYPE_OF]->(:Input)        ← from sequence.csv, is_type_of rows
(:Input)-[:IN_STAGE]->(:Stage)          ← from stage_id in inputs.csv
(:Provider)-[:PROVIDES {share, year}]->(:Input)   ← from provision.csv
```

### Visual schema

```
(Country:Provider)-[:PROVIDES]--\
                                  v
(Org:Provider)-[:PROVIDES]--->(Input:process)--[:GOES_INTO]-->(Input:process)
                                  ^
                              [:IS_TYPE_OF]
                                  |
                              (Input:tool_resource)
                                  |
                              [:IN_STAGE]
                                  v
                              (Stage)
```

---

## 3. Schema Setup

```cypher
-- Input nodes: unique on input_id
CREATE CONSTRAINT input_id IF NOT EXISTS
FOR (i:Input) REQUIRE i.input_id IS UNIQUE;

-- Stage nodes: unique on stage_id
CREATE CONSTRAINT stage_id IF NOT EXISTS
FOR (s:Stage) REQUIRE s.stage_id IS UNIQUE;

-- Provider nodes: unique on provider_id
CREATE CONSTRAINT provider_id IF NOT EXISTS
FOR (p:Provider) REQUIRE p.provider_id IS UNIQUE;

-- Indexes for frequent queries
CREATE INDEX input_type IF NOT EXISTS FOR (i:Input) ON (i.type);
CREATE INDEX input_name IF NOT EXISTS FOR (i:Input) ON (i.input_name);
CREATE INDEX provider_country IF NOT EXISTS FOR (p:Provider) ON (p.country);
CREATE INDEX provider_type   IF NOT EXISTS FOR (p:Provider) ON (p.provider_type);
```

---

## 4. Ingestion Script

```python
from neo4j import GraphDatabase
from dotenv import load_dotenv
import pandas as pd, os

load_dotenv()
driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
)

def run_many(query, rows):
    with driver.session() as s:
        s.execute_write(lambda tx: [tx.run(query, row) for row in rows])

# ── 1. Stages ─────────────────────────────────────────────────────────────────
stages = pd.read_csv("data/stages.csv").fillna("")
run_many("""
    MERGE (s:Stage {stage_id: $stage_id})
    SET s.stage_name = $stage_name, s.description = $description
""", stages.to_dict("records"))
print(f"✓ Stages: {len(stages)}")

# ── 2. Inputs ─────────────────────────────────────────────────────────────────
inputs = pd.read_csv("data/inputs.csv").fillna("")
run_many("""
    MERGE (i:Input {input_id: $input_id})
    SET i.input_name = $input_name,
        i.type       = $type,
        i.stage_id   = $stage_id,
        i.description = $description,
        i.market_size = $market_share_chart_global_market_size_info
""", inputs.to_dict("records"))
print(f"✓ Inputs: {len(inputs)}")

# ── 3. Input → Stage edges ────────────────────────────────────────────────────
staged = inputs[inputs["stage_id"] != ""][["input_id", "stage_id"]]
run_many("""
    MATCH (i:Input   {input_id:  $input_id})
    MATCH (s:Stage   {stage_id:  $stage_id})
    MERGE (i)-[:IN_STAGE]->(s)
""", staged.to_dict("records"))
print(f"✓ IN_STAGE edges: {len(staged)}")

# ── 4. Providers ──────────────────────────────────────────────────────────────
providers = pd.read_csv("data/providers.csv").fillna("")
run_many("""
    MERGE (p:Provider {provider_id: $provider_id})
    SET p.provider_name = $provider_name,
        p.provider_type = $provider_type,
        p.country       = $country
""", providers.to_dict("records"))
print(f"✓ Providers: {len(providers)}")

# ── 5. PROVIDES edges ─────────────────────────────────────────────────────────
provision = pd.read_csv("data/provision.csv")
# Keep only rows where both IDs exist; coerce share to float
provision = provision.dropna(subset=["provider_id", "provided_id"])
provision["share_provided"] = pd.to_numeric(provision["share_provided"], errors="coerce")
provision["share_provided"] = provision["share_provided"].fillna(-1)  # -1 = unknown

run_many("""
    MATCH (p:Provider {provider_id: $provider_id})
    MATCH (i:Input    {input_id:    $provided_id})
    MERGE (p)-[r:PROVIDES]->(i)
    SET r.share_provided = $share_provided,
        r.year           = $year
""", provision.to_dict("records"))
print(f"✓ PROVIDES edges: {len(provision)}")

# ── 6. Sequence edges ─────────────────────────────────────────────────────────
sequence = pd.read_csv("data/sequence.csv")

goes_rows = sequence[sequence["goes_into_id"].notna()][
    ["input_id", "goes_into_id"]
].rename(columns={"input_id": "from_id", "goes_into_id": "to_id"})

type_rows = sequence[sequence["is_type_of_id"].notna()][
    ["input_id", "is_type_of_id"]
].rename(columns={"input_id": "from_id", "is_type_of_id": "to_id"})

run_many("""
    MATCH (a:Input {input_id: $from_id})
    MATCH (b:Input {input_id: $to_id})
    MERGE (a)-[:GOES_INTO]->(b)
""", goes_rows.to_dict("records"))
print(f"✓ GOES_INTO edges: {len(goes_rows)}")

run_many("""
    MATCH (a:Input {input_id: $from_id})
    MATCH (b:Input {input_id: $to_id})
    MERGE (a)-[:IS_TYPE_OF]->(b)
""", type_rows.to_dict("records"))
print(f"✓ IS_TYPE_OF edges: {len(type_rows)}")

driver.close()
print("\n✅ Semiconductor graph loaded.")
```

```bash
python ingest_semiconductor.py
# Expected output:
# ✓ Stages:         3
# ✓ Inputs:       144
# ✓ IN_STAGE:      29
# ✓ Providers:    398
# ✓ PROVIDES:    1305
# ✓ GOES_INTO:     53
# ✓ IS_TYPE_OF:    86
```

---

## 5. Exploring the Graph — Real Queries

### 5.1  Graph overview

```cypher
-- Node counts by type
MATCH (n)
RETURN labels(n)[0] AS node_type, COUNT(*) AS count
ORDER BY count DESC;
```

Expected:
```
Input     144
Provider  398
Stage       3
```

```cypher
-- Edge counts by type
MATCH ()-[r]->()
RETURN type(r) AS rel_type, COUNT(*) AS count
ORDER BY count DESC;
```

---

### 5.2  Production pipeline — GOES_INTO traversal

This is the semiconductor equivalent of the supply chain BOM traversal in neo4j-101.

```cypher
-- What does Chip design flow into, step by step?
MATCH path = (:Input {input_name: "Chip design"})-[:GOES_INTO*1..10]->(:Input)
RETURN [node IN nodes(path) | node.input_name] AS pipeline
ORDER BY length(path)
LIMIT 10
```

```cypher
-- Full linear pipeline from design to finished chip
MATCH path = (start:Input)-[:GOES_INTO*]->(end:Input {input_name: "Finished logic chip"})
WHERE start.type = 'process'
RETURN [node IN nodes(path) | node.input_name] AS full_pipeline,
       length(path) AS hops
ORDER BY hops DESC
LIMIT 5
```

---

### 5.3  Taxonomy traversal — IS_TYPE_OF hierarchy

```cypher
-- What are ALL subtypes of "Lithography tools"?
MATCH (tool:Input)-[:IS_TYPE_OF*1..3]->(:Input {input_name: "Lithography tools"})
RETURN tool.input_name, tool.type
ORDER BY tool.input_name
```

Result includes: EUV, ArF dry, ArF immersion, KrF, i-line, Imprint, Maskless, Mask aligners — the full family tree.

```cypher
-- Drill into Maskless lithography subtypes
MATCH (sub:Input)-[:IS_TYPE_OF]->(:Input {input_name: "Maskless lithography tools"})
RETURN sub.input_name
```

---

### 5.4  Market share monopoly analysis

Real-world GraphRAG query: *"Which inputs have a single provider controlling 100% of the market?"*

```cypher
MATCH (p:Provider)-[r:PROVIDES]->(i:Input)
WHERE r.share_provided = 100
  AND p.provider_type = 'organization'
RETURN p.provider_name AS monopoly_provider,
       i.input_name    AS input,
       r.year
ORDER BY p.provider_name
```

This surfaces ASML's 100% monopoly on EUV lithography tools — the most geopolitically sensitive chokepoint in chip manufacturing.

---

### 5.5  ASML's full footprint in the graph

```cypher
MATCH (asml:Provider {provider_name: "ASML"})-[r:PROVIDES]->(i:Input)
RETURN i.input_name        AS input,
       r.share_provided    AS market_share_pct,
       r.year
ORDER BY r.share_provided DESC
```

Result (actual data):
```
EUV lithography tools             100.0%  — absolute monopoly
ArF immersion (DUV)                98.7%  — near-monopoly
ArF dry (DUV)                      94.3%
KrF (DUV) lithography              79.2%
Lithography tools (aggregate)      78.5%
Overlay metrology tools            45.1%
E-beam metrology tools             37.6%
i-line lithography tools           35.7%
Process control tools               5.2%
```

---

### 5.6  Geopolitical risk — country concentration

*"Which inputs have ALL providers from a single country?"* — the geopolitical chokepoint query.

```cypher
MATCH (p:Provider)-[:PROVIDES]->(i:Input)
WITH i,
     COLLECT(DISTINCT p.country) AS countries,
     COUNT(DISTINCT p.country)   AS n_countries
WHERE n_countries = 1
  AND i.type IN ['tool_resource', 'material_resource']
RETURN i.input_name, countries[0] AS sole_country
ORDER BY sole_country
```

Compare with multi-hop: inputs that feed *into* single-source inputs also carry the risk.

---

### 5.7  Blast radius — what breaks if Japan is cut off?

```cypher
-- Step 1: which inputs are Japan-only?
MATCH (jp:Provider {country: "JPN"})-[:PROVIDES]->(i:Input)
WITH i, COUNT { (:Provider)-[:PROVIDES]->(i) } AS total_providers
WHERE total_providers = 1   -- only Japanese providers
WITH COLLECT(i) AS japan_only_inputs

-- Step 2: what production processes need those inputs?
UNWIND japan_only_inputs AS blocked
MATCH (blocked)-[:GOES_INTO*1..3]->(process:Input {type: 'process'})
RETURN DISTINCT blocked.input_name AS blocked_input,
                process.input_name  AS affected_process
ORDER BY affected_process
```

---

### 5.8  Shortest path between two inputs

```cypher
-- How does EUV lithography tools connect to Finished logic chip?
MATCH (start:Input {input_name: "EUV lithography tools"}),
      (end:Input   {input_name: "Finished logic chip"})
MATCH path = shortestPath((start)-[:GOES_INTO|IS_TYPE_OF*]-(end))
RETURN [n IN nodes(path) | n.input_name] AS path_nodes,
       length(path) AS hops
```

---

### 5.9  PageRank-style: most connected inputs

```cypher
-- Which inputs receive the most GOES_INTO relationships? (pipeline hubs)
MATCH (hub:Input)<-[:GOES_INTO]-(upstream:Input)
RETURN hub.input_name    AS hub,
       hub.type          AS hub_type,
       COUNT(upstream)   AS n_upstream_inputs
ORDER BY n_upstream_inputs DESC
LIMIT 10
```

---

## 6. Connecting to GraphRAG

Each `Input` node has a `description` field — averaging 200–400 words of expert text. This is your **knowledge corpus** for LLM retrieval.

### The GraphRAG retrieval pattern

```python
def retrieve_context(question: str, driver, llm) -> str:
    """
    1. Extract entities from question using LLM
    2. Find those entities in Neo4j
    3. Traverse relevant relationships
    4. Return structured context for LLM answer
    """
    # Step 1: entity extraction
    entities = llm.extract_entities(question)
    # e.g., question="What makes EUV lithography so critical?"
    # entities=["EUV lithography tools", "Photolithography"]

    # Step 2 + 3: graph retrieval
    with driver.session() as s:
        result = s.run("""
            MATCH (i:Input)
            WHERE i.input_name IN $entities
            OPTIONAL MATCH (i)-[:IS_TYPE_OF]->(parent:Input)
            OPTIONAL MATCH (child:Input)-[:IS_TYPE_OF]->(i)
            OPTIONAL MATCH (i)-[:GOES_INTO]->(next:Input)
            OPTIONAL MATCH (p:Provider)-[r:PROVIDES]->(i)
            RETURN i.input_name    AS entity,
                   i.description  AS description,
                   i.market_size  AS market_size,
                   parent.input_name AS parent_category,
                   COLLECT(DISTINCT child.input_name)        AS subtypes,
                   COLLECT(DISTINCT next.input_name)         AS feeds_into,
                   COLLECT(DISTINCT {
                       provider: p.provider_name,
                       share: r.share_provided,
                       country: p.country
                   }) AS providers
        """, entities=entities)
        return result.data()
```

The graph turns a flat text question into a **structured, multi-hop context object** — far more precise than vector similarity alone.

---

## 7. Key Lessons from This Dataset

| Lesson | What the data shows |
|---|---|
| Multi-label nodes | An `Input` with `type='process'` could get additional label `:Process` — or keep it as a property. Property is simpler here; label works if you query by type constantly. |
| Bidirectional traversal | `IS_TYPE_OF` goes child→parent; to find all subtypes, reverse: `(sub)-[:IS_TYPE_OF*]->(parent)` |
| Null-safe relationships | `share_provided` is null for 254 rows — stored as `-1` during ingestion to avoid null-handling in every query |
| Graph as context window | 114 unique inputs have providers. Each provider relationship = structured knowledge a vector DB can't give you. |
| Country vs. org nodes | Both are `Provider` nodes — querying `WHERE p.provider_type = 'country'` gives aggregate national capacity; `'organization'` gives firm-level data |

---

## 8. Quick Reference — Semiconductor Graph Queries

| Question | Cypher pattern |
|---|---|
| Pipeline from X to finished chip | `MATCH path = (x)-[:GOES_INTO*]->(end)` |
| All subtypes of a category | `MATCH (sub)-[:IS_TYPE_OF*]->(parent)` |
| Who supplies X with what share? | `MATCH (p)-[r:PROVIDES]->(x) RETURN p.provider_name, r.share_provided` |
| Single-country monopolies | `WITH i, COUNT(DISTINCT p.country) AS n WHERE n = 1` |
| What stage does X belong to? | `MATCH (x)-[:IN_STAGE]->(s) RETURN s.stage_name` |
| All inputs in Fabrication stage | `MATCH (i)-[:IN_STAGE]->(:Stage {stage_id: 'S2'})` |
| Shortest path between two inputs | `shortestPath((a)-[:GOES_INTO\|IS_TYPE_OF*]-(b))` |

---

## 9. Project File Structure

```
learn-graphrag/
├── data/
│   ├── inputs.csv          ← 144 nodes: tools, materials, processes
│   ├── providers.csv       ← 398 nodes: companies and countries
│   ├── provision.csv       ← 1305 PROVIDES edges with market share %
│   ├── sequence.csv        ← 139 GOES_INTO + IS_TYPE_OF edges
│   └── stages.csv          ←   3 Stage nodes
├── ingest_semiconductor.py
├── neo4j-101.md            ← Module 1: core concepts (synthetic data)
└── neo4j-semiconductor.md  ← Module 2: this file (real ETO data)
```

---

*Next: Module 3 — Text-to-Cypher with LangChain: let an LLM write the queries against this graph.*
