# GraphRAG for Manufacturing & Supply Chain Intelligence
### From Foundations to Production — A Practitioner's Curriculum
**Stack:** LangChain · LangGraph · Neo4j · Python 3.11+  
**Domain:** Multi-tier Supply Chains, BOM Analysis, Supplier Risk, Component Discovery  
**Dataset:** Open Supply Hub + Synthetic Automotive/Electronics BOM  
**Assumed baseline:** Python async ✓ · LangChain basics ✓ · Vector RAG experience ✓

---

## Why Manufacturing is the *Best* Domain for GraphRAG

Before looking at a single line of code, here's the core insight:

> **Supply chains are graphs.** Not metaphorically — literally. A Bill of Materials is a tree (a subtype of graph). A supplier network is a directed acyclic graph. Component substitution paths are graph traversal problems. Risk propagation is a network diffusion problem.

Vector RAG over manufacturing documents gives you answers like: *"Here are 5 spec sheets mentioning MOSFET."*

GraphRAG gives you answers like: *"Component C-4421 is used in 3 active assemblies. Its only qualified supplier is in Chengdu. There are 2 functionally-equivalent alternatives: C-4388 (same Tier-2 supplier) and C-4502 (qualified supplier in Malaysia). Here are the spec deltas."*

The second answer requires **traversal**, not similarity.

---

## Curriculum Map

```
MODULE 0 ─── CONCEPT: Supply Chains as Graphs (Mental Models)
MODULE 1 ─── CONCEPT: Graph Schema Design for Manufacturing
             CODE:    Neo4j setup, Cypher for supply chain queries
MODULE 2 ─── CONCEPT: Knowledge Extraction from Manufacturing Documents
             CODE:    BOM ingestion, supplier data loading, entity extraction
MODULE 3 ─── CONCEPT: Basic GraphRAG — Text-to-Cypher
             CODE:    LangChain GraphCypherQAChain for part lookup
MODULE 4 ─── CONCEPT: The Hybrid Retrieval Insight
             CODE:    Vector + Graph combined retrieval pipeline
MODULE 5 ─── CONCEPT: Agentic GraphRAG with LangGraph
             CODE:    Multi-strategy agent (aligns with your 6-agent pipeline)
MODULE 6 ─── CONCEPT: Multi-hop Reasoning Patterns
             CODE:    Supplier failure impact, alternative sourcing, BOM explosion
MODULE 7 ─── CONCEPT: Temporal Graphs & Change Intelligence
             CODE:    Tracking supply chain evolution, new risk detection
MODULE 8 ─── CONCEPT: Community Detection & Global Summarization
             CODE:    Supplier clusters, systemic risk mapping, GDS integration
```

---

## MODULE 0 — Concept: Supply Chains as Graphs

### 0.1 The Three Graph Structures in Manufacturing

**Structure 1: Bill of Materials (BOM) — Hierarchical DAG**
```
Finished Product: EV Battery Pack
├── Cell Module Assembly
│   ├── Lithium Cell (×96)     ← Component C-0010
│   │   └── [Spec: LFP, 3.2V, 50Ah]
│   ├── Cell Housing           ← Component C-0011
│   └── Thermal Pad (×96)     ← Component C-0012
├── Battery Management System  ← Component C-0020 (subassembly)
│   ├── MCU                   ← Component C-0021
│   ├── Current Sensor        ← Component C-0022
│   └── ...
└── Enclosure Assembly        ← Component C-0030
```
*This is a tree — perfect for graph traversal. "What do I need to build this product?" = BOM explosion query.*

**Structure 2: Supplier Network — Multi-tier DAG**
```
OEM (Toyota)
  └─[SOURCES_FROM]→ Tier-1: Denso
                      └─[SOURCES_FROM]→ Tier-2: Murata (capacitors)
                                          └─[SOURCES_FROM]→ Tier-3: Mine A (tantalum)
                      └─[SOURCES_FROM]→ Tier-2: TDK (sensors)
                                          └─[SOURCES_FROM]→ Tier-3: Mine A (tantalum) ← SAME!
```
*The critical insight: **Tier-3 single-source risk** is invisible without graph traversal. Vector RAG cannot see this.*

**Structure 3: Component Substitution Graph — Undirected Similarity Network**
```
C-4421 (MOSFET 40V 10A)
  ─[SUBSTITUTABLE_BY {confidence: 0.95}]─ C-4388 (MOSFET 40V 12A)
  ─[SUBSTITUTABLE_BY {confidence: 0.80}]─ C-4502 (MOSFET 45V 10A)
  ─[REQUIRES_REDESIGN_TO_USE]─            C-4610 (MOSFET 60V 15A)
```
*Finding substitutes requires both graph structure (which parts are in the same BOM position) and semantic search (spec sheet similarity).*

### 0.2 What Questions Graph Enables vs. Blocks

| Question | Vector RAG | GraphRAG |
|---|---|---|
| "What are the specs for C-4421?" | ✅ | ✅ |
| "Who supplies C-4421?" | ❌ (not in spec) | ✅ |
| "What's our full exposure if Supplier X goes offline?" | ❌ | ✅ |
| "Find functionally equivalent parts to C-4421" | ~Partial | ✅ Hybrid |
| "Which components have single-source Tier-3 suppliers?" | ❌ | ✅ |
| "What assemblies break if we can't source component C-4421?" | ❌ | ✅ (upward BOM) |
| "Find parts with similar specs but shorter lead times" | ✅ Semantic | ✅ Hybrid (better) |

### 0.3 The GraphRAG Stack for Manufacturing

```
┌────────────────────────────────────────────────────┐
│                MANUFACTURING GRAPHRAG               │
├────────────────────────────────────────────────────┤
│  Data Sources                                       │
│  ├── BOM CSVs / ERP exports (structured)           │
│  ├── Supplier spec sheets, datasheets (PDF/text)   │
│  ├── Supplier qualification reports (text)         │
│  └── Open Supply Hub (factory location data)       │
├────────────────────────────────────────────────────┤
│  Knowledge Graph (Neo4j)                           │
│  ├── Nodes: Component, Supplier, Assembly, Facility│
│  ├── Relationships: USED_IN, SOURCES_FROM, etc.   │
│  └── Vector index on spec text chunks             │
├────────────────────────────────────────────────────┤
│  Retrieval Layer                                   │
│  ├── Graph traversal (structural queries)         │
│  ├── Vector search (spec matching)                │
│  └── Hybrid (substitution, discovery)             │
├────────────────────────────────────────────────────┤
│  Agent Layer (LangGraph)                           │
│  └── 6-agent pipeline: query → retrieve → reason  │
└────────────────────────────────────────────────────┘
```

---

## MODULE 1 — Neo4j Schema Design for Manufacturing

### 1.1 Concept: Schema = Your Question Set

Before writing a single `CREATE` statement, list the **10 most important questions** your system needs to answer. The schema emerges from those questions.

For manufacturing supply chain intelligence:

```
Q1:  What components are required to build product P? (BOM explosion)
Q2:  Who supplies component C? At what tier?
Q3:  What products are affected if supplier S goes offline?
Q4:  What are approved substitutes for component C?
Q5:  Which components have single-source suppliers?
Q6:  What is the full supply chain path from OEM to raw material for component C?
Q7:  Which suppliers are in high-risk geographic regions?
Q8:  What components share the same Tier-2 or Tier-3 supplier?
Q9:  Find components with specs similar to C but with shorter lead time.
Q10: What changed in our supply chain between Q1 2023 and Q1 2024?
```

Each question maps to a specific graph pattern. That's your schema.

### 1.2 The Manufacturing Knowledge Graph Schema

```
╔══════════════════════════════════════════════════════════════════╗
║  NODE TYPES                                                      ║
╠══════════════════════════════════════════════════════════════════╣
║  (:Product)      name, sku, category, status                    ║
║  (:Assembly)     name, sku, level (subassembly tier)            ║
║  (:Component)    part_number, name, category, specs_summary     ║
║                  lead_time_days, unit_cost, status              ║
║  (:Supplier)     name, tier, country, region, risk_score        ║
║                  qualification_status, annual_spend             ║
║  (:Facility)     name, country, city, lat, lon, type            ║
║  (:RawMaterial)  name, type, source_region                      ║
║  (:SpecChunk)    text, embedding, source_doc, page             ║
╠══════════════════════════════════════════════════════════════════╣
║  RELATIONSHIP TYPES                                              ║
╠══════════════════════════════════════════════════════════════════╣
║  (Product/Assembly)-[:REQUIRES {qty, unit, optional}]           ║
║      → (Assembly/Component)        ← BOM hierarchy             ║
║                                                                  ║
║  (Component)-[:SOURCED_FROM {                                   ║
║      price, lead_time_days, moq, is_primary, is_qualified,     ║
║      since_year, contract_end_year}]                           ║
║      → (Supplier)                  ← Sourcing relationships    ║
║                                                                  ║
║  (Supplier)-[:OPERATES_FACILITY]→(Facility)                    ║
║  (Supplier)-[:SOURCES_FROM]->(Supplier)  ← Tier chain         ║
║  (Component)-[:SUBSTITUTABLE_BY {                               ║
║      confidence, requires_redesign, validated}]                 ║
║      → (Component)                 ← Substitution graph        ║
║                                                                  ║
║  (Component)-[:USES_MATERIAL]→(RawMaterial)                    ║
║  (SpecChunk)-[:DESCRIBES]→(Component)   ← Grounding link      ║
╚══════════════════════════════════════════════════════════════════╝
```

### 1.3 Environment Setup

```bash
# docker-compose.yml
services:
  neo4j:
    image: neo4j:5.15-community
    ports:
      - "7474:7474"
      - "7687:7687"
    environment:
      NEO4J_AUTH: neo4j/mfg_pass_2024
      NEO4J_PLUGINS: '["apoc", "graph-data-science"]'
      NEO4J_dbms_memory_heap_max__size: 3G
      NEO4J_dbms_memory_pagecache_size: 1G
    volumes:
      - neo4j_data:/data

volumes:
  neo4j_data:
```

```bash
pip install neo4j langchain-neo4j langchain-anthropic langchain-community \
            langgraph sentence-transformers pandas httpx python-dotenv \
            langsmith fastapi uvicorn redis
```

### 1.4 The 8 Cypher Patterns You'll Use in 90% of Manufacturing GraphRAG

```cypher
-- PATTERN 1: BOM Explosion (downward traversal)
-- "What components do I need to build Product P?"
MATCH (p:Product {sku: $sku})-[:REQUIRES*1..5]->(c:Component)
RETURN c.part_number, c.name, c.category, c.lead_time_days
ORDER BY c.lead_time_days DESC

-- PATTERN 2: Reverse BOM / Where-Used (upward traversal)
-- "If component C-4421 is unavailable, what products are affected?"
MATCH (c:Component {part_number: $part_number})<-[:REQUIRES*1..5]-(parent)
RETURN DISTINCT labels(parent)[0] AS type, parent.name, parent.sku

-- PATTERN 3: Supplier Mapping with Tier
-- "Who supplies this component, at what tier and what risk?"
MATCH (c:Component {part_number: $part_number})-[s:SOURCED_FROM]->(sup:Supplier)
RETURN sup.name, sup.tier, sup.country, sup.risk_score,
       s.lead_time_days, s.is_primary, s.price
ORDER BY s.is_primary DESC, sup.risk_score ASC

-- PATTERN 4: Single-Source Risk Detection
-- "Which components have only ONE qualified supplier?"
MATCH (c:Component)-[s:SOURCED_FROM]->(sup:Supplier)
WHERE s.is_qualified = true
WITH c, COUNT(DISTINCT sup) AS supplier_count
WHERE supplier_count = 1
MATCH (c)-[:SOURCED_FROM]->(sole_supplier:Supplier)
RETURN c.part_number, c.name, sole_supplier.name,
       sole_supplier.country, sole_supplier.risk_score
ORDER BY sole_supplier.risk_score DESC

-- PATTERN 5: Multi-tier Supply Chain Path
-- "Show me the full supply chain path from OEM to raw material for C-0021"
MATCH path = (c:Component {part_number: "C-0021"})-[:SOURCED_FROM*1..4]->(raw)
WHERE NOT (raw)-[:SOURCED_FROM]->()
RETURN [n IN nodes(path) | n.name] AS supply_chain_path,
       LENGTH(path) AS tiers

-- PATTERN 6: Geographic Risk Clustering
-- "Which components have suppliers in high-risk regions?"
MATCH (c:Component)-[:SOURCED_FROM]->(sup:Supplier)-[:OPERATES_FACILITY]->(f:Facility)
WHERE f.country IN $high_risk_countries
   OR sup.risk_score > $risk_threshold
WITH c, COLLECT(DISTINCT sup.name) AS risky_suppliers,
        COLLECT(DISTINCT f.country) AS risk_countries
RETURN c.part_number, c.name, risky_suppliers, risk_countries
ORDER BY SIZE(risky_suppliers) DESC

-- PATTERN 7: Shared Tier-N Supplier (hidden concentration risk)
-- "Which of our Tier-1 suppliers share the same Tier-2 or Tier-3 supplier?"
MATCH (t1a:Supplier {tier: 1})-[:SOURCES_FROM*1..2]->(shared:Supplier)
MATCH (t1b:Supplier {tier: 1})-[:SOURCES_FROM*1..2]->(shared)
WHERE t1a <> t1b
  AND t1a.name < t1b.name  -- avoid duplicates
RETURN shared.name AS shared_upstream_supplier,
       shared.tier AS tier,
       shared.country,
       COLLECT(DISTINCT t1a.name + " & " + t1b.name) AS affected_tier1_pairs
ORDER BY COUNT(*) DESC

-- PATTERN 8: Substitution Chain
-- "Find all approved substitutes for C-4421 and their supplier overlap"
MATCH (c:Component {part_number: $part_number})
MATCH (c)-[sub:SUBSTITUTABLE_BY]->(alt:Component)
MATCH (alt)-[:SOURCED_FROM]->(alt_sup:Supplier)
OPTIONAL MATCH (c)-[:SOURCED_FROM]->(c_sup:Supplier)
RETURN alt.part_number, alt.name, sub.confidence,
       sub.requires_redesign, alt_sup.name AS alt_supplier,
       (alt_sup = c_sup) AS same_supplier,
       alt.lead_time_days
ORDER BY sub.confidence DESC
```

### 1.5 LangChain Neo4j Connection

```python
from langchain_community.graphs import Neo4jGraph
from langchain_neo4j import Neo4jVector
from langchain_anthropic import ChatAnthropic
from sentence_transformers import SentenceTransformer
import os

# Graph connection
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    username=os.getenv("NEO4J_USER", "neo4j"),
    password=os.getenv("NEO4J_PASSWORD", "mfg_pass_2024"),
    enhanced_schema=True  # Critical: extracts property types for better Cypher gen
)

# Inspect schema — know this cold before building prompts
print(graph.schema)
# Output will show: Node properties, Relationship properties, Relationships

# Quick validation
results = graph.query("""
    MATCH (c:Component)-[:SOURCED_FROM]->(s:Supplier)
    RETURN COUNT(*) AS sourcing_relationships
""")
print(results)
```

---

## MODULE 2 — Building the Manufacturing Knowledge Graph

### 2.1 Concept: Three Data Sources, Three Ingestion Strategies

Manufacturing data comes in three distinct forms, each needing a different approach:

```
SOURCE 1: Structured BOM/ERP Data (CSV, JSON)
─────────────────────────────────────────────
Part numbers, supplier IDs, quantities, lead times.
Strategy: Direct MERGE into graph. No LLM needed.
Benefit: Fast, deterministic, high fidelity.

SOURCE 2: Semi-structured Supplier Data
─────────────────────────────────────────────
Supplier qualification docs, audit reports.
Strategy: Rule-based extraction + LLM for risk scoring.
Benefit: Captures structured facts + risk context.

SOURCE 3: Unstructured Spec Sheets / Datasheets (PDF text)
─────────────────────────────────────────────────────────
Technical specs, tolerances, certifications.
Strategy: Chunk → embed → store as SpecChunk nodes with vector index.
          ALSO: LLM entity extraction to link chunks to Component nodes.
Benefit: Enables semantic search over specs AND grounded citation.
```

The `SpecChunk → [:DESCRIBES] → Component` relationship is critical. It's what lets you:
- Find components semantically ("find MOSFETs with switching freq > 1MHz")
- Return the exact spec text that supports the answer (grounding)

### 2.2 Dataset: Open Supply Hub + Synthetic BOM Generator

```python
"""
Dataset Strategy for this curriculum:
1. Open Supply Hub (https://opensupplyhub.org/api/) — Real factory/supplier 
   geographic data (free, no auth for basic queries)
2. Synthetic BOM generator (below) — Realistic automotive/electronics BOM
3. Synthetic spec text generator — Realistic component datasheets

This combination gives you a rich, realistic dataset without IP issues.
"""

import pandas as pd
import random
import json
import httpx
import asyncio
from pathlib import Path


# ─── PART 1: Open Supply Hub — Real Supplier Geographic Data ───

async def fetch_open_supply_hub(country_code: str = "TW", limit: int = 50) -> list[dict]:
    """
    Fetch real factory data from Open Supply Hub.
    Taiwan (TW) is ideal — major electronics manufacturing hub.
    Also try CN, JP, KR, MY, VN.
    """
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            "https://opensupplyhub.org/api/facilities/",
            params={
                "country": country_code,
                "sector": "Electronics",
                "page_size": limit
            },
            headers={"Accept": "application/json"},
            timeout=30.0
        )
        if resp.status_code == 200:
            data = resp.json()
            facilities = []
            for f in data.get("features", []):
                props = f.get("properties", {})
                coords = f.get("geometry", {}).get("coordinates", [None, None])
                facilities.append({
                    "name": props.get("name", "Unknown"),
                    "country": props.get("country_name", country_code),
                    "city": props.get("address", "").split(",")[0],
                    "lat": coords[1],
                    "lon": coords[0],
                    "sector": "Electronics",
                    "type": "Manufacturing"
                })
            return facilities
        return []


# ─── PART 2: Synthetic BOM Generator ───

COMPONENT_CATEGORIES = {
    "MCU": {
        "specs_template": "Microcontroller, {cores}-core ARM Cortex-{arch}, "
                          "{flash}KB Flash, {ram}KB RAM, {gpio} GPIO pins, "
                          "{freq}MHz clock, {voltage}V operating voltage, "
                          "temperature range {temp_min}°C to {temp_max}°C",
        "params": lambda: {
            "cores": random.choice([1, 2, 4]),
            "arch": random.choice(["M0", "M4", "M7", "A53"]),
            "flash": random.choice([256, 512, 1024, 2048]),
            "ram": random.choice([64, 128, 256, 512]),
            "gpio": random.randint(20, 80),
            "freq": random.choice([48, 72, 120, 180, 480]),
            "voltage": random.choice(["1.8", "3.3", "5.0"]),
            "temp_min": random.choice([-40, -20, 0]),
            "temp_max": random.choice([85, 105, 125])
        }
    },
    "MOSFET": {
        "specs_template": "Power MOSFET, N-Channel, {vds}V Drain-Source Voltage, "
                          "{id}A Continuous Drain Current, RDS(on) {rds}mΩ at {vgs}V, "
                          "Package: {package}, Switching frequency up to {freq}kHz",
        "params": lambda: {
            "vds": random.choice([20, 30, 40, 60, 100, 150]),
            "id": random.choice([5, 10, 20, 30, 50, 100]),
            "rds": round(random.uniform(1.5, 50.0), 1),
            "vgs": random.choice([4.5, 10]),
            "package": random.choice(["TO-220", "SO-8", "DFN-8", "TO-263"]),
            "freq": random.choice([100, 300, 500, 1000])
        }
    },
    "Capacitor": {
        "specs_template": "Ceramic Capacitor, {cap}μF, {voltage}V, {tolerance}% tolerance, "
                          "{dielectric} dielectric, Package: {package}, "
                          "Operating temperature: {temp_min}°C to {temp_max}°C",
        "params": lambda: {
            "cap": round(random.choice([0.1, 1, 4.7, 10, 22, 47, 100]), 1),
            "voltage": random.choice([6.3, 10, 16, 25, 50, 100]),
            "tolerance": random.choice([5, 10, 20]),
            "dielectric": random.choice(["X5R", "X7R", "C0G", "Y5V"]),
            "package": random.choice(["0402", "0603", "0805", "1206"]),
            "temp_min": -40,
            "temp_max": random.choice([85, 105, 125])
        }
    },
    "Sensor": {
        "specs_template": "Industrial {sensor_type} Sensor, range {range_min} to {range_max} {unit}, "
                          "accuracy ±{accuracy}%, output: {output}, "
                          "supply voltage: {voltage}V, IP{ip_rating} rated",
        "params": lambda: {
            "sensor_type": random.choice(["Temperature", "Pressure", "Current", "Vibration", "Flow"]),
            "range_min": 0,
            "range_max": random.choice([100, 200, 500, 1000]),
            "unit": random.choice(["°C", "bar", "A", "g", "L/min"]),
            "accuracy": round(random.uniform(0.1, 2.0), 1),
            "output": random.choice(["4-20mA", "0-10V", "RS485", "CAN"]),
            "voltage": random.choice(["3.3", "5", "12", "24"]),
            "ip_rating": random.choice([54, 65, 67])
        }
    }
}

SUPPLIERS = [
    # Tier 1 (direct to OEM)
    {"name": "Bosch Automotive Electronics", "tier": 1, "country": "Germany", "risk_score": 0.15},
    {"name": "Denso Corporation", "tier": 1, "country": "Japan", "risk_score": 0.12},
    {"name": "Continental AG", "tier": 1, "country": "Germany", "risk_score": 0.18},
    {"name": "Aptiv PLC", "tier": 1, "country": "Ireland", "risk_score": 0.20},
    # Tier 2 (supply to Tier 1)
    {"name": "Murata Manufacturing", "tier": 2, "country": "Japan", "risk_score": 0.22},
    {"name": "TDK Corporation", "tier": 2, "country": "Japan", "risk_score": 0.25},
    {"name": "Vishay Intertechnology", "tier": 2, "country": "USA", "risk_score": 0.19},
    {"name": "Infineon Technologies", "tier": 2, "country": "Germany", "risk_score": 0.21},
    {"name": "STMicroelectronics", "tier": 2, "country": "Switzerland", "risk_score": 0.23},
    {"name": "Chengdu Electronics Co.", "tier": 2, "country": "China", "risk_score": 0.65},
    {"name": "Shenzhen PCB Manufacturing", "tier": 2, "country": "China", "risk_score": 0.58},
    # Tier 3 (raw material / foundry)
    {"name": "TSMC", "tier": 3, "country": "Taiwan", "risk_score": 0.72},
    {"name": "SK Hynix", "tier": 3, "country": "South Korea", "risk_score": 0.35},
    {"name": "Samsung Foundry", "tier": 3, "country": "South Korea", "risk_score": 0.38},
    {"name": "GlobalFoundries", "tier": 3, "country": "USA", "risk_score": 0.28},
]


class ManufacturingDataGenerator:
    """Generate a realistic manufacturing supply chain dataset."""

    def __init__(self, seed: int = 42):
        random.seed(seed)
        self.components: list[dict] = []
        self.bom_edges: list[dict] = []
        self.sourcing_edges: list[dict] = []
        self.substitution_edges: list[dict] = []

    def generate_components(self, n_per_category: int = 15) -> list[dict]:
        """Generate component master data with specs."""
        components = []
        counter = {"MCU": 1000, "MOSFET": 2000, "Capacitor": 3000, "Sensor": 4000}

        for category, spec_config in COMPONENT_CATEGORIES.items():
            for i in range(n_per_category):
                part_num = f"C-{counter[category] + i:04d}"
                params = spec_config["params"]()
                specs_text = spec_config["specs_template"].format(**params)

                components.append({
                    "part_number": part_num,
                    "name": f"{category}-{counter[category] + i}",
                    "category": category,
                    "specs_summary": specs_text,
                    "lead_time_days": random.randint(14, 120),
                    "unit_cost": round(random.uniform(0.5, 250.0), 2),
                    "status": random.choice(["Active", "Active", "Active", "EOL", "Preferred"]),
                    "params": params  # store for substitution logic
                })
        self.components = components
        return components

    def generate_bom(self) -> tuple[list[dict], list[dict]]:
        """Generate product hierarchy and BOM edges."""
        products = [
            {"sku": "PROD-EV-BMS-001", "name": "EV Battery Management System", "category": "Product"},
            {"sku": "PROD-ADAS-CTRL-001", "name": "ADAS Control Module", "category": "Product"},
            {"sku": "PROD-PWR-CONV-001", "name": "Power Conversion Module", "category": "Product"},
        ]
        assemblies = [
            {"sku": "ASSY-MCU-CORE-001", "name": "MCU Core Assembly", "level": 1},
            {"sku": "ASSY-POWER-001", "name": "Power Stage Assembly", "level": 1},
            {"sku": "ASSY-SENSOR-001", "name": "Sensor Array Assembly", "level": 1},
        ]

        bom_edges = []
        # Products → Assemblies
        for product in products:
            for assy in random.sample(assemblies, k=2):
                bom_edges.append({
                    "parent_sku": product["sku"],
                    "child_sku": assy["sku"],
                    "qty": 1, "unit": "EA", "optional": False
                })

        # Assemblies → Components
        mcus = [c for c in self.components if c["category"] == "MCU"]
        mosfets = [c for c in self.components if c["category"] == "MOSFET"]
        caps = [c for c in self.components if c["category"] == "Capacitor"]
        sensors = [c for c in self.components if c["category"] == "Sensor"]

        for assy in assemblies:
            if "MCU" in assy["name"]:
                parts = random.sample(mcus, 2) + random.sample(caps, 5)
            elif "Power" in assy["name"]:
                parts = random.sample(mosfets, 4) + random.sample(caps, 6)
            else:
                parts = random.sample(sensors, 3) + random.sample(caps, 4)

            for part in parts:
                bom_edges.append({
                    "parent_sku": assy["sku"],
                    "child_sku": part["part_number"],
                    "qty": random.randint(1, 12),
                    "unit": "EA",
                    "optional": False
                })

        self.bom_edges = bom_edges
        return products, assemblies

    def generate_sourcing(self) -> list[dict]:
        """Assign suppliers to components with realistic single-source risk."""
        sourcing = []
        tier2_suppliers = [s for s in SUPPLIERS if s["tier"] == 2]
        tier3_suppliers = [s for s in SUPPLIERS if s["tier"] == 3]

        for component in self.components:
            # 30% of components are single-sourced (realistic manufacturing risk)
            n_suppliers = 1 if random.random() < 0.3 else random.randint(2, 3)
            suppliers = random.sample(tier2_suppliers, min(n_suppliers, len(tier2_suppliers)))

            for i, sup in enumerate(suppliers):
                sourcing.append({
                    "part_number": component["part_number"],
                    "supplier_name": sup["name"],
                    "is_primary": i == 0,
                    "is_qualified": True,
                    "price": round(component["unit_cost"] * random.uniform(0.8, 1.2), 2),
                    "lead_time_days": component["lead_time_days"] + random.randint(-10, 20),
                    "moq": random.choice([100, 500, 1000, 5000]),
                    "since_year": random.randint(2015, 2022),
                })

        # Tier-2 → Tier-3 sourcing (the hidden risk layer)
        for t2 in tier2_suppliers:
            t3_count = random.randint(1, 2)
            for t3 in random.sample(tier3_suppliers, t3_count):
                sourcing.append({
                    "supplier_name_from": t2["name"],
                    "supplier_name_to": t3["name"],
                    "type": "tier_chain"
                })

        self.sourcing_edges = sourcing
        return sourcing

    def generate_substitutions(self) -> list[dict]:
        """Generate component substitution relationships within same category."""
        substitutions = []
        by_category: dict[str, list] = {}
        for c in self.components:
            by_category.setdefault(c["category"], []).append(c)

        for category, parts in by_category.items():
            for i, part in enumerate(parts):
                # Each component gets 1-3 possible substitutes within same category
                candidates = [p for p in parts if p != part]
                n_subs = random.randint(1, min(3, len(candidates)))
                for sub in random.sample(candidates, n_subs):
                    # Confidence based on how similar the params are
                    confidence = round(random.uniform(0.6, 0.98), 2)
                    substitutions.append({
                        "from_part": part["part_number"],
                        "to_part": sub["part_number"],
                        "confidence": confidence,
                        "requires_redesign": confidence < 0.75,
                        "validated": confidence > 0.85
                    })

        self.substitution_edges = substitutions
        return substitutions

    def to_dataframes(self) -> dict[str, pd.DataFrame]:
        """Export all generated data as DataFrames."""
        products, assemblies = self.generate_bom()
        self.generate_sourcing()
        self.generate_substitutions()

        return {
            "components": pd.DataFrame(self.components),
            "suppliers": pd.DataFrame(SUPPLIERS),
            "products": pd.DataFrame(products),
            "assemblies": pd.DataFrame(assemblies),
            "bom_edges": pd.DataFrame(self.bom_edges),
            "sourcing_edges": pd.DataFrame(self.sourcing_edges),
            "substitution_edges": pd.DataFrame(self.substitution_edges),
        }


# Usage
generator = ManufacturingDataGenerator(seed=42)
generator.generate_components(n_per_category=15)
dfs = generator.to_dataframes()
for name, df in dfs.items():
    print(f"{name}: {len(df)} rows")
    df.to_csv(f"data/{name}.csv", index=False)
```

### 2.3 Neo4j Ingestion Pipeline

```python
from neo4j import AsyncGraphDatabase
import pandas as pd

class SupplyChainIngester:
    """
    Ingest manufacturing data into Neo4j.
    All operations use MERGE for idempotency — safe to re-run.
    """

    def __init__(self, uri: str, user: str, password: str):
        self.driver = AsyncGraphDatabase.driver(uri, auth=(user, password))

    async def setup_schema(self):
        """Create constraints and indexes before ingestion."""
        ddl = [
            "CREATE CONSTRAINT comp_pn IF NOT EXISTS FOR (c:Component) REQUIRE c.part_number IS UNIQUE",
            "CREATE CONSTRAINT supplier_name IF NOT EXISTS FOR (s:Supplier) REQUIRE s.name IS UNIQUE",
            "CREATE CONSTRAINT product_sku IF NOT EXISTS FOR (p:Product) REQUIRE p.sku IS UNIQUE",
            "CREATE CONSTRAINT assy_sku IF NOT EXISTS FOR (a:Assembly) REQUIRE a.sku IS UNIQUE",
            "CREATE INDEX comp_category IF NOT EXISTS FOR (c:Component) ON (c.category)",
            "CREATE INDEX supplier_tier IF NOT EXISTS FOR (s:Supplier) ON (s.tier)",
            "CREATE INDEX supplier_risk IF NOT EXISTS FOR (s:Supplier) ON (s.risk_score)",
        ]
        async with self.driver.session() as session:
            for stmt in ddl:
                await session.run(stmt)
        print("✓ Schema constraints and indexes created")

    async def ingest_components(self, df: pd.DataFrame):
        async with self.driver.session() as session:
            for _, row in df.iterrows():
                await session.run("""
                    MERGE (c:Component {part_number: $part_number})
                    SET c.name = $name,
                        c.category = $category,
                        c.specs_summary = $specs_summary,
                        c.lead_time_days = $lead_time_days,
                        c.unit_cost = $unit_cost,
                        c.status = $status
                """, **row.to_dict())
        print(f"✓ Ingested {len(df)} components")

    async def ingest_suppliers(self, df: pd.DataFrame):
        async with self.driver.session() as session:
            for _, row in df.iterrows():
                await session.run("""
                    MERGE (s:Supplier {name: $name})
                    SET s.tier = $tier,
                        s.country = $country,
                        s.risk_score = $risk_score
                """, **row.to_dict())
        print(f"✓ Ingested {len(df)} suppliers")

    async def ingest_bom(self, products_df, assemblies_df, bom_edges_df):
        async with self.driver.session() as session:
            # Products
            for _, row in products_df.iterrows():
                await session.run(
                    "MERGE (p:Product {sku: $sku}) SET p.name = $name, p.category = $category",
                    **row.to_dict()
                )
            # Assemblies
            for _, row in assemblies_df.iterrows():
                await session.run(
                    "MERGE (a:Assembly {sku: $sku}) SET a.name = $name, a.level = $level",
                    **row.to_dict()
                )
            # BOM edges — dynamic matching across Product/Assembly/Component
            for _, row in bom_edges_df.iterrows():
                await session.run("""
                    MATCH (parent {sku: $parent_sku})
                    MATCH (child {sku: $child_sku})
                    WHERE child:Assembly OR child:Component
                    MERGE (parent)-[r:REQUIRES]->(child)
                    SET r.qty = $qty, r.unit = $unit, r.optional = $optional
                """, **row.to_dict())
        print(f"✓ Ingested BOM hierarchy")

    async def ingest_sourcing(self, sourcing_df: pd.DataFrame):
        async with self.driver.session() as session:
            component_rows = sourcing_df[~sourcing_df["part_number"].isna()]
            for _, row in component_rows.iterrows():
                await session.run("""
                    MATCH (c:Component {part_number: $part_number})
                    MATCH (s:Supplier {name: $supplier_name})
                    MERGE (c)-[r:SOURCED_FROM]->(s)
                    SET r.is_primary = $is_primary,
                        r.is_qualified = $is_qualified,
                        r.price = $price,
                        r.lead_time_days = $lead_time_days,
                        r.moq = $moq,
                        r.since_year = $since_year
                """, **row.to_dict())

            # Tier chain edges
            tier_chain_rows = sourcing_df[sourcing_df.get("type", "") == "tier_chain"]
            for _, row in tier_chain_rows.iterrows():
                await session.run("""
                    MATCH (t2:Supplier {name: $supplier_name_from})
                    MATCH (t3:Supplier {name: $supplier_name_to})
                    MERGE (t2)-[:SOURCES_FROM]->(t3)
                """, **row.to_dict())
        print(f"✓ Ingested sourcing relationships")

    async def ingest_substitutions(self, sub_df: pd.DataFrame):
        async with self.driver.session() as session:
            for _, row in sub_df.iterrows():
                await session.run("""
                    MATCH (from:Component {part_number: $from_part})
                    MATCH (to:Component {part_number: $to_part})
                    MERGE (from)-[r:SUBSTITUTABLE_BY]->(to)
                    SET r.confidence = $confidence,
                        r.requires_redesign = $requires_redesign,
                        r.validated = $validated
                """, **row.to_dict())
        print(f"✓ Ingested {len(sub_df)} substitution relationships")

    async def ingest_spec_chunks_with_vectors(
        self,
        components_df: pd.DataFrame,
        embedding_model
    ):
        """
        Store spec text as SpecChunk nodes with embeddings.
        This is the vector side of the hybrid retrieval.
        CRITICAL: Also create [:DESCRIBES] links back to Component nodes.
        """
        async with self.driver.session() as session:
            texts = components_df["specs_summary"].tolist()
            embeddings = embedding_model.encode(texts, batch_size=32).tolist()

            for i, (_, row) in enumerate(components_df.iterrows()):
                await session.run("""
                    MERGE (chunk:SpecChunk {part_number: $part_number})
                    SET chunk.text = $text,
                        chunk.embedding = $embedding
                    WITH chunk
                    MATCH (c:Component {part_number: $part_number})
                    MERGE (chunk)-[:DESCRIBES]->(c)
                """,
                    part_number=row["part_number"],
                    text=row["specs_summary"],
                    embedding=embeddings[i]
                )
        print(f"✓ Ingested {len(components_df)} spec chunks with embeddings")


# ─── Full ingestion pipeline ───

async def run_full_ingestion():
    from sentence_transformers import SentenceTransformer

    ingester = SupplyChainIngester(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="mfg_pass_2024"
    )
    embedding_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

    # Generate data
    generator = ManufacturingDataGenerator(seed=42)
    generator.generate_components(n_per_category=15)
    dfs = generator.to_dataframes()

    # Ingest in dependency order
    await ingester.setup_schema()
    await ingester.ingest_components(dfs["components"])
    await ingester.ingest_suppliers(dfs["suppliers"])
    await ingester.ingest_bom(dfs["products"], dfs["assemblies"], dfs["bom_edges"])
    await ingester.ingest_sourcing(dfs["sourcing_edges"])
    await ingester.ingest_substitutions(dfs["substitution_edges"])
    await ingester.ingest_spec_chunks_with_vectors(dfs["components"], embedding_model)

    print("\n✅ Knowledge graph fully populated!")

asyncio.run(run_full_ingestion())
```

---

## MODULE 3 — Basic GraphRAG: Text-to-Cypher for Parts Lookup

### 3.1 Concept: Text-to-Cypher as a Lookup Oracle

The simplest form of GraphRAG for manufacturing: translate a natural language question directly into a Cypher query.

**When this is the right tool:**
- Questions with deterministic answers ("who supplies part X?")
- Structured lookups that don't need semantic matching
- Queries where you know the entity name exactly

**When it's NOT the right tool:**
- "Find me parts similar to this description" (needs vectors)
- "What components have supply risk?" (needs hybrid reasoning)
- Exploration queries where entity names are fuzzy

```python
from langchain_community.graphs import Neo4jGraph
from langchain.chains import GraphCypherQAChain
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate

# ─── Cypher Generation Prompt — Tuned for Manufacturing ───

MANUFACTURING_CYPHER_PROMPT = """You are an expert in Neo4j Cypher for manufacturing 
supply chain databases. Convert natural language questions to Cypher queries.

DATABASE SCHEMA:
{schema}

MANUFACTURING-SPECIFIC RULES:
1. Part numbers follow pattern: C-XXXX (e.g., C-1005, C-2013)
2. Supplier tiers: 1 = direct to OEM, 2 = component supplier, 3 = foundry/raw material
3. For "upward BOM" (where-used) queries: use <-[:REQUIRES*]- pattern
4. For "downward BOM" (explosion) queries: use -[:REQUIRES*]-> pattern
5. For supply risk: consider both is_primary and is_qualified on SOURCED_FROM edges
6. ALWAYS add LIMIT 25 unless the question asks for all/complete results
7. For risk queries, sort by supplier.risk_score DESC
8. Never use MERGE, DELETE, CREATE — read-only queries only

EXAMPLE TRANSLATIONS:
Q: "What products use component C-1005?"
Cypher: MATCH (c:Component {{part_number: "C-1005"}})<-[:REQUIRES*1..5]-(p)
        RETURN DISTINCT labels(p)[0] AS type, p.name, p.sku

Q: "Who are the suppliers for C-2013 and what's their risk level?"
Cypher: MATCH (c:Component {{part_number: "C-2013"}})-[r:SOURCED_FROM]->(s:Supplier)
        RETURN s.name, s.tier, s.country, s.risk_score, r.lead_time_days, r.is_primary
        ORDER BY r.is_primary DESC, s.risk_score ASC

Q: "Which components have only one qualified supplier?"
Cypher: MATCH (c:Component)-[r:SOURCED_FROM]->(s:Supplier)
        WHERE r.is_qualified = true
        WITH c, COUNT(DISTINCT s) AS n_suppliers
        WHERE n_suppliers = 1
        MATCH (c)-[:SOURCED_FROM]->(sole:Supplier)
        RETURN c.part_number, c.name, sole.name AS sole_supplier,
               sole.country, sole.risk_score
        ORDER BY sole.risk_score DESC LIMIT 25

QUESTION: {question}
CYPHER:"""

CYPHER_PROMPT = PromptTemplate(
    input_variables=["schema", "question"],
    template=MANUFACTURING_CYPHER_PROMPT
)

# ─── Build the chain ───

def create_manufacturing_qa_chain(graph: Neo4jGraph, llm: ChatAnthropic):
    return GraphCypherQAChain.from_llm(
        llm=llm,
        graph=graph,
        verbose=True,
        validate_cypher=True,
        cypher_prompt=CYPHER_PROMPT,
        return_intermediate_steps=True,
        top_k=15,
        allow_dangerous_requests=True
    )

# ─── Test queries ───

TEST_QUERIES = [
    "What components are needed to build the EV Battery Management System?",
    "Which components have only one qualified supplier?",
    "Who supplies the MCU components and what are their lead times?",
    "What is the supplier risk profile for components in the ADAS Control Module?",
    "Which Tier-2 suppliers are located in high-risk countries (China, Taiwan)?",
]

graph = Neo4jGraph(url="bolt://localhost:7687", username="neo4j", password="mfg_pass_2024")
llm = ChatAnthropic(model="claude-sonnet-4-5", temperature=0)
chain = create_manufacturing_qa_chain(graph, llm)

for query in TEST_QUERIES:
    print(f"\nQ: {query}")
    result = chain.invoke({"query": query})
    print(f"A: {result['result']}")
    print(f"Cypher: {result['intermediate_steps'][0]['query']}")
```

---

## MODULE 4 — Hybrid Retrieval: When Specs Need Semantic Understanding

### 4.1 Concept: The Substitution Problem

Consider this query: *"Find alternative MOSFETs with similar specs to C-2005 but from a non-Chinese supplier and with lead time under 30 days."*

This requires:
1. **Semantic matching** over spec text — "find similar MOSFET specs"
2. **Graph traversal** — follow `SUBSTITUTABLE_BY` edges
3. **Graph filtering** — supplier country, lead time constraints
4. **Context fusion** — combine both into a ranked list

No single retrieval method handles all four. You need hybrid.

```
                    Query
                      │
          ┌───────────┴───────────┐
          │                       │
    Vector Search           Graph Traversal
    (spec similarity)       (substitution edges)
          │                       │
    Top-K similar           Validated substitutes
    SpecChunks              with supplier data
          │                       │
          └───────────┬───────────┘
                      │
               Context Fusion
               + Constraint Filter
                      │
                   LLM Answer
                   with citations
```

### 4.2 Neo4j Vector Index Setup

```python
from langchain_neo4j import Neo4jVector
from sentence_transformers import SentenceTransformer

class ManufacturingEmbeddings:
    """Wrapper to make SentenceTransformer compatible with LangChain."""
    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, batch_size=32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text])[0].tolist()

# Create vector index on SpecChunk nodes
embeddings = ManufacturingEmbeddings()

spec_vector_store = Neo4jVector.from_existing_graph(
    embedding=embeddings,
    url="bolt://localhost:7687",
    username="neo4j",
    password="mfg_pass_2024",
    index_name="spec_embeddings",
    node_label="SpecChunk",
    text_node_properties=["text"],
    embedding_node_property="embedding",
    retrieval_query="""
        // After vector search finds SpecChunk nodes,
        // traverse to get Component and Supplier data
        MATCH (node)-[:DESCRIBES]->(c:Component)
        OPTIONAL MATCH (c)-[r:SOURCED_FROM]->(s:Supplier)
        WHERE r.is_qualified = true
        RETURN node.text AS text,
               score,
               {
                 part_number: c.part_number,
                 name: c.name,
                 category: c.category,
                 lead_time_days: c.lead_time_days,
                 unit_cost: c.unit_cost,
                 status: c.status,
                 suppliers: COLLECT({
                   name: s.name,
                   country: s.country,
                   tier: s.tier,
                   risk_score: s.risk_score,
                   lead_time_days: r.lead_time_days,
                   is_primary: r.is_primary
                 })
               } AS metadata
    """
)
```

### 4.3 The Hybrid Retriever

```python
from langchain_community.graphs import Neo4jGraph
from langchain_neo4j import Neo4jVector
from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from dataclasses import dataclass, field

@dataclass
class ManufacturingContext:
    """Structured context for manufacturing queries."""
    # Vector results: semantically similar spec chunks
    spec_matches: list[Document] = field(default_factory=list)
    # Graph results: structured supply chain data
    graph_data: list[dict] = field(default_factory=list)
    # Substitution data: validated alternatives
    substitutes: list[dict] = field(default_factory=list)
    # Extracted entities from query
    extracted_parts: list[str] = field(default_factory=list)
    # Which retrieval strategies were used
    strategies_used: list[str] = field(default_factory=list)


class HybridManufacturingRetriever:
    """
    Hybrid retrieval for manufacturing queries.
    
    Strategy selection logic:
    - Has exact part number → graph traversal (deterministic)
    - Has spec description → vector search (semantic)
    - Has "substitute" / "alternative" intent → graph sub chain + vector
    - Has "impact" / "risk" intent → multi-hop graph traversal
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

    async def retrieve(self, query: str) -> ManufacturingContext:
        ctx = ManufacturingContext()

        # Step 1: Extract part numbers from query (regex first, LLM fallback)
        import re
        part_numbers = re.findall(r'C-\d{4}', query)

        if not part_numbers:
            # Use LLM to extract entity references
            part_numbers = await self._extract_entities(query)

        ctx.extracted_parts = part_numbers

        # Step 2: Route based on query intent
        intent = await self._classify_intent(query)

        if intent in ["lookup", "bom", "supplier", "risk"]:
            # Graph-primary retrieval
            ctx.graph_data = self._graph_retrieve(query, part_numbers, intent)
            ctx.strategies_used.append("graph")

        if intent in ["spec_match", "substitute", "discover"]:
            # Vector-primary retrieval
            ctx.spec_matches = await self.vector_store.asimilarity_search(
                query, k=self.top_k
            )
            ctx.strategies_used.append("vector")

        if intent == "substitute" and part_numbers:
            # Graph substitution chain
            ctx.substitutes = self._get_substitutes(part_numbers[0])
            ctx.strategies_used.append("substitution_graph")

        if intent == "hybrid" or not ctx.strategies_used:
            # Run all strategies
            ctx.graph_data = self._graph_retrieve(query, part_numbers, "general")
            ctx.spec_matches = await self.vector_store.asimilarity_search(
                query, k=self.top_k
            )
            ctx.strategies_used = ["graph", "vector"]

        return ctx

    async def _classify_intent(self, query: str) -> str:
        """Classify query intent to route retrieval strategy."""
        from langchain_core.prompts import ChatPromptTemplate
        import json

        prompt = ChatPromptTemplate.from_template("""
        Classify this manufacturing query into ONE intent:
        - lookup: asking for a specific part's data (specs, price, stock)
        - bom: bill of materials question (what's in product X / where is part used)
        - supplier: supplier information (who supplies, lead times, risk)
        - risk: supply chain risk assessment (impact, single source, exposure)
        - spec_match: find parts matching a spec description
        - substitute: find alternative or replacement parts
        - discover: exploratory search for new component options
        - hybrid: requires both structured and semantic data
        
        Query: {query}
        
        Reply with JSON: {{"intent": "..."}}
        """)
        chain = prompt | self.llm
        result = await chain.ainvoke({"query": query})
        try:
            return json.loads(result.content.strip())["intent"]
        except:
            return "hybrid"

    async def _extract_entities(self, query: str) -> list[str]:
        from langchain_core.prompts import ChatPromptTemplate
        import json

        prompt = ChatPromptTemplate.from_template("""
        Extract any component part numbers (format: C-XXXX) or supplier names
        mentioned in this manufacturing query.
        Return JSON array of strings. Return [] if none found.
        
        Query: {query}
        """)
        chain = prompt | self.llm
        result = await chain.ainvoke({"query": query})
        try:
            return json.loads(result.content.strip())
        except:
            return []

    def _graph_retrieve(
        self, query: str, part_numbers: list[str], intent: str
    ) -> list[dict]:
        """Execute the right Cypher pattern based on intent."""
        results = []

        if not part_numbers:
            # General graph context without specific parts
            results = self.graph.query("""
                MATCH (c:Component)-[:SOURCED_FROM]->(s:Supplier)
                WHERE s.risk_score > 0.5
                RETURN c.part_number, c.name, c.category,
                       s.name AS supplier, s.country, s.risk_score
                ORDER BY s.risk_score DESC LIMIT 10
            """)
            return results

        for part_num in part_numbers[:3]:
            if intent == "bom":
                # Where-used (upward BOM)
                results += self.graph.query("""
                    MATCH (c:Component {part_number: $pn})<-[:REQUIRES*1..4]-(parent)
                    RETURN DISTINCT labels(parent)[0] AS type, parent.name, parent.sku
                """, params={"pn": part_num})
            elif intent in ["supplier", "risk"]:
                # Supplier + risk data
                results += self.graph.query("""
                    MATCH (c:Component {part_number: $pn})-[r:SOURCED_FROM]->(s:Supplier)
                    RETURN c.part_number, c.name, s.name AS supplier, s.tier,
                           s.country, s.risk_score, r.lead_time_days, r.is_primary,
                           r.is_qualified
                    ORDER BY r.is_primary DESC, s.risk_score ASC
                """, params={"pn": part_num})
            else:
                # General component data
                results += self.graph.query("""
                    MATCH (c:Component {part_number: $pn})
                    OPTIONAL MATCH (c)-[r:SOURCED_FROM]->(s:Supplier)
                    RETURN c.part_number, c.name, c.category, c.specs_summary,
                           c.lead_time_days, c.unit_cost, c.status,
                           COLLECT({supplier: s.name, country: s.country,
                                    risk: s.risk_score, primary: r.is_primary}) AS suppliers
                """, params={"pn": part_num})

        return results

    def _get_substitutes(self, part_number: str) -> list[dict]:
        """Get approved substitutes with full supplier data."""
        return self.graph.query("""
            MATCH (c:Component {part_number: $pn})-[sub:SUBSTITUTABLE_BY]->(alt:Component)
            MATCH (alt)-[r:SOURCED_FROM]->(s:Supplier)
            WHERE r.is_qualified = true
            RETURN alt.part_number, alt.name, alt.category,
                   sub.confidence, sub.requires_redesign, sub.validated,
                   alt.lead_time_days, alt.unit_cost,
                   COLLECT({name: s.name, country: s.country,
                            risk: s.risk_score, lead_time: r.lead_time_days,
                            primary: r.is_primary}) AS suppliers
            ORDER BY sub.confidence DESC, alt.lead_time_days ASC
        """, params={"pn": part_number})

    def format_context(self, ctx: ManufacturingContext) -> str:
        """Format hybrid context for LLM."""
        lines = [f"[Retrieval strategies: {', '.join(ctx.strategies_used)}]"]

        if ctx.graph_data:
            lines.append("\n=== SUPPLY CHAIN DATA (from knowledge graph) ===")
            for item in ctx.graph_data[:15]:
                lines.append(f"  {item}")

        if ctx.substitutes:
            lines.append("\n=== APPROVED SUBSTITUTES ===")
            for sub in ctx.substitutes:
                lines.append(
                    f"  {sub['alt_part_number']} | {sub['alt_name']} | "
                    f"Confidence: {sub['confidence']} | "
                    f"Redesign needed: {sub['requires_redesign']} | "
                    f"Lead time: {sub.get('alt_lead_time_days', 'N/A')} days"
                )

        if ctx.spec_matches:
            lines.append("\n=== MATCHING COMPONENT SPECS (semantic search) ===")
            for i, doc in enumerate(ctx.spec_matches, 1):
                meta = doc.metadata
                lines.append(
                    f"  [{i}] {meta.get('part_number', 'N/A')} — {meta.get('name', '')}\n"
                    f"      Spec: {doc.page_content[:200]}\n"
                    f"      Lead time: {meta.get('lead_time_days', 'N/A')} days | "
                    f"Cost: ${meta.get('unit_cost', 'N/A')}"
                )

        return "\n".join(lines)
```

---

## MODULE 5 — LangGraph Agentic GraphRAG

### 5.1 Concept: Why LangGraph for Manufacturing Discovery

You already have a 6-agent pipeline for manufacturing discovery. Here's how GraphRAG slots in as the **intelligence layer** that agents call into:

```
Your existing pipeline:
Agent 1: Query Parser         ← Intent classification
Agent 2: Data Fetcher         ← THIS is where GraphRAG lives
Agent 3: Spec Analyzer        ← Vector RAG over spec sheets
Agent 4: Supplier Evaluator   ← Graph traversal for supplier data
Agent 5: Risk Assessor        ← Multi-hop risk propagation
Agent 6: Report Generator     ← LLM synthesis

GraphRAG replaces or supercharges Agents 2-5 by giving them
a single interface that decides internally whether to use
graph, vector, or hybrid retrieval.
```

The LangGraph StateGraph below implements a self-contained GraphRAG agent that can be called as a tool from your existing pipeline.

### 5.2 Manufacturing GraphRAG Agent

```python
from langgraph.graph import StateGraph, START, END
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from typing import TypedDict, Annotated, Literal
import operator, json

# ─── State ───

class MfgGraphRAGState(TypedDict):
    question: str
    intent: Literal["lookup", "bom", "supplier", "risk", "spec_match",
                    "substitute", "discover", "hybrid"]
    extracted_parts: list[str]
    graph_results: list[dict]
    spec_results: list[str]
    substitutes: list[dict]
    combined_context: str
    answer: str
    confidence: float          # 0.0-1.0 answer confidence
    iterations: Annotated[int, operator.add]
    needs_clarification: bool

# ─── Nodes ───

class MfgGraphRAGNodes:

    def __init__(
        self,
        retriever: HybridManufacturingRetriever,
        llm: ChatAnthropic
    ):
        self.retriever = retriever
        self.llm = llm

    async def parse_and_route(self, state: MfgGraphRAGState) -> dict:
        """Understand the question and determine retrieval strategy."""
        import re
        parts = re.findall(r'C-\d{4}', state["question"])
        intent = await self.retriever._classify_intent(state["question"])

        return {
            "intent": intent,
            "extracted_parts": parts,
            "iterations": 1
        }

    async def graph_traversal(self, state: MfgGraphRAGState) -> dict:
        """Execute graph-based retrieval (supply chain structure queries)."""
        results = self.retriever._graph_retrieve(
            state["question"],
            state["extracted_parts"],
            state["intent"]
        )
        return {"graph_results": results}

    async def vector_search(self, state: MfgGraphRAGState) -> dict:
        """Semantic search over component specs."""
        docs = await self.retriever.vector_store.asimilarity_search(
            state["question"], k=5
        )
        spec_texts = []
        for doc in docs:
            meta = doc.metadata
            spec_texts.append(
                f"Part: {meta.get('part_number')} | {meta.get('name')}\n"
                f"Spec: {doc.page_content}\n"
                f"Lead time: {meta.get('lead_time_days')} days | "
                f"Cost: ${meta.get('unit_cost')}"
            )
        return {"spec_results": spec_texts}

    async def substitution_search(self, state: MfgGraphRAGState) -> dict:
        """Find and rank component substitutes."""
        substitutes = []
        for part in state["extracted_parts"][:2]:
            subs = self.retriever._get_substitutes(part)
            substitutes.extend(subs)
        return {"substitutes": substitutes}

    async def risk_assessment(self, state: MfgGraphRAGState) -> dict:
        """Multi-hop risk propagation analysis."""
        results = []
        for part in state["extracted_parts"][:2]:
            # Find supplier risk path
            risk_data = self.retriever.graph.query("""
                MATCH (c:Component {part_number: $pn})-[:SOURCED_FROM]->(s:Supplier)
                OPTIONAL MATCH (s)-[:SOURCES_FROM*1..2]->(upstream:Supplier)
                RETURN c.part_number, s.name AS direct_supplier, s.tier,
                       s.country, s.risk_score,
                       COLLECT({name: upstream.name, country: upstream.country,
                                tier: upstream.tier, risk: upstream.risk_score}) AS upstream
            """, params={"pn": part})
            results.extend(risk_data)

            # Find all affected products if this part is unavailable
            impact_data = self.retriever.graph.query("""
                MATCH (c:Component {part_number: $pn})<-[:REQUIRES*1..4]-(affected)
                WHERE affected:Product OR affected:Assembly
                RETURN DISTINCT labels(affected)[0] AS type,
                       affected.name, affected.sku
            """, params={"pn": part})
            results.extend([{"impact": r} for r in impact_data])

        return {"graph_results": results}

    async def fuse_and_rank(self, state: MfgGraphRAGState) -> dict:
        """Combine all retrieval results into ranked context."""
        ctx = ManufacturingContext(
            graph_data=state.get("graph_results", []),
            spec_matches=[],  # Already formatted in spec_results
            substitutes=state.get("substitutes", []),
            extracted_parts=state["extracted_parts"]
        )

        context_parts = [f"QUESTION: {state['question']}\n"]

        if state.get("graph_results"):
            context_parts.append("=== SUPPLY CHAIN DATA ===")
            for item in state["graph_results"][:20]:
                context_parts.append(str(item))

        if state.get("substitutes"):
            context_parts.append("\n=== APPROVED SUBSTITUTES ===")
            for sub in state["substitutes"][:8]:
                context_parts.append(str(sub))

        if state.get("spec_results"):
            context_parts.append("\n=== MATCHING SPECS ===")
            for spec in state["spec_results"][:5]:
                context_parts.append(spec)

        return {"combined_context": "\n".join(context_parts)}

    async def generate(self, state: MfgGraphRAGState) -> dict:
        """Generate final answer from fused context."""
        prompt = ChatPromptTemplate.from_template("""
        You are a manufacturing supply chain analyst. Answer based solely on 
        the provided supply chain data and component specs.
        
        Guidelines:
        - For part lookups: provide specs, suppliers, lead times, costs
        - For substitution: rank alternatives by confidence + lead time + risk
        - For risk questions: quantify exposure, name specific suppliers/regions
        - For BOM questions: structure the answer hierarchically
        - Always cite specific part numbers, supplier names, and data points
        - If data is insufficient, say explicitly what's missing
        
        CONTEXT:
        {context}
        
        QUESTION: {question}
        
        ANSWER:
        """)
        chain = prompt | self.llm
        result = await chain.ainvoke({
            "context": state["combined_context"],
            "question": state["question"]
        })

        # Self-assess confidence
        confidence_prompt = ChatPromptTemplate.from_template("""
        Rate how well this answer is supported by the available data.
        Score 0.0 to 1.0. Reply ONLY with the number.
        
        Answer: {answer}
        Data summary: {data_summary}
        """)
        conf_chain = confidence_prompt | self.llm
        conf_result = await conf_chain.ainvoke({
            "answer": result.content[:500],
            "data_summary": state["combined_context"][:300]
        })
        try:
            confidence = float(conf_result.content.strip())
        except:
            confidence = 0.7

        return {"answer": result.content, "confidence": confidence}


# ─── Router Functions ───

def route_by_intent(state: MfgGraphRAGState) -> list[str]:
    """Multi-fanout: some intents need multiple retrieval paths."""
    intent = state.get("intent", "hybrid")
    routes = {
        "lookup":     ["graph_traversal"],
        "bom":        ["graph_traversal"],
        "supplier":   ["graph_traversal"],
        "risk":       ["risk_assessment"],
        "spec_match": ["vector_search"],
        "substitute": ["substitution_search", "vector_search"],
        "discover":   ["vector_search", "graph_traversal"],
        "hybrid":     ["graph_traversal", "vector_search"],
    }
    return routes.get(intent, ["graph_traversal", "vector_search"])


# ─── Graph Assembly ───

def build_manufacturing_agent(nodes: MfgGraphRAGNodes) -> StateGraph:
    builder = StateGraph(MfgGraphRAGState)

    builder.add_node("parse_and_route", nodes.parse_and_route)
    builder.add_node("graph_traversal", nodes.graph_traversal)
    builder.add_node("vector_search", nodes.vector_search)
    builder.add_node("substitution_search", nodes.substitution_search)
    builder.add_node("risk_assessment", nodes.risk_assessment)
    builder.add_node("fuse_and_rank", nodes.fuse_and_rank)
    builder.add_node("generate", nodes.generate)

    builder.add_edge(START, "parse_and_route")

    # Conditional fanout based on intent
    builder.add_conditional_edges(
        "parse_and_route",
        route_by_intent,
        {
            "graph_traversal": "graph_traversal",
            "vector_search": "vector_search",
            "substitution_search": "substitution_search",
            "risk_assessment": "risk_assessment",
        }
    )

    # All retrieval nodes converge on fusion
    for node in ["graph_traversal", "vector_search",
                 "substitution_search", "risk_assessment"]:
        builder.add_edge(node, "fuse_and_rank")

    builder.add_edge("fuse_and_rank", "generate")
    builder.add_edge("generate", END)

    return builder.compile()


# ─── Usage ───

async def run_agent(question: str, agent) -> dict:
    result = await agent.ainvoke({
        "question": question,
        "intent": "hybrid",
        "extracted_parts": [],
        "graph_results": [],
        "spec_results": [],
        "substitutes": [],
        "combined_context": "",
        "answer": "",
        "confidence": 0.0,
        "iterations": 0,
        "needs_clarification": False
    })
    return {
        "answer": result["answer"],
        "intent": result["intent"],
        "parts_found": result["extracted_parts"],
        "confidence": result["confidence"]
    }

# Test
test_questions = [
    "Find alternative MOSFETs to C-2005 that don't source from China",
    "What is our supply chain exposure if Murata Manufacturing goes offline?",
    "Which components in the EV BMS have single-source suppliers with risk score > 0.5?",
    "Find capacitors with X7R dielectric, 10µF, 25V or higher, lead time under 45 days",
]
```

---

## MODULE 6 — Multi-hop Reasoning Patterns

### 6.1 Concept: The Three Multi-hop Patterns You'll Use Most

In manufacturing supply chain, multi-hop reasoning solves three recurring problems:

**Problem 1: Blast Radius Analysis**  
"If supplier X goes offline, what is the total impact?"  
Pattern: traverse *upward* through supplier → component → assembly → product

**Problem 2: Common Dependency Discovery**  
"Which of our Tier-1 suppliers secretly share a Tier-3 supplier?"  
Pattern: find nodes where multiple upstream paths converge — the hidden single-point-of-failure

**Problem 3: Alternative Path Finding**  
"Can I source component C-4421 without any Taiwan exposure?"  
Pattern: find substitute components whose entire supply chain avoids the restricted geography

```python
class MultiHopSupplyChainAnalyzer:
    """
    Advanced multi-hop queries for manufacturing intelligence.
    These patterns are the core value-add of GraphRAG over vector RAG.
    """

    def __init__(self, graph: Neo4jGraph):
        self.graph = graph

    # ─── PATTERN 1: Blast Radius ───

    def supplier_failure_impact(self, supplier_name: str) -> dict:
        """
        MULTI-HOP: If supplier X fails, what is the total downstream impact?
        Traverses: Supplier ← Component ← Assembly ← Product
        """
        # Direct component exposure
        direct = self.graph.query("""
            MATCH (s:Supplier {name: $name})<-[:SOURCED_FROM]-(c:Component)
            RETURN c.part_number, c.name, c.category,
                   c.lead_time_days AS current_lead_time
        """, params={"name": supplier_name})

        # Full blast radius (products affected)
        impact = self.graph.query("""
            MATCH (s:Supplier {name: $name})<-[:SOURCED_FROM]-(c:Component)
            MATCH (c)<-[:REQUIRES*1..4]-(affected)
            WHERE affected:Product OR affected:Assembly
            WITH DISTINCT affected, c
            RETURN labels(affected)[0] AS affected_type,
                   affected.name AS affected_name,
                   affected.sku,
                   COLLECT(c.part_number) AS blocking_components
        """, params={"name": supplier_name})

        # Check for substitutes that could mitigate impact
        mitigation = self.graph.query("""
            MATCH (s:Supplier {name: $name})<-[:SOURCED_FROM]-(c:Component)
            MATCH (c)-[sub:SUBSTITUTABLE_BY]->(alt:Component)
            MATCH (alt)-[:SOURCED_FROM]->(alt_sup:Supplier)
            WHERE alt_sup <> s AND sub.validated = true
            RETURN c.part_number AS at_risk_part,
                   alt.part_number AS substitute,
                   sub.confidence AS confidence,
                   sub.requires_redesign,
                   alt_sup.name AS alt_supplier_name,
                   alt_sup.country AS alt_supplier_country
            ORDER BY sub.confidence DESC
        """, params={"name": supplier_name})

        return {
            "supplier": supplier_name,
            "direct_components_at_risk": len(direct),
            "affected_assemblies_and_products": impact,
            "available_mitigations": mitigation,
            "mitigation_coverage": len({m["at_risk_part"] for m in mitigation}) / max(len(direct), 1)
        }

    # ─── PATTERN 2: Hidden Concentration Risk ───

    def find_hidden_single_points_of_failure(
        self,
        min_tier1_exposure: int = 2
    ) -> list[dict]:
        """
        MULTI-HOP: Find Tier-3 suppliers where multiple Tier-1 suppliers converge.
        These are "hidden" single points of failure — not visible in direct sourcing data.
        """
        return self.graph.query("""
            // Find all Tier-1 suppliers
            MATCH (t1:Supplier {tier: 1})
            
            // Traverse 2-3 hops to find their upstream dependencies
            MATCH (t1)-[:SOURCES_FROM*1..2]->(upstream:Supplier)
            
            // Group by upstream supplier and count how many Tier-1s depend on it
            WITH upstream, COLLECT(DISTINCT t1) AS dependent_t1s
            WHERE SIZE(dependent_t1s) >= $min_exposure
            
            // Get which components are also affected
            MATCH (c:Component)-[:SOURCED_FROM]->(dependent_tier:Supplier)
            MATCH (dependent_tier)-[:SOURCES_FROM*0..1]->(upstream)
            
            RETURN upstream.name AS hidden_dependency,
                   upstream.tier AS tier,
                   upstream.country,
                   upstream.risk_score,
                   [t1 IN dependent_t1s | t1.name] AS dependent_tier1_suppliers,
                   SIZE(dependent_t1s) AS tier1_exposure_count,
                   COLLECT(DISTINCT c.part_number)[..10] AS example_components
            ORDER BY SIZE(dependent_t1s) DESC, upstream.risk_score DESC
        """, params={"min_exposure": min_tier1_exposure})

    # ─── PATTERN 3: Geography-Clean Alternative Path ───

    def find_geography_free_alternatives(
        self,
        part_number: str,
        excluded_countries: list[str]
    ) -> list[dict]:
        """
        MULTI-HOP: Find substitute components whose ENTIRE supply chain 
        avoids specific countries — not just the direct supplier.
        """
        return self.graph.query("""
            MATCH (c:Component {part_number: $pn})
            MATCH (c)-[:SUBSTITUTABLE_BY {validated: true}]->(alt:Component)
            MATCH (alt)-[:SOURCED_FROM]->(alt_sup:Supplier)
            WHERE alt_sup.country NOT IN $excluded
            
            // CRITICAL: Also check the Tier-2/3 supply chain of alt_sup
            OPTIONAL MATCH (alt_sup)-[:SOURCES_FROM*1..2]->(upstream:Supplier)
            WHERE upstream.country IN $excluded
            
            // Only include alternatives with NO upstream exposure
            WITH alt, alt_sup, COLLECT(upstream) AS risky_upstream
            WHERE SIZE(risky_upstream) = 0
            
            MATCH (c)-[sub:SUBSTITUTABLE_BY]->(alt)
            
            RETURN alt.part_number, alt.name,
                   sub.confidence,
                   sub.requires_redesign,
                   alt.lead_time_days,
                   alt.unit_cost,
                   alt_sup.name AS supplier,
                   alt_sup.country AS supplier_country
            ORDER BY sub.confidence DESC, alt.lead_time_days ASC
        """, params={"pn": part_number, "excluded": excluded_countries})

    # ─── PATTERN 4: Supply Chain Path Visualization ───

    def get_full_supply_chain_path(self, part_number: str) -> list[dict]:
        """
        MULTI-HOP: Get the complete supply chain path from component to raw material.
        """
        return self.graph.query("""
            MATCH (c:Component {part_number: $pn})-[:SOURCED_FROM]->(s:Supplier)
            WHERE s.is_primary IS NULL OR s.is_primary = true
            
            // Traverse up the tier chain
            MATCH path = (s)-[:SOURCES_FROM*0..3]->(upstream)
            
            RETURN [n IN nodes(path) | {
                name: n.name,
                type: labels(n)[0],
                tier: n.tier,
                country: n.country,
                risk_score: n.risk_score
            }] AS supply_chain_nodes,
            LENGTH(path) AS depth
            ORDER BY depth DESC
            LIMIT 5
        """, params={"pn": part_number})
```

---

## MODULE 7 — Temporal Graph Analysis

### 7.1 Concept: Manufacturing Supply Chains Change

Supply chain data isn't static. The most valuable questions are often about *change*:
- Which suppliers became high-risk in the last 12 months?
- What new single-source dependencies emerged after a merger?
- Which lead times increased significantly after a disruption?

This requires storing *when* things changed, not just *what* things are.

### 7.2 Temporal Schema Extension

```python
"""
Temporal design principle: Add year/quarter to relationship properties,
not to node properties. This lets you query "relationship state at time T"
without duplicating nodes.

Example:
  (Component)-[:SOURCED_FROM {since_year: 2019, contract_end_year: 2025, 
                                lead_time_days_2022: 45, lead_time_days_2023: 78}]
                                              ↑ snapshot properties for trend analysis

For significant changes, use separate relationship instances with different years:
  (Component)-[:SOURCED_FROM {year: 2022, lead_time_days: 45, risk_score: 0.2}]->(Supplier)
  (Component)-[:SOURCED_FROM {year: 2023, lead_time_days: 78, risk_score: 0.6}]->(Supplier)
"""

class TemporalSupplyChainAnalyzer:

    def __init__(self, graph: Neo4jGraph):
        self.graph = graph

    def lead_time_changes(self, year_start: int, year_end: int) -> list[dict]:
        """Find components where lead times increased significantly."""
        return self.graph.query("""
            MATCH (c:Component)-[r1:SOURCED_FROM {year: $y1}]->(s:Supplier)
            MATCH (c)-[r2:SOURCED_FROM {year: $y2}]->(s)
            WHERE r2.lead_time_days > r1.lead_time_days * 1.25  // 25% increase
            RETURN c.part_number, c.name,
                   r1.lead_time_days AS days_before,
                   r2.lead_time_days AS days_after,
                   round((r2.lead_time_days - r1.lead_time_days) * 100.0 
                         / r1.lead_time_days) AS pct_increase,
                   s.name AS supplier, s.country
            ORDER BY pct_increase DESC
        """, params={"y1": year_start, "y2": year_end})

    def new_single_source_risks(self, after_year: int) -> list[dict]:
        """Find components that became single-source AFTER a given year."""
        return self.graph.query("""
            // Components with only one current qualified supplier
            MATCH (c:Component)-[r:SOURCED_FROM]->(s:Supplier)
            WHERE r.is_qualified = true
            WITH c, COUNT(DISTINCT s) AS current_supplier_count
            WHERE current_supplier_count = 1
            
            // But previously had multiple suppliers (before the cutoff year)
            MATCH (c)-[hist:SOURCED_FROM]->(old_sup:Supplier)
            WHERE hist.since_year < $after_year AND hist.contract_end_year >= $after_year
            WITH c, current_supplier_count,
                 COUNT(DISTINCT old_sup) AS historical_supplier_count
            WHERE historical_supplier_count > 1
            
            MATCH (c)-[:SOURCED_FROM]->(remaining:Supplier)
            RETURN c.part_number, c.name,
                   historical_supplier_count AS had_n_suppliers,
                   remaining.name AS remaining_supplier,
                   remaining.country, remaining.risk_score
            ORDER BY remaining.risk_score DESC
        """, params={"after_year": after_year})
```

---

## MODULE 8 — Community Detection & Global Risk Mapping

### 8.1 Concept: Emergent Supply Chain Clusters

Neo4j Graph Data Science (GDS) can detect clusters in your supply chain graph that you didn't explicitly program. These clusters reveal:
- **Semiconductor ecosystem cluster**: components all depending on TSMC/Samsung foundries
- **Passive components cluster**: capacitors, resistors — all sourcing from Murata/TDK
- **Regional exposure clusters**: suppliers that share geographic risk

Once you have communities, you can answer **global questions** that span the entire corpus:
*"What are the systemic risks in our supply chain?"* — not answerable without community-level summarization.

### 8.2 GDS Community Detection

```python
class SupplyChainCommunityAnalyzer:

    def __init__(self, graph: Neo4jGraph, llm: ChatAnthropic):
        self.graph = graph
        self.llm = llm

    def project_and_detect(self):
        """Run Louvain community detection on the supply chain graph."""

        # Step 1: Project relevant nodes/rels into GDS memory
        self.graph.query("""
            CALL gds.graph.project(
                'supply-chain-graph',
                ['Component', 'Supplier', 'Assembly'],
                {
                    SOURCED_FROM: {orientation: 'UNDIRECTED'},
                    REQUIRES: {orientation: 'UNDIRECTED'},
                    SUBSTITUTABLE_BY: {orientation: 'UNDIRECTED'}
                }
            )
        """)

        # Step 2: Run Louvain — write community IDs back to nodes
        result = self.graph.query("""
            CALL gds.louvain.write('supply-chain-graph', {
                writeProperty: 'community_id',
                maxIterations: 10
            })
            YIELD communityCount, modularity, ranLevels
            RETURN communityCount, modularity
        """)
        print(f"Detected communities: {result}")

        # Step 3: Drop the in-memory projection
        self.graph.query("CALL gds.graph.drop('supply-chain-graph')")

    def get_community_profiles(self) -> list[dict]:
        """Get a profile of each detected community."""
        return self.graph.query("""
            MATCH (n)
            WHERE n.community_id IS NOT NULL
            WITH n.community_id AS community,
                 labels(n)[0] AS node_type,
                 COLLECT(n.name)[..5] AS sample_names,
                 COUNT(*) AS count
            WITH community,
                 COLLECT({type: node_type, count: count, samples: sample_names}) AS breakdown,
                 SUM(count) AS total_size
            WHERE total_size >= 3
            RETURN community, total_size, breakdown
            ORDER BY total_size DESC
        """)

    async def generate_risk_summary(self, community_id: int) -> str:
        """Generate a risk summary for a supply chain community."""
        members = self.graph.query("""
            MATCH (c:Component {community_id: $cid})
            OPTIONAL MATCH (c)-[:SOURCED_FROM]->(s:Supplier)
            OPTIONAL MATCH (c)<-[:REQUIRES*1..2]-(parent)
            RETURN c.part_number, c.category,
                   COLLECT(DISTINCT s.name)[..3] AS suppliers,
                   COLLECT(DISTINCT s.country)[..3] AS countries,
                   AVG(s.risk_score) AS avg_risk,
                   COLLECT(DISTINCT parent.name)[..3] AS used_in
            LIMIT 20
        """, params={"cid": community_id})

        prompt = ChatPromptTemplate.from_template("""
        You are a supply chain risk analyst. Based on this cluster of components
        and suppliers, write a 3-4 sentence risk summary covering:
        1. What this cluster represents (what type of components/suppliers)
        2. The key geographic or supplier concentration risks
        3. Recommended risk mitigation priority (High/Medium/Low)
        
        Cluster data: {data}
        
        Summary:
        """)
        chain = prompt | self.llm
        result = await chain.ainvoke({"data": json.dumps(members, indent=2)})
        return result.content

    async def global_risk_query(self, question: str) -> str:
        """
        Answer questions about the ENTIRE supply chain using community summaries.
        This is the manufacturing equivalent of Microsoft GraphRAG's global search.
        """
        # Get all community summaries
        summaries = self.graph.query("""
            MATCH (n)
            WHERE n.community_summary IS NOT NULL
            WITH n.community_id AS cid, n.community_summary AS summary,
                 COUNT(*) AS size
            RETURN cid, summary, size
            ORDER BY size DESC LIMIT 10
        """)

        # Map: score each community's relevance to the question
        relevant = []
        for community in summaries:
            prompt = ChatPromptTemplate.from_template("""
            Supply chain cluster summary: {summary}
            Question: {question}
            Rate relevance 1-10 and extract key points.
            JSON: {{"score": N, "points": ["..."]}}
            """)
            chain = prompt | self.llm
            result = await chain.ainvoke({
                "summary": community["summary"],
                "question": question
            })
            try:
                parsed = json.loads(result.content)
                if parsed["score"] >= 5:
                    relevant.append({
                        "community": community["cid"],
                        "points": parsed["points"],
                        "score": parsed["score"]
                    })
            except:
                pass

        # Reduce: synthesize across relevant communities
        reduce_prompt = ChatPromptTemplate.from_template("""
        Based on evidence from {n} supply chain clusters, answer this question.
        
        Evidence: {evidence}
        
        Question: {question}
        
        Provide a comprehensive answer with specific risk areas and recommendations.
        """)
        chain = reduce_prompt | self.llm
        result = await chain.ainvoke({
            "n": len(relevant),
            "evidence": json.dumps(relevant, indent=2),
            "question": question
        })
        return result.content
```

---

## Appendix A — Project Structure

```
manufacturing-graphrag/
├── data/                        # Generated/downloaded datasets
│   ├── components.csv
│   ├── suppliers.csv
│   ├── bom_edges.csv
│   └── sourcing_edges.csv
├── ingestion/
│   ├── data_generator.py        # Synthetic data (Module 2)
│   ├── neo4j_ingester.py        # Graph ingestion (Module 2)
│   └── open_supply_hub.py       # Real factory data (Module 2)
├── retrieval/
│   ├── graph_retriever.py       # Cypher patterns (Module 3)
│   ├── vector_retriever.py      # Spec vector search (Module 4)
│   └── hybrid_retriever.py      # Combined retrieval (Module 4)
├── agents/
│   ├── graphrag_agent.py        # LangGraph agent (Module 5)
│   ├── nodes.py                 # Agent node implementations
│   └── state.py                 # State definitions
├── analysis/
│   ├── multihop.py              # Multi-hop patterns (Module 6)
│   ├── temporal.py              # Change analysis (Module 7)
│   └── community.py             # GDS + summarization (Module 8)
├── api/
│   └── main.py                  # FastAPI serving layer
├── tests/
│   └── test_queries.py          # Benchmark question set
├── docker-compose.yml
├── requirements.txt
└── .env
```

---

## Appendix B — Benchmark Questions by Module

| # | Question | Module | Pattern |
|---|---|---|---|
| 1 | What components are needed to build the EV BMS? | 3 | BOM explosion |
| 2 | Who supplies C-2005 and what's their risk profile? | 3 | 1-hop supplier |
| 3 | Which components have a single qualified supplier? | 3 | Aggregation filter |
| 4 | Find MOSFET alternatives to C-2005 from non-Chinese suppliers | 4 | Hybrid: vector + substitute graph |
| 5 | Find 10µF X7R capacitors with lead time under 30 days | 4 | Semantic spec match |
| 6 | What is the blast radius if Murata Manufacturing fails? | 5+6 | Multi-hop: upward BOM |
| 7 | Which Tier-1 suppliers secretly share a Tier-3 dependency? | 6 | Hidden concentration |
| 8 | Find alternatives to C-1003 with zero Taiwan supply chain exposure | 6 | Geography-clean path |
| 9 | Which components became single-source risks since 2022? | 7 | Temporal analysis |
| 10 | What are the top 3 systemic risks in our supply chain? | 8 | Global community search |

---

## Appendix C — Key Design Decisions

**1. Always store the `SpecChunk → [:DESCRIBES] → Component` link**  
Without this, vector search and graph search are disconnected. This link is what allows: *find the semantically matching spec chunks, then walk the graph to get supplier data*.

**2. Relationships carry the business logic**  
`SOURCED_FROM {is_primary, is_qualified, lead_time_days, since_year}` — the relationship properties ARE the supply chain intelligence. Design relationship properties as carefully as node properties.

**3. Multi-tier sourcing as explicit graph edges, not inferred**  
Explicitly model `(Tier1 Supplier)-[:SOURCES_FROM]->(Tier2 Supplier)`. Don't assume you can infer this. This is the edge that reveals hidden concentration risk.

**4. Substitution graph enables the most valuable queries**  
The `SUBSTITUTABLE_BY` relationship with `{confidence, requires_redesign, validated}` properties is what makes "find an alternative that avoids Taiwan exposure" possible. Invest in maintaining this graph.

**5. Use MERGE everywhere in ingestion**  
Idempotent ingestion means you can re-run the pipeline when source data updates without corrupting the graph. The graph accumulates history rather than being rebuilt.

**6. GDS community detection is offline analysis, not real-time**  
Run Louvain weekly, write community IDs and summaries back to nodes. Serve those pre-computed summaries for global queries. Don't run GDS on every user request.
